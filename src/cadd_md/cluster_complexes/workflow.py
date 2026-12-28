"""``md/cluster-complexes``: joint receptor-ligand clustering of pose manifests."""

from __future__ import annotations

import csv
import gzip
import hashlib
import json
import logging
import math
import shutil
from pathlib import Path
from typing import Any
from uuid import uuid4

from caddforge.core.artifact_sync import publish_closed_tree
from caddforge.core.execution import default_run_directory, persist_config
from caddforge.core.filesystem import atomic_write_json, copy_verified, file_sha256
from caddforge.core.job import Job, JobStatus
from caddforge.core.job_registry import record_job
from caddforge.core.reporting import report_advance, report_stage, reported_workflow
from caddforge.core.result import Result
from caddforge.core.runtime_context import RuntimeContext
from caddforge.core.workflow import Workflow

from .clustering import METRICS, GroupResult, cluster_group
from .config import ClusterComplexesConfig
from .inputs import PoseRow, StructureCache, read_manifests, resolve_manifest_path

LOGGER_NAME = "cadd_md.cluster_complexes"
logger = logging.getLogger(LOGGER_NAME)

OUTPUT_NAME = "cluster_complexes"
SCHEMA_NAME = "cadd_md.cluster_complexes"
SCHEMA_VERSION = 1
PUBLICATION_ATTEMPTS = 2
CLUSTER_COLUMNS = (
    "group_id",
    "cluster_id",
    "cluster_size",
    "is_representative",
    "representative_pose_id",
    "distance_to_representative",
    *(f"{name}_to_representative" for name in METRICS),
    "pocket_residue_identity",
    "exclusion_kind",
    "excluded_reason",
    "source_manifest",
)
POSE_COLUMNS = ("pose_id", "pose_file", "source_record_index", "receptor_file", "complex_file")
REPRESENTATIVE_COLUMNS = (
    "cluster_support",
    "source_pose_file",
    "source_pose_record_index",
    "source_receptor_file",
    "source_complex_file",
)
CLUSTER_TABLE_COLUMNS = (
    "group_id",
    "group_values",
    "cluster_id",
    "cluster_size",
    "representative_pose_id",
    "medoid_pose_id",
    "member_pose_ids",
    "max_member_distance",
    "support",
)
PAIR_COLUMNS = (
    "group_id",
    "pose_id_a",
    "pose_id_b",
    "distance",
    *METRICS,
    "common_ca",
    "core_ca",
    "sidechain_atoms",
)
#: Written last; ``representatives.csv`` is the downstream commit point.
COMMIT_ORDER = (
    "manifest_checksums.json",
    "cluster_manifest.schema.json",
    "clusters.csv",
    "membership.csv",
    "representatives.csv",
)


class InputChangedError(RuntimeError):
    """A pose manifest no longer matches the digest reviewed at submission."""


class ClusterComplexesWorkflow(Workflow):
    """Cluster complexes per group and publish representatives as a pose manifest."""

    section = "md"
    tool_name = "cluster-complexes"

    def __init__(self, config: ClusterComplexesConfig, **_compat: Any):
        self.config = config

    def _default_run_directory(self, job_id: str) -> Path:
        return Path(self.config.run_directory or default_run_directory("runs", job_id)).resolve()

    # ------------------------------------------------------------------ preparation
    def preflight(self) -> tuple[list[PoseRow], dict[str, Any]]:
        """Validate the manifests and record their reviewed digests."""
        rows, columns = read_manifests(self.config.pose_manifest_paths, self.config.group_by)
        if not rows:
            raise ValueError("The pose manifests contain no rows")
        absent = [rule.column for rule in self.config.representative.prefer if rule.column not in columns]
        if absent:
            raise ValueError(f"representative.prefer columns absent from every pose manifest: {', '.join(absent)}")
        reviewed = {
            "pose_manifests": [
                {"path": str(path), "sha256": file_sha256(path)} for path in self.config.pose_manifest_paths
            ]
        }
        return rows, reviewed

    def prepare_job(self) -> Job:
        """Validate inputs, then create and register the job."""
        rows, reviewed = self.preflight()
        job_id = uuid4().hex
        run_dir = self._default_run_directory(job_id)
        if (run_dir / "results" / OUTPUT_NAME).exists():
            raise ValueError("Clustering outputs already exist in run_directory; choose a fresh directory")
        run_dir.mkdir(parents=True, exist_ok=True)
        job = Job(
            id=job_id,
            tool_name=self.tool_name,
            run_directory=run_dir,
            metadata={
                "section": self.section,
                "job_name": self.config.job_name,
                "poses": len(rows),
                "groups": len({row.group_values for row in rows}),
                "reviewed_inputs": reviewed,
            },
        )
        persist_config(self.config, run_dir)
        job.save_metadata(run_dir / "metadata.json")
        record_job(job, registry_path=self.config.registry_path)
        return job

    # ------------------------------------------------------------------ execution
    @reported_workflow(LOGGER_NAME)
    def run(self, job: Job, context: RuntimeContext | None = None) -> Result:
        """Cluster every group, then publish verified outputs."""
        assert context is not None  # supplied by reported_workflow
        run_dir = Path(job.run_directory).resolve()
        published = run_dir / "results" / OUTPUT_NAME
        work = context.scratch_subdir(f"cadd_md_cluster_complexes_{job.id}")
        output, commit = work / "out", work / "commit"
        output.mkdir(parents=True, exist_ok=True)
        commit.mkdir(parents=True, exist_ok=True)
        metrics: dict[str, Any] = {}
        extra: dict[str, Any] = {}
        status = JobStatus.FAILED
        referenced: list[str] = []
        try:
            report_stage("inputs", summary="Verifying reviewed pose manifests")
            self._verify_reviewed(job)
            rows, columns = read_manifests(self.config.pose_manifest_paths, self.config.group_by)
            groups: dict[tuple[str, ...], list[PoseRow]] = {}
            for row in rows:
                groups.setdefault(row.group_values, []).append(row)
            report_stage("groups", total=len(groups), unit="groups", summary="Clustering complexes per group")
            cache = StructureCache()
            results: list[GroupResult] = []
            for done, values in enumerate(sorted(groups), start=1):
                result = cluster_group(group_identifier(values), values, groups[values], cache, self.config)
                if result.error:
                    logger.error("Group %s (%s) failed: %s", result.group_id, values, result.error)
                results.append(result)
                report_advance(done)
            report_stage("outputs", summary="Writing representatives and membership")
            referenced = self._write_outputs(output, commit, rows, columns, results, cache)
            metrics, extra, status = self._outcome(rows, results)
        except Exception as error:
            logger.exception("Complex clustering failed")
            metrics["error"] = f"{type(error).__name__}: {error}"
            extra["error"] = metrics["error"]
            status = JobStatus.FAILED
            # Never commit manifests whose referenced files were not all written.
            shutil.rmtree(commit, ignore_errors=True)
            referenced = []

        report_stage("publication", summary="Publishing verified clustering outputs")
        committed, publication_error = self._publish(output, commit, published, referenced)
        if publication_error is not None:
            context.retain_scratch("Clustering outputs not fully published")
            extra["retained_scratch"] = str(work)
            extra["publication_error"] = publication_error
            metrics["error"] = f"Output publication incomplete ({publication_error}); recover from retained scratch"
            status = JobStatus.FAILED
        else:
            if not context.allocated_runtime:
                shutil.rmtree(work, ignore_errors=True)
            context.request_scratch_cleanup()

        paths: dict[str, Path] = {"output_dir": published}
        for key, name in (
            ("manifest_checksums", "manifest_checksums.json"),
            ("schema", "cluster_manifest.schema.json"),
            ("clusters", "clusters.csv"),
            ("membership", "membership.csv"),
            ("representatives_manifest", "representatives.csv"),
        ):
            if name in committed:
                paths[key] = published / name
        if "representatives.csv" in committed:
            for key, name in (("pockets", "pockets.json"), ("pairwise_metrics", "pairwise_metrics.csv.gz")):
                if (published / name).is_file():
                    paths[key] = published / name
        return Result(job.id, self.tool_name, status, metrics=metrics, paths=paths, extra=extra)

    def _verify_reviewed(self, job: Job) -> None:
        reviewed = job.metadata.get("reviewed_inputs")
        if not reviewed:
            logger.warning("No reviewed-input record; reviewing inputs now")
            _, reviewed = self.preflight()
        for record in reviewed["pose_manifests"]:
            digest = file_sha256(Path(record["path"]))
            if digest != record["sha256"]:
                raise InputChangedError(
                    f"Pose manifest {record['path']} changed after review "
                    f"(sha256 {digest}, reviewed {record['sha256']})"
                )

    # ------------------------------------------------------------------ outputs
    def _write_outputs(
        self,
        output: Path,
        commit: Path,
        rows: list[PoseRow],
        columns: list[str],
        results: list[GroupResult],
        cache: StructureCache,
    ) -> list[str]:
        """Write data under ``output`` and manifests under ``commit``.

        Returns:
            list[str]: Paths (relative to the output directory) referenced by the manifests.
        """
        own = set(CLUSTER_COLUMNS) | set(REPRESENTATIVE_COLUMNS)
        passthrough = [name for name in columns if name not in POSE_COLUMNS]
        renamed = {name: (f"upstream_{name}" if name in own else name) for name in passthrough}
        by_id = {row.pose_id: row for row in rows}
        cluster_of: dict[str, tuple[GroupResult, Any]] = {}
        for result in results:
            for cluster in result.clusters:
                for member in cluster.members:
                    cluster_of[member] = (result, cluster)
        exclusions = {exclusion.pose_id: exclusion for result in results for exclusion in result.exclusions}
        by_values = {result.group_values: result for result in results}

        membership = []
        for row in rows:
            record = {"pose_id": row.pose_id, **{renamed[name]: _absolute(row, name) for name in passthrough}}
            record["source_record_index"] = row.row.get("source_record_index", "")
            for name in ("pose_file", "receptor_file", "complex_file"):
                record[name] = _absolute(row, name)
            record.update(self._cluster_fields(row, by_values[row.group_values], cluster_of, exclusions))
            membership.append(record)

        referenced: list[str] = []
        representatives = []
        stored: dict[str, str] = {}
        for result in results:
            for cluster in result.clusters:
                row = by_id[cluster.representative]
                ligand = Path("ligands") / f"{cluster.cluster_id}.sdf"
                (output / ligand).parent.mkdir(parents=True, exist_ok=True)
                (output / ligand).write_text(cache.ligand(row).record, encoding="utf-8")
                referenced.append(str(ligand))
                receptor = self._store(row.receptor_file, output, stored)
                complex_path = self._store(row.complex_file, output, stored) if row.complex_file else ""
                referenced.extend(path for path in (receptor, complex_path) if path)
                record = {
                    "pose_id": row.pose_id,
                    "pose_file": str(ligand),
                    "source_record_index": 1,
                    "receptor_file": receptor,
                    "complex_file": complex_path,
                    **self._cluster_fields(row, result, cluster_of, exclusions),
                    "cluster_support": json.dumps(cluster.support, sort_keys=True),
                    "source_pose_file": str(row.pose_file),
                    "source_pose_record_index": row.record_index,
                    "source_receptor_file": str(row.receptor_file),
                    "source_complex_file": str(row.complex_file or ""),
                    **{renamed[name]: _absolute(row, name) for name in passthrough},
                }
                representatives.append(record)

        # Data first; the commit-side manifests are written only after every data
        # file exists, so a late failure can never leave a manifest to publish.
        atomic_write_json(output / "pockets.json", {"groups": [_group_record(result, self.config) for result in results]})
        referenced.append("pockets.json")
        if self.config.write_pairwise_metrics:
            with gzip.open(output / "pairwise_metrics.csv.gz", "wt", encoding="utf-8", newline="") as handle:
                writer = csv.DictWriter(handle, fieldnames=list(PAIR_COLUMNS), extrasaction="ignore")
                writer.writeheader()
                for result in results:
                    for pair in result.pairs:
                        writer.writerow({key: _cell(value) for key, value in pair.items()})
            referenced.append("pairwise_metrics.csv.gz")

        pose_columns = ["pose_id", "pose_file", "source_record_index", "receptor_file", "complex_file"]
        member_columns = [*pose_columns, *CLUSTER_COLUMNS, *(renamed[name] for name in passthrough)]
        representative_columns = [
            *pose_columns,
            *CLUSTER_COLUMNS,
            *REPRESENTATIVE_COLUMNS,
            *(renamed[name] for name in passthrough),
        ]
        _write_csv(commit / "membership.csv", member_columns, membership)
        _write_csv(commit / "representatives.csv", representative_columns, representatives)
        _write_csv(
            commit / "clusters.csv",
            list(CLUSTER_TABLE_COLUMNS),
            [
                {
                    "group_id": result.group_id,
                    "group_values": json.dumps(dict(zip(self.config.group_by, result.group_values))),
                    "cluster_id": cluster.cluster_id,
                    "cluster_size": len(cluster.members),
                    "representative_pose_id": cluster.representative,
                    "medoid_pose_id": cluster.medoid,
                    "member_pose_ids": ";".join(cluster.members),
                    "max_member_distance": cluster.max_member_distance,
                    "support": json.dumps(cluster.support, sort_keys=True),
                }
                for result in results
                for cluster in result.clusters
            ],
        )
        atomic_write_json(
            commit / "cluster_manifest.schema.json",
            {
                "schema": SCHEMA_NAME,
                "version": SCHEMA_VERSION,
                "group_by": self.config.group_by,
                "criteria": self.config.criteria.model_dump(mode="json"),
                "distance": "max(metric / threshold) over enabled criteria; complete linkage at <= 1",
                "representative": {
                    "prefer": self.config.representative.model_dump(mode="json")["prefer"],
                    "then": "smallest summed distance to the other members (medoid), then pose_id",
                },
                "cluster_id_prefix": self.config.cluster_id_prefix,
                "paths": (
                    "pose_file, receptor_file and complex_file of representatives.csv are relative "
                    "to the manifest and checksummed in manifest_checksums.json; other *_file "
                    "columns and membership.csv paths are absolute source paths"
                ),
                "record_index": "one-based",
                "manifests": {
                    "representatives.csv": "one medoid per cluster (pose manifest)",
                    "membership.csv": "every input row with cluster assignment or exclusion",
                    "clusters.csv": "one row per cluster with members and support",
                },
                "exclusion_kind": {
                    "input_rejected": "upstream execution error, scene error or fatal/not_assessed QC",
                    "unprocessable": "unreadable inputs, ligand graph mismatch or no pocket superposition",
                    "group_failed": "the group as a whole could not be clustered",
                },
            },
        )
        return sorted(set(referenced))

    def _cluster_fields(
        self,
        row: PoseRow,
        result: GroupResult,
        cluster_of: dict[str, tuple[GroupResult, Any]],
        exclusions: dict[str, Any],
    ) -> dict[str, Any]:
        fields: dict[str, Any] = {"group_id": result.group_id, "source_manifest": str(row.manifest)}
        if row.pose_id in cluster_of:
            _, cluster = cluster_of[row.pose_id]
            to_representative = result.to_representative[row.pose_id]
            fields.update(
                cluster_id=cluster.cluster_id,
                cluster_size=len(cluster.members),
                is_representative=int(cluster.representative == row.pose_id),
                representative_pose_id=cluster.representative,
                distance_to_representative=to_representative["distance"],
                pocket_residue_identity=result.residue_identity.get(row.pose_id),
                **{f"{name}_to_representative": to_representative[name] for name in METRICS},
            )
        elif row.pose_id in exclusions:
            exclusion = exclusions[row.pose_id]
            fields.update(exclusion_kind=exclusion.kind, excluded_reason=exclusion.reason)
        return fields

    @staticmethod
    def _store(source: Path, output: Path, stored: dict[str, str]) -> str:
        """Content-addressed copy so representatives sharing a structure share one file."""
        key = str(source)
        if key not in stored:
            digest = file_sha256(source)
            name = source.name.lower()
            suffix = "".join(source.suffixes[-2:]) if name.endswith(".gz") else source.suffix
            relative = Path("structures") / f"{digest[:16]}{suffix}"
            (output / relative).parent.mkdir(parents=True, exist_ok=True)
            copy_verified(source, output / relative)
            stored[key] = str(relative)
        return stored[key]

    def _outcome(
        self, rows: list[PoseRow], results: list[GroupResult]
    ) -> tuple[dict[str, Any], dict[str, Any], JobStatus]:
        kinds = [exclusion.kind for result in results for exclusion in result.exclusions]
        failed = [result for result in results if result.error]
        clustered = sum(len(result.assignment) for result in results)
        metrics: dict[str, Any] = {
            "groups": len(results),
            "groups_failed": len(failed),
            "poses_input": len(rows),
            "poses_clustered": clustered,
            "poses_input_rejected": kinds.count("input_rejected"),
            "poses_unprocessable": kinds.count("unprocessable"),
            "poses_in_failed_groups": kinds.count("group_failed"),
            "clusters": sum(len(result.clusters) for result in results),
        }
        extra: dict[str, Any] = {
            "failed_groups": [
                {"group_id": result.group_id, "group_values": list(result.group_values), "error": result.error}
                for result in failed
            ],
            "truncated_symmetry_groups": [result.group_id for result in results if result.automorphisms_truncated],
        }
        problems = []
        if failed:
            problems.append(f"{len(failed)} groups failed")
        if kinds.count("unprocessable") and not self.config.allow_excluded_poses:
            problems.append(f"{kinds.count('unprocessable')} poses could not be processed")
        if clustered == 0:
            problems.append("no pose was clustered")
        if problems:
            metrics["error"] = "; ".join(problems) + "; see membership.csv"
            return metrics, extra, JobStatus.FAILED
        return metrics, extra, JobStatus.COMPLETED

    # ------------------------------------------------------------------ publication
    @staticmethod
    def _publish(output: Path, commit: Path, published: Path, referenced: list[str]) -> tuple[set[str], str | None]:
        """Publish data, verify every referenced file, then commit the manifests.

        Filesystem errors are returned (never raised) so the caller retains scratch.
        """
        try:
            checksums = {name: file_sha256(output / name) for name in referenced}
            if (commit / "representatives.csv").is_file():
                atomic_write_json(commit / "manifest_checksums.json", {"algorithm": "sha256", "files": checksums})
            error: str | None = "not attempted"
            for attempt in range(1, PUBLICATION_ATTEMPTS + 1):
                report = publish_closed_tree(output, published)
                if not report.complete:
                    error = f"attempt {attempt}: {len(report.pending)} files pending"
                    continue
                mismatched = [
                    name for name, digest in checksums.items()
                    if not (published / name).is_file() or file_sha256(published / name) != digest
                ]
                if not mismatched:
                    error = None
                    break
                error = f"attempt {attempt}: {len(mismatched)} referenced files failed verification ({mismatched[0]})"
                for name in mismatched:
                    (published / name).unlink(missing_ok=True)
        except OSError as failure:
            logger.exception("Publication of clustering data failed")
            return set(), f"data publication failed: {type(failure).__name__}: {failure}"
        if error is not None:
            return set(), error
        committed: set[str] = set()
        try:
            for name in COMMIT_ORDER:
                if (commit / name).is_file():
                    copy_verified(commit / name, published / name)
                    committed.add(name)
        except OSError as failure:
            logger.exception("Manifest commit failed")
            for name in committed:
                try:
                    (published / name).unlink(missing_ok=True)
                except OSError:
                    logger.exception("Could not withdraw committed manifest %s", name)
            return set(), f"manifest commit failed: {type(failure).__name__}: {failure}"
        return committed, None


def group_identifier(values: tuple[str, ...]) -> str:
    """Stable group id from the group values (unique across scattered jobs)."""
    return "g" + hashlib.sha256(json.dumps(list(values)).encode()).hexdigest()[:12]


def _group_record(result: GroupResult, config: ClusterComplexesConfig) -> dict[str, Any]:
    return {
        "group_id": result.group_id,
        "group_values": dict(zip(config.group_by, result.group_values)),
        "poses": result.poses,
        "reference_pose_id": result.reference_pose_id,
        "distinct_ligand_graphs": result.ligand_graphs,
        "residue_mapping": config.residue_mapping,
        "pocket_mode": config.pocket.mode,
        "pocket": result.pocket,
        "pocket_notes": result.pocket_notes,
        "ligand_automorphisms": result.automorphisms,
        "automorphisms_truncated": result.automorphisms_truncated,
        "clusters": len(result.clusters),
        "error": result.error,
    }


def _absolute(row: PoseRow, name: str) -> str:
    """Pass-through value; relative ``*_file`` paths become absolute source paths."""
    value = row.row.get(name, "")
    if value and name.endswith("_file"):
        return str(resolve_manifest_path(row.manifest, value))
    return value


def _cell(value: Any) -> Any:
    if value is None:
        return ""
    if isinstance(value, float) and not math.isfinite(value):
        return ""
    if isinstance(value, bool):
        return int(value)
    return value


def _write_csv(path: Path, columns: list[str], rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.pending")
    with temporary.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns, extrasaction="raise")
        writer.writeheader()
        for row in rows:
            writer.writerow({column: _cell(row.get(column)) for column in columns})
    temporary.replace(path)

"""Final CompScore ranking and stable artifact publication for Inducia."""

from __future__ import annotations

import csv
import math
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Literal
from uuid import uuid4

from .config import InduciaConfig
from .models import (
    DownstreamFanoutResult,
    DownstreamPoseRecord,
    GninaGenerationResult,
    GninaPoseFailure,
    TemplatePoseRecord,
    TemplatePoseStatus,
    TemplatePreparationResult,
)

FINAL_POSE_MANIFEST_FIELDS: tuple[str, ...] = (
    "pose_id",
    "mode",
    "source_pose_id",
    "source_pose_index",
    "pp_weight",
    "template_status",
    "phesa_job_id",
    "aligned_ligand_sdf",
    "total_similarity",
    "pharmacophore_similarity",
    "shape_similarity",
    "volume_contribution",
    "cluster_id",
    "cluster_size",
    "clashing_residues",
    "flexible_residues",
    "gnina_status",
    "gnina_job_id",
    "gnina_pose_rank",
    "minimized_affinity",
    "cnn_score",
    "cnn_affinity",
    "cnn_vs",
    "cnn_affinity_variance",
    "gnina_complex_pdb",
    "gnina_protein_pdb",
    "gnina_ligand_sdf",
    "grand_job_id",
    "grand_status",
    "hydrated_complex_pdb",
    "hydrated_pocket_manifest",
    "hydrated_protein_pdb",
    "hydrated_ligand_sdf",
    "cnnscore_rank",
    "selected_for_openbpmd",
    "selection_status",
    "openbpmd_job_id",
    "openbpmd_status",
    "comp_score",
    "pose_score",
    "contact_score",
    "final_rank",
    "final_status",
    "final_complex",
    "final_protein",
    "final_ligand",
    "failure_stage",
    "failure_message",
)

RANKING_TABLE_FIELDS: tuple[str, ...] = (
    "final_rank",
    "pose_id",
    "mode",
    "final_status",
    "comp_score",
    "pose_score",
    "contact_score",
    "cnn_score",
    "cnnscore_rank",
    "selected_for_openbpmd",
    "failure_stage",
    "failure_message",
    "final_complex",
    "final_protein",
    "final_ligand",
)


@dataclass(frozen=True)
class FinalPoseRecord:
    """One final ranked, unselected, or failed pose record."""

    pose_id: str
    mode: Literal["template", "auto"]
    final_status: Literal["scored", "not_selected", "failed"]
    template_pose: TemplatePoseRecord | None = None
    gnina_failure: GninaPoseFailure | None = None
    downstream: DownstreamPoseRecord | None = None
    final_rank: int | None = None
    final_complex: Path | None = None
    final_protein: Path | None = None
    final_ligand: Path | None = None
    failure_stage: str | None = None
    failure_message: str | None = None

    def to_manifest_row(self) -> dict[str, Any]:
        """Return the complete flattened final manifest row."""
        row: dict[str, Any] = {field: "" for field in FINAL_POSE_MANIFEST_FIELDS}
        row.update(
            {
                "pose_id": self.pose_id,
                "mode": self.mode,
                "final_rank": self.final_rank or "",
                "final_status": self.final_status,
                "final_complex": str(self.final_complex or ""),
                "final_protein": str(self.final_protein or ""),
                "final_ligand": str(self.final_ligand or ""),
                "failure_stage": self.failure_stage or "",
                "failure_message": self.failure_message or "",
            }
        )
        if self.template_pose is not None:
            template = self.template_pose
            row.update(
                {
                    "source_pose_id": template.pose_id,
                    "source_pose_index": template.source_pose_index,
                    "pp_weight": _format_optional_float(template.pp_weight),
                    "template_status": template.status.value,
                    "phesa_job_id": template.phesa_job_id or "",
                    "aligned_ligand_sdf": str(template.aligned_ligand_sdf or ""),
                    "total_similarity": _format_optional_float(
                        template.total_similarity
                    ),
                    "pharmacophore_similarity": _format_optional_float(
                        template.pharmacophore_similarity
                    ),
                    "shape_similarity": _format_optional_float(
                        template.shape_similarity
                    ),
                    "volume_contribution": _format_optional_float(
                        template.volume_contribution
                    ),
                    "cluster_id": template.cluster_id or "",
                    "cluster_size": template.cluster_size or "",
                    "clashing_residues": ";".join(template.clashing_residues),
                    "flexible_residues": ";".join(template.flexible_residues),
                }
            )
        if self.downstream is not None:
            row.update(self.downstream.to_manifest_row())
            row["gnina_status"] = "completed"
            row["final_rank"] = self.final_rank or ""
            row["final_status"] = self.final_status
            row["final_complex"] = str(self.final_complex or "")
            row["final_protein"] = str(self.final_protein or "")
            row["final_ligand"] = str(self.final_ligand or "")
            row["failure_stage"] = self.failure_stage or ""
            row["failure_message"] = self.failure_message or ""
            if self.template_pose is not None:
                row["template_status"] = self.template_pose.status.value
                row["phesa_job_id"] = self.template_pose.phesa_job_id or ""
                row["aligned_ligand_sdf"] = str(
                    self.template_pose.aligned_ligand_sdf or ""
                )
        if self.gnina_failure is not None:
            failure = self.gnina_failure
            row.update(
                {
                    "source_pose_id": failure.source_pose_id or "",
                    "gnina_status": "failed",
                    "gnina_job_id": failure.gnina_job_id or "",
                }
            )
        return {field: row.get(field, "") for field in FINAL_POSE_MANIFEST_FIELDS}

    def to_ranking_row(self) -> dict[str, Any]:
        """Return the concise ranking-table representation."""
        manifest_row = self.to_manifest_row()
        return {field: manifest_row[field] for field in RANKING_TABLE_FIELDS}


@dataclass(frozen=True)
class FinalPublicationResult:
    """Final records and stable output artifacts."""

    records: tuple[FinalPoseRecord, ...]
    pose_manifest_path: Path
    ranking_table_path: Path
    best_complex_path: Path | None
    best_protein_path: Path | None
    best_ligand_path: Path | None
    best_pocket_manifest_path: Path | None = None

    @property
    def best(self) -> FinalPoseRecord | None:
        """Return the rank-one record when one exists."""
        return next((record for record in self.records if record.final_rank == 1), None)


class FinalRankingError(RuntimeError):
    """Raised after publishing provenance when no finite CompScore can be ranked."""

    def __init__(self, message: str, *, publication: FinalPublicationResult):
        super().__init__(f"{message} Pose manifest: {publication.pose_manifest_path}")
        self.publication = publication


def publish_final_results(
    *,
    config: InduciaConfig,
    output_dir: Path,
    gnina_result: GninaGenerationResult,
    downstream_result: DownstreamFanoutResult,
    template_result: TemplatePreparationResult | None = None,
) -> FinalPublicationResult:
    """Rank finite CompScores and publish complete deterministic artifacts."""
    target_dir = Path(output_dir).resolve()
    target_dir.mkdir(parents=True, exist_ok=True)
    template_by_id = {
        record.pose_id: record
        for record in (template_result.records if template_result is not None else ())
    }
    downstream_by_id = {
        record.pose.pose_id: record for record in downstream_result.records
    }
    gnina_failures = {failure.pose_id: failure for failure in gnina_result.failures}
    all_pose_ids = set(template_by_id) | set(downstream_by_id) | set(gnina_failures)

    prelim: list[FinalPoseRecord] = []
    for pose_id in sorted(all_pose_ids):
        template_pose = template_by_id.get(pose_id)
        downstream = downstream_by_id.get(pose_id)
        gnina_failure = gnina_failures.get(pose_id)
        mode: Literal["template", "auto"] = (
            downstream.pose.mode
            if downstream is not None
            else gnina_failure.mode
            if gnina_failure is not None
            else "template"
        )
        if downstream is not None:
            prelim.append(
                _record_from_downstream(
                    downstream,
                    template_pose=template_pose,
                )
            )
        elif gnina_failure is not None:
            prelim.append(
                FinalPoseRecord(
                    pose_id=pose_id,
                    mode=mode,
                    final_status="failed",
                    template_pose=template_pose,
                    gnina_failure=gnina_failure,
                    failure_stage="gnina",
                    failure_message=gnina_failure.failure_message,
                )
            )
        elif template_pose is not None:
            status = (
                "not_selected"
                if template_pose.status in {
                    TemplatePoseStatus.ALIGNED,
                    TemplatePoseStatus.CLUSTER_MEMBER,
                }
                else "failed"
            )
            prelim.append(
                FinalPoseRecord(
                    pose_id=pose_id,
                    mode="template",
                    final_status=status,
                    template_pose=template_pose,
                    failure_stage=(
                        template_pose.failure_stage
                        or ("gnina" if status == "failed" else None)
                    ),
                    failure_message=(
                        template_pose.failure_message
                        or (
                            "Template pose has no GNINA outcome."
                            if status == "failed"
                            else None
                        )
                    ),
                )
            )

    scored = sorted(
        (record for record in prelim if record.final_status == "scored"),
        key=lambda record: (_comp_score(record), record.pose_id),
    )
    scored_with_ranks = [
        _replace_final_rank(record, rank)
        for rank, record in enumerate(scored, start=1)
    ]
    remaining = sorted(
        (record for record in prelim if record.final_status != "scored"),
        key=lambda record: (
            0 if record.final_status == "not_selected" else 1,
            record.pose_id,
        ),
    )
    records = tuple([*scored_with_ranks, *remaining])
    pose_manifest = target_dir / config.pose_manifest_filename
    ranking_table = target_dir / config.ranking_table_filename
    _write_rows_atomic(
        pose_manifest,
        FINAL_POSE_MANIFEST_FIELDS,
        (record.to_manifest_row() for record in records),
    )
    _write_rows_atomic(
        ranking_table,
        RANKING_TABLE_FIELDS,
        (record.to_ranking_row() for record in records),
    )

    best_complex: Path | None = None
    best_protein: Path | None = None
    best_ligand: Path | None = None
    best_pocket_manifest: Path | None = None
    if scored_with_ranks:
        best = scored_with_ranks[0]
        assert best.final_complex is not None
        assert best.final_protein is not None
        assert best.final_ligand is not None
        best_complex = _copy_file_atomic(
            best.final_complex,
            target_dir / config.best_complex_filename,
        )
        best_protein = _copy_file_atomic(
            best.final_protein,
            target_dir / config.best_protein_filename,
        )
        best_ligand = _copy_file_atomic(
            best.final_ligand,
            target_dir / config.best_ligand_filename,
        )
        if best.downstream is not None and best.downstream.hydrated_pocket_manifest is not None:
            from cadd_md.grand.pocket import PocketManifest
            from cadd_md.structure_contract import sha256_file

            source_manifest = best.downstream.hydrated_pocket_manifest
            manifest = PocketManifest.model_validate_json(source_manifest.read_text())
            if manifest.complex_sha256 != sha256_file(best_complex):
                raise ValueError("Best pocket manifest does not match the published complex")
            for filename in (manifest.protein_states_file, manifest.protein_links_file):
                if filename is not None:
                    if Path(filename).name != filename:
                        raise ValueError("Pocket chemistry artifacts must use local filenames")
                    _copy_file_atomic(source_manifest.parent / filename, target_dir / filename)
            best_pocket_manifest = _copy_file_atomic(source_manifest, target_dir / "best_pocket.hydration.json")

    publication = FinalPublicationResult(
        records=records,
        pose_manifest_path=pose_manifest,
        ranking_table_path=ranking_table,
        best_complex_path=best_complex,
        best_protein_path=best_protein,
        best_ligand_path=best_ligand,
        best_pocket_manifest_path=best_pocket_manifest,
    )
    if not scored_with_ranks:
        raise FinalRankingError(
            "No pose has a finite OpenBPMD CompScore.",
            publication=publication,
        )
    return publication


def _record_from_downstream(
    downstream: DownstreamPoseRecord,
    *,
    template_pose: TemplatePoseRecord | None,
) -> FinalPoseRecord:
    final_paths, artifact_error = _final_structure_paths(downstream)
    comp_score = _finite_float(downstream.comp_score)
    scored = (
        downstream.openbpmd_status == "completed"
        and comp_score is not None
        and final_paths is not None
    )
    if scored:
        assert final_paths is not None
        return FinalPoseRecord(
            pose_id=downstream.pose.pose_id,
            mode=downstream.pose.mode,
            final_status="scored",
            template_pose=template_pose,
            downstream=downstream,
            final_complex=final_paths[0],
            final_protein=final_paths[1],
            final_ligand=final_paths[2],
        )
    if downstream.selection_status == "not_selected" and final_paths is not None:
        return FinalPoseRecord(
            pose_id=downstream.pose.pose_id,
            mode=downstream.pose.mode,
            final_status="not_selected",
            template_pose=template_pose,
            downstream=downstream,
            final_complex=final_paths[0],
            final_protein=final_paths[1],
            final_ligand=final_paths[2],
        )
    if final_paths is None:
        final_complex = final_protein = final_ligand = None
    else:
        final_complex, final_protein, final_ligand = final_paths
    scoring_error = (
        "OpenBPMD CompScore is missing, non-numeric, NaN, or infinite."
        if downstream.openbpmd_status == "completed" and comp_score is None
        else None
    )
    return FinalPoseRecord(
        pose_id=downstream.pose.pose_id,
        mode=downstream.pose.mode,
        final_status="failed",
        template_pose=template_pose,
        downstream=downstream,
        final_complex=final_complex,
        final_protein=final_protein,
        final_ligand=final_ligand,
        failure_stage=(
            "final_artifacts"
            if artifact_error
            else "openbpmd_scoring"
            if scoring_error
            else downstream.failure_stage or "downstream"
        ),
        failure_message=(
            artifact_error
            or scoring_error
            or downstream.failure_message
            or "Pose did not produce a rankable OpenBPMD result."
        ),
    )


def _final_structure_paths(
    record: DownstreamPoseRecord,
) -> tuple[tuple[Path, Path, Path] | None, str | None]:
    candidates = (
        (
            record.hydrated_complex_pdb,
            record.hydrated_protein_pdb,
            record.hydrated_ligand_sdf,
        )
        if record.grand_status == "completed"
        else (
            record.pose.complex_pdb,
            record.pose.protein_pdb,
            record.pose.ligand_sdf,
        )
    )
    labels = ("complex", "protein", "ligand")
    normalized: list[Path] = []
    missing: list[str] = []
    for label, candidate in zip(labels, candidates):
        if candidate is None or not Path(candidate).is_file():
            missing.append(f"{label}={candidate}")
        else:
            normalized.append(Path(candidate).resolve())
    if missing:
        return None, "Final structure artifact(s) are missing: " + ", ".join(missing)
    return (normalized[0], normalized[1], normalized[2]), None


def _replace_final_rank(record: FinalPoseRecord, rank: int) -> FinalPoseRecord:
    return FinalPoseRecord(
        pose_id=record.pose_id,
        mode=record.mode,
        final_status=record.final_status,
        template_pose=record.template_pose,
        gnina_failure=record.gnina_failure,
        downstream=record.downstream,
        final_rank=rank,
        final_complex=record.final_complex,
        final_protein=record.final_protein,
        final_ligand=record.final_ligand,
        failure_stage=record.failure_stage,
        failure_message=record.failure_message,
    )


def _comp_score(record: FinalPoseRecord) -> float:
    assert record.downstream is not None
    value = _finite_float(record.downstream.comp_score)
    assert value is not None
    return value


def _finite_float(value: object) -> float | None:
    if value is None:
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def _format_optional_float(value: object) -> str:
    number = _finite_float(value)
    return "" if number is None else format(number, ".12g")


def _write_rows_atomic(
    path: Path,
    fieldnames: tuple[str, ...],
    rows: Iterable[dict[str, Any]],
) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{uuid4().hex}.tmp")
    try:
        with temporary.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=fieldnames)
            writer.writeheader()
            for row in rows:
                writer.writerow({field: row.get(field, "") for field in fieldnames})
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)
    return path


def _copy_file_atomic(source: Path, destination: Path) -> Path:
    if not source.is_file():
        raise FileNotFoundError(f"Cannot publish missing best-pose artifact: {source}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_name(f".{destination.name}.{uuid4().hex}.tmp")
    try:
        shutil.copyfile(source, temporary)
        temporary.replace(destination)
    finally:
        temporary.unlink(missing_ok=True)
    return destination.resolve()


__all__ = [
    "FINAL_POSE_MANIFEST_FIELDS",
    "RANKING_TABLE_FIELDS",
    "FinalPoseRecord",
    "FinalPublicationResult",
    "FinalRankingError",
    "publish_final_results",
]

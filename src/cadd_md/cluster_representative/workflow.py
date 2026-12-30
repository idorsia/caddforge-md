"""Workflow and config for extracting a representative frame from MD clustering."""

from __future__ import annotations

import csv
import logging
import shutil
from datetime import datetime
from pathlib import Path
from typing import Any
from uuid import uuid4

from pydantic import Field, StrictInt, model_validator

from caddforge.core.reporting import reported_workflow, report_stage
from caddforge.config import BaseConfig
from caddforge.core.compression import logical_suffix
from caddforge.core.job import Job, JobStatus
from caddforge.core.job_registry import record_job, update_status
from caddforge.core.result import Result
from caddforge.core.runtime_context import RuntimeContext, context_from_job, invoke_with_optional_context
from caddforge.core.workflow import Workflow

from cadd_md.trajectory_common import (
    FrameSelection,
    FrameSlice,
    TrajectoryWorkflowMixin,
    cluster_representative_by_coordinates,
    ligand_atom_indices,
    load_selected_trajectory,
    protein_atom_indices,
    validate_exactly_one_cluster_selector,
    write_json,
    write_ligand_sdf_from_template,
)

logger = logging.getLogger(__name__)


class ClusterRepresentativeConfig(BaseConfig):
    """Validated configuration for representative-frame clustering."""

    topology_path: Path = Field(description="Topology/structure file readable by MDTraj.")
    trajectory_path: Path = Field(description="Trajectory file readable by MDTraj.")
    ligand_template_sdf: Path | None = Field(
        default=None,
        description="Optional ligand template SDF used to export corrected ligand SDF coordinates.",
    )
    ligand_resname: str | None = Field(
        default=None,
        description="Optional ligand residue name. Used for default clustering and ligand/protein outputs.",
    )
    cluster_selection: str | None = Field(
        default=None,
        description="Optional MDTraj atom selection for clustering. Defaults to ligand heavy atoms when ligand_resname is set.",
    )
    extract_selection: str = Field(
        default="all",
        description="MDTraj atom selection written to the representative complex output.",
    )

    last_ns: float | None = Field(default=None, gt=0, description="Use all frames from the last N ns for clustering.")
    frame_slice: FrameSlice | None = Field(default=None, description="Python-style frame slice for clustering.")
    distance_threshold_nm: float = Field(default=0.2, gt=0, description="Agglomerative clustering distance threshold in nm.")

    n_representatives: StrictInt = Field(
        default=1, ge=1, description="Maximum number of largest-cluster medoids to export."
    )
    representatives_csv_filename: str = Field(default="representatives.csv")

    output_dir_name: str = Field(default="output", description="Directory under results/ for representative outputs.")
    output_complex_filename: str = Field(default="largest_cluster_representative_complex.pdb")
    output_protein_filename: str = Field(default="largest_cluster_representative_protein.pdb")
    output_ligand_sdf_filename: str = Field(default="largest_cluster_representative_ligand.sdf")
    clustering_summary_filename: str = Field(default="clustering_summary.json")

    @model_validator(mode="after")
    def _validate_inputs(self) -> "ClusterRepresentativeConfig":
        if not self.topology_path.exists():
            raise ValueError(f"topology_path not found: {self.topology_path}")
        if not self.trajectory_path.exists():
            raise ValueError(f"trajectory_path not found: {self.trajectory_path}")
        if self.ligand_template_sdf is not None:
            if not self.ligand_template_sdf.exists():
                raise ValueError(f"ligand_template_sdf not found: {self.ligand_template_sdf}")
            if logical_suffix(self.ligand_template_sdf) not in {".sdf", ".sd"}:
                raise ValueError("ligand_template_sdf must be an SDF file.")
            if not self.ligand_resname or not self.ligand_resname.strip():
                raise ValueError("ligand_resname is required when ligand_template_sdf is provided.")
        if self.ligand_resname is not None:
            self.ligand_resname = self.ligand_resname.strip() or None
        if self.cluster_selection is not None:
            self.cluster_selection = self.cluster_selection.strip() or None
        if not self.extract_selection.strip():
            raise ValueError("extract_selection must not be empty.")
        validate_exactly_one_cluster_selector(last_ns=self.last_ns, frame_slice=self.frame_slice)
        self._validate_output_names()
        self.topology_path = self.topology_path.resolve()
        self.trajectory_path = self.trajectory_path.resolve()
        if self.ligand_template_sdf is not None:
            self.ligand_template_sdf = self.ligand_template_sdf.resolve()
        return self

    def _validate_output_names(self) -> None:
        if not self.output_dir_name.strip():
            raise ValueError("output_dir_name must not be empty.")
        for field_name in (
            "output_complex_filename",
            "output_protein_filename",
            "output_ligand_sdf_filename",
            "clustering_summary_filename",
            "representatives_csv_filename",
        ):
            value = getattr(self, field_name)
            if not value.strip():
                raise ValueError(f"{field_name} must not be empty.")
            if Path(value).name != value:
                raise ValueError(f"{field_name} must be a filename, not a path.")
        csv_name = self.representatives_csv_filename
        if Path(csv_name).suffix.lower() != ".csv":
            raise ValueError("representatives_csv_filename must end with .csv.")
        other_names = {self.clustering_summary_filename}
        for name in (self.output_complex_filename, self.output_protein_filename, self.output_ligand_sdf_filename):
            path = Path(name)
            if self.n_representatives == 1:
                other_names.add(name)
            elif csv_name.startswith(f"{path.stem}_rank_") and csv_name.endswith(path.suffix):
                raise ValueError("representatives_csv_filename conflicts with a ranked structure filename.")
        if csv_name in other_names:
            raise ValueError("representatives_csv_filename must differ from other output filenames.")

    @classmethod
    def example_dict(cls) -> dict[str, Any]:
        example = super().example_dict()
        example.update(
            {
                "backend": "local",
                "topology_path": "traj-centered.pdb",
                "trajectory_path": "traj-centered.xtc",
                "ligand_template_sdf": "template.sdf",
                "ligand_resname": "UNK",
                "cluster_selection": None,
                "extract_selection": "all",
                "last_ns": 10.0,
                "frame_slice": None,
                "distance_threshold_nm": 0.2,
                "n_representatives": 1,
                "representatives_csv_filename": "representatives.csv",
                "output_dir_name": "output",
                "output_complex_filename": "largest_cluster_representative_complex.pdb",
                "output_protein_filename": "largest_cluster_representative_protein.pdb",
                "output_ligand_sdf_filename": "largest_cluster_representative_ligand.sdf",
                "clustering_summary_filename": "clustering_summary.json",
            }
        )
        return example


class ClusterRepresentativeWorkflow(TrajectoryWorkflowMixin, Workflow):
    """Workflow orchestration for representative-frame clustering."""

    tool_name = "cluster-representative"
    section = "md"

    def __init__(self, config: ClusterRepresentativeConfig, **_compat):
        self.config = config

    def prepare_job(self) -> Job:
        job_id = uuid4().hex
        run_dir = self._default_run_directory(job_id)
        run_dir.mkdir(parents=True, exist_ok=True)
        job = Job(
            id=job_id,
            tool_name=self.tool_name,
            run_directory=run_dir,
            metadata={"section": self.section},
        )
        if self.config.job_name:
            job.metadata["job_name"] = self.config.job_name
        self._write_config(run_dir)
        job.save_metadata(run_dir / "metadata.json")
        record_job(job, registry_path=self.config.registry_path)
        return job

    @reported_workflow(__name__)
    def run(self, job: Job, context: RuntimeContext | None = None) -> Result:
        run_dir = (job.run_directory or self._default_run_directory(job.id)).resolve()
        context = context or context_from_job(job)
        run_dir.mkdir(parents=True, exist_ok=True)
        results_dir = run_dir / "results"
        results_dir.mkdir(parents=True, exist_ok=True)
        work_root = invoke_with_optional_context(self._resolve_work_root, run_dir, context=context)
        work_root.mkdir(parents=True, exist_ok=True)
        output_work_dir, output_dir = self._resolve_output_dirs(work_root, run_dir, results_dir)
        output_work_dir.mkdir(parents=True, exist_ok=True)
        stdout_path = run_dir / "stdout.log"
        stderr_path = run_dir / "stderr.log"

        started_at = datetime.now().astimezone()
        job.started_at = started_at
        update_status(job.id, JobStatus.RUNNING, started_at=started_at, registry_path=self.config.registry_path)

        try:
            if work_root != run_dir:
                self._append_stdout_message(stdout_path, f"[cluster-representative] Using scratch work root: {work_root}")
            report_stage("cluster_frames", summary="Cluster frames")
            self._portable = "host_review" in job.metadata
            source = job.metadata.get("host_sources", {}).get("trajectory", [None])[0] or {}
            self._member = source.get("member", {})
            self._clock = self._member.get("frame_time_segments", [])
            process_payload = self._process_clustering(output_work_dir)
            if output_work_dir != output_dir:
                if output_dir.exists():
                    shutil.rmtree(output_dir, ignore_errors=True)
                self._copytree_with_metadata_fallback(output_work_dir, output_dir)

            process_payload = self._relocate_payload_paths(process_payload, output_work_dir, output_dir)
            if "representatives" in process_payload:
                self._write_representative_summaries(process_payload)
            summary = {
                "job_id": job.id,
                "tool_name": self.tool_name,
                "status": JobStatus.COMPLETED.value,
                "topology_path": str(self.config.topology_path),
                "trajectory_path": str(self.config.trajectory_path),
                **process_payload,
            }
            results_json = results_dir / "results.json"
            write_json(results_json, summary)
            paths = {
                "results_json": results_json,
                "output_dir": output_dir,
                "complex_structure": Path(process_payload["complex_structure"]),
                "clustering_summary": Path(process_payload["clustering_summary"]),
                "stdout_log": stdout_path,
                "stderr_log": stderr_path,
            }
            for optional_key in ("protein_structure", "ligand_sdf", "representatives_csv"):
                value = process_payload.get(optional_key)
                if value:
                    paths[optional_key] = Path(value)
            if self._portable:
                paths["representative_files"] = output_dir / "representatives.zip"
                paths["selection"] = output_dir / "selection.json"
            result_obj = Result(
                job_id=job.id,
                tool_name=self.tool_name,
                status=JobStatus.COMPLETED,
                metrics={
                    "n_representatives_requested": self.config.n_representatives,
                    "n_representatives_written": len(process_payload.get("representatives", [None])),
                    "frames_clustered": int(process_payload["frames_clustered"]),
                    "atoms_extracted": int(process_payload["atoms_extracted"]),
                    "n_clusters": int(process_payload["n_clusters"]),
                    "largest_cluster_size": int(process_payload["largest_cluster_size"]),
                    "largest_cluster_fraction": float(process_payload["largest_cluster_fraction"]),
                    "representative_original_frame_index": int(process_payload["representative_original_frame_index"]),
                    **({"representative_time_ns": float(process_payload["representative_time_ns"])}
                       if process_payload["representative_time_ns"] is not None else {}),
                },
                paths=paths,
                extra={
                    "representatives": [
                        {key: str(value) if isinstance(value, Path) else value
                         for key, value in row.items()}
                        for row in process_payload.get("representatives", [])
                    ],
                    "cluster_sizes": process_payload["cluster_sizes"],
                    "cluster_labels": process_payload["cluster_labels"],
                    "cluster_selection": process_payload["cluster_selection"],
                },
            )
        except Exception as exc:
            logger.exception("Cluster-representative workflow failed for job %s", job.id)
            partial_output_copied = self._copy_partial_output(output_work_dir, output_dir)
            results_json = results_dir / "results.json"
            write_json(
                results_json,
                {
                    "job_id": job.id,
                    "tool_name": self.tool_name,
                    "status": JobStatus.FAILED.value,
                    "error": str(exc),
                    "partial_output_copied": partial_output_copied,
                },
            )
            failed_paths = {"results_json": results_json, "stdout_log": stdout_path, "stderr_log": stderr_path}
            if partial_output_copied:
                failed_paths["output_dir"] = output_dir
            result_obj = Result(
                job_id=job.id,
                tool_name=self.tool_name,
                status=JobStatus.FAILED,
                metrics={"error": str(exc)},
                paths=failed_paths,
                extra={},
            )
        finally:
            if work_root != run_dir and work_root.exists():
                shutil.rmtree(work_root, ignore_errors=True)

        result_obj.save(results_dir / "result_record.json")
        job.status = result_obj.status
        job.finished_at = datetime.now().astimezone()
        job.save_metadata(run_dir / "metadata.json")
        update_status(job.id, result_obj.status, finished_at=job.finished_at, registry_path=self.config.registry_path)
        return result_obj

    def _process_clustering(self, output_dir: Path) -> dict[str, Any]:
        selected = load_selected_trajectory(
            self.config.topology_path,
            self.config.trajectory_path,
            FrameSelection(last_ns=self.config.last_ns, frame_slice=self.config.frame_slice),
            clock=getattr(self, "_clock", []),
        )
        trajectory = selected.trajectory
        if getattr(self, "_portable", False):
            from cadd_md.frame_clock import selected_steps
            steps = selected_steps(self.config.trajectory_path, selected, getattr(self, "_member", {}))
        cluster_selection = self._cluster_selection()
        cluster_indices = trajectory.topology.select(cluster_selection)
        if len(cluster_indices) == 0:
            raise ValueError(f"cluster_selection selected zero atoms: {cluster_selection!r}")

        cluster_summary = cluster_representative_by_coordinates(
            trajectory=trajectory,
            atom_indices=cluster_indices,
            distance_threshold_nm=self.config.distance_threshold_nm,
            n_representatives=self.config.n_representatives,
        )
        extract_indices = trajectory.topology.select(self.config.extract_selection)
        if len(extract_indices) == 0:
            raise ValueError(f"extract_selection selected zero atoms: {self.config.extract_selection!r}")

        protein_indices = (
            protein_atom_indices(trajectory, self.config.ligand_resname)
            if self.config.ligand_resname else None
        )
        ligand_indices = (
            ligand_atom_indices(trajectory, self.config.ligand_resname)
            if self.config.ligand_template_sdf and self.config.ligand_resname else None
        )
        rows = []
        for rank, cluster in enumerate(cluster_summary.representatives, start=1):
            index = cluster.representative_sliced_index
            representative = trajectory[index]
            complex_structure = output_dir / self._ranked_filename(self.config.output_complex_filename, rank)
            representative.atom_slice(extract_indices).save_pdb(str(complex_structure))
            row = {
                "rank": rank,
                "cluster_label": cluster.cluster_label,
                "cluster_size": len(cluster.members),
                "cluster_fraction": len(cluster.members) / int(trajectory.n_frames),
                "representative_sliced_index": index,
                "representative_original_frame_index": selected.original_indices[index],
                "representative_time_ns": selected.original_times_ps[index] / 1000.0 if selected.known_clock else None,
                "complex_structure": complex_structure,
                "protein_structure": "",
                "ligand_sdf": "",
            }
            if protein_indices is not None:
                path = output_dir / self._ranked_filename(self.config.output_protein_filename, rank)
                representative.atom_slice(protein_indices).save_pdb(str(path))
                row["protein_structure"] = path
            if ligand_indices is not None:
                path = output_dir / self._ranked_filename(self.config.output_ligand_sdf_filename, rank)
                write_ligand_sdf_from_template(
                    trajectory=trajectory,
                    frame_index=index,
                    ligand_indices=ligand_indices,
                    template_sdf=self.config.ligand_template_sdf,
                    output_sdf=path,
                )
                row["ligand_sdf"] = path
            rows.append(row)

        first = rows[0]
        payload: dict[str, Any] = {
            "frames_clustered": int(trajectory.n_frames),
            "cluster_selection": cluster_selection,
            "extract_selection": self.config.extract_selection,
            "atoms_extracted": len(extract_indices),
            "cluster_labels": cluster_summary.labels,
            "cluster_sizes": {str(key): value for key, value in cluster_summary.cluster_sizes.items()},
            "n_clusters": len(cluster_summary.cluster_sizes),
            "largest_cluster_label": first["cluster_label"],
            "largest_cluster_size": first["cluster_size"],
            "largest_cluster_fraction": first["cluster_fraction"],
            "representative_sliced_index": first["representative_sliced_index"],
            "representative_original_frame_index": first["representative_original_frame_index"],
            "representative_time_ps": selected.original_times_ps[first["representative_sliced_index"]],
            "representative_time_ns": first["representative_time_ns"],
            "complex_structure": first["complex_structure"],
            "n_representatives_requested": self.config.n_representatives,
            "n_representatives_written": len(rows),
            "representatives": rows,
            "representatives_csv": output_dir / self.config.representatives_csv_filename,
            "clustering_summary": output_dir / self.config.clustering_summary_filename,
        }
        for key in ("protein_structure", "ligand_sdf"):
            if first[key]:
                payload[key] = first[key]
        if getattr(self, "_portable", False):
            from zipfile import ZipFile
            from caddforge.core.filesystem import file_sha256

            associations = []
            with ZipFile(output_dir / "representatives.zip", "w") as bundle:
                for row in rows:
                    member = f"representative-{row['rank']}.pdb"
                    bundle.write(row["complex_structure"], member)
                    associations.append({
                        "rank": row["rank"], "population": row["cluster_size"],
                        "source_frame": row["representative_original_frame_index"],
                        "time_ns": row["representative_time_ns"],
                        "step": steps[row["representative_sliced_index"]],
                        "member": member, "sha256": file_sha256(row["complex_structure"]),
                    })
            write_json(output_dir / "selection.json", {
                "source_atoms": [int(i) for i in extract_indices],
                "index_base": 0, "representatives": associations,
                "cluster_atoms": cluster_indices.tolist(),
                "ligand_source_atoms": ligand_indices.tolist() if ligand_indices is not None else [],
                "ligand_source_frame": associations[0]["source_frame"] if ligand_indices is not None else None,
            })
        self._write_representative_summaries(payload)
        return payload

    def _ranked_filename(self, filename: str, rank: int) -> str:
        if self.config.n_representatives == 1:
            return filename
        path = Path(filename)
        return f"{path.stem}_rank_{rank:03d}{path.suffix}"

    @staticmethod
    def _write_representative_summaries(payload: dict[str, Any]) -> None:
        rows = payload["representatives"]
        with Path(payload["representatives_csv"]).open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        write_json(Path(payload["clustering_summary"]), payload)

    def _cluster_selection(self) -> str:
        if self.config.cluster_selection:
            return self.config.cluster_selection
        if self.config.ligand_resname:
            return f"resname {self.config.ligand_resname} and not element H"
        return "protein and backbone"

    def _relocate_payload_paths(self, payload: dict[str, Any], source_dir: Path, target_dir: Path) -> dict[str, Any]:
        def relocate(value: Any) -> Any:
            if isinstance(value, Path):
                try:
                    return target_dir / value.relative_to(source_dir)
                except ValueError:
                    return value
            if isinstance(value, dict):
                return {key: relocate(item) for key, item in value.items()}
            if isinstance(value, list):
                return [relocate(item) for item in value]
            return value

        return relocate(payload)

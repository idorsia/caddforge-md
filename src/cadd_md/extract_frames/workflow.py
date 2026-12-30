"""Workflow and config for extracting frames from MD trajectories."""

from __future__ import annotations

import logging
import shutil
from datetime import datetime
from pathlib import Path
from typing import Any
from uuid import uuid4

from pydantic import Field, model_validator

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
    ligand_atom_indices,
    load_selected_trajectory,
    protein_atom_indices,
    validate_exactly_one_frame_selector,
    write_json,
    write_ligand_sdf_from_template,
)

logger = logging.getLogger(__name__)


class ExtractFramesConfig(BaseConfig):
    """Validated configuration for trajectory frame extraction."""

    topology_path: Path = Field(description="Topology/structure file readable by MDTraj.")
    trajectory_path: Path = Field(description="Trajectory file readable by MDTraj.")
    ligand_template_sdf: Path | None = Field(
        default=None,
        description="Optional ligand template SDF used to export corrected ligand SDF coordinates.",
    )
    ligand_resname: str | None = Field(
        default=None,
        description="Optional ligand residue name used for protein/ligand split outputs.",
    )
    extract_selection: str = Field(
        default="all",
        description="MDTraj atom selection written to the primary extracted complex outputs.",
    )

    frame_index: int | None = Field(default=None, ge=0, description="Single frame index to extract.")
    last_ns: float | None = Field(default=None, gt=0, description="Extract all frames from the last N ns.")
    frame_slice: FrameSlice | None = Field(default=None, description="Python-style frame slice.")

    write_per_frame_pdbs: bool = Field(default=False, description="Write one complex PDB per selected frame.")
    output_dir_name: str = Field(default="output", description="Directory under results/ for extracted outputs.")
    output_trajectory_filename: str | None = Field(
        default=None,
        description="Output sliced trajectory filename. If null, derive from input trajectory suffix.",
    )
    output_structure_filename: str | None = Field(
        default=None,
        description="Output first selected-frame complex structure filename.",
    )
    protein_trajectory_filename: str | None = Field(default=None, description="Optional protein trajectory filename.")
    protein_structure_filename: str | None = Field(default=None, description="Optional protein structure filename.")
    ligand_sdf_filename: str | None = Field(default=None, description="Optional ligand SDF filename.")
    per_frame_dir_name: str = Field(default="frames", description="Directory for optional per-frame complex PDBs.")

    @model_validator(mode="after")
    def _validate_inputs(self) -> "ExtractFramesConfig":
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
        if not self.extract_selection.strip():
            raise ValueError("extract_selection must not be empty.")
        validate_exactly_one_frame_selector(
            frame_index=self.frame_index,
            last_ns=self.last_ns,
            frame_slice=self.frame_slice,
        )
        self._validate_output_names()
        self.topology_path = self.topology_path.resolve()
        self.trajectory_path = self.trajectory_path.resolve()
        if self.ligand_template_sdf is not None:
            self.ligand_template_sdf = self.ligand_template_sdf.resolve()
        return self

    def _validate_output_names(self) -> None:
        if not self.output_dir_name.strip():
            raise ValueError("output_dir_name must not be empty.")
        if not self.per_frame_dir_name.strip():
            raise ValueError("per_frame_dir_name must not be empty.")
        if Path(self.per_frame_dir_name).name != self.per_frame_dir_name:
            raise ValueError("per_frame_dir_name must be a directory name, not a path.")
        for field_name in (
            "output_trajectory_filename",
            "output_structure_filename",
            "protein_trajectory_filename",
            "protein_structure_filename",
            "ligand_sdf_filename",
        ):
            value = getattr(self, field_name)
            if value is None:
                continue
            if not value.strip():
                raise ValueError(f"{field_name} must not be empty when provided.")
            if Path(value).name != value:
                raise ValueError(f"{field_name} must be a filename, not a path.")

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
                "extract_selection": "all",
                "frame_index": None,
                "last_ns": 10.0,
                "frame_slice": None,
                "write_per_frame_pdbs": False,
                "output_dir_name": "output",
                "output_trajectory_filename": "last-10ns.xtc",
                "output_structure_filename": "last-10ns_first_complex.pdb",
                "protein_trajectory_filename": "last-10ns_protein.xtc",
                "protein_structure_filename": "last-10ns_first_protein.pdb",
                "ligand_sdf_filename": "last-10ns_first_ligand.sdf",
                "per_frame_dir_name": "frames",
            }
        )
        return example


class ExtractFramesWorkflow(TrajectoryWorkflowMixin, Workflow):
    """Workflow orchestration for trajectory frame extraction."""

    tool_name = "extract-frames"
    section = "md"

    def __init__(self, config: ExtractFramesConfig, **_compat):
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
                self._append_stdout_message(stdout_path, f"[extract-frames] Using scratch work root: {work_root}")
            report_stage("extract_frames", summary="Extract frames")
            self._portable = "host_review" in job.metadata
            source = job.metadata.get("host_sources", {}).get("trajectory", [None])[0] or {}
            self._member = source.get("member", {})
            self._clock = self._member.get("frame_time_segments", [])
            process_payload = self._process_frames(output_work_dir)
            if output_work_dir != output_dir:
                if output_dir.exists():
                    shutil.rmtree(output_dir, ignore_errors=True)
                self._copytree_with_metadata_fallback(output_work_dir, output_dir)

            process_payload = self._relocate_payload_paths(process_payload, output_work_dir, output_dir)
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
                "output_structure": Path(process_payload["output_structure"]),
                "manifest": Path(process_payload["manifest"]),
                "stdout_log": stdout_path,
                "stderr_log": stderr_path,
            }
            for optional_key in (
                "output_trajectory",
                "protein_trajectory",
                "protein_structure",
                "ligand_sdf",
                "per_frame_dir",
            ):
                value = process_payload.get(optional_key)
                if value:
                    paths[optional_key] = Path(value)
            if self._portable:
                paths["selection"] = output_dir / "selection.json"
            result_obj = Result(
                job_id=job.id,
                tool_name=self.tool_name,
                status=JobStatus.COMPLETED,
                metrics={
                    "frames_extracted": int(process_payload["frames_extracted"]),
                    "atoms_extracted": int(process_payload["atoms_extracted"]),
                    "first_original_frame_index": int(process_payload["original_frame_indices"][0]),
                },
                paths=paths,
                extra={"original_times_ps": process_payload["original_times_ps"]},
            )
        except Exception as exc:
            logger.exception("Extract-frames workflow failed for job %s", job.id)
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

    def _process_frames(self, output_dir: Path) -> dict[str, Any]:
        selected = load_selected_trajectory(
            self.config.topology_path,
            self.config.trajectory_path,
            FrameSelection(
                frame_index=self.config.frame_index,
                last_ns=self.config.last_ns,
                frame_slice=self.config.frame_slice,
            ),
            clock=getattr(self, "_clock", []),
        )
        trajectory = selected.trajectory
        if getattr(self, "_portable", False):
            from cadd_md.frame_clock import selected_steps
            steps = selected_steps(self.config.trajectory_path, selected, getattr(self, "_member", {}))
        extract_indices = trajectory.topology.select(self.config.extract_selection)
        if len(extract_indices) == 0:
            raise ValueError(f"extract_selection selected zero atoms: {self.config.extract_selection!r}")
        extracted_trajectory = trajectory.atom_slice(extract_indices)
        output_structure = output_dir / self._output_structure_filename()
        extracted_trajectory[0].save_pdb(str(output_structure))

        payload: dict[str, Any] = {
            "frames_extracted": int(trajectory.n_frames),
            "atoms_extracted": int(extracted_trajectory.n_atoms),
            "extract_selection": self.config.extract_selection,
            "original_frame_indices": selected.original_indices,
            "original_times_ps": selected.original_times_ps,
            "output_structure": output_structure,
        }

        from cadd_md.frame_clock import save_selection
        if int(trajectory.n_frames) > 1:
            output_trajectory = output_dir / ("frames.xtc" if getattr(self, "_portable", False) else self._output_trajectory_filename())
            if getattr(self, "_portable", False):
                from cadd_md.frame_clock import write_selected_xtc
                write_selected_xtc(output_trajectory, extracted_trajectory, steps)
            else:
                save_selection(output_trajectory, extracted_trajectory, self.config.trajectory_path, selected)
            payload["output_trajectory"] = output_trajectory

        if self.config.write_per_frame_pdbs:
            per_frame_dir = output_dir / self.config.per_frame_dir_name
            per_frame_dir.mkdir(parents=True, exist_ok=True)
            for local_index, original_index in enumerate(selected.original_indices):
                frame_path = per_frame_dir / f"frame_{local_index:05d}_orig_{original_index:05d}.pdb"
                extracted_trajectory[local_index].save_pdb(str(frame_path))
            payload["per_frame_dir"] = per_frame_dir

        if self.config.ligand_resname:
            protein_indices = protein_atom_indices(trajectory, self.config.ligand_resname)
            protein_traj = trajectory.atom_slice(protein_indices)
            protein_structure = output_dir / self._protein_structure_filename()
            protein_traj[0].save_pdb(str(protein_structure))
            if int(trajectory.n_frames) > 1:
                protein_trajectory = output_dir / self._protein_trajectory_filename()
                save_selection(protein_trajectory, protein_traj, self.config.trajectory_path, selected)
                payload["protein_trajectory"] = protein_trajectory
            payload["protein_structure"] = protein_structure

        ligand_indices = None
        if self.config.ligand_template_sdf and self.config.ligand_resname:
            ligand_indices = ligand_atom_indices(trajectory, self.config.ligand_resname)
            ligand_sdf = output_dir / self._ligand_sdf_filename()
            write_ligand_sdf_from_template(
                trajectory=trajectory,
                frame_index=0,
                ligand_indices=ligand_indices,
                template_sdf=self.config.ligand_template_sdf,
                output_sdf=ligand_sdf,
            )
            payload["ligand_sdf"] = ligand_sdf

        if getattr(self, "_portable", False):
            write_json(output_dir / "selection.json", {
                "source_atoms": [int(i) for i in extract_indices],
                "source_frames": selected.original_indices,
                "index_base": 0, "time_ps": selected.original_times_ps,
                "output_structure_frame": selected.original_indices[0],
                "steps": steps,
                "ligand_source_atoms": ligand_indices.tolist() if ligand_indices is not None else [],
                "ligand_source_frame": selected.original_indices[0] if ligand_indices is not None else None,
            })
        manifest = output_dir / "frame_manifest.json"
        write_json(
            manifest,
            {
                "frames_extracted": payload["frames_extracted"],
                "original_frame_indices": selected.original_indices,
                "original_times_ps": selected.original_times_ps,
                "outputs": {key: str(value) for key, value in payload.items() if isinstance(value, Path)},
            },
        )
        payload["manifest"] = manifest
        return payload

    def _relocate_payload_paths(self, payload: dict[str, Any], source_dir: Path, target_dir: Path) -> dict[str, Any]:
        relocated = dict(payload)
        for key, value in payload.items():
            if not isinstance(value, Path):
                continue
            try:
                relocated[key] = target_dir / value.relative_to(source_dir)
            except ValueError:
                relocated[key] = value
        return relocated

    def _output_trajectory_filename(self) -> str:
        if self.config.output_trajectory_filename:
            return self.config.output_trajectory_filename
        suffix = self.config.trajectory_path.suffix or ".xtc"
        return f"{self.config.trajectory_path.stem}-frames{suffix}"

    def _output_structure_filename(self) -> str:
        if self.config.output_structure_filename:
            return self.config.output_structure_filename
        return f"{self.config.trajectory_path.stem}-frames_first_complex.pdb"

    def _protein_trajectory_filename(self) -> str:
        if self.config.protein_trajectory_filename:
            return self.config.protein_trajectory_filename
        suffix = self.config.trajectory_path.suffix or ".xtc"
        return f"{self.config.trajectory_path.stem}-frames_protein{suffix}"

    def _protein_structure_filename(self) -> str:
        if self.config.protein_structure_filename:
            return self.config.protein_structure_filename
        return f"{self.config.trajectory_path.stem}-frames_first_protein.pdb"

    def _ligand_sdf_filename(self) -> str:
        if self.config.ligand_sdf_filename:
            return self.config.ligand_sdf_filename
        return f"{self.config.trajectory_path.stem}-frames_first_ligand.sdf"

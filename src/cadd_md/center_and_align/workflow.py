"""Workflow and config for centering and aligning MD trajectories."""

from __future__ import annotations

import errno
import json
import logging
import shutil
from datetime import datetime
from pathlib import Path
from typing import Any, Literal
from uuid import uuid4

from pydantic import Field, model_validator

from caddforge.core.reporting import reported_workflow, report_stage
from caddforge.config import BaseConfig
from caddforge.core.job import Job, JobStatus
from caddforge.core.job_registry import record_job, update_status
from caddforge.core.result import Result
from caddforge.core.runtime_context import RuntimeContext, context_from_job, invoke_with_optional_context
from caddforge.core.workflow import Workflow

logger = logging.getLogger(__name__)


class CenterAndAlignConfig(BaseConfig):
    """Validated configuration for trajectory centering/alignment."""

    topology_path: Path = Field(description="Topology/structure file readable by MDAnalysis.")
    trajectory_path: Path = Field(description="Trajectory file readable by MDAnalysis.")

    center_selection: str = Field(
        default="all",
        description="Atom selection used for unwrapping, centering, and wrapping.",
    )
    keep_selection: str = Field(
        default="all",
        description="Atom selection written to output files.",
    )
    align_selection: str | None = Field(
        default=None,
        description="Optional atom selection aligned to frame 0 after centering. If null, alignment is skipped.",
    )

    unwrap: bool = Field(default=True, description="Apply unwrap transformation to center_selection.")
    center: bool = Field(default=True, description="Center center_selection in the periodic box.")
    wrap: bool = Field(default=True, description="Wrap center_selection after centering.")
    center_mode: Literal["geometry", "mass"] = Field(
        default="geometry",
        description="Centering mode passed to MDAnalysis center_in_box.",
    )
    wrap_compound: str = Field(default="residues", description="Compound grouping passed to MDAnalysis wrap.")
    align_weights: str | None = Field(default="mass", description="Weights passed to MDAnalysis fit_rot_trans.")

    output_dir_name: str = Field(default="output", description="Directory under results/ for processed outputs.")
    output_trajectory_filename: str | None = Field(
        default=None,
        description="Output trajectory filename. If null, derive from input trajectory suffix.",
    )
    output_structure_filename: str | None = Field(
        default=None,
        description="Output frame-0 structure filename. If null, derive a PDB filename from input trajectory.",
    )

    @model_validator(mode="after")
    def _validate_inputs(self) -> "CenterAndAlignConfig":
        if not self.topology_path.exists():
            raise ValueError(f"topology_path not found: {self.topology_path}")
        if not self.trajectory_path.exists():
            raise ValueError(f"trajectory_path not found: {self.trajectory_path}")
        for field_name in ("center_selection", "keep_selection"):
            if not str(getattr(self, field_name)).strip():
                raise ValueError(f"{field_name} must not be empty.")
        if self.align_selection is not None and not self.align_selection.strip():
            self.align_selection = None
        if not self.output_dir_name.strip():
            raise ValueError("output_dir_name must not be empty.")
        for field_name in ("output_trajectory_filename", "output_structure_filename"):
            value = getattr(self, field_name)
            if value is None:
                continue
            if not value.strip():
                raise ValueError(f"{field_name} must not be empty when provided.")
            if Path(value).name != value:
                raise ValueError(f"{field_name} must be a filename, not a path.")

        # Normalize at submission time so Slurm execution does not reinterpret
        # relative inputs from the generated run directory.
        self.topology_path = self.topology_path.resolve()
        self.trajectory_path = self.trajectory_path.resolve()
        return self

    @classmethod
    def example_dict(cls) -> dict[str, Any]:
        example = super().example_dict()
        example.update(
            {
                "backend": "local",
                "topology_path": "system.pdb",
                "trajectory_path": "traj.xtc",
                "center_selection": "protein or resname MOL",
                "keep_selection": "protein or resname MOL",
                "align_selection": "protein and backbone",
                "unwrap": True,
                "center": True,
                "wrap": True,
                "center_mode": "geometry",
                "wrap_compound": "residues",
                "align_weights": "mass",
                "output_dir_name": "output",
                "output_trajectory_filename": "traj-centered.xtc",
                "output_structure_filename": "traj-centered.pdb",
            }
        )
        return example


class CenterAndAlignWorkflow(Workflow):
    """Workflow orchestration for trajectory centering/alignment."""

    tool_name = "center-and-align"
    section = "md"

    def __init__(self, config: CenterAndAlignConfig, **_compat):
        self.config = config

    def _default_run_directory(self, job_id: str) -> Path:
        if self.config.run_directory:
            return Path(self.config.run_directory)
        from caddforge.core.execution import default_run_directory

        return default_run_directory(Path("runs"), job_id)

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
                self._append_stdout_message(stdout_path, f"[center-and-align] Using scratch work root: {work_root}")

            output_trajectory = output_work_dir / self._output_trajectory_filename()
            output_structure = output_work_dir / self._output_structure_filename()
            producer = job.metadata.get("host_sources", {}).get("trajectory", [None])[0] or {}
            self._member = producer.get("member", {})
            self._publish_mapping = ("host_review" in job.metadata or "gui_contract_version" in job.metadata) and self.config.trajectory_path.suffix.lower() in {".xtc", ".dcd"} and output_trajectory.suffix.lower() in {".xtc", ".dcd"}
            report_stage("transform_trajectory", summary="Transform trajectory")
            process_payload = self._process_trajectory(output_trajectory, output_structure)

            if output_work_dir != output_dir:
                if output_dir.exists():
                    shutil.rmtree(output_dir, ignore_errors=True)
                self._copytree_with_metadata_fallback(output_work_dir, output_dir)

            summary = {
                "job_id": job.id,
                "tool_name": self.tool_name,
                "status": JobStatus.COMPLETED.value,
                "topology_path": str(self.config.topology_path),
                "trajectory_path": str(self.config.trajectory_path),
                "center_selection": self.config.center_selection,
                "keep_selection": self.config.keep_selection,
                "align_selection": self.config.align_selection,
                "frames_processed": int(process_payload["frames_processed"]),
                "atoms_written": int(process_payload["atoms_written"]),
                "output_trajectory": str(output_dir / output_trajectory.name),
                "output_structure": str(output_dir / output_structure.name),
            }
            results_json = results_dir / "results.json"
            results_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
            result_obj = Result(
                job_id=job.id,
                tool_name=self.tool_name,
                status=JobStatus.COMPLETED,
                metrics={
                    "frames_processed": summary["frames_processed"],
                    "atoms_written": summary["atoms_written"],
                },
                paths={
                    "results_json": results_json,
                    "output_dir": output_dir,
                    **({"atom_map": output_dir / "atom_map.json", "frames": output_dir / "frames.csv"}
                       if self._publish_mapping else {}),
                    "output_trajectory": output_dir / output_trajectory.name,
                    "output_structure": output_dir / output_structure.name,
                    "stdout_log": stdout_path,
                    "stderr_log": stderr_path,
                },
                extra={"selections": self._selection_payload()},
            )
        except Exception as exc:
            logger.exception("Center-and-align workflow failed for job %s", job.id)
            partial_output_copied = self._copy_partial_output(output_work_dir, output_dir)
            error_payload = {
                "job_id": job.id,
                "tool_name": self.tool_name,
                "status": JobStatus.FAILED.value,
                "error": str(exc),
                "partial_output_copied": partial_output_copied,
            }
            results_json = results_dir / "results.json"
            results_json.write_text(json.dumps(error_payload, indent=2), encoding="utf-8")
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

    def _process_trajectory(self, output_trajectory: Path, output_structure: Path) -> dict[str, int]:
        try:
            import MDAnalysis as mda
            import MDAnalysis.transformations as trans
        except Exception as exc:  # noqa: BLE001
            raise RuntimeError("center-and-align requires MDAnalysis in the runtime environment.") from exc

        if self.config.trajectory_path.suffix.lower() == ".dcd":
            from cadd_md.frame_clock import validate_dcd_conversion

            validate_dcd_conversion(self.config.trajectory_path, to_xtc=output_trajectory.suffix.lower() == ".xtc")
        ref_align = self._build_reference_alignment(mda, trans) if self.config.align_selection else None

        universe = mda.Universe(str(self.config.topology_path), str(self.config.trajectory_path))
        self._ensure_fragment_topology(universe)
        center_atoms = self._select_required(universe, self.config.center_selection, "center_selection")
        keep_atoms = self._select_required(universe, self.config.keep_selection, "keep_selection")
        align_atoms = None
        if self.config.align_selection:
            align_atoms = self._select_required(universe, self.config.align_selection, "align_selection")

        transformations = self._build_transformations(trans, center_atoms, align_atoms, ref_align)
        if transformations:
            universe.trajectory.add_transformations(*transformations)

        import numpy as np
        from MDAnalysis.lib.formats.libmdaxdr import XTCFile
        from cadd_md.frame_clock import converted_clock, dcd_clock, verify_xtc

        source_format = self.config.trajectory_path.suffix.lower()
        destination_format = output_trajectory.suffix.lower()
        if destination_format == ".dcd" and source_format not in {".xtc", ".dcd"}:
            raise ValueError("DCD output requires a verified DCD or XTC clock")
        clock = {}
        if source_format == ".dcd":
            clock = dcd_clock(universe.trajectory)
        if source_format == ".xtc":
            verify_xtc(self.config.trajectory_path, len(universe.trajectory))
            if destination_format == ".dcd":
                clock = converted_clock(universe.trajectory)

        universe.trajectory[0]
        keep_atoms.write(str(output_structure))
        frames_processed = 0
        native_xtc = destination_format == ".xtc" and source_format in {".xtc", ".dcd"}
        destination = XTCFile(str(output_trajectory), "w") if native_xtc else mda.Writer(
            str(output_trajectory), keep_atoms.n_atoms, **(clock if destination_format == ".dcd" else {})
        )
        with destination as writer:
            for _ts in universe.trajectory:
                if not np.all(np.isfinite(keep_atoms.positions)):
                    raise ValueError("Nonfinite coordinates")
                if native_xtc:
                    # MDAnalysis 2.9 XTCWriter replaces simulation steps with frame ordinals.
                    box = _ts.triclinic_dimensions
                    step = (clock["istart"] + frames_processed * clock["nsavc"]
                            if clock else _ts.data["step"])
                    cell = box / 10 if box is not None else np.zeros((3, 3), dtype=np.float32)
                    writer.write(keep_atoms.positions / 10, cell, step, _ts.time, 1000.0)
                else:
                    writer.write(keep_atoms)
                frames_processed += 1
        if getattr(self, "_publish_mapping", False):
            from .mapping import mapping
            mapping(keep_atoms, output_structure, output_trajectory, universe.trajectory, clock, self.config, getattr(self,"_member",{}))
        return {"frames_processed": frames_processed, "atoms_written": int(keep_atoms.n_atoms)}

    def _build_reference_alignment(self, mda: Any, trans: Any) -> Any:
        reference = mda.Universe(str(self.config.topology_path), str(self.config.trajectory_path))
        self._ensure_fragment_topology(reference)
        center_atoms = self._select_required(reference, self.config.center_selection, "center_selection")
        align_atoms = self._select_required(reference, self.config.align_selection or "", "align_selection")
        transformations = self._build_transformations(trans, center_atoms, None, None, include_alignment=False)
        if transformations:
            reference.trajectory.add_transformations(*transformations)
        reference.trajectory[0]
        return align_atoms

    def _build_transformations(
        self,
        trans: Any,
        center_atoms: Any,
        align_atoms: Any | None,
        ref_align: Any | None,
        *,
        include_alignment: bool = True,
    ) -> list[Any]:
        transformations: list[Any] = []
        if self.config.unwrap:
            transformations.append(trans.unwrap(center_atoms))
        if self.config.center:
            transformations.append(trans.center_in_box(center_atoms, center=self.config.center_mode, wrap=False))
        if self.config.wrap:
            transformations.append(trans.wrap(center_atoms, compound=self.config.wrap_compound))
        if include_alignment and align_atoms is not None and ref_align is not None:
            transformations.append(trans.fit_rot_trans(align_atoms, ref_align, weights=self.config.align_weights))
        return transformations

    @staticmethod
    def _select_required(universe: Any, selection: str, field_name: str) -> Any:
        atoms = universe.select_atoms(selection)
        if int(getattr(atoms, "n_atoms", 0)) <= 0:
            raise ValueError(f"{field_name} selected zero atoms: {selection!r}")
        return atoms

    @staticmethod
    def _ensure_fragment_topology(universe: Any) -> None:
        """Ensure MDAnalysis exposes fragments for unwrap-compatible topologies."""

        try:
            universe.atoms.fragments
            return
        except Exception as exc:  # noqa: BLE001
            if not CenterAndAlignWorkflow._is_missing_fragment_topology_error(exc):
                raise

        logger.warning(
            "Topology has no bond information; adding an empty bonds topology attribute so "
            "MDAnalysis can represent each atom as an independent fragment."
        )
        universe.add_TopologyAttr("bonds", [])
        universe.atoms.fragments

    @staticmethod
    def _is_missing_fragment_topology_error(exc: Exception) -> bool:
        message = str(exc)
        return (
            exc.__class__.__name__ == "NoDataError"
            or "requires bonds" in message
            or "has no fragments" in message
        )

    def _output_trajectory_filename(self) -> str:
        if self.config.output_trajectory_filename:
            return self.config.output_trajectory_filename
        suffix = self.config.trajectory_path.suffix or ".xtc"
        return f"{self.config.trajectory_path.stem}-centered{suffix}"

    def _output_structure_filename(self) -> str:
        if self.config.output_structure_filename:
            return self.config.output_structure_filename
        return f"{self.config.trajectory_path.stem}-centered.pdb"

    def _selection_payload(self) -> dict[str, str | None]:
        return {
            "center_selection": self.config.center_selection,
            "keep_selection": self.config.keep_selection,
            "align_selection": self.config.align_selection,
        }

    def _write_config(self, run_dir: Path) -> None:
        (run_dir / "config.json").write_text(
            json.dumps(self.config.model_dump(), indent=2, default=str),
            encoding="utf-8",
        )

    def _resolve_output_dirs(self, work_root: Path, run_dir: Path, results_dir: Path) -> tuple[Path, Path]:
        output_dir = results_dir / self.config.output_dir_name
        if work_root == run_dir:
            return output_dir, output_dir
        return work_root / self.config.output_dir_name, output_dir

    def _resolve_work_root(self, run_dir: Path, context: RuntimeContext | None = None) -> Path:
        context = context or context_from_job(
            Job(id="center-and-align-runtime", tool_name=self.tool_name, run_directory=run_dir)
        )
        if not context.allocated_runtime:
            return run_dir
        return context.scratch_subdir(f"caddforge_center_and_align_{run_dir.name}")

    def _copytree_with_metadata_fallback(self, source_dir: Path, target_dir: Path) -> None:
        try:
            shutil.copytree(source_dir, target_dir)
            return
        except shutil.Error as exc:
            if not self._is_permission_copy_error(exc):
                raise
            logger.warning(
                "Metadata-preserving copy failed for %s -> %s; retrying without metadata copy.",
                source_dir,
                target_dir,
            )
        except OSError as exc:
            if exc.errno != errno.EPERM:
                raise
            logger.warning(
                "Metadata-preserving copy failed for %s -> %s (EPERM); retrying without metadata copy.",
                source_dir,
                target_dir,
            )

        if target_dir.exists():
            shutil.rmtree(target_dir, ignore_errors=True)
        self._copytree_without_metadata(source_dir, target_dir)

    def _copy_partial_output(self, source_dir: Path, target_dir: Path) -> bool:
        if not source_dir.exists() or not any(source_dir.rglob("*")):
            return False
        if source_dir.resolve() == target_dir.resolve():
            return True
        if target_dir.exists():
            shutil.rmtree(target_dir, ignore_errors=True)
        try:
            self._copytree_with_metadata_fallback(source_dir, target_dir)
        except Exception:
            logger.exception("Failed to copy partial center-and-align output from %s to %s", source_dir, target_dir)
            return False
        return True

    @staticmethod
    def _is_permission_copy_error(exc: shutil.Error) -> bool:
        for err in exc.args[0]:
            if len(err) >= 3 and "Operation not permitted" in str(err[2]):
                return True
        return False

    @staticmethod
    def _copytree_without_metadata(source_dir: Path, target_dir: Path) -> None:
        target_dir.mkdir(parents=True, exist_ok=False)
        for path in source_dir.rglob("*"):
            rel = path.relative_to(source_dir)
            target = target_dir / rel
            if path.is_dir():
                target.mkdir(parents=True, exist_ok=True)
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(path, target)

    @staticmethod
    def _append_stdout_message(stdout_path: Path, message: str) -> None:
        stdout_path.parent.mkdir(parents=True, exist_ok=True)
        with stdout_path.open("a", encoding="utf-8") as handle:
            handle.write(message)
            handle.write("\n")

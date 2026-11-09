"""Workflow and config for OpenBPMD jobs."""

from __future__ import annotations

import csv
import json
import logging
import math
import os
import shutil
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path
from statistics import mean, pstdev
from typing import Any, Literal
from uuid import uuid4

from caddforge.config import BaseConfig
from caddforge.core.compression import logical_suffix
from caddforge.core.execution import default_run_directory
from caddforge.core.job import Job, JobStatus
from caddforge.core.job_registry import record_job, update_status
from caddforge.core.log_sync import LogSync
from caddforge.core.reporting import (
    current_reporter,
    report_stage,
    reported_workflow,
)
from caddforge.core.result import Result
from caddforge.core.runtime_context import (
    RuntimeContext,
    context_from_job,
    invoke_with_optional_context,
)
from caddforge.core.workflow import Workflow
from pydantic import Field, StrictInt, model_validator

from cadd_md.structure_contract import read_pdb, sha256_file, write_pdb_subset

logger = logging.getLogger(__name__)


class OpenBPMDConfig(BaseConfig):
    """Validated configuration for OpenBPMD workflows."""

    complex_pdb_path: Path | None = Field(
        default=None,
        description="Protein-ligand complex in one PDB file.",
    )
    protein_states_path: Path | None = None
    protein_links_path: Path | None = None
    input_system_kind: Literal["dry", "pocket_hydrated"] = Field(
        default="dry", description="Dry solute or certified pocket hydration; full periodic input is unsupported."
    )
    structure_manifest_path: Path | None = Field(
        default=None, description="Hydration certificate required for pocket_hydrated input."
    )
    hydrogen_policy: Literal["preserve", "reduce"] = Field(
        default="preserve", description="Preserve protein hydrogens by default; Reduce is an explicit standalone option."
    )
    solvent_padding_angstrom: float = Field(
        default=10.0, gt=0, allow_inf_nan=False, description="Padding for the single newly solvated TIP3P box, in angstrom."
    )
    ionic_strength_molar: float = Field(
        default=0.0, ge=0, allow_inf_nan=False, description="NaCl pair concentration in the new box; neutralizing ions are additional."
    )
    protein_pdb_path: Path | None = Field(
        default=None,
        description="Protein-only PDB file (used with ligand_path).",
    )
    ligand_path: Path | None = Field(
        default=None,
        description="Required authoritative ligand SDF/MOL/MOL2 with explicit 3D hydrogens in the input complex frame.",
    )
    ligand_net_charge: StrictInt | None = Field(
        default=None,
        description="Optional assertion of ligand formal charge; null derives it from authoritative chemistry.",
    )
    lig_resname: str = Field(
        default="MOL",
        description="Ligand residue name used by OpenBPMD (`-lig_resname`).",
    )

    openbpmd_script_path: Path | None = Field(
        default=None,
        description="Optional path to OpenBPMD `openbpmd.py`. If null, use vendored script.",
    )
    nreps: int = Field(
        default=10,
        ge=1,
        description="Number of OpenBPMD replicas (`-nreps`).",
    )
    hill_height: float = Field(
        default=0.05,
        gt=0,
        description="OpenBPMD hill height in kcal/mol (`-hill_height`).",
    )
    deposit_interval_ps: float = Field(
        default=1.0,
        gt=0,
        description="Bias deposit interval in ps (`--deposit_interval_ps`).",
    )
    log_sync_interval_seconds: int = Field(
        default=30,
        ge=1,
        le=3600,
        description="Interval for best-effort progress and log synchronization.",
    )

    output_dir_name: str = Field(
        default="output",
        description="Directory under results/ for OpenBPMD simulation output.",
    )
    analysis_dir_name: str = Field(
        default="analysis",
        description="Directory under results/ for averaged multi-replica analysis.",
    )

    @model_validator(mode="after")
    def _validate_inputs(self) -> "OpenBPMDConfig":
        if (self.protein_states_path is None) != (self.protein_links_path is None):
            raise ValueError("protein_states_path and protein_links_path must be supplied together")
        for field in ("protein_states_path", "protein_links_path", "structure_manifest_path"):
            path = getattr(self, field)
            if path is not None:
                if not path.is_file():
                    raise ValueError(f"{field} not found: {path}")
                setattr(self, field, path.resolve())
        if self.complex_pdb_path is not None:
            if self.protein_pdb_path is not None:
                raise ValueError(
                    "Provide either complex_pdb_path OR protein_pdb_path+ligand_path, not both."
                )
            if not self.complex_pdb_path.exists():
                raise ValueError(f"complex_pdb_path not found: {self.complex_pdb_path}")
            if logical_suffix(self.complex_pdb_path) != ".pdb":
                raise ValueError("complex_pdb_path must be a .pdb file.")
        else:
            if self.protein_pdb_path is None or self.ligand_path is None:
                raise ValueError(
                    "When complex_pdb_path is not provided, protein_pdb_path and ligand_path are required."
                )
            if not self.protein_pdb_path.exists():
                raise ValueError(f"protein_pdb_path not found: {self.protein_pdb_path}")
            if logical_suffix(self.protein_pdb_path) != ".pdb":
                raise ValueError("protein_pdb_path must be a .pdb file.")
            if not self.ligand_path.exists():
                raise ValueError(f"ligand_path not found: {self.ligand_path}")
        if self.ligand_path is None:
            raise ValueError("ligand_path is required as authoritative chemistry even with complex_pdb_path; PDB-only ligand perception is unsupported")
        if not self.ligand_path.is_file():
            raise ValueError(f"ligand_path not found: {self.ligand_path}")
        if logical_suffix(self.ligand_path) not in {".sdf", ".sd", ".mol", ".mol2"}:
            raise ValueError("ligand_path must supply an authoritative SDF, MOL, or MOL2 graph")
        if self.input_system_kind == "pocket_hydrated":
            if self.structure_manifest_path is None or self.complex_pdb_path is None:
                raise ValueError("Pocket-hydrated input requires complex_pdb_path and structure_manifest_path")
        elif self.structure_manifest_path is not None:
            raise ValueError("structure_manifest_path requires input_system_kind='pocket_hydrated'")
        if self.openbpmd_script_path is not None and not self.openbpmd_script_path.exists():
            raise ValueError(f"openbpmd_script_path not found: {self.openbpmd_script_path}")
        if not (1 <= len(self.lig_resname) <= 3 and self.lig_resname.isascii() and self.lig_resname.isalnum()):
            raise ValueError("lig_resname must contain one to three ASCII letters or digits.")
        # Normalize to absolute paths at submission time so Slurm execution
        # does not reinterpret relative paths from the run directory.
        if self.complex_pdb_path is not None:
            self.complex_pdb_path = self.complex_pdb_path.resolve()
        if self.protein_pdb_path is not None:
            self.protein_pdb_path = self.protein_pdb_path.resolve()
        if self.ligand_path is not None:
            self.ligand_path = self.ligand_path.resolve()
        if self.openbpmd_script_path is not None:
            self.openbpmd_script_path = self.openbpmd_script_path.resolve()
        return self

    @classmethod
    def example_dict(cls) -> dict[str, Any]:
        example = super().example_dict()
        example.update(
            {
                "complex_pdb_path": "complex.pdb",
                "lig_resname": "MOL",
                "ligand_path": "ligand.sdf",
                "ligand_net_charge": None,
                "input_system_kind": "dry",
                "structure_manifest_path": None,
                "hydrogen_policy": "preserve",
                "solvent_padding_angstrom": 10.0,
                "ionic_strength_molar": 0.0,
                "openbpmd_script_path": None,
                "nreps": 10,
                "hill_height": 0.05,
                "deposit_interval_ps": 1.0,
                "log_sync_interval_seconds": 30,
                "output_dir_name": "output",
                "analysis_dir_name": "analysis",
            }
        )
        return example


class OpenBPMDWorkflow(Workflow):
    """Workflow orchestration for OpenBPMD."""

    tool_name = "openbpmd"
    section = "md"

    def __init__(self, config: OpenBPMDConfig, **_compat):
        self.config = config

    def _default_run_directory(self, job_id: str) -> Path:
        if self.config.run_directory:
            return Path(self.config.run_directory)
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

    @reported_workflow(__name__.split(".")[0])
    def run(self, job: Job, context: RuntimeContext | None = None) -> Result:
        run_dir = (job.run_directory or self._default_run_directory(job.id)).resolve()
        context = context or context_from_job(job)
        run_dir.mkdir(parents=True, exist_ok=True)
        results_dir = run_dir / "results"
        results_dir.mkdir(parents=True, exist_ok=True)
        work_root = invoke_with_optional_context(self._resolve_work_root, run_dir, context=context)
        work_root.mkdir(parents=True, exist_ok=True)
        prep_dir = work_root / "prep"
        prep_dir.mkdir(parents=True, exist_ok=True)
        output_work_dir, output_dir = self._resolve_output_dirs(work_root, run_dir, results_dir)
        output_work_dir.mkdir(parents=True, exist_ok=True)
        analysis_dir = results_dir / self.config.analysis_dir_name
        analysis_dir.mkdir(parents=True, exist_ok=True)
        stdout_path = run_dir / "stdout.log"
        stderr_path = run_dir / "stderr.log"
        scratch_stdout_path = work_root / "stdout.log"
        scratch_stderr_path = work_root / "stderr.log"
        scratch_progress_path = work_root / "progress.json"
        progress_path = results_dir / "progress.json"
        scratch_stdout_path.touch(exist_ok=True)
        scratch_stderr_path.touch(exist_ok=True)
        text_sync = LogSync(
            sources=[scratch_stdout_path, scratch_stderr_path],
            destinations=[stdout_path, stderr_path],
            interval_seconds=self.config.log_sync_interval_seconds,
        )
        progress_sync = LogSync(
            sources=[scratch_progress_path],
            destinations=[results_dir / "openbpmd_progress_legacy.json"],
            interval_seconds=self.config.log_sync_interval_seconds,
            atomic=True,
        )
        text_sync.__enter__()
        progress_sync.__enter__()

        started_at = datetime.now().astimezone()
        job.started_at = started_at
        update_status(job.id, JobStatus.RUNNING, started_at=started_at, registry_path=self.config.registry_path)

        try:
            self._write_progress(
                scratch_progress_path,
                stage="preprocessing",
                summary="preparing the OpenBPMD system",
            )
            if work_root != run_dir:
                self._append_stdout_message(
                    scratch_stdout_path,
                    f"[openbpmd] Using scratch work root: {work_root}",
                )
            structure_path, topology_path = self._preprocess_system(
                prep_dir,
                work_root,
                scratch_stdout_path,
                scratch_stderr_path,
            )
            self._write_progress(
                scratch_progress_path,
                stage="production",
                summary=f"starting {self.config.nreps} OpenBPMD replica(s)",
                replicas_total=self.config.nreps,
                replicas_completed=0,
            )
            invoke_with_optional_context(
                self._run_openbpmd,
                structure_path,
                topology_path,
                output_work_dir,
                work_root,
                scratch_stdout_path,
                scratch_stderr_path,
                scratch_progress_path,
                context=context,
            )
            report_stage("analysis", summary="Averaging replica scores and generating plots")
            analysis_payload = self._run_averaged_analysis(output_work_dir, analysis_dir)
            self._write_progress(
                scratch_progress_path,
                stage="completed",
                summary=f"completed {self.config.nreps} OpenBPMD replica(s)",
                replicas_total=self.config.nreps,
                replicas_completed=self.config.nreps,
            )
            summary = {
                "job_id": job.id,
                "tool_name": self.tool_name,
                "status": JobStatus.COMPLETED.value,
                "lig_resname": self.config.lig_resname,
                "nreps": self.config.nreps,
                "hill_height": self.config.hill_height,
                "deposit_interval_ps": self.config.deposit_interval_ps,
                "analysis": analysis_payload,
                "scientific_validation": analysis_payload.get("scientific_validation", "unverified"),
            }
            results_json = results_dir / "results.json"
            results_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
            result_obj = Result(
                job_id=job.id,
                tool_name=self.tool_name,
                status=JobStatus.COMPLETED,
                metrics={
                    "replicas_detected": int(analysis_payload.get("replicas_detected", 0)),
                    **{
                        key: float(analysis_payload[source])
                        for key, source in (("comp_score", "CompScore"), ("pose_score", "PoseScore"), ("contact_score", "ContactScore"))
                        if source in analysis_payload and analysis_payload[source] is not None
                        and math.isfinite(float(analysis_payload[source]))
                    },
                },
                paths={
                    "results_json": results_json,
                    "simulation_output_dir": output_dir,
                    "analysis_dir": analysis_dir,
                    "stdout_log": stdout_path,
                    "stderr_log": stderr_path,
                    "progress_snapshot": progress_path,
                },
                extra={"analysis": analysis_payload, "scientific_validation": analysis_payload.get("scientific_validation", "unverified")},
            )
        except Exception as exc:
            logger.exception("OpenBPMD workflow failed for job %s", job.id)
            error_payload = {
                "job_id": job.id,
                "tool_name": self.tool_name,
                "status": JobStatus.FAILED.value,
                "error": str(exc),
            }
            results_json = results_dir / "results.json"
            results_json.write_text(json.dumps(error_payload, indent=2), encoding="utf-8")
            result_obj = Result(
                job_id=job.id,
                tool_name=self.tool_name,
                status=JobStatus.FAILED,
                metrics={"error": str(exc)},
                paths={
                    "results_json": results_json,
                    "stdout_log": stdout_path,
                    "stderr_log": stderr_path,
                    "progress_snapshot": progress_path,
                },
                extra={},
            )
        finally:
            progress_sync.__exit__(None, None, None)
            text_sync.__exit__(None, None, None)
            runtime_saved = True
            try:
                if output_work_dir != output_dir:
                    if output_dir.exists():
                        shutil.rmtree(output_dir)
                    self._copytree_with_metadata_fallback(output_work_dir, output_dir)
                    self._verify_retained_tree(output_work_dir, output_dir, kind="runtime")
                result_obj.paths["simulation_output_dir"] = output_dir
            except OSError as exc:
                runtime_saved = False
                result_obj.paths["simulation_output_dir"] = output_work_dir
                result_obj.status = JobStatus.FAILED
                result_obj.metrics["error"] = f"{result_obj.metrics.get('error', '')}; runtime copy failed: {exc}".lstrip("; ")
                logger.exception("Could not retain runtime output; preserving work directory %s", work_root)
            runtime_summary = Path(result_obj.paths["simulation_output_dir"]) / "runtime_summary.json"
            if runtime_summary.is_file():
                result_obj.paths["runtime_summary"] = runtime_summary
            preparation_saved = True
            preparation_target = results_dir / "preparation"
            try:
                self._copytree_with_metadata_fallback(prep_dir, preparation_target)
                self._verify_retained_tree(prep_dir, preparation_target, kind="preparation")
                result_obj.paths["preparation_dir"] = preparation_target
            except OSError as exc:
                preparation_saved = False
                result_obj.paths["preparation_dir"] = prep_dir
                result_obj.status = JobStatus.FAILED
                result_obj.metrics["error"] = f"{result_obj.metrics.get('error', '')}; preparation copy failed: {exc}".lstrip("; ")
                logger.exception("Could not retain preparation; preserving work directory %s", work_root)
            preparation_summary = Path(result_obj.paths["preparation_dir"]) / "preparation_summary.json"
            if preparation_summary.is_file():
                result_obj.paths["preparation_summary"] = preparation_summary
            validation_source = prep_dir / "structure_validation"
            validation_saved = True
            if validation_source.exists():
                validation_target = results_dir / "structure_validation"
                try:
                    self._copytree_with_metadata_fallback(validation_source, validation_target)
                    self._verify_retained_tree(validation_source, validation_target, kind="validation")
                    result_obj.paths["structure_validation"] = validation_target
                except OSError:
                    validation_saved = False
                    # Diagnostic retention must not discard a valid calculation.
                    logger.exception("Could not retain structure validation; preserving work directory %s", work_root)
                    result_obj.paths["structure_validation"] = validation_source
            if runtime_saved and preparation_saved and validation_saved and work_root != run_dir and work_root.exists():
                shutil.rmtree(work_root, ignore_errors=True)

        # Copy-back can turn a successful protocol into a failed job. Keep both
        # human-readable and canonical records consistent with that final status.
        final_summary = json.loads(results_json.read_text(encoding="utf-8"))
        final_summary["status"] = result_obj.status.value
        if result_obj.status is JobStatus.FAILED:
            final_summary["error"] = result_obj.metrics.get("error", "Output retention failed")
        results_json.write_text(json.dumps(final_summary, indent=2), encoding="utf-8")
        result_obj.save(results_dir / "result_record.json")
        job.status = result_obj.status
        job.finished_at = datetime.now().astimezone()
        job.save_metadata(run_dir / "metadata.json")
        update_status(job.id, result_obj.status, finished_at=job.finished_at, registry_path=self.config.registry_path)
        return result_obj

    def _copytree_with_metadata_fallback(self, source_dir: Path, target_dir: Path) -> None:
        """Retain bytes without metadata operations (legacy helper name)."""
        self._copytree_without_metadata(source_dir, target_dir)

    @staticmethod
    def _verify_retained_tree(
        source_dir: Path, target_dir: Path, *, kind: str = "retained"
    ) -> None:
        """Verify bytes before deleting any source evidence."""
        if not source_dir.is_dir():
            raise FileNotFoundError(source_dir)
        missing = [
            path.relative_to(source_dir)
            for path in source_dir.rglob("*")
            if path.is_file() and (
                not (target_dir / path.relative_to(source_dir)).is_file()
                or sha256_file(path) != sha256_file(target_dir / path.relative_to(source_dir))
            )
        ]
        if missing:
            raise OSError(f"Incomplete {kind} copy: {missing}")

    @staticmethod
    def _copytree_without_metadata(source_dir: Path, target_dir: Path) -> None:
        """Merge file bytes, including empty directories, without chmod/copystat."""
        if not source_dir.is_dir():
            raise FileNotFoundError(source_dir)
        if source_dir.resolve() == target_dir.resolve():
            return
        target_dir.mkdir(parents=True, exist_ok=True)
        for path in source_dir.rglob("*"):
            rel = path.relative_to(source_dir)
            target = target_dir / rel
            if path.is_dir():
                target.mkdir(parents=True, exist_ok=True)
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(path, target)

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

    def _preprocess_system(self, prep_dir: Path, work_dir: Path, stdout_path: Path, stderr_path: Path) -> tuple[Path, Path]:
        from .preparation import prepare_system

        return prepare_system(self.config, prep_dir, self._run_command, stdout_path, stderr_path)

    def _run_openbpmd(
        self,
        structure_path: Path,
        topology_path: Path,
        output_dir: Path,
        work_dir: Path,
        stdout_path: Path,
        stderr_path: Path,
        progress_path: Path | None = None,
        context: RuntimeContext | None = None,
    ) -> None:
        context = context or context_from_job(
            Job(id="openbpmd-runtime", tool_name=self.tool_name, run_directory=work_dir)
        )
        python_exec = self._resolve_python_executable(context)
        script_path = self._resolve_openbpmd_script_path()
        command = [
            python_exec,
            str(script_path),
            "-s",
            str(structure_path.resolve()),
            "-p",
            str(topology_path.resolve()),
            "-o",
            str(output_dir.resolve()),
            "-lig_resname",
            self.config.lig_resname,
            "-nreps",
            str(self.config.nreps),
            "-hill_height",
            str(self.config.hill_height),
            "--deposit_interval_ps",
            str(self.config.deposit_interval_ps),
        ]
        if progress_path is None:
            # Preserve the established command-runner seam for callers and tests
            # that invoke this helper directly.
            self._run_command(command, work_dir, stdout_path, stderr_path)
        else:
            self._run_openbpmd_command(
                command,
                work_dir,
                stdout_path,
                stderr_path,
                progress_path=progress_path,
                output_dir=output_dir,
            )

        if self.config.openbpmd_script_path is None:
            from .scoring import POLICY, verify_replica
            runtime = json.loads((output_dir / 'runtime_summary.json').read_text())
            if runtime.get('policy') != POLICY or runtime.get('status') != 'completed':
                raise ValueError('Bundled OpenBPMD did not publish a verified runtime contract')
            for idx in range(self.config.nreps):
                verify_replica(output_dir / f'rep_{idx}')
        else:
            logger.warning('Custom OpenBPMD script: scientific results are unverified')

    def _resolve_python_executable(self, context: RuntimeContext | None = None) -> str:
        context = context or context_from_job(
            Job(id="openbpmd-runtime", tool_name=self.tool_name, run_directory=Path.cwd())
        )
        if context.allocated_runtime:
            return sys.executable
        return "python"

    def _resolve_openbpmd_script_path(self) -> Path:
        configured_raw = self.config.openbpmd_script_path
        if configured_raw is not None:
            configured = Path(configured_raw)
            if configured.exists():
                return configured.resolve()
        else:
            configured = Path("<unset>")
        runtime_vendor = Path(__file__).resolve().parent / "vendor" / "openbpmd.py"
        if runtime_vendor.exists():
            if configured_raw is not None:
                logger.warning(
                    "Configured openbpmd_script_path not found at runtime (%s); using vendored script at %s.",
                    configured,
                    runtime_vendor,
                )
            return runtime_vendor
        raise RuntimeError(
            "openbpmd.py not found. Checked configured path "
            f"'{configured}' and runtime vendor path '{runtime_vendor}'."
        )

    def _run_averaged_analysis(self, output_dir: Path, analysis_dir: Path) -> dict[str, Any]:
        rep_dirs = sorted([path for path in output_dir.glob("rep_*") if path.is_dir()])
        if not rep_dirs:
            raise RuntimeError(f"No replica directories found in {output_dir}")

        comp_rows: list[list[float]] = []
        pose_rows: list[list[float]] = []
        contact_rows: list[list[float]] = []
        for rep_dir in rep_dirs:
            bpm_csv = rep_dir / "bpm_results.csv"
            if not bpm_csv.exists():
                continue
            comp: list[float] = []
            pose: list[float] = []
            contact: list[float] = []
            with bpm_csv.open("r", encoding="utf-8") as handle:
                reader = csv.DictReader(handle)
                for row in reader:
                    comp.append(float(row["CompScore"]))
                    pose.append(float(row["PoseScore"]))
                    contact.append(float(row["ContactScore"]))
            if comp and pose and contact:
                comp_rows.append(comp)
                pose_rows.append(pose)
                contact_rows.append(contact)

        if not comp_rows:
            raise RuntimeError("No bpm_results.csv data found for averaged analysis.")

        from .scoring import aggregate, verify_replica, POLICY
        import numpy as np

        if len(comp_rows) != self.config.nreps or len({len(r) for r in comp_rows}) != 1:
            raise ValueError("OpenBPMD requires all replicas with identical frame counts")
        n_frames = len(comp_rows[0])
        scientific_validation = 'unverified'
        physical_times = None
        runtime_path = output_dir / 'runtime_summary.json'
        runtime = json.loads(runtime_path.read_text()) if runtime_path.exists() else {}
        if self.config.openbpmd_script_path is None and runtime.get('policy') == POLICY:
            if runtime.get('status') != 'completed':
                raise ValueError('Bundled OpenBPMD runtime is incomplete')
            manifests = [verify_replica(p) for p in rep_dirs]
            mappings = [m['frame_steps'] for m in manifests]
            timesteps = [m['timestep_ps'] for m in manifests]
            if any(m != mappings[0] for m in mappings) or len(mappings[0]) != n_frames or len(set(timesteps)) != 1:
                raise ValueError('OpenBPMD replicas have incompatible engine timelines')
            physical_times = [v * timesteps[0] / 1000 for v in mappings[0]]
            scientific_validation = 'verified'
        else:
            logger.warning('OpenBPMD custom or missing producer contract: scientific_validation=unverified')
        pooled = aggregate([np.column_stack(row) for row in zip(comp_rows, pose_rows, contact_rows)])

        timeseries_path = analysis_dir / "multi_rep_timeseries.csv"
        with timeseries_path.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(
                handle,
                fieldnames=[
                    "frame",
                    "time_ns",
                    "CompScoreMean",
                    "CompScoreSD",
                    "PoseScoreMean",
                    "PoseScoreSD",
                    "ContactScoreMean",
                    "ContactScoreSD",
                ],
            )
            writer.writeheader()
            time_step = 10.0 / max(n_frames, 1)
            for frame in range(n_frames):
                comp_vals = [row[frame] for row in comp_rows]
                pose_vals = [row[frame] for row in pose_rows]
                contact_vals = [row[frame] for row in contact_rows]
                writer.writerow(
                    {
                        "frame": frame,
                        "time_ns": round(physical_times[frame], 6) if physical_times is not None else round((frame + 1) * time_step, 6),
                        "CompScoreMean": mean(comp_vals),
                        "CompScoreSD": pstdev(comp_vals),
                        "PoseScoreMean": mean(pose_vals),
                        "PoseScoreSD": pstdev(pose_vals),
                        "ContactScoreMean": mean(contact_vals),
                        "ContactScoreSD": pstdev(contact_vals),
                    }
                )

        summary = {
            **pooled,
            "replicas_detected": len(comp_rows),
            "frames_per_replica": n_frames,
            "scientific_validation": scientific_validation,
        }
        summary_path = analysis_dir / "results.csv"
        with summary_path.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(summary.keys()))
            writer.writeheader()
            writer.writerow(summary)

        self._write_multi_rep_plots(
            analysis_dir=analysis_dir,
            n_frames=n_frames,
            comp_rows=comp_rows,
            pose_rows=pose_rows,
            contact_rows=contact_rows,
        )
        return summary

    def _write_multi_rep_plots(
        self,
        analysis_dir: Path,
        n_frames: int,
        comp_rows: list[list[float]],
        pose_rows: list[list[float]],
        contact_rows: list[list[float]],
    ) -> None:
        try:
            import matplotlib

            matplotlib.use("Agg")
            import matplotlib.pyplot as plt
        except Exception as exc:  # noqa: BLE001
            raise RuntimeError("matplotlib is required to generate OpenBPMD analysis plots.") from exc

        times = [((idx + 1) * 10.0 / max(n_frames, 1)) for idx in range(n_frames)]
        comp_mean = [mean([row[i] for row in comp_rows]) for i in range(n_frames)]
        comp_sd = [pstdev([row[i] for row in comp_rows]) for i in range(n_frames)]
        pose_mean = [mean([row[i] for row in pose_rows]) for i in range(n_frames)]
        contact_mean = [mean([row[i] for row in contact_rows]) for i in range(n_frames)]

        fig, ax = plt.subplots(figsize=(7.2, 4.0))
        ax.set_title(f"CompScore from {len(comp_rows)} repeats")
        ax.plot(times, comp_mean, color="blue")
        lower = [m - s for m, s in zip(comp_mean, comp_sd, strict=False)]
        upper = [m + s for m, s in zip(comp_mean, comp_sd, strict=False)]
        ax.fill_between(times, lower, upper, color="blue", alpha=0.3, linewidth=0)
        ax.set_xlabel("time(ns)")
        ax.set_ylabel("CompScore")
        ax.set_ylim(-5, 5)
        fig.tight_layout()
        fig.savefig(analysis_dir / "multi_rep_CompScore.png", facecolor="w")
        plt.close(fig)

        fig, ax = plt.subplots(figsize=(7.2, 4.0))
        ax.set_title(f"PoseScore from {len(pose_rows)} repeats")
        ax.plot(times, pose_mean, color="darkorange")
        ax.set_xlabel("time(ns)")
        ax.set_ylabel("PoseScore")
        ax.set_ylim(0, 5)
        fig.tight_layout()
        fig.savefig(analysis_dir / "multi_rep_PoseScore.png", facecolor="w")
        plt.close(fig)

        fig, ax = plt.subplots(figsize=(7.2, 4.0))
        ax.set_title(f"ContactScore from {len(contact_rows)} repeats")
        ax.plot(times, contact_mean, color="green")
        ax.set_xlabel("time(ns)")
        ax.set_ylabel("ContactScore")
        ax.set_ylim(-0.1, 1.1)
        fig.tight_layout()
        fig.savefig(analysis_dir / "multi_rep_ContactScore.png", facecolor="w")
        plt.close(fig)

    @staticmethod
    def _split_complex_pdb(complex_pdb: Path, lig_resname: str, protein_out: Path, ligand_out: Path) -> None:
        structure = read_pdb(complex_pdb)
        ligand_indices = [a.identity.index for a in structure.atoms
                          if structure.residues[a.identity.residue_index].name == lig_resname]
        ligand_set = set(ligand_indices)
        protein_indices = [a.identity.index for a in structure.atoms if a.identity.index not in ligand_set]
        if not protein_indices:
            raise RuntimeError(f"No protein atoms found in complex file: {complex_pdb}")
        if not ligand_indices:
            raise RuntimeError(
                f"No ligand ATOM/HETATM records with residue name '{lig_resname}' "
                f"found in complex file: {complex_pdb}"
            )
        for index in ligand_indices:
            structure.atoms[index].record = "HETATM"
        write_pdb_subset(structure, protein_out, protein_indices, preserve_box=True)
        write_pdb_subset(structure, ligand_out, ligand_indices)

    def _prepare_ligand_mol2(
        self,
        source_path: Path,
        target_mol2: Path,
        prep_dir: Path,
        run_dir: Path,
        stdout_path: Path,
        stderr_path: Path,
    ) -> None:
        suffix = source_path.suffix.lower()
        if suffix == ".mol2":
            shutil.copyfile(source_path, target_mol2)
            return
        input_format = self._infer_antechamber_input_format(source_path)
        input_path = source_path
        if input_format is None:
            mol = self._load_rdkit_mol(source_path)
            if mol.GetNumConformers() < 1:
                raise ValueError("ligand_path must contain 3D coordinates (no conformer found).")
            rdkit_mol = prep_dir / "ligand_input.mol"
            try:
                from rdkit import Chem
            except Exception as exc:  # noqa: BLE001
                raise RuntimeError("RDKit is required for ligand file conversion.") from exc
            try:
                Chem.MolToMolFile(mol, str(rdkit_mol))
            except Exception as exc:  # noqa: BLE001
                raise RuntimeError(f"Failed to convert ligand to MOL with RDKit: {source_path}") from exc
            if not rdkit_mol.exists():
                raise RuntimeError(f"Failed to convert ligand to MOL with RDKit: {source_path}")
            input_path = rdkit_mol
            input_format = "mdl"
        self._convert_to_mol2_with_antechamber(
            input_path=input_path,
            input_format=input_format,
            ligand_mol2=target_mol2,
            run_dir=run_dir,
            stdout_path=stdout_path,
            stderr_path=stderr_path,
        )

    def _convert_to_mol2_with_antechamber(
        self,
        input_path: Path,
        input_format: str,
        ligand_mol2: Path,
        run_dir: Path,
        stdout_path: Path,
        stderr_path: Path,
    ) -> None:
        self._run_command(
            [
                "antechamber",
                "-i",
                str(input_path),
                "-fi",
                input_format,
                "-o",
                str(ligand_mol2),
                "-fo",
                "mol2",
                "-at",
                "gaff2",
                "-s",
                "2",
            ],
            run_dir,
            stdout_path,
            stderr_path,
        )

    @staticmethod
    def _infer_antechamber_input_format(path: Path) -> str | None:
        mapping = {
            ".sdf": "sdf",
            ".sd": "sdf",
            ".mol": "mdl",
            ".pdb": "pdb",
        }
        return mapping.get(path.suffix.lower())

    @staticmethod
    def _load_rdkit_mol(path: Path):
        try:
            from rdkit import Chem
        except Exception as exc:  # noqa: BLE001
            raise RuntimeError("RDKit is required for ligand file conversion.") from exc

        suffix = path.suffix.lower()
        if suffix in {".sdf", ".sd"}:
            supplier = Chem.SDMolSupplier(str(path), removeHs=False)
            mol = next((m for m in supplier if m is not None), None)
        elif suffix == ".mol":
            mol = Chem.MolFromMolFile(str(path), removeHs=False)
        elif suffix == ".mol2":
            mol = Chem.MolFromMol2File(str(path), removeHs=False)
        elif suffix == ".pdb":
            mol = Chem.MolFromPDBFile(str(path), removeHs=False)
        else:
            raise ValueError(
                f"Unsupported ligand format for RDKit conversion: {path.suffix}. "
                "Use .pdb/.sdf/.mol/.mol2 or provide pre-converted PDB."
            )
        if mol is None:
            raise ValueError(f"Failed to parse ligand structure with RDKit: {path}")
        return mol

    def _run_command(self, command: list[str], cwd: Path, stdout_path: Path, stderr_path: Path) -> None:
        result = subprocess.run(command, cwd=cwd.resolve(), capture_output=True, text=True, check=False)
        with stdout_path.open("a", encoding="utf-8") as out:
            out.write(f"$ {' '.join(command)}\n")
            if result.stdout:
                out.write(result.stdout)
            out.write("\n")
        with stderr_path.open("a", encoding="utf-8") as err:
            if result.stderr:
                err.write(f"$ {' '.join(command)}\n")
                err.write(result.stderr)
                err.write("\n")
        if result.returncode != 0:
            stderr_tail = "\n".join((result.stderr or "").strip().splitlines()[-20:])
            stdout_tail = "\n".join((result.stdout or "").strip().splitlines()[-20:])
            details: list[str] = [f"Command failed ({result.returncode}): {' '.join(command)}"]
            if stderr_tail:
                details.append(f"stderr (tail):\n{stderr_tail}")
            elif stdout_tail:
                details.append(f"stdout (tail):\n{stdout_tail}")
            raise RuntimeError("\n".join(details))

    def _run_openbpmd_command(
        self,
        command: list[str],
        cwd: Path,
        stdout_path: Path,
        stderr_path: Path,
        *,
        progress_path: Path,
        output_dir: Path,
    ) -> None:
        """Run OpenBPMD with continuous output and best-effort progress snapshots."""
        from caddforge.core.engine_progress import EngineProgressReader
        from caddforge.core.processes import run_streaming

        from .progress import INTERVAL_ENV, INVOCATION_ENV, PATH_ENV

        started = time.monotonic()
        invocation = uuid4().hex
        telemetry = progress_path.with_name(f"openbpmd-engine-{invocation}.jsonl")
        reporter = current_reporter()
        reader = EngineProgressReader(telemetry, invocation, reporter) if reporter is not None else None
        env = {
            **os.environ, PATH_ENV: str(telemetry.resolve()), INVOCATION_ENV: invocation,
            INTERVAL_ENV: str(self.config.progress_update_interval_seconds),
        }
        last_legacy_poll = -math.inf

        def poll() -> None:
            nonlocal last_legacy_poll
            if reader is not None:
                reader.poll()
            now = time.monotonic()
            if now - last_legacy_poll < min(10, self.config.progress_update_interval_seconds):
                return
            last_legacy_poll = now
            payload = self._replica_progress(output_dir)
            payload["elapsed_seconds"] = time.monotonic() - started
            self._write_progress(progress_path, _stages=reader is None or not reader.active, **payload)

        with stdout_path.open("a", encoding="utf-8") as out:
            out.write(f"$ {' '.join(command)}\n")
            out.flush()
        result = run_streaming(command, cwd=cwd, stdout_path=stdout_path, stderr_path=stderr_path,
                               env=env, on_poll=poll)
        return_code = result.returncode
        if return_code != 0:
            stderr_tail = self._tail_text(stderr_path, 20)
            stdout_tail = self._tail_text(stdout_path, 20)
            details = [f"Command failed ({return_code}): {' '.join(command)}"]
            if stderr_tail:
                details.append(f"stderr (tail):\n{stderr_tail}")
            elif stdout_tail:
                details.append(f"stdout (tail):\n{stdout_tail}")
            raise RuntimeError("\n".join(details))

    def _replica_progress(self, output_dir: Path) -> dict[str, Any]:
        completed = 0
        current: int | None = None
        current_progress: float | None = None
        remaining_time: str | None = None
        speed: str | None = None
        for index in range(self.config.nreps):
            replica_dir = output_dir / f"rep_{index}"
            if (replica_dir / "bpm_results.csv").is_file():
                completed += 1
                continue
            if replica_dir.is_dir() and current is None:
                current = index
                log_path = replica_dir / "sim_log.csv"
                try:
                    row = self._last_simulation_row(log_path)
                    if row:
                        current_progress = self._first_float(
                            row,
                            "Progress (%)",
                            "Progress",
                        )
                        remaining_time = row.get("Time Remaining") or row.get("Remaining Time")
                        speed = row.get("Speed (ns/day)") or row.get("Speed")
                except (OSError, ValueError, csv.Error):
                    pass
        if completed >= self.config.nreps:
            stage = "analysis"
            summary = f"all {self.config.nreps} replicas completed; analysing scores"
        elif current is None:
            stage = "production"
            summary = f"waiting for replica {completed + 1}/{self.config.nreps}"
        else:
            progress_text = (
                f", {current_progress:.1f}%" if current_progress is not None else ""
            )
            stage = "production"
            summary = (
                f"replica {current + 1}/{self.config.nreps}{progress_text}; "
                f"{completed} completed"
            )
        return {
            "stage": stage,
            "summary": summary,
            "replicas_total": self.config.nreps,
            "replicas_completed": completed,
            "current_replica": current,
            "current_replica_progress_percent": current_progress,
            "remaining_time": remaining_time,
            "speed": speed,
        }

    @staticmethod
    def _last_simulation_row(path: Path) -> dict[str, str] | None:
        """Read the latest complete numeric CSV row without rereading a growing log."""
        with path.open("rb") as handle:
            header_bytes = handle.readline()
            header = header_bytes.decode("utf-8").removeprefix("#")
            size = handle.seek(0, 2)
            offset = max(len(header_bytes), size - 65536)
            handle.seek(offset)
            if offset > len(header_bytes):
                handle.readline()
            tail = handle.read(65536).decode("utf-8")
        lines = tail.splitlines(keepends=True)
        if lines and not lines[-1].endswith(("\n", "\r")):
            lines.pop()
        if not lines:
            return None
        return next(csv.DictReader([header, lines[-1]]), None)

    @staticmethod
    def _first_float(row: dict[str, str], *keys: str) -> float | None:
        for key in keys:
            raw = row.get(key)
            if raw is None:
                continue
            try:
                return float(raw.strip().rstrip("%"))
            except ValueError:
                continue
        return None

    @staticmethod
    def _tail_text(path: Path, lines: int) -> str:
        try:
            content = path.read_text(encoding="utf-8", errors="replace")
            return "\n".join(content.splitlines()[-lines:])
        except OSError:
            return ""

    @staticmethod
    def _write_progress(path: Path, *, _stages: bool = True, **payload: Any) -> None:
        """Atomically update a local snapshot without affecting the workflow."""
        reporter = current_reporter()
        if reporter is not None:
            total_replicas = payload.get("replicas_total")
            completed_replicas = payload.get("replicas_completed", 0)
            if isinstance(total_replicas, int) and total_replicas > 0:
                active = int(payload.get("current_replica") is not None)
                reporter.tasks({"COMPLETED": completed_replicas, "RUNNING": active,
                                "PENDING": max(0, total_replicas - completed_replicas - active)}, label="Replicas")
        if not _stages:
            reporter = None
        if reporter is not None:
            name = payload.get("stage", "execution")
            replica = payload.get("current_replica")
            percent = payload.get("current_replica_progress_percent")
            if percent is not None and (not math.isfinite(percent) or not 0 <= percent <= 100):
                percent = None
            if replica is not None and name == "production":
                name = f"replica-{replica + 1}/production"
            details = {key: value for key, value in payload.items() if key not in {"stage", "summary", "elapsed_seconds"}}
            if reporter.active_stage is None or reporter.active_stage.stage != name or (percent is not None and reporter.active_stage.total is None):
                reporter.stage(name, 100 if percent is not None else None, unit="percent of replica dynamics",
                               initial=percent or 0, summary=payload.get("summary", ""), **details)
            elif percent is not None and percent >= reporter.active_stage.current:
                reporter.advance(percent, summary=payload.get("summary", ""), **details)
        temporary = path.with_name(f".{path.name}.{uuid4().hex}.tmp")
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            record = {
                "schema_version": 1,
                "tool": "openbpmd",
                "updated_at": datetime.now().astimezone().isoformat(timespec="seconds"),
                **payload,
            }
            temporary.write_text(json.dumps(record, indent=2), encoding="utf-8")
            temporary.replace(path)
        except OSError:
            pass
        finally:
            try:
                temporary.unlink(missing_ok=True)
            except OSError:
                pass

    @staticmethod
    def _append_stdout_message(stdout_path: Path, message: str) -> None:
        with stdout_path.open("a", encoding="utf-8") as handle:
            handle.write(message)
            handle.write("\n")

    def _resolve_work_root(self, run_dir: Path, context: RuntimeContext | None = None) -> Path:
        context = context or context_from_job(
            Job(id="openbpmd-runtime", tool_name=self.tool_name, run_directory=run_dir)
        )
        if not context.allocated_runtime:
            return run_dir
        return context.scratch_subdir(f"caddforge_openbpmd_{run_dir.name}")

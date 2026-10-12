"""Workflow and config for plain OpenMM MD simulations."""

from __future__ import annotations

import contextlib
import errno
import json
import logging
import os
import shutil
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Iterator, Literal
from uuid import uuid4

from pydantic import Field, model_validator

from caddforge.config import BaseConfig
from caddforge.core.artifacts import InputPort
from caddforge.core.compression import logical_suffix
from caddforge.core.execution import (
    BackendOptions,
    build_backend,
    load_result_for_job,
    prepare_runtime_callable,
)
from caddforge.core.job import Job, JobStatus
from caddforge.core.job_registry import record_job, update_status
from caddforge.core.result import Result

from .seed_gen import generate_replica_seeds
from caddforge.core.runtime_context import RuntimeContext, context_from_job, invoke_with_optional_context
from caddforge.core.workflow import Workflow

logger = logging.getLogger(__name__)

CHECKPOINT_NAME = "checkpoint.chk"


class PlainMDConfig(BaseConfig):
    """Validated configuration for plain OpenMM MD workflows."""

    system_pdb_path: Path = Field(
        description="System to simulate in PDB format.",
    )
    molecule_sdf_paths: list[Path] = Field(
        default_factory=list,
        description="Optional SDF files for non-standard molecules that need SMIRNOFF parameterization.",
    )

    ph: float = Field(default=7.4, description="pH used when adding hydrogens.")
    system_preparation_mode: Literal["solvate", "prepared"] = Field(
        default="solvate",
        description="How to prepare the input system before simulation.",
    )
    padding: float = Field(default=1.0, gt=0, description="Solvent box padding in nm.")
    ionic_strength: float = Field(default=0.15, ge=0, description="NaCl ionic strength in molar.")
    prepared_box_margin: float = Field(
        default=0.0,
        ge=0,
        description="Extra margin in nm added on each side of a prepared-system snug box.",
    )
    nonbonded_cutoff: float = Field(default=1.0, gt=0, description="Nonbonded cutoff in nm.")
    barostat: Literal["isotropic", "membrane"] = Field(
        default="isotropic",
        description="Pressure-coupling barostat mode.",
    )
    pressure: float = Field(default=1.0, gt=0, description="Pressure in bar.")
    membrane_surface_tension: float = Field(
        default=0.0,
        description="Membrane surface tension in bar*nm when using the membrane barostat.",
    )
    membrane_xy_mode: Literal["isotropic", "anisotropic"] = Field(
        default="isotropic",
        description="How the membrane barostat scales the X/Y axes.",
    )
    membrane_z_mode: Literal["free", "fixed", "constant_volume"] = Field(
        default="free",
        description="How the membrane barostat scales the Z axis.",
    )
    barostat_frequency: int = Field(
        default=25,
        gt=0,
        description="Frequency in MD steps for attempted Monte Carlo barostat moves.",
    )
    temperature: float = Field(default=300.0, gt=0, description="Simulation temperature in K.")
    step_size_fs: int = Field(default=4, gt=0, description="Integrator time step in fs.")
    simulation_time_ns: float = Field(default=1.0, gt=0, description="Simulation time in ns.")

    trajectory_filename: str = Field(default="traj.xtc", description="Trajectory filename.")
    report_interval: int = Field(default=10000, gt=0, description="Reporter interval in MD steps.")
    checkpoint_interval: int = Field(default=5000, gt=0, description="Checkpoint interval in MD steps.")
    output_dir_name: str = Field(default="output", description="Directory under results/ for MD outputs.")

    forcefields: list[str] = Field(
        default_factory=list,
        description="OpenMM force fields. Defaults to Amber ff14SB/TIP3P plus phospho/multivalent ion XMLs.",
    )
    seed: int | None = Field(default=None, description="Optional random seed.")
    repeats: int = Field(default=1, ge=1, description="Number of independent simulation replicas to run with distinct seeds.")
    checkpoint_path: Path | None = Field(default=None, description="Optional checkpoint used to resume.")
    original_trajectory_path: Path | None = Field(
        default=None,
        description="Optional trajectory to copy into the job output directory before appending on checkpoint resume.",
    )
    max_restarts: int = Field(
        default=10,
        ge=0,
        description="Maximum checkpoint restarts after runtime failures.",
    )

    @model_validator(mode="before")
    @classmethod
    def _coerce_molecule_paths(cls, data: Any) -> Any:
        if not isinstance(data, dict):
            return data
        molecule_paths = data.get("molecule_sdf_paths")
        if molecule_paths is None:
            data["molecule_sdf_paths"] = []
        elif isinstance(molecule_paths, (str, Path)):
            data["molecule_sdf_paths"] = [molecule_paths]
        return data

    @model_validator(mode="after")
    def _validate_inputs(self) -> "PlainMDConfig":
        if not self.system_pdb_path.exists():
            raise ValueError(f"system_pdb_path not found: {self.system_pdb_path}")
        if logical_suffix(self.system_pdb_path) != ".pdb":
            raise ValueError("system_pdb_path must be a .pdb file.")
        for molecule_path in self.molecule_sdf_paths:
            if not molecule_path.exists():
                raise ValueError(f"molecule_sdf_paths entry not found: {molecule_path}")
            if logical_suffix(molecule_path) not in {".sdf", ".sd"}:
                raise ValueError("molecule_sdf_paths entries must be .sdf files.")
        if self.checkpoint_path is not None and not self.checkpoint_path.exists():
            raise ValueError(f"checkpoint_path not found: {self.checkpoint_path}")
        if self.original_trajectory_path is not None and not self.original_trajectory_path.exists():
            raise ValueError(f"original_trajectory_path not found: {self.original_trajectory_path}")
        if not self.trajectory_filename.strip():
            raise ValueError("trajectory_filename must not be empty.")
        if Path(self.trajectory_filename).name != self.trajectory_filename:
            raise ValueError("trajectory_filename must be a filename, not a path.")
        if not self.output_dir_name.strip():
            raise ValueError("output_dir_name must not be empty.")

        # Normalize at submission time so Slurm execution does not reinterpret
        # relative inputs from the generated run directory.
        self.system_pdb_path = self.system_pdb_path.resolve()
        self.molecule_sdf_paths = [path.resolve() for path in self.molecule_sdf_paths]
        if self.checkpoint_path is not None:
            self.checkpoint_path = self.checkpoint_path.resolve()
        if self.original_trajectory_path is not None:
            self.original_trajectory_path = self.original_trajectory_path.resolve()
        return self

    @classmethod
    def example_dict(cls) -> dict[str, Any]:
        example = super().example_dict()
        example.update(
            {
                "backend": "local",
                "system_pdb_path": "system.pdb",
                "molecule_sdf_paths": ["ligand.sdf", "cofactor.sdf"],
                "ph": 7.4,
                "system_preparation_mode": "solvate",
                "padding": 1.0,
                "ionic_strength": 0.15,
                "prepared_box_margin": 0.0,
                "nonbonded_cutoff": 1.0,
                "barostat": "isotropic",
                "pressure": 1.0,
                "membrane_surface_tension": 0.0,
                "membrane_xy_mode": "isotropic",
                "membrane_z_mode": "free",
                "barostat_frequency": 25,
                "temperature": 300.0,
                "step_size_fs": 4,
                "simulation_time_ns": 1.0,
                "trajectory_filename": "traj.xtc",
                "report_interval": 10000,
                "checkpoint_interval": 5000,
                "output_dir_name": "output",
                "forcefields": [],
                "seed": None,
                "repeats": 1,
                "checkpoint_path": None,
                "original_trajectory_path": None,
                "max_restarts": 10,
            }
        )
        return example


class PlainMDWorkflow(Workflow):
    """Workflow orchestration for plain OpenMM MD simulations."""

    tool_name = "plain-md"
    section = "md"

    def __init__(self, config: PlainMDConfig, **_compat):
        self.config = config
        self._prepared_box_lengths_nm: list[float] | None = None

    def _default_run_directory(self, job_id: str) -> Path:
        if self.config.run_directory:
            return Path(self.config.run_directory)
        date_folder = datetime.now().astimezone().date().isoformat()
        return Path("runs") / date_folder / job_id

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

    def submit_prepared_job(
        self,
        job: Job,
        *,
        emit=None,
        submission_cwd: Path | None = None,
        local_async: bool = False,
        backend_options: BackendOptions | None = None,
        runtime_input_ports: tuple[InputPort, ...] = (),
    ) -> Job:
        """Handle job submission, dispatching to replica logic when repeats > 1."""
        if self.config.repeats <= 1:
            return self._submit_single_job(
                job,
                emit=emit,
                submission_cwd=submission_cwd,
                local_async=local_async,
                backend_options=backend_options,
                runtime_input_ports=runtime_input_ports,
            )
        return self._submit_replicas(
            job,
            emit=emit,
            submission_cwd=submission_cwd,
            local_async=local_async,
            backend_options=backend_options,
            runtime_input_ports=runtime_input_ports,
        )

    def _submit_single_job(
        self,
        job: Job,
        *,
        emit=None,
        submission_cwd: Path | None = None,
        local_async: bool = False,
        backend_options: BackendOptions | None = None,
        runtime_input_ports: tuple[InputPort, ...] = (),
    ) -> Job:
        """Standard single-job submission replicating default backend behavior."""
        backend = build_backend(
            job.backend,
            self.config,
            options=backend_options,
            local_async=local_async,
        )
        run_callable = self.run
        submission_callable = getattr(self, "run_submission_job", None)
        if job.backend != "local" and callable(submission_callable):
            run_callable = submission_callable
        run_callable = prepare_runtime_callable(
            run_callable,
            self.config,
            runtime_input_ports,
            backend_name=job.backend,
            slurm_nodes=(backend_options.slurm_nodes if backend_options else None),
        )
        handle = backend.submit(job, run_callable)

        if emit is not None:
            if job.backend == "slurm":
                slurm_id = getattr(handle, "slurm_job_id", None)
                emit(f"Submitted to Slurm as job {slurm_id}")
                emit("Use `caddforge status` and `caddforge logs` to track progress.")
            elif local_async:
                emit("Submitted to local backend in background mode.")
                emit("Use `caddforge status` and `caddforge logs` to track progress.")
            else:
                result = load_result_for_job(job)
                if result is not None:
                    emit(f"Job completed with status {result.status.value}")
                    emit(f"Results: {json.dumps(result.to_dict(), indent=2)}")
        return job

    def _submit_replicas(
        self,
        job: Job,
        *,
        emit=None,
        submission_cwd: Path | None = None,
        local_async: bool = False,
        backend_options: BackendOptions | None = None,
        runtime_input_ports: tuple[InputPort, ...] = (),
    ) -> Job:
        """Submit multiple replica jobs and aggregate results.

        Orchestrates parallel replica submission by generating unique seeds,
        creating per-replica child workflows, submitting them all to the backend,
        then polling (for Slurm) and aggregating results.

        Args:
            job: Parent job that will track all replica children.
            emit: Optional callback for progress messages.
            submission_cwd: Working directory context for submission.
            local_async: Whether to use async local mode.
            backend_options: Backend-specific options.

        Returns:
            Job: The parent job with updated metadata and status.
        """
        run_dir = Path(job.run_directory).resolve()
        seeds = generate_replica_seeds(self.config.seed, self.config.repeats)
        pad_width = len(str(self.config.repeats - 1))

        # Set parent metadata
        job.metadata["job_kind"] = "repeat_parent"
        job.metadata["repeats"] = self.config.repeats
        job.metadata["seeds"] = seeds
        job.metadata["child_job_ids"] = []
        job.save_metadata(run_dir / "metadata.json")
        record_job(job, registry_path=self.config.registry_path)

        # Build backend for child submissions
        backend = build_backend(
            job.backend,
            self.config,
            options=backend_options,
            local_async=local_async,
        )

        child_jobs: list[Job] = []
        handles = []
        failed_submissions: list[dict] = []

        for i, seed in enumerate(seeds):
            replica_dir = run_dir / f"replica_{i:0{pad_width}d}"

            # Deep copy config with per-replica overrides
            child_config = self.config.model_copy(deep=True)
            child_config.seed = seed
            child_config.repeats = 1
            child_config.run_directory = replica_dir
            child_config.registry_path = self.config.registry_path

            child_wf = PlainMDWorkflow(child_config)
            child_job = child_wf.prepare_job()

            # Set child job backend and metadata
            child_job.backend = job.backend
            child_job.metadata["parent_job_id"] = job.id
            child_job.metadata["replica_index"] = i
            child_job.metadata["seed"] = seed
            child_job.save_metadata(replica_dir / "metadata.json")
            record_job(child_job, registry_path=self.config.registry_path)

            try:
                run_callable = prepare_runtime_callable(
                    child_wf.run,
                    child_config,
                    runtime_input_ports,
                    backend_name=job.backend,
                    slurm_nodes=(backend_options.slurm_nodes if backend_options else None),
                )
                handle = backend.submit(child_job, run_callable)
                handles.append(handle)
                child_jobs.append(child_job)
            except Exception as exc:
                logger.error(
                    "Failed to submit replica %d (job %s): %s", i, child_job.id, exc
                )
                failed_submissions.append(
                    {"replica_index": i, "job_id": child_job.id, "error": str(exc)}
                )
                child_job.status = JobStatus.FAILED
                child_job.save_metadata(replica_dir / "metadata.json")
                child_jobs.append(child_job)
                handles.append(None)

            if emit is not None:
                slurm_id = getattr(handles[-1], "slurm_job_id", None) if handles[-1] else None
                emit(f"Replica {i} submitted (job {child_job.id}, slurm={slurm_id})")

        # Record child IDs on parent and mark as running
        job.metadata["child_job_ids"] = [j.id for j in child_jobs]
        if failed_submissions:
            job.metadata["failed_submissions"] = failed_submissions
        job.status = JobStatus.RUNNING
        job.started_at = datetime.now().astimezone()
        job.save_metadata(run_dir / "metadata.json")
        record_job(job, registry_path=self.config.registry_path)

        # For Slurm backend, return immediately — children run asynchronously.
        # Aggregation happens lazily via refresh_repeat_parent_status() when the
        # user queries the parent job and all children have reached terminal status.
        if job.backend == "slurm":
            if emit is not None:
                emit(f"All {len(child_jobs)} replicas submitted to Slurm.")
                emit(f"Parent job: {job.id}")
                emit("Use `caddforge status` and `caddforge logs` to track progress.")
            return job

        # For local backend, results are already available — aggregate now.
        self._aggregate_results(job, child_jobs, seeds, run_dir)
        return job

    def _poll_children(
        self,
        child_jobs: list[Job],
        backend,
        handles: list,
        poll_interval: int = 30,
    ) -> None:
        """Block until all child jobs reach a terminal status.

        Loops until every child job has reached COMPLETED, FAILED, or CANCELLED.
        Skips children whose handles are None (failed submissions) or that already
        have a terminal status.

        Args:
            child_jobs: List of child Job instances to monitor.
            backend: Backend instance for querying status.
            handles: List of backend handles (may contain None for failed submissions).
            poll_interval: Seconds between polling cycles.
        """
        terminal_statuses = {JobStatus.COMPLETED, JobStatus.FAILED, JobStatus.CANCELLED}

        while True:
            all_terminal = True
            for i, (child_job, handle) in enumerate(zip(child_jobs, handles)):
                # Skip children with no handle (failed submissions)
                if handle is None:
                    continue
                # Skip children already in a terminal state
                if child_job.status in terminal_statuses:
                    continue

                all_terminal = False
                new_status = backend.query_status(handle)
                if new_status != child_job.status:
                    child_job.status = new_status
                    logger.info(
                        "Replica %d (job %s) status: %s",
                        i,
                        child_job.id,
                        new_status.value,
                    )

            if all_terminal:
                break

            time.sleep(poll_interval)

    def _aggregate_results(
        self,
        parent_job: Job,
        child_jobs: list[Job],
        seeds: list[int],
        run_dir: Path,
    ) -> None:
        """Collect child results and produce the parent Result.

        Loads results from each child replica, builds a replicas manifest,
        and creates a parent Result with aggregated metrics, paths, and extra
        metadata. Updates the parent job status and registry.

        Args:
            parent_job: The parent job to finalize.
            child_jobs: List of child Job instances.
            seeds: List of seeds used for each replica.
            run_dir: Parent run directory path.
        """
        results_dir = run_dir / "results"
        results_dir.mkdir(parents=True, exist_ok=True)

        replica_results: list[dict[str, Any]] = []
        manifest_entries: list[dict[str, Any]] = []
        completed_count = 0
        failed_replicas: list[str] = []

        for i, (child_job, seed) in enumerate(zip(child_jobs, seeds)):
            child_result = load_result_for_job(child_job)

            # Build replica_results entry
            output_dir = str(child_job.run_directory / "results" / self.config.output_dir_name) if child_job.run_directory else ""
            replica_entry: dict[str, Any] = {
                "job_id": child_job.id,
                "seed": seed,
                "status": child_job.status.value,
                "output_dir": output_dir,
            }
            replica_results.append(replica_entry)

            # Build manifest entry
            result_path = ""
            if child_job.run_directory:
                rr_path = Path(child_job.run_directory) / "results" / "result_record.json"
                if rr_path.exists():
                    result_path = str(rr_path)
                else:
                    # Fall back to results.json
                    alt_path = Path(child_job.run_directory) / "results" / "results.json"
                    if alt_path.exists():
                        result_path = str(alt_path)

            manifest_entries.append({
                "replica_index": i,
                "job_id": child_job.id,
                "result_path": result_path,
            })

            # Track completed/failed
            if child_job.status == JobStatus.COMPLETED:
                completed_count += 1
            elif child_job.status == JobStatus.FAILED:
                failed_replicas.append(child_job.id)

        # Write replicas manifest
        manifest_path = results_dir / "replicas_manifest.json"
        manifest_path.write_text(
            json.dumps(manifest_entries, indent=2), encoding="utf-8"
        )

        # Determine parent status
        parent_status = JobStatus.COMPLETED if not failed_replicas else JobStatus.FAILED

        # Build metrics
        metrics: dict[str, Any] = {
            "repeats_total": len(child_jobs),
            "repeats_completed": completed_count,
            "simulation_time_ns": self.config.simulation_time_ns,
            "total_steps": self._total_steps(),
        }

        # Build paths
        paths: dict[str, Path] = {
            "replicas_manifest": manifest_path,
        }

        # Build extra
        extra: dict[str, Any] = {
            "replica_results": replica_results,
        }
        if failed_replicas:
            extra["failed_replicas"] = failed_replicas

        # Create and save parent result
        result = Result(
            job_id=parent_job.id,
            tool_name=self.tool_name,
            status=parent_status,
            metrics=metrics,
            paths=paths,
            extra=extra,
        )
        result.save(results_dir / "result_record.json")

        # Update parent job
        parent_job.status = parent_status
        parent_job.finished_at = datetime.now().astimezone()
        parent_job.save_metadata(run_dir / "metadata.json")
        update_status(
            parent_job.id,
            parent_status,
            finished_at=parent_job.finished_at,
            registry_path=self.config.registry_path,
        )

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
                self._append_stdout_message(stdout_path, f"[plain-md] Using scratch work root: {work_root}")
            with self._temporary_cwd(work_root):
                self._execute_plain_md(output_work_dir, stdout_path)

            if output_work_dir != output_dir:
                if output_dir.exists():
                    shutil.rmtree(output_dir, ignore_errors=True)
                self._copytree_with_metadata_fallback(output_work_dir, output_dir)

            summary = self._build_summary(job.id, output_dir)
            results_json = results_dir / "results.json"
            results_json.write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")
            paths = {
                "results_json": results_json,
                "output_dir": output_dir,
                "trajectory": output_dir / self.config.trajectory_filename,
                "prepared_structure": self._prepared_structure_path(output_dir),
                "minimized_structure": self._minimized_structure_path(output_dir),
                "checkpoint": output_dir / CHECKPOINT_NAME,
                "stdout_log": stdout_path,
                "stderr_log": stderr_path,
            }

            result_obj = Result(
                job_id=job.id,
                tool_name=self.tool_name,
                status=JobStatus.COMPLETED,
                metrics={
                    "simulation_time_ns": self.config.simulation_time_ns,
                    "total_steps": self._total_steps(),
                    "output_files": len(summary["outputs"]),
                },
                paths=paths,
                extra={
                    "outputs": summary["outputs"],
                    "system_preparation_mode": self.config.system_preparation_mode,
                    "prepared_box_lengths_nm": self._prepared_box_lengths_nm,
                    "barostat": self.config.barostat,
                },
            )
        except Exception as exc:
            logger.exception("Plain MD workflow failed for job %s", job.id)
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

    def _execute_plain_md(self, outdir: Path, stdout_path: Path) -> None:
        checkpoint = self.config.checkpoint_path
        remaining_restarts = self.config.max_restarts
        while True:
            try:
                self._setup_and_simulate(outdir=outdir, checkpoint=checkpoint)
                return
            except Exception:
                local_checkpoint = outdir / CHECKPOINT_NAME
                if remaining_restarts <= 0 or not local_checkpoint.is_file():
                    raise
                remaining_restarts -= 1
                self._append_stdout_message(
                    stdout_path,
                    "[-] Simulation crashed. Attempting restart from checkpoint.",
                )
                checkpoint = local_checkpoint

    def _setup_and_simulate(self, outdir: Path, checkpoint: Path | None) -> None:
        openmm = self._import_openmm_runtime()
        pdb, molecules = self._load_files(openmm)
        forcefield = self._build_force_field(openmm, molecules)
        modeller = self._prepare_system(openmm, pdb, forcefield)
        system = self._create_system(openmm, modeller, forcefield)
        simulation = self._setup_simulation(openmm, modeller, system, outdir)
        self._run_simulation(openmm, simulation, outdir, checkpoint=checkpoint)

    @staticmethod
    def _import_openmm_runtime() -> dict[str, Any]:
        try:
            from openff.toolkit.topology import Molecule
            from openmm import LangevinMiddleIntegrator, MonteCarloBarostat, MonteCarloMembraneBarostat, Vec3
            from openmm.app import (
                CheckpointReporter,
                ForceField,
                HBonds,
                Modeller,
                PDBFile,
                PME,
                Simulation,
                StateDataReporter,
                XTCReporter,
            )
            from openmm.unit import bar, femtoseconds, kelvin, molar, nanometer, picosecond, amu
            from openmmforcefields.generators import SMIRNOFFTemplateGenerator
        except Exception as exc:  # noqa: BLE001
            raise RuntimeError(
                "plain-md requires OpenMM, OpenFF Toolkit, and openmmforcefields in the runtime environment."
            ) from exc
        return {
            "amu": amu,
            "bar": bar,
            "CheckpointReporter": CheckpointReporter,
            "ForceField": ForceField,
            "femtoseconds": femtoseconds,
            "HBonds": HBonds,
            "kelvin": kelvin,
            "LangevinMiddleIntegrator": LangevinMiddleIntegrator,
            "Modeller": Modeller,
            "molar": molar,
            "Molecule": Molecule,
            "MonteCarloBarostat": MonteCarloBarostat,
            "MonteCarloMembraneBarostat": MonteCarloMembraneBarostat,
            "nanometer": nanometer,
            "PDBFile": PDBFile,
            "picosecond": picosecond,
            "PME": PME,
            "Simulation": Simulation,
            "SMIRNOFFTemplateGenerator": SMIRNOFFTemplateGenerator,
            "StateDataReporter": StateDataReporter,
            "Vec3": Vec3,
            "XTCReporter": XTCReporter,
        }

    def _load_files(self, openmm: dict[str, Any]) -> tuple[Any, list[Any]]:
        pdb = openmm["PDBFile"](str(self.config.system_pdb_path))
        molecules: list[Any] = []
        for molecule_path in self.config.molecule_sdf_paths:
            loaded = openmm["Molecule"].from_file(str(molecule_path))
            if isinstance(loaded, list):
                molecules.extend(loaded)
            else:
                molecules.append(loaded)
        return pdb, molecules

    def _build_force_field(self, openmm: dict[str, Any], molecules: list[Any]) -> Any:
        forcefields = self.config.forcefields or [
            "amber/ff14SB.xml",
            "amber14/tip3p.xml",
            "amber/tip3p_HFE_multivalent.xml",
            "amber/phosaa10.xml",
        ]
        forcefield = openmm["ForceField"](*forcefields)
        is_amoeba = any("amoeba" in forcefield_name.lower() for forcefield_name in forcefields)
        if molecules and not is_amoeba:
            smirnoff = openmm["SMIRNOFFTemplateGenerator"](molecules=molecules)
            forcefield.registerTemplateGenerator(smirnoff.generator)
        return forcefield

    def _prepare_system(self, openmm: dict[str, Any], pdb: Any, forcefield: Any) -> Any:
        if self.config.system_preparation_mode == "solvate":
            return self._solvate_complex(openmm, pdb, forcefield)
        return self._use_prepared_system_with_snug_box(openmm, pdb)

    def _solvate_complex(self, openmm: dict[str, Any], pdb: Any, forcefield: Any) -> Any:
        self._prepared_box_lengths_nm = None
        modeller = openmm["Modeller"](pdb.topology, pdb.positions)
        modeller.addHydrogens(forcefield, pH=self.config.ph)
        modeller.addSolvent(
            forcefield,
            model="tip3p",
            padding=self.config.padding * openmm["nanometer"],
            neutralize=True,
            ionicStrength=self.config.ionic_strength * openmm["molar"],
        )
        return modeller

    def _use_prepared_system_with_snug_box(self, openmm: dict[str, Any], pdb: Any) -> Any:
        modeller = openmm["Modeller"](pdb.topology, pdb.positions)
        positions_nm = self._positions_in_unit(modeller.positions, openmm["nanometer"])
        if not positions_nm:
            raise RuntimeError("Prepared-system mode requires at least one atom position.")

        mins = [min(float(pos[axis]) for pos in positions_nm) for axis in range(3)]
        maxs = [max(float(pos[axis]) for pos in positions_nm) for axis in range(3)]
        margin = self.config.prepared_box_margin
        lengths = [(maxs[axis] - mins[axis]) + 2.0 * margin for axis in range(3)]
        self._prepared_box_lengths_nm = lengths
        min_length = 2.0 * self.config.nonbonded_cutoff
        if any(length <= min_length for length in lengths):
            formatted_lengths = ", ".join(f"{length:.4g}" for length in lengths)
            raise RuntimeError(
                "Prepared-system snug box is too small for the configured nonbonded cutoff. "
                f"Box lengths are [{formatted_lengths}] nm, but each length must be > "
                f"{min_length:.4g} nm for nonbonded_cutoff={self.config.nonbonded_cutoff:.4g} nm. "
                "Increase prepared_box_margin or reduce nonbonded_cutoff."
            )

        Vec3 = openmm["Vec3"]
        shifted_positions = [
            Vec3(
                float(pos[0]) - mins[0] + margin,
                float(pos[1]) - mins[1] + margin,
                float(pos[2]) - mins[2] + margin,
            )
            for pos in positions_nm
        ]
        box_vectors = (
            Vec3(lengths[0], 0.0, 0.0),
            Vec3(0.0, lengths[1], 0.0),
            Vec3(0.0, 0.0, lengths[2]),
        )
        modeller.positions = self._attach_unit(shifted_positions, openmm["nanometer"])
        modeller.topology.setPeriodicBoxVectors(self._attach_unit(box_vectors, openmm["nanometer"]))
        return modeller

    @staticmethod
    def _positions_in_unit(positions: Any, unit: Any) -> list[Any]:
        if hasattr(positions, "value_in_unit"):
            return list(positions.value_in_unit(unit))
        return list(positions)

    @staticmethod
    def _attach_unit(values: Any, unit: Any) -> Any:
        try:
            return values * unit
        except TypeError:
            try:
                return unit * values
            except TypeError:
                return values

    def _create_system(self, openmm: dict[str, Any], modeller: Any, forcefield: Any) -> Any:
        system = forcefield.createSystem(
            modeller.topology,
            nonbondedMethod=openmm["PME"],
            nonbondedCutoff=self.config.nonbonded_cutoff * openmm["nanometer"],
            constraints=openmm["HBonds"],
            hydrogenMass=1.5 * openmm["amu"],
        )
        system.addForce(self._build_barostat(openmm))
        return system

    def _build_barostat(self, openmm: dict[str, Any]) -> Any:
        if self.config.barostat == "membrane":
            barostat_cls = openmm["MonteCarloMembraneBarostat"]
            barostat = barostat_cls(
                self.config.pressure * openmm["bar"],
                self.config.membrane_surface_tension * openmm["bar"] * openmm["nanometer"],
                self.config.temperature * openmm["kelvin"],
                self._membrane_xy_mode(openmm),
                self._membrane_z_mode(openmm),
                self.config.barostat_frequency,
            )
        else:
            barostat = openmm["MonteCarloBarostat"](
                self.config.pressure * openmm["bar"],
                self.config.temperature * openmm["kelvin"],
                self.config.barostat_frequency,
            )
        if self.config.seed is not None:
            barostat.setRandomNumberSeed(self.config.seed)
        return barostat

    def _membrane_xy_mode(self, openmm: dict[str, Any]) -> Any:
        barostat_cls = openmm["MonteCarloMembraneBarostat"]
        return {
            "isotropic": barostat_cls.XYIsotropic,
            "anisotropic": barostat_cls.XYAnisotropic,
        }[self.config.membrane_xy_mode]

    def _membrane_z_mode(self, openmm: dict[str, Any]) -> Any:
        barostat_cls = openmm["MonteCarloMembraneBarostat"]
        return {
            "free": barostat_cls.ZFree,
            "fixed": barostat_cls.ZFixed,
            "constant_volume": barostat_cls.ConstantVolume,
        }[self.config.membrane_z_mode]

    def _setup_simulation(self, openmm: dict[str, Any], modeller: Any, system: Any, outdir: Path) -> Any:
        integrator = openmm["LangevinMiddleIntegrator"](
            self.config.temperature * openmm["kelvin"],
            1 / openmm["picosecond"],
            self.config.step_size_fs * openmm["femtoseconds"],
        )
        if self.config.seed is not None:
            integrator.setRandomNumberSeed(self.config.seed)
        simulation = openmm["Simulation"](modeller.topology, system, integrator)
        simulation.context.setPositions(modeller.positions)
        prepared_top_out = self._prepared_structure_path(outdir)
        with prepared_top_out.open("w", encoding="utf-8") as handle:
            openmm["PDBFile"].writeFile(simulation.topology, modeller.positions, handle)
        return simulation

    def _run_simulation(
        self,
        openmm: dict[str, Any],
        simulation: Any,
        outdir: Path,
        *,
        checkpoint: Path | None,
    ) -> None:
        total_steps = self._total_steps()
        steps_to_run = total_steps
        append_traj = False
        if checkpoint is None:
            simulation.minimizeEnergy()
            if self.config.seed is not None:
                simulation.context.setVelocitiesToTemperature(
                    self.config.temperature * openmm["kelvin"],
                    self.config.seed,
                )
            else:
                simulation.context.setVelocitiesToTemperature(self.config.temperature * openmm["kelvin"])
            minimized_top_out = self._minimized_structure_path(outdir)
            with minimized_top_out.open("w", encoding="utf-8") as handle:
                openmm["PDBFile"].writeFile(
                    simulation.topology,
                    simulation.context.getState(positions=True).getPositions(),
                    handle,
                )
        else:
            simulation.loadCheckpoint(str(checkpoint))
            percentage_done = (simulation.currentStep / total_steps) * 100.0
            print(
                f"[*] Resuming simulation from step {simulation.currentStep} "
                f"of {total_steps} ({percentage_done:.2f}%)"
            )
            steps_to_run = max(total_steps - int(simulation.currentStep), 0)
            append_traj = self._prepare_resume_trajectory(outdir)

        simulation.reporters.append(
            openmm["XTCReporter"](
                str(outdir / self.config.trajectory_filename),
                self.config.report_interval,
                append=append_traj,
            )
        )
        simulation.reporters.append(
            openmm["StateDataReporter"](
                sys.stdout,
                self.config.report_interval,
                step=True,
                time=True,
                speed=True,
                potentialEnergy=True,
                remainingTime=True,
                temperature=True,
                density=True,
                volume=True,
                totalSteps=total_steps,
            )
        )
        simulation.reporters.append(
            openmm["CheckpointReporter"](str(outdir / CHECKPOINT_NAME), self.config.checkpoint_interval)
        )

        simulation.step(steps_to_run)
        simulation.saveState(str(outdir / "final.xml"))

    def _prepare_resume_trajectory(self, outdir: Path) -> bool:
        trajectory_path = outdir / self.config.trajectory_filename
        if trajectory_path.is_file():
            return True
        if self.config.original_trajectory_path is None:
            return False

        trajectory_path.parent.mkdir(parents=True, exist_ok=True)
        if self.config.original_trajectory_path.resolve() != trajectory_path.resolve():
            shutil.copyfile(self.config.original_trajectory_path, trajectory_path)
        return True

    def _total_steps(self) -> int:
        return int((self.config.simulation_time_ns * 1_000_000) / self.config.step_size_fs)

    def _prepared_structure_path(self, output_dir: Path) -> Path:
        return output_dir / f"{self.config.system_pdb_path.stem}_prepared.pdb"

    def _minimized_structure_path(self, output_dir: Path) -> Path:
        return output_dir / f"{self.config.system_pdb_path.stem}_minimized.pdb"

    def _build_summary(self, job_id: str, output_dir: Path) -> dict[str, Any]:
        outputs = sorted(str(path.relative_to(output_dir)) for path in output_dir.rglob("*") if path.is_file())
        return {
            "job_id": job_id,
            "tool_name": self.tool_name,
            "status": JobStatus.COMPLETED.value,
            "system_pdb_path": str(self.config.system_pdb_path),
            "molecule_sdf_paths": [str(path) for path in self.config.molecule_sdf_paths],
            "small_molecule_count": len(self.config.molecule_sdf_paths),
            "system_preparation_mode": self.config.system_preparation_mode,
            "prepared_box_margin": self.config.prepared_box_margin,
            "prepared_box_lengths_nm": self._prepared_box_lengths_nm,
            "simulation_time_ns": self.config.simulation_time_ns,
            "step_size_fs": self.config.step_size_fs,
            "total_steps": self._total_steps(),
            "barostat": self.config.barostat,
            "barostat_frequency": self.config.barostat_frequency,
            "membrane_surface_tension": self.config.membrane_surface_tension,
            "membrane_xy_mode": self.config.membrane_xy_mode,
            "membrane_z_mode": self.config.membrane_z_mode,
            "temperature": self.config.temperature,
            "pressure": self.config.pressure,
            "seed": self.config.seed,
            "original_trajectory_path": str(self.config.original_trajectory_path)
            if self.config.original_trajectory_path is not None
            else None,
            "outputs": outputs,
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
            Job(id="plain-md-runtime", tool_name=self.tool_name, run_directory=run_dir)
        )
        if not context.allocated_runtime:
            return run_dir
        return context.scratch_subdir(f"caddforge_plain_md_{run_dir.name}")

    @contextlib.contextmanager
    def _temporary_cwd(self, cwd: Path) -> Iterator[None]:
        previous = Path.cwd()
        cwd.mkdir(parents=True, exist_ok=True)
        os.chdir(cwd)
        try:
            yield
        finally:
            os.chdir(previous)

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
        if target_dir.exists():
            shutil.rmtree(target_dir, ignore_errors=True)
        try:
            self._copytree_with_metadata_fallback(source_dir, target_dir)
        except Exception:
            logger.exception("Failed to copy partial Plain MD output from %s to %s", source_dir, target_dir)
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

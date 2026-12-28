"""Workflow and config for plain OpenMM MD simulations."""

from __future__ import annotations

import contextlib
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

from caddforge.config import BaseConfig
from caddforge.core.artifact_sync import ArtifactSyncQueue, publish_closed_tree
from caddforge.core.artifacts import InputPort
from caddforge.core.compression import logical_suffix
from caddforge.core.execution import (
    BackendOptions,
    build_backend,
    default_run_directory,
    load_result_for_job,
    prepare_runtime_callable,
)
from caddforge.core.filesystem import atomic_write_json, copy_verified
from caddforge.core.job import Job, JobStatus
from caddforge.core.job_registry import record_job, update_status
from caddforge.core.lifecycle import execute_job
from caddforge.core.reporting import current_reporter, reported_workflow
from caddforge.core.result import Result
from caddforge.core.runtime_context import (
    RuntimeContext,
    context_from_job,
    invoke_with_optional_context,
)
from caddforge.core.workflow import Workflow
from pydantic import Field, model_validator

from .reporting import ReporterObserver, Tee
from .seed_gen import generate_replica_seeds

logger = logging.getLogger(__name__)


def effective_forcefields(config: PlainMDConfig) -> list[str]:
    """Resolve the existing default parameter set for execution and reviewed preparation."""
    return config.forcefields or [
        "amber/ff14SB.xml", "amber14/tip3p.xml",
        "amber/tip3p_HFE_multivalent.xml", "amber/phosaa10.xml",
    ]

CHECKPOINT_NAME = "checkpoint.chk"


class OutputMetadataError(RuntimeError):
    """Observability/persistence must not initiate a scientific checkpoint retry."""


class PlainMDConfig(BaseConfig):
    """Validated configuration for plain OpenMM MD workflows."""

    system_pdb_path: Path = Field(
        description="System to simulate in PDB format.",
    )
    molecule_sdf_paths: list[Path] = Field(
        default_factory=list,
        description="Optional SDF files for non-standard molecules that need SMIRNOFF parameterization.",
    )
    protein_states_path: Path | None = Field(default=None, description="Protein-state decisions paired with protein_links_path and this exact PDB.")
    protein_links_path: Path | None = Field(default=None, description="Protein connectivity decisions paired with protein_states_path.")

    ph: float = Field(default=7.4, description="pH used when adding hydrogens.")
    system_preparation_mode: Literal["solvate", "prepared"] = Field(
        default="solvate",
        description="How to prepare the input system before simulation.",
    )
    padding: float = Field(default=1.0, gt=0, description="Solvent box padding in nm.")
    ionic_strength: float = Field(
        default=0.15, ge=0, description="NaCl ionic strength in molar."
    )
    prepared_box_margin: float = Field(
        default=0.0,
        ge=0,
        description="Extra margin in nm added on each side of a prepared-system snug box.",
    )
    nonbonded_cutoff: float = Field(
        default=1.0, gt=0, description="Nonbonded cutoff in nm."
    )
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
    temperature: float = Field(
        default=300.0, gt=0, description="Simulation temperature in K."
    )
    step_size_fs: int = Field(
        default=4, gt=0, description="Integrator time step in fs."
    )
    simulation_time_ns: float = Field(
        default=1.0, gt=0, description="Simulation time in ns."
    )

    trajectory_filename: str = Field(
        default="traj.xtc", description="Trajectory filename."
    )
    report_interval: int = Field(
        default=10000, gt=0, description="Reporter interval in MD steps."
    )
    checkpoint_interval: int = Field(
        default=5000, gt=0, description="Checkpoint interval in MD steps."
    )
    output_dir_name: str = Field(
        default="output", description="Directory under results/ for MD outputs."
    )

    forcefields: list[str] = Field(
        default_factory=list,
        description="OpenMM force fields. Defaults to Amber ff14SB/TIP3P plus phospho/multivalent ion XMLs.",
    )
    seed: int | None = Field(default=None, description="Optional random seed.")
    repeats: int = Field(
        default=1,
        ge=1,
        description="Number of independent simulation replicas to run with distinct seeds.",
    )
    checkpoint_path: Path | None = Field(
        default=None, description="Optional checkpoint used to resume."
    )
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
        if bool(self.protein_states_path) != bool(self.protein_links_path):
            raise ValueError("Supply protein_states_path and protein_links_path together")
        for path in (self.protein_states_path, self.protein_links_path):
            if path is not None and not path.is_file():
                raise ValueError(f"Missing protein chemistry record: {path}")
        if self.checkpoint_path and self.protein_states_path:
            raise ValueError("Checkpoint continuation must use its original preparation; do not replace protein chemistry records")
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
        if (
            self.original_trajectory_path is not None
            and not self.original_trajectory_path.exists()
        ):
            raise ValueError(
                f"original_trajectory_path not found: {self.original_trajectory_path}"
            )
        if not self.trajectory_filename.strip():
            raise ValueError("trajectory_filename must not be empty.")
        if Path(self.trajectory_filename).name != self.trajectory_filename:
            raise ValueError("trajectory_filename must be a filename, not a path.")
        if Path(
            self.output_dir_name
        ).name != self.output_dir_name or self.output_dir_name in {".", ".."}:
            raise ValueError("output_dir_name must be a directory name, not a path")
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
        return default_run_directory("runs", job_id)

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
        """Build independent repeats and use the shared explicit graph lifecycle."""
        from caddforge.core.task_graph import Task, submit_task_graph

        run_dir = Path(job.run_directory).resolve()
        seeds = generate_replica_seeds(self.config.seed, self.config.repeats)
        pad_width = len(str(self.config.repeats - 1))
        job.metadata.update(
            repeats=self.config.repeats,
            seeds=seeds,
            results_export_include_children=True,
        )
        tasks = []
        for i, seed in enumerate(seeds):
            child_config = self.config.model_copy(
                deep=True,
                update={
                    "seed": seed,
                    "repeats": 1,
                    "export_results": False,
                    "backend": job.backend,
                    "run_directory": run_dir / f"replica_{i:0{pad_width}d}",
                },
            )
            child_wf = PlainMDWorkflow(child_config)
            child_job = child_wf.prepare_job()
            child_job.metadata.update(parent_job_id=job.id, replica_index=i, seed=seed)
            tasks.append(
                Task(
                    child_job,
                    child_config,
                    child_wf.run,
                    input_ports=runtime_input_ports,
                )
            )
        return submit_task_graph(
            job,
            tasks,
            Task(
                job,
                self.config,
                self._finalize_repeat_job,
                dependencies=tuple(task.job for task in tasks),
                require_success=False,
            ),
            backend_options=backend_options,
            local_async=local_async,
            emit=emit,
        )

    def _finalize_repeat_job(
        self, job: Job, context: RuntimeContext | None = None
    ) -> Result:
        """Collect repeat results; the shared worker publishes the parent outcome."""
        import json

        from caddforge.core.task_graph import aggregate_repeat_results

        children = [
            Job.from_metadata_dict(
                json.loads((Path(path) / "metadata.json").read_text())
            )
            for path in job.metadata["child_run_directories"].values()
        ]
        result = aggregate_repeat_results(
            job,
            children,
            job.metadata["seeds"],
            registry_path=self.config.registry_path,
            output_dir_name=self.config.output_dir_name,
            persist=False,
            metrics={
                "simulation_time_ns": self.config.simulation_time_ns,
                "total_steps": self._total_steps(),
            },
        )
        sources = []
        for child in children:
            committed = load_result_for_job(child)
            if (
                committed
                and committed.status == JobStatus.COMPLETED
                and committed.paths.get("simulation_manifest")
            ):
                manifest = json.loads(
                    Path(committed.paths["simulation_manifest"]).read_text()
                )
                sources.extend(manifest["sources"])
        manifest_path = Path(job.run_directory) / "results/simulation-manifest.json"
        atomic_write_json(
            manifest_path,
            {
                "version": 1,
                "job_id": job.id,
                "sources": sources,
                "replicas": len(children),
            },
        )
        result.paths["simulation_manifest"] = manifest_path
        return result

    def _aggregate_results(
        self,
        parent_job: Job,
        child_jobs: list[Job],
        seeds: list[int],
        run_dir: Path,
    ) -> None:
        """Collect repeats through the shared core lifecycle implementation."""
        from caddforge.core.task_graph import aggregate_repeat_results

        aggregate_repeat_results(
            parent_job,
            child_jobs,
            seeds,
            registry_path=self.config.registry_path,
            output_dir_name=self.config.output_dir_name,
            metrics={
                "simulation_time_ns": self.config.simulation_time_ns,
                "total_steps": self._total_steps(),
            },
        )

    def run(self, job: Job, context: RuntimeContext | None = None) -> Result:
        """Share canonical persistence and reporting with backend execution."""
        if job.run_directory is None:
            job.run_directory = self._default_run_directory(job.id)
        context = context or context_from_job(job)
        if context.managed_execution:
            return self._run(job, context)
        result = execute_job(
            job, self._run, context, registry_path=self.config.registry_path
        )
        # Direct callers have no outer worker to clean their owned work directory.
        # This runs only after reporting and canonical result persistence succeed.
        if (
            getattr(self, "_publication_complete", False)
            and self._work_root != Path(job.run_directory).resolve()
        ):
            shutil.rmtree(self._work_root, ignore_errors=True)
        return result

    @reported_workflow(__name__.rsplit(".", 1)[0])
    def _run(self, job: Job, context: RuntimeContext | None = None) -> Result:
        run_dir = (job.run_directory or self._default_run_directory(job.id)).resolve()
        context = context or context_from_job(job)
        run_dir.mkdir(parents=True, exist_ok=True)
        results_dir = run_dir / "results"
        results_dir.mkdir(parents=True, exist_ok=True)
        work_root = invoke_with_optional_context(
            self._resolve_work_root, run_dir, context=context
        )
        work_root.mkdir(parents=True, exist_ok=True)
        output_work_dir, output_dir = self._resolve_output_dirs(
            work_root, run_dir, results_dir
        )
        output_work_dir.mkdir(parents=True, exist_ok=True)
        stdout_path = run_dir / "stdout.log"
        stderr_path = run_dir / "stderr.log"

        reporter = current_reporter()
        self._reporter = reporter
        self._segments = []
        self._artifact_queue = ArtifactSyncQueue()
        self._artifact_queue.start()
        self._persistent_output = output_dir
        self._work_root = work_root
        published = False
        context.retain_scratch("Plain MD output publication is incomplete")
        started_at = datetime.now().astimezone()
        job.started_at = started_at
        update_status(
            job.id,
            JobStatus.RUNNING,
            started_at=started_at,
            registry_path=self.config.registry_path,
        )

        try:
            if work_root != run_dir:
                self._append_stdout_message(
                    stdout_path, f"[plain-md] Using scratch work root: {work_root}"
                )
            # Stage inputs using verified content copies, without filesystem metadata.
            original_config = self.config
            if work_root != run_dir:
                inputs = work_root / "inputs"
                inputs.mkdir(exist_ok=True)
                updates = {}
                for key in (
                    "system_pdb_path",
                    "molecule_sdf_paths",
                    "checkpoint_path",
                    "original_trajectory_path",
                    "protein_states_path",
                    "protein_links_path",
                ):
                    value = getattr(self.config, key)
                    if value is None:
                        continue
                    copied = []
                    for i, path in enumerate(
                        value if isinstance(value, list) else [value]
                    ):
                        target = inputs / key / str(i) / path.name
                        copy_verified(path, target)
                        copied.append(target)
                    updates[key] = copied if isinstance(value, list) else copied[0]
                from cadd_md.forcefield_assets import stage_forcefields
                updates["forcefields"] = stage_forcefields(self.config.forcefields, work_root / "forcefields")
                self.config = self.config.model_copy(update=updates)
            with self._temporary_cwd(work_root):
                self._execute_plain_md(output_work_dir, stdout_path)

            self.config = original_config
            reporter.stage(
                "publication", summary="Verifying closed simulation artifacts"
            )
            if not self._artifact_queue.finalize().complete:
                raise OSError("Checkpoint publication incomplete; scratch retained")
            manifest = {
                "version": 1,
                "job_id": job.id,
                "replica_id": job.id,
                "seed": self.config.seed,
                "software": {"openmm": getattr(self, "_openmm_version", None)},
                "trajectory_format": "xtc",
                "coordinate_unit": "nm",
                "time_unit": "ps",
                "step_size_fs": self.config.step_size_fs,
                "report_interval_steps": self.config.report_interval,
                "segments": self._segments,
                "sources": [
                    {
                        "id": job.id,
                        "source_job_id": job.id,
                        "topology_path": str(output_dir / "topology.json"),
                        "trajectory_path": str(
                            output_dir / self.config.trajectory_filename
                        ),
                        "trajectory_format": "xtc",
                        "frame_time_segments": [
                            {
                                "first_frame": segment["frame_start"],
                                "stop_frame": segment["frame_stop"],
                                "first_time_ps": segment["first_time_ps"],
                                "interval_ps": self.config.step_size_fs
                                * self.config.report_interval
                                / 1000,
                            }
                            for segment in self._segments
                            if "first_time_ps" in segment
                        ],
                        "segment_start_frames": sorted(
                            {
                                segment["frame_start"]
                                for segment in self._segments
                                if "frame_start" in segment
                            }
                        ),
                        "state_data_path": str(output_dir / "state-data.csv"),
                    }
                ],
                "checkpoint_source": str(self.config.checkpoint_path)
                if self.config.checkpoint_path
                else None,
                "preparation_mode": self.config.system_preparation_mode,
            }
            if not (output_work_dir / self.config.trajectory_filename).is_file():
                manifest["sources"] = []
            atomic_write_json(output_work_dir / "simulation-manifest.json", manifest)
            if output_work_dir != output_dir:
                self._copytree_with_metadata_fallback(output_work_dir, output_dir)
            published = True

            summary = self._build_summary(job.id, output_dir)
            results_json = results_dir / "simulation-summary.json"
            results_json.write_text(
                json.dumps(summary, indent=2, default=str), encoding="utf-8"
            )
            paths = {
                "simulation_manifest": output_dir / "simulation-manifest.json",
                "topology": output_dir / "topology.json",
                "state_data": output_dir / "state-data.csv",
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
                    "prepared_box_margin": self.config.prepared_box_margin,
                    "barostat": self.config.barostat,
                },
            )
        except Exception as exc:
            logger.exception("Plain MD workflow failed for job %s", job.id)
            self.config = locals().get("original_config", self.config)
            partial_output_copied = self._copy_partial_output(
                output_work_dir, output_dir
            )
            published = partial_output_copied
            error_payload = {
                "job_id": job.id,
                "tool_name": self.tool_name,
                "status": JobStatus.FAILED.value,
                "error": str(exc),
                "partial_output_copied": partial_output_copied,
            }
            results_json = results_dir / "simulation-summary.json"
            results_json.write_text(
                json.dumps(error_payload, indent=2), encoding="utf-8"
            )
            failed_paths = {
                "results_json": results_json,
                "stdout_log": stdout_path,
                "stderr_log": stderr_path,
            }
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
            queue_report = self._artifact_queue.finalize()
            if not queue_report.complete:
                published = False
            if not published:
                context.retain_scratch(
                    "Unresolved Plain MD artifact publication; preserve recovery inputs"
                )

        self._publication_complete = published
        if published:
            context.request_scratch_cleanup()
        return result_obj

    def _execute_plain_md(self, outdir: Path, stdout_path: Path) -> None:
        checkpoint = self.config.checkpoint_path
        remaining_restarts = self.config.max_restarts
        while True:
            try:
                self._setup_and_simulate(outdir=outdir, checkpoint=checkpoint)
                return
            except OutputMetadataError:
                raise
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
        reporter = current_reporter()
        if reporter:
            reporter.stage(
                "preparation", summary="Building the OpenMM system; duration unknown"
            )
        openmm = self._import_openmm_runtime()
        self._openmm_version = openmm.get("version")
        pdb, molecules = self._load_files(openmm)
        forcefield = self._build_force_field(openmm, molecules)
        modeller = self._prepare_system(openmm, pdb, forcefield)
        system = self._create_system(openmm, modeller, forcefield)
        simulation = self._setup_simulation(openmm, modeller, system, outdir)
        from cadd_md.trajectory_metadata import topology_record

        try:
            atomic_write_json(
                outdir / "topology.json", topology_record(simulation.topology)
            )
        except Exception as exc:
            raise OutputMetadataError(
                "Unable to record exact simulation topology"
            ) from exc
        self._run_simulation(openmm, simulation, outdir, checkpoint=checkpoint)

    @staticmethod
    def _import_openmm_runtime() -> dict[str, Any]:
        try:
            from openff.toolkit.topology import Molecule
            from openmm import (
                LangevinMiddleIntegrator,
                MonteCarloBarostat,
                MonteCarloMembraneBarostat,
                Vec3,
            )
            from openmm import version as openmm_version
            from openmm.app import (
                PME,
                CheckpointReporter,
                ForceField,
                HBonds,
                Modeller,
                PDBFile,
                Simulation,
                StateDataReporter,
                XTCReporter,
            )
            from openmm.unit import (
                amu,
                bar,
                femtoseconds,
                kelvin,
                molar,
                nanometer,
                picosecond,
            )
            from openmmforcefields.generators import SMIRNOFFTemplateGenerator
        except Exception as exc:  # noqa: BLE001
            raise RuntimeError(
                "plain-md requires OpenMM, OpenFF Toolkit, and openmmforcefields in the runtime environment."
            ) from exc
        return {
            "version": openmm_version.version,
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

    def _build_force_field(
        self,
        openmm: dict[str, Any],
        molecules: list[Any],
        *,
        ligand_forcefield: str | None = None,
    ) -> Any:
        forcefields = effective_forcefields(self.config)
        forcefield = openmm["ForceField"](*forcefields)
        is_amoeba = any(
            "amoeba" in forcefield_name.lower() for forcefield_name in forcefields
        )
        if molecules and not is_amoeba:
            options = {"forcefield": ligand_forcefield} if ligand_forcefield else {}
            smirnoff = openmm["SMIRNOFFTemplateGenerator"](molecules=molecules, **options)
            forcefield.registerTemplateGenerator(smirnoff.generator)
        return forcefield

    def _protein_chemistry(self):
        if self.config.protein_states_path is None:
            return None
        from cadd_md.protein_states import ProteinStateRecord, protein_structure, validate_state_output
        from cadd_md.protein_links import ProteinLinkRecord, validate_protein_links
        from cadd_md.structure_contract import sha256_file
        states = ProteinStateRecord.model_validate_json(self.config.protein_states_path.read_text())
        links = ProteinLinkRecord.model_validate_json(self.config.protein_links_path.read_text())
        if states.source_sha256 != links.source_sha256:
            raise ValueError("Protein state and linkage records are not a matched preparation pair")
        if states.output_sha256 != sha256_file(self.config.system_pdb_path):
            raise ValueError("Protein-state record does not match the supplied repaired PDB")
        structure = protein_structure(self.config.system_pdb_path)
        if structure is None:
            raise ValueError("Protein chemistry supplied for a structure without protein")
        import tempfile
        with tempfile.TemporaryDirectory() as temporary:
            validate_state_output(self.config.system_pdb_path, states, report_path=Path(temporary) / "states.json")
        validate_protein_links(structure, links)
        return states, links

    def _prepare_system(self, openmm: dict[str, Any], pdb: Any, forcefield: Any) -> Any:
        if self.config.system_preparation_mode == "solvate":
            return self._solvate_complex(openmm, pdb, forcefield)
        return self._use_prepared_system_with_snug_box(openmm, pdb)

    def _solvate_complex(
        self, openmm: dict[str, Any], pdb: Any, forcefield: Any
    ) -> Any:
        self._prepared_box_lengths_nm = None
        modeller = openmm["Modeller"](pdb.topology, pdb.positions)
        chemistry = self._protein_chemistry()
        if chemistry is None:
            modeller.addHydrogens(forcefield, pH=self.config.ph)
        else:
            from cadd_md.protein_handoff import add_preserved_protein_hydrogens
            add_preserved_protein_hydrogens(modeller, forcefield, *chemistry)
        modeller.addSolvent(
            forcefield,
            model="tip3p",
            padding=self.config.padding * openmm["nanometer"],
            neutralize=True,
            ionicStrength=self.config.ionic_strength * openmm["molar"],
        )
        return modeller

    def _use_prepared_system_with_snug_box(
        self, openmm: dict[str, Any], pdb: Any
    ) -> Any:
        modeller = openmm["Modeller"](pdb.topology, pdb.positions)
        chemistry = self._protein_chemistry()
        if chemistry is not None:
            from cadd_md.protein_links import apply_protein_links
            apply_protein_links(modeller.topology, chemistry[1])
        positions_nm = self._positions_in_unit(modeller.positions, openmm["nanometer"])
        if not positions_nm:
            raise RuntimeError(
                "Prepared-system mode requires at least one atom position."
            )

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
        modeller.topology.setPeriodicBoxVectors(
            self._attach_unit(box_vectors, openmm["nanometer"])
        )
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

    def _create_system(
        self, openmm: dict[str, Any], modeller: Any, forcefield: Any
    ) -> Any:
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
                self.config.membrane_surface_tension
                * openmm["bar"]
                * openmm["nanometer"],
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

    def _setup_simulation(
        self, openmm: dict[str, Any], modeller: Any, system: Any, outdir: Path
    ) -> Any:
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
        outdir.mkdir(parents=True, exist_ok=True)
        total_steps = self._total_steps()
        steps_to_run = total_steps
        append_traj = False
        reporter = current_reporter()
        if checkpoint is None:
            if reporter:
                reporter.stage(
                    "minimization", summary="Energy minimization; duration unknown"
                )
            simulation.minimizeEnergy()
            if self.config.seed is not None:
                simulation.context.setVelocitiesToTemperature(
                    self.config.temperature * openmm["kelvin"],
                    self.config.seed,
                )
            else:
                simulation.context.setVelocitiesToTemperature(
                    self.config.temperature * openmm["kelvin"]
                )
            minimized_top_out = self._minimized_structure_path(outdir)
            with minimized_top_out.open("w", encoding="utf-8") as handle:
                openmm["PDBFile"].writeFile(
                    simulation.topology,
                    simulation.context.getState(positions=True).getPositions(),
                    handle,
                )
        else:
            try:
                simulation.loadCheckpoint(str(checkpoint))
            except Exception as exc:
                raise RuntimeError(
                    "Checkpoint is incompatible with the reconstructed OpenMM system/platform. "
                    "Use the original preparation, force fields, seed and runtime, or start a fresh job."
                ) from exc
            percentage_done = (simulation.currentStep / total_steps) * 100.0
            print(
                f"[*] Resuming simulation from step {simulation.currentStep} "
                f"of {total_steps} ({percentage_done:.2f}%)"
            )
            steps_to_run = max(total_steps - int(simulation.currentStep), 0)
            append_traj = self._prepare_resume_trajectory(outdir)

        self._run_production(
            openmm, simulation, outdir, steps_to_run, checkpoint, append_traj
        )

    def _run_production(
        self,
        openmm,
        simulation,
        outdir,
        steps_to_run,
        checkpoint,
        append_traj,
        *,
        include_start=False,
    ) -> None:
        """Shared OpenMM production, checkpointing, timing and state reporters."""
        total_steps = self._total_steps()
        reporter = current_reporter()
        xtc_reporter = openmm["XTCReporter"](
            str(outdir / self.config.trajectory_filename),
            self.config.report_interval,
            append=append_traj,
        )

        def trajectory_written(_sim, _state):
            # Read the writer's completed record count, without another engine
            # query or integration boundary. It includes any appended prefix.
            count = int(xtc_reporter._xtc._modelCount)
            segment.setdefault("frame_start", count - 1)
            segment["frame_stop"] = count
            if "first_time_ps" not in segment:
                segment["first_time_ps"] = float(
                    _state.getTime().value_in_unit(openmm["picosecond"])
                )

        simulation.reporters.append(ReporterObserver(xtc_reporter, trajectory_written))
        try:
            state_stream = (outdir / "state-data.csv").open("a", buffering=1)
        except OSError as exc:
            raise OutputMetadataError(
                "Unable to retain native simulation state data"
            ) from exc
        state_output = Tee(sys.stdout, state_stream)
        state_reporter = openmm["StateDataReporter"](
            state_output,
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
        initial = int(simulation.currentStep)
        if reporter:
            reporter.stage(
                "production",
                total_steps,
                unit="steps",
                initial=min(initial, total_steps),
                summary="Production dynamics",
                target_simulation_time_ns=self.config.simulation_time_ns,
                simulated_time_ns=initial * self.config.step_size_fs / 1e6,
            )
        started = time.monotonic()
        segment = {
            "initial_step": initial,
            "checkpoint": str(checkpoint) if checkpoint else None,
        }
        if hasattr(self, "_segments"):
            self._segments.append(segment)

        last_observed_step = initial

        def observe(sim, _state):
            nonlocal last_observed_step
            current = min(int(sim.currentStep), total_steps)
            if reporter and current > last_observed_step:
                elapsed = max(time.monotonic() - started, 1e-9)
                rate = (current - initial) / elapsed
                reporter.advance(
                    current,
                    measured_elapsed_seconds=elapsed,
                    measurement_timeout_seconds=max(
                        2
                        * min(
                            self.config.report_interval, self.config.checkpoint_interval
                        )
                        / rate,
                        2 * self.config.heartbeat_interval_seconds,
                    ),
                    simulated_time_ns=int(sim.currentStep)
                    * self.config.step_size_fs
                    / 1e6,
                )
                last_observed_step = current

        def checkpoint_written(sim, state):
            observe(sim, state)
            queue = getattr(self, "_artifact_queue", None)
            if queue and outdir != self._persistent_output:
                queue.enqueue_snapshot(
                    outdir / CHECKPOINT_NAME,
                    self._persistent_output / CHECKPOINT_NAME,
                    snapshot_directory=self._work_root / "checkpoint-snapshots",
                    preserve_pending=True,
                )

        simulation.reporters.append(ReporterObserver(state_reporter, observe))
        simulation.reporters.append(
            ReporterObserver(
                openmm["CheckpointReporter"](
                    str(outdir / CHECKPOINT_NAME), self.config.checkpoint_interval
                ),
                checkpoint_written,
            )
        )
        if reporter:
            reporter.register_log(
                self._persistent_output / "state-data.csv",
                label="OpenMM state data",
                source=outdir / "state-data.csv",
            )
        try:
            if include_start:
                state = simulation.context.getState(getPositions=True, enforcePeriodicBox=True)
                xtc_reporter.report(simulation, state)
                trajectory_written(simulation, state)
            # Keep the original single step call and every reporter schedule unchanged.
            simulation.step(steps_to_run)
            simulation.saveState(str(outdir / "final.xml"))
            segment["final_step"] = int(simulation.currentStep)
        finally:
            try:
                state_stream.close()
            except OSError as exc:
                raise OutputMetadataError("Unable to close native state data") from exc
            # XTCReporter owns an open file. Explicitly close before final copy-back.
            for native in simulation.reporters:
                handle = getattr(native, "_out", None)
                if (
                    handle is not None
                    and handle is not sys.stdout
                    and hasattr(handle, "close")
                ):
                    handle.close()
        if state_output.error:
            raise OutputMetadataError(
                f"Native state-data recording incomplete: {state_output.error}"
            )

    def _prepare_resume_trajectory(self, outdir: Path) -> bool:
        trajectory_path = outdir / self.config.trajectory_filename
        if trajectory_path.is_file():
            return True
        if self.config.original_trajectory_path is None:
            return False

        trajectory_path.parent.mkdir(parents=True, exist_ok=True)
        if self.config.original_trajectory_path.resolve() != trajectory_path.resolve():
            copy_verified(self.config.original_trajectory_path, trajectory_path)
        return True

    def _total_steps(self) -> int:
        return int(
            (self.config.simulation_time_ns * 1_000_000) / self.config.step_size_fs
        )

    def _prepared_structure_path(self, output_dir: Path) -> Path:
        return output_dir / f"{self.config.system_pdb_path.stem}_prepared.pdb"

    def _minimized_structure_path(self, output_dir: Path) -> Path:
        return output_dir / f"{self.config.system_pdb_path.stem}_minimized.pdb"

    def _build_summary(self, job_id: str, output_dir: Path) -> dict[str, Any]:
        outputs = sorted(
            str(path.relative_to(output_dir))
            for path in output_dir.rglob("*")
            if path.is_file()
        )
        return {
            "job_id": job_id,
            "tool_name": self.tool_name,
            "status": JobStatus.COMPLETED.value,
            "system_pdb_path": str(self.config.system_pdb_path),
            "molecule_sdf_paths": [
                str(path) for path in self.config.molecule_sdf_paths
            ],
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
            "original_trajectory_path": (
                str(self.config.original_trajectory_path)
                if self.config.original_trajectory_path is not None
                else None
            ),
            "outputs": outputs,
        }

    def _write_config(self, run_dir: Path) -> None:
        (run_dir / "config.json").write_text(
            json.dumps(self.config.model_dump(), indent=2, default=str),
            encoding="utf-8",
        )

    def _resolve_output_dirs(
        self, work_root: Path, run_dir: Path, results_dir: Path
    ) -> tuple[Path, Path]:
        output_dir = results_dir / self.config.output_dir_name
        if work_root == run_dir:
            return output_dir, output_dir
        return work_root / self.config.output_dir_name, output_dir

    def _resolve_work_root(
        self, run_dir: Path, context: RuntimeContext | None = None
    ) -> Path:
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

    def _copytree_with_metadata_fallback(
        self, source_dir: Path, target_dir: Path
    ) -> None:
        report = publish_closed_tree(source_dir, target_dir)
        if not report.complete:
            raise OSError("Verified simulation output publication is incomplete")

    def _copy_partial_output(self, source_dir: Path, target_dir: Path) -> bool:
        if not source_dir.exists() or not any(source_dir.rglob("*")):
            return False
        if source_dir.resolve() == target_dir.resolve():
            return True
        try:
            self._copytree_with_metadata_fallback(source_dir, target_dir)
        except Exception:
            logger.exception(
                "Failed to copy partial Plain MD output from %s to %s",
                source_dir,
                target_dir,
            )
            return False
        return True

    @staticmethod
    def _append_stdout_message(stdout_path: Path, message: str) -> None:
        stdout_path.parent.mkdir(parents=True, exist_ok=True)
        with stdout_path.open("a", encoding="utf-8") as handle:
            handle.write(message)
            handle.write("\n")

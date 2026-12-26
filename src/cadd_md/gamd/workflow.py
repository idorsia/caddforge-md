"""GaMD lifecycle, independent jobs and terminal scientific analysis."""

from __future__ import annotations

import csv
import hashlib
import json
import logging
import secrets
import socket
import traceback
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from uuid import uuid4

from caddforge.config import BaseConfig
from caddforge.core import Job, JobStatus, Result, Workflow
from caddforge.core.artifact_sync import publish_closed_tree
from caddforge.core.execution import (
    build_backend,
    default_run_directory,
    load_result_for_job,
    persist_config,
)
from caddforge.core.job_registry import record_job
from caddforge.core.reporting import (
    report_advance,
    report_stage,
    reported_workflow,
)
from caddforge.core.runtime_context import RuntimeContext, context_from_job
from caddforge.core.task_graph import (
    Task,
    TaskRunner,
    read_task_result,
    submit_task_graph,
)

from cadd_md.structure_contract import sha256_file

from .config import GaMDConfig
from .science import stream_seed

logger = logging.getLogger(__name__)


def _fingerprint_config(config: GaMDConfig) -> str:
    # Storage does not change integration. Pin it separately while preserving
    # historical scientific fingerprints for legacy resume compatibility.
    payload = config.model_dump(
        mode="json",
        exclude={
            *BaseConfig.model_fields,
            "resume",
            "log_sync_interval_seconds",
            "result_sync_interval_seconds",
            "input_retry_attempts",
            "input_retry_delay_seconds",
            "trajectory_format",
            "coordinate_storage",
        },
    )
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()


class GaMDWorkflow(Workflow):
    """One user job containing a volume pilot, replicas, and a terminal reducer."""

    section = "md"
    tool_name = "gamd"

    def __init__(
        self,
        config: GaMDConfig,
        *,
        role: str = "root",
        replica_index: int = 0,
        master_seed: int | None = None,
        pilot_job: Job | None = None,
        replica_jobs: list[Job] | None = None,
    ):
        self.config, self.role, self.replica_index = config, role, replica_index
        self.master_seed = master_seed
        self.pilot_job, self.replica_jobs = pilot_job, replica_jobs or []

    def prepare_job(self) -> Job:
        """Persist validated configuration and resolved random streams before submission."""
        job_id = uuid4().hex
        directory = Path(
            self.config.run_directory or default_run_directory("runs", job_id)
        ).resolve()
        metadata = directory / "metadata.json"
        if metadata.exists():
            if not self.config.resume:
                raise FileExistsError(
                    "Existing run_directory requires resume=true; outputs are preserved"
                )
            job = Job.from_metadata_dict(json.loads(metadata.read_text()))
            if job.metadata.get("config_fingerprint") != _fingerprint_config(self.config):
                raise ValueError(
                    "Resume configuration differs from the persisted scientific protocol"
                )
            policy = job.metadata.get("coordinate_storage")
            if policy is None:
                # Old jobs retain their historical policy, even with new defaults.
                self.config.coordinate_storage = "full_precision"
            elif policy != self.config.coordinate_storage:
                raise ValueError("Resume coordinate storage differs from the pinned job policy")
            if (policy == "trajectory" and job.metadata.get("storage_trajectory_format")
                    != self.config.trajectory_format):
                raise ValueError("Resume trajectory format differs from the pinned archive policy")
            self.master_seed = int(job.metadata["master_seed"])
            for path, digest in job.metadata.get("input_sha256", {}).items():
                if (
                    not Path(path).is_file()
                    or hashlib.sha256(Path(path).read_bytes()).hexdigest() != digest
                ):
                    raise ValueError(f"Resume input checksum changed: {path}")
            return job
        if directory.exists() and any(directory.iterdir()):
            raise FileExistsError("Use an empty run directory")
        directory.mkdir(parents=True, exist_ok=True)
        if self.master_seed is None:
            self.master_seed = (
                self.config.seed if self.config.seed is not None else secrets.randbits(63)
            )
        labels = [
            "pilot/barostat",
            "pilot/thermostat",
            "pilot/velocities",
            "chemistry/ions",
            "analysis",
        ]
        labels += [
            f"replica/{i}/{stage}"
            for i in range(self.config.repeats)
            for stage in ("gamd", "velocities", "equilibration", "production_velocities")
        ]
        streams = {label: stream_seed(self.master_seed, label) for label in labels}
        if len(set(streams.values())) != len(streams):
            raise ValueError("Derived random stream collision; select a different master seed")
        input_paths = [
            getattr(self.config, name)
            for name in type(self.config).model_fields
            if name.endswith("_path")
            and name not in BaseConfig.model_fields
            and isinstance(getattr(self.config, name), Path)
        ]
        input_paths += self.config.analysis.external_tables
        input_paths += [
            cv.reference_path for cv in self.config.analysis.cvs if cv.reference_path is not None
        ]
        for path in input_paths:
            if not path.is_file():
                raise FileNotFoundError(f"Required GaMD input does not exist: {path}")
        inputs = {str(value): sha256_file(value) for value in input_paths}
        job = Job(
            id=job_id,
            tool_name=self.tool_name,
            backend=self.config.backend,
            run_directory=directory,
            metadata={
                "section": self.section,
                "role": self.role,
                "replica_index": self.replica_index,
                "master_seed": self.master_seed,
                "seed": stream_seed(self.master_seed, f"replica/{self.replica_index}/gamd"),
                "config_fingerprint": _fingerprint_config(self.config),
                "coordinate_storage": self.config.coordinate_storage,
                "storage_trajectory_format": self.config.trajectory_format,
                "job_name": self.config.job_name,
            },
        )
        job.metadata.update(input_sha256=inputs, stream_seeds=streams)
        persist_config(self.config, directory)
        job.save_metadata(metadata)
        record_job(job, registry_path=self.config.registry_path)
        return job

    def submit(self, **kwargs: Any) -> Job:
        """Python entry point using exactly the CLI/pipeline submission lifecycle."""
        from caddforge.core.execution import submit_workflow

        from cadd_md.tool import GaMDTool

        return submit_workflow(
            self,
            self.config,
            backend_name=self.config.backend,
            input_ports=GaMDTool.input_ports,
            **kwargs,
        )

    def submit_prepared_job(
        self,
        job: Job,
        *,
        emit: Any = None,
        submission_cwd: Path | None = None,
        local_async: bool = False,
        backend_options: Any = None,
        runtime_input_ports: tuple[Any, ...] = (),
    ) -> Job:
        """Construct dependent jobs centrally; all scientific work executes in workers."""
        from caddforge.core import ArtifactKind, InputPort

        # Nested analysis paths are runtime staging selectors, not top-level
        # artifact binding ports that a pipeline could replace with a Path.
        analysis_ports = (
            InputPort(
                "_analysis_references",
                ArtifactKind.FILE,
                "analysis",
                required=False,
                runtime_selector="analysis.cvs[].reference_path",
            ),
            InputPort(
                "_external_cvs",
                ArtifactKind.FILE,
                "analysis",
                required=False,
                runtime_selector="analysis.external_tables[]",
            ),
        )
        selectors = {port.runtime_selector for port in runtime_input_ports}
        runtime_input_ports = runtime_input_ports + tuple(port for port in analysis_ports if port.runtime_selector not in selectors)
        if self.config.mode == "analyze":
            backend = build_backend(
                job.backend, self.config, options=backend_options, local_async=local_async
            )
            backend.submit(
                job,
                TaskRunner(Task(job, self.config, self.run, input_ports=runtime_input_ports)),
            )
            return job
        master = int(job.metadata["master_seed"])
        previous = load_result_for_job(job)
        if self.config.resume and previous is not None and previous.status == JobStatus.COMPLETED:
            return job
        self.master_seed = master
        root = Path(job.run_directory)
        pilot_config = self.config.model_copy(
            deep=True,
            update={
                "run_directory": root / "pilot",
                "repeats": 1,
                "backend": job.backend,
                "job_name": f"{self.config.job_name or 'gamd'}-pilot",
                "export_results": False,
            },
        )
        pilot_workflow = GaMDWorkflow(pilot_config, role="pilot", master_seed=master)
        pilot = pilot_workflow.prepare_job()
        tasks = [Task(pilot, pilot_config, pilot_workflow.run, input_ports=runtime_input_ports)]
        replicas = []
        for i in range(self.config.repeats):
            child_config = self.config.model_copy(
                deep=True,
                update={
                    "run_directory": root / f"replica_{i}",
                    "repeats": 1,
                    "backend": job.backend,
                    "job_name": f"{self.config.job_name or 'gamd'}-replica-{i}",
                    "export_results": False,
                },
            )
            child_workflow = GaMDWorkflow(
                child_config, role="replica", replica_index=i, master_seed=master, pilot_job=pilot
            )
            child = child_workflow.prepare_job()
            child.metadata.update(parent_job_id=job.id)
            tasks.append(
                Task(
                    child,
                    child_config,
                    child_workflow.run,
                    dependencies=(pilot,),
                    input_ports=runtime_input_ports,
                )
            )
            replicas.append(child)
        finalizer = GaMDWorkflow(
            self.config, role="finalize", master_seed=master, pilot_job=pilot, replica_jobs=replicas
        )
        job.metadata.update(
            repeats=self.config.repeats,
            seeds=[c.metadata["seed"] for c in replicas],
            replica_job_ids=[c.id for c in replicas],
            pilot_job_id=pilot.id,
            results_export_include_children=True,
        )
        return submit_task_graph(
            job,
            tasks,
            Task(
                job,
                self.config,
                finalizer.run,
                dependencies=tuple([pilot, *replicas]),
                require_success=False,
                input_ports=runtime_input_ports,
            ),
            backend_options=backend_options,
            local_async=local_async,
            emit=emit,
        )

    def run(self, job: Job, context: RuntimeContext | None = None) -> Result:
        """Dispatch orchestration separately from the reporting scope of scientific workers."""
        if self.role == "root" and self.config.mode == "simulate":
            self.submit_prepared_job(job)
            result = load_result_for_job(job)
            if result is None:
                raise RuntimeError("Asynchronous simulation submitted; inspect its parent Job")
            return result
        return self._run_worker(job, context)

    @reported_workflow(__name__.split(".")[0])
    def _run_worker(self, job: Job, context: RuntimeContext | None = None) -> Result:
        """Execute scientific work with shared activity and stage reporting."""
        from .preparation import atomic_json
        from .runtime import RuntimeFiles

        context = context or context_from_job(job)
        job.status = JobStatus.RUNNING
        job.started_at = job.started_at or datetime.now(timezone.utc)
        original = self.config
        runtime = RuntimeFiles(original, context, job.id)
        with runtime:
            try:
                if original.resume and runtime.remote:

                    def restore() -> None:
                        if runtime.output.exists():
                            report = publish_closed_tree(runtime.output, runtime.work)
                            if not report.complete:
                                raise OSError("GaMD resume inputs could not be fully staged")

                    runtime.retry_read(restore)
                self.config = runtime.stage_config(
                    scientific_inputs=self.role != "finalize" and original.mode != "analyze"
                )
                result = self._execute(job, context, runtime)
            except Exception as error:
                logger.exception("GaMD %s failed", self.role)
                (runtime.work / "failure.txt").write_text(traceback.format_exc())
                result = Result(
                    job.id,
                    self.tool_name,
                    JobStatus.FAILED,
                    {"error": f"{type(error).__name__}: {error}"},
                    {"failure": runtime.work / "failure.txt"},
                    {"role": self.role},
                )
            finally:
                self.config = original
            if self.tool_name == "gamd" and "gui_analysis_manifest" not in result.paths:
                from .gui_results import publish_views

                analysis_path = result.paths.get("analysis")
                report = (
                    json.loads(Path(analysis_path).read_text())
                    if analysis_path and Path(analysis_path).is_file()
                    else None
                )
                if report is not None:
                    report = {**report, "_report_path": str(analysis_path)}
                entries = result.extra.get("replica_results", [])
                if self.role == "replica":
                    entries = [
                        {
                            "replica_index": self.replica_index,
                            "job_id": job.id,
                            "status": result.status.value,
                        }
                    ]
                result.paths["gui_analysis_manifest"] = publish_views(
                    runtime.work,
                    report,
                    entries,
                    warnings=[
                        str(
                            result.metrics.get("error")
                            or result.extra.get("analysis_error")
                        )
                    ]
                    if result.status == JobStatus.FAILED
                    else [],
                )
            runtime.remap_reports()
            runtime.publish(final=True)
        sync = runtime.sync_report()
        result.extra["synchronization"] = sync
        result.extra["checkpoint_retention"] = sync["checkpoint_retention"]
        result.extra["coordinate_retirement"] = sync["coordinate_retirement"]
        coordinate_warnings = [r for r in sync["coordinate_retirement"] if r.get("state") != "complete"]
        if coordinate_warnings:
            result.metrics["coordinate_cleanup_warnings"] = len(coordinate_warnings)
        if not sync["checkpoint_retention"]["complete"]:
            result.metrics["checkpoint_cleanup_warnings"] = len(
                sync["checkpoint_retention"]["pending"]
            )
            logger.warning(
                "Optional checkpoint cleanup remains incomplete: %s",
                sync["checkpoint_retention"]["pending"],
            )
        result.paths = runtime.public_value(result.paths)
        result.paths["output_dir"] = runtime.output
        result.paths.update(
            stdout_log=context.stdout_path, stderr_log=context.stderr_path
        )
        complete = sync["complete"] and sync["logs_complete"]
        if not complete:
            result.status = JobStatus.FAILED
            result.extra["retained_scratch"] = str(runtime.work)
            result.metrics["persistence_error"] = "Artifacts or logs remain unsynchronized"
        # Retain a local recovery record even if the share is unavailable while
        # persisting the canonical result or the backend's lifecycle metadata.
        atomic_json(
            runtime.work / "recovery.json",
            {
                "result": result.to_dict(),
                "run_directory": str(context.run_dir),
                "hostname": socket.gethostname(),
                "synchronization": sync,
            },
        )
        result.paths["result_record"] = Path(job.run_directory) / "results" / "result_record.json"
        try:
            saved = (
                result
                if context.managed_execution
                else self._save_result(
                    job, result.status, result.metrics, result.paths, result.extra
                )
            )
        except Exception:
            result.status = JobStatus.FAILED
            result.extra["retained_scratch"] = str(runtime.work)
            result.extra["result_persistence_error"] = traceback.format_exc()
            atomic_json(
                runtime.work / "recovery.json",
                {
                    "result": result.to_dict(),
                    "run_directory": str(context.run_dir),
                    "hostname": socket.gethostname(),
                    "synchronization": sync,
                },
            )
            raise
        if complete:
            runtime.release()
        return saved

    def _pilot_prepared_inputs(
        self, pilot: Result, calibration: dict[str, Any], runtime: Any
    ) -> dict[str, Path]:
        """Stage the same verified preparation for replicas and parent exports."""
        source_summary = Path(pilot.paths["preparation_summary"])
        staged_summary = runtime.stage_file(source_summary)
        summary_checksum = pilot.extra.get("preparation_summary_sha256")
        if summary_checksum and sha256_file(staged_summary) != summary_checksum:
            raise ValueError("Pilot preparation summary checksum changed")
        summary = json.loads(staged_summary.read_text())
        if (
            summary.get("status") != "completed"
            or summary.get("model_hash") != calibration["model_hash"]
        ):
            raise ValueError("Pilot preparation does not match its calibration")
        updates: dict[str, Path] = {}
        for field, filename, result_key in (
            ("amber_topology_path", "prepared.prmtop", "prepared_topology"),
            ("amber_coordinates_path", "prepared.inpcrd", "prepared_coordinates"),
            ("amber_mapping_path", "atom_mapping.json", "atom_mapping"),
        ):
            digest = summary.get("file_sha256", {}).get(filename)
            if not digest:
                raise ValueError(f"Pilot preparation has no checksum for {filename}")
            # Older completed pilots declare these files through the preparation
            # manifest rather than separate Result paths. Retain resume support.
            source = Path(pilot.paths.get(result_key, source_summary.parent / filename))
            staged = runtime.stage_file(source)
            if sha256_file(staged) != digest:
                raise ValueError(f"Pilot prepared input checksum changed: {filename}")
            updates[field] = staged
        return updates

    def _replica_preparation_config(
        self, pilot: Result, calibration: dict[str, Any], runtime: Any
    ) -> GaMDConfig:
        """Import the pilot's pristine Amber inputs without repeating charge fitting."""
        updates: dict[str, Any] = self._pilot_prepared_inputs(pilot, calibration, runtime)
        cached_summary = runtime.work / "preparation/preparation_summary.json"
        if self.config.resume and cached_summary.exists():
            cached = json.loads(cached_summary.read_text())
            if cached.get("model_hash") != calibration["model_hash"]:
                if (runtime.work / "simulation/committed.json").exists():
                    raise ValueError(
                        "Committed replica uses a different physical model; use a new run"
                    )
                archived = runtime.work / f"preparation-attempt-{uuid4().hex}"
                cached_summary.parent.rename(archived)
                logger.info("Preserved incompatible preparation in %s; importing pilot inputs", archived.name)
                updates["resume"] = False
        return self.config.model_copy(deep=True, update=updates)

    def _execute(self, job: Job, context: RuntimeContext, runtime: Any) -> Result:
        """Run scientific work without synchronous writes to persistent storage."""
        from .engine import run_pilot, run_replica
        from .preparation import atomic_json, prepare_system

        work = runtime.work
        if self.role == "finalize" and self.config.mode != "analyze":
            return self._finalize(job, context, runtime)
        master = int(job.metadata["master_seed"])
        paths: dict[str, Path] = {}
        metrics: dict[str, float | int | str] = {}
        extra: dict[str, Any] = {"role": self.role}
        if self.config.mode == "analyze":
            from .analysis import analyze_gamd
            from .trajectory import TRAJECTORY_SCOPE, export_ensemble

            source = runtime.stage_analysis(self.config.source_result_path)
            report_stage("trajectory-export", summary="Exporting retained production frames")
            paths.update(export_ensemble(source, work, trajectory_format=self.config.trajectory_format))
            extra["trajectory_scope"] = TRAJECTORY_SCOPE
            report_stage("analysis", summary="Analyzing the retained ensemble")
            report = analyze_gamd(
                source,
                self.config.analysis,
                work / "analysis",
                seed=stream_seed(master, "analysis"),
            )
            metrics["analysis_status"] = report["analysis_status"]
            paths["analysis"] = work / "analysis" / "analysis.json"
        else:
            calibration = None
            preparation_config = self.config
            if self.role == "replica":
                pilot_result = runtime.retry_read(lambda: read_task_result(self.pilot_job))
                if pilot_result is None or pilot_result.status != JobStatus.COMPLETED:
                    raise ValueError("Pilot did not produce a valid calibration")
                path = runtime.stage_file(pilot_result.paths["calibration"])
                if sha256_file(path) != pilot_result.extra.get("calibration_sha256"):
                    raise ValueError("Pilot calibration checksum changed")
                calibration = json.loads(path.read_text())
                preparation_config = self._replica_preparation_config(
                    pilot_result, calibration, runtime
                )
                extra["preparation_source_job_id"] = pilot_result.job_id
            report_stage("preparation", summary=f"Preparing {self.role} inputs")
            logger.info("Starting %s preparation (replica index %s)", self.role, self.replica_index)
            prepared = prepare_system(preparation_config, work / "preparation", master)
            from cadd_md.trajectory_metadata import topology_record
            atomic_json(work / "preparation/topology.json", topology_record(prepared.topology))
            paths["bonded_topology"] = work / "preparation/topology.json"
            if self.role == "pilot" and self.config.analysis.cvs:
                from .analysis import validate_cv_contract
                from .connectivity import analysis_topology

                validate_cv_contract(
                    prepared.topology_path, self.config.analysis,
                    topology=analysis_topology(prepared.topology_path, paths["bonded_topology"]),
                    ligand_indices=prepared.summary.get("ligand_indices", []),
                )
            runtime.publish()
            logger.info("Starting %s dynamics (replica index %s)", self.role, self.replica_index)
            if self.role == "pilot":
                record = run_pilot(
                    prepared,
                    self.config,
                    work / "simulation",
                    master,
                    context.cpus_per_task,
                    publish=runtime.publish,
                )
                paths["calibration"] = work / "simulation" / "calibration.json"
                extra["calibration_sha256"] = sha256_file(paths["calibration"])
                metrics["pilot_ns"] = record["pilot_ns"]
            else:
                record = run_replica(
                    prepared,
                    self.config,
                    work / "simulation",
                    master,
                    self.replica_index,
                    calibration,
                    context.cpus_per_task,
                    publish=runtime.publish,
                )
                extra["quality_flags"] = record.get("quality_flags", [])
                metrics.update(
                    production_ns=self.config.production_ns, replica_index=self.replica_index
                )
                for key, filename in {
                    "trajectory": record["trajectory"],
                    "topology": "topology.pdb",
                    **({"analysis_topology": record["bonded_topology"]} if "bonded_topology" in record else {}),
                    "bias": "bias.csv",
                    "simulation_record": "simulation.json",
                    "physical_system": "production_system.xml",
                    "boost_parameters": "boost_parameters.json",
                    "checkpoint": record["checkpoint"],
                }.items():
                    paths[key] = work / "simulation" / filename
            if self.role == "replica":
                from .simulation_manifest import replica_manifest
                paths["simulation_manifest"] = replica_manifest(work, job, record)
            paths.update(
                preparation_summary=work / "preparation" / "preparation_summary.json",
                atom_mapping=work / "preparation" / "atom_mapping.json",
            )
            if self.role == "pilot":
                paths.update(
                    prepared_topology=work / "preparation/prepared.prmtop",
                    prepared_coordinates=work / "preparation/prepared.inpcrd",
                )
                extra["preparation_summary_sha256"] = sha256_file(
                    paths["preparation_summary"]
                )
            extra["model_hash"] = prepared.summary["model_hash"]
        report_stage("publication", summary="Synchronizing closed scientific artifacts")
        logger.info("Finished %s; finalizing synchronization", self.role)
        return Result(job.id, self.tool_name, JobStatus.COMPLETED, metrics, paths, extra)

    def _finalize(self, job: Job, context: RuntimeContext, runtime: Any) -> Result:
        """Retain every child outcome and analyze only a complete ensemble."""
        from .analysis import analyze_gamd
        from .preparation import atomic_json

        out = runtime.work
        out.mkdir(parents=True, exist_ok=True)
        report_stage("reduction", len(self.replica_jobs) or None, unit="replica outcomes", summary="Collecting committed replica results")
        entries, failures = [], []
        for i, child in enumerate(self.replica_jobs):
            report_advance(i)
            result = runtime.retry_read(lambda: read_task_result(child))
            status = result.status if result else JobStatus.FAILED
            if status != JobStatus.COMPLETED:
                failures.append(child.id)
            entries.append(
                {
                    "replica_index": i,
                    "job_id": child.id,
                    "seed": child.metadata["seed"],
                    "status": status.value,
                    "result_path": str(
                        Path(child.run_directory) / "results" / "result_record.json"
                    ),
                    **{
                        key: str(result.paths.get(key, "")) if result else ""
                        for key in (
                            "trajectory",
                            "topology",
                            "bias",
                            "simulation_record",
                            "boost_parameters",
                        )
                    },
                }
            )
        manifest = out / "replicas_manifest.csv"
        with manifest.open("w", newline="") as handle:
            writer = csv.DictWriter(handle, list(entries[0]))
            writer.writeheader()
            writer.writerows(entries)
        paths = {"replicas_manifest": manifest, "output_dir": out}
        from .simulation_manifest import ensemble_manifest
        paths["simulation_manifest"] = ensemble_manifest(out, job, self.replica_jobs)
        extra: dict[str, Any] = {"replica_results": entries, "failed_replicas": failures}
        metrics: dict[str, float | int | str] = {
            "repeats_total": len(entries),
            "repeats_completed": len(entries) - len(failures),
        }
        status = JobStatus.FAILED if failures else JobStatus.COMPLETED
        pilot = runtime.retry_read(lambda: read_task_result(self.pilot_job))
        cleanup_warnings = []
        coordinate_warnings = []
        for child in [self.pilot_job, *self.replica_jobs]:
            child_result = runtime.retry_read(lambda task=child: read_task_result(task))
            if child_result is not None:
                coordinate_warnings.extend(
                    {"job_id": child.id, **report}
                    for report in child_result.extra.get("coordinate_retirement", [])
                    if report.get("state") != "complete"
                )
                retention = child_result.extra.get("checkpoint_retention", {})
                if retention.get("complete") is False:
                    cleanup_warnings.append({"job_id": child.id, **retention})
        if coordinate_warnings:
            extra["child_coordinate_retirement_warnings"] = coordinate_warnings
            metrics["coordinate_cleanup_warnings"] = len(coordinate_warnings)
        if cleanup_warnings:
            extra["child_checkpoint_retention_warnings"] = cleanup_warnings
            metrics["checkpoint_cleanup_warnings"] = len(cleanup_warnings)
            logger.warning(
                "Checkpoint cleanup incomplete in %s child jobs; scientific results remain usable",
                len(cleanup_warnings),
            )
        if pilot is None or pilot.status != JobStatus.COMPLETED:
            status = JobStatus.FAILED
            extra["pilot_failed"] = True
        if status == JobStatus.COMPLETED:
            try:
                from .trajectory import TRAJECTORY_SCOPE, export_ensemble

                staged_manifest = runtime.stage_analysis(manifest)
                report_stage(
                    "trajectory-export", summary="Exporting retained production frames"
                )
                paths.update(export_ensemble(
                    staged_manifest, out, trajectory_format=self.config.trajectory_format,
                ))
                from caddforge.core.filesystem import copy_verified

                frozen_inputs = self._pilot_prepared_inputs(
                    pilot, {"model_hash": pilot.extra["model_hash"]}, runtime
                )
                paths["amber_topology"] = out / "topology.prmtop"
                copy_verified(frozen_inputs["amber_topology_path"], paths["amber_topology"])
                extra["trajectory_scope"] = TRAJECTORY_SCOPE
                # Fix one explicit reference for all replicas, including all solvent
                # sites, rather than comparing independently written PDB checksums.
                analysis = self.config.analysis.model_copy(deep=True)
                reference = (
                    Path(self.pilot_job.run_directory)
                    / "results"
                    / "gamd"
                    / "preparation"
                    / "topology.pdb"
                )
                for cv in analysis.cvs:
                    if cv.kind == "rmsd" and cv.reference_path is None:
                        cv.reference_path = runtime.stage_file(reference)
                analysis_dir = out / "analysis"
                if analysis_dir.exists() and any(analysis_dir.iterdir()):
                    analysis_dir = out / f"analysis-{uuid4().hex[:8]}"
                report_stage("analysis", summary="Analyzing the retained ensemble")
                report = analyze_gamd(
                    staged_manifest,
                    analysis,
                    analysis_dir,
                    seed=stream_seed(int(job.metadata["master_seed"]), "analysis"),
                )
                paths["analysis"] = analysis_dir / "analysis.json"
                metrics["analysis_status"] = report["analysis_status"]
                analysis_manifest = out / "analysis_manifest.json"
                atomic_json(analysis_manifest, report["profiles"])
                paths["analysis_manifest"] = analysis_manifest
                if len(entries) == 1:
                    for key in (
                        "bias",
                        "simulation_record",
                        "boost_parameters",
                    ):
                        paths[key] = Path(entries[0][key])
            except Exception as error:
                status = JobStatus.FAILED
                extra["analysis_error"] = f"{type(error).__name__}: {error}"
                failure = out / "analysis_failure.txt"
                failure.write_text(traceback.format_exc())
                paths["analysis_failure"] = failure
        return Result(job.id, self.tool_name, status, metrics, paths, extra)

    def _save_result(
        self,
        job: Job,
        status: JobStatus,
        metrics: dict[str, Any],
        paths: dict[str, Path],
        extra: dict[str, Any],
    ) -> Result:
        """Publish the canonical result and synchronize lifecycle metadata."""
        path = Path(job.run_directory) / "results" / "result_record.json"
        paths["result_record"] = path
        result = Result(job.id, self.tool_name, status, metrics, paths, extra)
        from caddforge.core.lifecycle import persist_result

        return persist_result(job, result, registry_path=self.config.registry_path)

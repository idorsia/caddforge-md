"""Backend-aware child-phase scheduling for composite Inducia stages."""

from __future__ import annotations

import threading
import time
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Sequence

from caddforge.config import BaseConfig
from caddforge.core.execution import load_result_for_job, submit_workflow
from caddforge.core.job import Job, JobStatus
from caddforge.core.job_registry import get_job, record_job
from caddforge.core.result import Result
from caddforge.core.status_refresh import refresh_job_status
from caddforge.core.workflow import Workflow

from .failures import child_diagnostic_paths, child_error, exception_message
from .progress import InduciaProgressReporter, read_progress_snapshot

_TERMINAL_STATUSES = {
    JobStatus.COMPLETED,
    JobStatus.FAILED,
    JobStatus.CANCELLED,
}


def child_runtime_config(
    parent: BaseConfig,
    *,
    run_directory: Path,
    job_suffix: str,
) -> dict[str, object]:
    """Return common backend and provenance fields for one child config."""
    return {
        "backend": parent.backend,
        "run_directory": run_directory,
        "registry_path": parent.registry_path,
        "job_name": f"{parent.job_name or 'inducia'}-{job_suffix}",
        "export_results": False,
        "slurm_partition": parent.slurm_partition,
        "slurm_time": parent.slurm_time,
        "slurm_account": parent.slurm_account,
        "sbatch_options": list(parent.sbatch_options),
        "slurm_setup_commands": list(parent.slurm_setup_commands),
        "slurm_nodes": parent.slurm_nodes,
        "slurm_ntasks": parent.slurm_ntasks,
        "slurm_cpus_per_task": parent.slurm_cpus_per_task,
        "slurm_env_pack_path": parent.slurm_env_pack_path,
        "slurm_env_cache_enabled": parent.slurm_env_cache_enabled,
        "slurm_env_cache_dir": parent.slurm_env_cache_dir,
        "slurm_wheelhouse_path": parent.slurm_wheelhouse_path,
        "slurm_requirements_path": parent.slurm_requirements_path,
    }


def record_child_jobs(
    parent_job: Job | None,
    *,
    phase: str,
    job_ids: Sequence[str | None],
    registry_path: Path | None,
) -> tuple[str, ...]:
    """Persist stable per-phase child IDs in parent metadata when a parent is available."""
    retained_ids = tuple(dict.fromkeys(job_id for job_id in job_ids if job_id))
    if parent_job is None:
        return retained_ids
    if not phase.strip():
        raise ValueError("Child phase name must not be blank.")
    metadata = parent_job.metadata if isinstance(parent_job.metadata, dict) else {}
    raw_phases = metadata.get("child_jobs")
    child_jobs = dict(raw_phases) if isinstance(raw_phases, dict) else {}
    child_jobs[phase] = list(retained_ids)
    metadata["child_jobs"] = child_jobs
    metadata["child_job_ids"] = [
        job_id
        for phase_ids in child_jobs.values()
        if isinstance(phase_ids, list)
        for job_id in phase_ids
    ]
    parent_job.metadata = metadata
    if parent_job.run_directory is not None:
        parent_job.save_metadata(Path(parent_job.run_directory) / "metadata.json")
    record_job(parent_job, registry_path=registry_path)
    return retained_ids


@dataclass(frozen=True)
class ChildPhaseTask:
    """One independently schedulable child workflow associated with a stable pose."""

    pose_id: str
    workflow: Workflow
    config: BaseConfig
    phase: str = "child"
    parent_job: Job | None = None


@dataclass(frozen=True)
class ChildPhaseOutcome:
    """Terminal child outcome retaining job and failure provenance."""

    pose_id: str
    job_id: str | None
    status: JobStatus
    result: Result | None = None
    error: str | None = None
    diagnostic_paths: dict[str, str] = field(default_factory=dict)
    failure_kind: str | None = None


class ChildPhaseRunner:
    """Submit one child phase locally or through Slurm without losing siblings."""

    def __init__(
        self,
        *,
        backend: str,
        max_local_workers: int,
        registry_path: Path | None,
        poll_interval_seconds: float = 5.0,
        wait_timeout_seconds: float | None = None,
        submitter: Callable[..., Job] = submit_workflow,
        result_loader: Callable[[Job], Result | None] = load_result_for_job,
        job_getter: Callable[..., Job | None] = get_job,
        status_refresher: Callable[..., Job] = refresh_job_status,
        sleeper: Callable[[float], None] = time.sleep,
        monotonic: Callable[[], float] = time.monotonic,
        progress_reporter: InduciaProgressReporter | None = None,
    ) -> None:
        if backend not in {"local", "slurm"}:
            raise ValueError("ChildPhaseRunner backend must be 'local' or 'slurm'.")
        if max_local_workers < 1:
            raise ValueError("max_local_workers must be at least one.")
        if poll_interval_seconds <= 0:
            raise ValueError("poll_interval_seconds must be greater than zero.")
        if wait_timeout_seconds is not None and wait_timeout_seconds <= 0:
            raise ValueError("wait_timeout_seconds must be greater than zero when set.")
        self.backend = backend
        self.max_local_workers = max_local_workers
        self.registry_path = registry_path
        self.poll_interval_seconds = poll_interval_seconds
        self.wait_timeout_seconds = wait_timeout_seconds
        self._submitter = submitter
        self._result_loader = result_loader
        self._job_getter = job_getter
        self._status_refresher = status_refresher
        self._sleep = sleeper
        self._monotonic = monotonic
        self.progress_reporter = progress_reporter
        self._metadata_lock = threading.Lock()
        self._last_snapshots: dict[str, str] = {}

    def run_phase(
        self,
        tasks: Sequence[ChildPhaseTask],
    ) -> tuple[ChildPhaseOutcome, ...]:
        """Run all tasks, returning terminal outcomes in input order."""
        if not tasks:
            return ()
        pose_ids = [task.pose_id for task in tasks]
        if len(set(pose_ids)) != len(pose_ids):
            raise ValueError("Child phase pose_id values must be unique.")
        phases = {task.phase for task in tasks}
        if len(phases) != 1:
            raise ValueError(
                "All child tasks in one phase must use the same phase name."
            )
        phase = next(iter(phases))
        self._event(
            "phase_started",
            f"Starting {phase} phase with {len(tasks)} child job(s).",
            phase=phase,
            total=len(tasks),
            backend=self.backend,
        )
        if self.backend == "local":
            outcomes = self._run_local(tasks)
        else:
            outcomes = self._run_slurm(tasks)
        failed = sum(outcome.status is not JobStatus.COMPLETED for outcome in outcomes)
        self._event(
            "phase_completed",
            f"Finished {phase} phase: {len(outcomes) - failed} completed, {failed} failed.",
            phase=phase,
            total=len(outcomes),
            completed=len(outcomes) - failed,
            failed=failed,
        )
        by_pose_id = {outcome.pose_id: outcome for outcome in outcomes}
        return tuple(by_pose_id[task.pose_id] for task in tasks)

    def _run_local(
        self,
        tasks: Sequence[ChildPhaseTask],
    ) -> list[ChildPhaseOutcome]:
        workers = min(self.max_local_workers, len(tasks))
        outcomes: list[ChildPhaseOutcome] = []
        with ThreadPoolExecutor(max_workers=workers) as executor:
            futures = {
                executor.submit(self._submit_and_collect_local, task): task
                for task in tasks
            }
            pending = set(futures)
            while pending:
                done, pending = wait(
                    pending,
                    timeout=self.poll_interval_seconds,
                    return_when=FIRST_COMPLETED,
                )
                for future in done:
                    outcome = future.result()
                    outcomes.append(outcome)
                    self._emit_outcome(futures[future], outcome)
                running_count = sum(future.running() for future in pending)
                self._emit_heartbeat(
                    tasks,
                    outcomes,
                    running_count=running_count,
                    pending_count=len(pending) - running_count,
                )
        return outcomes

    def _submit_and_collect_local(self, task: ChildPhaseTask) -> ChildPhaseOutcome:
        prepared: list[Job] = []
        try:
            job = self._submit_task(task, prepared_job_callback=prepared.append)
            return self._collect_result(task.pose_id, job)
        except Exception as exc:
            job = prepared[0] if prepared else None
            return ChildPhaseOutcome(
                pose_id=task.pose_id,
                job_id=job.id if job else None,
                status=JobStatus.FAILED,
                error=exception_message(exc, job),
                diagnostic_paths=child_diagnostic_paths(job),
                failure_kind="submission_or_execution",
            )

    def _run_slurm(
        self,
        tasks: Sequence[ChildPhaseTask],
    ) -> list[ChildPhaseOutcome]:
        submissions: list[tuple[ChildPhaseTask, Job | None, str | None]] = []
        for task in tasks:
            prepared: list[Job] = []
            try:
                job = self._submit_task(task, prepared_job_callback=prepared.append)
                submissions.append((task, job, None))
                self._event(
                    "child_submitted",
                    f"Submitted child {task.pose_id} as job {job.id}.",
                    phase=task.phase,
                    pose_id=task.pose_id,
                    child_job_id=job.id,
                    slurm_job_id=(job.metadata or {}).get("slurm_job_id"),
                    status=job.status.value,
                )
            except Exception as exc:
                job = prepared[0] if prepared else None
                submissions.append((task, job, str(exc)))

        outcomes: list[ChildPhaseOutcome] = []
        pending: dict[str, tuple[ChildPhaseTask, Job]] = {}
        for task, job, submission_error in submissions:
            if submission_error is not None or job is None:
                outcomes.append(
                    ChildPhaseOutcome(
                        pose_id=task.pose_id,
                        job_id=job.id if job else None,
                        status=JobStatus.FAILED,
                        error=exception_message(
                            submission_error or "Child submission produced no job.", job
                        ),
                        diagnostic_paths=child_diagnostic_paths(job),
                        failure_kind="submission",
                    )
                )
                continue
            pending[task.pose_id] = (task, job)

        started = self._monotonic()
        last_status: dict[str, JobStatus] = {}
        while pending:
            for pose_id, (task, job) in list(pending.items()):
                current = job
                try:
                    registered = self._job_getter(
                        job.id, registry_path=self.registry_path
                    )
                    if registered is not None:
                        current = registered
                except Exception:
                    pass
                try:
                    current = self._status_refresher(
                        current,
                        registry_path=self.registry_path,
                    )
                except Exception:
                    # A transient registry/share error is not a scientific failure.
                    current = job
                previous = last_status.get(pose_id)
                if current.status != previous:
                    last_status[pose_id] = current.status
                    self._event(
                        "child_status",
                        f"Child {pose_id} is {current.status.value}.",
                        phase=task.phase,
                        pose_id=pose_id,
                        child_job_id=current.id,
                        status=current.status.value,
                    )
                if current.status in _TERMINAL_STATUSES:
                    try:
                        outcome = self._collect_result(pose_id, current)
                    except Exception as exc:
                        outcome = ChildPhaseOutcome(
                            pose_id=pose_id,
                            job_id=current.id,
                            status=JobStatus.FAILED,
                            error=str(exc),
                            diagnostic_paths=child_diagnostic_paths(current),
                            failure_kind="result_collection",
                        )
                    outcomes.append(outcome)
                    self._emit_outcome(task, outcome)
                    pending.pop(pose_id, None)

            running_count = sum(
                last_status.get(pose_id) is JobStatus.RUNNING for pose_id in pending
            )
            self._emit_heartbeat(
                tasks,
                outcomes,
                running_count=running_count,
                pending_count=len(pending) - running_count,
            )
            if not pending:
                break
            if (
                self.wait_timeout_seconds is not None
                and self._monotonic() - started >= self.wait_timeout_seconds
            ):
                for pose_id, (task, job) in pending.items():
                    outcome = ChildPhaseOutcome(
                        pose_id=pose_id,
                        job_id=job.id,
                        status=JobStatus.FAILED,
                        error=f"Timed out waiting for child job {job.id}.",
                        diagnostic_paths=child_diagnostic_paths(job),
                        failure_kind="timeout",
                    )
                    outcomes.append(outcome)
                    self._emit_outcome(task, outcome)
                pending.clear()
                break
            self._sleep(self.poll_interval_seconds)
        return outcomes

    def _submit_task(
        self,
        task: ChildPhaseTask,
        *,
        prepared_job_callback: Callable[[Job], None],
    ) -> Job:
        run_directory = task.config.run_directory
        runs_root = Path(run_directory) if run_directory is not None else Path("runs")

        def on_prepared(job: Job) -> None:
            prepared_job_callback(job)
            self._record_child_immediately(task, job)
            self._event(
                "child_prepared",
                f"Prepared child {task.pose_id} as job {job.id}.",
                phase=task.phase,
                pose_id=task.pose_id,
                child_job_id=job.id,
                child_stdout=str(Path(job.run_directory or "") / "stdout.log"),
                child_stderr=str(Path(job.run_directory or "") / "stderr.log"),
            )

        return self._submitter(
            task.workflow,
            task.config,
            backend_name=self.backend,
            runs_root=runs_root,
            registry_path=self.registry_path,
            job_name=task.config.job_name,
            local_async=False,
            prepared_job_callback=on_prepared,
        )

    def _record_child_immediately(self, task: ChildPhaseTask, job: Job) -> None:
        if task.parent_job is None:
            return
        try:
            with self._metadata_lock:
                existing = (
                    (task.parent_job.metadata or {})
                    .get("child_jobs", {})
                    .get(task.phase, [])
                )
                record_child_jobs(
                    task.parent_job,
                    phase=task.phase,
                    job_ids=[*existing, job.id],
                    registry_path=self.registry_path,
                )
        except Exception:
            # Progress provenance is replayed by the existing phase-final update.
            return

    def _emit_heartbeat(
        self,
        tasks: Sequence[ChildPhaseTask],
        outcomes: Sequence[ChildPhaseOutcome],
        *,
        running_count: int,
        pending_count: int,
    ) -> None:
        if not tasks:
            return
        completed = sum(item.status is JobStatus.COMPLETED for item in outcomes)
        failed = len(outcomes) - completed
        self._event(
            "phase_heartbeat",
            f"Progress: {completed} completed, {failed} failed, "
            f"{running_count} running, {pending_count} pending.",
            phase=tasks[0].phase,
            total=len(tasks),
            completed=completed,
            failed=failed,
            running=running_count,
            pending=pending_count,
        )
        for task in tasks:
            snapshot_path = (
                Path(task.config.run_directory or "") / "results" / "progress.json"
            )
            snapshot = read_progress_snapshot(snapshot_path)
            if snapshot is None:
                continue
            serialized = repr(sorted(snapshot.items()))
            if self._last_snapshots.get(task.pose_id) == serialized:
                continue
            self._last_snapshots[task.pose_id] = serialized
            stage = str(snapshot.get("stage") or "running")
            summary = str(snapshot.get("summary") or stage)
            self._event(
                "child_progress",
                f"Child {task.pose_id}: {summary}",
                phase=task.phase,
                pose_id=task.pose_id,
                progress=snapshot,
            )

    def _emit_outcome(self, task: ChildPhaseTask, outcome: ChildPhaseOutcome) -> None:
        status = outcome.status.value
        message = f"Child {task.pose_id} finished with status {status}."
        if outcome.error:
            message += f" {outcome.error}"
        self._event(
            (
                "child_completed"
                if outcome.status is JobStatus.COMPLETED
                else "child_failed"
            ),
            message,
            phase=task.phase,
            level="INFO" if outcome.status is JobStatus.COMPLETED else "ERROR",
            pose_id=task.pose_id,
            child_job_id=outcome.job_id,
            status=status,
            error=outcome.error,
        )

    def _event(
        self,
        event_type: str,
        message: str,
        *,
        phase: str | None = None,
        level: str = "INFO",
        **details: object,
    ) -> None:
        if self.progress_reporter is not None:
            self.progress_reporter.event(
                event_type,
                message,
                phase=phase,
                level=level,
                **details,
            )

    def _wait_for_terminal(self, job: Job) -> Job:
        deadline = (
            self._monotonic() + self.wait_timeout_seconds
            if self.wait_timeout_seconds is not None
            else None
        )
        current = job
        while current.status not in _TERMINAL_STATUSES:
            registered = self._job_getter(
                job.id,
                registry_path=self.registry_path,
            )
            if registered is not None:
                current = registered
            current = self._status_refresher(
                current,
                registry_path=self.registry_path,
            )
            if current.status in _TERMINAL_STATUSES:
                break
            if deadline is not None and self._monotonic() >= deadline:
                raise TimeoutError(f"Timed out waiting for child job {job.id}.")
            self._sleep(self.poll_interval_seconds)
        return current

    def _collect_result(self, pose_id: str, job: Job) -> ChildPhaseOutcome:
        result = self._result_loader(job)
        if result is None:
            return ChildPhaseOutcome(
                pose_id=pose_id,
                job_id=job.id,
                status=JobStatus.FAILED,
                error=f"Child job {job.id} did not produce canonical result_record.json.",
                diagnostic_paths=child_diagnostic_paths(job),
                failure_kind="missing_canonical_result",
            )
        if result.status is not JobStatus.COMPLETED:
            error = child_error(result)
            return ChildPhaseOutcome(
                pose_id=pose_id,
                job_id=job.id,
                status=result.status,
                result=result,
                error=str(error or f"Child result status is {result.status.value}."),
                diagnostic_paths=child_diagnostic_paths(job, result),
                failure_kind="execution",
            )
        return ChildPhaseOutcome(
            pose_id=pose_id,
            job_id=job.id,
            status=JobStatus.COMPLETED,
            result=result,
            diagnostic_paths=child_diagnostic_paths(job, result),
        )


__all__ = [
    "ChildPhaseOutcome",
    "ChildPhaseRunner",
    "ChildPhaseTask",
    "child_runtime_config",
    "record_child_jobs",
]

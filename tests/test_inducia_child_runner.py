"""Tests for backend-aware Inducia child-phase scheduling."""

from __future__ import annotations

import json
import threading
import time
from pathlib import Path
from typing import Any

from caddforge.config import BaseConfig
from caddforge.core.job import Job, JobStatus
from caddforge.core.job_registry import get_job
from caddforge.core.result import Result

from cadd_md.inducia.runner import (
    ChildPhaseRunner,
    ChildPhaseTask,
    record_child_jobs,
)


class _DummyWorkflow:
    def prepare_job(self) -> Job:  # pragma: no cover - fake submitter owns preparation
        raise AssertionError("not called")

    def run(self, job: Job) -> Result:  # pragma: no cover - fake submitter owns execution
        raise AssertionError("not called")


class _CapturingReporter:
    def __init__(self) -> None:
        self.events: list[tuple[str, dict[str, Any]]] = []

    def event(self, event_type: str, _message: str, **details: Any) -> None:
        self.events.append((event_type, details))


def _tasks(tmp_path: Path, count: int, *, backend: str) -> list[ChildPhaseTask]:
    return [
        ChildPhaseTask(
            pose_id=f"pose-{index}",
            workflow=_DummyWorkflow(),
            config=BaseConfig(
                backend=backend,
                run_directory=tmp_path / f"child-{index}",
                registry_path=tmp_path / "registry.sqlite",
                job_name=f"child-{index}",
            ),
        )
        for index in range(count)
    ]


def test_local_phase_never_exceeds_configured_worker_count(tmp_path: Path) -> None:
    lock = threading.Lock()
    active = 0
    maximum_active = 0
    results: dict[str, Result] = {}

    def submitter(
        _workflow: Any,
        config: BaseConfig,
        **kwargs: Any,
    ) -> Job:
        nonlocal active, maximum_active
        job = Job(
            id=str(config.job_name),
            tool_name="dummy",
            backend="local",
            run_directory=config.run_directory,
            status=JobStatus.COMPLETED,
        )
        kwargs["prepared_job_callback"](job)
        with lock:
            active += 1
            maximum_active = max(maximum_active, active)
        time.sleep(0.02)
        with lock:
            active -= 1
        results[job.id] = Result(
            job_id=job.id,
            tool_name="dummy",
            status=JobStatus.COMPLETED,
        )
        return job

    runner = ChildPhaseRunner(
        backend="local",
        max_local_workers=2,
        registry_path=tmp_path / "registry.sqlite",
        submitter=submitter,
        result_loader=lambda job: results.get(job.id),
    )
    outcomes = runner.run_phase(_tasks(tmp_path, 6, backend="local"))

    assert maximum_active == 2
    assert [outcome.pose_id for outcome in outcomes] == [f"pose-{index}" for index in range(6)]
    assert all(outcome.status is JobStatus.COMPLETED for outcome in outcomes)


def test_local_phase_reports_lifecycle_and_heartbeat_events(tmp_path: Path) -> None:
    results: dict[str, Result] = {}
    reporter = _CapturingReporter()

    def submitter(_workflow: Any, config: BaseConfig, **kwargs: Any) -> Job:
        job = Job(
            id=str(config.job_name),
            tool_name="dummy",
            backend="local",
            run_directory=config.run_directory,
            status=JobStatus.COMPLETED,
        )
        kwargs["prepared_job_callback"](job)
        results[job.id] = Result(
            job_id=job.id,
            tool_name="dummy",
            status=JobStatus.COMPLETED,
        )
        return job

    runner = ChildPhaseRunner(
        backend="local",
        max_local_workers=1,
        registry_path=tmp_path / "registry.sqlite",
        submitter=submitter,
        result_loader=lambda job: results.get(job.id),
        progress_reporter=reporter,  # type: ignore[arg-type]
    )

    runner.run_phase(_tasks(tmp_path, 2, backend="local"))

    event_types = [event_type for event_type, _details in reporter.events]
    assert event_types[0] == "phase_started"
    assert event_types[-1] == "phase_completed"
    assert event_types.count("child_prepared") == 2
    assert event_types.count("child_completed") == 2
    assert "phase_heartbeat" in event_types


def test_slurm_submits_entire_phase_before_first_wait(tmp_path: Path) -> None:
    events: list[str] = []
    jobs: dict[str, Job] = {}
    results: dict[str, Result] = {}

    def submitter(
        _workflow: Any,
        config: BaseConfig,
        **kwargs: Any,
    ) -> Job:
        job = Job(
            id=str(config.job_name),
            tool_name="dummy",
            backend="slurm",
            run_directory=config.run_directory,
            status=JobStatus.PENDING,
        )
        events.append(f"submit:{job.id}")
        jobs[job.id] = job
        results[job.id] = Result(
            job_id=job.id,
            tool_name="dummy",
            status=JobStatus.COMPLETED,
        )
        kwargs["prepared_job_callback"](job)
        return job

    def refresh(job: Job, **_kwargs: Any) -> Job:
        events.append(f"wait:{job.id}")
        job.status = JobStatus.COMPLETED
        return job

    runner = ChildPhaseRunner(
        backend="slurm",
        max_local_workers=1,
        registry_path=tmp_path / "registry.sqlite",
        submitter=submitter,
        result_loader=lambda job: results.get(job.id),
        job_getter=lambda job_id, **_kwargs: jobs[job_id],
        status_refresher=refresh,
        sleeper=lambda _seconds: None,
    )
    outcomes = runner.run_phase(_tasks(tmp_path, 3, backend="slurm"))

    assert events == [
        "submit:child-0",
        "submit:child-1",
        "submit:child-2",
        "wait:child-0",
        "wait:child-1",
        "wait:child-2",
    ]
    assert all(outcome.status is JobStatus.COMPLETED for outcome in outcomes)


def test_failed_child_does_not_cancel_successful_siblings(tmp_path: Path) -> None:
    results: dict[str, Result] = {}

    def submitter(
        _workflow: Any,
        config: BaseConfig,
        **kwargs: Any,
    ) -> Job:
        job = Job(
            id=str(config.job_name),
            tool_name="dummy",
            backend="local",
            run_directory=config.run_directory,
            status=JobStatus.COMPLETED,
        )
        kwargs["prepared_job_callback"](job)
        if config.job_name == "child-1":
            raise RuntimeError("synthetic submission failure")
        results[job.id] = Result(
            job_id=job.id,
            tool_name="dummy",
            status=JobStatus.COMPLETED,
        )
        return job

    runner = ChildPhaseRunner(
        backend="local",
        max_local_workers=2,
        registry_path=tmp_path / "registry.sqlite",
        submitter=submitter,
        result_loader=lambda job: results.get(job.id),
    )
    outcomes = runner.run_phase(_tasks(tmp_path, 3, backend="local"))

    assert [outcome.status for outcome in outcomes] == [
        JobStatus.COMPLETED,
        JobStatus.FAILED,
        JobStatus.COMPLETED,
    ]
    assert outcomes[1].job_id == "child-1"
    assert outcomes[1].error.startswith("synthetic submission failure")
    assert "no canonical result_record.json" in outcomes[1].error


def test_child_job_ids_are_persisted_by_phase_in_parent_metadata(tmp_path: Path) -> None:
    run_dir = tmp_path / "parent"
    registry_path = tmp_path / "registry.sqlite"
    parent = Job(id="parent", tool_name="inducia", run_directory=run_dir)

    record_child_jobs(
        parent,
        phase="grand",
        job_ids=["grand-1", None, "grand-2", "grand-1"],
        registry_path=registry_path,
    )
    record_child_jobs(
        parent,
        phase="openbpmd",
        job_ids=["openbpmd-1"],
        registry_path=registry_path,
    )

    metadata = json.loads((run_dir / "metadata.json").read_text(encoding="utf-8"))
    assert metadata["metadata"]["child_jobs"] == {
        "grand": ["grand-1", "grand-2"],
        "openbpmd": ["openbpmd-1"],
    }
    assert metadata["metadata"]["child_job_ids"] == [
        "grand-1",
        "grand-2",
        "openbpmd-1",
    ]
    registered = get_job("parent", registry_path=registry_path)
    assert registered is not None
    assert registered.metadata["child_jobs"]["grand"] == ["grand-1", "grand-2"]

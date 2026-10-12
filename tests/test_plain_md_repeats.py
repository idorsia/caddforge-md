"""Integration tests for the plain-md repeats feature."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
from pydantic import ValidationError

from caddforge.core.job import Job, JobStatus
from caddforge.core.result import Result

from cadd_md.plain_md.workflow import PlainMDConfig, PlainMDWorkflow


def _write(path: Path, text: str = "x") -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return path


# ---------------------------------------------------------------------------
# 1. Config validation tests (Req 1.1, 1.2, 1.3)
# ---------------------------------------------------------------------------


class TestConfigValidation:
    """Config validation tests for the repeats field."""

    def test_repeats_3_is_valid(self, tmp_path: Path) -> None:
        """repeats=3 creates a valid config."""
        system_pdb = _write(tmp_path / "system.pdb", "ATOM\n")
        cfg = PlainMDConfig(system_pdb_path=system_pdb, repeats=3)
        assert cfg.repeats == 3

    def test_repeats_0_raises_validation_error(self, tmp_path: Path) -> None:
        """repeats=0 raises a validation error containing 'repeats'."""
        system_pdb = _write(tmp_path / "system.pdb", "ATOM\n")
        with pytest.raises(ValidationError, match="repeats"):
            PlainMDConfig(system_pdb_path=system_pdb, repeats=0)

    def test_repeats_absent_defaults_to_1(self, tmp_path: Path) -> None:
        """Config without repeats defaults to 1."""
        system_pdb = _write(tmp_path / "system.pdb", "ATOM\n")
        cfg = PlainMDConfig(system_pdb_path=system_pdb)
        assert cfg.repeats == 1


# ---------------------------------------------------------------------------
# 2. submit_prepared_job with repeats=1 (Req 6.1, 6.2)
# ---------------------------------------------------------------------------


class TestSingleJobSubmission:
    """Tests that repeats=1 delegates to single-job submission path."""

    def test_submit_prepared_job_repeats_1_calls_backend_submit_once(
        self, tmp_path: Path, monkeypatch
    ) -> None:
        """When repeats=1, backend.submit is called exactly once."""
        system_pdb = _write(tmp_path / "system.pdb", "ATOM\n")
        run_dir = tmp_path / "runs" / "job_single"
        registry = tmp_path / "registry.sqlite"
        cfg = PlainMDConfig(
            system_pdb_path=system_pdb,
            run_directory=run_dir,
            registry_path=registry,
            backend="local",
            repeats=1,
        )
        wf = PlainMDWorkflow(cfg)
        job = wf.prepare_job()

        submit_calls: list[tuple] = []

        class FakeBackend:
            def submit(self, job, run_callable):
                submit_calls.append((job.id, run_callable))
                # Simulate synchronous run producing a result
                results_dir = Path(job.run_directory) / "results"
                results_dir.mkdir(parents=True, exist_ok=True)
                result = Result(
                    job_id=job.id,
                    tool_name="plain-md",
                    status=JobStatus.COMPLETED,
                    metrics={"simulation_time_ns": 1.0},
                    paths={},
                    extra={},
                )
                result.save(results_dir / "result_record.json")
                return None

        monkeypatch.setattr(
            "cadd_md.plain_md.workflow.build_backend",
            lambda *args, **kwargs: FakeBackend(),
        )

        result_job = wf.submit_prepared_job(job)

        assert len(submit_calls) == 1
        assert submit_calls[0][0] == job.id
        assert result_job.id == job.id


# ---------------------------------------------------------------------------
# 3. submit_prepared_job with repeats=3 (Req 3.3, 3.4, 4.1, 4.2, 4.4, 7.1)
# ---------------------------------------------------------------------------


class TestReplicaSubmission:
    """Tests for multi-replica submission with repeats=3."""

    def _run_replicas(
        self, tmp_path: Path, monkeypatch, *, fail_replica: int | None = None
    ) -> tuple[Job, Path]:
        """Helper: submit a job with repeats=3, optionally failing one replica."""
        system_pdb = _write(tmp_path / "system.pdb", "ATOM\n")
        run_dir = tmp_path / "runs" / "parent_job"
        registry = tmp_path / "registry.sqlite"
        cfg = PlainMDConfig(
            system_pdb_path=system_pdb,
            run_directory=run_dir,
            registry_path=registry,
            backend="local",
            repeats=3,
            seed=42,
        )
        wf = PlainMDWorkflow(cfg)
        job = wf.prepare_job()

        class FakeBackend:
            def submit(self, child_job: Job, run_callable):
                replica_index = child_job.metadata.get("replica_index")
                child_run_dir = Path(child_job.run_directory)
                results_dir = child_run_dir / "results"
                results_dir.mkdir(parents=True, exist_ok=True)

                if fail_replica is not None and replica_index == fail_replica:
                    child_job.status = JobStatus.FAILED
                    result = Result(
                        job_id=child_job.id,
                        tool_name="plain-md",
                        status=JobStatus.FAILED,
                        metrics={"error": "simulated failure"},
                        paths={},
                        extra={},
                    )
                else:
                    child_job.status = JobStatus.COMPLETED
                    # Create output directory to simulate successful run
                    output_dir = results_dir / "output"
                    output_dir.mkdir(parents=True, exist_ok=True)
                    _write(output_dir / "traj.xtc", "trajectory data")
                    result = Result(
                        job_id=child_job.id,
                        tool_name="plain-md",
                        status=JobStatus.COMPLETED,
                        metrics={"simulation_time_ns": 1.0},
                        paths={"output_dir": output_dir},
                        extra={},
                    )

                result.save(results_dir / "result_record.json")
                child_job.save_metadata(child_run_dir / "metadata.json")
                return None

        monkeypatch.setattr(
            "cadd_md.plain_md.workflow.build_backend",
            lambda *args, **kwargs: FakeBackend(),
        )

        result_job = wf.submit_prepared_job(job)
        return result_job, run_dir

    def test_creates_3_child_jobs_with_distinct_seeds(
        self, tmp_path: Path, monkeypatch
    ) -> None:
        """Repeats=3 creates 3 child jobs each with a distinct seed."""
        job, run_dir = self._run_replicas(tmp_path, monkeypatch)

        child_ids = job.metadata["child_job_ids"]
        assert len(child_ids) == 3

        seeds = job.metadata["seeds"]
        assert len(seeds) == 3
        assert len(set(seeds)) == 3  # all distinct

    def test_child_replica_directories_created(
        self, tmp_path: Path, monkeypatch
    ) -> None:
        """Each child gets its own replica_N directory (single-digit for 3 replicas)."""
        job, run_dir = self._run_replicas(tmp_path, monkeypatch)

        for i in range(3):
            replica_dir = run_dir / f"replica_{i}"
            assert replica_dir.exists(), f"replica_{i} directory should exist"
            assert (replica_dir / "config.json").exists()
            assert (replica_dir / "metadata.json").exists()

    def test_parent_metadata_correct(self, tmp_path: Path, monkeypatch) -> None:
        """Parent metadata has job_kind, repeats, seeds, child_job_ids."""
        job, run_dir = self._run_replicas(tmp_path, monkeypatch)

        assert job.metadata["job_kind"] == "repeat_parent"
        assert job.metadata["repeats"] == 3
        assert len(job.metadata["seeds"]) == 3
        assert len(job.metadata["child_job_ids"]) == 3

    def test_child_metadata_correct(self, tmp_path: Path, monkeypatch) -> None:
        """Each child metadata has parent_job_id, replica_index, seed."""
        job, run_dir = self._run_replicas(tmp_path, monkeypatch)

        seeds = job.metadata["seeds"]
        for i in range(3):
            replica_dir = run_dir / f"replica_{i}"
            meta_path = replica_dir / "metadata.json"
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            assert meta["metadata"]["parent_job_id"] == job.id
            assert meta["metadata"]["replica_index"] == i
            assert meta["metadata"]["seed"] == seeds[i]

    def test_child_config_has_correct_seed(self, tmp_path: Path, monkeypatch) -> None:
        """Each child config.json has the per-replica seed and repeats=1."""
        job, run_dir = self._run_replicas(tmp_path, monkeypatch)

        seeds = job.metadata["seeds"]
        for i in range(3):
            replica_dir = run_dir / f"replica_{i}"
            config_path = replica_dir / "config.json"
            config_data = json.loads(config_path.read_text(encoding="utf-8"))
            assert config_data["seed"] == seeds[i]
            assert config_data["repeats"] == 1


# ---------------------------------------------------------------------------
# 4. Aggregation - all success (Req 5.1, 5.3, 5.4, 5.5, 5.6)
# ---------------------------------------------------------------------------


class TestAggregationAllSuccess:
    """Tests for result aggregation when all replicas succeed."""

    def _run_all_success(self, tmp_path: Path, monkeypatch) -> tuple[Job, Path]:
        """Helper running 3 successful replicas."""
        system_pdb = _write(tmp_path / "system.pdb", "ATOM\n")
        run_dir = tmp_path / "runs" / "parent_success"
        registry = tmp_path / "registry.sqlite"
        cfg = PlainMDConfig(
            system_pdb_path=system_pdb,
            run_directory=run_dir,
            registry_path=registry,
            backend="local",
            repeats=3,
            seed=42,
        )
        wf = PlainMDWorkflow(cfg)
        job = wf.prepare_job()

        class FakeBackend:
            def submit(self, child_job: Job, run_callable):
                child_run_dir = Path(child_job.run_directory)
                results_dir = child_run_dir / "results"
                results_dir.mkdir(parents=True, exist_ok=True)
                output_dir = results_dir / "output"
                output_dir.mkdir(parents=True, exist_ok=True)
                _write(output_dir / "traj.xtc", "data")

                child_job.status = JobStatus.COMPLETED
                result = Result(
                    job_id=child_job.id,
                    tool_name="plain-md",
                    status=JobStatus.COMPLETED,
                    metrics={"simulation_time_ns": 1.0},
                    paths={"output_dir": output_dir},
                    extra={},
                )
                result.save(results_dir / "result_record.json")
                child_job.save_metadata(child_run_dir / "metadata.json")
                return None

        monkeypatch.setattr(
            "cadd_md.plain_md.workflow.build_backend",
            lambda *args, **kwargs: FakeBackend(),
        )

        result_job = wf.submit_prepared_job(job)
        return result_job, run_dir

    def test_parent_status_completed(self, tmp_path: Path, monkeypatch) -> None:
        """When all children complete, parent status is COMPLETED."""
        job, run_dir = self._run_all_success(tmp_path, monkeypatch)
        assert job.status == JobStatus.COMPLETED

    def test_parent_result_metrics(self, tmp_path: Path, monkeypatch) -> None:
        """Parent result has repeats_total=3 and repeats_completed=3."""
        job, run_dir = self._run_all_success(tmp_path, monkeypatch)
        result_path = run_dir / "results" / "result_record.json"
        result_data = json.loads(result_path.read_text(encoding="utf-8"))
        assert result_data["metrics"]["repeats_total"] == 3
        assert result_data["metrics"]["repeats_completed"] == 3

    def test_replicas_manifest_exists_with_3_entries(
        self, tmp_path: Path, monkeypatch
    ) -> None:
        """replicas_manifest.json has 3 entries."""
        job, run_dir = self._run_all_success(tmp_path, monkeypatch)
        manifest_path = run_dir / "results" / "replicas_manifest.json"
        assert manifest_path.exists()
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        assert len(manifest) == 3
        for i, entry in enumerate(manifest):
            assert entry["replica_index"] == i
            assert "job_id" in entry
            assert "result_path" in entry

    def test_extra_replica_results_entries(self, tmp_path: Path, monkeypatch) -> None:
        """extra.replica_results has 3 entries with correct keys."""
        job, run_dir = self._run_all_success(tmp_path, monkeypatch)
        result_path = run_dir / "results" / "result_record.json"
        result_data = json.loads(result_path.read_text(encoding="utf-8"))
        replica_results = result_data["extra"]["replica_results"]
        assert len(replica_results) == 3
        for entry in replica_results:
            assert "job_id" in entry
            assert "seed" in entry
            assert "status" in entry
            assert "output_dir" in entry
            assert entry["status"] == "COMPLETED"


# ---------------------------------------------------------------------------
# 5. Aggregation - partial failure (Req 5.2, 5.3)
# ---------------------------------------------------------------------------


class TestAggregationPartialFailure:
    """Tests for result aggregation when some replicas fail."""

    def _run_partial_failure(self, tmp_path: Path, monkeypatch) -> tuple[Job, Path]:
        """Helper running 3 replicas where replica 1 fails."""
        system_pdb = _write(tmp_path / "system.pdb", "ATOM\n")
        run_dir = tmp_path / "runs" / "parent_partial"
        registry = tmp_path / "registry.sqlite"
        cfg = PlainMDConfig(
            system_pdb_path=system_pdb,
            run_directory=run_dir,
            registry_path=registry,
            backend="local",
            repeats=3,
            seed=42,
        )
        wf = PlainMDWorkflow(cfg)
        job = wf.prepare_job()

        class FakeBackend:
            def submit(self, child_job: Job, run_callable):
                replica_index = child_job.metadata.get("replica_index")
                child_run_dir = Path(child_job.run_directory)
                results_dir = child_run_dir / "results"
                results_dir.mkdir(parents=True, exist_ok=True)

                if replica_index == 1:
                    child_job.status = JobStatus.FAILED
                    result = Result(
                        job_id=child_job.id,
                        tool_name="plain-md",
                        status=JobStatus.FAILED,
                        metrics={"error": "simulation crashed"},
                        paths={},
                        extra={},
                    )
                else:
                    child_job.status = JobStatus.COMPLETED
                    output_dir = results_dir / "output"
                    output_dir.mkdir(parents=True, exist_ok=True)
                    result = Result(
                        job_id=child_job.id,
                        tool_name="plain-md",
                        status=JobStatus.COMPLETED,
                        metrics={"simulation_time_ns": 1.0},
                        paths={"output_dir": output_dir},
                        extra={},
                    )

                result.save(results_dir / "result_record.json")
                child_job.save_metadata(child_run_dir / "metadata.json")
                return None

        monkeypatch.setattr(
            "cadd_md.plain_md.workflow.build_backend",
            lambda *args, **kwargs: FakeBackend(),
        )

        result_job = wf.submit_prepared_job(job)
        return result_job, run_dir

    def test_parent_status_failed(self, tmp_path: Path, monkeypatch) -> None:
        """When 1 of 3 fails, parent status is FAILED."""
        job, run_dir = self._run_partial_failure(tmp_path, monkeypatch)
        assert job.status == JobStatus.FAILED

    def test_failed_replicas_in_extra(self, tmp_path: Path, monkeypatch) -> None:
        """extra.failed_replicas lists the failed job ID."""
        job, run_dir = self._run_partial_failure(tmp_path, monkeypatch)
        result_path = run_dir / "results" / "result_record.json"
        result_data = json.loads(result_path.read_text(encoding="utf-8"))
        failed_replicas = result_data["extra"]["failed_replicas"]
        assert len(failed_replicas) == 1
        # The failed ID should be in child_job_ids list
        assert failed_replicas[0] in job.metadata["child_job_ids"]

    def test_repeats_completed_is_2(self, tmp_path: Path, monkeypatch) -> None:
        """repeats_completed == 2 when 1 of 3 fails."""
        job, run_dir = self._run_partial_failure(tmp_path, monkeypatch)
        result_path = run_dir / "results" / "result_record.json"
        result_data = json.loads(result_path.read_text(encoding="utf-8"))
        assert result_data["metrics"]["repeats_completed"] == 2


# ---------------------------------------------------------------------------
# 6. Directory structure (Req 7.1, 7.2, 7.3)
# ---------------------------------------------------------------------------


class TestDirectoryStructure:
    """Tests for zero-padded directory naming."""

    def test_pad_width_3_replicas_single_digit(self, tmp_path: Path, monkeypatch) -> None:
        """For repeats=3, directories are replica_0, replica_1, replica_2 (no padding needed)."""
        system_pdb = _write(tmp_path / "system.pdb", "ATOM\n")
        run_dir = tmp_path / "runs" / "pad_test"
        registry = tmp_path / "registry.sqlite"
        cfg = PlainMDConfig(
            system_pdb_path=system_pdb,
            run_directory=run_dir,
            registry_path=registry,
            backend="local",
            repeats=3,
            seed=7,
        )
        wf = PlainMDWorkflow(cfg)
        job = wf.prepare_job()

        class FakeBackend:
            def submit(self, child_job: Job, run_callable):
                child_run_dir = Path(child_job.run_directory)
                results_dir = child_run_dir / "results"
                results_dir.mkdir(parents=True, exist_ok=True)
                child_job.status = JobStatus.COMPLETED
                result = Result(
                    job_id=child_job.id,
                    tool_name="plain-md",
                    status=JobStatus.COMPLETED,
                    metrics={},
                    paths={},
                    extra={},
                )
                result.save(results_dir / "result_record.json")
                child_job.save_metadata(child_run_dir / "metadata.json")
                return None

        monkeypatch.setattr(
            "cadd_md.plain_md.workflow.build_backend",
            lambda *args, **kwargs: FakeBackend(),
        )

        wf.submit_prepared_job(job)

        # For repeats=3, pad_width = len(str(3-1)) = 1, so replica_0, replica_1, replica_2
        for i in range(3):
            assert (run_dir / f"replica_{i}").exists()

    def test_pad_width_12_replicas_two_digits(self, tmp_path: Path, monkeypatch) -> None:
        """For repeats=12, directories are replica_00..replica_11."""
        system_pdb = _write(tmp_path / "system.pdb", "ATOM\n")
        run_dir = tmp_path / "runs" / "pad_test_12"
        registry = tmp_path / "registry.sqlite"
        cfg = PlainMDConfig(
            system_pdb_path=system_pdb,
            run_directory=run_dir,
            registry_path=registry,
            backend="local",
            repeats=12,
            seed=7,
        )
        wf = PlainMDWorkflow(cfg)
        job = wf.prepare_job()

        class FakeBackend:
            def submit(self, child_job: Job, run_callable):
                child_run_dir = Path(child_job.run_directory)
                results_dir = child_run_dir / "results"
                results_dir.mkdir(parents=True, exist_ok=True)
                child_job.status = JobStatus.COMPLETED
                result = Result(
                    job_id=child_job.id,
                    tool_name="plain-md",
                    status=JobStatus.COMPLETED,
                    metrics={},
                    paths={},
                    extra={},
                )
                result.save(results_dir / "result_record.json")
                child_job.save_metadata(child_run_dir / "metadata.json")
                return None

        monkeypatch.setattr(
            "cadd_md.plain_md.workflow.build_backend",
            lambda *args, **kwargs: FakeBackend(),
        )

        wf.submit_prepared_job(job)

        # For repeats=12, pad_width = len(str(12-1)) = 2, so replica_00..replica_11
        for i in range(12):
            expected_name = f"replica_{i:02d}"
            assert (run_dir / expected_name).exists(), f"{expected_name} should exist"

    def test_child_dirs_have_config_and_metadata(
        self, tmp_path: Path, monkeypatch
    ) -> None:
        """Each child dir has config.json and metadata.json."""
        system_pdb = _write(tmp_path / "system.pdb", "ATOM\n")
        run_dir = tmp_path / "runs" / "structure_test"
        registry = tmp_path / "registry.sqlite"
        cfg = PlainMDConfig(
            system_pdb_path=system_pdb,
            run_directory=run_dir,
            registry_path=registry,
            backend="local",
            repeats=3,
            seed=99,
        )
        wf = PlainMDWorkflow(cfg)
        job = wf.prepare_job()

        class FakeBackend:
            def submit(self, child_job: Job, run_callable):
                child_run_dir = Path(child_job.run_directory)
                results_dir = child_run_dir / "results"
                results_dir.mkdir(parents=True, exist_ok=True)
                child_job.status = JobStatus.COMPLETED
                result = Result(
                    job_id=child_job.id,
                    tool_name="plain-md",
                    status=JobStatus.COMPLETED,
                    metrics={},
                    paths={},
                    extra={},
                )
                result.save(results_dir / "result_record.json")
                child_job.save_metadata(child_run_dir / "metadata.json")
                return None

        monkeypatch.setattr(
            "cadd_md.plain_md.workflow.build_backend",
            lambda *args, **kwargs: FakeBackend(),
        )

        wf.submit_prepared_job(job)

        for i in range(3):
            replica_dir = run_dir / f"replica_{i}"
            assert (replica_dir / "config.json").exists()
            assert (replica_dir / "metadata.json").exists()

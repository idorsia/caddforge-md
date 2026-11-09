"""Failure-injection checks for scratch, retrying publication and recovery."""

from pathlib import Path
from types import SimpleNamespace
import json
import os
import shutil
import threading

import pytest

from caddforge.core import Job, JobStatus, Result
from caddforge.core.artifact_sync import ArtifactSyncQueue
from caddforge.core.runtime_context import allocated_runtime_context
from cadd_md.gamd import GaMDConfig, GaMDWorkflow
from cadd_md.gamd.preparation import atomic_json
from cadd_md.gamd.runtime import RuntimeFiles
from cadd_md.structure_contract import sha256_file


def patch_directory_scan(monkeypatch, scan):
    """Intercept both os.walk and Python 3.10 pathlib's cached scanner."""
    monkeypatch.setattr(os, "scandir", scan)
    accessor = getattr(Path, "_accessor", None)
    if accessor is not None:
        monkeypatch.setattr(type(accessor), "scandir", staticmethod(scan))


@pytest.mark.parametrize("outage", ["checkpoint", "journal"])
def test_checkpoint_retention_waits_for_persistent_commit_and_recovers(tmp_path, monkeypatch, outage):
    from cadd_md.gamd.checkpoints import commit_checkpoint

    config, job, context = runtime_job(tmp_path, monkeypatch)
    real_copy = ArtifactSyncQueue._copy_atomically
    available = True

    def copy(source, target):
        if not available and (
            (outage == "checkpoint" and target.suffix == ".chk")
            or (outage == "journal" and target.name == "committed.json")
        ):
            raise OSError("persistent storage temporarily unavailable")
        real_copy(source, target)

    monkeypatch.setattr(ArtifactSyncQueue, "_copy_atomically", staticmethod(copy))
    with RuntimeFiles(config, context, job.id) as runtime:
        # Drive worker passes explicitly to cover both dependency failures and
        # superseded snapshots without timing-sensitive thread assertions.
        monkeypatch.setattr(runtime.queue, "start", lambda: None)
        sim = runtime.work / "simulation"
        sim.mkdir()
        record = {"schema_version": 1, "chunks": []}
        for step in range(1, 9):
            checkpoint = sim / f"chunk-{step - 1}-{step}-12345678.chk"
            checkpoint.write_text(str(step))
            record["chunks"].append({
                "start": step - 1, "end": step, "sha256": {checkpoint.name: sha256_file(checkpoint)},
            })
            record.update(step=step, checkpoint=checkpoint.name)
            commit_checkpoint(sim / "committed.json", record, [checkpoint], runtime.publish)
            runtime.queue._copy_pending_once()
            if step == 3:
                available = False
        shared = runtime.output / "simulation"
        assert json.loads((shared / "committed.json").read_text())["step"] == 3
        assert len(list(sim.glob("*.chk"))) == 8
        for step in (1, 2, 3):
            assert (shared / f"chunk-{step - 1}-{step}-12345678.chk").exists()
        future = "chunk-8-9-12345678.chk"
        (sim / future).write_text("newer producer checkpoint")
        (shared / future).write_text("newer published checkpoint")
        available = True
        runtime.queue._copy_pending_once()
        assert runtime.queue.report.complete
        expected = {f"chunk-{step - 1}-{step}-12345678.chk" for step in (6, 7, 8)} | {future}
        assert {p.name for p in sim.glob("*.chk")} == expected
        assert {p.name for p in shared.glob("*.chk")} == expected
        assert json.loads((shared / "committed.json").read_text())["step"] == 8


def checkpoint_producer(runtime):
    from cadd_md.gamd.checkpoints import commit_checkpoint

    sim = runtime.work / "simulation"
    sim.mkdir(exist_ok=True)
    record = {"schema_version": 1, "chunks": []}

    def produce(step):
        checkpoint = sim / f"chunk-{step - 1}-{step}-12345678.chk"
        checkpoint.write_text(str(step))
        record["chunks"].append(
            {
                "start": step - 1,
                "end": step,
                "sha256": {checkpoint.name: sha256_file(checkpoint)},
            }
        )
        record.update(step=step, checkpoint=checkpoint.name)
        commit_checkpoint(sim / "committed.json", record, [checkpoint], runtime.publish)

    return produce, record


def test_live_checkpoint_retention_advances_without_a_producer_pause(
    tmp_path, monkeypatch
):
    config, job, context = runtime_job(tmp_path, monkeypatch)
    with RuntimeFiles(config, context, job.id) as runtime:
        monkeypatch.setattr(runtime.queue, "start", lambda: None)
        produce, record = checkpoint_producer(runtime)
        real_copy = ArtifactSyncQueue._copy_atomically
        producing = True

        def copy(source, target):
            real_copy(source, target)
            if producing and target.suffix == ".chk":
                produce(record["step"] + 1)

        monkeypatch.setattr(ArtifactSyncQueue, "_copy_atomically", staticmethod(copy))
        produce(1)
        frontiers = []
        for _ in range(12):
            runtime.queue._copy_pending_once()
            frontier = json.loads(
                (runtime.output / "simulation/committed.json").read_text()
            )["step"]
            frontiers.append(frontier)
            assert len(list((runtime.output / "simulation").glob("*.chk"))) <= 4
        assert frontiers == sorted(set(frontiers))
        producing = False
    assert runtime.sync_report()["complete"]
    assert runtime.retention_report()["complete"]
    assert len(list((runtime.output / "simulation").glob("*.chk"))) == 3
    assert len(list((runtime.work / "simulation").glob("*.chk"))) == 3


@pytest.mark.parametrize("recover", [False, True])
def test_final_cleanup_retries_and_only_warns_after_scientific_success(
    tmp_path, monkeypatch, recover
):
    config, job, context = runtime_job(tmp_path, monkeypatch)
    original = Path.unlink
    failures = []
    denied = context.results_dir / "gamd/simulation/chunk-0-1-12345678.chk"

    def unlink(path, *args, **kwargs):
        if path == denied and (not recover or not failures):
            failures.append(1)
            raise PermissionError("synthetic share deletion denied")
        return original(path, *args, **kwargs)

    monkeypatch.setattr(Path, "unlink", unlink)
    workflow = GaMDWorkflow(config, role="pilot")

    def science(job, ctx, runtime):
        monkeypatch.setattr(runtime.queue, "start", lambda: None)
        produce, _ = checkpoint_producer(runtime)
        for step in range(1, 5):
            produce(step)
            runtime.queue._copy_pending_once()
        return Result(job.id, "gamd", JobStatus.COMPLETED)

    monkeypatch.setattr(workflow, "_execute", science)
    result = workflow.run(job, context)
    assert result.status == JobStatus.COMPLETED
    assert result.extra["synchronization"]["complete"]
    assert result.extra["checkpoint_retention"]["complete"] is recover
    assert len(list((context.results_dir / "gamd/simulation").glob("*.chk"))) == (
        3 if recover else 4
    )
    assert not context.scratch_dir.joinpath(".caddforge-retain").exists()
    if not recover:
        assert result.metrics["checkpoint_cleanup_warnings"] == 1
        assert len(failures) >= 3
        assert (
            "checkpoint cleanup remains incomplete"
            in (Path(job.run_directory) / "worker.log").read_text()
        )


def test_resume_staging_does_not_require_filesystem_metadata_operations(
    tmp_path, monkeypatch
):
    config, job, context = runtime_job(tmp_path, monkeypatch)
    config.resume = True
    output = context.results_dir / "gamd"
    (output / "simulation").mkdir(parents=True)
    (output / "simulation/checkpoint.chk").write_text("preserved checkpoint bytes")

    def denied(*args, **kwargs):
        raise PermissionError("filesystem metadata operations forbidden")

    monkeypatch.setattr(shutil, "copystat", denied)
    workflow = GaMDWorkflow(config, role="replica")

    def execute(job, ctx, runtime):
        assert (runtime.work / "simulation/checkpoint.chk").read_text() == "preserved checkpoint bytes"
        return Result(job.id, "gamd", JobStatus.COMPLETED)

    monkeypatch.setattr(workflow, "_execute", execute)
    result = workflow.run(job, context)
    assert result.status == JobStatus.COMPLETED


def runtime_job(tmp_path, monkeypatch):
    source = tmp_path / "protein.pdb"
    source.write_text("input bytes")
    config = GaMDConfig(
        protein_pdb_path=source,
        production_ns=1,
        seed=42,
        run_directory=tmp_path / "shared",
        registry_path=tmp_path / "registry.sqlite",
        result_sync_interval_seconds=0.01,
        input_retry_delay_seconds=0.001,
    )
    job = Job(
        id="worker",
        tool_name="gamd",
        backend="slurm",
        run_directory=config.run_directory,
        metadata={"master_seed": 42},
    )
    monkeypatch.setenv("SLURM_JOB_ID", "123")
    monkeypatch.setenv("SLURM_TMPDIR", str(tmp_path / "node-scratch"))
    return config, job, allocated_runtime_context(job)


@pytest.mark.parametrize("operation", ["publish", "remap_reports"])
def test_runtime_scans_prune_private_directories_before_descending(tmp_path, monkeypatch, operation):
    config, job, context = runtime_job(tmp_path, monkeypatch)
    with RuntimeFiles(config, context, job.id) as runtime:
        monkeypatch.setattr(runtime.queue, "start", lambda: None)
        scientific = runtime.work / "simulation/data.txt"
        scientific.parent.mkdir()
        scientific.write_text("scientific evidence")
        report = runtime.work / "simulation/analysis.json"
        atomic_json(report, {"artifact": str(scientific)})
        for private in (".snapshots/deleting", ".inputs/retained"):
            directory = runtime.work / private
            directory.mkdir(parents=True)
            (directory / "analysis.json").write_text("not a scientific report")
        original = os.scandir

        def scan(directory):
            path = Path(directory)
            if path.is_relative_to(runtime.work):
                assert not any(part.startswith(".") for part in path.relative_to(runtime.work).parts), (
                    "Private directories can disappear concurrently and must never be scanned"
                )
            return original(directory)

        patch_directory_scan(monkeypatch, scan)
        getattr(runtime, operation)()
        if operation == "remap_reports":
            assert json.loads(report.read_text())["artifact"] == str(runtime.output / "simulation/data.txt")
    if operation == "publish":
        assert runtime.sync_report()["complete"]
        assert (runtime.output / "simulation/data.txt").read_text() == "scientific evidence"


def test_runtime_scan_propagates_scientific_directory_errors(tmp_path, monkeypatch):
    config, job, context = runtime_job(tmp_path, monkeypatch)
    with RuntimeFiles(config, context, job.id) as runtime:
        scientific = runtime.work / "simulation"
        scientific.mkdir()
        original = os.scandir

        def scan(directory):
            if Path(directory) == scientific:
                raise PermissionError("Scientific artifacts are inaccessible")
            return original(directory)

        patch_directory_scan(monkeypatch, scan)
        with pytest.raises(PermissionError, match="Scientific artifacts"):
            runtime.publish()


def pilot_preparation(tmp_path):
    """A completed pilot's immutable, pre-dynamics preparation manifest."""
    source = tmp_path / "pilot-preparation"
    source.mkdir()
    (source / "prepared.prmtop").write_text("frozen ligand charges")
    (source / "prepared.inpcrd").write_text("pre-dynamics coordinates")
    (source / "atom_mapping.json").write_text("{}")
    summary = source / "preparation_summary.json"
    atomic_json(
        summary,
        {
            "status": "completed",
            "model_hash": "pilot-model",
            "file_sha256": {p.name: sha256_file(p) for p in source.iterdir()},
        },
    )
    return Result(
        "pilot", "gamd", JobStatus.COMPLETED,
        paths={
            "preparation_summary": summary,
            "prepared_topology": source / "prepared.prmtop",
            "prepared_coordinates": source / "prepared.inpcrd",
            "atom_mapping": source / "atom_mapping.json",
        },
        extra={"preparation_summary_sha256": sha256_file(summary)},
    )


@pytest.mark.parametrize("legacy_pilot", [False, True])
def test_replicas_stage_verified_pilot_inputs_with_transient_copy_failure(
    tmp_path, monkeypatch, legacy_pilot
):
    config, job, context = runtime_job(tmp_path, monkeypatch)
    pilot = pilot_preparation(tmp_path)
    if legacy_pilot:
        del pilot.paths["prepared_topology"], pilot.paths["prepared_coordinates"]
        pilot.extra.clear()
    attempts = []
    real_copy = shutil.copyfile

    def flaky(source, destination, *args, **kwargs):
        attempts.append(Path(source).name)
        if len(attempts) == 1:
            raise OSError("temporary share outage")
        return real_copy(source, destination, *args, **kwargs)

    monkeypatch.setattr(shutil, "copyfile", flaky)
    workflow = GaMDWorkflow(config, role="replica")
    with RuntimeFiles(config, context, job.id) as runtime:
        imported = workflow._replica_preparation_config(
            pilot, {"model_hash": "pilot-model"}, runtime
        )
        assert imported.amber_topology_path.read_text() == "frozen ligand charges"
        assert imported.amber_coordinates_path.read_text() == "pre-dynamics coordinates"
        assert imported.amber_mapping_path.read_text() == "{}"
        assert imported.amber_topology_path.is_relative_to(context.scratch_dir)
        assert config.amber_topology_path is None
        assert attempts.count("preparation_summary.json") == 2


@pytest.mark.parametrize("changed", ["prepared.prmtop", "prepared.inpcrd", "atom_mapping.json"])
def test_replicas_reject_changed_pilot_prepared_files(tmp_path, monkeypatch, changed):
    config, job, context = runtime_job(tmp_path, monkeypatch)
    pilot = pilot_preparation(tmp_path)
    (pilot.paths["preparation_summary"].parent / changed).write_text("tampered")
    with RuntimeFiles(config, context, job.id) as runtime:
        with pytest.raises(ValueError, match="Pilot prepared input checksum changed"):
            GaMDWorkflow(config, role="replica")._replica_preparation_config(
                pilot, {"model_hash": "pilot-model"}, runtime
            )


@pytest.mark.parametrize("committed", [False, True])
def test_resume_preserves_old_preparation_and_never_changes_committed_model(
    tmp_path, monkeypatch, committed
):
    config, job, context = runtime_job(tmp_path, monkeypatch)
    config.resume = True
    pilot = pilot_preparation(tmp_path)
    with RuntimeFiles(config, context, job.id) as runtime:
        atomic_json(
            runtime.work / "preparation/preparation_summary.json",
            {"status": "completed", "model_hash": "different-am1-bcc-charges"},
        )
        (runtime.work / "preparation/old-evidence.txt").write_text("retain original fit")
        if committed:
            atomic_json(runtime.work / "simulation/committed.json", {"step": 100})
            with pytest.raises(ValueError, match="Committed replica uses a different"):
                GaMDWorkflow(config, role="replica")._replica_preparation_config(
                    pilot, {"model_hash": "pilot-model"}, runtime
                )
            assert (runtime.work / "preparation/old-evidence.txt").is_file()
        else:
            imported = GaMDWorkflow(config, role="replica")._replica_preparation_config(
                pilot, {"model_hash": "pilot-model"}, runtime
            )
            assert imported.resume is False
            assert config.resume is True
            archives = list(runtime.work.glob("preparation-attempt-*"))
            assert len(archives) == 1
            assert (archives[0] / "old-evidence.txt").read_text() == "retain original fit"
            assert not (runtime.work / "preparation").exists()


@pytest.mark.parametrize("changed", ["summary", "model", "missing_checksum"])
def test_replicas_require_a_verified_complete_pilot_manifest(tmp_path, monkeypatch, changed):
    config, job, context = runtime_job(tmp_path, monkeypatch)
    pilot = pilot_preparation(tmp_path)
    path = pilot.paths["preparation_summary"]
    summary = json.loads(path.read_text())
    if changed == "summary":
        path.write_text("tampered")
        message = "Pilot preparation summary checksum changed"
    else:
        if changed == "model":
            summary["model_hash"] = "different-model"
            message = "Pilot preparation does not match"
        else:
            summary["file_sha256"].pop("prepared.prmtop")
            message = "Pilot preparation has no checksum"
        atomic_json(path, summary)
        pilot.extra["preparation_summary_sha256"] = sha256_file(path)
    with RuntimeFiles(config, context, job.id) as runtime:
        with pytest.raises(ValueError, match=message):
            GaMDWorkflow(config, role="replica")._replica_preparation_config(
                pilot, {"model_hash": "pilot-model"}, runtime
            )


@pytest.mark.parametrize("recover", [True, False])
def test_simulation_continues_while_share_copies_fail(tmp_path, monkeypatch, recover):
    config, job, context = runtime_job(tmp_path, monkeypatch)
    from cadd_md.gamd import engine, preparation

    available, attempted = threading.Event(), threading.Event()
    available.set()
    shared = Path(job.run_directory)
    real_copy = shutil.copyfile

    def flaky(src, dst, *args, **kwargs):
        if Path(dst).is_relative_to(shared) and not available.is_set():
            attempted.set()
            raise OSError("temporary network loss")
        return real_copy(src, dst, *args, **kwargs)

    monkeypatch.setattr(shutil, "copyfile", flaky)

    def prepare(cfg, directory, master):
        assert cfg.protein_pdb_path.is_relative_to(context.scratch_dir)
        assert cfg.protein_pdb_path.read_text() == "input bytes"
        atomic_json(directory / "preparation_summary.json", {"status": "completed"})
        (directory / "topology.pdb").write_text("toy")
        return SimpleNamespace(
            summary={"model_hash": "same"}, topology_path=directory / "topology.pdb",
            topology=SimpleNamespace(atoms=lambda: iter(()), bonds=lambda: iter(()))
        )

    steps = []

    def pilot(prepared, cfg, out, master, cpus, publish):
        available.clear()
        runtime = publish.__self__
        for step in range(1, 4):
            out.mkdir(parents=True, exist_ok=True)
            (out / f"chunk-{step}.chk").write_text(str(step))
            atomic_json(
                out / "pilot_progress.json", {"step": step, "checkpoint": f"chunk-{step}.chk"}
            )
            print(f"production continues at {step}", flush=True)
            runtime.text_sync._copy_all()
            publish()
            assert attempted.wait(2)
            assert not (runtime.output / "simulation/pilot_progress.json").exists()
            steps.append(step)
        if recover:
            available.set()
        record = {"pilot_ns": 2, "model_hash": "same"}
        atomic_json(out / "calibration.json", record)
        return record

    monkeypatch.setattr(preparation, "prepare_system", prepare)
    monkeypatch.setattr(engine, "run_pilot", pilot)
    workflow = GaMDWorkflow(config, role="pilot")
    result = workflow.run(job, context)
    assert steps == [1, 2, 3]
    assert workflow.config is config
    assert result.status == (JobStatus.COMPLETED if recover else JobStatus.FAILED)
    work = context.scratch_subdir("gamd_worker")
    assert work.is_relative_to(context.scratch_dir)
    if recover:
        assert result.extra["synchronization"]["complete"]
        assert result.extra["synchronization"]["logs_complete"]
        assert not (context.scratch_dir / ".caddforge-retain").exists()
        journal = json.loads(
            (result.paths["output_dir"] / "simulation/pilot_progress.json").read_text()
        )
        assert journal["step"] == 3
        assert (result.paths["output_dir"] / "simulation" / journal["checkpoint"]).is_file()
        assert "production continues at 3" in context.stdout_path.read_text()
    else:
        assert (context.scratch_dir / ".caddforge-retain").is_file()
        recovery = json.loads((work / "recovery.json").read_text())
        assert recovery["synchronization"]["pending"]
        assert (work / "simulation/chunk-3.chk").read_text() == "3"


def test_manifest_snapshots_are_immutable_and_final_flush_uses_latest(tmp_path, monkeypatch):
    config, job, context = runtime_job(tmp_path, monkeypatch)
    with RuntimeFiles(config, context, job.id) as runtime:
        monkeypatch.setattr(runtime.queue, "start", lambda: None)
        sim = runtime.work / "simulation"
        sim.mkdir()
        (sim / "first.chk").write_text("1")
        atomic_json(sim / "committed.json", {"step": 1})
        runtime.publish()
        first_snapshot = next(
            p.source for p in runtime.queue.report.pending if p.destination.name == "committed.json"
        )
        (sim / "second.chk").write_text("2")
        atomic_json(sim / "committed.json", {"step": 2})
        runtime.publish()
        assert json.loads(first_snapshot.read_text())["step"] == 1
    assert runtime.sync_report()["complete"]
    assert json.loads((runtime.output / "simulation/committed.json").read_text())["step"] == 2
    assert (runtime.output / "simulation/second.chk").read_text() == "2"


def test_result_metadata_failure_keeps_scratch_even_after_artifacts_copy(tmp_path, monkeypatch):
    config, job, context = runtime_job(tmp_path, monkeypatch)
    from caddforge.core import Result

    workflow = GaMDWorkflow(config, role="pilot")

    def execute(job, ctx, runtime):
        (runtime.work / "valuable.chk").write_text("recover me")
        return Result(job.id, "gamd", JobStatus.COMPLETED)

    monkeypatch.setattr(workflow, "_execute", execute)

    def fail(*args):
        raise OSError("share unavailable during final metadata write")

    monkeypatch.setattr(workflow, "_save_result", fail)
    with pytest.raises(OSError, match="final metadata"):
        workflow.run(job, context)
    assert (context.scratch_dir / ".caddforge-retain").is_file()
    recovery = json.loads((context.scratch_subdir("gamd_worker") / "recovery.json").read_text())
    assert recovery["result"]["extra"]["result_persistence_error"]


def test_startup_input_copy_retries_and_stages_bytes(tmp_path, monkeypatch):
    config, job, context = runtime_job(tmp_path, monkeypatch)
    from cadd_md.gamd import runtime as runtime_module

    real = runtime_module.copy_verified
    calls = []

    def flaky(source, destination):
        calls.append(destination)
        if len(calls) == 1:
            raise OSError("share temporarily unavailable")
        real(source, destination)

    monkeypatch.setattr(runtime_module, "copy_verified", flaky)
    with RuntimeFiles(config, context, job.id) as runtime:
        staged = runtime.stage_config()
        assert staged.protein_pdb_path.read_bytes() == config.protein_pdb_path.read_bytes()
        assert staged.protein_pdb_path.is_relative_to(context.scratch_dir)
    assert len(calls) == 2


def test_checkpoint_publication_waits_for_preparation_record(tmp_path, monkeypatch):
    config, job, context = runtime_job(tmp_path, monkeypatch)
    real = ArtifactSyncQueue._copy_atomically

    def fail_preparation(source, target):
        if target.name == "preparation_summary.json":
            raise OSError("preparation record unavailable")
        real(source, target)

    monkeypatch.setattr(ArtifactSyncQueue, "_copy_atomically", staticmethod(fail_preparation))
    with RuntimeFiles(config, context, job.id) as runtime:
        atomic_json(runtime.work / "preparation/preparation_summary.json", {"status": "completed"})
        sim = runtime.work / "simulation"
        sim.mkdir()
        (sim / "checkpoint.chk").write_text("state")
        atomic_json(sim / "committed.json", {"step": 1})
        runtime.publish()
    assert not runtime.sync_report()["complete"]
    assert (runtime.output / "simulation/checkpoint.chk").is_file()
    assert not (runtime.output / "simulation/committed.json").exists()


def test_framework_failure_after_gamd_returns_still_retains_worker_scratch(tmp_path, monkeypatch):
    from caddforge.core import Result
    from caddforge.core.lifecycle import execute_job
    from caddforge.core.execution import load_result_for_job

    config, job, context = runtime_job(tmp_path, monkeypatch)
    workflow = GaMDWorkflow(config, role="pilot")

    def science(job, ctx, runtime):
        (runtime.work / "valuable.chk").write_text("recover me")
        return Result(job.id, "gamd", JobStatus.COMPLETED)

    monkeypatch.setattr(workflow, "_execute", science)
    real = Result.save

    def late_failure(result, path):
        if path.name == "results.json":
            raise OSError("late framework publication failed")
        real(result, path)

    monkeypatch.setattr(Result, "save", late_failure)
    with pytest.raises(OSError, match="late framework"):
        execute_job(job, workflow.run, context, registry_path=config.registry_path)
    assert (context.scratch_dir / ".caddforge-retain").exists()
    assert (context.scratch_subdir("gamd_worker") / "valuable.chk").read_text() == "recover me"
    assert (context.scratch_dir / "recovery-worker.json").exists()
    assert load_result_for_job(job) is None


def test_async_campaign_dispatch_does_not_publish_a_failed_scientific_stage(tmp_path, monkeypatch):
    config, job, context = runtime_job(tmp_path, monkeypatch)
    workflow = GaMDWorkflow(config, role="root")
    submitted = []
    monkeypatch.setattr(workflow, "submit_prepared_job", lambda candidate: submitted.append(candidate.id))
    monkeypatch.setattr("cadd_md.gamd.workflow.load_result_for_job", lambda candidate: None)
    with pytest.raises(RuntimeError, match="Asynchronous simulation submitted"):
        workflow.run(job, context)
    assert submitted == [job.id]
    assert not (Path(job.run_directory) / "results/progress.json").exists()

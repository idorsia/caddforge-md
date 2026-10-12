"""Runtime evidence must survive a failed calculation and scratch copy-back."""

import json
from pathlib import Path

import pytest

from caddforge.core.job import JobStatus
from caddforge.core.job_registry import get_job
from test_openbpmd_structure_validation import setup_workflow, ATOM


@pytest.mark.parametrize("incomplete_copy", [False, True])
def test_failed_runtime_evidence_survives_scratch(
    tmp_path, monkeypatch, incomplete_copy
):
    workflow = setup_workflow(tmp_path, ATOM)
    scratch = tmp_path / "scratch"
    monkeypatch.setattr(workflow, "_resolve_work_root", lambda *a, **k: scratch)
    monkeypatch.setattr(
        workflow, "_preprocess_system", lambda *a: (tmp_path / "rst", tmp_path / "top")
    )

    def fail_runtime(structure, topology, output, *args, **kwargs):
        (output / "runtime_summary.json").write_text(
            json.dumps({"status": "failed", "error": "generated dynamics failure"})
        )
        (output / "partial.npz").write_bytes(b"generated partial trajectory evidence")
        raise RuntimeError("generated dynamics failure")

    monkeypatch.setattr(workflow, "_run_openbpmd", fail_runtime)
    if incomplete_copy:
        original = workflow._copytree_with_metadata_fallback

        def copy(source, target):
            original(source, target)
            (target / "partial.npz").unlink()

        monkeypatch.setattr(workflow, "_copytree_with_metadata_fallback", copy)
    result = workflow.run(workflow.prepare_job())
    assert result.status is JobStatus.FAILED
    assert scratch.exists() == incomplete_copy
    output = Path(result.paths["simulation_output_dir"])
    assert (
        output / "partial.npz"
    ).read_bytes() == b"generated partial trajectory evidence"
    assert (
        json.loads(Path(result.paths["runtime_summary"]).read_text())["error"]
        == "generated dynamics failure"
    )
    if incomplete_copy:
        assert "Incomplete runtime copy" in result.metrics["error"]
    human = json.loads(Path(result.paths["results_json"]).read_text())
    canonical = json.loads((tmp_path / "run/results/result_record.json").read_text())
    assert human["status"] == canonical["status"] == result.status.value
    assert human["error"] == result.metrics["error"]


def test_runtime_copy_corruption_changes_success_to_failure(tmp_path, monkeypatch):
    workflow = setup_workflow(tmp_path, ATOM)
    scratch = tmp_path / "scratch"
    monkeypatch.setattr(workflow, "_resolve_work_root", lambda *a, **k: scratch)
    monkeypatch.setattr(
        workflow, "_preprocess_system", lambda *a: (tmp_path / "rst", tmp_path / "top")
    )

    def runtime(structure, topology, output, *args, **kwargs):
        (output / "runtime_summary.json").write_text('{"status": "completed"}')
        (output / "coordinates.npz").write_bytes(b"valid")

    monkeypatch.setattr(workflow, "_run_openbpmd", runtime)
    monkeypatch.setattr(
        workflow, "_run_averaged_analysis", lambda *a: {"CompScore": 1.0}
    )
    original = workflow._copytree_with_metadata_fallback

    def corrupt_copy(source, target):
        original(source, target)
        (target / "coordinates.npz").write_bytes(b"wrong")

    monkeypatch.setattr(workflow, "_copytree_with_metadata_fallback", corrupt_copy)
    result = workflow.run(workflow.prepare_job())
    assert result.status is JobStatus.FAILED
    assert scratch.is_dir()
    assert "Incomplete runtime copy" in result.metrics["error"]
    assert (
        Path(result.paths["simulation_output_dir"]) / "coordinates.npz"
    ).read_bytes() == b"valid"
    human = json.loads(Path(result.paths["results_json"]).read_text())
    assert human["status"] == result.status.value
    assert human["error"] == result.metrics["error"]


def generated_retention_workflow(tmp_path, monkeypatch, *, runtime_fails=False):
    workflow = setup_workflow(tmp_path, ATOM)
    scratch = tmp_path / "scratch"
    monkeypatch.setattr(workflow, "_resolve_work_root", lambda *a, **k: scratch)

    def prepare(prep, *args):
        (prep / "structure_validation/empty").mkdir(parents=True)
        (prep / "structure_validation/check.json").write_text('{"valid":true}')
        (prep / "generated.rst7").write_bytes(b"generated coordinates")
        (prep / "generated.prmtop").write_bytes(b"generated topology")
        return prep / "generated.rst7", prep / "generated.prmtop"

    def runtime(structure, topology, output, *args, **kwargs):
        (output / "partial.npz").write_bytes(b"generated runtime")
        if runtime_fails:
            raise RuntimeError("original scientific failure")

    monkeypatch.setattr(workflow, "_preprocess_system", prepare)
    monkeypatch.setattr(workflow, "_run_openbpmd", runtime)
    monkeypatch.setattr(workflow, "_run_averaged_analysis", lambda *a: {"CompScore": 1.0})
    return workflow, scratch


@pytest.mark.parametrize("runtime_fails", [False, True])
def test_all_retention_paths_work_without_filesystem_metadata(tmp_path, monkeypatch, runtime_fails):
    import shutil

    workflow, scratch = generated_retention_workflow(tmp_path, monkeypatch, runtime_fails=runtime_fails)
    def deny_metadata(*args, **kwargs):
        raise PermissionError("generated filesystem disallows metadata")
    for name in ["copytree", "copy2", "copystat"]:
        monkeypatch.setattr(shutil, name, deny_metadata)
    # Copying into a destination that already contains files must also work.
    target = tmp_path / "run/results/preparation"
    target.mkdir(parents=True)
    (target / "existing.txt").write_text("keep")
    (target / "generated.rst7").write_bytes(b"old coordinates")
    result = workflow.run(workflow.prepare_job())
    assert result.status is (JobStatus.FAILED if runtime_fails else JobStatus.COMPLETED)
    if runtime_fails:
        assert result.metrics["error"] == "original scientific failure"
    assert (Path(result.paths["preparation_dir"]) / "generated.rst7").read_bytes() == b"generated coordinates"
    assert (target / "existing.txt").read_text() == "keep"
    assert (Path(result.paths["simulation_output_dir"]) / "partial.npz").read_bytes() == b"generated runtime"
    assert (Path(result.paths["structure_validation"]) / "check.json").read_text() == '{"valid":true}'
    assert (Path(result.paths["structure_validation"]) / "empty").is_dir()
    assert not scratch.exists()


@pytest.mark.parametrize("kind", ["runtime", "preparation", "validation"])
@pytest.mark.parametrize("fault", ["missing", "corrupt", "write"])
@pytest.mark.parametrize("runtime_fails", [False, True])
def test_retention_fault_preserves_science_error_scratch_and_final_status(
    tmp_path, monkeypatch, caplog, kind, fault, runtime_fails
):
    workflow, scratch = generated_retention_workflow(tmp_path, monkeypatch, runtime_fails=runtime_fails)
    original = workflow._copytree_with_metadata_fallback
    def faulty_copy(source, target):
        selected = target.name == {"runtime": "output", "preparation": "preparation", "validation": "structure_validation"}[kind]
        if selected and fault == "write":
            raise OSError("generated write failure")
        original(source, target)
        if selected:
            path = next(p for p in target.rglob("*") if p.is_file())
            if fault == "missing":
                path.unlink()
            else:
                path.write_bytes(b"x" * path.stat().st_size)
    monkeypatch.setattr(workflow, "_copytree_with_metadata_fallback", faulty_copy)
    job = workflow.prepare_job()
    result = workflow.run(job)
    expected_status = JobStatus.FAILED if runtime_fails or kind != "validation" else JobStatus.COMPLETED
    assert result.status is expected_status
    assert scratch.is_dir()
    if kind == "validation":
        assert result.metrics.get("error") == ("original scientific failure" if runtime_fails else None)
        assert "Could not retain structure validation" in caplog.text
        assert Path(result.paths["structure_validation"]) == scratch / "prep/structure_validation"
        assert (Path(result.paths["structure_validation"]) / "check.json").read_text() == '{"valid":true}'
        assert (Path(result.paths["preparation_dir"]) / "structure_validation/check.json").is_file()
        if not runtime_fails:
            assert result.metrics["comp_score"] == 1.0
    else:
        if runtime_fails:
            assert result.metrics["error"].startswith("original scientific failure;")
        assert f"{kind} copy failed" in result.metrics["error"]
    human = json.loads(Path(result.paths["results_json"]).read_text())
    canonical = json.loads((tmp_path / "run/results/result_record.json").read_text())
    assert human["status"] == canonical["status"] == expected_status.value
    assert human.get("error") == canonical["metrics"].get("error")
    metadata = json.loads((tmp_path / "run/metadata.json").read_text())
    assert metadata["status"] == expected_status.value
    assert job.status is expected_status
    registered_job = get_job(job.id, registry_path=workflow.config.registry_path)
    assert registered_job is not None
    assert registered_job.status is expected_status


def test_metadata_free_copy_same_directory_is_noop(tmp_path):
    workflow = setup_workflow(tmp_path, ATOM)
    source = tmp_path / "same"
    source.mkdir()
    (source / "data").write_bytes(b"unchanged")
    workflow._copytree_with_metadata_fallback(source, source)
    assert (source / "data").read_bytes() == b"unchanged"

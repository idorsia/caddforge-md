"""Generated publication fixtures exercise scratch failure recovery."""

from dataclasses import replace
import json

import pytest

from caddforge.core.job import JobStatus
from caddforge.core.runtime_context import context_from_job
from cadd_md.inducia import DownstreamFanoutError, InduciaWorkflow
from cadd_md.inducia.ranking import FinalPublicationResult
from cadd_md.inducia.workflow import _relocate_publication
from test_inducia_workflow import _config, _mock_protocol, _protocol_results


def test_relocation_is_idempotent_and_rejects_unrelated_paths(tmp_path):
    source, target = tmp_path / "scratch", tmp_path / "durable"
    publication = FinalPublicationResult((), source / "poses.csv", source / "ranking.csv",
                                         source / "complex.pdb", None, source / "ligand.sdf",
                                         source / "pocket.json")
    moved = _relocate_publication(publication, source_root=source, destination_root=target)
    assert moved.best_complex_path == target / "complex.pdb"
    assert moved.best_protein_path is None
    assert moved.best_pocket_manifest_path == target / "pocket.json"
    assert _relocate_publication(moved, source_root=source, destination_root=target) == moved
    mixed = replace(publication, pose_manifest_path=moved.pose_manifest_path)
    assert _relocate_publication(mixed, source_root=source, destination_root=target) == moved
    assert _relocate_publication(publication, source_root=source, destination_root=source) == publication
    with pytest.raises(ValueError, match="outside source and destination"):
        _relocate_publication(replace(publication, best_ligand_path=tmp_path / "other.sdf"),
                              source_root=source, destination_root=target)


@pytest.mark.parametrize("scratch", [False, True])
@pytest.mark.parametrize("failure", ["downstream", "ranking", "validation"])
def test_failure_publication_preserves_primary_error_and_canonical_record(tmp_path, monkeypatch, scratch, failure):
    workflow = InduciaWorkflow(_config(tmp_path))
    template, gnina, downstream = _protocol_results(
        tmp_path, comp_score=1.25 if failure == "validation" else None,
        openbpmd_status="completed" if failure == "validation" else "failed",
    )
    _mock_protocol(workflow, template, gnina, downstream)
    if failure == "downstream":
        def fail(*args, **kwargs):
            raise DownstreamFanoutError("original downstream failure", result=downstream)
        monkeypatch.setattr(workflow, "run_downstream_poses", fail)
    if failure == "validation":
        def fail(*args, **kwargs):
            raise RuntimeError("original validation failure")
        monkeypatch.setattr(workflow, "_validate_publication", fail)

    def unexpected_recopy(*args):
        pytest.fail("Verified output must not be recopied during failure handling")
    monkeypatch.setattr(workflow, "_copy_partial_output", unexpected_recopy)
    job = workflow.prepare_job()
    context = context_from_job(job, allocated_runtime=scratch, scratch_dir=tmp_path / "scratch")
    result = workflow.run(job, context)
    assert result.status is JobStatus.FAILED
    assert "not in the subpath" not in result.extra["error"]
    if failure != "ranking":
        assert result.extra["error"].startswith(f"original {failure} failure")
    assert result.paths["pose_manifest"].is_file()
    assert result.paths["ranking_table"].is_file()
    assert result.extra["progress_log_sync"] == "complete"
    record = json.loads(result.paths["result_record"].read_text())
    assert record["extra"]["error"] == result.extra["error"]
    assert record["status"] == "FAILED"
    assert job.status is JobStatus.FAILED and job.finished_at is not None
    assert workflow._progress_reporter is None
    assert not (tmp_path / "scratch" / f"caddforge_inducia_{job.id}").exists()


@pytest.mark.parametrize("recovery_failure", ["copy", "corruption", "relocation"])
def test_secondary_recovery_errors_do_not_replace_downstream_failure(tmp_path, monkeypatch, recovery_failure):
    workflow = InduciaWorkflow(_config(tmp_path))
    template, gnina, downstream = _protocol_results(tmp_path, comp_score=None, openbpmd_status="failed")
    _mock_protocol(workflow, template, gnina, downstream)
    def downstream_failure(*args, **kwargs):
        raise DownstreamFanoutError("original downstream failure", result=downstream)
    monkeypatch.setattr(workflow, "run_downstream_poses", downstream_failure)
    def copy_failure(*args):
        raise OSError("generated copy failure")
    if recovery_failure != "relocation":
        monkeypatch.setattr(workflow, "_copy_output_tree_verified", copy_failure)
        if recovery_failure == "copy":
            monkeypatch.setattr(workflow, "_copy_partial_output", copy_failure)
        else:
            original = workflow._copy_partial_output
            def corrupt(source, destination):
                original(source, destination)
                path = destination / "pose_manifest.csv"
                path.write_bytes(b"x" * path.stat().st_size)
            monkeypatch.setattr(workflow, "_copy_partial_output", corrupt)
    else:
        def invalid_relocation(*args, **kwargs):
            raise ValueError("generated unrelated path")
        monkeypatch.setattr("cadd_md.inducia.workflow._relocate_publication", invalid_relocation)
    job = workflow.prepare_job()
    context = context_from_job(job, allocated_runtime=True, scratch_dir=tmp_path / "scratch")
    result = workflow.run(job, context)
    assert result.status is JobStatus.FAILED
    assert result.extra["error"].startswith("original downstream failure")
    assert result.extra["recovery_errors"]
    assert result.extra["failure_summaries"]
    assert result.paths["result_record"].is_file()
    for key in ["pose_manifest", "ranking_table", "best_complex"]:
        if key in result.paths:
            assert result.paths[key].is_relative_to(tmp_path / "run/results/output")
    if recovery_failure != "relocation":
        assert result.paths["retained_scratch_dir"].is_dir()
    else:
        assert "pose_manifest" not in result.paths


@pytest.mark.parametrize("scratch", [False, True])
def test_failure_before_publication_still_finalizes_parent(tmp_path, monkeypatch, scratch):
    workflow = InduciaWorkflow(_config(tmp_path))
    def fail(*args, **kwargs):
        raise RuntimeError("generated preparation failure")
    monkeypatch.setattr(workflow, "prepare_template_poses", fail)
    job = workflow.prepare_job()
    context = context_from_job(job, allocated_runtime=scratch, scratch_dir=tmp_path / "scratch")
    result = workflow.run(job, context)
    assert result.status is JobStatus.FAILED
    assert result.extra["error"] == "generated preparation failure"
    assert "pose_manifest" not in result.paths
    assert result.paths["result_record"].is_file()
    assert workflow._progress_reporter is None
    assert job.finished_at is not None

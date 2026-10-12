"""Failure provenance and submission boundaries, using generated inputs only."""

import json
from pathlib import Path

import pytest

from caddforge.core.job import Job, JobStatus
from caddforge.core.result import Result
from cadd_md.inducia import InduciaWorkflow, TemplatePosePreparer
from cadd_md.inducia.runner import ChildPhaseRunner
from test_inducia_template_preparation import _config


def test_all_failed_phesa_parent_keeps_nested_causes_and_missing_canonical_evidence(
    tmp_path, monkeypatch
):
    config = _config(tmp_path)
    results = {}

    def submitter(workflow, child_config, **kwargs):
        root = Path(child_config.run_directory)
        (root / "results").mkdir(parents=True)
        job = Job(
            id=child_config.job_name,
            tool_name="phesa",
            run_directory=root,
            status=JobStatus.FAILED,
        )
        job.save_metadata(root / "metadata.json")
        (root / "stderr.log").write_text("generated worker diagnostic")
        kwargs["prepared_job_callback"](job)
        if child_config.pp_weight != 0:
            result = Result(
                job_id=job.id,
                tool_name="phesa",
                status=JobStatus.FAILED,
                extra={
                    "failures": [
                        {"candidate_id": "query", "error": "generated alignment error"}
                    ]
                },
            )
            result.save(root / "results/result_record.json")
            results[job.id] = result
        return job

    runner = ChildPhaseRunner(
        backend="local",
        max_local_workers=2,
        registry_path=config.registry_path,
        submitter=submitter,
        result_loader=lambda job: results.get(job.id),
    )
    workflow = InduciaWorkflow(config)
    preparer = TemplatePosePreparer(config, phase_runner=runner)
    monkeypatch.setattr(workflow, "prepare_template_poses", preparer.prepare)
    result = workflow.run(workflow.prepare_job())
    assert result.status is JobStatus.FAILED
    assert "20 × generated alignment error" in result.metrics["error"]
    failures = result.extra["failure_summaries"]
    assert len(failures) == 21
    assert {failure["stage"] for failure in failures} == {"phesa"}
    assert all(
        failure["child_job_id"] and failure["pp_weight"] is not None
        for failure in failures
    )
    missing = next(
        f for f in failures if f["failure_kind"] == "missing_canonical_result"
    )
    assert "did not produce canonical" in missing["error"]
    assert "result_record" not in missing["diagnostic_paths"]
    assert Path(missing["diagnostic_paths"]["metadata"]).is_file()
    assert (
        Path(missing["diagnostic_paths"]["stderr_log"]).read_text()
        == "generated worker diagnostic"
    )
    sidecar = json.loads(Path(result.paths["template_failures"]).read_text())
    assert sidecar["schema_version"] == 1 and len(sidecar["failures"]) == 21
    canonical = json.loads(Path(result.paths["result_record"]).read_text())
    assert canonical["extra"]["failure_summaries"] == failures


def test_missing_input_is_rejected_before_submission_and_absolute_paths_survive_roundtrip(
    tmp_path, monkeypatch
):
    from cadd_md.inducia import InduciaConfig

    config = _config(tmp_path)
    submission_root = tmp_path.resolve()
    monkeypatch.chdir(submission_root)
    values = config.model_dump()
    for field in (
        "receptor_pdb_path",
        "query_ligand_sdf_path",
        "template_ligand_sdf_path",
    ):
        values[field] = Path(values[field]).name
    submitted = InduciaConfig.model_validate(values)
    serialized = submitted.model_dump_json()
    worker = tmp_path / "worker"
    worker.mkdir()
    monkeypatch.chdir(worker)
    received = InduciaConfig.model_validate_json(serialized)
    assert received.query_ligand_sdf_path == config.query_ligand_sdf_path
    assert received.receptor_pdb_path.is_absolute()
    values = received.model_dump()
    values["query_ligand_sdf_path"] = tmp_path / "missing.sdf"
    with pytest.raises(ValueError, match="not found|does not exist"):
        InduciaConfig.model_validate(values)


def test_input_disappeared_after_validation_is_reported_at_worker_with_absolute_path(
    tmp_path,
):
    from cadd_md.inducia import TemplatePreparationError
    from cadd_md.inducia.runner import ChildPhaseOutcome

    config = _config(tmp_path)
    missing = config.query_ligand_sdf_path
    missing.unlink()

    class WorkerBackend:
        def run_phase(self, tasks):
            assert len(tasks) == 21
            outcomes = []
            for task in tasks:
                assert task.config.candidate_sdf_files == [missing.resolve()]
                root = Path(task.config.run_directory)
                root.mkdir(parents=True)
                try:
                    # Exercise the installed producer's actual input loader, before Java.
                    task.workflow._candidate_records()
                except ValueError as error:
                    stderr = root / "stderr.log"
                    stderr.write_text(f"Worker directory: {root}\n{error}")
                    outcomes.append(
                        ChildPhaseOutcome(
                            pose_id=task.pose_id,
                            job_id=f"worker-{task.pose_id}",
                            status=JobStatus.FAILED,
                            error=str(error),
                            failure_kind="execution",
                            diagnostic_paths={"stderr_log": str(stderr)},
                        )
                    )
                else:
                    pytest.fail("Disappeared candidate was accepted by worker")
            return tuple(outcomes)

    with pytest.raises(TemplatePreparationError) as error:
        TemplatePosePreparer(config, phase_runner=WorkerBackend()).prepare(
            tmp_path / "stage"
        )
    assert len(error.value.failure_summaries) == 21
    assert all(
        f["child_job_id"] and f["failure_kind"] == "execution"
        for f in error.value.failure_summaries
    )
    assert str(missing) in str(error.value)
    assert all(
        str(missing) in Path(f["diagnostic_paths"]["stderr_log"]).read_text()
        for f in error.value.failure_summaries
    )


def test_openbpmd_failure_keeps_preparation_evidence_in_downstream_aggregate(tmp_path):
    from cadd_md.inducia import DownstreamPoseRecord, DownstreamFanoutResult, DownstreamFanoutError
    from cadd_md.inducia.downstream import InduciaDownstreamRunner
    from cadd_md.inducia.models import write_downstream_manifest
    from cadd_md.inducia.runner import ChildPhaseOutcome
    from test_inducia_downstream import _gnina_result

    pose = _gnina_result(tmp_path, {"pose-a": 0.9}).poses[0]
    summary = tmp_path / "preparation_summary.json"
    summary.write_text('{"status":"failed","error":"generated Reduce failure"}')
    outcome = ChildPhaseOutcome(
        pose_id=pose.pose_id, job_id="openbpmd-child", status=JobStatus.FAILED,
        error="generated Reduce failure", failure_kind="execution",
        diagnostic_paths={"preparation_summary": str(summary)},
    )
    record = InduciaDownstreamRunner._apply_openbpmd_outcome(DownstreamPoseRecord(pose=pose), outcome)
    manifest = write_downstream_manifest([record], tmp_path / "downstream.csv")
    error = DownstreamFanoutError("No scored pose", result=DownstreamFanoutResult(records=(record,), manifest_path=manifest))
    assert "generated Reduce failure" in str(error)
    failure = error.failure_summaries[0]
    assert failure["child_job_id"] == "openbpmd-child"
    assert failure["stage"] == "openbpmd" and failure["failure_kind"] == "execution"
    assert Path(failure["diagnostic_paths"]["preparation_summary"]).is_file()

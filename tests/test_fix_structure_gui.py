"""Preparation uses generated PDBs and actual OpenMM hydrogen repair."""

import json
from pathlib import Path

import pytest
from caddforge.core import JobStatus
from test_fix_structure_workflow import _terminal_input

from cadd_md.fix_structure.gui import tool_spec
from cadd_md.fix_structure.workflow import FixStructureConfig, FixStructureWorkflow
from cadd_md.forcefield_assets import stage_forcefields
from cadd_md.plain_md.workflow import PlainMDConfig, PlainMDWorkflow


def repaired(tmp_path):
    source = _terminal_input(tmp_path, hxt=True)
    config = FixStructureConfig(
        input_pdb=source,
        forcefields=["amber14-all.xml"],
        termini_policy="cap",
        protonation_policy="assign",
        quiet=True,
        run_directory=tmp_path / "repair",
        registry_path=tmp_path / "registry.sqlite",
    )
    workflow = FixStructureWorkflow(config)
    job = workflow.prepare_job()
    result = workflow.run(job)
    assert job.started_at is not None and job.finished_at >= job.started_at
    assert result.status == JobStatus.COMPLETED, result.to_dict()
    return result


def test_real_repair_publishes_indexed_diagnostics_and_explicit_policies(tmp_path):
    pytest.importorskip("openmm")
    result = repaired(tmp_path)
    assert result.paths["gui_analysis_manifest"].is_file()
    assert (
        result.paths["input_structure"].read_bytes()
        == (tmp_path / "input.pdb").read_bytes()
    )
    spec = tool_spec()
    assert spec.terminal_diagnostics
    assert (
        spec.review_adapter(
            FixStructureConfig(
                input_pdb=tmp_path / "input.pdb", forcefields=["amber14-all.xml"]
            )
        )["rows"]["Terminal treatment"]
        == "charged"
    )


def test_plain_md_preserves_repaired_caps_and_verifies_the_exact_record_pair(
    tmp_path, monkeypatch
):
    app = pytest.importorskip("openmm.app")
    from openmm import unit

    result = repaired(tmp_path)
    cfg = PlainMDConfig(
        system_pdb_path=result.paths["output_pdb"],
        protein_states_path=result.paths["protein_states"],
        protein_links_path=result.paths["protein_links"],
        forcefields=["amber14-all.xml"],
        ph=1.0,
    )
    workflow = PlainMDWorkflow(cfg)
    pdb = app.PDBFile(str(cfg.system_pdb_path))
    solvent = []
    monkeypatch.setattr(
        app.Modeller, "addSolvent", lambda self, *a, **k: solvent.append(k)
    )
    prepared = workflow._solvate_complex(
        {"Modeller": app.Modeller, "nanometer": unit.nanometer, "molar": unit.molar},
        pdb,
        app.ForceField(*cfg.forcefields),
    )
    assert [r.name for r in prepared.topology.residues()] == [
        r.name for r in pdb.topology.residues()
    ]
    assert prepared.topology.getNumAtoms() == pdb.topology.getNumAtoms()
    assert solvent
    path = cfg.system_pdb_path
    path.write_text(path.read_text() + "REMARK modified after repair\n")
    with pytest.raises(ValueError, match="does not match"):
        workflow._protein_chemistry()


def test_custom_forcefield_include_closure_is_retained_without_metadata_copy(
    tmp_path, monkeypatch
):
    import os

    parent = tmp_path / "parent.xml"
    child = tmp_path / "child.xml"
    parent.write_text('<ForceField><Include file="child.xml"/></ForceField>')
    child.write_text("<ForceField/>")
    monkeypatch.setattr(
        os,
        "utime",
        lambda *a, **k: (_ for _ in ()).throw(
            PermissionError("timestamps unavailable")
        ),
    )
    outputs = stage_forcefields([str(parent), "amber14-all.xml"], tmp_path / "retained")
    assert outputs[1] == "amber14-all.xml"
    import xml.etree.ElementTree as ET

    retained = Path(ET.parse(outputs[0]).find("Include").get("file"))
    assert retained.read_bytes() == child.read_bytes()
    parent.unlink()
    child.unlink()
    assert Path(outputs[0]).is_file() and retained.is_file()


def test_unresolved_publication_retains_scratch_and_does_not_report_success(
    tmp_path, monkeypatch
):
    from caddforge.core.artifact_sync import ArtifactCopy, ArtifactSyncReport
    from caddforge.core.runtime_context import context_from_job

    import cadd_md.fix_structure.runtime as runtime

    source = tmp_path / "input.pdb"
    source.write_text("synthetic")
    cfg = FixStructureConfig(
        input_pdb=source,
        forcefields=["amber14-all.xml"],
        run_directory=tmp_path / "run",
        registry_path=tmp_path / "registry.sqlite",
    )
    workflow = FixStructureWorkflow(cfg)
    job = workflow.prepare_job()

    def science(**kwargs):
        kwargs["output_pdb"].write_text("synthetic repaired")
        return {}

    monkeypatch.setattr("cadd_md.fix_structure.workflow.fix_structure", science)
    monkeypatch.setattr(
        runtime,
        "publish_closed_tree",
        lambda src, dst: ArtifactSyncReport(
            (), (ArtifactCopy(src, dst, error="outage"),)
        ),
    )
    context = context_from_job(
        job, allocated_runtime=True, scratch_dir=tmp_path / "scratch"
    )
    result = workflow.run(job, context)
    assert result.status == JobStatus.FAILED
    assert result.paths["retained_work_root"].is_dir()
    assert (result.paths["retained_work_root"] / "repair-recovery.json").is_file()


def test_nested_gamd_checkpoint_resume_is_preserved_by_pipeline_recovery(
    tmp_path, monkeypatch
):
    import caddforge.pipeline.workflow as pipeline
    from caddforge.core.execution import load_result_for_job, submit_workflow
    from caddforge.core.job_resume import plan_job_resume, resume_recorded_job
    from caddforge.pipeline import PipelineRunConfig, PipelineSpec, PipelineWorkflow
    from test_gamd_execution import install_toy_preparation_and_pilot, short_config

    from cadd_md.gamd import engine

    install_toy_preparation_and_pilot(tmp_path, monkeypatch)
    source = tmp_path / "protein.pdb"
    source.write_text("synthetic toy model")
    science = short_config(coordinate_storage="trajectory").model_copy(
        update={"protein_pdb_path": source, "repeats": 2, "seed": 42}
    )
    original = engine._advance

    def crash(simulation, count, progress):
        if progress.stage == "replica/1/production" and progress.current >= 10:
            raise RuntimeError("synthetic interruption")
        return original(simulation, count, progress)

    monkeypatch.setattr(engine, "_advance", crash)

    def inline_submit(workflow, cfg, **kwargs):
        kwargs["local_async"] = False
        return submit_workflow(workflow, cfg, **kwargs)

    def inline_resume(*args, **kwargs):
        kwargs["local_async"] = False
        return resume_recorded_job(*args, **kwargs)

    monkeypatch.setattr(pipeline, "submit_workflow", inline_submit)
    monkeypatch.setattr(pipeline, "resume_recorded_job", inline_resume)
    config = PipelineRunConfig(
        pipeline=PipelineSpec.model_validate(
            {
                "stages": [
                    {
                        "id": "calculate",
                        "tool": "md/gamd",
                        "config": science.model_dump(mode="json"),
                    }
                ]
            }
        ),
        run_directory=tmp_path / "runs/chain",
        registry_path=tmp_path / "registry.sqlite",
        poll_interval_seconds=0.01,
    )
    parent = PipelineWorkflow(config).submit(local_async=False)
    assert load_result_for_job(parent).status == JobStatus.FAILED
    ledger = json.loads((parent.run_directory / "pipeline-stages.json").read_text())
    child_id = ledger["calculate"]["job_id"]
    monkeypatch.setattr(engine, "_advance", original)
    review = plan_job_resume(
        parent, registry_path=config.registry_path, runs_root=tmp_path / "runs"
    )
    assert review.eligible, review.blockers
    assert any(t.action == "continue checkpoint" for t in review.tasks)
    resumed = resume_recorded_job(
        parent,
        registry_path=config.registry_path,
        runs_root=tmp_path / "runs",
        idempotency_key="recover-nested-gamd-pipeline",
        expected_fingerprint=review.fingerprint,
        local_async=False,
    )
    assert load_result_for_job(resumed).status == JobStatus.COMPLETED, (
        load_result_for_job(resumed).to_dict()
    )
    assert (
        json.loads((parent.run_directory / "pipeline-stages.json").read_text())[
            "calculate"
        ]["job_id"]
        == child_id
    )


def test_local_forcefield_can_include_a_bundled_forcefield(tmp_path):
    parent = tmp_path / "parent.xml"
    parent.write_text(
        '<ForceField><Include file="amber14/protein.ff14SB.xml"/></ForceField>'
    )
    outputs = stage_forcefields([str(parent)], tmp_path / "retained")
    assert Path(outputs[0]).read_bytes() == parent.read_bytes()
    app = pytest.importorskip("openmm.app")
    app.ForceField(*outputs)

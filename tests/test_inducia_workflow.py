"""Integration tests for parent Inducia execution and result publication."""

from __future__ import annotations

import json
from pathlib import Path

from rdkit import Chem
from rdkit.Chem import AllChem

from caddforge.core.execution import load_result_for_job
from caddforge.core.job import JobStatus
from caddforge.core.runtime_context import context_from_job

from cadd_md.inducia import (
    DownstreamFanoutError,
    DownstreamFanoutResult,
    DownstreamPoseRecord,
    GninaGenerationResult,
    GninaPoseRecord,
    InduciaConfig,
    InduciaWorkflow,
    TemplatePoseRecord,
    TemplatePoseStatus,
    TemplatePreparationResult,
)


def _write_sdf(path: Path) -> Path:
    molecule = Chem.AddHs(Chem.MolFromSmiles("CCO"))
    assert AllChem.EmbedMolecule(molecule, randomSeed=151) == 0
    writer = Chem.SDWriter(str(path))
    try:
        writer.write(molecule)
    finally:
        writer.close()
    return path


def _config(tmp_path: Path) -> InduciaConfig:
    receptor = tmp_path / "receptor.pdb"
    receptor.write_text("END\n", encoding="utf-8")
    return InduciaConfig(
        mode="template",
        receptor_pdb_path=receptor,
        query_ligand_sdf_path=_write_sdf(tmp_path / "query.sdf"),
        template_ligand_sdf_path=_write_sdf(tmp_path / "template.sdf"),
        run_directory=tmp_path / "run",
        registry_path=tmp_path / "registry.sqlite",
        job_name="parent-inducia",
    )


def _protocol_results(
    tmp_path: Path,
    *,
    comp_score: float | None = 1.25,
    openbpmd_status: str = "completed",
) -> tuple[TemplatePreparationResult, GninaGenerationResult, DownstreamFanoutResult]:
    source_ligand = _write_sdf(tmp_path / "aligned.sdf")
    template_pose = TemplatePoseRecord(
        pose_id="template-w025",
        pp_weight=0.25,
        status=TemplatePoseStatus.RETAINED,
        phesa_job_id="phesa-1",
        aligned_ligand_sdf=source_ligand,
        total_similarity=0.9,
        cluster_id="cluster-0001",
        cluster_size=1,
        is_cluster_representative=True,
    )
    template_manifest = tmp_path / "template_manifest.csv"
    template_manifest.write_text("pose_id\n", encoding="utf-8")
    template = TemplatePreparationResult(
        records=(template_pose,),
        representatives=(template_pose,),
        alignment_manifest_path=template_manifest,
        manifest_path=template_manifest,
    )

    gnina_dir = tmp_path / "gnina-output"
    gnina_dir.mkdir()
    gnina_complex = gnina_dir / "complex.pdb"
    gnina_protein = gnina_dir / "protein.pdb"
    gnina_ligand = gnina_dir / "ligand.sdf"
    gnina_complex.write_text("gnina complex\n", encoding="utf-8")
    gnina_protein.write_text("gnina protein\n", encoding="utf-8")
    gnina_ligand.write_text("gnina ligand\n", encoding="utf-8")
    pose = GninaPoseRecord(
        pose_id=template_pose.pose_id,
        mode="template",
        source_pose_id=template_pose.pose_id,
        gnina_pose_rank=1,
        gnina_job_id="gnina-1",
        complex_pdb=gnina_complex,
        protein_pdb=gnina_protein,
        ligand_sdf=gnina_ligand,
        cnn_score=0.87,
    )
    gnina_manifest = tmp_path / "gnina_manifest.csv"
    gnina_manifest.write_text("pose_id\n", encoding="utf-8")
    gnina = GninaGenerationResult(
        poses=(pose,),
        failures=(),
        manifest_path=gnina_manifest,
    )

    hydrated_dir = tmp_path / "hydrated-output"
    hydrated_dir.mkdir()
    hydrated_complex = hydrated_dir / "complex.pdb"
    hydrated_protein = hydrated_dir / "protein.pdb"
    hydrated_ligand = hydrated_dir / "ligand.sdf"
    hydrated_complex.write_text("hydrated complex\n", encoding="utf-8")
    hydrated_protein.write_text("hydrated protein\n", encoding="utf-8")
    hydrated_ligand.write_text("hydrated ligand\n", encoding="utf-8")
    record = DownstreamPoseRecord(
        pose=pose,
        grand_job_id="grand-1",
        grand_status="completed",
        hydrated_complex_pdb=hydrated_complex,
        hydrated_protein_pdb=hydrated_protein,
        hydrated_ligand_sdf=hydrated_ligand,
        cnnscore_rank=1,
        selected_for_openbpmd=True,
        selection_status="selected",
        openbpmd_job_id="openbpmd-1",
        openbpmd_status=openbpmd_status,  # type: ignore[arg-type]
        comp_score=comp_score,
        pose_score=0.75 if comp_score is not None else None,
        contact_score=0.5 if comp_score is not None else None,
        failure_stage="openbpmd" if openbpmd_status == "failed" else None,
        failure_message="synthetic failure" if openbpmd_status == "failed" else None,
    )
    downstream_manifest = tmp_path / "downstream_manifest.csv"
    downstream_manifest.write_text("pose_id\n", encoding="utf-8")
    downstream = DownstreamFanoutResult(
        records=(record,),
        manifest_path=downstream_manifest,
    )
    return template, gnina, downstream


def _mock_protocol(
    workflow: InduciaWorkflow,
    template: TemplatePreparationResult,
    gnina: GninaGenerationResult,
    downstream: DownstreamFanoutResult,
) -> None:
    workflow.prepare_template_poses = (  # type: ignore[method-assign]
        lambda _work_dir, *, parent_job=None: template
    )
    workflow.generate_template_gnina_poses = (  # type: ignore[method-assign]
        lambda _preparation, _work_dir, *, parent_job=None: gnina
    )
    workflow.run_downstream_poses = (  # type: ignore[method-assign]
        lambda _gnina, _work_dir, *, parent_job=None: downstream
    )


def test_parent_workflow_publishes_reloadable_canonical_result(tmp_path: Path) -> None:
    config = _config(tmp_path)
    workflow = InduciaWorkflow(config)
    template, gnina, downstream = _protocol_results(tmp_path)
    _mock_protocol(workflow, template, gnina, downstream)
    job = workflow.prepare_job()

    result = workflow.run(job)

    assert result.status is JobStatus.COMPLETED
    assert result.metrics["poses_generated"] == 1
    assert result.metrics["poses_clustered"] == 1
    assert result.metrics["poses_minimized_or_docked"] == 1
    assert result.metrics["poses_hydrated"] == 1
    assert result.metrics["poses_selected_for_openbpmd"] == 1
    assert result.metrics["poses_scored"] == 1
    assert result.metrics["best_gnina_cnnscore"] == 0.87
    assert result.metrics["best_comp_score"] == 1.25
    assert result.metrics["best_pose_id"] == "template-w025"
    for key in (
        "best_complex",
        "best_protein",
        "best_ligand",
        "ranking_table",
        "pose_manifest",
        "output_dir",
        "summary_json",
        "result_record",
    ):
        assert result.paths[key].exists(), key
    loaded = load_result_for_job(job)
    assert loaded is not None
    assert loaded.to_dict() == result.to_dict()
    summary = json.loads(result.paths["summary_json"].read_text(encoding="utf-8"))
    assert summary["status"] == "COMPLETED"
    assert summary["metrics"]["best_pose_id"] == "template-w025"


def test_allocated_runtime_copies_verified_outputs_back_and_cleans_scratch(
    tmp_path: Path,
) -> None:
    config = _config(tmp_path)
    workflow = InduciaWorkflow(config)
    template, gnina, downstream = _protocol_results(tmp_path)
    _mock_protocol(workflow, template, gnina, downstream)
    job = workflow.prepare_job()
    scratch = tmp_path / "scratch"
    context = context_from_job(
        job,
        allocated_runtime=True,
        scratch_dir=scratch,
    )

    result = workflow.run(job, context)

    assert result.status is JobStatus.COMPLETED
    assert result.paths["output_dir"] == (Path(job.run_directory) / "results" / "output")
    assert all(
        path.is_file()
        for key, path in result.paths.items()
        if key.startswith("best_") or key in {"ranking_table", "pose_manifest"}
    )
    assert result.paths["progress_events"].is_file()
    assert result.extra["progress_log_sync"] == "complete"
    assert "Inducia started" in (Path(job.run_directory) / "stdout.log").read_text(
        encoding="utf-8"
    )
    assert not (scratch / f"caddforge_inducia_{job.id}").exists()
    assert not (scratch / f"caddforge_inducia_{job.id}_logs").exists()


def test_verified_copyback_never_uses_metadata_preserving_copy(
    tmp_path: Path,
    monkeypatch,
) -> None:
    source = tmp_path / "scratch-output"
    destination = tmp_path / "cifs-output"
    (source / "nested" / "empty").mkdir(parents=True)
    (source / "nested" / "result.dat").write_bytes(b"scientific result")

    def reject_metadata_copy(*_args: object, **_kwargs: object) -> None:
        raise AssertionError("metadata-preserving copy must not be used")

    monkeypatch.setattr("cadd_md.inducia.workflow.shutil.copytree", reject_metadata_copy)
    monkeypatch.setattr("cadd_md.inducia.workflow.shutil.copy2", reject_metadata_copy)

    InduciaWorkflow._copy_output_tree_verified(source, destination)

    assert (destination / "nested" / "result.dat").read_bytes() == b"scientific result"
    assert (destination / "nested" / "empty").is_dir()


def test_copyback_failure_returns_failed_result_and_preserves_partial_outputs(
    tmp_path: Path,
) -> None:
    config = _config(tmp_path)
    workflow = InduciaWorkflow(config)
    template, gnina, downstream = _protocol_results(tmp_path)
    _mock_protocol(workflow, template, gnina, downstream)
    job = workflow.prepare_job()
    scratch = tmp_path / "scratch"
    context = context_from_job(job, allocated_runtime=True, scratch_dir=scratch)

    def fail_copyback(_source: Path, _destination: Path) -> None:
        raise RuntimeError("synthetic copy-back verification failure")

    workflow._copy_output_tree_verified = fail_copyback  # type: ignore[method-assign]
    result = workflow.run(job, context)

    assert result.status is JobStatus.FAILED
    assert "copy-back verification failure" in str(result.extra["error"])
    assert result.paths["pose_manifest"].is_file()
    assert result.paths["ranking_table"].is_file()
    assert result.paths["result_record"].is_file()
    assert not (scratch / f"caddforge_inducia_{job.id}").exists()


def test_no_scored_pose_publishes_failure_manifests_and_no_best_paths(tmp_path: Path) -> None:
    config = _config(tmp_path)
    workflow = InduciaWorkflow(config)
    template, gnina, downstream = _protocol_results(
        tmp_path,
        comp_score=None,
        openbpmd_status="failed",
    )
    workflow.prepare_template_poses = (  # type: ignore[method-assign]
        lambda _work_dir, *, parent_job=None: template
    )
    workflow.generate_template_gnina_poses = (  # type: ignore[method-assign]
        lambda _preparation, _work_dir, *, parent_job=None: gnina
    )

    def fail_downstream(
        _gnina: GninaGenerationResult,
        _work_dir: Path,
        *,
        parent_job=None,
    ) -> DownstreamFanoutResult:
        raise DownstreamFanoutError("no survivor", result=downstream)

    workflow.run_downstream_poses = fail_downstream  # type: ignore[method-assign]
    job = workflow.prepare_job()

    result = workflow.run(job)

    assert result.status is JobStatus.FAILED
    assert result.metrics["poses_scored"] == 0
    assert result.paths["pose_manifest"].is_file()
    assert result.paths["ranking_table"].is_file()
    assert "best_complex" not in result.paths
    assert "best_protein" not in result.paths
    assert "best_ligand" not in result.paths
    loaded = load_result_for_job(job)
    assert loaded is not None
    assert loaded.status is JobStatus.FAILED

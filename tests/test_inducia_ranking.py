"""Tests for final Inducia CompScore ranking and artifact publication."""

from __future__ import annotations

import csv
import math
from pathlib import Path

import pytest
from rdkit import Chem
from rdkit.Chem import AllChem

from cadd_md.inducia import (
    DownstreamFanoutResult,
    DownstreamPoseRecord,
    FinalRankingError,
    GninaGenerationResult,
    GninaPoseFailure,
    GninaPoseRecord,
    InduciaConfig,
    TemplatePoseRecord,
    TemplatePoseStatus,
    TemplatePreparationResult,
    publish_final_results,
)


def _write_sdf(path: Path) -> Path:
    molecule = Chem.AddHs(Chem.MolFromSmiles("CCO"))
    assert AllChem.EmbedMolecule(molecule, randomSeed=117) == 0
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
        registry_path=tmp_path / "registry.sqlite",
    )


def _pose(tmp_path: Path, pose_id: str, cnn_score: float) -> GninaPoseRecord:
    directory = tmp_path / "gnina" / pose_id
    directory.mkdir(parents=True, exist_ok=True)
    complex_pdb = directory / "complex.pdb"
    protein_pdb = directory / "protein.pdb"
    ligand_sdf = directory / "ligand.sdf"
    complex_pdb.write_text(f"{pose_id}-gnina-complex\n", encoding="utf-8")
    protein_pdb.write_text(f"{pose_id}-gnina-protein\n", encoding="utf-8")
    ligand_sdf.write_text(f"{pose_id}-gnina-ligand\n", encoding="utf-8")
    return GninaPoseRecord(
        pose_id=pose_id,
        mode="template",
        gnina_pose_rank=1,
        gnina_job_id=f"gnina-{pose_id}",
        complex_pdb=complex_pdb,
        protein_pdb=protein_pdb,
        ligand_sdf=ligand_sdf,
        cnn_score=cnn_score,
    )


def _downstream(
    tmp_path: Path,
    pose: GninaPoseRecord,
    *,
    comp_score: float | None,
    selection_status: str = "selected",
    openbpmd_status: str = "completed",
    failure_message: str | None = None,
) -> DownstreamPoseRecord:
    directory = tmp_path / "hydrated" / pose.pose_id
    directory.mkdir(parents=True, exist_ok=True)
    complex_pdb = directory / "complex.pdb"
    protein_pdb = directory / "protein.pdb"
    ligand_sdf = directory / "ligand.sdf"
    complex_pdb.write_text(f"{pose.pose_id}-hydrated-complex\n", encoding="utf-8")
    protein_pdb.write_text(f"{pose.pose_id}-hydrated-protein\n", encoding="utf-8")
    ligand_sdf.write_text(f"{pose.pose_id}-hydrated-ligand\n", encoding="utf-8")
    selected = selection_status == "selected"
    return DownstreamPoseRecord(
        pose=pose,
        grand_job_id=f"grand-{pose.pose_id}",
        grand_status="completed",
        hydrated_complex_pdb=complex_pdb,
        hydrated_protein_pdb=protein_pdb,
        hydrated_ligand_sdf=ligand_sdf,
        cnnscore_rank=1,
        selected_for_openbpmd=selected,
        selection_status=selection_status,  # type: ignore[arg-type]
        openbpmd_job_id=f"openbpmd-{pose.pose_id}" if selected else None,
        openbpmd_status=openbpmd_status,  # type: ignore[arg-type]
        comp_score=comp_score,
        pose_score=0.7 if comp_score is not None else None,
        contact_score=0.3 if comp_score is not None else None,
        failure_stage="openbpmd" if failure_message else None,
        failure_message=failure_message,
    )


def _inputs(
    tmp_path: Path,
    records: list[DownstreamPoseRecord],
    *,
    gnina_failures: tuple[GninaPoseFailure, ...] = (),
    template_records: tuple[TemplatePoseRecord, ...] = (),
) -> tuple[GninaGenerationResult, DownstreamFanoutResult, TemplatePreparationResult]:
    gnina_manifest = tmp_path / "gnina.csv"
    downstream_manifest = tmp_path / "downstream.csv"
    template_manifest = tmp_path / "template.csv"
    for manifest in (gnina_manifest, downstream_manifest, template_manifest):
        manifest.write_text("pose_id\n", encoding="utf-8")
    gnina = GninaGenerationResult(
        poses=tuple(record.pose for record in records),
        failures=gnina_failures,
        manifest_path=gnina_manifest,
    )
    downstream = DownstreamFanoutResult(
        records=tuple(records),
        manifest_path=downstream_manifest,
    )
    template = TemplatePreparationResult(
        records=template_records,
        representatives=tuple(
            record
            for record in template_records
            if record.status is TemplatePoseStatus.RETAINED
        ),
        alignment_manifest_path=template_manifest,
        manifest_path=template_manifest,
    )
    return gnina, downstream, template


def test_best_pocket_publication_copies_manifest_and_chemistry_files(tmp_path):
    from dataclasses import replace
    import numpy as np
    from test_grand_pocket import generated_system, select
    from cadd_md.grand.pocket import PocketManifest, write_pocket
    from cadd_md.structure_contract import sha256_file, write_record

    pose = _pose(tmp_path, "pose-a", .9)
    record = _downstream(tmp_path, pose, comp_score=1.0)
    topology, xyz = generated_system()
    selection = select(topology, xyz)
    structure = write_pocket(topology, xyz, record.hydrated_complex_pdb, selection,
        frame_index=1, center_view_nm=np.array(selection.center_raw_nm), ligand_resname="LIG")
    manifest_path = record.hydrated_complex_pdb.with_suffix(".hydration.json")
    for filename in ("states.json", "links.json"):
        (manifest_path.parent / filename).write_text("{}")
    write_record(manifest_path, PocketManifest(structure=structure, selection=selection,
        complex_sha256=sha256_file(record.hydrated_complex_pdb), source_archive_sha256="a" * 64,
        ligand_resname="LIG", protein_states_file="states.json", protein_links_file="links.json"))
    record = replace(record, hydrated_pocket_manifest=manifest_path)
    gnina, downstream, template = _inputs(tmp_path, [record])
    publication = publish_final_results(config=_config(tmp_path), output_dir=tmp_path / "output",
        gnina_result=gnina, downstream_result=downstream, template_result=template)
    copied = PocketManifest.model_validate_json(publication.best_pocket_manifest_path.read_text())
    assert copied.complex_sha256 == sha256_file(publication.best_complex_path)
    assert (publication.best_pocket_manifest_path.parent / copied.protein_states_file).is_file()
    assert (publication.best_pocket_manifest_path.parent / copied.protein_links_file).is_file()


def test_finite_compscores_sort_ascending_with_pose_id_ties(tmp_path: Path) -> None:
    pose_b = _pose(tmp_path, "pose-b", 0.9)
    pose_a = _pose(tmp_path, "pose-a", 0.8)
    pose_c = _pose(tmp_path, "pose-c", 0.7)
    pose_unselected = _pose(tmp_path, "pose-unselected", 0.6)
    pose_failed = _pose(tmp_path, "pose-failed", 0.5)
    records = [
        _downstream(tmp_path, pose_b, comp_score=1.0),
        _downstream(tmp_path, pose_a, comp_score=1.0),
        _downstream(tmp_path, pose_c, comp_score=2.0),
        _downstream(
            tmp_path,
            pose_unselected,
            comp_score=None,
            selection_status="not_selected",
            openbpmd_status="not_run",
        ),
        _downstream(
            tmp_path,
            pose_failed,
            comp_score=None,
            openbpmd_status="failed",
            failure_message="synthetic failure",
        ),
    ]
    phesa_failure = TemplatePoseRecord(
        pose_id="template-w100",
        pp_weight=1.0,
        status=TemplatePoseStatus.PHESA_FAILED,
        failure_stage="phesa",
        failure_message="alignment failed",
    )
    gnina_failure = GninaPoseFailure(
        pose_id="template-w075",
        mode="template",
        source_pose_id="template-w075",
        gnina_job_id="gnina-template-w075",
        failure_message="minimization failed",
    )
    minimized_source = TemplatePoseRecord(
        pose_id="template-w075",
        pp_weight=0.75,
        status=TemplatePoseStatus.RETAINED,
        phesa_job_id="phesa-template-w075",
        is_cluster_representative=True,
    )
    gnina, downstream, template = _inputs(
        tmp_path,
        records,
        gnina_failures=(gnina_failure,),
        template_records=(phesa_failure, minimized_source),
    )

    publication = publish_final_results(
        config=_config(tmp_path),
        output_dir=tmp_path / "output",
        gnina_result=gnina,
        downstream_result=downstream,
        template_result=template,
    )

    assert [record.pose_id for record in publication.records] == [
        "pose-a",
        "pose-b",
        "pose-c",
        "pose-unselected",
        "pose-failed",
        "template-w075",
        "template-w100",
    ]
    assert [record.final_rank for record in publication.records] == [
        1,
        2,
        3,
        None,
        None,
        None,
        None,
    ]
    assert publication.best is publication.records[0]
    assert publication.best_complex_path is not None
    assert publication.best_complex_path.read_text(encoding="utf-8") == (
        "pose-a-hydrated-complex\n"
    )
    with publication.pose_manifest_path.open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    assert [row["pose_id"] for row in rows] == [record.pose_id for record in publication.records]
    assert rows[0]["final_status"] == "scored"
    assert rows[3]["final_status"] == "not_selected"
    assert rows[4]["final_status"] == "failed"
    assert rows[5]["gnina_job_id"] == "gnina-template-w075"
    assert rows[5]["failure_stage"] == "gnina"
    assert rows[5]["failure_message"] == "minimization failed"
    assert rows[6]["failure_stage"] == "phesa"
    collection_paths = [
        Path(row["final_complex"])
        for row in rows
        if row["final_complex"]
    ]
    assert collection_paths == [
        record.final_complex
        for record in publication.records
        if record.final_complex is not None
    ]
    assert all(path.is_file() for path in collection_paths)


def test_missing_scored_artifact_demotes_pose_and_selects_next_best(tmp_path: Path) -> None:
    pose_a = _pose(tmp_path, "pose-a", 0.9)
    pose_b = _pose(tmp_path, "pose-b", 0.8)
    record_a = _downstream(tmp_path, pose_a, comp_score=0.5)
    record_b = _downstream(tmp_path, pose_b, comp_score=1.0)
    assert record_a.hydrated_complex_pdb is not None
    record_a.hydrated_complex_pdb.unlink()
    gnina, downstream, template = _inputs(tmp_path, [record_a, record_b])

    publication = publish_final_results(
        config=_config(tmp_path),
        output_dir=tmp_path / "output",
        gnina_result=gnina,
        downstream_result=downstream,
        template_result=template,
    )

    assert publication.best is not None
    assert publication.best.pose_id == "pose-b"
    by_id = {record.pose_id: record for record in publication.records}
    assert by_id["pose-a"].final_status == "failed"
    assert by_id["pose-a"].failure_stage == "final_artifacts"


@pytest.mark.parametrize("invalid_score", [None, math.nan, math.inf])
def test_all_unrankable_poses_publish_provenance_before_failing(
    tmp_path: Path,
    invalid_score: float | None,
) -> None:
    pose = _pose(tmp_path, "pose-a", 0.9)
    record = _downstream(tmp_path, pose, comp_score=invalid_score)
    gnina, downstream, template = _inputs(tmp_path, [record])

    with pytest.raises(FinalRankingError, match="No pose has a finite") as error:
        publish_final_results(
            config=_config(tmp_path),
            output_dir=tmp_path / "output",
            gnina_result=gnina,
            downstream_result=downstream,
            template_result=template,
        )

    publication = error.value.publication
    assert publication.pose_manifest_path.is_file()
    assert publication.ranking_table_path.is_file()
    assert publication.best_complex_path is None
    assert publication.records[0].final_status == "failed"
    assert publication.records[0].failure_stage == "openbpmd_scoring"
    assert publication.records[0].failure_message

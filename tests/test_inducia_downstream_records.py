"""Tests for persisted Inducia downstream provenance records."""

from __future__ import annotations

import csv
from pathlib import Path

from cadd_md.inducia import (
    DOWNSTREAM_MANIFEST_FIELDS,
    DownstreamFanoutResult,
    DownstreamPoseRecord,
    GninaPoseRecord,
    write_downstream_manifest,
)


def test_downstream_manifest_records_selection_and_child_provenance(tmp_path: Path) -> None:
    pose = GninaPoseRecord(
        pose_id="template-w025",
        mode="template",
        gnina_pose_rank=1,
        gnina_job_id="gnina-1",
        complex_pdb=tmp_path / "gnina_complex.pdb",
        protein_pdb=tmp_path / "gnina_protein.pdb",
        ligand_sdf=tmp_path / "gnina_ligand.sdf",
        cnn_score=0.82,
    )
    record = DownstreamPoseRecord(
        pose=pose,
        grand_job_id="grand-1",
        grand_status="completed",
        hydrated_complex_pdb=tmp_path / "hydrated_complex.pdb",
        hydrated_protein_pdb=tmp_path / "hydrated_protein.pdb",
        hydrated_ligand_sdf=tmp_path / "hydrated_ligand.sdf",
        cnnscore_rank=1,
        selected_for_openbpmd=True,
        selection_status="selected",
        openbpmd_job_id="openbpmd-1",
        openbpmd_status="completed",
        comp_score=1.25,
        pose_score=0.75,
        contact_score=0.5,
    )

    manifest = write_downstream_manifest([record], tmp_path / "downstream.csv")
    result = DownstreamFanoutResult(records=(record,), manifest_path=manifest)

    with manifest.open(encoding="utf-8", newline="") as handle:
        row = next(csv.DictReader(handle))
    assert tuple(row) == DOWNSTREAM_MANIFEST_FIELDS
    assert row["cnn_score"] == "0.82"
    assert row["grand_job_id"] == "grand-1"
    assert row["cnnscore_rank"] == "1"
    assert row["selected_for_openbpmd"] == "True"
    assert row["comp_score"] == "1.25"
    assert result.scored == (record,)

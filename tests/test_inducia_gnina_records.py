"""Tests for normalized Inducia gnina pose records and manifests."""

from __future__ import annotations

import csv
from pathlib import Path

from cadd_md.inducia import (
    GNINA_POSE_MANIFEST_FIELDS,
    GninaPoseFailure,
    GninaPoseRecord,
    write_gnina_pose_manifest,
)


def test_normalized_manifest_contains_success_paths_scores_and_failure(tmp_path: Path) -> None:
    complex_pdb = tmp_path / "complex.pdb"
    protein_pdb = tmp_path / "protein.pdb"
    ligand_sdf = tmp_path / "ligand.sdf"
    pose = GninaPoseRecord(
        pose_id="template-w025",
        mode="template",
        source_pose_id="template-w025",
        gnina_pose_rank=1,
        gnina_job_id="gnina-job-1",
        complex_pdb=complex_pdb,
        protein_pdb=protein_pdb,
        ligand_sdf=ligand_sdf,
        pp_weight=0.25,
        total_similarity=0.9,
        cluster_id="cluster-0001",
        cluster_size=2,
        clashing_residues=("A:42",),
        flexible_residues=("A:42",),
        minimized_affinity=-7.5,
        cnn_score=0.8,
    )
    failure = GninaPoseFailure(
        pose_id="template-w050",
        mode="template",
        source_pose_id="template-w050",
        gnina_job_id="gnina-job-2",
        failure_message="synthetic gnina failure",
    )

    manifest = write_gnina_pose_manifest([pose], [failure], tmp_path / "gnina_manifest.csv")

    with manifest.open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    assert tuple(rows[0]) == GNINA_POSE_MANIFEST_FIELDS
    assert rows[0]["status"] == "completed"
    assert rows[0]["cnn_score"] == "0.8"
    assert rows[0]["complex_pdb"] == str(complex_pdb)
    assert rows[0]["flexible_residues"] == "A:42"
    assert rows[1]["status"] == "failed"
    assert rows[1]["failure_message"] == "synthetic gnina failure"

"""Tests for stable Inducia template-pose provenance records."""

from __future__ import annotations

import csv
from pathlib import Path

import pytest

from cadd_md.inducia import (
    TEMPLATE_POSE_MANIFEST_FIELDS,
    TemplatePoseRecord,
    TemplatePoseStatus,
    template_pose_id,
    write_template_pose_manifest,
)


@pytest.mark.parametrize(
    ("weight", "expected"),
    [(0.0, "template-w000"), (0.05, "template-w005"), (0.5, "template-w050"), (1.0, "template-w100")],
)
def test_template_pose_ids_are_stable(weight: float, expected: str) -> None:
    assert template_pose_id(weight) == expected


@pytest.mark.parametrize("weight", [-0.05, 0.01, 1.05, 0.123])
def test_template_pose_ids_reject_unsupported_weights(weight: float) -> None:
    with pytest.raises(ValueError, match="pp_weight"):
        template_pose_id(weight)


def test_manifest_records_complete_pose_provenance_in_weight_order(tmp_path: Path) -> None:
    aligned = tmp_path / "aligned.sdf"
    records = [
        TemplatePoseRecord(
            pose_id="template-w100",
            pp_weight=1.0,
            status=TemplatePoseStatus.RETAINED,
            phesa_job_id="job-100",
            aligned_ligand_sdf=aligned,
            total_similarity=0.91,
            pharmacophore_similarity=0.8,
            shape_similarity=0.7,
            volume_contribution=0.6,
            cluster_id="cluster-0001",
            cluster_size=2,
            is_cluster_representative=True,
            clashing_residues=("A:42", "B:9"),
            flexible_residues=("A:42", "B:9"),
        ),
        TemplatePoseRecord(
            pose_id="template-w000",
            pp_weight=0.0,
            status=TemplatePoseStatus.PHESA_FAILED,
            phesa_job_id="job-000",
            failure_stage="phesa",
            failure_message="alignment failed",
        ),
    ]

    manifest = write_template_pose_manifest(records, tmp_path / "pose_manifest.csv")

    with manifest.open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    assert tuple(rows[0]) == TEMPLATE_POSE_MANIFEST_FIELDS
    assert [row["pose_id"] for row in rows] == ["template-w000", "template-w100"]
    assert rows[0]["failure_stage"] == "phesa"
    assert rows[1]["clashing_residue_count"] == "2"
    assert rows[1]["clashing_residues"] == "A:42;B:9"
    assert rows[1]["cluster_representative"] == "True"

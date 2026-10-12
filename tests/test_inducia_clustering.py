"""Tests for direct-coordinate clustering of template-mode Inducia poses."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from rdkit import Chem
from rdkit.Geometry import Point3D

from cadd_md.inducia import (
    TemplatePoseRecord,
    TemplatePoseStatus,
    cluster_template_poses,
    direct_heavy_atom_rmsd,
    template_pose_id,
)


def _write_pose(path: Path, coordinates: list[tuple[float, float, float]], smiles: str = "CCC") -> Path:
    molecule = Chem.MolFromSmiles(smiles)
    assert molecule is not None
    assert molecule.GetNumAtoms() == len(coordinates)
    conformer = Chem.Conformer(molecule.GetNumAtoms())
    conformer.Set3D(True)
    for atom_index, coordinate in enumerate(coordinates):
        conformer.SetAtomPosition(atom_index, Point3D(*coordinate))
    molecule.AddConformer(conformer)
    writer = Chem.SDWriter(str(path))
    try:
        writer.write(molecule)
    finally:
        writer.close()
    return path


def _record(
    tmp_path: Path,
    *,
    weight: float,
    score: float,
    coordinates: list[tuple[float, float, float]],
    smiles: str = "CCC",
) -> TemplatePoseRecord:
    pose_id = template_pose_id(weight)
    return TemplatePoseRecord(
        pose_id=pose_id,
        pp_weight=weight,
        status=TemplatePoseStatus.ALIGNED,
        aligned_ligand_sdf=_write_pose(tmp_path / f"{pose_id}.sdf", coordinates, smiles),
        total_similarity=score,
    )


def test_direct_rmsd_does_not_superpose_or_recenter() -> None:
    first = np.asarray([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]])
    translated = first + np.asarray([3.0, 4.0, 0.0])
    rotated = np.asarray([[0.0, 0.0, 0.0], [0.0, 1.0, 0.0]])

    assert direct_heavy_atom_rmsd(first, translated) == pytest.approx(5.0)
    assert direct_heavy_atom_rmsd(first, rotated) == pytest.approx(1.0)


def test_butina_clusters_nearby_poses_and_keeps_distant_orientation(tmp_path: Path) -> None:
    base = [(0.0, 0.0, 0.0), (1.5, 0.0, 0.0), (3.0, 0.0, 0.0)]
    nearby = [(x, y + 0.1, z) for x, y, z in base]
    rotated = [(0.0, 0.0, 0.0), (0.0, 1.5, 0.0), (0.0, 3.0, 0.0)]
    records = [
        _record(tmp_path, weight=0.0, score=0.7, coordinates=base),
        _record(tmp_path, weight=0.05, score=0.9, coordinates=nearby),
        _record(tmp_path, weight=0.1, score=0.8, coordinates=rotated),
    ]

    result = cluster_template_poses(records, rmsd_cutoff_angstrom=0.5)

    assert len(result.representatives) == 2
    by_id = {record.pose_id: record for record in result.records}
    assert by_id["template-w005"].status is TemplatePoseStatus.RETAINED
    assert by_id["template-w005"].cluster_size == 2
    assert by_id["template-w000"].status is TemplatePoseStatus.CLUSTER_MEMBER
    assert by_id["template-w000"].cluster_id == by_id["template-w005"].cluster_id
    assert by_id["template-w010"].status is TemplatePoseStatus.RETAINED
    assert by_id["template-w010"].cluster_size == 1


def test_representative_tie_uses_lower_pp_weight(tmp_path: Path) -> None:
    coordinates = [(0.0, 0.0, 0.0), (1.5, 0.0, 0.0), (3.0, 0.0, 0.0)]
    records = [
        _record(tmp_path, weight=0.0, score=0.8, coordinates=coordinates),
        _record(tmp_path, weight=0.05, score=0.8, coordinates=coordinates),
    ]

    result = cluster_template_poses(records, rmsd_cutoff_angstrom=0.5)

    assert [record.pose_id for record in result.representatives] == ["template-w000"]


def test_failed_alignments_remain_in_provenance_but_not_clustering(tmp_path: Path) -> None:
    successful = _record(
        tmp_path,
        weight=0.0,
        score=0.8,
        coordinates=[(0.0, 0.0, 0.0), (1.5, 0.0, 0.0), (3.0, 0.0, 0.0)],
    )
    failed = TemplatePoseRecord(
        pose_id=template_pose_id(0.05),
        pp_weight=0.05,
        status=TemplatePoseStatus.PHESA_FAILED,
        failure_stage="phesa",
        failure_message="synthetic failure",
    )

    result = cluster_template_poses([failed, successful], rmsd_cutoff_angstrom=0.5)

    assert len(result.representatives) == 1
    assert result.records[1] == failed


def test_clustering_rejects_atom_identity_or_order_changes(tmp_path: Path) -> None:
    coordinates = [(0.0, 0.0, 0.0), (1.5, 0.0, 0.0), (3.0, 0.0, 0.0)]
    records = [
        _record(tmp_path, weight=0.0, score=0.8, coordinates=coordinates, smiles="CCC"),
        _record(tmp_path, weight=0.05, score=0.9, coordinates=coordinates, smiles="CCN"),
    ]

    with pytest.raises(ValueError, match="heavy-atom identity/order"):
        cluster_template_poses(records, rmsd_cutoff_angstrom=0.5)


def test_clustering_fails_clearly_when_no_alignment_succeeded() -> None:
    failed = TemplatePoseRecord(
        pose_id=template_pose_id(0.0),
        pp_weight=0.0,
        status=TemplatePoseStatus.PHESA_FAILED,
    )
    with pytest.raises(ValueError, match="no PheSA alignments succeeded"):
        cluster_template_poses([failed], rmsd_cutoff_angstrom=1.0)

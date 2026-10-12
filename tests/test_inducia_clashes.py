"""Tests for template-mode protein-ligand clash detection."""

from __future__ import annotations

from pathlib import Path

import pytest
from rdkit import Chem
from rdkit.Geometry import Point3D

from cadd_md.inducia import (
    ResidueFormatError,
    ResidueIdentifier,
    TemplatePoseRecord,
    TemplatePoseStatus,
    annotate_pose_clashes,
    detect_clashing_residues,
    parse_protein_heavy_atoms,
)


def _pdb_atom(
    *,
    serial: int,
    atom_name: str,
    residue_name: str,
    chain: str,
    residue_number: int,
    xyz: tuple[float, float, float],
    element: str,
    record: str = "ATOM",
    altloc: str = "",
    insertion_code: str = "",
    occupancy: float = 1.0,
) -> str:
    x, y, z = xyz
    return (
        f"{record:<6}{serial:>5} {atom_name:<4}{altloc:1}{residue_name:>3} "
        f"{chain:1}{residue_number:>4}{insertion_code:1}   "
        f"{x:>8.3f}{y:>8.3f}{z:>8.3f}{occupancy:>6.2f}{0.0:>6.2f}          "
        f"{element:>2}\n"
    )


def _write_receptor(path: Path, lines: list[str]) -> Path:
    path.write_text("".join(lines) + "END\n", encoding="utf-8")
    return path


def _write_ligand(
    path: Path, xyz: tuple[float, float, float] = (0.0, 0.0, 0.0)
) -> Path:
    molecule = Chem.MolFromSmiles("C")
    assert molecule is not None
    conformer = Chem.Conformer(1)
    conformer.Set3D(True)
    conformer.SetAtomPosition(0, Point3D(*xyz))
    molecule.AddConformer(conformer)
    writer = Chem.SDWriter(str(path))
    try:
        writer.write(molecule)
    finally:
        writer.close()
    return path


def test_vdw_overlap_detects_and_deduplicates_residues_across_chains(
    tmp_path: Path,
) -> None:
    receptor = _write_receptor(
        tmp_path / "receptor.pdb",
        [
            _pdb_atom(
                serial=1,
                atom_name="CA",
                residue_name="ALA",
                chain="A",
                residue_number=42,
                xyz=(2.9, 0.0, 0.0),
                element="C",
            ),
            _pdb_atom(
                serial=2,
                atom_name="CB",
                residue_name="ALA",
                chain="A",
                residue_number=42,
                xyz=(0.0, 2.9, 0.0),
                element="C",
            ),
            _pdb_atom(
                serial=3,
                atom_name="CA",
                residue_name="GLY",
                chain="B",
                residue_number=9,
                xyz=(0.0, 0.0, 2.9),
                element="C",
            ),
        ],
    )
    ligand = _write_ligand(tmp_path / "ligand.sdf")

    residues = detect_clashing_residues(
        receptor,
        ligand,
        allowed_vdw_overlap_angstrom=0.4,
    )

    assert residues == (
        ResidueIdentifier("A", 42, "", "ALA"),
        ResidueIdentifier("B", 9, "", "GLY"),
    )


def test_vdw_overlap_boundary_and_zero_clashes(tmp_path: Path) -> None:
    ligand = _write_ligand(tmp_path / "ligand.sdf")
    near = _write_receptor(
        tmp_path / "near.pdb",
        [
            _pdb_atom(
                serial=1,
                atom_name="CA",
                residue_name="ALA",
                chain="A",
                residue_number=1,
                xyz=(2.99, 0.0, 0.0),
                element="C",
            )
        ],
    )
    far = _write_receptor(
        tmp_path / "far.pdb",
        [
            _pdb_atom(
                serial=1,
                atom_name="CA",
                residue_name="ALA",
                chain="A",
                residue_number=1,
                xyz=(3.01, 0.0, 0.0),
                element="C",
            )
        ],
    )

    assert (
        len(detect_clashing_residues(near, ligand, allowed_vdw_overlap_angstrom=0.4))
        == 1
    )
    assert detect_clashing_residues(far, ligand, allowed_vdw_overlap_angstrom=0.4) == ()


def test_hydrogens_waters_ions_and_heteroatoms_are_ignored(tmp_path: Path) -> None:
    receptor = _write_receptor(
        tmp_path / "receptor.pdb",
        [
            _pdb_atom(
                serial=1,
                atom_name="H",
                residue_name="ALA",
                chain="A",
                residue_number=1,
                xyz=(0.0, 0.0, 0.0),
                element="H",
            ),
            _pdb_atom(
                serial=2,
                atom_name="O",
                residue_name="HOH",
                chain="A",
                residue_number=2,
                xyz=(0.0, 0.0, 0.0),
                element="O",
            ),
            _pdb_atom(
                serial=3,
                atom_name="NA",
                residue_name="NA",
                chain="A",
                residue_number=3,
                xyz=(0.0, 0.0, 0.0),
                element="NA",
            ),
            _pdb_atom(
                serial=4,
                atom_name="C1",
                residue_name="COF",
                chain="A",
                residue_number=4,
                xyz=(0.0, 0.0, 0.0),
                element="C",
                record="HETATM",
            ),
        ],
    )
    ligand = _write_ligand(tmp_path / "ligand.sdf")

    assert (
        detect_clashing_residues(receptor, ligand, allowed_vdw_overlap_angstrom=0.4)
        == ()
    )


def test_alternate_locations_use_highest_occupancy_deterministically(
    tmp_path: Path,
) -> None:
    receptor = _write_receptor(
        tmp_path / "receptor.pdb",
        [
            _pdb_atom(
                serial=1,
                atom_name="CB",
                residue_name="ALA",
                chain="A",
                residue_number=1,
                xyz=(0.0, 0.0, 0.0),
                element="C",
                altloc="A",
                occupancy=0.25,
            ),
            _pdb_atom(
                serial=2,
                atom_name="CB",
                residue_name="ALA",
                chain="A",
                residue_number=1,
                xyz=(10.0, 0.0, 0.0),
                element="C",
                altloc="B",
                occupancy=0.75,
            ),
        ],
    )
    ligand = _write_ligand(tmp_path / "ligand.sdf")

    atoms = parse_protein_heavy_atoms(receptor)
    assert len(atoms) == 1
    assert atoms[0].altloc == "B"
    assert (
        detect_clashing_residues(receptor, ligand, allowed_vdw_overlap_angstrom=0.4)
        == ()
    )


def test_alternate_location_tie_prefers_blank_then_a(tmp_path: Path) -> None:
    receptor = _write_receptor(
        tmp_path / "receptor.pdb",
        [
            _pdb_atom(
                serial=1,
                atom_name="CB",
                residue_name="ALA",
                chain="A",
                residue_number=1,
                xyz=(8.0, 0.0, 0.0),
                element="C",
                altloc="B",
                occupancy=0.5,
            ),
            _pdb_atom(
                serial=2,
                atom_name="CB",
                residue_name="ALA",
                chain="A",
                residue_number=1,
                xyz=(0.0, 0.0, 0.0),
                element="C",
                altloc="",
                occupancy=0.5,
            ),
            _pdb_atom(
                serial=3,
                atom_name="CB",
                residue_name="ALA",
                chain="A",
                residue_number=1,
                xyz=(4.0, 0.0, 0.0),
                element="C",
                altloc="A",
                occupancy=0.5,
            ),
        ],
    )

    atoms = parse_protein_heavy_atoms(receptor)
    assert len(atoms) == 1
    assert atoms[0].altloc == ""
    assert atoms[0].x == pytest.approx(0.0)


def test_annotation_records_flexible_residues_and_allows_no_clashes(
    tmp_path: Path,
) -> None:
    receptor = _write_receptor(
        tmp_path / "receptor.pdb",
        [
            _pdb_atom(
                serial=1,
                atom_name="CA",
                residue_name="ALA",
                chain="A",
                residue_number=7,
                xyz=(0.0, 0.0, 0.0),
                element="C",
            )
        ],
    )
    ligand = _write_ligand(tmp_path / "ligand.sdf", xyz=(20.0, 0.0, 0.0))
    record = TemplatePoseRecord(
        pose_id="template-w000",
        pp_weight=0.0,
        status=TemplatePoseStatus.RETAINED,
        aligned_ligand_sdf=ligand,
        total_similarity=1.0,
    )

    updated = annotate_pose_clashes(
        record,
        receptor,
        allowed_vdw_overlap_angstrom=0.4,
    )

    assert updated.clashing_residues == ()
    assert updated.flexible_residues == ()


@pytest.mark.parametrize(
    ("chain", "insertion_code", "message"),
    [("", "", "blank chain ID"), ("A", "B", "insertion code")],
)
def test_unsupported_residue_identifiers_fail_loudly(
    tmp_path: Path,
    chain: str,
    insertion_code: str,
    message: str,
) -> None:
    receptor = _write_receptor(
        tmp_path / "receptor.pdb",
        [
            _pdb_atom(
                serial=1,
                atom_name="CA",
                residue_name="SER",
                chain=chain,
                residue_number=7,
                insertion_code=insertion_code,
                xyz=(0.0, 0.0, 0.0),
                element="C",
            )
        ],
    )
    ligand = _write_ligand(tmp_path / "ligand.sdf")
    record = TemplatePoseRecord(
        pose_id="template-w000",
        pp_weight=0.0,
        status=TemplatePoseStatus.RETAINED,
        aligned_ligand_sdf=ligand,
        total_similarity=1.0,
    )

    with pytest.raises(ResidueFormatError, match=message):
        annotate_pose_clashes(
            record,
            receptor,
            allowed_vdw_overlap_angstrom=0.4,
        )


def test_template_clashes_keep_two_disulfides_rigid_and_free_cysteine_flexible(
    tmp_path,
):
    positions = [
        (-1.015, -1.75, 0),
        (1.015, -1.75, 0),
        (-1.015, 1.75, 0),
        (1.015, 1.75, 0),
        (0, 0, 2),
    ]
    receptor = _write_receptor(
        tmp_path / "two_bridges.pdb",
        [
            _pdb_atom(
                serial=i + 1,
                atom_name="SG",
                residue_name="CYS",
                chain="A",
                residue_number=i + 1,
                xyz=xyz,
                element="S",
                record="HETATM",
            )
            for i, xyz in enumerate(positions)
        ],
    )
    ligand = _write_ligand(tmp_path / "ligand.sdf")
    record = TemplatePoseRecord(
        pose_id="template-w000",
        pp_weight=0,
        status=TemplatePoseStatus.RETAINED,
        aligned_ligand_sdf=ligand,
    )
    updated = annotate_pose_clashes(record, receptor, allowed_vdw_overlap_angstrom=0.4)
    assert updated.clashing_residues == ("A:1", "A:2", "A:3", "A:4", "A:5")
    assert updated.flexible_residues == ("A:5",)
    assert len(updated.flexibility_exclusions) == 4
    assert "A:2 (disulfide)" in updated.flexibility_exclusions[0]


def test_alanine_clash_is_reported_without_requesting_flexibility(tmp_path):
    receptor = _write_receptor(
        tmp_path / "ala.pdb",
        [
            _pdb_atom(
                serial=1,
                atom_name="CB",
                residue_name="ALA",
                chain="A",
                residue_number=1,
                xyz=(0, 0, 0),
                element="C",
            )
        ],
    )
    record = TemplatePoseRecord(
        pose_id="template-w000",
        pp_weight=0,
        status=TemplatePoseStatus.RETAINED,
        aligned_ligand_sdf=_write_ligand(tmp_path / "lig.sdf"),
    )
    updated = annotate_pose_clashes(record, receptor, allowed_vdw_overlap_angstrom=0.4)
    assert updated.clashing_residues == ("A:1",)
    assert updated.flexible_residues == ()
    assert "Ala/Gly/Pro" in updated.flexibility_exclusions[0]


def test_auto_distance_uses_sidechains_strict_cutoff_and_stable_ties(tmp_path):
    from cadd_md.inducia.clashes import auto_flexible_residues
    from cadd_md.protein_links import ProteinLinkRecord

    receptor = _write_receptor(
        tmp_path / "distances.pdb",
        [
            _pdb_atom(
                serial=i + 1,
                atom_name=name,
                residue_name="SER",
                chain="A",
                residue_number=residue,
                xyz=(x, 0, 0),
                element="C",
            )
            for i, (name, residue, x) in enumerate(
                [("CA", 1, 0), ("CB", 1, 9), ("CB", 2, 2), ("CB", 3, -2), ("CB", 4, 3)]
            )
        ],
    )
    chosen, report = auto_flexible_residues(
        receptor,
        _write_ligand(tmp_path / "lig.sdf"),
        ProteinLinkRecord(source_sha256="generated", links=[]),
        radius_angstrom=3,
        maximum=1,
    )
    assert chosen == ("A:2",)
    assert report["candidate_distances_angstrom"] == {"A:2": 2.0, "A:3": 2.0}
    assert "configured maximum" in report["exclusions"]["A:3"]

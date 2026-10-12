"""Generated zero-RMSD counterexamples for ligand coordinate validation."""

import numpy as np
import pytest
from rdkit import Chem
from rdkit.Chem import rdMolAlign

from cadd_md.ligand_chemistry import validate_ligand, map_ligand_molecule
from cadd_md.structure_contract import read_pdb
from test_openbpmd_ligand_contract import generated_ligand, ligand_complex


def validate(source, structure, tmp_path):
    return validate_ligand(
        source,
        asserted_charge=None,
        complex_structure=structure,
        ligand_resname="LIG",
        report_path=tmp_path / "evidence.json",
    )


@pytest.mark.parametrize("smiles", ["CCO", "CCCl", "CCBr"])
def test_blank_elements_and_four_character_atom_names_preserve_exact_pose(
    tmp_path, smiles
):
    source = tmp_path / "ligand.sdf"
    molecule = generated_ligand(source, smiles)
    pdb = tmp_path / "complex.pdb"
    original = ligand_complex(pdb, molecule)
    lines = []
    for line in pdb.read_text().splitlines():
        if line.startswith(("ATOM", "HETATM")):
            serial = int(line[6:11])
            symbol = line[76:78].strip()
            name = f"{symbol}{serial:0{4-len(symbol)}d}"
            line = line[:12] + name + line[16:76] + "    "
        lines.append(line)
    pdb.write_text("\n".join(lines) + "\n")
    observed = read_pdb(pdb)
    assert np.array_equal(
        [a.xyz for a in original.atoms], [a.xyz for a in observed.atoms]
    )
    assert [a.identity.element for a in observed.atoms] == [
        a.GetSymbol() for a in molecule.GetAtoms()
    ]
    validate(source, observed, tmp_path)


def test_zero_heavy_atom_rmsd_still_reports_hydrogen_mismatch(tmp_path):
    source = tmp_path / "ligand.sdf"
    molecule = generated_ligand(source, "CCO")
    structure = ligand_complex(tmp_path / "complex.pdb", molecule)
    heavy_before = [a.xyz for a in structure.atoms if a.identity.element != "H"]
    hydrogen = next(a for a in structure.atoms if a.identity.element == "H")
    hydrogen.xyz = (hydrogen.xyz[0] + 0.1, *hydrogen.xyz[1:])
    assert np.array_equal(
        heavy_before, [a.xyz for a in structure.atoms if a.identity.element != "H"]
    )
    with pytest.raises(ValueError) as error:
        validate(source, structure, tmp_path)
    message = str(error.value)
    assert "comparison: complex PDB ligand vs authoritative ligand" in message
    assert "unmatched observed atoms=1" in message
    assert "compatible reference element=0" in message
    assert "All explicit hydrogens are included" in message


def test_identical_coordinates_with_wrong_element_reports_element_mismatch(tmp_path):
    source = tmp_path / "ligand.sdf"
    molecule = generated_ligand(source, "CCO")
    structure = ligand_complex(tmp_path / "complex.pdb", molecule)
    structure.atoms[0].identity.element = "Cl"
    with pytest.raises(ValueError, match="compatible reference element=1"):
        validate(source, structure, tmp_path)


def test_zero_aligned_rmsd_does_not_allow_importer_to_move_ligand(tmp_path):
    molecule = generated_ligand(tmp_path / "ligand.sdf", "CCO")
    translated = Chem.Mol(molecule)
    conformer = translated.GetConformer()
    for index, xyz in enumerate(conformer.GetPositions()):
        conformer.SetAtomPosition(index, xyz + [10, 0, 0])
    assert rdMolAlign.AlignMol(Chem.Mol(translated), molecule) == pytest.approx(
        0, abs=1e-6
    )
    with pytest.raises(
        ValueError, match="comparison: imported ligand vs authoritative ligand"
    ):
        map_ligand_molecule(molecule, translated)

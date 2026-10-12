"""Generated importer round trips distinguish aromatic representation from chemistry."""

import numpy as np
import pytest
from rdkit import Chem

from cadd_md.ligand_chemistry import map_ligand_molecule
from test_openbpmd_ligand_contract import generated_ligand

SMILES = [
    "c1ccoc1",
    "c1ccsc1",
    "c1cc[nH]c1",
    "c1ncc[nH]1",
    "c1ccc2[nH]ccc2c1",
    "c1ccccc1",
    "c1ccc2ccccc2c1",
    "c1cc[nH+]cc1",
    "CC(=O)N",
]


@pytest.mark.parametrize("smiles", SMILES)
@pytest.mark.parametrize("representation", ["kekule", "mdl"])
def test_shared_aromaticity_preserves_atom_mapping_and_inputs(
    tmp_path, smiles, representation
):
    source = generated_ligand(tmp_path / "source.sdf", smiles)
    permutation = list(reversed(range(source.GetNumAtoms())))
    observed = Chem.RenumberAtoms(source, permutation)
    Chem.Kekulize(observed, clearAromaticFlags=True)
    if representation == "mdl":
        Chem.SetAromaticity(observed, Chem.AromaticityModel.AROMATICITY_MDL)
    before_source = Chem.MolToMolBlock(source, kekulize=False)
    before_observed = Chem.MolToMolBlock(observed, kekulize=False)
    assert map_ligand_molecule(source, observed) == permutation
    assert Chem.MolToMolBlock(source, kekulize=False) == before_source
    assert Chem.MolToMolBlock(observed, kekulize=False) == before_observed
    assert np.array_equal(
        observed.GetConformer().GetPositions(),
        source.GetConformer().GetPositions()[permutation],
    )


@pytest.mark.external
@pytest.mark.parametrize("smiles", SMILES)
def test_real_openff_importer_aromaticity_roundtrip(tmp_path, smiles):
    from openff.toolkit import Molecule

    source = generated_ligand(tmp_path / "source.sdf", smiles)
    observed = Molecule.from_rdkit(
        source, hydrogens_are_explicit=True, allow_undefined_stereo=False
    ).to_rdkit()
    assert map_ligand_molecule(source, observed) == list(range(source.GetNumAtoms()))


@pytest.mark.parametrize(
    "damage", ["bond_order", "connectivity", "charge", "coordinates"]
)
def test_real_chemical_and_coordinate_changes_still_fail(tmp_path, damage):
    source = generated_ligand(tmp_path / "source.sdf", "C=CC=O")
    observed = Chem.RWMol(source)
    if damage == "bond_order":
        observed.GetBondBetweenAtoms(0, 1).SetBondType(Chem.BondType.SINGLE)
    elif damage == "connectivity":
        observed.RemoveBond(1, 2)
        observed.AddBond(0, 2, Chem.BondType.SINGLE)
    elif damage == "charge":
        observed.GetAtomWithIdx(0).SetFormalCharge(1)
    else:
        xyz = observed.GetConformer().GetAtomPosition(0)
        observed.GetConformer().SetAtomPosition(0, (xyz.x + 1, xyz.y, xyz.z))
    message = {
        "bond_order": "bond 0-1.*SINGLE.*DOUBLE",
        "connectivity": "missing bonds.*extra bonds",
        "charge": "formal charge",
        "coordinates": "same-frame",
    }[damage]
    with pytest.raises(ValueError, match=message):
        map_ligand_molecule(source, observed.GetMol())


def test_changed_heteroaromatic_bond_order_is_not_hidden(tmp_path):
    source = generated_ligand(tmp_path / "source.sdf", "c1ccoc1")
    observed = Chem.Mol(source)
    Chem.Kekulize(observed, clearAromaticFlags=True)
    double = next(
        b for b in observed.GetBonds() if b.GetBondType() == Chem.BondType.DOUBLE
    )
    double.SetBondType(Chem.BondType.SINGLE)
    with pytest.raises(ValueError, match="bond graph"):
        map_ligand_molecule(source, observed)

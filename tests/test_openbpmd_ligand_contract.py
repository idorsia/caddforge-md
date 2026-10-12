"""Generated ligand graphs and coordinates for the explicit preparation contract."""

from pathlib import Path

import pytest
from rdkit import Chem
from rdkit.Chem import AllChem

from cadd_md.ligand_chemistry import (
    validate_ligand,
    validate_parameterized_mol2,
    load_authoritative_ligand,
    validate_ligand_stereochemistry,
)
from cadd_md.structure_contract import read_pdb


def generated_ligand(path: Path, smiles: str):
    molecule = Chem.AddHs(Chem.MolFromSmiles(smiles))
    assert AllChem.EmbedMolecule(molecule, randomSeed=421) == 0
    writer = Chem.SDWriter(str(path))
    writer.write(molecule)
    writer.close()
    # The persisted SDF's precision defines the authoritative coordinates.
    return Chem.SDMolSupplier(str(path), removeHs=False)[0]


def ligand_complex(path: Path, molecule):
    counts = {}
    for atom in molecule.GetAtoms():
        symbol = atom.GetSymbol()
        counts[symbol] = counts.get(symbol, 0) + 1
        info = Chem.AtomPDBResidueInfo()
        info.SetName(f"{symbol}{counts[symbol]:d}".rjust(4))
        info.SetResidueName("LIG")
        info.SetResidueNumber(1)
        info.SetChainId("L")
        info.SetIsHeteroAtom(True)
        atom.SetMonomerInfo(info)
    Chem.MolToPDBFile(molecule, str(path))
    return read_pdb(path)


@pytest.mark.parametrize(
    "smiles,charge",
    [("c1ccncc1", 0), ("c1cc[nH+]cc1", 1), ("CC(=O)[O-]", -1), ("C[C@H](O)F", 0)],
)
def test_generated_ligands_bind_individual_atoms_and_derive_charge(
    tmp_path, smiles, charge
):
    source = tmp_path / "ligand.sdf"
    molecule = generated_ligand(source, smiles)
    complex_structure = ligand_complex(tmp_path / "complex.pdb", molecule)
    _, evidence = validate_ligand(
        source,
        asserted_charge=None,
        complex_structure=complex_structure,
        ligand_resname="LIG",
        report_path=tmp_path / "evidence.json",
    )
    assert evidence.formal_charge == charge
    assert evidence.atom_count == len(complex_structure.atoms)
    assert evidence.complex_atom_mapping == {
        i: i for i in range(molecule.GetNumAtoms())
    }
    with pytest.raises(ValueError, match="contradicts authoritative formal charge"):
        validate_ligand(
            source,
            asserted_charge=(0 if charge else 1),
            complex_structure=complex_structure,
            ligand_resname="LIG",
            report_path=tmp_path / "bad.json",
        )


def test_count_and_centroid_match_cannot_hide_wrong_coordinate_mapping(tmp_path):
    source = tmp_path / "ligand.sdf"
    molecule = generated_ligand(source, "CCO")
    structure = ligand_complex(tmp_path / "complex.pdb", molecule)
    first, second = structure.atoms[:2]
    first.xyz = (first.xyz[0] + 0.1, *first.xyz[1:])
    second.xyz = (second.xyz[0] - 0.1, *second.xyz[1:])
    with pytest.raises(ValueError, match="same-frame"):
        validate_ligand(
            source,
            asserted_charge=None,
            complex_structure=structure,
            ligand_resname="LIG",
            report_path=tmp_path / "bad.json",
        )


def test_missing_hydrogen_and_wrong_connectivity_fail(tmp_path):
    source = tmp_path / "ligand.sdf"
    molecule = generated_ligand(source, "CCO")
    structure = ligand_complex(tmp_path / "complex.pdb", molecule)
    structure.bonds = structure.bonds[1:]
    with pytest.raises(ValueError, match="connectivity"):
        validate_ligand(
            source,
            asserted_charge=None,
            complex_structure=structure,
            ligand_resname="LIG",
            report_path=tmp_path / "bad.json",
        )
    structure.atoms.pop()
    with pytest.raises(ValueError, match="inventory"):
        validate_ligand(
            source,
            asserted_charge=None,
            complex_structure=structure,
            ligand_resname="LIG",
            report_path=tmp_path / "bad.json",
        )


def test_stereochemistry_must_agree_with_coordinates(tmp_path):
    source = tmp_path / "ligand.sdf"
    molecule = generated_ligand(source, "C[C@H](O)F")
    for atom in molecule.GetAtoms():
        if atom.GetChiralTag() != Chem.ChiralType.CHI_UNSPECIFIED:
            atom.InvertChirality()
    writer = Chem.SDWriter(str(source))
    writer.write(molecule)
    writer.close()
    # Molfile readers treat 3D coordinates as stereo authority. Check the
    # template's declared tags before serialization can normalize them.
    with pytest.raises(ValueError, match="stereochemistry"):
        validate_ligand_stereochemistry(molecule)


def test_template_export_uses_proven_mapping_with_permuted_trajectory_atoms(tmp_path):
    import mdtraj as md
    import numpy as np
    from cadd_md.ligand_chemistry import map_ligand_molecule
    from cadd_md.structure_contract import sha256_file
    from cadd_md.trajectory_common import write_ligand_sdf_from_template

    source = tmp_path / "template.sdf"
    molecule = generated_ligand(source, "C[C@H](O)F")
    permutation = list(reversed(range(molecule.GetNumAtoms())))
    observed = Chem.RenumberAtoms(molecule, permutation)
    mapping = dict(enumerate(map_ligand_molecule(molecule, observed)))
    assert list(mapping.values()) == permutation
    topology = md.Topology()
    residue = topology.add_residue("LIG", topology.add_chain())
    atoms = [
        topology.add_atom(f"a{i}", md.element.get_by_symbol(atom.GetSymbol()), residue)
        for i, atom in enumerate(observed.GetAtoms())
    ]
    for bond in observed.GetBonds():
        topology.add_bond(atoms[bond.GetBeginAtomIdx()], atoms[bond.GetEndAtomIdx()])
    trajectory = md.Trajectory(
        np.array([observed.GetConformer().GetPositions() / 10]), topology
    )
    output = tmp_path / "selected.sdf"
    write_ligand_sdf_from_template(
        trajectory=trajectory,
        frame_index=0,
        ligand_indices=np.arange(len(atoms)),
        template_sdf=source,
        output_sdf=output,
        template_atom_mapping=mapping,
        template_sha256=sha256_file(source),
    )
    selected = load_authoritative_ligand(output)
    assert Chem.MolToSmiles(selected) == Chem.MolToSmiles(molecule)
    assert np.allclose(
        selected.GetConformer().GetPositions(),
        molecule.GetConformer().GetPositions(),
        atol=0.0001,
    )
    with pytest.raises(ValueError, match="checksum"):
        write_ligand_sdf_from_template(
            trajectory=trajectory,
            frame_index=0,
            ligand_indices=np.arange(len(atoms)),
            template_sdf=source,
            output_sdf=output,
            template_atom_mapping=mapping,
            template_sha256="wrong",
        )


def mol2_fixture(path, molecule, *, charge_delta=0, broken_bond=False):
    lines = ["@<TRIPOS>MOLECULE", "LIG", "@<TRIPOS>ATOM"]
    for i, atom in enumerate(molecule.GetAtoms()):
        xyz = molecule.GetConformer().GetAtomPosition(i)
        charge = atom.GetFormalCharge() + (charge_delta if i == 0 else 0)
        lines.append(
            f"{i+1} {atom.GetSymbol()}{i+1} {xyz.x:.4f} {xyz.y:.4f} {xyz.z:.4f} {atom.GetSymbol().lower()} 1 LIG {charge:.6f}"
        )
    lines.append("@<TRIPOS>BOND")
    bonds = list(molecule.GetBonds())
    if broken_bond:
        bonds.pop()
    for i, bond in enumerate(reversed(bonds)):
        order = "ar" if bond.GetIsAromatic() else str(int(bond.GetBondTypeAsDouble()))
        lines.append(
            f"{i+1} {bond.GetBeginAtomIdx()+1} {bond.GetEndAtomIdx()+1} {order}"
        )
    path.write_text("\n".join(lines) + "\n")


@pytest.mark.parametrize("smiles", ["c1cc[nH+]cc1", "C[C@H](O)F", "C/C=C/C"])
def test_parameterized_graph_charge_and_coordinates_are_verified(tmp_path, smiles):
    molecule = generated_ligand(tmp_path / "ligand.sdf", smiles)
    path = tmp_path / "parameters.mol2"
    mol2_fixture(path, molecule)
    evidence = validate_parameterized_mol2(path, molecule)
    assert evidence["atom_count"] == molecule.GetNumAtoms()
    mol2_fixture(path, molecule, charge_delta=0.01)
    with pytest.raises(ValueError, match="charge sum"):
        validate_parameterized_mol2(path, molecule)
    mol2_fixture(path, molecule, broken_bond=True)
    with pytest.raises(ValueError):
        validate_parameterized_mol2(path, molecule)


@pytest.mark.external
@pytest.mark.parametrize("smiles", ["c1ccncc1", "c1cc[nH+]cc1"])
def test_real_antechamber_preserves_generated_graph_pose_and_charge(tmp_path, smiles):
    import os
    import subprocess
    import sys

    source = tmp_path / "ligand.sdf"
    molecule = generated_ligand(source, smiles)
    binary_dir = Path(sys.executable).parent
    antechamber = binary_dir / "antechamber"
    if not antechamber.is_file():
        pytest.skip("AmberTools antechamber unavailable")
    environment = dict(os.environ)
    environment["PATH"] = (
        str(binary_dir) + os.pathsep + environment.get("PATH", os.defpath)
    )
    environment["AMBERHOME"] = str(binary_dir.parent)
    charge = sum(atom.GetFormalCharge() for atom in molecule.GetAtoms())
    output = tmp_path / "ligand.mol2"
    completed = subprocess.run(
        [
            str(antechamber),
            "-i",
            str(source),
            "-fi",
            "sdf",
            "-o",
            str(output),
            "-fo",
            "mol2",
            "-at",
            "gaff2",
            "-c",
            "bcc",
            "-nc",
            str(charge),
            "-rn",
            "LIG",
            "-s",
            "2",
        ],
        cwd=tmp_path,
        env=environment,
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert completed.returncode == 0, completed.stdout + completed.stderr
    evidence = validate_parameterized_mol2(output, molecule)
    assert evidence["partial_charge_sum"] == pytest.approx(charge, abs=0.001 + 1e-9)


@pytest.mark.parametrize("smiles", ["CCCC(=O)[O-]", "CCCC[NH3+]", "CCCCO"])
def test_generated_charge_normalization(tmp_path, smiles):
    from cadd_md.charge_normalization import normalize_generated_mol2

    molecule = generated_ligand(tmp_path / "ligand.sdf", smiles)
    raw = tmp_path / "raw.mol2"
    output = tmp_path / "final.mol2"
    mol2_fixture(raw, molecule, charge_delta=-0.001002)
    original = raw.read_bytes()
    evidence = normalize_generated_mol2(raw, output, molecule, "LIG")
    assert raw.read_bytes() == original
    assert evidence["partial_charge_sum"] == pytest.approx(
        evidence["formal_charge"], abs=1e-8
    )
    assert evidence["charge_normalization"]["status"] == "normalized"
    for before, after in zip(
        raw.read_text().splitlines(), output.read_text().splitlines()
    ):
        if len(before.split()) >= 9:
            assert before.split()[:8] == after.split()[:8]
    second = tmp_path / "second.mol2"
    repeated = normalize_generated_mol2(output, second, molecule, "LIG")
    assert repeated["charge_normalization"]["status"] == "unchanged"
    assert second.read_bytes() == output.read_bytes()


@pytest.mark.parametrize("delta,broken", [(0.01, False), (0.001002, True)])
def test_generated_charge_rejection_preserves_raw(tmp_path, delta, broken):
    import json
    from cadd_md.charge_normalization import normalize_generated_mol2

    molecule = generated_ligand(tmp_path / "ligand.sdf", "CCCCO")
    raw, output = tmp_path / "raw.mol2", tmp_path / "final.mol2"
    mol2_fixture(raw, molecule, charge_delta=delta, broken_bond=broken)
    original = raw.read_bytes()
    with pytest.raises(ValueError):
        normalize_generated_mol2(raw, output, molecule, "LIG")
    assert raw.read_bytes() == original
    assert not output.exists()
    assert (
        json.loads(output.with_suffix(".charge_validation.json").read_text())["status"]
        == "rejected"
    )

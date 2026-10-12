"""Chemistry-only ligand templates; every coordinate fixture is generated."""

import json
from pathlib import Path

import numpy as np
import pytest
from rdkit import Chem
from rdkit.Chem import AllChem

from cadd_md.ligand_binding import bind_template
from cadd_md.ligand_pose import resolve_ligand
from cadd_md.structure_contract import read_pdb, sha256_file
from test_openbpmd_ligand_contract import generated_ligand, ligand_complex


def save(path, mol):
    writer = Chem.SDWriter(str(path))
    writer.write(mol)
    writer.close()


def case(tmp_path, smiles="CCO", hydrogen_mode="all", conect="all"):
    original = tmp_path / "original.sdf"
    mol = generated_ligand(original, smiles)
    pose = Chem.Mol(mol)
    if hydrogen_mode == "none":
        pose = Chem.RemoveHs(pose)
    elif hydrogen_mode == "partial":
        edit = Chem.RWMol(pose)
        hydrogen = next(a for a in pose.GetAtoms() if a.GetAtomicNum() == 1)
        parent = hydrogen.GetNeighbors()[0].GetIdx()
        edit.RemoveAtom(hydrogen.GetIdx())
        edit.GetAtomWithIdx(parent).SetNumExplicitHs(1)
        pose = edit.GetMol()
        Chem.SanitizeMol(pose)
    pdb = tmp_path / "complex.pdb"
    ligand_complex(pdb, pose)
    if conect != "all":
        lines = pdb.read_text().splitlines()
        seen = False
        retained = []
        for line in lines:
            if line.startswith("CONECT"):
                if conect == "none" or seen:
                    continue
                seen = True
            retained.append(line)
        pdb.write_text("\n".join(retained) + "\n")
    return original, mol, read_pdb(pdb)


@pytest.mark.parametrize(
    "smiles", ["CCO", "C[C@H](O)F", "c1cc[nH+]cc1", "CC(=O)[O-]", "C/C=C/C"]
)
@pytest.mark.parametrize(
    "variant", ["translated", "rotated", "different_conformer", "2d", "permuted"]
)
def test_template_representation_cannot_change_bound_pose(tmp_path, smiles, variant):
    original, mol, structure = case(tmp_path, smiles)
    baseline, _ = resolve_ligand(original, structure, "LIG", tmp_path / "baseline")
    modified = Chem.Mol(mol)
    if variant == "2d":
        modified = Chem.RemoveHs(modified)
        AllChem.Compute2DCoords(modified)
    elif variant == "permuted":
        modified = Chem.RenumberAtoms(
            modified, list(reversed(range(modified.GetNumAtoms())))
        )
    elif variant == "different_conformer":
        modified.RemoveAllConformers()
        assert AllChem.EmbedMolecule(modified, randomSeed=923) == 0
    else:
        for i, xyz in enumerate(modified.GetConformer().GetPositions()):
            value = (
                xyz + [20, -15, 3]
                if variant == "translated"
                else xyz @ np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1]])
            )
            modified.GetConformer().SetAtomPosition(i, value)
    path = tmp_path / "template.sdf"
    save(path, modified)
    observed, report = resolve_ligand(path, structure, "LIG", tmp_path / "observed")
    assert np.array_equal(
        observed.GetConformer().GetPositions(), baseline.GetConformer().GetPositions()
    )
    assert Chem.MolToSmiles(observed) == Chem.MolToSmiles(baseline)
    assert report["generated_hydrogens"] == 0
    assert report["status"] == "completed"


@pytest.mark.parametrize("mode", ["none", "partial"])
@pytest.mark.parametrize("conect", ["all", "partial", "none"])
@pytest.mark.parametrize("smiles", ["CCO", "C[C@H](O)F", "c1cc[nH+]cc1"])
def test_missing_hydrogens_and_connectivity_preserve_supplied_pose(
    tmp_path, mode, conect, smiles
):
    original, mol, structure = case(tmp_path, smiles, mode, conect)
    template = Chem.RemoveHs(mol)
    AllChem.Compute2DCoords(template)
    path = tmp_path / "template.sdf"
    save(path, template)
    result, report = resolve_ligand(path, structure, "LIG", tmp_path / "out")
    assert result.GetNumAtoms() == mol.GetNumAtoms()
    assert report["generated_hydrogens"] == mol.GetNumAtoms() - len(structure.atoms)
    for source, target in report["complex_atom_mapping"].items():
        assert np.allclose(
            result.GetConformer().GetPositions()[target],
            structure.atoms[source].xyz,
            atol=0.002,
            rtol=0,
        )
    again, _ = resolve_ligand(path, structure, "LIG", tmp_path / "again")
    assert np.array_equal(
        result.GetConformer().GetPositions(), again.GetConformer().GetPositions()
    )


def test_ambiguous_protonation_requires_explicit_mapping(tmp_path):
    original, mol, structure = case(tmp_path, "CC(=O)O", "none", "none")
    # Without H or charge evidence, the two O assignments give different proton attachment.
    with pytest.raises(ValueError, match="Ambiguous ligand"):
        resolve_ligand(original, structure, "LIG", tmp_path / "failed")
    report = json.loads((tmp_path / "failed/ligand_binding.json").read_text())
    assert report["status"] == "failed"
    heavy = [a.GetIdx() for a in mol.GetAtoms() if a.GetAtomicNum() > 1]
    mapping = {
        "schema_version": 1,
        "complex_sha256": structure.source_sha256,
        "template_sha256": sha256_file(original),
        "atom_pairs": [
            {"complex_atom_serial": a.serial, "template_atom_index": t}
            for a, t in zip(structure.atoms, heavy)
        ],
    }
    path = tmp_path / "map.json"
    path.write_text(json.dumps(mapping))
    pose, _ = resolve_ligand(
        original, structure, "LIG", tmp_path / "mapped", atom_map_path=path
    )
    assert Chem.MolToSmiles(pose) == Chem.MolToSmiles(mol)
    mapping["template_sha256"] = "wrong"
    path.write_text(json.dumps(mapping))
    with pytest.raises(ValueError, match="checksum"):
        bind_template(original, structure, "LIG", atom_map_path=path)


def test_wrong_chemistry_and_missing_heavy_atoms_fail(tmp_path):
    original, mol, structure = case(tmp_path, "CCO")
    structure.atoms[0].identity.element = "N"
    with pytest.raises(ValueError, match="inventories"):
        resolve_ligand(original, structure, "LIG", tmp_path / "out")


def test_candidate_limit_requires_map_instead_of_truncation(tmp_path, monkeypatch):
    import cadd_md.ligand_binding as module

    original, mol, structure = case(tmp_path, "c1ccccc1")
    monkeypatch.setattr(module, "MAX_MAPPINGS", 1)
    with pytest.raises(ValueError, match="exceeds 1"):
        bind_template(original, structure, "LIG")


def test_generated_hydrogens_are_independent_of_template_representation(tmp_path):
    original, mol, structure = case(tmp_path, "CCO", "none")
    reference, _ = resolve_ligand(original, structure, "LIG", tmp_path / "reference")
    for name, template in [
        ("permuted", Chem.RenumberAtoms(mol, list(reversed(range(mol.GetNumAtoms()))))),
        ("implicit", Chem.RemoveHs(mol)),
    ]:
        AllChem.Compute2DCoords(template)
        path = tmp_path / f"{name}.sdf"
        save(path, template)
        observed, _ = resolve_ligand(path, structure, "LIG", tmp_path / name)
        assert np.array_equal(
            reference.GetConformer().GetPositions(),
            observed.GetConformer().GetPositions(),
        )


def test_stereochemical_contradiction_is_rejected_and_reported(tmp_path):
    original, mol, structure = case(tmp_path, "C[C@H](O)F")
    for atom in structure.atoms:
        atom.xyz = (-atom.xyz[0], *atom.xyz[1:])
    with pytest.raises(ValueError, match="stereochemistry"):
        resolve_ligand(original, structure, "LIG", tmp_path / "out")
    report = json.loads((tmp_path / "out/ligand_binding.json").read_text())
    assert report["stage"] == "hydrogen_placement_and_stereochemistry"


def test_excess_protonation_is_not_silently_repaired(tmp_path):
    original, mol, structure = case(tmp_path, "c1cc[nH+]cc1")
    neutral = Chem.MolFromSmiles("c1ccncc1")
    AllChem.Compute2DCoords(neutral)
    save(original, neutral)
    with pytest.raises(ValueError, match="charge|hydrogen|protonation"):
        resolve_ligand(original, structure, "LIG", tmp_path / "out")


def test_resonance_equivalent_oxygen_assignments_are_accepted(tmp_path):
    original, mol, structure = case(tmp_path, "CC(=O)[O-]", "none", "none")
    for atom in structure.atoms:
        atom.identity.formal_charge = None
    pose, report = resolve_ligand(original, structure, "LIG", tmp_path / "out")
    assert report["candidate_assignments"] == 2
    assert report["formal_charge"] == -1


@pytest.mark.parametrize("invalid", ["duplicate", "incomplete", "outside"])
def test_explicit_mapping_cannot_override_identity_contract(tmp_path, invalid):
    original, mol, structure = case(tmp_path)
    pairs = [
        {"complex_atom_serial": a.serial, "template_atom_index": i}
        for i, a in enumerate(structure.atoms)
        if a.identity.element != "H"
    ]
    if invalid == "duplicate":
        pairs.append(pairs[0])
    elif invalid == "incomplete":
        pairs.pop()
    else:
        pairs[0]["complex_atom_serial"] = 90000
    path = tmp_path / "map.json"
    path.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "complex_sha256": structure.source_sha256,
                "template_sha256": sha256_file(original),
                "atom_pairs": pairs,
            }
        )
    )
    with pytest.raises(ValueError, match="map"):
        bind_template(original, structure, "LIG", atom_map_path=path)


@pytest.mark.parametrize(
    "smiles, message",
    [
        ("CC.O", "connected"),
        ("[CH3]", "Radical"),
        ("CC(O)F", "undefined stereochemistry"),
    ],
)
def test_invalid_template_chemistry_has_durable_diagnostic(tmp_path, smiles, message):
    original, _, structure = case(tmp_path)
    template = Chem.MolFromSmiles(smiles)
    AllChem.Compute2DCoords(template)
    save(original, template)
    output = tmp_path / "resolved"
    with pytest.raises(ValueError, match=message):
        resolve_ligand(original, structure, "LIG", output)
    report = json.loads((output / "ligand_binding.json").read_text())
    assert report["status"] == "failed"
    assert report["stage"] == "template_and_heavy_atom_mapping"
    assert not (output / "resolved_ligand.sdf").exists()


def test_missing_template_still_writes_binding_diagnostic(tmp_path):
    original, _, structure = case(tmp_path)
    original.unlink()
    with pytest.raises(FileNotFoundError):
        resolve_ligand(original, structure, "LIG", tmp_path / "output")
    report = json.loads((tmp_path / "output/ligand_binding.json").read_text())
    assert report["status"] == "failed"
    assert "FileNotFoundError" in report["error"]


def test_template_isotope_is_preserved_and_explicit_map_cannot_change_labeled_h(
    tmp_path,
):
    original, molecule, structure = case(tmp_path, "[2H]OC")
    isotope_index = next(a.GetIdx() for a in molecule.GetAtoms() if a.GetIsotope() == 2)
    structure.atoms[isotope_index].identity.element = "D"
    resolved, _ = resolve_ligand(original, structure, "LIG", tmp_path / "resolved")
    assert resolved.GetAtomWithIdx(isotope_index).GetIsotope() == 2
    structure.atoms[isotope_index].identity.element = "T"
    mapping = tmp_path / "mapping.json"
    mapping.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "complex_sha256": structure.source_sha256,
                "template_sha256": sha256_file(original),
                "atom_pairs": [
                    {"complex_atom_serial": a.serial, "template_atom_index": i}
                    for i, a in enumerate(structure.atoms)
                ],
            }
        )
    )
    with pytest.raises(ValueError, match="isotope"):
        resolve_ligand(
            original, structure, "LIG", tmp_path / "bad", atom_map_path=mapping
        )

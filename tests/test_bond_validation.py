"""Mapped chemistry witnesses for lossy Amber bond encodings."""

from pathlib import Path

import pytest
from rdkit import Chem

from cadd_md.ligand_chemistry import inspect_parameterized_mol2
from test_openbpmd_ligand_contract import generated_ligand


def amber_pair(tmp_path, smiles, special=None):
    molecule = generated_ligand(tmp_path / "ligand.sdf", smiles)
    kekule = Chem.Mol(molecule)
    Chem.Kekulize(kekule, clearAromaticFlags=False)
    mol2 = ["@<TRIPOS>MOLECULE", "LIG", "@<TRIPOS>ATOM"]
    ac = [f"CHARGE {Chem.GetFormalCharge(molecule):.2f}"]
    for atom in molecule.GetAtoms():
        i = atom.GetIdx()
        xyz = molecule.GetConformer().GetAtomPosition(i)
        name = f"{atom.GetSymbol()}{i+1}"
        kind = (
            "ca"
            if atom.GetIsAromatic() and atom.GetAtomicNum() == 6
            else atom.GetSymbol().lower()
        )
        charge = atom.GetFormalCharge()
        mol2.append(
            f"{i+1} {name} {xyz.x:.4f} {xyz.y:.4f} {xyz.z:.4f} {kind} 1 LIG {charge:.6f}"
        )
        ac.append(
            f"ATOM {i+1} {name} LIG 1 {xyz.x:.3f} {xyz.y:.3f} {xyz.z:.3f} {charge:.6f} {kind}"
        )
    mol2.append("@<TRIPOS>BOND")
    for bond in kekule.GetBonds():
        i, a, b = bond.GetIdx(), bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
        code = int(bond.GetBondTypeAsDouble()) + (6 if bond.GetIsAromatic() else 0)
        if special and tuple(sorted((a, b))) in special:
            code = special[tuple(sorted((a, b)))]
        # Fixtures use carbon-only aromatic rings, whose GAFF types serialize as ar.
        token = {6: "2", 7: "ar", 8: "ar", 9: "1", 10: "ar"}.get(code, str(code))
        mol2.append(f"{i+1} {a+1} {b+1} {token}")
        ac.append(f"BOND {i+1} {a+1} {b+1} {code}")
    path, evidence = tmp_path / "ligand.mol2", tmp_path / "ANTECHAMBER_AC.AC"
    path.write_text("\n".join(mol2) + "\n")
    evidence.write_text("\n".join(ac) + "\n")
    return molecule, path, evidence


@pytest.mark.parametrize(
    "smiles,special",
    [
        ("CCCC(=O)[O-]", {(3, 4): 9, (3, 5): 9}),
        ("C[N+](=O)[O-]", {(1, 2): 6, (1, 3): 6}),
        ("COP(=O)([O-])[O-]", {(2, 3): 9, (2, 4): 9, (2, 5): 9}),
        ("CC(=O)N", {}),
        ("C=CC#N", {}),
        ("c1ccccc1", {}),
    ],
)
def test_supported_amber_encodings(tmp_path, smiles, special):
    molecule, mol2, ac = amber_pair(tmp_path, smiles, special)
    original = (mol2.read_bytes(), ac.read_bytes(), Chem.MolToSmiles(molecule))
    report = inspect_parameterized_mol2(mol2, molecule, ac_path=ac)["graph_validation"]
    assert report["status"] == "accepted"
    assert report["ac_sha256"] and report["mol2_sha256"]
    assert original == (mol2.read_bytes(), ac.read_bytes(), Chem.MolToSmiles(molecule))


def test_lossy_carboxylate_requires_ac_evidence(tmp_path):
    molecule, mol2, ac = amber_pair(tmp_path, "CCCC(=O)[O-]", {(3, 4): 9, (3, 5): 9})
    with pytest.raises(ValueError, match="no matching"):
        inspect_parameterized_mol2(mol2, molecule)
    ac.unlink()
    with pytest.raises(ValueError, match="required ANTECHAMBER_AC.AC"):
        inspect_parameterized_mol2(mol2, molecule, ac_path=ac)


@pytest.mark.parametrize(
    "mutation",
    ["bond", "self", "duplicate", "unknown", "type", "coordinates", "charge"],
)
def test_inconsistent_ac_evidence_is_rejected(tmp_path, mutation):
    molecule, mol2, ac = amber_pair(tmp_path, "CCCC(=O)[O-]", {(3, 4): 9, (3, 5): 9})
    lines = ac.read_text().splitlines()
    if mutation == "charge":
        lines[0] = "CHARGE 0.0"
    elif mutation in ("type", "coordinates"):
        row = lines[1].split()
        row[9 if mutation == "type" else 5] = "n3" if mutation == "type" else "100.0"
        lines[1] = " ".join(row)
    else:
        index = next(i for i, line in enumerate(lines) if line.startswith("BOND"))
        row = lines[index].split()
        if mutation == "bond":
            row[4] = "2"
        elif mutation == "self":
            row[3] = row[2]
        elif mutation == "unknown":
            row[4] = "42"
        elif mutation == "duplicate":
            lines.append(lines[index])
        lines[index] = " ".join(row)
    ac.write_text("\n".join(lines) + "\n")
    report = {}
    with pytest.raises(ValueError):
        inspect_parameterized_mol2(mol2, molecule, ac_path=ac, graph_report=report)
    assert report["status"] == "rejected" and report["reason"]


@pytest.mark.parametrize("code", [6, 9, 10])
def test_special_codes_are_not_bond_order_wildcards(tmp_path, code):
    molecule, mol2, ac = amber_pair(tmp_path, "C=C", {(0, 1): code})
    with pytest.raises(ValueError, match="no matching"):
        inspect_parameterized_mol2(mol2, molecule, ac_path=ac)


def test_resonance_reassignment_keeps_formal_charge_and_hydrogens(tmp_path):
    molecule, mol2, ac = amber_pair(tmp_path, "CCCC(=O)[O-]")
    # Swap the single/double assignment between the mapped oxygens.
    for path in (mol2, ac):
        lines = path.read_text().splitlines()
        for i, line in enumerate(lines):
            tokens = line.split()
            if path == ac and tokens[0] == "BOND" and tokens[1] in ("4", "5"):
                tokens[4] = "1" if tokens[1] == "4" else "2"
                lines[i] = " ".join(tokens)
            elif path == mol2 and len(tokens) == 4 and tokens[0] in ("4", "5"):
                tokens[3] = "1" if tokens[0] == "4" else "2"
                lines[i] = " ".join(tokens)
        path.write_text("\n".join(lines) + "\n")
    report = inspect_parameterized_mol2(mol2, molecule, ac_path=ac)["graph_validation"]
    assert report["candidates_examined"] > 1
    assert report["candidate_formal_charges"][4:6] == [-1, 0]


def test_incompatible_resonance_bonds_cannot_be_combined(tmp_path):
    molecule, mol2, _ = amber_pair(tmp_path, "CCCC(=O)[O-]")
    lines = mol2.read_text().splitlines()
    for i, line in enumerate(lines):
        tokens = line.split()
        if len(tokens) == 4 and tokens[0] in ("4", "5"):
            tokens[3] = "2"
            lines[i] = " ".join(tokens)
    mol2.write_text("\n".join(lines) + "\n")
    with pytest.raises(ValueError, match="no matching"):
        inspect_parameterized_mol2(mol2, molecule)


@pytest.mark.parametrize("mutation", ["hydrogen", "duplicate", "extra", "self"])
def test_mol2_topology_mutations_fail(tmp_path, mutation):
    molecule, mol2, ac = amber_pair(tmp_path, "CCO")
    lines = mol2.read_text().splitlines()
    bond_start = lines.index("@<TRIPOS>BOND") + 1
    if mutation == "duplicate":
        lines.append(lines[bond_start])
    elif mutation == "extra":
        lines.append("999 1 3 1")
    elif mutation == "self":
        lines[bond_start] = "1 1 1 1"
    else:
        row = lines[bond_start + 2].split()
        row[1] = "2"
        lines[bond_start + 2] = " ".join(row)
    mol2.write_text("\n".join(lines) + "\n")
    with pytest.raises(ValueError):
        inspect_parameterized_mol2(mol2, molecule, ac_path=ac)


def test_atom_ids_order_and_names_do_not_define_mapping(tmp_path):
    molecule, mol2, ac = amber_pair(tmp_path, "CCCC(=O)[O-]", {(3, 4): 9, (3, 5): 9})
    lines = ac.read_text().splitlines()
    atoms = [line.split() for line in lines if line.startswith("ATOM")]
    bonds = [line.split() for line in lines if line.startswith("BOND")]
    ids = {int(row[1]): 1000 - int(row[1]) for row in atoms}
    for row in atoms:
        row[1] = str(ids[int(row[1])])
        row[2] = "renamed" + row[1]
    for row in bonds:
        row[2] = str(ids[int(row[2])])
        row[3] = str(ids[int(row[3])])
    ac.write_text(
        lines[0]
        + "\n"
        + "\n".join(" ".join(row) for row in reversed(atoms + bonds))
        + "\n"
    )
    assert (
        inspect_parameterized_mol2(mol2, molecule, ac_path=ac)["graph_validation"][
            "status"
        ]
        == "accepted"
    )


@pytest.mark.parametrize("capped", [True, False])
def test_search_limit_and_exhaustion_have_distinct_diagnostics(
    tmp_path, monkeypatch, capped
):
    import cadd_md.bond_validation as validation

    molecule, mol2, _ = amber_pair(tmp_path, "C=C")
    text = mol2.read_text().replace("1 1 2 2", "1 1 2 1")
    mol2.write_text(text)
    monkeypatch.setattr(validation, "MAX_RESONANCE_FORMS", 2)
    monkeypatch.setattr(
        validation, "_candidates", lambda mol: iter([mol] * (3 if capped else 1))
    )
    with pytest.raises(ValueError, match="search limit" if capped else "no matching"):
        inspect_parameterized_mol2(mol2, molecule)


@pytest.mark.external
@pytest.mark.parametrize("smiles", ["CCO", "c1ccccc1"])
def test_validation_preserves_existing_amber_parameters(tmp_path, monkeypatch, smiles):
    import numpy as np
    import parmed
    import cadd_md.bond_validation as validation
    from cadd_md.minimize.config import MinimizeConfig
    from cadd_md.minimize.preparation import prepare_complex
    from test_openbpmd_real_preparation import generated_input

    complex_path, ligand_path, _ = generated_input(
        tmp_path, contacting=True, ligand_smiles=smiles
    )
    config = MinimizeConfig(complex_pdb_path=complex_path, ligand_path=ligand_path)

    # Reproduce the previous strict reconstruction for a historically accepted ligand.
    def previous_validator(molecule, atoms, rows, mapping, **kwargs):
        graph = Chem.RWMol()
        for atom in molecule.GetAtoms():
            graph.AddAtom(Chem.Atom(atom))
        orders = {
            "1": Chem.BondType.SINGLE,
            "2": Chem.BondType.DOUBLE,
            "3": Chem.BondType.TRIPLE,
            "ar": Chem.BondType.AROMATIC,
            "am": Chem.BondType.SINGLE,
        }
        for row in rows:
            graph.AddBond(mapping[int(row[1])], mapping[int(row[2])], orders[row[3]])
        observed = graph.GetMol()
        Chem.SanitizeMol(observed)
        assert Chem.MolToSmiles(observed, isomericSmiles=False) == Chem.MolToSmiles(
            molecule, isomericSmiles=False
        )
        return {"status": "accepted"}

    with monkeypatch.context() as patched:
        patched.setattr(validation, "validate_bond_representation", previous_validator)
        prepare_complex(config, tmp_path / "before")
    prepare_complex(config, tmp_path / "after")
    before = parmed.load_file(str(tmp_path / "before" / "physical.prmtop"))
    after = parmed.load_file(str(tmp_path / "after" / "physical.prmtop"))
    # Includes all serialized bonded, nonbonded, GB and charge parameters.
    assert before.parm_data.keys() == after.parm_data.keys()
    for key in before.parm_data:
        np.testing.assert_array_equal(
            before.parm_data[key], after.parm_data[key], err_msg=key
        )


@pytest.mark.external
def test_disulfide_preparation_specifies_the_bond_exactly_once(tmp_path):
    """A disulfide must be specified exactly once: LEaP aborts on duplicates.

    Prepared proteins carry the validated links as CONECT records and tleap's
    loadpdb honors them; an explicit ``bond`` command for the same SG-SG pair
    is a duplicate bond specification that fails the topology build.
    """
    import parmed
    from cadd_md.minimize.config import MinimizeConfig
    from cadd_md.minimize.preparation import prepare_complex
    from test_openbpmd_real_preparation import generated_input

    complex_path, ligand_path, _ = generated_input(
        tmp_path, state="CYX", contacting=True, ligand_smiles="CCO"
    )
    config = MinimizeConfig(complex_pdb_path=complex_path, ligand_path=ligand_path)
    prepared = tmp_path / "prepared"
    prepare_complex(config, prepared)

    leap = (prepared / "leap.in").read_text()
    assert not [
        line for line in leap.splitlines()
        if line.startswith("bond ") and ".SG " in line
    ], "explicit SG-SG bond commands duplicate the serialized CONECT records"
    topology = parmed.load_file(str(prepared / "physical.prmtop"))
    sulfur_bonds = [
        bond for bond in topology.bonds
        if bond.atom1.name == "SG" and bond.atom2.name == "SG"
    ]
    assert len(sulfur_bonds) == 1, "the disulfide must exist exactly once in the topology"


def test_aromatic_code_ten_and_explicit_amide_token(tmp_path):
    molecule, mol2, ac = amber_pair(tmp_path, "c1ccccc1", {(0, 1): 10})
    assert (
        inspect_parameterized_mol2(mol2, molecule, ac_path=ac)["graph_validation"][
            "status"
        ]
        == "accepted"
    )
    molecule, mol2, ac = amber_pair(tmp_path, "CC(=O)N")
    lines = mol2.read_text().splitlines()
    for i, line in enumerate(lines):
        row = line.split()
        if len(row) == 4 and row[1:3] == ["2", "4"]:
            row[3] = "am"
            lines[i] = " ".join(row)
    mol2.write_text("\n".join(lines) + "\n")
    assert (
        inspect_parameterized_mol2(mol2, molecule)["graph_validation"]["status"]
        == "accepted"
    )


@pytest.mark.parametrize("smiles", ["[13CH3][C@H](O)F", "C/C=C/C"])
def test_authoritative_isotopes_and_stereochemistry_are_preserved(tmp_path, smiles):
    molecule, mol2, ac = amber_pair(tmp_path, smiles)
    original = Chem.MolToSmiles(molecule, isomericSmiles=True)
    inspect_parameterized_mol2(mol2, molecule, ac_path=ac)
    assert Chem.MolToSmiles(molecule, isomericSmiles=True) == original


@pytest.mark.external
@pytest.mark.parametrize("tool", ["minimize", "openbpmd"])
def test_missing_ac_failure_is_retained_in_preparation_summary(
    tmp_path, monkeypatch, tool
):
    import json
    import os
    import sys
    import cadd_md.amber as amber
    from test_openbpmd_real_preparation import generated_input

    binaries = Path(sys.executable).parent
    if not (binaries / "antechamber").is_file():
        pytest.skip("AmberTools unavailable")
    monkeypatch.setenv("PATH", str(binaries) + os.pathsep + os.environ.get("PATH", ""))
    monkeypatch.setenv("AMBERHOME", str(binaries.parent))
    normalize = amber.normalize_generated_mol2

    def remove_evidence(raw, output, molecule, residue_name, *, ac_path):
        ac_path.unlink()
        return normalize(raw, output, molecule, residue_name, ac_path=ac_path)

    monkeypatch.setattr(amber, "normalize_generated_mol2", remove_evidence)
    complex_path, ligand_path, _ = generated_input(
        tmp_path, contacting=True, ligand_smiles="CCCC(=O)[O-]"
    )
    prep = tmp_path / "prep"
    with pytest.raises(ValueError, match="required ANTECHAMBER_AC.AC"):
        if tool == "minimize":
            from cadd_md.minimize.config import MinimizeConfig
            from cadd_md.minimize.preparation import prepare_complex

            prepare_complex(
                MinimizeConfig(complex_pdb_path=complex_path, ligand_path=ligand_path),
                prep,
            )
        else:
            from cadd_md.openbpmd.workflow import OpenBPMDConfig, OpenBPMDWorkflow

            config = OpenBPMDConfig(
                complex_pdb_path=complex_path,
                ligand_path=ligand_path,
                lig_resname="LIG",
                run_directory=tmp_path / "run",
                registry_path=tmp_path / "registry.sqlite",
            )
            OpenBPMDWorkflow(config)._preprocess_system(
                prep, tmp_path, tmp_path / "stdout", tmp_path / "stderr"
            )
    summary = json.loads((prep / "preparation_summary.json").read_text())
    assert summary["status"] == "failed"
    report = summary["charge_validation"][0]
    assert report["graph_validation"]["status"] == "rejected"
    assert "required ANTECHAMBER_AC.AC" in report["graph_validation"]["reason"]
    assert Path(report["report_path"]).is_file()
    assert Path(report["raw_path"]).is_file()
    assert not Path(report["output_path"]).exists()


def test_aromatic_ring_cannot_lose_all_double_bonds(tmp_path):
    molecule, mol2, _ = amber_pair(tmp_path, "c1ccccc1")
    mol2.write_text(mol2.read_text().replace(" ar\n", " 1\n"))
    with pytest.raises(ValueError, match="no matching"):
        inspect_parameterized_mol2(mol2, molecule)

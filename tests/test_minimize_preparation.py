"""Real Amber/OpenMM preparation contracts using generated molecular fixtures."""

import json
from pathlib import Path

import numpy as np
import pytest

from cadd_md.minimize.config import MinimizeConfig
from cadd_md.minimize.preparation import prepare_complex
from cadd_md.structure_contract import (
    sha256_file,
    read_pdb,
    write_pdb_subset,
    AtomIdentity,
    PdbAtom,
    ResidueIdentity,
)
from test_openbpmd_real_preparation import generated_input


@pytest.fixture
def ordinary_input(tmp_path):
    complex_path, ligand_path, _ = generated_input(
        tmp_path, contacting=True, ligand_smiles="CCO"
    )
    return MinimizeConfig(complex_pdb_path=complex_path, ligand_path=ligand_path)


@pytest.mark.external
def test_prepare_dry_complex_preserves_every_atom_and_physical_model(
    tmp_path, ordinary_input
):
    from openmm import unit

    prepared = prepare_complex(ordinary_input, tmp_path / "prep")
    original = read_pdb(ordinary_input.complex_pdb_path)
    for i, source in enumerate(prepared.input_atom_indices):
        if source is not None:
            np.testing.assert_array_equal(
                prepared.positions_nm[i], np.array(original.atoms[source].xyz) / 10
            )
    assert prepared.system.getNumConstraints() == 0
    assert all(
        prepared.system.getParticleMass(i).value_in_unit(unit.dalton) > 0
        for i in range(len(prepared.structure.atoms))
    )
    assert sorted(prepared.component_kinds.values()) == [
        "ligand",
        "protein",
        "protein",
        "protein",
    ]
    assert prepared.summary["solvation_count"] == 0
    assert prepared.summary["physical_model"]["implicit_solvent"] == "OBC2"
    assert (tmp_path / "prep" / "physical_system.xml").is_file()
    assert "solvatebox" not in (tmp_path / "prep" / "leap.in").read_text()
    assert len(prepared.ligand_atom_mapping) == prepared.ligand.GetNumAtoms()
    parmchk = [
        entry["argv"]
        for entry in prepared.summary["commands"]
        if Path(entry["argv"][0]).name == "parmchk2"
    ]
    assert parmchk and all(argv[argv.index("-s") + 1] == "gaff2" for argv in parmchk)


@pytest.mark.external
def test_prepared_amber_roundtrip_and_checksum_rejection(tmp_path, ordinary_input):
    first_dir = tmp_path / "first"
    first = prepare_complex(ordinary_input, first_dir)
    mapping = tmp_path / "mapping.json"
    mapping.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "input_sha256": sha256_file(ordinary_input.complex_pdb_path),
                "topology_sha256": sha256_file(first_dir / "physical.prmtop"),
                "coordinates_sha256": sha256_file(first_dir / "physical.inpcrd"),
                "input_atom_indices": first.input_atom_indices,
                "input_residue_indices": first.input_residue_indices,
            }
        )
    )
    config = MinimizeConfig(
        **{
            **ordinary_input.model_dump(),
            "amber_topology_path": first_dir / "physical.prmtop",
            "amber_coordinates_path": first_dir / "physical.inpcrd",
            "amber_mapping_path": mapping,
        }
    )
    original_topology = config.amber_topology_path.read_bytes()
    second = prepare_complex(config, tmp_path / "second")
    assert config.amber_topology_path.read_bytes() == original_topology
    assert not second.summary.get("charge_validation")
    np.testing.assert_array_equal(first.positions_nm, second.positions_nm)
    record = json.loads(mapping.read_text())
    record["input_sha256"] = "bad"
    mapping.write_text(json.dumps(record))
    with pytest.raises(ValueError, match="checksum mismatch"):
        prepare_complex(config, tmp_path / "bad")
    assert (
        json.loads((tmp_path / "bad" / "preparation_summary.json").read_text())[
            "status"
        ]
        == "failed"
    )


def append_ion(path, element="Na", position=(25, 0, 0)):
    structure = read_pdb(path)
    ri, ai = len(structure.residues), len(structure.atoms)
    structure.residues.append(
        ResidueIdentity(
            index=ri, chain_index=99, chain_id="Z", number="1", name=element.upper()
        )
    )
    structure.atoms.append(
        PdbAtom(
            identity=AtomIdentity(
                index=ai, residue_index=ri, name=element, element=element
            ),
            serial=ai + 1,
            record="HETATM",
            xyz=position,
        )
    )
    write_pdb_subset(structure, path, list(range(len(structure.atoms))))
    return ri, ai


@pytest.mark.external
@pytest.mark.parametrize("component", ["water", "cofactor", "carboxylate", "ion"])
def test_retained_components_are_parameterized_without_loss(tmp_path, component):
    from rdkit import Chem
    from test_openbpmd_ligand_contract import generated_ligand
    from cadd_md.minimize.inputs import _append_ligand

    complex_path, ligand_path, _ = generated_input(
        tmp_path, hydrated=component == "water", ligand_smiles="CCO"
    )
    extra = {}
    if component == "ion":
        ri, _ = append_ion(complex_path)
        extra["isolated_ion_residue_indices"] = [ri]
    elif component in ("cofactor", "carboxylate"):
        cofactor_path = tmp_path / "cofactor.sdf"
        cofactor = generated_ligand(
            cofactor_path, "CC(=O)[O-]" if component == "carboxylate" else "CO"
        )
        conformer = cofactor.GetConformer()
        for i, xyz in enumerate(conformer.GetPositions()):
            conformer.SetAtomPosition(i, xyz + [20, 0, 0])
        with Chem.SDWriter(str(cofactor_path)) as writer:
            writer.write(cofactor)
        structure = _append_ligand(read_pdb(complex_path), cofactor, "COF")
        ri = len(structure.residues) - 1
        write_pdb_subset(structure, complex_path, list(range(len(structure.atoms))))
        extra["cofactors"] = [{"residue_index": ri, "chemistry_path": cofactor_path}]
    config = MinimizeConfig(
        complex_pdb_path=complex_path, ligand_path=ligand_path, **extra
    )
    prepared = prepare_complex(config, tmp_path / "prep")
    assert (
        "cofactor" if component == "carboxylate" else component
    ) in prepared.component_kinds.values()
    reports = prepared.summary["charge_validation"]
    assert len(reports) == (2 if component in ("cofactor", "carboxylate") else 1)
    assert all(abs(r["final_sum"] - r["formal_charge"]) <= 1e-8 for r in reports)
    assert len([i for i in prepared.input_atom_indices if i is not None]) == len(
        read_pdb(complex_path).atoms
    )
    assert np.isfinite(prepared.positions_nm).all()
    from openmm import Context, VerletIntegrator, Platform, unit

    context = Context(
        prepared.system,
        VerletIntegrator(0.001),
        Platform.getPlatformByName("Reference"),
    )
    context.setPositions(prepared.positions_nm)
    state = context.getState(getEnergy=True, getForces=True)
    assert np.isfinite(
        state.getPotentialEnergy().value_in_unit(unit.kilojoule_per_mole)
    )
    assert np.isfinite(
        state.getForces(asNumpy=True).value_in_unit(
            unit.kilojoule_per_mole / unit.nanometer
        )
    ).all()


@pytest.mark.external
def test_unknown_and_undeclared_metal_components_fail_before_parameterization(
    tmp_path, ordinary_input
):
    append_ion(ordinary_input.complex_pdb_path, "Zn")
    with pytest.raises(ValueError, match="Unsupported component"):
        prepare_complex(ordinary_input, tmp_path / "prep")
    report = json.loads((tmp_path / "prep" / "preparation_summary.json").read_text())
    assert report["commands"] == []


@pytest.mark.external
def test_supplied_coordinated_metal_model_and_missing_gb_parameters(
    tmp_path, ordinary_input
):
    import parmed

    ri, ai = append_ion(ordinary_input.complex_pdb_path)
    automatic = MinimizeConfig(
        **{**ordinary_input.model_dump(), "isolated_ion_residue_indices": [ri]}
    )
    first_dir = tmp_path / "automatic"
    first = prepare_complex(automatic, first_dir)
    parm = parmed.load_file(
        str(first_dir / "physical.prmtop"), xyz=str(first_dir / "physical.inpcrd")
    )
    # A deliberately declared nonbonded coordination model exercises the supplied
    # parameter route. It is a software contract fixture, not calibrated site chemistry.
    donor = next(
        a.identity.index
        for a in read_pdb(ordinary_input.complex_pdb_path).atoms
        if a.identity.element == "O"
    )
    mapping = tmp_path / "supplied_mapping.json"
    mapping_record = {
        "input_sha256": sha256_file(ordinary_input.complex_pdb_path),
        "topology_sha256": sha256_file(first_dir / "physical.prmtop"),
        "coordinates_sha256": sha256_file(first_dir / "physical.inpcrd"),
        "input_atom_indices": first.input_atom_indices,
        "input_residue_indices": first.input_residue_indices,
    }
    mapping.write_text(json.dumps(mapping_record))
    config = MinimizeConfig(
        **{
            **ordinary_input.model_dump(),
            "amber_topology_path": first_dir / "physical.prmtop",
            "amber_coordinates_path": first_dir / "physical.inpcrd",
            "amber_mapping_path": mapping,
            "metal_sites": [
                {
                    "atom_index": ai,
                    "oxidation_state": 1,
                    "coordinating_atom_indices": [donor],
                    "parameter_source": "Generated nonbonded sodium-site contract fixture",
                }
            ],
        }
    )
    second = prepare_complex(config, tmp_path / "supplied")
    assert second.summary["metal_sites"][0]["coordinating_atom_indices"] == [donor]
    assert second.component_kinds[second.input_residue_indices.index(ri)] == "metal"
    parm.atoms[-1].solvent_radius = 0
    parm.save(str(first_dir / "physical.prmtop"), overwrite=True)
    mapping_record["topology_sha256"] = sha256_file(first_dir / "physical.prmtop")
    mapping.write_text(json.dumps(mapping_record))
    with pytest.raises(ValueError, match="GB radii"):
        prepare_complex(config, tmp_path / "bad_gb")


@pytest.mark.external
def test_separate_protein_ligand_input(tmp_path, ordinary_input):
    structure = read_pdb(ordinary_input.complex_pdb_path)
    protein = tmp_path / "separate_protein.pdb"
    indices = [
        a.identity.index
        for a in structure.atoms
        if structure.residues[a.identity.residue_index].name != "LIG"
    ]
    write_pdb_subset(structure, protein, indices)
    config = MinimizeConfig(
        protein_pdb_path=protein, ligand_path=ordinary_input.ligand_path
    )
    prepared = prepare_complex(config, tmp_path / "prep")
    assert len(prepared.ligand_atom_mapping) == prepared.ligand.GetNumAtoms()


@pytest.mark.external
def test_missing_hydrogens_are_recorded_and_supplied_heavy_atoms_preserved(
    tmp_path, ordinary_input
):
    structure = read_pdb(ordinary_input.complex_pdb_path)
    structure.bonds = [
        (a, b, order)
        for a, b, order in structure.bonds
        if structure.atoms[a].identity.element != "H"
        and structure.atoms[b].identity.element != "H"
    ]
    heavy = [a.identity.index for a in structure.atoms if a.identity.element != "H"]
    write_pdb_subset(structure, ordinary_input.complex_pdb_path, heavy)
    prepared = prepare_complex(ordinary_input, tmp_path / "prep")
    added = prepared.summary["validation"]["added_hydrogen_indices"]
    assert added
    assert all(prepared.structure.atoms[i].identity.element == "H" for i in added)
    assert sum(i is not None for i in prepared.input_atom_indices) == len(heavy)


@pytest.mark.external
def test_invalid_mapping_and_covalent_topology_rejected(tmp_path, ordinary_input):
    import parmed
    from cadd_md.minimize.inputs import read_inputs
    from cadd_md.minimize.validation import validate_prepared, coordinate_mapping

    directory = tmp_path / "prep"
    first = prepare_complex(ordinary_input, directory)
    inputs = read_inputs(ordinary_input, tmp_path / "validation_inputs")
    parm = parmed.load_file(
        str(directory / "physical.prmtop"), xyz=str(directory / "physical.inpcrd")
    )
    mapping = list(first.input_atom_indices)
    mapping[1] = mapping[0]
    with pytest.raises(ValueError, match="every input atom exactly once"):
        validate_prepared(parm, inputs, mapping, first.input_residue_indices)
    ligand_indices = list(first.ligand_atom_mapping)
    ligand_atom = ligand_indices[0]
    protein_atom = next(a.idx for a in parm.atoms if a.idx not in ligand_indices)
    bond_type = parmed.BondType(300, 1.5)
    parm.bond_types.append(bond_type)
    parm.bonds.append(
        parmed.Bond(parm.atoms[protein_atom], parm.atoms[ligand_atom], type=bond_type)
    )
    with pytest.raises(ValueError, match="covalent target ligand"):
        validate_prepared(
            parm, inputs, first.input_atom_indices, first.input_residue_indices
        )
    # Coincident, same-element atoms cannot be assigned by their array order.
    residue = parm.residues[0]
    hydrogens = [a.idx for a in residue.atoms if a.atomic_number == 1]
    xyz = parm.coordinates.copy()
    xyz[hydrogens[1]] = xyz[hydrogens[0]]
    parm.coordinates = xyz
    with pytest.raises(ValueError, match="ambiguously mapped"):
        coordinate_mapping(parm, inputs, first.input_residue_indices)


@pytest.mark.external
def test_mol_chemistry_input_and_sdf_properties(tmp_path, ordinary_input):
    from rdkit import Chem
    from cadd_md.minimize.inputs import read_inputs

    molecule = Chem.SDMolSupplier(str(ordinary_input.ligand_path), removeHs=False)[0]
    molecule.SetProp("pose_id", "pose-17")
    with Chem.SDWriter(str(ordinary_input.ligand_path)) as writer:
        writer.write(molecule)
    inputs = read_inputs(ordinary_input, tmp_path / "sdf_inputs")
    assert inputs.molecules[inputs.ligand_residue_index].GetProp("pose_id") == "pose-17"
    mol_path = tmp_path / "ligand.mol"
    Chem.MolToMolFile(molecule, str(mol_path))
    config = MinimizeConfig(**{**ordinary_input.model_dump(), "ligand_path": mol_path})
    resolved = read_inputs(config, tmp_path / "mol_inputs")
    assert (
        resolved.molecules[resolved.ligand_residue_index].GetNumAtoms()
        == molecule.GetNumAtoms()
    )


@pytest.mark.external
def test_unresolved_gaff_parameters_are_rejected(tmp_path, ordinary_input, monkeypatch):
    from cadd_md.minimize import preparation

    original = preparation.parameterize_gaff2

    def unresolved(*args, **kwargs):
        evidence = original(*args, **kwargs)
        with kwargs["frcmod_path"].open("a") as handle:
            handle.write("\nATTN, need revision\n")
        return evidence

    monkeypatch.setattr(preparation, "parameterize_gaff2", unresolved)
    with pytest.raises(ValueError, match="unresolved GAFF2"):
        prepare_complex(ordinary_input, tmp_path / "bad")


@pytest.mark.external
@pytest.mark.parametrize("element", ["Al", "Pt", "Cr"])
def test_supplied_other_metals_cannot_bypass_site_declarations(
    tmp_path, ordinary_input, element
):
    from cadd_md.minimize.inputs import read_inputs

    append_ion(ordinary_input.complex_pdb_path, element)
    config = ordinary_input.model_copy(
        update={"amber_topology_path": tmp_path / "not_read.prmtop"}
    )
    with pytest.raises(ValueError, match="requires explicit oxidation state"):
        read_inputs(config, tmp_path / "inputs")


@pytest.mark.external
def test_missing_standard_protein_bond_rejected_without_pdb_conect(
    tmp_path, ordinary_input
):
    from openmm import app
    from cadd_md.minimize.inputs import read_inputs
    from cadd_md.minimize.preparation import _validate_standard_protein_bonds

    prepared = prepare_complex(ordinary_input, tmp_path / "prepared")
    inputs = read_inputs(ordinary_input, tmp_path / "input")
    broken = app.Topology()
    atoms = []
    for chain in prepared.topology.chains():
        added_chain = broken.addChain(chain.id)
        for residue in chain.residues():
            added_residue = broken.addResidue(residue.name, added_chain)
            atoms.extend(
                broken.addAtom(atom.name, atom.element, added_residue)
                for atom in residue.atoms()
            )
    removed = False
    for first, second in prepared.topology.bonds():
        if not removed and {first.name, second.name} == {"CA", "C"}:
            removed = True
            continue
        broken.addBond(atoms[first.index], atoms[second.index])
    assert removed
    with pytest.raises(ValueError, match="missing standard protein bond"):
        _validate_standard_protein_bonds(
            broken, prepared.structure, inputs, prepared.input_residue_indices
        )


@pytest.mark.external
def test_missing_terminal_oxt_is_rejected_or_reconstructed(tmp_path, ordinary_input):
    """Predicted structures often omit OXT; reconstruction is explicit and recorded."""
    structure = read_pdb(ordinary_input.complex_pdb_path)
    protein = tmp_path / "no_oxt_protein.pdb"
    dropped = {
        a.identity.index for a in structure.atoms if a.identity.element == "H" or a.identity.name == "OXT"
    }
    structure.bonds = [(a, b, order) for a, b, order in structure.bonds if a not in dropped and b not in dropped]
    keep = [
        a.identity.index
        for a in structure.atoms
        if structure.residues[a.identity.residue_index].name != "LIG" and a.identity.index not in dropped
    ]
    assert any(structure.atoms[i].identity.name == "OXT" for i in dropped)
    write_pdb_subset(structure, protein, keep)
    rejected = MinimizeConfig(protein_pdb_path=protein, ligand_path=ordinary_input.ligand_path)
    with pytest.raises(ValueError, match="heavy atom"):
        prepare_complex(rejected, tmp_path / "rejected")
    config = MinimizeConfig(
        protein_pdb_path=protein, ligand_path=ordinary_input.ligand_path, terminal_oxt="reconstruct"
    )
    prepared = prepare_complex(config, tmp_path / "reconstructed")
    record = json.loads((tmp_path / "reconstructed" / "inputs" / "terminal_oxt_repair.json").read_text())
    assert record["source_sha256"] == sha256_file(protein)
    assert record["reconstructed_oxt"]
    names = {a.identity.name for a in prepared.structure.atoms}
    assert "OXT" in names
    with pytest.raises(ValueError, match="cannot be combined"):
        MinimizeConfig(
            protein_pdb_path=protein,
            ligand_path=ordinary_input.ligand_path,
            terminal_oxt="reconstruct",
            protein_states_path=protein,
            protein_links_path=protein,
        )


def test_terminal_oxt_repair_records_alias_and_proton_removal(tmp_path):
    from cadd_md.minimize.inputs import _reconstruct_terminal_oxt

    source = tmp_path / "protonated.pdb"
    source.write_text(
        "ATOM      1   CA ALA A   1       0.000   0.000   0.000  1.00  0.00           C\n"
        "ATOM      2    C ALA A   1       1.500   0.000   0.000  1.00  0.00           C\n"
        "ATOM      3  OT1 ALA A   1       2.000   1.000   0.000  1.00  0.00           O\n"
        "ATOM      4  OT2 ALA A   1       2.000  -1.000   0.000  1.00  0.00           O\n"
        "ATOM      5  HXT ALA A   1       3.000  -1.000   0.000  1.00  0.00           H\n"
        "TER\nEND\n"
    )
    repaired = _reconstruct_terminal_oxt(source, tmp_path)
    record = json.loads((tmp_path / "terminal_oxt_repair.json").read_text())
    assert record["source_sha256"] == sha256_file(source)
    assert record["output_sha256"] == sha256_file(repaired)
    assert not record["reconstructed_oxt"]
    assert {item["from"]: item["to"] for item in record["renamed_terminal_oxygens"]} == {"OT1": "O", "OT2": "OXT"}
    assert record["deprotonated_termini"][0]["removed_protons"] == ["HXT"]

"""Generated contract panel, not an affinity benchmark or calibrated metal model.

A protonated capped peptide and ethanol start with a deliberate mild heavy-atom
contact. Add retained water, methanol, or a declared nonbonded sodium site.
Exercise each mobility mode on identical starting structures and parameters.
"""

import json
from typing import get_args

import numpy as np
import pytest

from cadd_md.minimize.config import MinimizeConfig, MinimizeMode
from cadd_md.minimize.preparation import prepare_complex
from cadd_md.minimize.regions import select_regions
from cadd_md.minimize.engine import minimize_complex
from cadd_md.minimize.outputs import export_structures
from cadd_md.structure_contract import (
    AtomIdentity,
    PdbAtom,
    ResidueIdentity,
    read_pdb,
    write_pdb_subset,
    sha256_file,
)
from test_minimize_preparation import append_ion
from test_openbpmd_real_preparation import generated_input


def panel_config(tmp_path, component):
    from rdkit import Chem
    from cadd_md.minimize.inputs import _append_ligand
    from test_openbpmd_ligand_contract import generated_ligand

    complex_path, ligand_path, _ = generated_input(
        tmp_path, contacting=True, ligand_smiles="CCO"
    )
    structure = read_pdb(complex_path)
    ligand_atoms = [
        a
        for a in structure.atoms
        if structure.residues[a.identity.residue_index].name == "LIG"
    ]
    # Shorten the nearest contact from ~3 A to ~2.6 A without distorting bonds.
    for atom in ligand_atoms:
        atom.xyz = tuple(np.asarray(atom.xyz) - [0, 0, 0.35])
    center = np.mean([a.xyz for a in ligand_atoms], axis=0)
    extra = {}
    if component == "water":
        ri = len(structure.residues)
        structure.residues.append(
            ResidueIdentity(
                index=ri, chain_index=99, chain_id="W", number="1", name="HOH"
            )
        )
        first = len(structure.atoms)
        for name, element, offset in [
            ("O", "O", [0, 0, 4]),
            ("H1", "H", [0.957, 0, 4]),
            ("H2", "H", [-0.240, 0.927, 4]),
        ]:
            ai = len(structure.atoms)
            structure.atoms.append(
                PdbAtom(
                    identity=AtomIdentity(
                        index=ai, residue_index=ri, name=name, element=element
                    ),
                    serial=ai + 1,
                    record="HETATM",
                    xyz=tuple(center + offset),
                )
            )
        structure.bonds.extend([(first, first + 1, 1), (first, first + 2, 1)])
    elif component == "cofactor":
        path = tmp_path / "methanol.sdf"
        cofactor = generated_ligand(path, "CO")
        conf = cofactor.GetConformer()
        for i, xyz in enumerate(conf.GetPositions()):
            conf.SetAtomPosition(i, xyz + center + [5, 0, 0])
        with Chem.SDWriter(str(path)) as writer:
            writer.write(cofactor)
        structure = _append_ligand(structure, cofactor, "COF")
        extra["cofactors"] = [
            {"residue_index": len(structure.residues) - 1, "chemistry_path": path}
        ]
    write_pdb_subset(structure, complex_path, list(range(len(structure.atoms))))
    if component == "metal":
        donor = next(a for a in structure.atoms if a.identity.element == "O")
        ri, ai = append_ion(
            complex_path, position=tuple(np.array(donor.xyz) + [2.4, 0, 0])
        )
        automatic = MinimizeConfig(
            complex_pdb_path=complex_path,
            ligand_path=ligand_path,
            isolated_ion_residue_indices=[ri],
        )
        directory = tmp_path / "parameter_source"
        source = prepare_complex(automatic, directory)
        mapping = tmp_path / "prepared_mapping.json"
        mapping.write_text(
            json.dumps(
                {
                    "schema_version": 1,
                    "input_sha256": sha256_file(complex_path),
                    "topology_sha256": sha256_file(directory / "physical.prmtop"),
                    "coordinates_sha256": sha256_file(directory / "physical.inpcrd"),
                    "input_atom_indices": source.input_atom_indices,
                    "input_residue_indices": source.input_residue_indices,
                }
            )
        )
        extra.update(
            amber_topology_path=directory / "physical.prmtop",
            amber_coordinates_path=directory / "physical.inpcrd",
            amber_mapping_path=mapping,
            metal_sites=[
                dict(
                    atom_index=ai,
                    oxidation_state=1,
                    coordinating_atom_indices=[donor.identity.index],
                    parameter_source="Generated nonbonded sodium coordination contract; not a calibrated metal model",
                )
            ],
        )
    return MinimizeConfig(
        complex_pdb_path=complex_path, ligand_path=ligand_path, **extra
    )


@pytest.mark.external
@pytest.mark.parametrize("component", ["ordinary", "water", "cofactor", "metal"])
def test_all_modes_on_declared_scientific_panel(tmp_path, component):
    from openmm import unit
    from rdkit import Chem

    config = panel_config(tmp_path, component)
    prepared = prepare_complex(config, tmp_path / "prepared")
    original_masses = [
        prepared.system.getParticleMass(i).value_in_unit(unit.dalton)
        for i in range(prepared.system.getNumParticles())
    ]
    assert all(m > 0 for m in original_masses)
    for mode in get_args(MinimizeMode):
        config.mode = mode
        regions = select_regions(prepared, config)
        outcome = minimize_complex(prepared, regions, config, tmp_path / mode)
        report = outcome.diagnostics
        assert np.isfinite(outcome.positions_nm).all()
        np.testing.assert_array_equal(
            outcome.positions_nm[regions.fixed_indices],
            prepared.positions_nm[regions.fixed_indices],
        )
        flags = {item["code"] for item in report["quality_flags"]}
        assert (
            report["energy_changes_kj_mol"]["objective"] <= 0.01
            or "objective_increased" in flags
        )
        if report["convergence"]["status"] != "verified_converged":
            assert "convergence_unverified" in flags
        assert report["convergence"]["iterations"] <= config.max_iterations
        for phase in ("initial", "final"):
            energy = report[phase]["energy_kj_mol"]
            assert energy["physical"] == pytest.approx(
                energy["molecular_mechanics"] + energy["implicit_solvent"]
            )
            assert energy["objective"] == pytest.approx(
                energy["physical"] + energy["positional_restraint"]
            )
        artifacts = export_structures(
            prepared, outcome.positions_nm, tmp_path / mode / "structures"
        )
        ligand = Chem.SDMolSupplier(str(artifacts["minimized_ligand"]), removeHs=False)[
            0
        ]
        assert Chem.MolToSmiles(ligand) == Chem.MolToSmiles(prepared.ligand)
        states = json.loads(artifacts["protein_states"].read_text())
        assert states["output_sha256"] == sha256_file(artifacts["minimized_complex"])
    assert original_masses == [
        prepared.system.getParticleMass(i).value_in_unit(unit.dalton)
        for i in range(prepared.system.getNumParticles())
    ]


@pytest.mark.external
def test_cpu_gpu_energy_force_comparison_when_available(tmp_path):
    import openmm
    from openmm import unit

    config = panel_config(tmp_path, "ordinary")
    prepared = prepare_complex(config, tmp_path / "prepared")

    def evaluate(platform, properties):
        integrator = openmm.VerletIntegrator(0.001)
        context = openmm.Context(prepared.system, integrator, platform, properties)
        context.setPositions(prepared.positions_nm)
        state = context.getState(getEnergy=True, getForces=True)
        return (
            state.getPotentialEnergy().value_in_unit(unit.kilojoule_per_mole),
            state.getForces(asNumpy=True).value_in_unit(
                unit.kilojoule_per_mole / unit.nanometer
            ),
        )

    failures = []
    for name in ("CUDA", "OpenCL", "HIP"):
        try:
            platform = openmm.Platform.getPlatformByName(name)
            properties = (
                {"Precision": "mixed"}
                if "Precision" in platform.getPropertyNames()
                else {}
            )
            gpu_energy, gpu_force = evaluate(platform, properties)
            break
        except Exception as error:
            failures.append(f"{name}: {error}")
    else:
        pytest.skip("No usable GPU platform: " + "; ".join(failures))
    cpu_energy, cpu_force = evaluate(
        openmm.Platform.getPlatformByName("CPU"), {"Threads": "1"}
    )
    assert gpu_energy == pytest.approx(cpu_energy, rel=1e-4, abs=0.02)
    np.testing.assert_allclose(gpu_force, cpu_force, rtol=1e-3, atol=0.1)


@pytest.mark.external
def test_supplied_bonded_metal_model_preserves_bonds_and_export_handoffs(tmp_path):
    import parmed
    from cadd_md.minimize import MinimizeWorkflow
    from caddforge.core.job import JobStatus
    from cadd_md.protein_states import ProteinStateRecord, validate_state_output
    from cadd_md.protein_links import ProteinLinkRecord, validate_protein_links

    config = panel_config(tmp_path, "metal")
    parm = parmed.load_file(
        str(config.amber_topology_path), xyz=str(config.amber_coordinates_path)
    )
    mapping = json.loads(config.amber_mapping_path.read_text())
    site = config.metal_sites[0]
    metal = mapping["input_atom_indices"].index(site.atom_index)
    donor = mapping["input_atom_indices"].index(site.coordinating_atom_indices[0])
    bond_type = parmed.BondType(100.0, 2.4)
    parm.bond_types.append(bond_type)
    parm.bonds.append(parmed.Bond(parm.atoms[metal], parm.atoms[donor], type=bond_type))
    parm.save(str(config.amber_topology_path), overwrite=True)
    mapping["topology_sha256"] = sha256_file(config.amber_topology_path)
    config.amber_mapping_path.write_text(json.dumps(mapping))
    config.run_directory = tmp_path / "run"
    config.registry_path = tmp_path / "registry.sqlite"
    workflow = MinimizeWorkflow(config)
    result = workflow.run(workflow.prepare_job())
    assert result.status is JobStatus.COMPLETED, result.metrics
    assert json.loads(result.paths["output_mapping"].read_text())[
        "receptor_included_connected_environment"
    ]
    receptor = read_pdb(result.paths["minimized_protein"])
    assert any(a.identity.element == "Na" for a in receptor.atoms)
    links = ProteinLinkRecord.model_validate_json(
        result.paths["receptor_protein_links"].read_text()
    )
    assert any(link.kind == "covalent" for link in links.links)
    validate_protein_links(receptor, links)
    states = ProteinStateRecord.model_validate_json(
        result.paths["receptor_protein_states"].read_text()
    )
    validate_state_output(
        result.paths["minimized_protein"],
        states,
        report_path=tmp_path / "verified.json",
        allow_external_bonds=True,
    )
    # Existing repair workflows continue to reject bonds across their repair boundary.
    with pytest.raises(ValueError, match="Unsupported covalent bond"):
        validate_state_output(
            result.paths["minimized_protein"],
            states,
            report_path=tmp_path / "invalid.json",
        )

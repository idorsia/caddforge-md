"""Assemble an OpenMM model from bound coordinates and explicit SDF chemistry."""

from __future__ import annotations

import numpy as np
from caddforge.core.filesystem import atomic_write_json

from ..ligand_pose import resolve_ligand
from ..plain_md import PlainMDConfig, PlainMDWorkflow
from ..structure_contract import read_pdb
from ..trajectory_metadata import topology_record

SAGE = "openff-2.3.0"
FORCEFIELDS = ["amber14/protein.ff14SB.xml", "amber14/tip3p.xml"]


def resolve_inputs(config, directory):
    structure = read_pdb(
        config.complex_pdb_path, report_path=directory / "input-check.json"
    )
    if structure.raw_atom_count != len(structure.atoms):
        raise ValueError("Choose one alternate conformation before pose stability")
    ligand, evidence = resolve_ligand(
        config.ligand_path,
        structure,
        config.lig_resname,
        directory,
        atom_map_path=config.ligand_atom_map_path,
    )
    return structure, ligand, evidence


def assemble_complex(config, structure, ligand, evidence):
    """Replace the PDB ligand graph with the resolved graph, retaining bound coordinates."""
    from openmm import app, unit

    pdb = app.PDBFile(str(config.complex_pdb_path))
    residues = list(pdb.topology.residues())
    if len(residues) != len(structure.residues) or pdb.topology.getNumAtoms() != len(
        structure.atoms
    ):
        raise ValueError("OpenMM changed the input residue or atom inventory")
    xyz = np.asarray(pdb.positions.value_in_unit(unit.angstrom))
    if not np.allclose(xyz, [a.xyz for a in structure.atoms], rtol=0, atol=1e-6):
        raise ValueError("PDB parser disagreement on bound coordinates")
    target = next(r for r in structure.residues if r.name == config.lig_resname)
    residue = residues[target.index]
    if residue.name != target.name or {a.index for a in residue.atoms()} != set(
        map(int, evidence["complex_atom_mapping"])
    ):
        raise ValueError("OpenMM ligand identity disagrees with complex mapping")
    if any(
        (a.residue == residue) != (b.residue == residue)
        for a, b in pdb.topology.bonds()
    ):
        raise ValueError("Covalent ligand requires coupled parameterization")
    model = app.Modeller(pdb.topology, pdb.positions)
    model.delete([residue])
    if not any(
        a.name == "CA" and a.element == app.element.carbon
        for a in model.topology.atoms()
    ):
        raise ValueError("Docked complex requires a protein with Cα atoms")

    top = app.Topology()
    r = top.addResidue(
        target.name, top.addChain(target.chain_id), target.number, target.insertion_code
    )
    original = {
        int(j): structure.atoms[int(i)]
        for i, j in evidence["complex_atom_mapping"].items()
    }
    coords = ligand.GetConformer().GetPositions()
    atoms = []
    used = {a.identity.name for a in original.values()}
    hydrogen = 0
    for i, atom in enumerate(ligand.GetAtoms()):
        if i in original:
            name = original[i].identity.name
            coords[i] = original[i].xyz
        else:
            if atom.GetAtomicNum() != 1:
                raise ValueError("Missing bound heavy atom")
            while f"H{hydrogen}" in used:
                hydrogen += 1
            name = f"H{hydrogen}"
            used.add(name)
        atoms.append(
            top.addAtom(name, app.Element.getByAtomicNumber(atom.GetAtomicNum()), r)
        )
    for b in ligand.GetBonds():
        top.addBond(atoms[b.GetBeginAtomIdx()], atoms[b.GetEndAtomIdx()])
    from openmm import Vec3

    model.add(top, [Vec3(*v) for v in coords] * unit.angstrom)
    return model


def build_model(config, directory, seed):
    from openmm import unit

    structure, ligand, evidence = resolve_inputs(config, directory)
    runtime = PlainMDWorkflow._import_openmm_runtime()
    model = assemble_complex(config, structure, ligand, evidence)
    plain = PlainMDWorkflow(
        PlainMDConfig(
            system_pdb_path=config.complex_pdb_path,
            molecule_sdf_paths=[config.ligand_path],
            protein_states_path=config.protein_states_path,
            protein_links_path=config.protein_links_path,
            forcefields=FORCEFIELDS,
            ph=config.ph,
            padding=config.padding,
            ionic_strength=0.15,
            nonbonded_cutoff=0.9,
            temperature=298,
            pressure=1.01325,
            step_size_fs=2,
            simulation_time_ns=config.simulation_time_ns,
            report_interval=config.report_interval,
            checkpoint_interval=config.checkpoint_interval,
            seed=seed,
            heartbeat_interval_seconds=config.heartbeat_interval_seconds,
        )
    )
    molecule = runtime["Molecule"].from_rdkit(ligand, hydrogens_are_explicit=True)
    forcefield = plain._build_force_field(runtime, [molecule], ligand_forcefield=SAGE)
    # Plain MD adds protein H, honors paired protein chemistry, neutralizes and solvates.
    prepared = plain._prepare_system(runtime, model, forcefield)
    residues = [r for r in prepared.topology.residues() if r.name == config.lig_resname]
    if len(residues) != 1:
        raise ValueError("Prepared ligand residue is ambiguous")
    indices = [a.index for a in residues[0].atoms()]
    coords = np.asarray(prepared.positions.value_in_unit(unit.angstrom))
    if len(indices) != ligand.GetNumAtoms():
        raise ValueError("Ligand inventory changed during solvation")
    for origin, local in evidence["complex_atom_mapping"].items():
        if not np.allclose(
            coords[indices[local]], structure.atoms[int(origin)].xyz, rtol=0, atol=1e-5
        ):
            raise ValueError("Solvation changed a bound ligand coordinate")
    atomic_write_json(
        directory / "atom-mapping.json",
        {
            "ligand_to_engine": indices,
            "complex_to_engine": {
                str(i): indices[j] for i, j in evidence["complex_atom_mapping"].items()
            },
        },
    )
    atomic_write_json(directory / "topology.json", topology_record(prepared.topology))
    return plain, runtime, prepared, forcefield

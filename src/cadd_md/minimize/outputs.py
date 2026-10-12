"""Publish minimized structures with chemistry, identities, and fresh handoff records."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from cadd_md.ligand_chemistry import validate_ligand_stereochemistry
from cadd_md.protein_links import detect_protein_links
from cadd_md.protein_states import plan_protein_states, validate_state_output
from cadd_md.structure_contract import (
    CrossLink,
    read_pdb,
    write_pdb_subset,
    write_record,
    sha256_file,
)
from .validation import PreparedComplex


def export_structures(
    prepared: PreparedComplex, positions_nm: np.ndarray, directory: Path
) -> dict[str, Path]:
    """Preserve the ligand graph and regenerate records against the exported bytes."""
    from rdkit import Chem

    directory.mkdir(parents=True, exist_ok=True)
    structure = prepared.structure.model_copy(deep=True)
    topology_atoms = list(prepared.topology.atoms())
    for i, atom in enumerate(structure.atoms):
        atom.xyz = tuple(map(float, positions_nm[i] * 10))
        if prepared.component_kinds[atom.identity.residue_index] == "protein":
            atom.identity.name = topology_atoms[i].name
    structure.cross_links = []
    for a, b, _ in structure.bonds:
        first, second = structure.atoms[a], structure.atoms[b]
        if first.identity.residue_index != second.identity.residue_index:
            structure.cross_links.append(
                CrossLink(
                    atom_indices=(a, b),
                    kind="disulfide"
                    if first.identity.name == second.identity.name == "SG"
                    else "covalent",
                    source="topology",
                )
            )
    molecule = Chem.Mol(prepared.ligand)
    conformer = molecule.GetConformer()
    for i, ligand_index in prepared.ligand_atom_mapping.items():
        conformer.SetAtomPosition(ligand_index, tuple(map(float, positions_nm[i] * 10)))
    validate_ligand_stereochemistry(molecule)
    ligand_path = directory / "minimized_ligand.sdf"
    with Chem.SDWriter(str(ligand_path)) as writer:
        writer.write(molecule)
    complex_path = directory / "minimized_complex.pdb"
    manifest = write_pdb_subset(
        structure, complex_path, list(range(len(structure.atoms)))
    )
    protein_path = directory / "minimized_protein.pdb"
    protein_indices = [
        i
        for i, a in enumerate(structure.atoms)
        if prepared.component_kinds[a.identity.residue_index] == "protein"
    ]
    # Bound cofactors belong in the complex artifact. A protein-only export
    # cannot silently cut a declared covalent protein–cofactor/metal bond.
    protein_export_structure = structure.model_copy(deep=True)
    protein_set = set(protein_indices)
    crossing = [
        (a, b)
        for a, b, _ in structure.bonds
        if (a in protein_set) != (b in protein_set)
    ]
    if crossing:
        # Include connected environment components in the receptor export to
        # preserve chemical connectivity; the manifest states exactly what it contains.
        selected = set(protein_indices)
        changed = True
        while changed:
            changed = False
            for a, b, _ in structure.bonds:
                if (a in selected) != (b in selected):
                    ri = structure.atoms[
                        b if a in selected else a
                    ].identity.residue_index
                    selected.update(
                        i
                        for i, atom in enumerate(structure.atoms)
                        if atom.identity.residue_index == ri
                    )
                    changed = True
        protein_indices = sorted(selected)
    write_pdb_subset(protein_export_structure, protein_path, protein_indices)
    paths = {
        "minimized_complex": complex_path,
        "minimized_protein": protein_path,
        "minimized_ligand": ligand_path,
        "structure_manifest": complex_path.with_suffix(".identity.json"),
    }
    for label, path in (("", complex_path), ("receptor_", protein_path)):
        output = read_pdb(path)
        links = detect_protein_links(output)
        states = plan_protein_states(
            output, disulfide_residues=links.disulfide_residue_indices()
        )
        state_path, link_path = (
            directory / f"{label}protein_states.json",
            directory / f"{label}protein_links.json",
        )
        validate_state_output(
            path, states, report_path=state_path, allow_external_bonds=True
        )
        links.source_sha256 = sha256_file(path)
        write_record(link_path, links)
        paths[f"{label}protein_states"], paths[f"{label}protein_links"] = (
            state_path,
            link_path,
        )
    write_record(
        directory / "output_mapping.json",
        {
            "schema_version": 1,
            "complex_sha256": sha256_file(complex_path),
            "ligand_sha256": sha256_file(ligand_path),
            "pdb_coordinate_precision_angstrom": 0.001,
            "sdf_coordinate_precision_angstrom": 0.0001,
            "prepared_to_pdb_serial": manifest.export_atoms,
            "input_atom_indices": prepared.input_atom_indices,
            "ligand_atom_mapping": prepared.ligand_atom_mapping,
            "receptor_included_connected_environment": bool(crossing),
        },
    )
    paths["output_mapping"] = directory / "output_mapping.json"
    return paths

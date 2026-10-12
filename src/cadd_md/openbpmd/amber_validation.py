"""Validate actual Amber solute topology and restore the supplied coordinate frame."""

from __future__ import annotations

from collections import defaultdict
from typing import Any

import numpy as np

from ..ligand_chemistry import COORDINATE_TOLERANCE_ANGSTROM, CHARGE_TOLERANCE_E
from ..protein_links import ProteinLinkRecord, validate_protein_links
from ..protein_states import ProteinStateRecord, _check_hydrogens, residue_key
from ..structure_contract import AtomIdentity, PdbAtom, PdbStructure


def validate_amber_solute(
    system: Any,
    *,
    protein: PdbStructure,
    ligand: Any,
    ligand_parameters: dict[str, Any],
    waters: PdbStructure | None,
    states: ProteinStateRecord,
    links: ProteinLinkRecord,
    restore_translation: bool,
) -> dict[str, Any]:
    """Check names, elements, bonds, state inventory, and every supplied coordinate."""
    from rdkit import Chem

    coordinates = np.asarray(system.coordinates, dtype=float)
    if (
        coordinates.shape != (len(system.atoms), 3)
        or not np.isfinite(coordinates).all()
    ):
        raise ValueError("Amber topology/restart has missing or non-finite coordinates")
    periodic_table = Chem.GetPeriodicTable()
    groups: dict[int, list[PdbAtom]] = defaultdict(list)
    for atom in protein.atoms:
        groups[atom.identity.residue_index].append(atom)
    expected: list[tuple[str, dict[str, tuple[int, np.ndarray]]]] = []
    for residue in protein.residues:
        expected.append(
            (
                residue.name,
                {
                    a.identity.name: (
                        periodic_table.GetAtomicNumber(a.identity.element),
                        np.asarray(a.xyz),
                    )
                    for a in groups[residue.index]
                },
            )
        )
    ligand_coordinates = ligand.GetConformer().GetPositions()
    expected.append(
        (
            ligand_parameters["residue_name"],
            {
                name: (
                    ligand.GetAtomWithIdx(index).GetAtomicNum(),
                    ligand_coordinates[index],
                )
                for name, index in ligand_parameters["mol2_atom_names"].items()
            },
        )
    )
    if waters is not None:
        for residue in waters.residues:
            expected.append(
                (
                    "WAT",
                    {
                        a.identity.name: (
                            periodic_table.GetAtomicNumber(a.identity.element),
                            np.asarray(a.xyz),
                        )
                        for a in waters.atoms
                        if a.identity.residue_index == residue.index
                    },
                )
            )
    if len(system.residues) < len(expected):
        raise ValueError("Amber preparation lost input residues")
    before, after = [], []
    protein_atom_count = 0
    for index, (name, atoms) in enumerate(expected):
        residue = system.residues[index]
        if residue.name != name:
            raise ValueError(
                f"Amber residue {index} is {residue.name}; expected {name}"
            )
        actual = {a.name: a for a in residue.atoms}
        if len(actual) != len(residue.atoms) or not set(atoms) <= set(actual):
            raise ValueError(f"Amber residue {index} lost or duplicated supplied atoms")
        if index < len(protein.residues):
            protein_atom_count += len(residue.atoms)
            if {a.name for a in residue.atoms if a.atomic_number != 1} != {
                name for name, (number, _) in atoms.items() if number != 1
            }:
                raise ValueError(
                    f"Amber preparation changed protein heavy atoms at residue {index}; repair missing heavy atoms upstream"
                )
        elif set(actual) != set(atoms):
            raise ValueError(
                f"Amber preparation changed ligand/water atom inventory at residue {index}"
            )
        for atom_name, (number, xyz) in atoms.items():
            atom = actual[atom_name]
            if atom.atomic_number != number:
                raise ValueError(f"Amber atom {atom.idx} has the wrong element")
            before.append(xyz)
            after.append(coordinates[atom.idx])
    before, after = np.asarray(before), np.asarray(after)
    translation = (after - before).mean(axis=0) if restore_translation else np.zeros(3)
    residuals = np.linalg.norm(after - translation - before, axis=1)
    if np.max(residuals) > COORDINATE_TOLERANCE_ANGSTROM:
        raise ValueError(
            f"Amber preparation moved supplied atoms beyond a common translation (maximum residual {np.max(residuals):.6f} angstrom)"
        )
    if restore_translation:
        system.coordinates = system.coordinates - translation
    protein_indices = {residue_key(r): r.index for r in protein.residues}
    for decision in states.residues:
        index = protein_indices[residue_key(decision.residue)]
        residue = system.residues[index]
        if residue.name != decision.state:
            raise ValueError(
                f"Amber changed protein state {residue_key(decision.residue)}"
            )
        _check_hydrogens(
            decision.state,
            {a.name for a in residue.atoms if a.atomic_number == 1},
            complete=True,
            key=residue_key(decision.residue),
            amber_names=True,
        )
    protein_topology = PdbStructure(
        atoms=[
            PdbAtom(
                identity=AtomIdentity(
                    index=a.idx,
                    residue_index=a.residue.idx,
                    name=a.name,
                    element=periodic_table.GetElementSymbol(a.atomic_number),
                ),
                serial=a.idx + 1,
                record="ATOM",
                xyz=tuple(system.coordinates[a.idx]),
            )
            for r in system.residues[: len(protein.residues)]
            for a in r.atoms
        ],
        residues=protein.residues,
        bonds=[
            (b.atom1.idx, b.atom2.idx, 1)
            for b in system.bonds
            if b.atom1.idx < protein_atom_count and b.atom2.idx < protein_atom_count
        ],
        source_sha256=protein.source_sha256,
        raw_atom_count=protein_atom_count,
        ter_count=0,
    )
    link_measurements = validate_protein_links(protein_topology, links)
    actual_sulfur = {
        frozenset((b.atom1.idx, b.atom2.idx))
        for b in system.bonds
        if b.atom1.name == b.atom2.name == "SG"
    }
    expected_sulfur = set()
    for link in links.links:
        pair = []
        for endpoint in (link.first, link.second):
            residue = system.residues[protein_indices[residue_key(endpoint.residue)]]
            pair.append(
                next(a.idx for a in residue.atoms if a.name == endpoint.atom_name)
            )
        expected_sulfur.add(frozenset(pair))
    if actual_sulfur != expected_sulfur:
        raise ValueError(
            "Amber disulfide graph differs from the recorded protein links"
        )
    ligand_residue = system.residues[len(protein.residues)]
    mapping = {
        a.idx: ligand_parameters["mol2_atom_names"][a.name]
        for a in ligand_residue.atoms
    }
    actual_bonds = set()
    for bond in system.bonds:
        first, second = bond.atom1.idx, bond.atom2.idx
        if (first in mapping) != (second in mapping):
            raise ValueError(
                "Amber introduced an unsupported covalent ligand-component link"
            )
        if first in mapping:
            actual_bonds.add(frozenset((mapping[first], mapping[second])))
    if actual_bonds != {
        frozenset((b.GetBeginAtomIdx(), b.GetEndAtomIdx())) for b in ligand.GetBonds()
    }:
        raise ValueError(
            "Final Amber ligand bond graph differs from authoritative chemistry"
        )
    from ..charge_normalization import validate_generated_amber_charges

    if "charge_normalization" in ligand_parameters:
        validate_generated_amber_charges(ligand_residue.atoms, ligand_parameters)
    ligand_charge = sum(a.charge for a in ligand_residue.atoms)
    if (
        abs(ligand_charge - sum(a.GetFormalCharge() for a in ligand.GetAtoms()))
        > CHARGE_TOLERANCE_E + 1e-6
    ):
        raise ValueError(
            "Final Amber ligand partial charge differs from authoritative charge"
        )
    return {
        "solute_residue_count": len(expected),
        "protein_atom_count": protein_atom_count,
        "retained_water_count": len(waters.residues) if waters is not None else 0,
        "removed_tleap_translation_angstrom": translation.tolist(),
        "maximum_coordinate_residual_angstrom": float(np.max(residuals)),
        "disulfide_bonds": link_measurements,
        "ligand_charge_e": float(ligand_charge),
        "ligand_atom_count": len(ligand_residue.atoms),
    }

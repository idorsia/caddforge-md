"""Prove Amber atom identity, parameter coverage, and physical-system integrity."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from cadd_md.ligand_chemistry import COORDINATE_TOLERANCE_ANGSTROM, CHARGE_TOLERANCE_E
from cadd_md.structure_contract import AtomIdentity, PdbAtom, PdbStructure
from .inputs import InputComplex


@dataclass
class PreparedComplex:
    """Immutable-in-use physical model and explicit identity correspondence."""

    system: Any
    topology: Any
    positions_nm: np.ndarray
    structure: PdbStructure
    input_atom_indices: list[int | None]
    input_residue_indices: list[int]
    component_kinds: dict[int, str]
    ligand_atom_mapping: dict[int, int]
    ligand: Any
    summary: dict[str, Any]


def coordinate_mapping(
    parm: Any, inputs: InputComplex, residue_indices: list[int]
) -> list[int | None]:
    """Map each supplied atom inside its known residue without guessing by order."""
    if len(parm.residues) != len(residue_indices):
        raise ValueError("Amber changed the component/residue inventory")
    result: list[int | None] = [None] * len(parm.atoms)
    for residue, source_index in zip(parm.residues, residue_indices):
        expected = [
            a
            for a in inputs.structure.atoms
            if a.identity.residue_index == source_index
        ]
        used = set()
        for atom in expected:
            candidates = [
                a.idx
                for a in residue.atoms
                if a.element_name == atom.identity.element
                and np.linalg.norm(parm.coordinates[a.idx] - atom.xyz)
                <= COORDINATE_TOLERANCE_ANGSTROM
            ]
            if len(candidates) != 1 or candidates[0] in used:
                raise ValueError(
                    f"Amber lost, moved, or ambiguously mapped atom {atom.identity.index} in residue {source_index}"
                )
            result[candidates[0]] = atom.identity.index
            used.add(candidates[0])
    return result


def validate_prepared(
    parm: Any,
    inputs: InputComplex,
    source_atoms: list[int | None],
    source_residues: list[int],
) -> tuple[PdbStructure, dict[int, int], dict[str, Any]]:
    """Reject altered chemistry, missing atoms, and incomplete implicit-solvent parameters."""
    xyz = np.asarray(parm.coordinates, dtype=float)
    if xyz.shape != (len(parm.atoms), 3) or not np.isfinite(xyz).all():
        raise ValueError("Amber coordinates are missing or nonfinite")
    if len(source_atoms) != len(parm.atoms) or len(source_residues) != len(
        parm.residues
    ):
        raise ValueError("Amber mapping dimensions do not match the topology")
    if sorted(source_residues) != list(range(len(inputs.structure.residues))):
        raise ValueError("Amber mapping must preserve every input residue exactly once")
    supplied = [i for i in source_atoms if i is not None]
    if sorted(supplied) != list(range(len(inputs.structure.atoms))):
        raise ValueError("Amber mapping must preserve every input atom exactly once")
    if any(
        not np.isfinite([a.mass, a.charge, a.solvent_radius, a.screen]).all()
        or a.mass <= 0
        or a.solvent_radius <= 0
        or a.screen <= 0
        for a in parm.atoms
    ):
        raise ValueError(
            "Amber requires finite charges, positive masses, and complete positive GB radii/screening"
        )
    if any(
        not np.isfinite([a.epsilon, a.rmin]).all() or a.epsilon < 0 or a.rmin < 0
        for a in parm.atoms
    ):
        raise ValueError("Invalid Amber Lennard-Jones parameters")
    if any(
        term.type is None
        for terms in (parm.bonds, parm.angles, parm.dihedrals)
        for term in terms
    ):
        raise ValueError("Amber has missing bonded parameters")
    total_charge = float(sum(a.charge for a in parm.atoms))
    if abs(total_charge - round(total_charge)) > CHARGE_TOLERANCE_E + 1e-6:
        raise ValueError(
            f"Amber total charge {total_charge} is not integral within tolerance"
        )
    residues, atoms, displacements = [], [], []
    for residue, source_index in zip(parm.residues, source_residues):
        original = inputs.structure.residues[source_index]
        residues.append(original.model_copy(update={"index": residue.idx}))
    for atom, source_index in zip(parm.atoms, source_atoms):
        ri = atom.residue.idx
        if source_index is None:
            if atom.atomic_number != 1:
                raise ValueError(
                    f"Amber added heavy atom {atom.idx}; repair missing heavy atoms upstream"
                )
            value = PdbAtom(
                identity=AtomIdentity(
                    index=atom.idx, residue_index=ri, name=atom.name, element="H"
                ),
                serial=atom.idx + 1,
                record="ATOM"
                if inputs.kinds[source_residues[ri]] == "protein"
                else "HETATM",
                xyz=tuple(xyz[atom.idx]),
            )
        else:
            original = inputs.structure.atoms[source_index]
            if (
                original.identity.residue_index != source_residues[ri]
                or original.identity.element != atom.element_name
            ):
                raise ValueError(
                    f"Amber mapping contradicts element/residue for atom {atom.idx}"
                )
            displacement = float(np.linalg.norm(xyz[atom.idx] - original.xyz))
            if displacement > COORDINATE_TOLERANCE_ANGSTROM:
                raise ValueError(
                    f"Amber moved supplied atom {source_index} by {displacement:.6f} Å"
                )
            displacements.append(displacement)
            # Restore supplied positions exactly after serialization rounding.
            xyz[atom.idx] = original.xyz
            value = original.model_copy(deep=True)
            value.identity.index, value.identity.residue_index = atom.idx, ri
            value.serial, value.xyz = atom.idx + 1, tuple(xyz[atom.idx])
        atoms.append(value)
    bonds = [(b.atom1.idx, b.atom2.idx, 1) for b in parm.bonds]
    edge_set = {frozenset((a, b)) for a, b, _ in bonds}
    inverse = {source: i for i, source in enumerate(source_atoms) if source is not None}
    for a, b, _ in inputs.structure.bonds:
        if frozenset((inverse[a], inverse[b])) not in edge_set:
            raise ValueError(f"Amber removed supplied connectivity {a}-{b}")
    for link in inputs.structure.cross_links:
        if frozenset(inverse[i] for i in link.atom_indices) not in edge_set:
            raise ValueError("Amber removed a declared cross-link")
    ligand_map = {}
    for source_residue, molecule in inputs.molecules.items():
        ri = source_residues.index(source_residue)
        actual = parm.residues[ri].atoms
        if len(actual) != molecule.GetNumAtoms():
            raise ValueError(
                f"Amber changed organic component atom inventory at residue {source_residue}"
            )
        mapping = {}
        coords = molecule.GetConformer().GetPositions()
        for atom in actual:
            candidates = [
                a.GetIdx()
                for a in molecule.GetAtoms()
                if atom.atomic_number == a.GetAtomicNum()
                and np.linalg.norm(xyz[atom.idx] - coords[a.GetIdx()])
                <= COORDINATE_TOLERANCE_ANGSTROM
            ]
            if len(candidates) != 1 or candidates[0] in mapping.values():
                raise ValueError(
                    f"Ambiguous organic component atom mapping at residue {source_residue}"
                )
            mapping[atom.idx] = candidates[0]
        expected = {
            frozenset((b.GetBeginAtomIdx(), b.GetEndAtomIdx()))
            for b in molecule.GetBonds()
        }
        observed = {
            frozenset((mapping[a], mapping[b]))
            for a, b, _ in bonds
            if a in mapping and b in mapping
        }
        if expected != observed:
            raise ValueError(
                f"Amber changed authoritative component connectivity at residue {source_residue}"
            )
        formal_charge = sum(a.GetFormalCharge() for a in molecule.GetAtoms())
        if (
            abs(sum(a.charge for a in actual) - formal_charge)
            > CHARGE_TOLERANCE_E + 1e-6
        ):
            raise ValueError(
                f"Amber component charge contradicts authoritative chemistry at residue {source_residue}"
            )
        if source_residue == inputs.ligand_residue_index:
            ligand_map = mapping
    for a, b, _ in bonds:
        if (a in ligand_map) != (b in ligand_map):
            raise ValueError(
                "Prepared topology contains an unsupported covalent target ligand"
            )
    # Stable input names can differ from Amber aliases; duplicates would destroy identity.
    for residue in residues:
        names = [
            a.identity.name for a in atoms if a.identity.residue_index == residue.index
        ]
        if len(names) != len(set(names)):
            raise ValueError(
                f"Prepared residue {residue.index} has ambiguous atom names"
            )
    parm.coordinates = xyz
    structure = PdbStructure(
        atoms=atoms,
        residues=residues,
        bonds=bonds,
        source_sha256=inputs.structure.source_sha256,
        raw_atom_count=len(atoms),
        ter_count=0,
    )
    return (
        structure,
        ligand_map,
        {
            "atom_count": len(atoms),
            "residue_count": len(residues),
            "total_charge_e": total_charge,
            "added_hydrogen_indices": [
                i for i, source in enumerate(source_atoms) if source is None
            ],
            "maximum_serialization_displacement_angstrom": max(
                displacements, default=0
            ),
            "supplied_atom_displacement_after_restoration_angstrom": 0.0,
        },
    )

"""Static residue-complete pocket selection and exact minimization mechanics."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from cadd_md.protein_states import residue_key
from .config import MinimizeConfig, RestraintStrength
from .validation import PreparedComplex

BACKBONE_NAMES = frozenset({"N", "CA", "C", "O", "OXT"})
HYDROGEN_ELEMENTS = frozenset({"H", "D", "T"})
STRENGTHS = {"weak": 100.0, "moderate": 1000.0, "very_strong": 10000.0}
POSITIONAL_RESTRAINT_GROUP = 2


def strength_value(value: RestraintStrength) -> float:
    """Resolve k for E=½kΔr², in kJ mol⁻¹ nm⁻²."""
    return STRENGTHS[value] if isinstance(value, str) else float(value)


@dataclass(frozen=True)
class RegionSelection:
    """Atom memberships are fixed at the initial prepared coordinates."""

    atom_regions: tuple[str, ...]
    mobility: tuple[str, ...]
    restraint_k: tuple[float, ...]
    pocket_residues: tuple[int, ...]
    shell_residues: tuple[int, ...]
    component_overrides: dict[int, dict[str, Any]]

    @property
    def fixed_indices(self) -> np.ndarray:
        return np.flatnonzero(np.asarray(self.mobility) == "fixed")

    @property
    def mobile_indices(self) -> np.ndarray:
        return np.flatnonzero(np.asarray(self.mobility) != "fixed")

    def record(self, prepared: PreparedComplex) -> dict[str, Any]:
        """Return portable memberships with original and prepared identities."""
        return {
            "schema_version": 1,
            "pocket_residue_indices": list(self.pocket_residues),
            "shell_residue_indices": list(self.shell_residues),
            "input_residue_indices": prepared.input_residue_indices,
            "component_overrides": self.component_overrides,
            "atoms": [
                {
                    "index": i,
                    "input_atom_index": prepared.input_atom_indices[i],
                    "residue": prepared.structure.residues[
                        atom.identity.residue_index
                    ].model_dump(),
                    "atom_name": atom.identity.name,
                    "element": atom.identity.element,
                    "region": self.atom_regions[i],
                    "mobility": self.mobility[i],
                    "restraint_k_kj_mol_nm2": self.restraint_k[i],
                }
                for i, atom in enumerate(prepared.structure.atoms)
            ],
        }


def _nearby(
    coordinates: np.ndarray, candidates: list[int], references: list[int], radius: float
) -> set[int]:
    # Bound working memory independently of protein size.
    reference = coordinates[references]
    found = set()
    for start in range(0, len(candidates), 256):
        chunk = candidates[start : start + 256]
        near = np.zeros(len(chunk), dtype=bool)
        for other in range(0, len(reference), 256):
            delta = (
                coordinates[chunk, None, :] - reference[None, other : other + 256, :]
            )
            near |= np.any(
                np.sum(delta * delta, axis=2) <= radius * radius + 1e-12, axis=1
            )
        found.update(i for i, selected in zip(chunk, near) if selected)
    return found


def select_regions(
    prepared: PreparedComplex, config: MinimizeConfig
) -> RegionSelection:
    """Expand distance selections to whole residues, then assign all atoms."""
    atoms, residues = prepared.structure.atoms, prepared.structure.residues
    heavy = [
        i
        for i, atom in enumerate(atoms)
        if atom.identity.element not in HYDROGEN_ELEMENTS
    ]
    protein = [
        i
        for i in heavy
        if prepared.component_kinds[atoms[i].identity.residue_index] == "protein"
    ]
    ligand = [
        i
        for i in heavy
        if prepared.component_kinds[atoms[i].identity.residue_index] == "ligand"
    ]
    xyz = np.asarray(prepared.positions_nm) * 10
    if not ligand or not protein:
        raise ValueError("Pocket selection requires protein and ligand heavy atoms")
    if config.pocket_residues is None:
        pocket = {
            atoms[i].identity.residue_index
            for i in _nearby(xyz, protein, ligand, config.pocket_radius_angstrom)
        }
    else:
        pocket = set()
        for key in config.pocket_residues:
            matches = [
                r.index
                for r in residues
                if residue_key(r) == key
                and prepared.component_kinds[r.index] == "protein"
            ]
            if len(matches) != 1:
                raise ValueError(f"Pocket residue {key!r} is unknown or ambiguous")
            pocket.add(matches[0])
    if not pocket:
        raise ValueError(
            "Pocket selection is empty; inspect the bound pose or supply pocket_residues"
        )
    pocket_heavy = [i for i in protein if atoms[i].identity.residue_index in pocket]
    outer = [i for i in protein if atoms[i].identity.residue_index not in pocket]
    shell = {
        atoms[i].identity.residue_index
        for i in _nearby(xyz, outer, pocket_heavy, config.shell_radius_angstrom)
    }
    regions = []
    for atom in atoms:
        ri = atom.identity.residue_index
        kind = prepared.component_kinds[ri]
        if kind == "ligand":
            region = "ligand"
        elif kind != "protein":
            region = "environment"
        elif ri in pocket:
            region = (
                "pocket_backbone"
                if atom.identity.name in BACKBONE_NAMES
                or residues[ri].name in {"ACE", "NME"}
                else "pocket_sidechain"
            )
        else:
            region = "shell" if ri in shell else "distant"
        regions.append(region)
    neighbors: dict[int, set[int]] = {i: set() for i in range(len(atoms))}
    for a, b, _ in prepared.structure.bonds:
        neighbors[a].add(b)
        neighbors[b].add(a)
    for i, atom in enumerate(atoms):
        if atom.identity.element in HYDROGEN_ELEMENTS:
            parents = [
                j
                for j in neighbors[i]
                if atoms[j].identity.element not in HYDROGEN_ELEMENTS
            ]
            if (
                len(parents) != 1
                or atoms[parents[0]].identity.residue_index
                != atom.identity.residue_index
            ):
                raise ValueError(
                    f"Hydrogen {i} requires one bonded parent in its own residue"
                )
            regions[i] = regions[parents[0]]
    policy = {
        "ligand": "free",
        "pocket_sidechain": "fixed",
        "pocket_backbone": "fixed",
        "shell": "fixed",
        "distant": "fixed",
        "environment": "fixed",
    }
    if config.mode != "ligand_only":
        policy["pocket_sidechain"] = "free"
    if config.mode in {"sidechains_free_backbone_restrained", "pocket_restrained"}:
        policy["pocket_backbone"] = "restrained"
    elif config.mode == "pocket_free_shell_restrained":
        policy["pocket_backbone"] = "free"
    if config.mode in {"pocket_restrained", "pocket_free_shell_restrained"}:
        policy["shell"] = "restrained"
    overrides = {}
    for input_residue, spec in config.component_mobility.items():
        if input_residue not in prepared.input_residue_indices:
            raise ValueError(
                f"Component override has unknown input residue {input_residue}"
            )
        ri = prepared.input_residue_indices.index(input_residue)
        if prepared.component_kinds[ri] in {"protein", "ligand"}:
            raise ValueError(
                "Component overrides cannot change protein or target-ligand mode behavior"
            )
        overrides[ri] = spec.model_dump()
    mobility, strengths = [], []
    for i, region in enumerate(regions):
        ri = atoms[i].identity.residue_index
        movement = overrides[ri]["mobility"] if ri in overrides else policy[region]
        k = 0.0
        if movement == "restrained":
            strength = (
                overrides[ri]["restraint_strength"]
                if ri in overrides
                else config.backbone_restraint_strength
                if region == "pocket_backbone"
                else config.shell_restraint_strength
            )
            if (
                config.restrain_hydrogens
                or atoms[i].identity.element not in HYDROGEN_ELEMENTS
            ):
                k = strength_value(strength)
        mobility.append(movement)
        strengths.append(k)
    return RegionSelection(
        tuple(regions),
        tuple(mobility),
        tuple(strengths),
        tuple(sorted(pocket)),
        tuple(sorted(shell)),
        overrides,
    )


def build_minimization_system(
    prepared: PreparedComplex, regions: RegionSelection, config: MinimizeConfig
) -> Any:
    """Clone the physical system, freeze fixed atoms, and add positional restraints."""
    import openmm
    from openmm import unit

    system = openmm.XmlSerializer.deserialize(
        openmm.XmlSerializer.serialize(prepared.system)
    )
    if system.getNumParticles() != len(regions.mobility):
        raise ValueError("Region membership does not cover the physical system")
    if any(
        force.getForceGroup() == POSITIONAL_RESTRAINT_GROUP
        for force in system.getForces()
    ):
        raise ValueError("Physical force already uses the positional restraint group")
    fixed = set(map(int, regions.fixed_indices))
    for i in fixed:
        system.setParticleMass(i, 0)
    for i in range(system.getNumConstraints()):
        a, b, _ = system.getConstraintParameters(i)
        if a in fixed or b in fixed:
            raise ValueError(
                "A supplied constraint involves a fixed atom; constraints cannot alter fixed geometry"
            )
    restraints = openmm.CustomExternalForce("0.5*k*((x-x0)^2+(y-y0)^2+(z-z0)^2)")
    restraints.setName("Minimize positional restraints")
    restraints.setForceGroup(POSITIONAL_RESTRAINT_GROUP)
    for name in ("k", "x0", "y0", "z0"):
        restraints.addPerParticleParameter(name)
    for i, k in enumerate(regions.restraint_k):
        if k:
            restraints.addParticle(i, [k, *map(float, prepared.positions_nm[i])])
    system.addForce(restraints)
    if config.constraints == "mobile_hbonds":
        existing = {
            frozenset(system.getConstraintParameters(i)[:2])
            for i in range(system.getNumConstraints())
        }
        hydrogen = {
            i
            for i, atom in enumerate(prepared.structure.atoms)
            if atom.identity.element in HYDROGEN_ELEMENTS
        }
        topology_edges = {frozenset((a, b)) for a, b, _ in prepared.structure.bonds}
        targets = {
            edge for edge in topology_edges if edge & hydrogen and not edge & fixed
        }
        for force in system.getForces():
            if isinstance(force, openmm.HarmonicBondForce):
                for i in range(force.getNumBonds()):
                    a, b, distance, _ = force.getBondParameters(i)
                    edge = frozenset((a, b))
                    if edge in targets and edge not in existing:
                        if distance.value_in_unit(unit.nanometer) <= 0:
                            raise ValueError(
                                "Constraint equilibrium distance must be positive"
                            )
                        system.addConstraint(a, b, distance)
                        existing.add(edge)
        if not targets <= existing:
            raise ValueError(
                "Mobile H-bond constraints require an equilibrium bond length for every selected bond"
            )
    return system

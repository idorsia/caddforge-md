"""Independent convergence, displacement, and topology-aware geometry checks."""

from __future__ import annotations

from typing import Any

import numpy as np

from .config import MinimizeConfig
from .regions import HYDROGEN_ELEMENTS, RegionSelection
from .validation import PreparedComplex


def force_statistics(
    forces: np.ndarray, indices: np.ndarray
) -> dict[str, float | int | None]:
    """Report RMS Cartesian components and maximum per-atom force magnitude."""
    if not len(indices):
        return {"rms_kj_mol_nm": None, "max_kj_mol_nm": None, "max_atom_index": None}
    subset = forces[indices]
    lengths = np.linalg.norm(subset, axis=1)
    return {
        "rms_kj_mol_nm": float(np.sqrt(np.mean(subset * subset))),
        "max_kj_mol_nm": float(lengths.max()),
        "max_atom_index": int(indices[lengths.argmax()]),
    }


def constrained_force_rms(
    system: Any, positions: np.ndarray, forces: np.ndarray, mobile: np.ndarray
) -> tuple[float, float]:
    """Project mobile Cartesian forces onto the constraint tangent space.

    Minimize ||J.T*lambda-F|| using a sparse least-squares solve, including
    redundant constraints without inverting J*J.T. RMS uses 3*Nmobile Cartesian
    components; fixed atoms never dilute the convergence criterion.
    """
    from openmm import unit

    if not len(mobile):
        raise ValueError("Convergence requires at least one mobile atom")
    force = forces[mobile].reshape(-1).copy()
    maximum_error = 0.0
    if system.getNumConstraints():
        from scipy.sparse import coo_matrix
        from scipy.sparse.linalg import lsmr

        mapping = {int(i): j for j, i in enumerate(mobile)}
        rows, columns, data = [], [], []
        for row in range(system.getNumConstraints()):
            a, b, target = system.getConstraintParameters(row)
            target = target.value_in_unit(unit.nanometer)
            delta = positions[a] - positions[b]
            distance = float(np.linalg.norm(delta))
            if distance <= 0 or target <= 0:
                raise ValueError("Degenerate distance constraint geometry")
            maximum_error = max(maximum_error, abs(distance - target) / target)
            for atom, sign in ((a, 1.0), (b, -1.0)):
                if atom in mapping:
                    for axis in range(3):
                        rows.append(row)
                        columns.append(3 * mapping[atom] + axis)
                        data.append(sign * delta[axis] / distance)
        jacobian = coo_matrix(
            (data, (rows, columns)), shape=(system.getNumConstraints(), len(force))
        ).tocsr()
        solution = lsmr(
            jacobian.T,
            force,
            atol=1e-12,
            btol=1e-12,
            maxiter=max(100, 4 * system.getNumConstraints()),
        )
        if solution[1] not in {0, 1, 2, 4, 5}:
            raise RuntimeError("Constraint-force projection did not converge")
        force -= jacobian.T @ solution[0]
    if not np.isfinite(force).all():
        raise ValueError("Nonfinite projected force")
    return float(np.sqrt(np.mean(force * force))), maximum_error


def displacement_metrics(
    prepared: PreparedComplex, regions: RegionSelection, final_nm: np.ndarray
) -> dict[str, Any]:
    """Measure motion in the input frame without atom fitting or alignment."""
    displacement = np.linalg.norm((final_nm - prepared.positions_nm) * 10, axis=1)
    heavy = np.array(
        [a.identity.element not in HYDROGEN_ELEMENTS for a in prepared.structure.atoms]
    )
    region = np.asarray(regions.atom_regions)
    masks = {
        "ligand": region == "ligand",
        "pocket": np.isin(region, ["pocket_backbone", "pocket_sidechain"]),
        "pocket_backbone": region == "pocket_backbone",
        "shell": region == "shell",
        "receptor": np.isin(
            region, ["pocket_backbone", "pocket_sidechain", "shell", "distant"]
        ),
        "environment": region == "environment",
        "overall": np.ones(len(region), dtype=bool),
    }
    for ri, kind in prepared.component_kinds.items():
        if kind != "protein":
            masks[f"component_{prepared.input_residue_indices[ri]}"] = np.array(
                [atom.identity.residue_index == ri for atom in prepared.structure.atoms]
            )
    result = {}
    for label, mask in masks.items():
        indices = np.flatnonzero(mask)
        heavy_indices = np.flatnonzero(mask & heavy)
        maximum = (
            int(indices[np.argmax(displacement[indices])]) if len(indices) else None
        )
        result[label] = {
            "heavy_atom_rmsd_angstrom": float(
                np.sqrt(np.mean(displacement[heavy_indices] ** 2))
            )
            if len(heavy_indices)
            else None,
            "maximum_displacement_angstrom": float(displacement[maximum])
            if maximum is not None
            else None,
            "maximum_atom_index": maximum,
            "heavy_atom_count": len(heavy_indices),
            "atom_count": len(indices),
        }
    return result


def geometry_diagnostics(
    prepared: PreparedComplex, config: MinimizeConfig, positions_nm: np.ndarray
) -> dict[str, Any]:
    """Separate ordinary contacts, 1–4 contacts, and declared metal coordination."""
    from rdkit import Chem
    from scipy.spatial import cKDTree

    atoms = prepared.structure.atoms
    xyz = positions_nm * 10
    table = Chem.GetPeriodicTable()
    indices = [
        i for i, a in enumerate(atoms) if a.identity.element not in HYDROGEN_ELEMENTS
    ]
    radii = {
        i: table.GetRvdw(table.GetAtomicNumber(atoms[i].identity.element))
        for i in indices
    }
    neighbors = {i: set() for i in range(len(atoms))}
    for a, b, _ in prepared.structure.bonds:
        neighbors[a].add(b)
        neighbors[b].add(a)
    source_map = {
        source: i
        for i, source in enumerate(prepared.input_atom_indices)
        if source is not None
    }
    coordination = {}
    for site in config.metal_sites:
        a = source_map[site.atom_index]
        for source in site.coordinating_atom_indices:
            b = source_map[source]
            coordination[frozenset((a, b))] = {
                "atom_indices": [a, b],
                "distance_angstrom": float(np.linalg.norm(xyz[a] - xyz[b])),
                "initial_distance_angstrom": float(
                    np.linalg.norm(
                        (prepared.positions_nm[a] - prepared.positions_nm[b]) * 10
                    )
                ),
            }
    excluded, one_four = set(), set()
    for start in indices:
        visited = {start}
        frontier = {start}
        for depth in range(1, 4):
            frontier = {j for i in frontier for j in neighbors[i]} - visited
            visited |= frontier
            target = excluded if depth < 3 else one_four
            target.update(frozenset((start, j)) for j in frontier)
    cutoff = 2 * max(radii.values(), default=0)
    clashes, special = [], []
    closest = None
    if indices:
        pairs = sorted(cKDTree(xyz[indices]).query_pairs(cutoff))
        for first, second in pairs:
            a, b = indices[first], indices[second]
            pair = frozenset((a, b))
            if pair in excluded or pair in coordination:
                continue
            distance = float(np.linalg.norm(xyz[a] - xyz[b]))
            overlap = radii[a] + radii[b] - distance
            record = {
                "atom_indices": [a, b],
                "distance_angstrom": distance,
                "vdw_overlap_angstrom": overlap,
            }
            if closest is None or distance < closest["distance_angstrom"]:
                closest = record
            if overlap > config.quality_thresholds.allowed_vdw_overlap_angstrom:
                (special if pair in one_four else clashes).append(record)
    for record in coordination.values():
        record["distance_change_angstrom"] = (
            record["distance_angstrom"] - record["initial_distance_angstrom"]
        )
    return {
        "nonbonded_clash_count": len(clashes),
        "one_four_overlap_count": len(special),
        "worst_nonbonded_clashes": sorted(
            clashes, key=lambda x: -x["vdw_overlap_angstrom"]
        )[:50],
        "worst_one_four_overlaps": sorted(
            special, key=lambda x: -x["vdw_overlap_angstrom"]
        )[:50],
        "closest_nonbonded_contact": closest,
        "metal_coordination": list(coordination.values()),
    }


def quality_flags(
    diagnostics: dict[str, Any], config: MinimizeConfig, atom_count: int
) -> list[dict[str, Any]]:
    """Return explicit, configurable review triggers without discarding results."""
    flags = []
    thresholds = config.quality_thresholds

    def add(code: str, observed: Any, limit: Any = None) -> None:
        flags.append({"code": code, "observed": observed, "threshold": limit})

    if diagnostics["convergence"]["status"] != "verified_converged":
        add("convergence_unverified", diagnostics["convergence"]["status"])
    for group, metric, limit, code in (
        (
            "ligand",
            "heavy_atom_rmsd_angstrom",
            thresholds.ligand_rmsd_angstrom,
            "large_ligand_rmsd",
        ),
        (
            "ligand",
            "maximum_displacement_angstrom",
            thresholds.ligand_max_displacement_angstrom,
            "large_ligand_displacement",
        ),
        (
            "pocket_backbone",
            "heavy_atom_rmsd_angstrom",
            thresholds.pocket_backbone_rmsd_angstrom,
            "large_backbone_rmsd",
        ),
        (
            "receptor",
            "maximum_displacement_angstrom",
            thresholds.receptor_max_displacement_angstrom,
            "large_receptor_displacement",
        ),
    ):
        value = diagnostics["displacement"][group][metric]
        if value is not None and value > limit:
            add(code, value, limit)
    for phase in ("initial", "final"):
        sample = diagnostics[phase]
        energy = abs(sample["energy_kj_mol"]["physical"]) / atom_count
        maximum_force = sample["physical_forces"]["all"]["max_kj_mol_nm"]
        if energy > thresholds.absolute_energy_per_atom_kj_mol:
            add(
                f"extreme_{phase}_energy_per_atom",
                energy,
                thresholds.absolute_energy_per_atom_kj_mol,
            )
        if maximum_force > thresholds.maximum_force_kj_mol_nm:
            add(
                f"extreme_{phase}_force",
                maximum_force,
                thresholds.maximum_force_kj_mol_nm,
            )
    if diagnostics["final"]["geometry"]["nonbonded_clash_count"]:
        add(
            "residual_nonbonded_clashes",
            diagnostics["final"]["geometry"]["nonbonded_clash_count"],
            0,
        )
    if diagnostics["final"]["geometry"]["one_four_overlap_count"]:
        add(
            "residual_one_four_overlaps",
            diagnostics["final"]["geometry"]["one_four_overlap_count"],
            0,
        )
    changes = [
        abs(x["distance_change_angstrom"])
        for x in diagnostics["final"]["geometry"]["metal_coordination"]
    ]
    if changes and max(changes) > thresholds.coordination_distance_change_angstrom:
        add(
            "metal_coordination_changed",
            max(changes),
            thresholds.coordination_distance_change_angstrom,
        )
    initial = diagnostics["initial"]["energy_kj_mol"]["objective"]
    delta = diagnostics["final"]["energy_kj_mol"]["objective"] - initial
    tolerance = max(
        thresholds.objective_increase_absolute_kj_mol,
        thresholds.objective_increase_relative * abs(initial),
    )
    if delta > tolerance:
        add("objective_increased", delta, tolerance)
    return flags

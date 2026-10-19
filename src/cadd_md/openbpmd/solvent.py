"""Salt placement restricted to fresh bulk solvent, with pocket water protected."""

from __future__ import annotations

from copy import copy
from typing import Any

import numpy as np

from ..ligand_chemistry import CHARGE_TOLERANCE_E

AVOGADRO = 6.02214076e23
ION_PLACEMENT_SEED = 2026


def add_bulk_ions(
    system: Any,
    *,
    first_bulk_residue: int,
    sodium: Any,
    chloride: Any,
    ionic_strength_molar: float,
    pocket_center_angstrom: np.ndarray | None = None,
    pocket_radius_angstrom: float | None = None,
    water_atom_numbers: tuple[int, ...] = (1, 1, 8),
    placement_seed: int = ION_PLACEMENT_SEED,
) -> tuple[Any, dict[str, Any]]:
    """Replace only newly solvated waters using native Amber ion parameters.

    NaCl pairs are round-half-up(c*N_A*V); neutralizing ions are additional.
    Retained coordinates stay fixed. Fresh waters inside a certified sampling
    sphere are removed so solvation cannot refill its deliberately empty sites.
    """
    box = np.asarray(system.box, dtype=float)
    if (
        box.shape != (6,)
        or not np.isfinite(box).all()
        or np.any(box[:3] <= 0)
        or not np.allclose(box[3:], 90)
    ):
        raise ValueError(
            "Fresh Amber solvation did not produce the supported finite orthogonal box"
        )
    if first_bulk_residue < 1 or first_bulk_residue > len(system.residues):
        raise ValueError(
            "Invalid solute/pocket boundary in the freshly solvated system"
        )
    if not np.isfinite(ionic_strength_molar) or ionic_strength_molar < 0:
        raise ValueError("Ionic strength must be finite and non-negative")
    coordinates = np.asarray(system.coordinates, dtype=float)
    if (
        coordinates.shape != (len(system.atoms), 3)
        or not np.isfinite(coordinates).all()
    ):
        raise ValueError("Fresh Amber positions are invalid")
    total_charge = float(sum(atom.charge for atom in system.atoms))
    integral_charge = int(round(total_charge))
    if abs(total_charge - integral_charge) > CHARGE_TOLERANCE_E + 1e-6:
        raise ValueError(
            f"Prepared solute charge {total_charge:.6f} is not close to an integer"
        )
    volume_liters = float(np.prod(box[:3])) * 1e-27
    pairs = int(np.floor(ionic_strength_molar * AVOGADRO * volume_liters + 0.5))
    sodium_count = pairs + max(-integral_charge, 0)
    chloride_count = pairs + max(integral_charge, 0)
    required = sodium_count + chloride_count
    protected_indices = [
        a.idx for r in system.residues[:first_bulk_residue] for a in r.atoms
    ]
    protected_coordinates = coordinates[protected_indices].copy()

    def minimum_image(vectors: np.ndarray) -> np.ndarray:
        return vectors - box[:3] * np.floor(vectors / box[:3] + 0.5)

    removed_for_pocket = []
    candidates = []
    for residue in system.residues[first_bulk_residue:]:
        if residue.name not in {"WAT", "HOH"} or sorted(
            a.atomic_number for a in residue.atoms
        ) != list(water_atom_numbers):
            raise ValueError("Fresh bulk solvent contains an unexpected component")
        oxygen = next(a for a in residue.atoms if a.atomic_number == 8)
        xyz = coordinates[oxygen.idx]
        if pocket_center_angstrom is not None:
            if pocket_radius_angstrom is None or pocket_radius_angstrom <= 0:
                raise ValueError("Pocket exclusion requires a positive sphere radius")
            distance = np.linalg.norm(
                minimum_image(xyz - np.asarray(pocket_center_angstrom))
            )
            if distance <= pocket_radius_angstrom:
                removed_for_pocket.append(residue.idx)
                continue
        candidates.append((residue.idx, xyz.copy()))
    order = np.random.default_rng(placement_seed).permutation(len(candidates))
    chosen: list[tuple[int, np.ndarray]] = []
    for candidate_index in order:
        if len(chosen) == required:
            break
        residue_index, xyz = candidates[candidate_index]
        if np.any(
            np.linalg.norm(minimum_image(protected_coordinates - xyz), axis=1) < 2.5
        ):
            continue
        if any(
            np.linalg.norm(minimum_image(existing - xyz)) < 5.0
            for _, existing in chosen
        ):
            continue
        chosen.append((residue_index, xyz))
    if len(chosen) != required:
        raise ValueError(
            f"Insufficient fresh bulk water for {required} ions at the configured separation; increase padding or lower salt concentration"
        )
    removed = set(removed_for_pocket) | {index for index, _ in chosen}
    if removed:
        system.strip([atom.residue.idx in removed for atom in system.atoms])
    for index, (_, xyz) in enumerate(chosen):
        # ParmEd's custom shallow-copy operation copies its topology and retains
        # Amber bookkeeping that Python deepcopy omits.
        ion = copy(sodium if index < sodium_count else chloride)
        if (
            len(ion.atoms) != 1
            or abs(ion.atoms[0].charge - (1 if index < sodium_count else -1)) > 1e-6
        ):
            raise ValueError(
                "Amber ion template has an unexpected atom count or charge"
            )
        ion.coordinates = np.array([xyz])
        system += ion
    system.box = box.copy()
    if not np.allclose(
        system.coordinates[: len(protected_indices)], protected_coordinates, atol=1e-7
    ):
        raise ValueError("Ion placement changed protected solute or pocket coordinates")
    final_charge = float(sum(atom.charge for atom in system.atoms))
    if abs(final_charge) > CHARGE_TOLERANCE_E + 1e-6:
        raise ValueError(
            f"Final ion inventory did not neutralize the system: charge {final_charge:.6f}"
        )
    return system, {
        "convention": "NaCl pairs round-half-up(c*N_A*V), plus separate neutralizing ions",
        "requested_ionic_strength_molar": ionic_strength_molar,
        "realized_salt_pair_molar": pairs / (AVOGADRO * volume_liters),
        "total_ionic_strength_molar": (sodium_count + chloride_count)
        / (2 * AVOGADRO * volume_liters),
        "volume_angstrom3": volume_liters * 1e27,
        "salt_pairs": pairs,
        "sodium_count": sodium_count,
        "chloride_count": chloride_count,
        "neutralizing_sodium_count": max(-integral_charge, 0),
        "neutralizing_chloride_count": max(integral_charge, 0),
        "initial_charge_e": total_charge,
        "final_charge_e": final_charge,
        "placement_seed": ION_PLACEMENT_SEED,
        "minimum_ion_solute_distance_angstrom": 2.5,
        "minimum_ion_ion_distance_angstrom": 5.0,
        "replaced_bulk_residue_indices": [index for index, _ in chosen],
        "removed_fresh_pocket_water_indices": removed_for_pocket,
        "protected_atom_count": len(protected_indices),
    }

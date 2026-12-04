"""Superposition and RMSD primitives for joint complex clustering."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

#: Chemically or crystallographically equivalent side-chain atom pairs. Leu and
#: Val methyls are not strictly equivalent but are routinely ambiguous in models.
FLIP_EQUIVALENT: dict[str, tuple[tuple[str, str], ...]] = {
    "ASP": (("OD1", "OD2"),),
    "GLU": (("OE1", "OE2"),),
    "PHE": (("CD1", "CD2"), ("CE1", "CE2")),
    "TYR": (("CD1", "CD2"), ("CE1", "CE2")),
    "ARG": (("NH1", "NH2"),),
    "LEU": (("CD1", "CD2"),),
    "VAL": (("CG1", "CG2"),),
}


@dataclass(frozen=True)
class Fit:
    """Rigid transform mapping mobile coordinates onto a target."""

    rotation: np.ndarray
    translation: np.ndarray
    core_atoms: int

    def apply(self, coordinates: np.ndarray) -> np.ndarray:
        """Transform an ``(n, 3)`` array."""
        return coordinates @ self.rotation.T + self.translation


def kabsch(mobile: np.ndarray, target: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Least-squares rotation and translation mapping ``mobile`` onto ``target``."""
    mobile_center = mobile.mean(axis=0)
    target_center = target.mean(axis=0)
    covariance = (mobile - mobile_center).T @ (target - target_center)
    u, _, vt = np.linalg.svd(covariance)
    sign = np.sign(np.linalg.det(vt.T @ u.T)) or 1.0
    correction = np.diag([1.0, 1.0, sign])
    rotation = vt.T @ correction @ u.T
    return rotation, target_center - mobile_center @ rotation.T


def fit_core(
    mobile: np.ndarray,
    target: np.ndarray,
    *,
    outlier_cutoff: float,
    max_iterations: int,
    min_core_fraction: float,
) -> Fit:
    """Kabsch fit with iterative rejection of atoms deviating more than the cutoff.

    The core never shrinks below ``min_core_fraction`` of the atoms (and never
    below three); when a rejection round would cross that floor the atoms with
    the smallest deviations are kept.
    """
    count = len(mobile)
    if count < 3:
        raise ValueError("Superposition needs at least three atom pairs")
    floor = max(3, int(np.ceil(min_core_fraction * count)))
    core = np.ones(count, dtype=bool)
    rotation, translation = kabsch(mobile, target)
    for _ in range(max_iterations):
        deviation = np.linalg.norm(mobile @ rotation.T + translation - target, axis=1)
        keep = deviation <= outlier_cutoff
        if keep.sum() < floor:
            keep = np.zeros(count, dtype=bool)
            keep[np.argsort(deviation, kind="stable")[:floor]] = True
        if np.array_equal(keep, core):
            break
        core = keep
        rotation, translation = kabsch(mobile[core], target[core])
    return Fit(rotation, translation, int(core.sum()))


def rmsd(first: np.ndarray, second: np.ndarray) -> float:
    """RMSD of corresponding rows, without fitting."""
    return float(np.sqrt(np.mean(np.sum((first - second) ** 2, axis=1))))


def symmetric_rmsd(mobile: np.ndarray, target: np.ndarray, automorphisms: np.ndarray) -> float:
    """Minimum RMSD over graph automorphisms, without fitting.

    Args:
        mobile: ``(n, 3)`` coordinates in reference atom order.
        target: ``(n, 3)`` coordinates in reference atom order.
        automorphisms: ``(m, n)``; row ``a`` compares ``mobile[a[k]]`` with ``target[k]``.
    """
    squared = np.sum((mobile[automorphisms] - target[None, :, :]) ** 2, axis=2)
    return float(np.sqrt(squared.mean(axis=1).min()))


@dataclass(frozen=True)
class SideChainLayout:
    """Fixed side-chain atom order for the pocket of one group.

    ``segment[k]`` is the pocket residue of atom ``k``; ``swap`` is the permutation
    that exchanges every flip-equivalent pair; ``swappable[r]`` marks residues with
    such pairs.
    """

    atoms: tuple[tuple[int, str], ...]
    segment: np.ndarray
    swap: np.ndarray
    swappable: np.ndarray
    residues: int


def side_chain_layout(residue_names: list[str], atom_names: list[list[str]]) -> SideChainLayout:
    """Layout from the reference residue names and their side-chain atom names."""
    atoms: list[tuple[int, str]] = []
    for residue, names in enumerate(atom_names):
        atoms.extend((residue, name) for name in sorted(names))
    position = {atom: index for index, atom in enumerate(atoms)}
    swap = np.arange(len(atoms))
    swappable = np.zeros(len(residue_names), dtype=bool)
    for residue, name in enumerate(residue_names):
        for first, second in FLIP_EQUIVALENT.get(name, ()):
            a, b = position.get((residue, first)), position.get((residue, second))
            if a is not None and b is not None:
                swap[a], swap[b] = b, a
                swappable[residue] = True
    return SideChainLayout(
        atoms=tuple(atoms),
        segment=np.array([residue for residue, _ in atoms], dtype=int),
        swap=swap,
        swappable=swappable,
        residues=len(residue_names),
    )


def side_chain_rmsd(
    mobile: np.ndarray, target: np.ndarray, layout: SideChainLayout
) -> tuple[float, float, int]:
    """Side-chain RMSD choosing the better flip state per residue.

    Missing atoms are ``NaN`` and are skipped. A residue is compared in its swapped
    state only when every atom of the residue is present in both structures.

    Returns:
        tuple: Pooled RMSD over all comparable atoms, the largest per-residue RMSD
        (both ``nan`` if no atom pair is comparable) and the atom count.
    """
    if not len(layout.atoms):
        return float("nan"), float("nan"), 0
    identity = np.sum((mobile - target) ** 2, axis=1)
    swapped = np.sum((mobile[layout.swap] - target) ** 2, axis=1)
    valid = ~np.isnan(identity)
    sums = np.bincount(layout.segment, weights=np.where(valid, identity, 0.0), minlength=layout.residues)
    counts = np.bincount(layout.segment, weights=valid.astype(float), minlength=layout.residues)
    totals = np.bincount(layout.segment, minlength=layout.residues)
    swapped_valid = ~np.isnan(swapped)
    swapped_sums = np.bincount(
        layout.segment, weights=np.where(swapped_valid, swapped, 0.0), minlength=layout.residues
    )
    complete = (counts == totals) & layout.swappable
    sums = np.where(complete, np.minimum(sums, swapped_sums), sums)
    atoms = int(counts.sum())
    if atoms == 0:
        return float("nan"), float("nan"), 0
    compared = counts > 0
    per_residue = np.sqrt(sums[compared] / counts[compared])
    return float(np.sqrt(sums.sum() / atoms)), float(per_residue.max()), atoms

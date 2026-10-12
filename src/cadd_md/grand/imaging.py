"""Bond-preserving imaging and validation for orthogonal GRAND trajectories."""

from __future__ import annotations

from collections.abc import Iterable, Sequence

import numpy as np


GEOMETRY_ATOL_NM = 2e-4


def box_lengths(box_nm: np.ndarray) -> np.ndarray:
    """Validate the orthogonal periodic cell used by GRAND sampling."""
    box = np.asarray(box_nm, dtype=float)
    if box.shape != (3, 3) or not np.isfinite(box).all():
        raise ValueError("Pocket membership requires the matching finite periodic box")
    lengths = np.diag(box)
    if np.any(lengths <= 0) or not np.allclose(box, np.diag(lengths), atol=1e-6, rtol=0):
        raise ValueError(
            "Pocket membership requires the orthogonal cell supported by GRAND sampling"
        )
    return lengths


def minimum_image(vectors: np.ndarray, lengths: np.ndarray) -> np.ndarray:
    """Return displacements in the half-open minimum-image cell."""
    return vectors - lengths * np.floor(vectors / lengths + 0.5)


class BondedImager:
    """Precompute connected components, including links across residue/chain IDs.

    Images are chosen using the nearest heavy atom to the supplied center, with
    atom index breaking ties. A component containing ``anchor_index`` instead
    keeps that atom's original position (used for the ligand).
    """

    def __init__(
        self,
        indices: Iterable[int],
        bonds: Iterable[tuple[int, int]],
        heavy_indices: Iterable[int],
    ) -> None:
        indices = set(indices)
        self.adjacency: dict[int, list[int]] = {i: [] for i in sorted(indices)}
        pairs = []
        for a, b in bonds:
            if a in indices and b in indices:
                self.adjacency[a].append(b)
                self.adjacency[b].append(a)
                pairs.append((a, b))
        self.pairs = np.asarray(pairs, dtype=int).reshape(-1, 2)
        self.heavy = set(heavy_indices)
        remaining = set(indices)
        self.components: list[list[int]] = []
        for seed in self.adjacency:
            if seed not in remaining:
                continue
            remaining.remove(seed)
            component, pending = [seed], [seed]
            while pending:
                for neighbor in self.adjacency[pending.pop()]:
                    if neighbor in remaining:
                        remaining.remove(neighbor)
                        component.append(neighbor)
                        pending.append(neighbor)
            self.components.append(sorted(component))

    def image(
        self,
        coordinates_nm: np.ndarray,
        lengths: np.ndarray,
        center_nm: np.ndarray,
        *,
        anchor_index: int | None = None,
    ) -> np.ndarray:
        raw = np.asarray(coordinates_nm, dtype=float)
        if raw.ndim != 2 or raw.shape[1] != 3 or not np.isfinite(raw).all():
            raise ValueError("Imaging requires finite atom coordinates")
        result = raw.copy()
        for component in self.components:
            if anchor_index is not None and anchor_index in component:
                anchor = anchor_index
                result[anchor] = raw[anchor]
            else:
                candidates = [i for i in component if i in self.heavy] or component
                distances = np.linalg.norm(
                    minimum_image(raw[candidates] - center_nm, lengths), axis=1
                )
                anchor = candidates[int(np.argmin(distances))]
                result[anchor] = center_nm + minimum_image(raw[anchor] - center_nm, lengths)
            visited, pending = {anchor}, [anchor]
            while pending:
                index = pending.pop()
                for neighbor in self.adjacency[index]:
                    if neighbor not in visited:
                        result[neighbor] = result[index] + minimum_image(
                            raw[neighbor] - raw[index], lengths
                        )
                        visited.add(neighbor)
                        pending.append(neighbor)
        if len(self.pairs):
            a, b = self.pairs.T
            residual = result[b] - result[a] - minimum_image(raw[b] - raw[a], lengths)
            if not np.allclose(residual, 0, atol=GEOMETRY_ATOL_NM, rtol=0):
                bond = self.pairs[int(np.argmax(np.max(np.abs(residual), axis=1)))]
                raise ValueError(
                    "Bonded component has inconsistent periodic images "
                    f"at bond {tuple(map(int, bond))}"
                )
        return result


def representative_rotation(
    raw: np.ndarray,
    view: np.ndarray,
    lengths: np.ndarray,
    pairs: Sequence[tuple[int, int]],
    *,
    labels: Sequence[str],
    context: str = "",
) -> np.ndarray:
    """Fit a proper rotation and reject geometry changes, without hiding outliers."""
    if raw.shape != view.shape or not np.isfinite(raw).all() or not np.isfinite(view).all():
        raise ValueError(f"Raw and representative coordinates do not match: {context}")
    same = np.allclose(raw, view, atol=GEOMETRY_ATOL_NM, rtol=0)
    if not pairs:
        if same:
            return np.eye(3)
        raise ValueError(
            "No bonded geometry to establish the representative coordinate frame"
        )
    first, second = np.asarray(pairs).T
    before = minimum_image(raw[second] - raw[first], lengths)
    after = view[second] - view[first]
    u, _, vt = np.linalg.svd(before.T @ after)
    rotation = u @ np.diag([1, 1, np.linalg.det(u @ vt)]) @ vt
    rank = np.linalg.matrix_rank(before, tol=1e-6)
    if rank < 2 and same:
        rotation = np.eye(3)
    residual = np.abs(before @ rotation - after)
    if not np.allclose(residual, 0, atol=GEOMETRY_ATOL_NM, rtol=0):
        worst = int(np.argmax(residual.max(axis=1)))
        a, b = pairs[worst]
        raise ValueError(
            "Representative view does not match the selected raw frame's bonded geometry: "
            f"{context} bond {a} ({labels[a]}) -> {b} ({labels[b]}), "
            f"maximum residual {residual.max():.8g} nm, tolerance {GEOMETRY_ATOL_NM:g} nm"
        )
    if rank < 2 and not same:
        raise ValueError(
            "Insufficient independent geometry to recover the representative rotation"
        )
    return rotation

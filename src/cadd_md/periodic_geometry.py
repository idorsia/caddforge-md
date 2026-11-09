"""Full-precision periodic assembly views without changing simulation coordinates."""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from itertools import product

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree


@dataclass(frozen=True)
class ImageContact:
    """A witness pair contacting across a nonzero periodic translation."""

    atom_index: int
    other_atom_index: int
    distance_nm: float
    image: tuple[int, int, int]


def bond_spanning_forest(
    atom_count: int, bonds: Iterable[tuple[int, int]]
) -> tuple[list[int], list[tuple[int, int]]]:
    """Order declared bonds so each child follows an already visited parent."""
    adjacent: list[list[int]] = [[] for _ in range(atom_count)]
    for first, second in bonds:
        if min(first, second) < 0 or max(first, second) >= atom_count:
            raise ValueError("Periodic connectivity contains an invalid bond index")
        adjacent[first].append(second)
        adjacent[second].append(first)
    roots: list[int] = []
    tree: list[tuple[int, int]] = []
    visited: set[int] = set()
    for root in range(atom_count):
        if root in visited:
            continue
        roots.append(root)
        visited.add(root)
        pending = [root]
        for parent in pending:
            for child in adjacent[parent]:
                if child not in visited:
                    visited.add(child)
                    pending.append(child)
                    tree.append((parent, child))
    return roots, tree


class PeriodicAssembly:
    """Cache explicit connectivity for an image-invariant orthorhombic view.

    Bonded molecules are made whole in float64. Selected molecules are joined
    by a deterministic nearest-contact spanning tree under periodic distances.
    This treats the selected components as one assembly while still detecting
    contacts with additional copies of that assembly. No atom-distance bonds
    are inferred, and no coordinates are written back to a simulation.
    """

    def __init__(
        self,
        atom_count: int,
        selected: Sequence[int],
        bonds: Iterable[tuple[int, int]],
    ) -> None:
        self.selected = np.asarray(selected, dtype=np.intp)
        if (
            self.selected.ndim != 1
            or not len(self.selected)
            or len(np.unique(self.selected)) != len(self.selected)
            or np.any(self.selected < 0)
            or np.any(self.selected >= atom_count)
        ):
            raise ValueError("Periodic assembly requires distinct valid atom indices")
        edges = np.asarray(list(bonds), dtype=np.intp).reshape(-1, 2)
        if not len(edges):
            raise ValueError("Periodic assembly requires explicit topology bonds")
        if np.any(edges < 0) or np.any(edges >= atom_count):
            raise ValueError("Periodic assembly contains an invalid bond index")
        graph = coo_matrix(
            (np.ones(len(edges), dtype=np.int8), (edges[:, 0], edges[:, 1])),
            shape=(atom_count, atom_count),
        )
        _, labels = connected_components(graph, directed=False)
        selected_labels = labels[self.selected]
        used = np.isin(labels, selected_labels)
        self.atoms = np.flatnonzero(used)
        local = np.full(atom_count, -1, dtype=np.intp)
        local[self.atoms] = np.arange(len(self.atoms))
        self._selected_local = local[self.selected]
        self._edges = local[edges[used[edges[:, 0]]]]
        self._groups = [
            np.flatnonzero(selected_labels == label)
            for label in np.unique(selected_labels)
        ]
        # Stable traversal handles bonds that cross a boundary, including
        # unselected atoms connecting selected sites in the same molecule.
        self._roots, self._tree = bond_spanning_forest(len(self.atoms), self._edges)

    @staticmethod
    def _wrap(xyz: np.ndarray, lengths: np.ndarray) -> np.ndarray:
        wrapped = np.remainder(xyz, lengths)
        # Rounding a tiny negative value can produce exactly the box length,
        # which cKDTree's periodic coordinates deliberately reject.
        return np.where(wrapped < lengths, wrapped, 0.0)

    def coordinates(self, xyz: np.ndarray, lengths: np.ndarray) -> np.ndarray:
        """Return selected atoms in a whole, consistently imaged assembly."""
        raw = np.asarray(xyz[self.atoms], dtype=np.float64)
        i, j = self._edges.T
        delta = raw[j] - raw[i]
        wrapped_bonds = delta - lengths * np.floor(delta / lengths + 0.5)
        if np.any(np.abs(delta - wrapped_bonds) > 1e-7):
            whole = np.empty_like(raw)
            whole[self._roots] = self._wrap(raw[self._roots], lengths)
            for parent, child in self._tree:
                bond = raw[child] - raw[parent]
                bond -= lengths * np.floor(bond / lengths + 0.5)
                whole[child] = whole[parent] + bond
            if not np.allclose(whole[j] - whole[i], wrapped_bonds, atol=1e-7, rtol=0):
                raise ValueError(
                    "Protein bonded connectivity winds through the periodic box; "
                    "a whole finite assembly cannot be reconstructed"
                )
        else:
            # Native OpenMM molecules are usually already whole. Keep this
            # common path vectorized, with no per-atom Python traversal.
            whole = raw
        selected = whole[self._selected_local].copy()
        anchor = max(range(len(self._groups)), key=lambda k: (len(self._groups[k]), -k))
        placed = self._groups[anchor].tolist()
        center = selected[placed].mean(axis=0)
        selected[placed] -= lengths * np.floor(center / lengths)
        remaining = [k for k in range(len(self._groups)) if k != anchor]
        while remaining:
            tree = cKDTree(self._wrap(selected[placed], lengths), boxsize=lengths)
            candidates = []
            for group_id in remaining:
                group = self._groups[group_id]
                distances, neighbors = tree.query(self._wrap(selected[group], lengths))
                index = int(np.argmin(distances))
                candidates.append(
                    (
                        float(distances[index]),
                        group_id,
                        int(group[index]),
                        placed[int(neighbors[index])],
                    )
                )
            _, group_id, child, parent = min(candidates)
            shift = lengths * np.floor(
                (selected[child] - selected[parent]) / lengths + 0.5
            )
            selected[self._groups[group_id]] -= shift
            placed.extend(self._groups[group_id].tolist())
            remaining.remove(group_id)
        return selected

    def image_contact(
        self, xyz: np.ndarray, lengths: np.ndarray, cutoff: float
    ) -> ImageContact | None:
        """Find a genuine contact with another copy of the reconstructed assembly."""
        coordinates = self.coordinates(xyz, lengths)
        span = np.ptp(coordinates, axis=0)
        if np.all(lengths - span >= cutoff):
            return None
        tree = cKDTree(coordinates)
        # Bounding-box overlap restricts the translations worth testing. Unlike
        # a fixed 26-image scan, this also covers very extended molecules.
        reach = np.floor((span + cutoff) / lengths).astype(int)
        for offset in product(*(range(-n, n + 1) for n in reach)):
            if offset == (0, 0, 0):
                continue
            distances, neighbors = tree.query(
                coordinates + lengths * np.asarray(offset), distance_upper_bound=cutoff
            )
            index = int(np.argmin(distances))
            if distances[index] < cutoff:
                return ImageContact(
                    int(self.selected[index]),
                    int(self.selected[neighbors[index]]),
                    float(distances[index]),
                    offset,
                )
        return None

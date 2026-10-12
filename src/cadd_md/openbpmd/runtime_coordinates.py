"""Lossless simulation coordinates tied to the parameter topology's atom order."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np


def topology_fingerprint(topology: Any) -> str:
    """Hash ordered identities and bonds without a fixed-width structure export."""
    identities = [
        (
            a.index,
            a.name,
            a.element.atomic_number if a.element else None,
            a.residue.index,
            a.residue.name,
            a.residue.id,
            a.residue.chain.index,
        )
        for a in topology.atoms()
    ]
    bonds = sorted(tuple(sorted((a.index, b.index))) for a, b in topology.bonds())
    return hashlib.sha256(
        json.dumps([identities, bonds], separators=(",", ":")).encode()
    ).hexdigest()


def write_coordinates(
    path: str | Path, topology: Any, positions: Any, box_vectors: Any
) -> None:
    """Write full-precision nanometer coordinates and matching periodic vectors."""
    from openmm import unit

    xyz = np.asarray(positions.value_in_unit(unit.nanometer), dtype=np.float64)
    box = np.asarray(box_vectors.value_in_unit(unit.nanometer), dtype=np.float64)
    _validate_arrays(xyz, box, topology.getNumAtoms())
    metadata = {
        "schema_version": 1,
        "role": "openbpmd_runtime_coordinates",
        "coordinate_units": "nanometer",
        "topology_atom_order_sha256": topology_fingerprint(topology),
    }
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_name(f".{target.name}.tmp")
    with temporary.open("wb") as stream:
        np.savez(
            stream, positions_nm=xyz, box_vectors_nm=box, metadata=json.dumps(metadata)
        )
    temporary.replace(target)


def read_coordinates(path: str | Path, topology: Any) -> tuple[Any, Any]:
    """Reject wrong topology, corrupted inventory, units, or non-finite state."""
    from openmm import Vec3, unit

    with np.load(path, allow_pickle=False) as archive:
        metadata = json.loads(str(archive["metadata"]))
        xyz = np.asarray(archive["positions_nm"], dtype=np.float64)
        box = np.asarray(archive["box_vectors_nm"], dtype=np.float64)
    if metadata != {
        "schema_version": 1,
        "role": "openbpmd_runtime_coordinates",
        "coordinate_units": "nanometer",
        "topology_atom_order_sha256": topology_fingerprint(topology),
    }:
        raise ValueError(
            "OpenBPMD runtime coordinates do not match topology atom order or schema"
        )
    _validate_arrays(xyz, box, topology.getNumAtoms())
    return ([Vec3(*row) for row in xyz] * unit.nanometer, box * unit.nanometer)


def _validate_arrays(xyz: np.ndarray, box: np.ndarray, atom_count: int) -> None:
    if xyz.shape != (atom_count, 3) or not np.isfinite(xyz).all():
        raise ValueError(
            "Runtime coordinates have invalid atom count or non-finite positions"
        )
    if box.shape != (3, 3) or not np.isfinite(box).all() or np.linalg.det(box) <= 0:
        raise ValueError("Runtime coordinates require matching finite periodic vectors")


def coordinate_universe(path: str | Path, topology: Any) -> Any:
    """Create an analysis view from the original parameter topology and coordinates."""
    import MDAnalysis as mda
    from openmm import unit

    positions, box = read_coordinates(path, topology)
    universe = mda.Universe(
        topology, np.asarray(positions.value_in_unit(unit.angstrom))[None, :, :]
    )
    from MDAnalysis.lib.mdamath import triclinic_box

    universe.dimensions = triclinic_box(*box.value_in_unit(unit.angstrom))
    return universe

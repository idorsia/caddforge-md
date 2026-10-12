"""Durable pairing of raw periodic coordinates, topology, ghost rows, and view frames."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Literal

import numpy as np

from ..structure_contract import ContractRecord, sha256_file, write_record
from ..trajectory_common import read_ghost_water_file, validate_ghost_rows_match_frames
from .pocket import SphereDefinition
from .topology import read_topology


class PeriodicArchive(ContractRecord):
    schema_version: Literal[1, 2] = 1
    role: Literal["periodic_system"] = "periodic_system"
    coordinate_units: Literal["nanometer"] = "nanometer"
    time_units: Literal["picosecond"] = "picosecond"
    raw_trajectory: str
    topology: str
    ghost_rows: str
    view_trajectory: str
    resolved_ligand: str | None = None
    ligand_binding: str | None = None
    view_role: Literal["aligned_nonperiodic_view", "raw_periodic_fallback"]
    file_sha256: dict[str, str]
    atom_order_sha256: str
    atom_count: int
    raw_frame_indices: list[int]
    view_to_raw_frame: list[int]
    frame_times_ps: list[float]
    box_vectors_nm: list[list[list[float]]]
    sphere: SphereDefinition


def write_periodic_archive(
    path: Path,
    *,
    raw_path: Path,
    view_path: Path,
    topology_path: Path,
    ghost_path: Path,
    raw_trajectory: Any,
    sphere: SphereDefinition,
    aligned: bool,
) -> PeriodicArchive:
    """Publish relative references so scratch relocation cannot stale the contract."""
    record = read_topology(topology_path)
    import mdtraj as md

    with md.open(str(view_path)) as view_file:
        view_frames = len(view_file)
    frames = int(raw_trajectory.n_frames)
    if view_frames != frames:
        raise ValueError("Raw and view trajectories have different frame counts")
    view = md.load_frame(str(view_path), 0, top=record.to_mdtraj())
    if aligned and view.unitcell_vectors is not None:
        raise ValueError("Aligned view must not carry unrotated periodic cell metadata")
    if frames < 1 or int(raw_trajectory.n_atoms) != len(record.atoms):
        raise ValueError("Raw archive frame/atom count does not match its topology")
    boxes = raw_trajectory.unitcell_vectors
    if boxes is None:
        raise ValueError("Raw periodic archive has no matching cell vectors")
    boxes = np.asarray(boxes, dtype=float)
    if (
        boxes.shape != (frames, 3, 3)
        or not np.isfinite(boxes).all()
        or np.any(np.linalg.det(boxes) <= 0)
    ):
        raise ValueError("Raw archive contains invalid cell vectors")
    ghosts = read_ghost_water_file(ghost_path)
    validate_ghost_rows_match_frames(ghosts, frames)
    files = {
        "raw_trajectory": raw_path,
        "topology": topology_path,
        "ghost_rows": ghost_path,
        "view_trajectory": view_path,
    }
    if record.schema_version == 2:
        files["resolved_ligand"] = topology_path.parent / record.resolved_ligand_file
        files["ligand_binding"] = topology_path.parent / record.ligand_binding_file
    relative = {
        key: str(value.resolve().relative_to(path.parent.resolve()))
        for key, value in files.items()
    }
    archive = PeriodicArchive(
        schema_version=record.schema_version,
        **relative,
        view_role="aligned_nonperiodic_view" if aligned else "raw_periodic_fallback",
        file_sha256={key: sha256_file(value) for key, value in files.items()},
        atom_order_sha256=record.atom_order_sha256,
        atom_count=len(record.atoms),
        raw_frame_indices=list(range(frames)),
        view_to_raw_frame=list(range(frames)),
        frame_times_ps=np.asarray(raw_trajectory.time, dtype=float).tolist(),
        box_vectors_nm=boxes.tolist(),
        sphere=sphere,
    )
    write_record(path, archive)
    return archive


def read_periodic_archive(path: Path) -> PeriodicArchive:
    """Verify every referenced artifact before selecting a scientific handoff."""
    record = PeriodicArchive.model_validate_json(path.read_text())
    keys = ["raw_trajectory", "topology", "ghost_rows", "view_trajectory"]
    if record.schema_version == 2:
        if not record.resolved_ligand or not record.ligand_binding:
            raise ValueError(
                "Archive schema 2 requires resolved ligand and binding report"
            )
        keys += ["resolved_ligand", "ligand_binding"]
    elif record.resolved_ligand is not None or record.ligand_binding is not None:
        raise ValueError("Legacy archive cannot contain schema 2 ligand references")
    for key in keys:
        name = getattr(record, key)
        if record.schema_version == 2 and (
            Path(name).is_absolute() or ".." in Path(name).parts or "\\" in name
        ):
            raise ValueError(
                "Periodic archive requires relative artifact paths inside its directory"
            )
        referenced = path.parent / name
        if not referenced.resolve().is_relative_to(path.parent.resolve()):
            raise ValueError("Periodic archive contains an escaping artifact path")
        if sha256_file(referenced) != record.file_sha256.get(key):
            raise ValueError(f"Periodic archive checksum mismatch: {key}")
    frames = len(record.raw_frame_indices)
    if record.raw_frame_indices != list(
        range(frames)
    ) or record.view_to_raw_frame != list(range(frames)):
        raise ValueError("Unsupported or inconsistent raw/view frame correspondence")
    if len(record.frame_times_ps) != frames or len(record.box_vectors_nm) != frames:
        raise ValueError("Periodic archive frame metadata is incomplete")
    topology = read_topology(path.parent / record.topology)
    if topology.schema_version != record.schema_version:
        raise ValueError("Archive and topology schema versions disagree")
    if record.schema_version == 2:
        topology_dir = (path.parent / record.topology).parent
        for key, name in (
            ("resolved_ligand", topology.resolved_ligand_file),
            ("ligand_binding", topology.ligand_binding_file),
        ):
            if (path.parent / getattr(record, key)).resolve() != (
                topology_dir / name
            ).resolve():
                raise ValueError("Archive ligand references disagree with topology")
    if (
        topology.atom_order_sha256 != record.atom_order_sha256
        or len(topology.atoms) != record.atom_count
    ):
        raise ValueError("Periodic archive topology atom order changed")
    validate_ghost_rows_match_frames(
        read_ghost_water_file(path.parent / record.ghost_rows), frames
    )
    return record

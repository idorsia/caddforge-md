"""Verified production coordinate sources and exports with replica boundaries."""

from __future__ import annotations

import csv
from contextlib import contextmanager
import json
import logging
import os
from pathlib import Path
from typing import Any, Iterator, Literal
from uuid import uuid4

import numpy as np

from caddforge.core.filesystem import copy_verified
from caddforge.core.progress import StageProgress
from cadd_md.structure_contract import sha256_file

logger = logging.getLogger(__name__)
TRAJECTORY_SCOPE = (
    "All saved production frames, concatenated in manifest replica order. "
    "Independent replicas are not one continuous dynamical trajectory; "
    "trajectory_manifest.csv records zero-based frame boundaries."
)


@contextmanager
def trajectory_writer(
    path: Path, topology: Any, timestep_fs: float, first_step: int, interval: int,
) -> Iterator[Any]:
    """Stream through OpenMM's native writer and atomically install a closed export.

    Both formats use the supplied integration clock. XTC additionally stores
    each frame's time and step explicitly; coordinates use its standard precision.
    """
    from openmm import app, unit

    if path.suffix not in {".xtc", ".dcd"}:
        raise ValueError("GaMD trajectories require .xtc or .dcd")
    pending = path.with_name(f".{path.name}-{uuid4().hex}.pending")
    try:
        if path.suffix == ".xtc":
            writer = app.XTCFile(
                str(pending), topology, timestep_fs * unit.femtoseconds,
                firstStep=first_step, interval=interval,
            )
            yield writer
            # XTCFile closes the file after each model; verify persistence once
            # more before making the finished trajectory visible to publication.
            with pending.open("rb") as handle:
                os.fsync(handle.fileno())
        else:
            with pending.open("wb") as handle:
                writer = app.DCDFile(
                    handle, topology, timestep_fs * unit.femtoseconds,
                    firstStep=first_step, interval=interval,
                )
                yield writer
                handle.flush()
                os.fsync(handle.fileno())
        os.replace(pending, path)
    finally:
        pending.unlink(missing_ok=True)


def simulation_entries(source: Path) -> list[dict[str, str]]:
    """Resolve canonical results, replica manifests or individual records."""
    if source.suffix == ".csv":
        with source.open() as handle:
            entries = list(csv.DictReader(handle))
        if not entries or any(e["status"].upper() != "COMPLETED" for e in entries):
            raise ValueError("Combined analysis/export requires all requested replicas to complete")
        return entries
    payload = json.loads(source.read_text())
    if "paths" in payload:
        paths = payload["paths"]
        return simulation_entries(Path(paths.get("replicas_manifest") or paths["simulation_record"]))
    return [{
        "simulation_record": str(source), "replica_index": str(payload["replica_index"]),
        "status": "COMPLETED", "trajectory": "",
    }]


def atom_identity(topology: Any) -> list[tuple[Any, ...]]:
    """Compare index-preserving inventories from MDTraj or OpenMM."""
    atoms = topology.atoms() if callable(topology.atoms) else topology.atoms
    return [
        (a.name, a.element.symbol if a.element else None, a.residue.name, a.residue.index)
        for a in atoms
    ]


def production_chunks(
    directory: Path, simulation: dict[str, Any], atom_count: int
) -> Iterator[tuple[dict[str, Any], np.ndarray, list[dict[str, str]]]]:
    """Read only committed production samples with bounded coordinate memory."""
    if simulation.get("schema_version", 1) == 2:
        from .archive import archive_chunks

        yield from archive_chunks(directory, simulation, atom_count)
        return
    if simulation.get("schema_version", 1) != 1:
        raise ValueError("Unsupported GaMD coordinate manifest version")
    for chunk in simulation["chunks"]:
        if "positions" not in chunk:
            continue
        for name in (chunk["positions"], chunk["bias"]):
            if sha256_file(directory / name) != chunk["sha256"][name]:
                raise ValueError("Frame/bias chunk checksum mismatch")
        xyz = np.load(directory / chunk["positions"], mmap_mode="r")
        with (directory / chunk["bias"]).open() as handle:
            rows = list(csv.DictReader(handle))
        if len(xyz) != len(rows) or len(rows) != chunk["frames"]:
            raise ValueError("Frame/bias count mismatch")
        if xyz.shape[1:] != (atom_count, 3) or not np.isfinite(xyz).all():
            raise ValueError("Invalid production positions")
        yield chunk, xyz, rows


def export_ensemble(
    manifest_path: Path, output: Path, *, trajectory_format: Literal["xtc", "dcd"] = "xtc",
) -> dict[str, Path]:
    """Concatenate production frames and explicitly record replica boundaries."""
    from openmm import Vec3, app, unit

    if trajectory_format not in {"xtc", "dcd"}:
        raise ValueError("GaMD trajectory_format must be xtc or dcd")

    entries = simulation_entries(manifest_path)
    records = [
        (Path(e["simulation_record"]), json.loads(Path(e["simulation_record"]).read_text()))
        for e in entries
    ]
    first_path, first = records[0]
    topology_source = first_path.parent / first["topology"]
    topology = app.PDBFile(str(topology_source)).topology
    expected_identity = atom_identity(topology)
    total = sum(c.get("frames", 0) for _, s in records for c in s["chunks"])
    if total < 1:
        raise ValueError("No production frames to export")
    progress = StageProgress("export/all-replica-production", total, logger=logger, unit="frames")
    output.mkdir(parents=True, exist_ok=True)
    target = output / f"trajectory.{trajectory_format}"
    boundaries, seen = [], set()
    frames_written = 0
    interval = round(first["report_interval_ps"] * 1000 / first["timestep_fs"])
    with trajectory_writer(target, topology, first["timestep_fs"], interval, interval) as writer:
        for entry, (record_path, simulation) in zip(entries, records, strict=True):
            index = simulation["replica_index"]
            if index in seen or index != int(entry["replica_index"]):
                raise ValueError("Duplicate or inconsistent replica identities in trajectory export")
            seen.add(index)
            if any(simulation[k] != first[k] for k in (
                "model_hash", "temperature_kelvin", "timestep_fs", "report_interval_ps", "box_nm"
            )):
                raise ValueError("Cannot export incompatible replica models or sampling intervals")
            source = record_path.parent / simulation["topology"]
            if sha256_file(source) != simulation["topology_sha256"]:
                raise ValueError("Production topology checksum mismatch")
            if atom_identity(app.PDBFile(str(source)).topology) != expected_identity:
                raise ValueError("Replica trajectory atom inventories differ")
            start = frames_written
            expected_step = simulation["production_start_step"] + interval
            box = tuple(Vec3(*row) for row in simulation["box_nm"]) * unit.nanometer
            for _, xyz, rows in production_chunks(record_path.parent, simulation, len(expected_identity)):
                for coordinates, row in zip(xyz, rows, strict=True):
                    if (
                        int(row["step"]) != expected_step or row["phase"] != "production"
                        or int(row["replica_index"]) != index
                        or row["parameter_id"] != simulation["parameter_id"]
                    ):
                        raise ValueError("Missing or inconsistent production samples in export")
                    writer.writeModel(coordinates * unit.nanometer, periodicBoxVectors=box)
                    expected_step += interval
                    frames_written += 1
                    progress.update(frames_written)
            if frames_written == start or expected_step - interval != simulation["step"]:
                raise ValueError("Incomplete production trajectory in export")
            boundaries.append({
                "replica_index": index, "start_frame": start,
                "end_frame_exclusive": frames_written, "frames": frames_written - start,
                "production_start_step": simulation["production_start_step"],
                "last_step": simulation["step"], "report_interval_ps": simulation["report_interval_ps"],
                "timestep_fs": simulation["timestep_fs"], "source_trajectory": entry["trajectory"],
            })
    copy_verified(topology_source, output / "topology.pdb")
    boundary_path = output / "trajectory_manifest.csv"
    with boundary_path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, list(boundaries[0]))
        writer.writeheader()
        writer.writerows(boundaries)
    logger.info("Exported %d production frames from %d independent replicas", frames_written, len(records))
    return {"trajectory": target, "topology": output / "topology.pdb", "trajectory_manifest": boundary_path}

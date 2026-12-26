"""Versioned, verified trajectory authorities for completed GaMD production.

Native checkpoints remain the integration authority. This module changes only
stored analysis coordinates; the exact bias/energy observations are preserved.
"""

from __future__ import annotations

import copy
import csv
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import numpy as np
from caddforge.core.artifact_retirement import plan_retirement
from caddforge.core.filesystem import atomic_write_json, file_sha256


@contextmanager
def native_reader(path: Path, simulation: dict[str, Any]) -> Iterator[Any]:
    """Open a native reader and validate the DCD integration clock explicitly."""
    from mdtraj.formats import DCDTrajectoryFile, XTCTrajectoryFile

    if path.suffix == ".xtc":
        with XTCTrajectoryFile(str(path)) as reader:
            yield reader
    elif path.suffix == ".dcd":
        from MDAnalysis.lib.formats.libdcd import DCDFile

        interval = round(
            simulation["report_interval_ps"] * 1000 / simulation["timestep_fs"]
        )
        with DCDFile(str(path)) as header_reader:
            header = header_reader.header
            if (
                header["istart"] != simulation["production_start_step"] + interval
                or header["nsavc"] != interval
                or not np.isclose(
                    header["delta"] * 0.04888821,
                    simulation["timestep_fs"] / 1000,
                    rtol=2e-7,
                    atol=0,
                )
            ):
                raise ValueError(
                    "DCD integration clock differs from production samples"
                )
        with DCDTrajectoryFile(str(path)) as reader:
            yield reader
    else:
        raise ValueError("Unsupported GaMD archive format")


def read_frames(
    reader: Any, simulation: dict[str, Any], count: int, start: int
) -> np.ndarray:
    """Read a bounded batch and verify its native frame clock and periodic box."""
    is_xtc = simulation["trajectory_format"] == "xtc"
    if is_xtc:
        xyz, times, steps, boxes = reader.read(n_frames=count)
        interval = round(
            simulation["report_interval_ps"] * 1000 / simulation["timestep_fs"]
        )
        expected = (
            simulation["production_start_step"]
            + (start + np.arange(len(xyz)) + 1) * interval
        )
        if not np.array_equal(steps, expected) or not np.allclose(
            times,
            expected * simulation["timestep_fs"] / 1000,
            rtol=2e-7,
            atol=1e-7,
        ):
            raise ValueError("Archive frame steps/times differ from production samples")
    else:
        xyz, lengths, angles = reader.read(n_frames=count)
        xyz = xyz / 10.0
        # GaMD uses a common orthorhombic NVT box. DCD stores lengths in Angstrom.
        expected = np.diag(np.asarray(simulation["box_nm"]))
        if len(xyz) and (
            not np.allclose(lengths / 10, expected, atol=1e-6, rtol=2e-7)
            or not np.allclose(angles, 90, atol=1e-5)
        ):
            raise ValueError("DCD periodic box differs from production")
        boxes = np.asarray(simulation["box_nm"])[None, :, :]
    if len(xyz) and not np.allclose(boxes, simulation["box_nm"], atol=1e-6, rtol=2e-7):
        raise ValueError("Archive periodic box differs from production")
    if not np.isfinite(xyz).all():
        raise ValueError("Nonfinite trajectory coordinates")
    return xyz


def _validate_rows(
    simulation: dict[str, Any], data: list[dict[str, str]], offset: int
) -> None:
    """Join every exact observation to one production step, time and replica."""
    interval = round(
        simulation["report_interval_ps"] * 1000 / simulation["timestep_fs"]
    )
    for index, row in enumerate(data):
        step = simulation["production_start_step"] + (offset + index + 1) * interval
        if (
            int(row["step"]) != step
            or row["phase"] != "production"
            or row["parameter_id"] != simulation["parameter_id"]
            or int(row["replica_index"]) != simulation["replica_index"]
            or not np.isclose(
                float(row["time_ps"]),
                step * simulation["timestep_fs"] / 1000,
                atol=1e-8,
                rtol=1e-12,
            )
        ):
            raise ValueError("Archive frame/bias identity mismatch")


def archive_chunks(
    directory: Path,
    simulation: dict[str, Any],
    atom_count: int,
) -> Iterator[tuple[dict[str, Any], np.ndarray, list[dict[str, str]]]]:
    """Read v2 production in bounded batches; hash each large authority once."""
    archive = simulation["coordinate_archive"]
    if (
        archive["format"] != simulation["trajectory_format"]
        or archive["atom_count"] != atom_count
    ):
        raise ValueError("Archive atom inventory or format mismatch")
    for name, digest in archive["sha256"].items():
        if file_sha256(directory / name) != digest:
            raise ValueError("Trajectory archive checksum mismatch")
    if file_sha256(directory / simulation["topology"]) != simulation["topology_sha256"]:
        raise ValueError("Archive topology checksum mismatch")
    batch = max(1, min(128, 32 * 1024 * 1024 // max(1, atom_count * 3 * 4)))
    offset = 0
    interval = round(
        simulation["report_interval_ps"] * 1000 / simulation["timestep_fs"]
    )
    with (
        native_reader(directory / simulation["trajectory"], simulation) as reader,
        (directory / simulation["bias"]).open() as table,
    ):
        rows = csv.DictReader(table)
        for chunk in simulation["chunks"]:
            if not chunk.get("frames"):
                continue
            if chunk["frame_start"] != offset:
                raise ValueError("Noncontiguous archive frame mapping")
            for start in range(0, chunk["frames"], batch):
                count = min(batch, chunk["frames"] - start)
                xyz = read_frames(reader, simulation, count, offset)
                data = [next(rows, None) for _ in range(count)]
                if (
                    len(xyz) != count
                    or xyz.shape[1:] != (atom_count, 3)
                    or any(r is None for r in data)
                ):
                    raise ValueError("Archive frame/bias count mismatch")
                _validate_rows(simulation, data, offset)
                yield {**chunk, "frames": count, "frame_start": offset}, xyz, data
                offset += count
        if (
            offset != archive["frames"]
            or simulation["production_start_step"] + offset * interval
            != simulation["step"]
            or next(rows, None) is not None
            or len(reader.read(n_frames=1)[0])
        ):
            raise ValueError("Archive has missing or extra frames/bias rows")


def compact_record(
    directory: Path, simulation: dict[str, Any], topology: Any
) -> dict[str, Any]:
    """Verify the closed trajectory against all NPY/bias chunks before committing v2.

    Intent is published with the replacement manifests. Actual deletion is a
    separate post-publication operation after the producer's final tree scan.
    """
    from openmm import app

    from .trajectory import atom_identity, production_chunks

    identity = atom_identity(topology)
    if (
        atom_identity(app.PDBFile(str(directory / simulation["topology"])).topology)
        != identity
    ):
        raise ValueError("Archive topology atom order mismatch")
    import logging

    from caddforge.core.progress import StageProgress

    progress = StageProgress(
        f"replica/{simulation['replica_index']}/archive-verification",
        sum(c.get("frames", 0) for c in simulation["chunks"]),
        logger=logging.getLogger(__name__),
        unit="frames",
    )
    offset, max_error, retired = 0, 0.0, {}
    with (
        native_reader(directory / simulation["trajectory"], simulation) as reader,
        (directory / simulation["bias"]).open() as table,
    ):
        merged = csv.DictReader(table)
        for chunk, original, rows in production_chunks(
            directory, simulation, len(identity)
        ):
            chunk["frame_start"] = offset
            batch = max(1, min(128, 32 * 1024 * 1024 // max(1, len(identity) * 3 * 8)))
            for start in range(0, len(original), batch):
                reference = original[start : start + batch]
                decoded = read_frames(reader, simulation, len(reference), offset)
                if decoded.shape != reference.shape:
                    raise ValueError("Archive coordinate count/order mismatch")
                error = float(np.max(np.abs(decoded - reference)))
                scale = max(1.0, float(np.max(np.abs(reference))))
                bound = (
                    0.000501 if simulation["trajectory_format"] == "xtc" else 0
                ) + 4 * np.finfo(np.float32).eps * scale
                if error > bound:
                    raise ValueError(
                        "Archive coordinate rounding exceeds format precision bound"
                    )
                max_error = max(max_error, error)
                _validate_rows(simulation, rows[start : start + batch], offset)
                for expected in rows[start : start + batch]:
                    if next(merged, None) != expected:
                        raise ValueError(
                            "Merged bias rows differ from committed observations"
                        )
                offset += len(reference)
                progress.update(offset)
            retired[chunk["positions"]] = chunk["sha256"][chunk["positions"]]
        interval = round(
            simulation["report_interval_ps"] * 1000 / simulation["timestep_fs"]
        )
        if (
            simulation["production_start_step"] + offset * interval
            != simulation["step"]
            or next(merged, None) is not None
            or len(reader.read(n_frames=1)[0])
        ):
            raise ValueError("Archive has extra production samples")
    result = copy.deepcopy(simulation)
    result.update(
        schema_version=2, coordinate_storage="trajectory", production_complete=True
    )
    for chunk in result["chunks"]:
        if "positions" in chunk:
            name = chunk.pop("positions")
            chunk["sha256"].pop(name)
    result["superseded_coordinates"] = retired
    result["coordinate_archive"] = {
        "version": 1,
        "format": simulation["trajectory_format"],
        "units": "nm",
        "atom_count": len(identity),
        "frames": offset,
        "max_observed_error_nm": max_error,
        "precision": "XTC 0.001 nm grid"
        if simulation["trajectory_format"] == "xtc"
        else "DCD float32 Angstrom",
        "sha256": {
            name: file_sha256(directory / name)
            for name in (simulation["trajectory"], simulation["bias"])
        },
    }
    # Atomic authority precedes the deletion intent. A crash before the intent
    # leaves harmless NPY data; it can never remove required chunks prematurely.
    atomic_write_json(directory / "simulation.json", result)
    atomic_write_json(directory / "committed.json", result)
    ensure_retirement_intent(directory, result)
    return result


def ensure_retirement_intent(directory: Path, simulation: dict[str, Any]) -> None:
    """Recover a crash between committing the archive and writing its intent."""
    replacements = {
        **simulation["coordinate_archive"]["sha256"],
        simulation["topology"]: simulation["topology_sha256"],
        **{
            name: file_sha256(directory / name)
            for name in ("simulation.json", "committed.json")
        },
    }
    if "bonded_topology" in simulation:
        replacements[simulation["bonded_topology"]] = simulation["bonded_topology_sha256"]
    plan_retirement(
        directory, files=simulation["superseded_coordinates"], replacements=replacements
    )

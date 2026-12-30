"""Publish exact atom and frame order for the transformed trajectory."""

from __future__ import annotations

import csv
import json
import math
from pathlib import Path
from typing import Any

from caddforge.core.filesystem import file_sha256


def identity(atom: Any) -> dict[str, Any]:
    """Capture source fields that survive selection and PDB serialization."""
    return dict(
        segment=atom.segid,
        chain=getattr(atom, "chainID", ""),
        residue=int(atom.resid),
        insertion=getattr(atom, "icode", ""),
        resname=atom.resname,
        atom=atom.name,
        altloc=getattr(atom, "altLoc", ""),
    )


def mapping(
    atoms: Any, structure: Path, trajectory: Path, source: Any, clock: dict, config: Any, member: dict | None = None
) -> None:
    """Reopen the pair and verify its order and frame clock before publication."""
    import MDAnalysis as mda
    import numpy as np

    from ..host_lineage import issued_step
    member = member or {}
    segments = member.get("frame_time_segments", [])
    root = trajectory.parent
    reference = mda.Universe(str(structure))
    output = mda.Universe(str(structure), str(trajectory))
    if len(output.trajectory) != len(source) or len(reference.atoms) != len(atoms):
        raise ValueError("Transformed dimensions changed")
    records = []
    for i, (before, after) in enumerate(zip(atoms, reference.atoms)):
        key = identity(before)
        if identity(after) != dict(key, chain=key["chain"] or "X"):
            raise ValueError(f"Atom identity changed at output index {i}")
        records.append(
            dict(
                key,
                output_chain=after.chainID,
                source_index=int(before.index),
                output_index=i,
            )
        )
    fmt = trajectory.suffix.lower()
    if not np.allclose(
        reference.atoms.positions,
        output.atoms.positions,
        rtol=0,
        atol=0.006 if fmt == ".xtc" else 0.001,
    ):
        raise ValueError("Frame zero disagrees with transformed PDB")
    source_format = config.trajectory_path.suffix.lower()
    known = fmt in {".dcd", ".xtc"} and source_format in {".dcd", ".xtc"}
    if fmt == ".xtc":
        last = -math.inf
        for ts in output.trajectory:
            if not math.isfinite(ts.time) or ts.time <= last:
                known = False
                break
            last = ts.time
    with (root / "frames.csv").open("w", encoding="utf8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("source_frame", "output_frame", "time_ps", "step"))
        for i, (before, after) in enumerate(zip(source, output.trajectory)):
            step = before.data.get("step")
            if source_format == ".dcd":
                step = clock["istart"] + i * clock["nsavc"]
            if not np.all(np.isfinite(after.positions)):
                raise ValueError("Nonfinite transformed coordinates")
            if known and (
                not math.isfinite(before.time)
                or not math.isclose(before.time, after.time, rel_tol=2e-7, abs_tol=1e-7)
                or (fmt == ".xtc" and step != after.data.get("step"))
            ):
                raise ValueError("Frame clock changed during transformation")
            time_ps = before.time if known else None
            if segments:
                segment = next(s for s in segments if s["first_frame"]<=i<s["stop_frame"])
                time_ps=segment["first_time_ps"]+(i-segment["first_frame"])*segment["interval_ps"]
            production = issued_step(member, i)
            writer.writerow((i, i, time_ps, step if production is None else production))
    payload = dict(
        version=1,
        indices="zero-based",
        atoms=records,
        source_segment=0,
        source_order="user-supplied topology order; trajectory stores no atom identities",
        step_source="source simulation step",
        clock_role="output indexing" if source_format == ".xtc" and fmt == ".dcd" else "source",
        time_source="producer" if segments else ("CHARMM DCD header" if source_format == ".dcd" else "XTC frame")
        if known
        else "unknown",
        clock=clock,
        coordinate_unit="nm" if fmt == ".xtc" else "Å",
        sha256={
            key: file_sha256(path)
            for key, path in dict(
                topology=config.topology_path,
                trajectory=config.trajectory_path,
                output_trajectory=trajectory,
                output_structure=structure,
                frames=root / "frames.csv",
            ).items()
        },
    )
    (root / "atom_map.json").write_text(
        json.dumps(payload, allow_nan=False), encoding="utf8"
    )

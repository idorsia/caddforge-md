"""Retain native DCD clocks without using MDTraj's synthetic frame ordinals."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any


def dcd_clock(reader: Any) -> dict[str, float | int]:
    """Return the CHARMM DCD writer arguments in MDAnalysis units."""
    dcd = reader._file
    header = dcd.header
    path = Path(reader.filename)
    with path.open("rb") as source:
        marker = source.read(4)
        order = "little" if int.from_bytes(marker, "little") == 84 else "big"
        if int.from_bytes(marker, order) != 84 or source.read(4) != b"CORD":
            raise ValueError("Unsupported DCD header")
        declared = int.from_bytes(source.read(4), order)
    size = dcd._header_size + dcd._firstframesize + (len(reader) - 1) * dcd._framesize
    if declared != len(reader) or size != path.stat().st_size:
        raise ValueError("DCD frame count or file size disagrees with header")
    options = dict(
        dt=float(reader.dt), istart=int(header["istart"]), nsavc=int(header["nsavc"])
    )
    if options["nsavc"] <= 0 or not math.isfinite(options["dt"]) or options["dt"] <= 0:
        raise ValueError("Unknown DCD frame spacing")
    return options


def restore_time(trajectory: Any, path: Path) -> None:
    """Use the same DCD time model as the centering workflow."""
    if path.suffix.lower() != ".dcd":
        return
    import numpy as np
    from MDAnalysis.coordinates.DCD import DCDReader

    with DCDReader(str(path)) as reader:
        if len(reader) != trajectory.n_frames or reader.n_atoms != trajectory.n_atoms:
            raise ValueError("DCD dimensions disagree between readers")
        clock = dcd_clock(reader)
        trajectory.time = (
            np.arange(len(reader)) + clock["istart"] / clock["nsavc"]
        ) * clock["dt"]


def verify_xtc(path: Path, frames: int) -> None:
    """Reject a partial trailing frame even if the reader omits it from the index."""
    from MDAnalysis.lib.formats.libmdaxdr import XTCFile

    if frames < 1:
        raise ValueError("Expected XTC frames")
    with XTCFile(str(path), "r") as source:
        source.seek(frames - 1)
        source.read()
        if source._bytes_tell() != path.stat().st_size:
            raise ValueError("Incomplete XTC frame or unexpected trailing data")


def converted_clock(reader: Any) -> dict[str, float | int]:
    """Encode a regular XTC clock as a DCD indexing clock without resampling."""
    from fractions import Fraction

    if len(reader) < 2:
        raise ValueError("DCD conversion needs a measurable time interval")
    first, last = reader[0].time, reader[-1].time
    dt = (last - first) / (len(reader) - 1)
    if not math.isfinite(first) or not math.isfinite(dt) or dt <= 0:
        raise ValueError("DCD conversion requires increasing time")
    ratio = Fraction(float(first / dt)).limit_denominator(1000000)
    if abs(ratio.numerator) + ratio.denominator * (len(reader) - 1) >= 2**31:
        raise ValueError("DCD clock exceeds integer range")
    import numpy as np

    previous = -math.inf
    for index, ts in enumerate(reader):
        # Only accept timestamps recoverable at the recorded XTC precision.
        expected = (index + float(ratio)) * dt
        if (
            not previous < ts.time
            or not math.isfinite(ts.time)
            or np.float32(expected) != np.float32(ts.time)
        ):
            raise ValueError("Irregular clock cannot be represented in DCD")
        previous = ts.time
    return dict(dt=dt, istart=ratio.numerator, nsavc=ratio.denominator)


def selected_steps(path: Path, selected: Any) -> list[int]:
    """Require an unambiguous clock for portable results carrying physical times."""
    import MDAnalysis as mda
    import numpy as np

    if not selected.known_clock:
        raise ValueError(
            "Unknown trajectory clock. Portable selection needs increasing source time."
        )
    if not np.isfinite(selected.trajectory.xyz).all():
        raise ValueError("Nonfinite coordinates in selected frames")
    with mda.coordinates.core.reader(str(path)) as reader:
        if path.suffix.lower() == ".dcd":
            clock = dcd_clock(reader)
            return [
                int(clock["istart"] + i * clock["nsavc"])
                for i in selected.original_indices
            ]
        return [int(reader[i].data["step"]) for i in selected.original_indices]


def write_selected_xtc(path: Path, trajectory: Any, steps: list[int]) -> None:
    """Preserve the source simulation steps instead of writing frame ordinals."""
    import numpy as np
    from mdtraj.formats import XTCTrajectoryFile

    encoded = np.asarray(trajectory.time, dtype=np.float32)
    if not np.isfinite(encoded).all() or np.any(np.diff(encoded) == 0):
        raise ValueError("XTC precision cannot preserve the selected clock")
    with XTCTrajectoryFile(str(path), "w") as writer:
        writer.write(
            trajectory.xyz,
            time=encoded,
            step=np.asarray(steps, dtype=np.int32),
            box=trajectory.unitcell_vectors,
        )
    with XTCTrajectoryFile(str(path), "r") as reader:
        for i, step in enumerate(steps):
            xyz, times, read_steps, _ = reader.read(n_frames=1)
            if (
                read_steps[0] != step
                or times[0] != np.float32(trajectory.time[i])
                or not np.allclose(xyz[0], trajectory.xyz[i], rtol=0, atol=0.00051)
            ):
                raise ValueError("XTC round trip changed selected coordinates or clock")

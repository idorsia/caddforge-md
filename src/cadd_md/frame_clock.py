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

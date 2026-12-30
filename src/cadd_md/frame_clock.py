"""Retain native DCD clocks without using MDTraj's synthetic frame ordinals."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any


def dcd_clock(reader: Any) -> dict[str, float | int]:
    """Return the CHARMM DCD writer arguments in MDAnalysis units."""
    dcd = reader._file
    _verify_size(dcd, Path(reader.filename))
    header = dcd.header
    options = dict(
        dt=float(reader.dt), istart=int(header["istart"]), nsavc=int(header["nsavc"])
    )
    if options["nsavc"] <= 0 or not math.isfinite(options["dt"]) or options["dt"] <= 0:
        raise ValueError("Unknown DCD frame spacing")
    return options


def _verify_size(dcd: Any, path: Path) -> None:
    """Keep integrity checks independent of physical clock availability."""
    with path.open("rb") as source:
        marker = source.read(4)
        order = "little" if int.from_bytes(marker, "little") == 84 else "big"
        if int.from_bytes(marker, order) != 84 or source.read(4) != b"CORD":
            raise ValueError("Unsupported DCD header")
        declared = int.from_bytes(source.read(4), order)
    size = dcd._header_size + dcd._firstframesize + (dcd.n_frames - 1) * dcd._framesize
    if declared != dcd.n_frames or size != path.stat().st_size:
        raise ValueError("DCD frame count or file size disagrees with header")


def validate_dcd_conversion(path: Path, *, to_xtc: bool) -> None:
    """Reject missing time or a lossy clock before transforming coordinates."""
    from MDAnalysis.lib.formats.libdcd import DCDFile
    from MDAnalysis.units import convert
    import numpy as np

    with DCDFile(str(path)) as source:
        _verify_size(source, path)
        header = source.header
        delta = convert(header["delta"], "AKMA", "ps")
        if header["nsavc"] <= 0 or not math.isfinite(delta) or delta <= 0:
            raise ValueError("Unknown DCD frame spacing")
        if to_xtc:
            previous = -math.inf
            for i in range(source.n_frames):
                step = header["istart"] + i * header["nsavc"]
                time = np.float32(step * delta)
                if (
                    not np.isfinite(time)
                    or time <= previous
                    or not -(2**31) <= step < 2**31
                ):
                    raise ValueError("XTC precision cannot preserve the DCD clock")
                previous = time


def restore_time(trajectory: Any, path: Path) -> None:
    """Recover CHARMM DCD time or mark an absent clock explicitly."""
    if path.suffix.lower() != ".dcd":
        return
    import numpy as np
    from MDAnalysis.lib.formats.libdcd import DCDFile
    from MDAnalysis.units import convert

    with DCDFile(str(path)) as source:
        _verify_size(source, path)
        header = source.header
        if (
            source.n_frames != trajectory.n_frames
            or header["natoms"] != trajectory.n_atoms
        ):
            raise ValueError("DCD dimensions disagree between readers")
        delta = convert(header["delta"], "AKMA", "ps")
        if header["nsavc"] <= 0 or not math.isfinite(delta) or delta <= 0:
            trajectory.time = np.full(source.n_frames, np.nan)
            return
        trajectory.time = (
            np.arange(source.n_frames, dtype=float) * header["nsavc"] + header["istart"]
        ) * delta


def save_selection(path: Path, trajectory: Any, source: Path, selection: Any) -> None:
    """Keep strided DCD clocks and cells when writing standalone selections."""
    if path.suffix.lower() == ".xtc" and source.suffix.lower() == ".dcd":
        steps = selected_steps(source, selection)
        write_selected_xtc(path, trajectory, steps)
        return
    if path.suffix.lower() != ".dcd":
        trajectory.save(str(path))
        return
    import MDAnalysis as mda

    if (
        not selection.known_clock
        or selection.original_indices[1] < selection.original_indices[0]
    ):
        # Preserve missing time instead of substituting the writer's default 1 ps.
        clock = dict(dt=0.0, istart=0, nsavc=1)
    elif source.suffix.lower() == ".dcd":
        with mda.coordinates.DCD.DCDReader(str(source)) as reader:
            clock = dcd_clock(reader)
        first, second = selection.original_indices[:2]
        stride = second - first
        clock["istart"] += first * clock["nsavc"]
        clock["nsavc"] *= stride
        clock["dt"] *= stride
    else:
        from types import SimpleNamespace

        clock = converted_clock(
            [SimpleNamespace(time=float(t)) for t in trajectory.time]
        )
    output = mda.Universe.empty(trajectory.n_atoms, trajectory=True)
    with mda.Writer(str(path), trajectory.n_atoms, **clock) as writer:
        for i, xyz in enumerate(trajectory.xyz):
            output.atoms.positions = xyz * 10
            if trajectory.unitcell_lengths is not None:
                output.dimensions = [
                    *(trajectory.unitcell_lengths[i] * 10),
                    *trajectory.unitcell_angles[i],
                ]
            writer.write(output.atoms)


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
    first, last = float(reader[0].time), float(reader[-1].time)
    dt = (last - first) / (len(reader) - 1)
    if not math.isfinite(first) or not math.isfinite(dt) or dt <= 0:
        raise ValueError("DCD conversion requires increasing time")
    import numpy as np

    # Fit the first and last *unrounded* timestamp jointly. Each stored
    # float32 observation clips the feasible polygon by two half-planes.
    # Use offsets around the endpoint line for large absolute time origins.
    def bounds(value: float) -> tuple[float, float]:
        t = np.float32(value)
        return (
            (float(np.nextafter(t, np.float32(-np.inf))) - value) / 2,
            (float(np.nextafter(t, np.float32(np.inf))) - value) / 2,
        )

    left, right = bounds(first)
    bottom, top = bounds(last)
    polygon = [(left, bottom), (right, bottom), (right, top), (left, top)]
    previous = -math.inf
    for index, ts in enumerate(reader):
        value = float(ts.time)
        if not math.isfinite(value) or value <= previous:
            raise ValueError("Irregular clock cannot be represented in DCD")
        previous = value
        if index in (0, len(reader) - 1):
            continue
        weight = index / (len(reader) - 1)
        offset = value - (first + index * dt)
        for direction, limit in zip((-1, 1), bounds(value)):
            clipped = []
            x, y = polygon[-1]
            prior = direction * ((1 - weight) * x + weight * y - offset - limit)
            for u, v in polygon:
                current = direction * ((1 - weight) * u + weight * v - offset - limit)
                if (prior < 0) != (current < 0):
                    fraction = prior / (prior - current)
                    clipped.append((x + fraction * (u - x), y + fraction * (v - y)))
                if current < 0:
                    clipped.append((u, v))
                x, y, prior = u, v, current
            if not clipped:
                raise ValueError("Irregular clock cannot be represented in DCD")
            polygon = clipped
    # DCD represents the epoch in integer integration steps. Choose a
    # rational inside the polygon's range of epoch/spacing ratios, then
    # intersect that line with the polygon to refit the spacing.
    n = len(reader) - 1
    # Prefer the observed spacing, especially when it approaches one ULP.
    budget = int((2**31 - 1) / (abs(first / dt) + n))
    if budget >= 1:
        observed = Fraction(first / dt).limit_denominator(budget)
        if all(
            np.float32((i + float(observed)) * dt) == np.float32(ts.time)
            for i, ts in enumerate(reader)
        ):
            return dict(dt=dt, istart=observed.numerator, nsavc=observed.denominator)
    ratios = [
        (first + x) / (dt + (y - x) / n)
        for x, y in polygon
        if dt + (y - x) / n > 0
    ]
    if not ratios:
        raise ValueError("Unrepresentable DCD clock")
    middle = (min(ratios) + max(ratios)) / 2
    max_denominator = int((2**31 - 1) / (abs(middle) + n))
    if max_denominator < 1:
        raise ValueError("DCD clock exceeds integer range")
    ratio = Fraction(middle).limit_denominator(max_denominator)
    r = float(ratio)
    spacing = []
    x, y = polygon[-1]
    prior = (first - r * dt) + x - r * (y - x) / n
    for u, v in polygon:
        current = (first - r * dt) + u - r * (v - u) / n
        if current == 0:
            spacing.append(dt + (v - u) / n)
        if (prior < 0) != (current < 0):
            fraction = prior / (prior - current)
            spacing.append(dt + ((y - x) + fraction * ((v - u) - (y - x))) / n)
        x, y, prior = u, v, current
    if not spacing:
        raise ValueError("Irregular or unrepresentable DCD clock")
    dt = (min(spacing) + max(spacing)) / 2
    for i, ts in enumerate(reader):
        if np.float32((i + float(ratio)) * dt) != np.float32(ts.time):
            raise ValueError("Irregular or unrepresentable DCD clock")
    return dict(dt=dt, istart=ratio.numerator, nsavc=ratio.denominator)


def selected_steps(path: Path, selected: Any, member: dict[str, Any] | None = None) -> list[int]:
    """Require an unambiguous clock for portable results carrying physical times."""
    import MDAnalysis as mda
    import numpy as np

    if not selected.known_clock:
        raise ValueError(
            "Unknown trajectory clock. Portable selection needs increasing source time."
        )
    if not np.isfinite(selected.trajectory.xyz).all():
        raise ValueError("Nonfinite coordinates in selected frames")
    if member and ("step_map" in member or "interval_steps" in member):
        from .host_lineage import issued_step
        return [issued_step(member,i) for i in selected.original_indices]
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

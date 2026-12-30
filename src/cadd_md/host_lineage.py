"""Compose zero-based frame and atom identities across Host transformations."""

from __future__ import annotations
from typing import Any


def original(member: dict[str, Any], field: str, index: int) -> int:
    ranges = member.get(field)
    if not ranges:
        return index
    for start, stop, first, stride in ranges:
        if start <= index < stop:
            return first + (index - start) * stride
    raise ValueError("Missing original index")


def compact(values: list[int]) -> list[list[int]]:
    """Encode consecutive arithmetic runs without expanding regular selections."""
    runs = []
    for index, value in enumerate(values):
        if runs:
            start, _, first, stride = runs[-1]
            if index == start + 1 or value == first + (index - start) * stride:
                runs[-1][1] = index + 1
                if index == start + 1:
                    runs[-1][3] = value - first
                continue
        runs.append([index, index + 1, value, 1])
    return runs


def lineage(
    record: dict[str, Any], parent: dict[str, Any], inputs: dict[str, Any]
) -> dict[str, Any]:
    """Propagate production time, sampling semantics and the original input digests."""
    info = parent.get("member", {})
    member = {
        key: info[key]
        for key in (
            "replica",
            "sampling_semantics",
            "frame_time_segments",
            "segment_start_frames",
            "source_frame_map",
        )
        if key in info
    }
    member["root_inputs"] = info.get("root_inputs", inputs)
    member["root_job"] = info.get("root_job", parent.get("job"))
    atoms = record.get("source_atoms") or [a["source_index"] for a in record["atoms"]]
    member["source_atom_map"] = compact(
        [original(info, "source_atom_map", i) for i in atoms]
    )
    for rep in record.get("representatives", []):
        rep["original_frame"] = original(info, "source_frame_map", rep["source_frame"])
    if "source_frames" in record:
        frames = record["source_frames"]
        member["source_frame_map"] = compact(
            [original(info, "source_frame_map", i) for i in frames]
        )
        segments = []
        for s in info.get("frame_time_segments", []):
            indices = [
                i
                for i, f in enumerate(frames)
                if s["first_frame"] <= f < s["stop_frame"]
            ]
            if not indices:
                continue
            start = indices[0]
            stride = frames[start + 1] - frames[start] if len(indices) > 1 else 1
            segments.append(
                dict(
                    first_frame=start,
                    stop_frame=indices[-1] + 1,
                    first_time_ps=s["first_time_ps"]
                    + (frames[start] - s["first_frame"]) * s["interval_ps"],
                    interval_ps=stride * s["interval_ps"],
                )
            )
        member["frame_time_segments"] = segments
        member["segment_start_frames"] = [s["first_frame"] for s in segments]
    return member

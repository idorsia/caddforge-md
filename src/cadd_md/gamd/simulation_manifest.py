"""Exact GaMD topology/frame contracts for reusable trajectory analysis."""

from __future__ import annotations

import json
from pathlib import Path

from caddforge.core.execution import load_result_for_job
from caddforge.core.filesystem import atomic_write_json
from caddforge.core.job import JobStatus


def replica_manifest(work: Path, job, record: dict) -> Path:
    interval_steps = round(record["report_interval_ps"] * 1000 / record["timestep_fs"])
    offset, previous, boundaries = 0, None, []
    for chunk in record["chunks"]:
        frames = chunk.get("frames", 0)
        if not frames:
            continue
        attempt = chunk.get("execution_attempt")
        if offset == 0 or (attempt is not None and attempt != previous):
            boundaries.append(offset)
        previous = attempt
        offset += frames
    source = {
        "id": f"replica_{record['replica_index']}",
        "source_job_id": job.id,
        "topology_path": str(work / "preparation/topology.json"),
        "trajectory_path": str(work / "simulation" / record["trajectory"]),
        "trajectory_format": record.get(
            "trajectory_format", Path(record["trajectory"]).suffix[1:]
        ),
        "sampling_semantics": "biased",
        "first_step":record["production_start_step"]+interval_steps,
        "interval_steps":interval_steps,
        "frame_time_segments": [
            {
                "first_frame": 0,
                "stop_frame": offset,
                "first_time_ps": (record["production_start_step"] + interval_steps)
                * record["timestep_fs"]
                / 1000,
                "interval_ps": record["report_interval_ps"],
            }
        ],
        "segment_start_frames": boundaries,
    }
    path = work / "simulation-manifest.json"
    atomic_write_json(
        path, {"version": 1, "job_id": job.id, "sources": [source], "replicas": 1}
    )
    return path


def ensemble_manifest(work: Path, job, children) -> Path:
    sources, outcomes, unavailable = [], [], []
    for child in children:
        result = load_result_for_job(child)
        outcomes.append(
            {
                "job_id": child.id,
                "status": result.status.value if result else "UNAVAILABLE",
            }
        )
        if (
            result
            and result.status == JobStatus.COMPLETED
            and result.paths.get("simulation_manifest")
        ):
            path = Path(result.paths["simulation_manifest"])
            if (
                not path.resolve().is_relative_to(Path(job.run_directory).resolve())
                or path.stat().st_size > 16 * 1024 * 1024
            ):
                raise ValueError("Invalid child simulation manifest")
            payload = json.loads(path.read_text())
            if payload.get("version") != 1:
                raise ValueError("Unsupported child simulation manifest")
            sources.extend(payload["sources"])
        elif result and result.status == JobStatus.COMPLETED:
            unavailable.append(child.id)
    path = work / "simulation-manifest.json"
    atomic_write_json(
        path,
        {
            "version": 1,
            "job_id": job.id,
            "sources": sources,
            "outcomes": outcomes,
            "unavailable_sources": unavailable,
            "replicas": len(children),
        },
    )
    return path

"""Publish verified replica members and portable source links in the worker."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any
from zipfile import ZIP_DEFLATED, ZipFile

from caddforge.core import Job, JobStatus, Result
from caddforge.core.filesystem import atomic_write_json, copy_verified, file_sha256


def _openbpmd(result: Result, root: Path) -> list[dict[str, Any]]:
    from .openbpmd.scoring import verify_replica

    runtime = json.loads(Path(result.paths["runtime_summary"]).read_text())
    summary = json.loads(Path(result.paths["results_json"]).read_text())
    topology = Path(result.paths["preparation_dir"]) / "solvated.prm7"
    if file_sha256(topology) != runtime["input_sha256"]["parameters"]:
        raise ValueError("Unverified OpenBPMD topology")
    top = root / "openbpmd.prmtop"
    copy_verified(topology, top)
    sources = []
    for i in range(summary["nreps"]):
        directory = Path(result.paths["simulation_output_dir"]) / f"rep_{i}"
        record = verify_replica(directory)
        interval = runtime["trajectory_interval_steps"]
        steps = record["frame_steps"]
        if not steps or steps != [interval * (j + 2) for j in range(len(steps))]:
            raise ValueError("Missing scored frames")
        dt = interval * record["timestep_ps"]
        sources.append(
            dict(
                id=f"rep_{i}",
                topology_path=str(top),
                trajectory_path=str(directory / "trj.dcd"),
                scores_path=str(directory / "bpm_results.csv"),
                score_frame_origin=1,
                score_units=record["score_units"],
                trajectory_format="dcd",
                sampling_semantics="biased",
                first_step=interval,
                interval_steps=interval,
                frame_time_segments=[
                    dict(
                        first_frame=0,
                        stop_frame=len(steps) + 1,
                        first_time_ps=dt,
                        interval_ps=dt,
                    )
                ],
            )
        )
    return sources


def simulations(job: Job, result: Result, root: Path) -> None:
    """Resolve only producer-recorded pairs. Never match files by coordinates."""
    if job.tool_name == "openbpmd":
        if result.status != JobStatus.COMPLETED:
            return
        sources = _openbpmd(result, root)
    elif "simulation_manifest" in result.paths:
        sources = json.loads(Path(result.paths["simulation_manifest"]).read_text())[
            "sources"
        ]
    else:
        return
    members = {}
    for i, source in enumerate(sources):
        fields = {k: v for k, v in source.items() if not k.endswith("_path")}
        fields.update(
            replica=source["id"],
            time_unit="ps",
            coordinate_unit="nm"
            if source["trajectory_format"] == "xtc"
            else "angstrom",
            frame_origin=0,
        )
        for name in ("topology", "trajectory", "scores"):
            if name + "_path" not in source:
                continue
            path = Path(source[name + "_path"]).resolve()
            if (
                Path(job.run_directory).resolve() not in path.parents
                or not path.is_file()
            ):
                raise ValueError("Unowned or unavailable trajectory member")
            key = f"{name}.{i}"
            result.paths[key] = path
            members[key] = {**fields, "port": name, "sha256": file_sha256(path)}
    for key in ("topology", "trajectory"):
        result.paths.pop(key, None)
    result.extra["host_members"] = members
    target = root / "host-simulation.json"
    atomic_write_json(
        target, dict(version=1, job=job.id, status=result.status.value, members=members)
    )
    result.paths["simulation_manifest"] = target


def publish(job: Job, result: Result) -> None:
    root = Path(job.run_directory) / "results"
    root.mkdir(exist_ok=True)
    sources = job.metadata.get("host_sources", {})
    if job.tool_name in {"openbpmd", "gamd", "plain-md"}:
        simulations(job, result, root)
    elif (
        job.tool_name == "trajectory-analysis" and result.status == JobStatus.COMPLETED
    ):
        directory = Path(result.paths["analysis_dir"])
        path = root / "analysis.zip"
        with ZipFile(path, "w", compression=ZIP_DEFLATED) as archive:
            for table in sorted(directory.glob("*/*.csv")):
                archive.write(table, str(table.relative_to(directory)))
            archive.writestr(
                "sources.json",
                json.dumps(
                    dict(inputs=job.metadata["host_input_sha256"], sources=sources)
                ),
            )
        result.paths["analysis_tables"] = path
    elif job.tool_name in {"grand", "inducia"}:
        grand = job.tool_name == "grand"
        pocket = "representative_pocket_complex" if grand else "best_complex"
        key = "pocket_manifest" if grand else "best_pocket_manifest"
        ligand = "representative_ligand" if grand else "best_ligand"
        files = {
            k: file_sha256(Path(result.paths[k]))
            for k in (pocket, key, ligand)
            if k in result.paths and Path(result.paths[k]).is_file()
        }
        manifest = (
            json.loads(Path(result.paths[key]).read_text()) if key in files else {}
        )
        verified = (
            len(files) == 3
            and manifest["complex_sha256"] == files[pocket]
            and result.status == JobStatus.COMPLETED
        )
        record = root / "host-pocket.json"
        atomic_write_json(
            record,
            dict(
                version=1,
                job=job.id,
                inputs=job.metadata["host_input_sha256"],
                selection=manifest,
                review=job.metadata["host_preparation"],
                files=files,
                unit="angstrom",
                status="verified" if verified else "partial",
            ),
        )
        result.paths["pocket_identity"] = record
    elif job.tool_name in {
        "extract-frames",
        "cluster-representative",
        "center-and-align",
    }:
        for key in ("selection", "atom_map"):
            if key in result.paths:
                path = Path(result.paths[key])
                record = json.loads(path.read_text())
                record.update(
                    source_assets=job.metadata["host_input_sha256"],
                    source_producers=sources,
                )
                atomic_write_json(path, record)

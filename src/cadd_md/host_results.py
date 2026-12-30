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
    target = root / "host-stability.json"
    copy_verified(Path(result.paths["results_json"]), target)
    result.paths["host_stability"] = target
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
            members[key] = {
                **fields,
                "port": "host_" + name if name != "scores" else name,
                "sha256": file_sha256(path),
            }
    result.extra["host_members"] = members
    target = root / "host-simulation.json"
    atomic_write_json(
        target, dict(version=1, job=job.id, status=result.status.value, members=members)
    )
    result.paths["host_simulation"] = target


def _matched_ligand(manifest: dict[str, Any], pocket: Path, ligand: Path) -> bool:
    """Require a complete source-to-SDF bijection in the recorded pocket view."""
    from math import dist
    from rdkit import Chem
    from .grand.pocket import PocketManifest
    from .openbpmd.input_policy import _validate_export_mapping
    from .structure_contract import read_pdb

    try:
        data = PocketManifest.model_validate(manifest)
        mapping = data.ligand_atom_mapping or {}
        if not data.ligand_template_sha256 or data.ligand_sha256 != file_sha256(ligand):
            return False
        structure = read_pdb(pocket)
        _validate_export_mapping(structure, data.structure)
        atoms = {atom.serial: atom for atom in structure.atoms}
        (mol,) = Chem.SDMolSupplier(str(ligand), removeHs=False)
        if (
            mol is None
            or not mol.GetConformer().Is3D()
            or data.structure.source_frame is None
        ):
            return False
        if (
            set(mapping) != set(data.selection.ligand_atom_indices)
            or len(mapping) != mol.GetNumAtoms()
            or set(mapping.values()) != set(range(mol.GetNumAtoms()))
        ):
            return False
        for index, target in mapping.items():
            atom = atoms[data.structure.export_atoms[index]]
            if (
                atom.identity.element.lower()
                != mol.GetAtomWithIdx(target).GetSymbol().lower()
                or not dist(atom.xyz, tuple(mol.GetConformer().GetAtomPosition(target)))
                <= 0.002
            ):
                return False
        return True
    except (ValueError, KeyError, RuntimeError, OSError):
        return False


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
                import csv
                from io import TextIOWrapper
                from .host_lineage import original

                entries = [
                    (p or {}).get("member", {}) for p in sources.get("sources", [])
                ]
                info = next(
                    (
                        v
                        for i, v in enumerate(entries)
                        if v.get("replica", f"source_{i}") == table.parent.name
                    ),
                    {},
                )
                with (
                    table.open(newline="") as source,
                    archive.open(str(table.relative_to(directory)), "w") as raw,
                    TextIOWrapper(raw, newline="") as target,
                ):
                    reader = csv.DictReader(source)
                    fields = reader.fieldnames or []
                    with_frame = "source_frame" in fields
                    with_atom = "atom_index" in fields
                    writer = csv.DictWriter(
                        target,
                        fields
                        + (["original_frame"] if with_frame else [])
                        + (["original_atom"] if with_atom else []),
                    )
                    writer.writeheader()
                    for row in reader:
                        if with_frame:
                            row["original_frame"] = original(
                                info, "source_frame_map", int(row["source_frame"])
                            )
                        if with_atom:
                            row["original_atom"] = original(
                                info, "source_atom_map", int(row["atom_index"])
                            )
                        writer.writerow(row)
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
        binding = job.metadata["host_preparation"].get("binding", {})
        template = manifest.get("ligand_template_sha256")
        verified = (
            (
                not grand
                or (
                    template
                    and template == binding.get("resolved_ligand_sha256")
                    and [binding.get("template_sha256")]
                    == job.metadata["host_input_sha256"].get("ligand_template")
                )
            )
            and len(files) == 3
            and manifest.get("complex_sha256") == files[pocket]
            and (grand or result.metrics.get("best_pose_id") not in (None, "", "NA"))
            and _matched_ligand(
                manifest, Path(result.paths[pocket]), Path(result.paths[ligand])
            )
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
                pose_id=result.metrics.get("best_pose_id"),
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
                from .host_lineage import lineage

                parent = sources.get("trajectory", [None])[0] or {}
                member = lineage(record, parent, job.metadata["host_input_sha256"])
                record["lineage"] = member
                result.extra["host_members"] = {
                    p: dict(member, port=p)
                    for p in ("output_structure", "output_trajectory")
                    if p in result.paths
                }
                record.update(
                    source_assets=job.metadata["host_input_sha256"],
                    source_producers=sources,
                )
                atomic_write_json(path, record)

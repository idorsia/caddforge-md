"""Lightweight manifest adapters; HTTP handlers never perform scientific analysis."""

from __future__ import annotations

import json
from pathlib import Path

from .rmsf import ResidueLocation, residue_rmsf_series


def analysis_draft(job, result) -> dict:
    """Pair only the producer's exact committed artifacts, including repeats."""
    if result is None or not result.paths.get("simulation_manifest"):
        raise ValueError(
            "This legacy simulation has no exact topology/trajectory manifest. Create an analysis job and supply explicit topology/trajectory pairs."
        )
    path = Path(result.paths["simulation_manifest"]).resolve()
    root = Path(job.run_directory).resolve()
    if root not in path.parents or path.stat().st_size > 8 * 1024 * 1024:
        raise ValueError("Invalid simulation manifest")
    manifest = json.loads(path.read_text())
    if manifest.get("version") != 1:
        raise ValueError("Unsupported scientific manifest version")
    if manifest.get("unavailable_sources"):
        raise ValueError(
            "Some completed replicas lack an exact topology/trajectory manifest. Create an analysis job with explicitly selected topology/trajectory pairs; no subset was chosen automatically."
        )
    sources = manifest.get("sources", [])
    if len(sources) > 500:
        raise ValueError(
            "This ensemble exceeds the 500-source analysis limit. Create separate analysis jobs with explicitly selected topology/trajectory pairs."
        )
    if not sources:
        raise ValueError(
            "No successfully published simulation trajectories are available"
        )
    for source in sources:
        for key in ("topology_path", "trajectory_path", "state_data_path"):
            if source.get(key):
                source_path = Path(source[key]).resolve()
                if root not in source_path.parents or not source_path.is_file():
                    raise ValueError(
                        f"The recorded {key} is missing or outside this workflow"
                    )
    return {
        "sources": sources,
        "source_job_ids": [job.id],
        "job_name": f"Analyze {job.metadata.get('job_name', job.id)}",
    }


def analysis_view(job, result) -> dict:
    if result is None:
        return {"kind": "metrics"}
    path = Path(result.paths["analysis_manifest"]).resolve()
    root = Path(job.run_directory).resolve()
    if root not in path.parents or path.stat().st_size > 8 * 1024 * 1024:
        raise ValueError("Invalid analysis manifest")
    manifest = json.loads(path.read_text())
    if manifest.get("version") != 1:
        raise ValueError("Unsupported scientific manifest version")
    directory = path.parent
    series = []
    warnings = []
    residue_cache = {}
    for item in manifest.get("series", []):
        # Older committed previews use atom indices. Adapt only recorded metadata;
        # never reopen source simulations or edit a completed analysis on GET.
        if item.get("x_label") == "Atom index" and item.get("y_label") == "RMSF":
            provenance = (directory / item["csv"]).parent / "provenance.json"
            try:
                provenance = provenance.resolve()
                if (
                    root not in provenance.parents
                    or provenance.stat().st_size > 8 * 1024 * 1024
                ):
                    raise ValueError("Invalid residue mapping")
                if provenance not in residue_cache:
                    recorded = json.loads(provenance.read_text())
                    residue_cache[provenance] = {
                        atom["source_index"]: ResidueLocation(
                            atom["source_residue_number"], atom["source_chain_index"]
                        )
                        for atom in recorded["preview_atom_mapping"]
                    }
                series.extend(residue_rmsf_series(item, residue_cache[provenance]))
                continue
            except (OSError, ValueError, KeyError, TypeError):
                warnings.append(
                    f"{item['label']}: this legacy RMSF preview lacks a complete residue mapping; "
                    "the atom-index axis is retained. Rerun trajectory analysis to obtain residue-number plots; "
                    "the simulation does not need to be rerun."
                )
        series.append(item)
    trajectories = manifest.get("trajectories", [])
    for item in series:
        item["csv"] = str(directory / item["csv"])
    for item in trajectories:
        for key in ("topology", "coordinates"):
            item[key] = str(directory / item[key])
    return {
        "kind": "metrics",
        "series": series,
        "trajectories": trajectories,
        "warnings": [
            *(["These structural measurements describe biased simulation samples; no reweighting is applied."] if "biased" in manifest.get("sampling_semantics", {}).values() else []),
            *warnings,
            "Replicas and restart segments are analyzed separately. RMSF uses each segment’s aligned mean. Preview bond orders are unspecified.",
        ],
    }

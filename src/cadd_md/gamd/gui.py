"""Lightweight GaMD workbench contracts and committed-artifact adapters."""

from __future__ import annotations

import csv
import json
from pathlib import Path

from caddforge.core.filesystem import file_sha256
from caddforge.core.job import JobStatus
from caddforge.gui import (
    GuiEditorSpec,
    GuiFieldGroup,
    GuiInputChoiceSpec,
    GuiResultActionSpec,
    GuiResultView,
    GuiToolSpec,
)


def read_record(path: Path) -> dict:
    if path.stat().st_size > 16 * 1024 * 1024:
        raise ValueError("Scientific manifest exceeds the bounded inspection budget")
    return json.loads(path.read_text())


def source_entries(source: Path) -> list[dict]:
    """Resolve declared sources, preserving failed outcomes until explicit selection."""
    source = Path(source)
    if source.suffix.lower() == ".csv":
        if source.stat().st_size > 16 * 1024 * 1024:
            raise ValueError("Replica manifest exceeds the inspection budget")
        with source.open() as handle:
            return list(csv.DictReader(handle))
    payload = read_record(source)
    if "paths" in payload:
        paths = payload["paths"]
        return source_entries(
            Path(paths.get("replicas_manifest") or paths.get("simulation_record") or "")
        )
    if "chunks" not in payload:
        raise ValueError("Source is not a GaMD simulation record")
    return [
        {
            "simulation_record": str(source),
            "replica_index": str(payload["replica_index"]),
            "status": "COMPLETED",
            "job_id": "",
        }
    ]


def analysis_view(job, result):
    if result is None:
        return {"kind": "metrics"}
    path = result.paths.get("gui_analysis_manifest")
    if path and Path(path).is_file():
        return {"kind": "metrics", "view_index": str(path)}
    if path:
        return {
            "kind": "metrics",
            "warnings": [
                "Recorded result views are missing or not fully published. Inspect synchronization, logs and retained scratch; results were not reconstructed."
            ],
        }
    return {
        "kind": "metrics",
        "warnings": [
            "This legacy run has no stored interactive result views. Prepare a separate GaMD analysis from its verified saved artifacts."
        ],
    }


def reanalysis_draft(job, result):
    path = (
        result.paths.get("replicas_manifest")
        or result.paths.get("simulation_record")
        or result.paths.get("selected_replicas")
    )
    if path is None:
        raise ValueError("No declared completed GaMD simulation records are available")
    root = Path(job.run_directory).resolve()
    path = Path(path).resolve()
    if not path.is_relative_to(root):
        raise ValueError("Analysis source escapes its workflow")
    for entry in source_entries(path):
        if entry.get("simulation_record"):
            candidate = Path(entry["simulation_record"]).resolve()
            # An independent analysis can point back to sources through its own
            # declared selected-replicas file; source runs are validated in worker.
            if job.tool_name != "gamd-analysis" and not candidate.is_relative_to(root):
                raise ValueError("Declared simulation record escapes its source job")
    analysis = job_config_analysis(job)
    seed = 1
    report_path = result.paths.get("analysis")
    if (
        report_path
        and Path(report_path).resolve().is_relative_to(root)
        and Path(report_path).is_file()
    ):
        report = read_record(Path(report_path))
        analysis = report.get("analysis_config", analysis)
        seed = report.get("seed", seed)
    return {
        "source_result_path": str(path),
        "replica_indices": None if job.status == JobStatus.COMPLETED else [],
        "source_job_ids": [job.id],
        "analysis": analysis,
        "seed": seed,
        "job_name": f"Analyze {job.metadata.get('job_name') or job.id}",
    }


def job_config_analysis(job):
    path = Path(job.run_directory) / "config.json"
    return read_record(path).get("analysis", {}) if path.is_file() else {}


def trajectory_draft(job, result):
    from cadd_md.trajectory_analysis.gui import analysis_draft

    return analysis_draft(job, result)


def retain_gui_inputs(config, job):
    """Rebind preparation provenance after the host has retained uploaded inputs."""
    from caddforge.config import BaseConfig

    from .workflow import _fingerprint_config

    paths = [
        getattr(config, name)
        for name in type(config).model_fields
        if name not in BaseConfig.model_fields
        and name.endswith("_path")
        and isinstance(getattr(config, name), Path)
    ]
    paths += config.analysis.external_tables
    paths += [
        cv.reference_path for cv in config.analysis.cvs if cv.reference_path is not None
    ]
    job.metadata.update(
        config_fingerprint=_fingerprint_config(config),
        input_sha256={str(p): file_sha256(p) for p in paths},
    )


def new_submission(data, *, state_root):
    if data.get("resume"):
        raise ValueError(
            "Use Resume workflow on the existing job; new submissions do not resume old checkpoints"
        )
    if data.get("mode", "simulate") != "simulate":
        raise ValueError(
            "Use the separate GaMD analysis tool to analyze saved observations"
        )
    return data


def review(config):
    if config.mode == "analyze":
        return {
            "rows": {
                "Operation": "Reweight saved GaMD observations",
                "Dynamics": "None",
                "Replica selection": getattr(config, "replica_indices", None),
            },
            "warnings": [
                "CPU compute is normally appropriate. Source trajectories are staged for analysis; no combined full trajectory is created by this tool."
            ],
        }
    phases = config.phases
    overhead = sum(
        getattr(phases, k)
        for k in (
            "heating_ns",
            "restraint_release_ns",
            "nvt_relaxation_ns",
            "conventional_prep_ns",
            "conventional_statistics_ns",
            "boost_prep_ns",
            "adaptive_ns",
            "fixed_bias_relaxation_ns",
        )
    )
    return {
        "rows": {
            "Production per replica (ns)": config.production_ns,
            "Replicas": config.repeats,
            "Total requested production (ns)": config.production_ns * config.repeats,
            "Additional phases per replica (ns)": overhead,
            "Pilot NPT initial / maximum (ns)": f"{phases.pilot_npt_ns} / {phases.pilot_max_ns}",
            "Preparation model": "Provided Amber topology and coordinates"
            if config.amber_topology_path
            else "ff19SB / GAFF2-AM1BCC / OPC",
            "Coordinate storage": config.coordinate_storage,
            "Analysis": "Diagnostics only"
            if not config.analysis.profiles
            else f"{len(config.analysis.profiles)} configured profiles",
        },
        "warnings": [
            "Compute resources apply to each worker. Local replicas run serially; Slurm replicas are scheduled independently.",
            "Pilot calibration may finish early. No scheduler-wait or whole-workflow wall-time estimate is implied.",
        ],
    }


def tool_specs():
    from cadd_md.preparation_contract import preparation_specs
    editor = GuiEditorSpec(
        "collective-variables",
        "Collective variables",
        "workbench_gamd.js",
        config_fields=("analysis",),
    )
    actions = (
        GuiResultActionSpec(
            "gamd-analysis",
            "GaMD analysis",
            "md/gamd-analysis",
            reanalysis_draft,
            source_statuses=("COMPLETED", "FAILED"),
        ),
        GuiResultActionSpec(
            "analyze-trajectory",
            "Analyze trajectory",
            "md/trajectory-analysis",
            trajectory_draft,
        ),
    )
    return (
        GuiToolSpec(
            "md/gamd",
            "GaMD",
            "Run calibrated Gaussian accelerated MD with independent replicas and exact bias observations.",
            "Molecular dynamics",
            "activity",
            preparations=preparation_specs("gamd"),
            input_choices=(
                GuiInputChoiceSpec(
                    "system",
                    "System input",
                    (
                        GuiFieldGroup("Protein", ("protein_pdb_path",), step="inputs"),
                        GuiFieldGroup(
                            "Protein–ligand complex",
                            (
                                "complex_pdb_path",
                                "ligand_path",
                                "ligand_net_charge",
                                "lig_resname",
                                "ligand_atom_map_path",
                            ),
                            step="inputs",
                        ),
                    ),
                ),
            ),
            groups=(
                GuiFieldGroup(
                    "Protein chemistry",
                    ("protein_states_path", "protein_links_path", "residue_states"),
                    step="inputs",
                    advanced=True,
                    description="State and link records must be supplied together.",
                ),
                GuiFieldGroup(
                    "Prepared Amber inputs",
                    (
                        "amber_topology_path",
                        "amber_coordinates_path",
                        "amber_mapping_path",
                    ),
                    step="inputs",
                    advanced=True,
                    description="Supply all three together, with the original structure and chemistry records above.",
                ),
                GuiFieldGroup(
                    "Production",
                    ("production_ns", "repeats", "temperature_kelvin", "seed"),
                    description="Production duration is per replica; replicas use reproducible independent random streams.",
                ),
                GuiFieldGroup(
                    "Boost method",
                    ("boost_type", "sigma0_total_kcal_mol", "sigma0_dihedral_kcal_mol"),
                ),
                GuiFieldGroup(
                    "Output and recovery",
                    (
                        "coordinate_storage",
                        "trajectory_format",
                        "report_interval_ps",
                        "checkpoint_interval_ps",
                    ),
                    description="Latest three native checkpoints are retained. Trajectory storage retires redundant NPY data only after verified production publication.",
                ),
                GuiFieldGroup(
                    "Calibration and integration",
                    (
                        "phases",
                        "pressure_bar",
                        "timestep_fs",
                        "friction_per_ps",
                        "cutoff_nm",
                        "switch_nm",
                        "ewald_tolerance",
                        "padding_nm",
                        "salt_molar",
                        "averaging_window_ps",
                        "strict_quality",
                        "platform",
                        "precision",
                    ),
                    advanced=True,
                ),
            ),
            editors=(editor,),
            results=(
                GuiResultView("metrics"),
                GuiResultView("timeseries"),
                GuiResultView("table"),
                GuiResultView("images"),
            ),
            analysis_adapter=analysis_view,
            result_actions=actions,
            terminal_diagnostics=True,
            fixed_fields={
                "mode": "simulate",
                "resume": False,
                "source_result_path": None,
            },
            config_preparer=new_submission,
            job_preparer=retain_gui_inputs,
            review_adapter=review,
        ),
        GuiToolSpec(
            "md/gamd-analysis",
            "GaMD analysis",
            "Analyze saved GaMD observations without rerunning dynamics.",
            "Molecular dynamics",
            "activity",
            groups=(
                GuiFieldGroup(
                    "Saved GaMD source", ("source_result_path",), step="inputs"
                ),
                GuiFieldGroup(
                    "Replica selection",
                    ("replica_indices", "seed"),
                    description="Leave selection null for a complete successful ensemble. For a partial run, explicitly enter only the completed replica indices; no subset is chosen automatically.",
                ),
            ),
            editors=(editor,),
            results=(
                GuiResultView("metrics"),
                GuiResultView("timeseries"),
                GuiResultView("table"),
                GuiResultView("images"),
            ),
            analysis_adapter=analysis_view,
            review_adapter=review,
        ),
    )

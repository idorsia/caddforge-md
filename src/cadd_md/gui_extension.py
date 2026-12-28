"""GUI extension manifest for MD tools."""

from __future__ import annotations

import importlib.resources as resources
from importlib import metadata
from pathlib import Path
from urllib.parse import quote

from caddforge.core.job import Job
from caddforge.core.result import Result
from caddforge.gui import (
    GuiFieldGroup,
    GuiNavItem,
    GuiRemoteModule,
    GuiResultActionSpec,
    GuiResultView,
    GuiToolSpec,
)
from fastapi import APIRouter

from .gui_api.openbpmd_api import router as openbpmd_router
from .trajectory_analysis.gui import analysis_draft, analysis_view
from .gamd.gui import tool_specs as gamd_specs
from .fix_structure.gui import tool_spec as fix_structure_spec
from .method_gui import method_specs
from .preparation_contract import preparation_specs
from .forcefield_assets import retain_assets

router = APIRouter()
router.include_router(openbpmd_router)


def openbpmd_analysis(job: Job, result: Result | None) -> dict:
    """Expose the workflow's committed analysis plots without recomputing science."""
    paths = result.paths if result else {}
    directory = paths.get("analysis_dir")
    images = []
    if directory:
        for name, label in (
            ("CompScore", "Composite score"),
            ("PoseScore", "Pose score"),
            ("ContactScore", "Contact score"),
        ):
            path = Path(directory) / f"multi_rep_{name}.png"
            if path.is_file():
                images.append({"path": str(path), "label": label})
    return {"kind": "metrics", "images": images}


class MDGuiExtension:
    """GUI extension manifest for MD tools."""

    tools = gamd_specs() + method_specs() + (
        fix_structure_spec(),
        GuiToolSpec(
            "md/plain-md",
            "Plain MD",
            "Run conventional OpenMM molecular dynamics with independent replicas and exact trajectory provenance.",
            "Molecular dynamics",
            "activity",
            preparations=preparation_specs("plain-md"),
            job_preparer=retain_assets,
            groups=(
                GuiFieldGroup(
                    "System",
                    ("system_pdb_path", "molecule_sdf_paths"),
                    step="inputs",
                    description="Supply the system PDB and optional SDF templates for nonstandard molecules.",
                ),
                GuiFieldGroup(
                    "Checkpoint continuation",
                    ("checkpoint_path", "original_trajectory_path"),
                    step="inputs",
                    advanced=True,
                    description="Use matching preparation, force fields and runtime. Without an original trajectory only new frames are saved. Restart job reuses recorded inputs; select a checkpoint explicitly for continuation.",
                ),
                GuiFieldGroup(
                    "Simulation",
                    (
                        "simulation_time_ns",
                        "repeats",
                        "temperature",
                        "pressure",
                        "seed",
                    ),
                    description="Duration is per replica. Replicas receive independent reproducible seeds.",
                ),
                GuiFieldGroup(
                    "System preparation",
                    ("system_preparation_mode", "nonbonded_cutoff"),
                ),
                GuiFieldGroup(
                    "Solvation",
                    ("ph", "padding", "ionic_strength"),
                    show_when={"system_preparation_mode": "solvate"},
                ),
                GuiFieldGroup(
                    "Prepared system",
                    ("prepared_box_margin",),
                    show_when={"system_preparation_mode": "prepared"},
                    description="Reconstructs a snug orthorhombic periodic box from the supplied coordinates plus this margin; the original PDB box is not retained.",
                ),
                GuiFieldGroup("Pressure coupling", ("barostat", "barostat_frequency")),
                GuiFieldGroup(
                    "Membrane pressure coupling",
                    ("membrane_surface_tension", "membrane_xy_mode", "membrane_z_mode"),
                    show_when={"barostat": "membrane"},
                ),
            ),
            results=(GuiResultView("metrics"),),
            result_actions=(
                GuiResultActionSpec(
                    "analyze-trajectory",
                    "Analyze trajectory",
                    "md/trajectory-analysis",
                    analysis_draft,
                ),
                GuiResultActionSpec(
                    "pose-stability",
                    "Analyze pose stability",
                    "md/pose-stability-analysis",
                    analysis_draft,
                ),
            ),
        ),
        GuiToolSpec(
            "md/pose-stability",
            "Pose stability",
            "Simulate one docked complex with OpenMM. The PDB supplies the pose and the SDF specifies ligand chemistry.",
            "Molecular dynamics",
            "activity",
            groups=(
                GuiFieldGroup(
                    "Docked complex",
                    ("complex_pdb_path", "ligand_path", "lig_resname"),
                    step="inputs",
                ),
                GuiFieldGroup(
                    "Chemistry records",
                    (
                        "ligand_atom_map_path",
                        "protein_states_path",
                        "protein_links_path",
                    ),
                    step="inputs",
                    advanced=True,
                ),
                GuiFieldGroup(
                    "Production",
                    (
                        "simulation_time_ns",
                        "repeats",
                        "seed",
                        "report_interval",
                        "checkpoint_interval",
                    ),
                ),
                GuiFieldGroup(
                    "Preparation",
                    (
                        "ph",
                        "padding",
                        "equilibration",
                        "initial_restraints",
                        "restraint_k",
                    ),
                ),
                GuiFieldGroup(
                    "Scoring",
                    ("analysis_times_ns", "window_fraction", "cutoff_angstrom"),
                ),
                GuiFieldGroup(
                    "Additional measurements",
                    (
                        "site_radius_angstrom",
                        "contact_angstrom",
                        "protein_limit_angstrom",
                        "protein_slope_limit",
                        "symmetry_permutations",
                    ),
                    advanced=True,
                ),
            ),
            results=(
                GuiResultView("metrics"),
                GuiResultView("timeseries"),
                GuiResultView("trajectory"),
            ),
            analysis_adapter=analysis_view,
            result_actions=(
                GuiResultActionSpec(
                    "analyze-trajectory",
                    "Analyze trajectory",
                    "md/trajectory-analysis",
                    analysis_draft,
                ),
            ),
        ),
        GuiToolSpec(
            "md/pose-stability-analysis",
            "Pose stability analysis",
            "Filter docked poses by protein-aligned ligand RMSD. Short-run thresholds are exploratory.",
            "Molecular dynamics",
            "activity",
            groups=(
                GuiFieldGroup(
                    "Trajectory sources",
                    ("sources", "reference_path", "ligand_selection"),
                    step="inputs",
                ),
                GuiFieldGroup(
                    "Pose filter",
                    (
                        "duration_ns",
                        "window_fraction",
                        "cutoff_angstrom",
                        "compare_replicas",
                    ),
                ),
                GuiFieldGroup(
                    "Saved frame range", ("start_frame", "stop_frame", "stride")
                ),
                GuiFieldGroup(
                    "Interactions and quality",
                    (
                        "site_radius_angstrom",
                        "contact_angstrom",
                        "protein_limit_angstrom",
                        "protein_slope_limit",
                        "symmetry_permutations",
                    ),
                ),
                GuiFieldGroup(
                    "Trajectory analysis",
                    (
                        "fit_selection",
                        "rmsd_selection",
                        "rmsf_selection",
                        "reconstruct_pbc",
                        "preview_selection",
                        "preview_max_frames",
                        "preview_max_bytes",
                    ),
                    advanced=True,
                ),
            ),
            results=(
                GuiResultView("metrics"),
                GuiResultView("timeseries"),
                GuiResultView("trajectory"),
            ),
            analysis_adapter=analysis_view,
        ),
        GuiToolSpec(
            "md/trajectory-analysis",
            "Trajectory analysis",
            "Analyze saved trajectories with structural metrics, native thermodynamics and bounded molecular playback.",
            "Molecular dynamics",
            "activity",
            groups=(
                GuiFieldGroup(
                    "Trajectory sources",
                    ("sources", "reference_path"),
                    step="inputs",
                    description="Pair each trajectory with its exact ordered, bonded topology. Analyze trajectory on a simulation result prefills these files.",
                ),
                GuiFieldGroup(
                    "Saved frame range",
                    ("start_frame", "stop_frame", "stride"),
                    description="Zero-based source frames; stop is exclusive. All saved frames are included by default.",
                ),
                GuiFieldGroup(
                    "Structural analysis",
                    (
                        "fit_selection",
                        "rmsd_selection",
                        "rmsf_selection",
                        "reconstruct_pbc",
                    ),
                    description="MDTraj selection syntax. Protein defaults: backbone fit/RMSD to the first selected frame, Cα RMSF around the aligned mean. Nonprotein systems require explicit selections.",
                ),
                GuiFieldGroup(
                    "Playback preview",
                    ("preview_selection", "preview_max_frames", "preview_max_bytes"),
                    description="Preview sampling is independent of analysis stride. Full metrics remain available as CSV.",
                ),
            ),
            results=(GuiResultView("timeseries"), GuiResultView("trajectory")),
            analysis_adapter=analysis_view,
        ),
        GuiToolSpec(
            "md/openbpmd",
            "OpenBPMD",
            "Evaluate binding-pose stability with metadynamics and replicate analysis.",
            "Molecular dynamics",
            "activity",
            preparations=preparation_specs("openbpmd"),
            groups=(
                GuiFieldGroup(
                    "Structures",
                    ("complex_pdb_path", "protein_pdb_path", "ligand_path"),
                    step="inputs",
                ),
                GuiFieldGroup(
                    "Additional inputs",
                    (
                        "openbpmd_script_path",
                        "protein_states_path",
                        "protein_links_path",
                        "structure_manifest_path",
                    ),
                    step="inputs",
                    advanced=True,
                ),
                GuiFieldGroup(
                    "Pose stability",
                    (
                        "nreps",
                        "hill_height",
                        "deposit_interval_ps",
                        "ligand_net_charge",
                    ),
                ),
            ),
            results=(GuiResultView("metrics"), GuiResultView("images")),
            analysis_adapter=openbpmd_analysis,
        ),
    )
    plugin_id = "md"
    display_name = "MD"
    api_version = "v1"
    ui_compat_version = "1"
    nav_items = [
        GuiNavItem(
            path="/md",
            label="MD",
            module="default",
            export="default",
            order=35,
        )
    ]
    remote_modules = [GuiRemoteModule(module="default", export="default")]
    router = router
    frontend_dir = str(resources.files("cadd_md").joinpath("gui_static"))
    remote_entry = "md.js"

    def __init__(self) -> None:
        try:
            version = metadata.version("caddforge-md")
        except metadata.PackageNotFoundError:
            version = "dev"
        static_dir = Path(self.frontend_dir)
        entry_path = static_dir / "md.js"
        cache_buster = "0"
        try:
            cache_buster = str(entry_path.stat().st_mtime_ns)
        except OSError:
            pass
        version_q = quote(version, safe="")
        self.remote_entry = f"md.js?v={version_q}&cb={cache_buster}"

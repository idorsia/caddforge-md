"""Workbench groups for structure preparation and trajectory processing."""

from __future__ import annotations

from typing import Any

from caddforge.gui import GuiFieldGroup, GuiInputChoiceSpec, GuiResultView, GuiToolSpec


def method_specs() -> tuple[GuiToolSpec, ...]:
    """Use native settings and shared inputs, result tables and metrics."""

    from .tool import (
        CenterAndAlignTool,
        ClusterRepresentativeTool,
        ExtractFramesTool,
        GrandTool,
        InduciaTool,
        MinimizeTool,
    )

    def group(
        title: str,
        fields: str,
        description: str = "",
        *,
        inputs: bool = False,
        advanced: bool = False,
        when: dict[str, str] | None = None,
    ) -> GuiFieldGroup:
        return GuiFieldGroup(
            title,
            tuple(fields.split()),
            description=description,
            step="inputs" if inputs else "method",
            advanced=advanced,
            show_when=when or {},
        )

    def spec(
        tool: type,
        title: str,
        description: str,
        *groups: GuiFieldGroup,
        table: str | None = None,
        **kwargs: Any,
    ) -> GuiToolSpec:
        fixed = kwargs.pop("fixed_fields", {})
        for name, field in tool.config_cls.model_fields.items():
            if name.endswith(("_dir_name", "_filename")):
                fixed[name] = field.get_default(call_default_factory=True)
        views = (GuiResultView("metrics"),)
        if table:
            views += (GuiResultView("table", path_key=table),)
        return GuiToolSpec(
            "md/" + tool.name,
            title,
            description,
            "Molecular dynamics",
            "activity",
            groups=groups,
            fixed_fields=fixed,
            results=views,
            backends=("local",),
            **kwargs,
        )

    segment = group(
        "Trajectory segment",
        "topology_path trajectory_path",
        "Supply one topology in trajectory atom order. Matching counts cannot verify order.",
        inputs=True,
    )
    template = group(
        "Optional ligand chemistry",
        "ligand_resname ligand_template_sdf",
        "Use a matching residue name with a single SDF template for ligand export.",
        inputs=True,
    )
    states = group(
        "Protein states and links",
        "protein_states_path protein_links_path residue_states",
        "Supply both repair reports together, or leave both empty.",
        inputs=True,
    )
    return (
        spec(
            CenterAndAlignTool,
            "Center and align",
            "Transform a trajectory and retain its selected atoms in source order.",
            segment,
            group(
                "MDAnalysis selections",
                "center_selection keep_selection align_selection",
                "Use MDAnalysis syntax. Leave alignment empty to skip fitting to frame zero.",
            ),
            group(
                "Periodic boundaries",
                "unwrap center wrap",
                "Unwrapping requires bonds. Independent atoms cannot reconstruct a molecule.",
            ),
            group(
                "Transformation options",
                "center_mode wrap_compound align_weights",
                advanced=True,
            ),
        ),
        spec(
            ExtractFramesTool,
            "Extract frames",
            "Select structures by frame number, time window or slice.",
            segment,
            template,
            group(
                "Frame selection",
                "frame_index last_ns frame_slice",
                "Choose exactly one. Use a zero-based frame, final interval in ns or Python slice with exclusive stop.",
            ),
            group(
                "MDTraj selection",
                "extract_selection write_per_frame_pdbs",
                "Choose the atoms to export. Per-frame PDBs may produce many files.",
            ),
        ),
        spec(
            ClusterRepresentativeTool,
            "Cluster representatives",
            "Select representative frames ranked by cluster population.",
            segment,
            template,
            group(
                "Frame selection",
                "last_ns frame_slice",
                "Choose a final interval in ns or zero-based slice, with exclusive stop.",
            ),
            group(
                "MDTraj selections",
                "cluster_selection extract_selection",
                "Cluster and export selections can differ.",
            ),
            group("Clustering", "distance_threshold_nm n_representatives"),
            table="representatives_csv",
        ),
        spec(
            MinimizeTool,
            "Minimize complex",
            "Relax a ligand in its binding site with explicit mobility and quality criteria.",
            group(
                "Ligand chemistry",
                "ligand_path lig_resname ligand_net_charge ligand_atom_map_path",
                inputs=True,
            ),
            states,
            group(
                "Movable region",
                "mode pocket_radius_angstrom shell_radius_angstrom pocket_residues",
            ),
            group(
                "Restraints and components",
                "backbone_restraint_strength shell_restraint_strength restrain_hydrogens component_mobility constraints metal_sites isolated_ion_residue_indices",
                advanced=True,
            ),
            group(
                "Minimization",
                "tolerance_kj_mol_nm max_iterations constraint_tolerance platform precision cpu_threads",
            ),
            group(
                "Quality criteria",
                "quality_thresholds strict_quality strict_quality_flags",
                advanced=True,
            ),
            input_choices=(
                GuiInputChoiceSpec(
                    "system",
                    "Receptor source",
                    (
                        group(
                            "Complex",
                            "complex_pdb_path amber_topology_path amber_coordinates_path amber_mapping_path",
                            "Supply all three Amber files together or leave them empty. Without them, install AmberTools.",
                            inputs=True,
                        ),
                        group(
                            "Protein",
                            "protein_pdb_path",
                            "Requires AmberTools for system preparation.",
                            inputs=True,
                        ),
                    ),
                ),
            ),
            fixed_fields={"cofactors": []},
        ),
        spec(
            GrandTool,
            "GRAND water sampling",
            "Sample water occupancy in a ligand-centered sphere and select a representative complex.",
            group(
                "Complex and template",
                "complex_pdb_path ligand_template_sdf ligand_resname ligand_atom_map_path",
                inputs=True,
            ),
            states,
            group(
                "Sampling",
                "sphere_radius_angstrom n_ghost_waters initialization_passes max_production_passes",
            ),
            group(
                "Solvent and temperature",
                "nonbonded_cutoff_nm temperature_kelvin ph padding_nm ionic_strength_molar",
                advanced=True,
            ),
            group(
                "Representative selection",
                "ligand_selection align_selection frame_analysis_interval",
            ),
        ),
        spec(
            InduciaTool,
            "Inducia",
            "Prepare, dock and evaluate one query using a template or an automatic search region.",
            group(
                "Mode and inputs",
                "mode receptor_pdb_path query_ligand_sdf_path ligand_resname residue_states",
                inputs=True,
            ),
            group(
                "Template",
                "template_ligand_sdf_path",
                "Template mode only. Clear this file before using Automatic search.",
                inputs=True,
            ),
            group(
                "Automatic search",
                "autobox_ligand_path box_center box_size",
                "Auto mode only. Supply a reference pose or center and size in Å. Clear these fields for template mode.",
                inputs=True,
            ),
            group(
                "Template alignment",
                "phesa clustering clash_detection",
                when={"mode": "template"},
            ),
            group("Docking", "gnina", "Use installed engine files and arguments."),
            group("Water sampling and pose stability", "grand openbpmd", advanced=True),
            group("Local workers", "max_local_workers progress", advanced=True),
            config_preparer=trusted_engines,
        ),
    )


def trusted_engines(settings: dict[str, Any], **kwargs: Any) -> dict[str, Any]:
    """Use installed programs and keep executable and file overrides out of clients."""
    for group, defaults in (
        (
            "gnina",
            {
                "gnina_executable": "gnina",
                "extra_gnina_args": [],
                "cnn_model": None,
                "cnn": None,
            },
        ),
        ("openbpmd", {"openbpmd_script_path": None}),
    ):
        values = settings.get(group, {})
        if not isinstance(values, dict) or any(
            values.get(k, v) != v for k, v in defaults.items()
        ):
            raise ValueError(
                "Use the installed GNINA and OpenBPMD defaults for engine files and arguments"
            )
    return settings

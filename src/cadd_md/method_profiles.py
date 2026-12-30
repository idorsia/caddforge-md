"""Shared setup and portable projections for local structure and trajectory jobs."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from typing import Any

from caddforge.core.molecule_files import iter_sdf_records
from caddforge.host import (
    Capabilities,
    Cardinality,
    HostSpec,
    InputSemantics,
    Item,
)

from .method_gui import trusted_engines
from .portable import inspect, output
from .requirements import requirements

FIELDS = {
    "minimize": (
        "lig_resname",
        "ligand_net_charge",
        "residue_states",
        "isolated_ion_residue_indices",
        "metal_sites",
        "mode",
        "pocket_radius_angstrom",
        "shell_radius_angstrom",
        "pocket_residues",
        "backbone_restraint_strength",
        "shell_restraint_strength",
        "restrain_hydrogens",
        "component_mobility",
        "constraints",
        "tolerance_kj_mol_nm",
        "max_iterations",
        "constraint_tolerance",
        "platform",
        "precision",
        "cpu_threads",
        "quality_thresholds",
        "strict_quality",
        "strict_quality_flags",
    ),
    "extract-frames": (
        "ligand_resname",
        "extract_selection",
        "frame_index",
        "last_ns",
        "frame_slice",
    ),
    "cluster-representative": (
        "ligand_resname",
        "cluster_selection",
        "extract_selection",
        "last_ns",
        "frame_slice",
        "distance_threshold_nm",
        "n_representatives",
    ),
    "grand": (
        "residue_states",
        "ligand_resname",
        "sphere_radius_angstrom",
        "n_ghost_waters",
        "nonbonded_cutoff_nm",
        "temperature_kelvin",
        "initialization_passes",
        "max_production_passes",
        "ph",
        "padding_nm",
        "ionic_strength_molar",
        "ligand_selection",
        "align_selection",
        "frame_analysis_interval",
    ),
    "inducia": (
        "mode",
        "residue_states",
        "box_center",
        "box_size",
        "ligand_resname",
        "max_local_workers",
        "phesa",
        "clustering",
        "clash_detection",
        "gnina",
        "grand",
        "openbpmd",
        "progress",
    ),
}
FORMATS = {
    "complex": ("pdb",),
    "protein": ("pdb",),
    "receptor": ("pdb",),
    "ligand": ("sdf",),
    "query_ligand": ("sdf",),
    "template_ligand": ("sdf",),
    "autobox_ligand": ("sdf",),
    "ligand_template": ("sdf",),
    "ligand_atom_map": ("json",),
    "protein_states": ("json",),
    "protein_links": ("json",),
    "amber_mapping": ("json",),
    "amber_topology": ("prmtop", "parm7"),
    "amber_coordinates": ("inpcrd", "rst7"),
    "trajectory": ("dcd", "xtc"),
    "topology": ("pdb", "prmtop", "parm7", "json"),
}


def inspect_method(
    name: str, value: Path, index: int, settings: dict[str, Any]
) -> Item:
    """Inspect the declared file type before optional scientific preparation."""
    trusted_engines(settings)
    fmt = value.suffix[1:].lower()
    if fmt not in FORMATS[name] or not value.stat().st_size:
        raise ValueError("Missing or unsupported file")
    if name in {"topology", "trajectory"}:
        return inspect(name, value, index, settings)
    if fmt == "sdf":
        records = iter_sdf_records(value)
        if "M  END" not in next(records, "") or next(records, None) is not None:
            raise ValueError("Supply a single ligand record")
    if fmt == "pdb":
        with value.open() as stream:
            models = atoms = 0
            for line in stream:
                models += line.startswith("MODEL ")
                atoms += line.startswith(("ATOM  ", "HETATM"))
            if models > 1 or not atoms:
                raise ValueError("Expected a single populated PDB model")
    return Item(format=fmt, records=(name,))


def structure(key: str, fmt: str = "pdb", optional: bool = False):
    return output(
        key,
        key,
        fmt,
        "structure",
        optional,
        unit="Å",
        coordinate_frame="workflow output",
    )


def outputs(name: str) -> tuple:
    if name == "minimize":
        return (
            structure("minimized_complex"),
            structure("minimized_protein"),
            structure("minimized_ligand", "sdf"),
            *(
                output(k, k, "json", optional=True)
                for k in (
                    "diagnostics",
                    "preparation_summary",
                    "atom_mapping",
                    "structure_manifest",
                    "protein_states",
                    "protein_links",
                )
            ),
            output("output_mapping", "atom identities", "json"),
        )
    if name == "grand":
        return (
            *(
                output(k, k, "json", optional=True)
                for k in (
                    "pocket_identity",
                    "pocket_manifest",
                    "ligand_binding",
                    "trajectory_topology",
                )
            ),
            structure("representative_pocket_complex"),
            structure("representative_complex", optional=True),
            structure("representative_protein"),
            structure("representative_ligand", "sdf"),
        )
    if name == "inducia":
        return (
            output(
                "pocket_identity",
                "Selected ligand and hydrated complex",
                "json",
                optional=True,
            ),
            output("best_pocket_manifest", "Selected pocket", "json", optional=True),
            output("pose_manifest", "Pose identities", "csv", "table"),
            structure("best_complex"),
            structure("best_pocket_complex", optional=True),
            structure("best_protein"),
            structure("best_ligand", "sdf"),
        )
    if name == "extract-frames":
        return (
            structure("output_structure"),
            output(
                "output_trajectory",
                "selected frames",
                "xtc",
                "trajectory",
                True,
                unit="nm",
                records_per_item=Cardinality(2, None),
                topology_port="output_structure",
                coordinate_frame="source",
            ),
            output("selection", "source frames and atoms", "json"),
            structure("ligand_sdf", "sdf", True),
        )
    return (
        structure("complex_structure"),
        output("representative_files", "indexed representative structures", "zip"),
        output("selection", "representative mapping and population", "json"),
        structure("ligand_sdf", "sdf", True),
    )


def configure_methods(*tools: type) -> None:
    """Declare scientific settings and paired sources separately from engine availability."""
    for tool in tools:
        name = tool.name
        tool.host_spec = HostSpec(
            editable=FIELDS[name],
            requirements=requirements(name),
            setup=Capabilities(optional=("workbench.v1",)),
            execution=Capabilities(),
            results=Capabilities(),
        )
        tool.inspect_host_input = staticmethod(inspect_method)
        tool.host_input_ports = tuple(
            replace(
                port,
                semantics=InputSemantics(
                    port.name,
                    FORMATS[port.name],
                    paired_group="segment"
                    if port.name in {"topology", "trajectory"}
                    else None,
                    alternative_group="system"
                    if name == "minimize" and port.name in {"protein", "complex"}
                    else None,
                    constraints=(
                        "Match trajectory atom order. Pair checks count only.",
                    )
                    if port.name in {"trajectory", "topology"}
                    else ("Provide Amber topology, coordinates and mapping together",)
                    if port.name.startswith("amber_")
                    else ("Supply protein states and links together",)
                    if port.name in {"protein_states", "protein_links"}
                    else ("Template mode only. Clear automatic box inputs.",)
                    if port.name == "template_ligand"
                    else (
                        "Auto mode only. Supply this pose or both box_center and box_size in receptor Å.",
                    )
                    if port.name == "autobox_ligand"
                    else (
                        "Single residue in template atom order. Specify ligand_resname.",
                    )
                    if port.name == "ligand_template"
                    else (),
                ),
            )
            for port in tool.input_ports
            # Reuse bundles contain adjacent files outside a single upload.
            if port.name != "ligand_parameters"
        )
        tool.host_output_ports = outputs(name)

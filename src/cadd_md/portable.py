"""Local Host profiles for verified MD inputs and mapped outputs."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from typing import Any

from caddforge.core import OutputPort
from caddforge.host import (
    Capabilities,
    Cardinality,
    Column,
    HostSpec,
    InputSemantics,
    Item,
    OutputSemantics,
)


def inspect(name: str, value: Path, index: int, settings: dict[str, Any]) -> Item:
    """Verify structural cardinality and bind dimensions without loading whole trajectories."""
    fmt = value.suffix.lower()[1:]
    if name == "topology" and fmt not in {"pdb", "prmtop", "parm7", "prm7", "json"}:
        raise ValueError("Expected a single PDB, Amber or explicit topology")
    if name == "structure" or name == "topology" and fmt == "pdb":
        if fmt != "pdb":
            raise ValueError("Expected a single PDB")
        with value.open() as stream:
            models = atoms = 0
            for line in stream:
                models += line.startswith("MODEL ")
                atoms += line.startswith(("ATOM  ", "HETATM"))
            if models > 1 or not atoms:
                raise ValueError("Expected exactly one populated PDB model")
    if name == "structure":
        from .forcefield_assets import installed_forcefields

        names = settings.get("forcefields")
        installed_forcefields(names)
        if any(Path(name).is_file() for name in names):
            raise ValueError("Local force-field override")
        return Item(format=fmt, records=("structure",))
    import MDAnalysis as mda

    if name == "topology":
        if fmt not in {"pdb", "json", "prmtop", "parm7", "prm7"}:
            raise ValueError("Expected a single PDB, Amber topology or topology JSON")
        if fmt == "pdb":
            count = mda.Universe(str(value), format="PDB").atoms.n_atoms
        else:
            from .trajectory_metadata import load_topology

            count = load_topology(value).n_atoms
    else:
        if fmt not in ("dcd", "xtc"):
            raise ValueError("Expected XTC or CHARMM DCD")
        with mda.coordinates.core.reader(str(value)) as reader:
            if fmt == "dcd":
                from .frame_clock import dcd_clock

                dcd_clock(reader)
            else:
                from .frame_clock import verify_xtc

                verify_xtc(value, len(reader))
            count = reader.n_atoms
            if not len(reader):
                raise ValueError("No trajectory frames")
    if count < 1:
        raise ValueError("No atoms")
    return Item(format=fmt, records=(name,), pair_id=f"atoms-{count}")


def output(
    key: str,
    role: str,
    fmt: str,
    representation: str = "artifact",
    optional: bool = False,
    **kwargs: Any,
) -> OutputPort:
    """Keep public result keys independent of the pipeline directory layout."""
    return OutputPort(
        key,
        "file",
        key,
        required=not optional,
        semantics=OutputSemantics(
            role,
            fmt,
            representation,
            reusable=kwargs.pop(
                "reusable", key in {"output_trajectory", "output_structure"}
            ),
            **kwargs,
        ),
    )


def configure(repair: type, center: type) -> None:
    """Expose installed force fields and a single reviewed topology and trajectory."""
    from .requirements import requirements

    for tool, fields in (
        (
            repair,
            (
                "forcefields",
                "ph",
                "protonation_policy",
                "residue_states",
                "termini_policy",
                "strict_all",
                "membrane_lipid_resnames",
                "validate_openmm_system",
                "sanitize_mixed_residues",
                "fix_nonstandard_residues",
                "preserve_conect",
            ),
        ),
        (
            center,
            (
                "center_selection",
                "keep_selection",
                "align_selection",
                "unwrap",
                "center",
                "wrap",
                "center_mode",
                "wrap_compound",
                "align_weights",
            ),
        ),
    ):
        tool.host_spec = HostSpec(
            editable=fields,
            requirements=requirements(tool.name),
            setup=Capabilities(optional=("workbench.v1",)),
            execution=Capabilities(),
            results=Capabilities(),
        )
        tool.inspect_host_input = staticmethod(inspect)
    repair.host_input_ports = (
        replace(
            repair.input_ports[0],
            semantics=InputSemantics(
                "structure",
                ("pdb",),
                constraints=(
                    "Bundled OpenMM XML names only, for example amber14-all.xml",
                ),
            ),
        ),
    )
    repair.host_output_ports = (
        output(
            "output_pdb",
            "repaired structure",
            "pdb",
            "structure",
            unit="Å",
            coordinate_frame="input",
        ),
        *(
            output(key, key, "json", optional=key.startswith("protein"))
            for key in (
                "atom_aliases",
                "normalization",
                "protein_states",
                "protein_links",
            )
        ),
    )
    center.host_input_ports = tuple(
        replace(
            p,
            semantics=InputSemantics(
                p.name,
                ("pdb",) if p.name == "topology" else ("xtc", "dcd"),
                paired_group="segment",
                constraints=(
                    "One segment in the supplied topology order. Pair checks atom count only. Use CHARMM DCD time units.",
                ),
            ),
        )
        for p in center.input_ports
    )
    center.host_output_ports = (
        output(
            "output_structure",
            "transformed frame zero",
            "pdb",
            "structure",
            unit="Å",
            coordinate_frame="transformed",
        ),
        output(
            "output_trajectory",
            "transformed frames",
            "same as input trajectory",
            "trajectory",
            topology_port="output_structure",
            coordinate_frame="transformed",
            unit="XTC nm or DCD Å",
            records_per_item=Cardinality(1, None),
        ),
        output(
            "atom_map",
            "ordered atom identities, units, clock and artifact digests",
            "json",
        ),
        output(
            "frames",
            "zero-based frame map",
            "csv",
            "table",
            records_per_item=Cardinality(1, None),
            columns=(
                Column("source_frame", "source frame"),
                Column("output_frame", "output frame"),
                Column("time_ps", "time if known", "ps"),
                Column("step", "simulation step if known"),
            ),
        ),
    )

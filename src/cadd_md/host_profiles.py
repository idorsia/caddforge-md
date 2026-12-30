"""Portable simulation and analysis inputs. Scientific choices remain producer-owned."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from typing import Any

from caddforge.host import (
    Capabilities,
    Cardinality,
    HostSpec,
    InputSemantics,
    Item,
    RetainedSource,
)

from .method_profiles import FORMATS, inspect_method
from .portable import output
from .requirements import requirements

SETTINGS = {
    "plain-md": "ph system_preparation_mode padding ionic_strength prepared_box_margin nonbonded_cutoff barostat pressure temperature step_size_fs simulation_time_ns report_interval checkpoint_interval seed repeats",
    "openbpmd": "hydrogen_policy solvent_padding_angstrom ionic_strength_molar ligand_net_charge lig_resname nreps hill_height deposit_interval_ps",
    "gamd": "lig_resname ligand_net_charge residue_states repeats seed production_ns temperature_kelvin pressure_bar timestep_fs friction_per_ps cutoff_nm switch_nm padding_nm salt_molar boost_type report_interval_ps trajectory_format phases platform precision strict_quality",
    "gamd-analysis": "replica_indices analysis seed",
    "trajectory-analysis": "start_frame stop_frame stride fit_selection rmsd_selection rmsf_selection reconstruct_pbc preview_selection chunk_frames",
}
FORMATS.update(
    system=("pdb",),
    molecules=("sdf",),
    source=("csv",),
    reference=("pdb", "prmtop"),
    sources=("xtc", "dcd"),
    topologies=("pdb", "prmtop", "parm7", "prm7", "json"),
    cofactor_templates=("sdf",),
    cofactor_maps=("json",),
)
MANY = {"topologies", "sources", "molecules", "cofactor_templates", "cofactor_maps"}


def inspect_file(name: str, value: Path, index: int, settings: dict[str, Any]) -> Item:
    if name in {"sources", "topologies"}:
        record = inspect_method(
            "trajectory" if name == "sources" else "topology", value, index, settings
        )
        return record.model_copy(update={"pair_id": f"{index}-{record.pair_id}"})
    return inspect_method(name, value, index, settings)


def paired(
    evidence: dict[str, Any], left: str, right: str, index: int = 0
) -> dict[str, Any]:
    """Reject cross-replica, cross-job or uploaded/issued mixtures."""
    a, b = [evidence[k][index]["asset"].get("producer") or {} for k in (left, right)]
    if a or b:
        if (
            not a
            or not b
            or any(a.get(k) != b.get(k) for k in ("tool", "job", "attempt"))
        ):
            raise ValueError("Select both files from one issued pair")
        x, y = a.get("member", {}), b.get("member", {})
        if x.get("replica") != y.get("replica"):
            raise ValueError("Replica mismatch")
    return b


def bind_group(
    field: str,
    files: dict[str, list[Path]],
    settings: dict[str, Any],
    evidence: dict[str, Any],
    *,
    bound: dict[str, Any],
) -> list[Any]:
    """Use the selected ordered pair and preserve physical DCD or producer time."""
    import MDAnalysis as mda

    from .frame_clock import dcd_clock
    from .trajectory_analysis.config import TrajectorySource

    sources = []
    for i, (top, traj) in enumerate(
        zip(files["topologies"], files["sources"], strict=True)
    ):
        producer = paired(evidence, "topologies", "sources", i)
        info = producer.get("member", {})
        with mda.coordinates.core.reader(str(traj)) as reader:
            frames = len(reader)
            if (
                settings.get("start_frame", 0) >= frames
                or (settings.get("stop_frame") or frames) > frames
            ):
                raise ValueError("Requested frame unavailable")
            segments = info.get("frame_time_segments", [])
            if traj.suffix == ".dcd" and not segments:
                clock = dcd_clock(reader)
                segments = [
                    dict(
                        first_frame=0,
                        stop_frame=frames,
                        first_time_ps=clock["istart"] * clock["dt"] / clock["nsavc"],
                        interval_ps=clock["dt"],
                    )
                ]
            if segments and (
                segments[0]["first_frame"] != 0
                or segments[-1]["stop_frame"] != frames
                or any(
                    a["stop_frame"] != b["first_frame"]
                    for a, b in zip(segments, segments[1:])
                )
            ):
                raise ValueError("Incomplete time axis")
        sources.append(
            TrajectorySource(
                id=info.get("replica", f"source_{i}"),
                topology_path=top,
                trajectory_path=traj,
                trajectory_format=traj.suffix[1:],
                source_job_id=producer.get("job"),
                frame_time_segments=segments,
                segment_start_frames=info.get("segment_start_frames", []),
                sampling_semantics=info.get("sampling_semantics", "unknown"),
            )
        )
    return sources


def configure(*tools: type) -> None:
    """Allow only installed engines, fixed destinations and explicit roles."""
    from .host_results import publish
    from .host_structures import review

    for tool in tools:
        name = tool.name
        tool.host_spec = HostSpec(
            editable=tuple(SETTINGS[name].split()),
            requirements=requirements(name),
            setup=Capabilities(required=("grouped-files.v1", "producer-review.v1")),
            execution=Capabilities(),
            results=Capabilities(),
            retained_inputs={
                "source": (
                    RetainedSource(tool="md/gamd", result_path_key="replicas_manifest"),
                )
            }
            if name == "gamd-analysis"
            else {},
        )
        tool.host_input_ports = tuple(
            replace(
                p,
                semantics=InputSemantics(
                    p.name,
                    FORMATS[p.name],
                    binding="files" if p.name in MANY else "file",
                    items=Cardinality(1, 500 if p.name in MANY else 1),
                    ordered=p.name in MANY,
                    paired_group="replica"
                    if p.name in {"sources", "topologies"}
                    else None,
                ),
            )
            for p in tool.input_ports
            if p.name in FORMATS
            and p.name not in {"structure_manifest", "source_result"}
        )
        tool.inspect_host_input = staticmethod(inspect_file)
        tool.bind_host_group = staticmethod(bind_group)
        tool.publish_host_results = staticmethod(publish)
        tool.review_host_inputs = staticmethod(review)
        if name == "trajectory-analysis":
            tool.host_output_ports = (
                output(
                    "analysis_manifest",
                    "Series, units, segments and frame identities",
                    "json",
                ),
                output(
                    "analysis_tables", "Per-source RMSD, RMSF and provenance", "zip"
                ),
            )
        elif name == "gamd-analysis":
            tool.host_output_ports = (
                output("analysis", "Reweighting diagnostics", "json"),
                output(
                    "selected_replicas", "Selected replica identities", "csv", "table"
                ),
            )
        else:
            tool.host_output_ports = (
                output(
                    "simulation_manifest",
                    "Replica timing and segment boundaries",
                    "json",
                ),
                output(
                    "topology",
                    "Ordered atoms and bonds",
                    "prmtop" if name == "openbpmd" else "json",
                    reusable=True,
                    items=Cardinality(1, None),
                ),
                output(
                    "trajectory",
                    "Replica coordinates",
                    "dcd"
                    if name == "openbpmd"
                    else "xtc"
                    if name == "plain-md"
                    else "xtc or dcd",
                    "trajectory",
                    topology_port="topology",
                    unit="XTC nm or DCD Å",
                    coordinate_frame="simulation",
                    reusable=True,
                    items=Cardinality(1, None),
                    records_per_item=Cardinality(1, None),
                ),
                *(
                    (
                        output(
                            "replicas_manifest",
                            "Verified inputs for GaMD reanalysis",
                            "csv",
                            "table",
                            reusable=True,
                        ),
                    )
                    if name == "gamd"
                    else ()
                ),
                *(
                    (
                        output(
                            "scores",
                            "Replica pose and contact scores",
                            "csv",
                            "table",
                            items=Cardinality(1, None),
                        ),
                        output("results_json", "Stability diagnostics", "json"),
                    )
                    if name == "openbpmd"
                    else ()
                ),
            )

            keys = {
                "topology": "host_topology",
                "trajectory": "host_trajectory",
                "simulation_manifest": "host_simulation",
                "results_json": "host_stability",
            }
            tool.host_output_ports = tuple(
                replace(port, result_path_key=keys.get(port.name, port.result_path_key))
                for port in tool.host_output_ports
            )


def cofactors(
    field: str,
    files: dict[str, list[Path]],
    settings: dict[str, Any],
    evidence: dict[str, Any],
    *,
    bound: dict[str, Any],
) -> list[Any]:
    """Derive residue only from explicit receptor serials. Revalidate chemistry in read_inputs."""
    from .ligand_binding import ExplicitLigandMap
    from .minimize.config import CofactorSpec
    from .structure_contract import read_pdb

    source = bound.get("complex_pdb_path")
    if (
        field != "cofactors"
        or not source
        or set(files) != {"cofactor_maps", "cofactor_templates"}
    ):
        raise ValueError(
            "Select a complex, chemistry and explicit map for every cofactor"
        )
    structure = read_pdb(source)
    residues = {a.serial: a.identity.residue_index for a in structure.atoms}
    result = []
    for template, path in zip(
        files["cofactor_templates"], files["cofactor_maps"], strict=True
    ):
        record = ExplicitLigandMap.model_validate_json(path.read_bytes())
        ids = {residues.get(pair.complex_atom_serial) for pair in record.atom_pairs}
        if len(ids) != 1 or None in ids:
            raise ValueError("Expected one known residue")
        result.append(
            CofactorSpec(
                residue_index=ids.pop(), chemistry_path=template, atom_map_path=path
            )
        )
    return result


def configure_cofactors(tool: type) -> None:
    from caddforge.core import InputPort

    tool.bind_host_group = staticmethod(cofactors)
    tool.host_input_ports += tuple(
        InputPort(
            key,
            "file",
            "cofactors",
            required=False,
            runtime_selector="cofactors[]." + field,
            semantics=InputSemantics(
                key,
                FORMATS[key],
                binding="files",
                items=Cardinality(1, 500),
                ordered=True,
                constraints=("Supply one map per cofactor template in the same order",),
            ),
        )
        for key, field in (
            ("cofactor_templates", "chemistry_path"),
            ("cofactor_maps", "atom_map_path"),
        )
    )

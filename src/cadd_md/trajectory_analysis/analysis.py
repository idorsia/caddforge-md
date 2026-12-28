"""Streaming metrics, explicit periodic reconstruction and bounded previews."""

from __future__ import annotations

import csv
import math
from bisect import bisect_right
from collections.abc import Iterator
from contextlib import nullcontext
from pathlib import Path
from typing import Any

from caddforge.core.filesystem import atomic_write_json, copy_verified, file_sha256
from caddforge.core.reporting import current_reporter

from cadd_md.periodic_geometry import bond_spanning_forest
from cadd_md.trajectory_metadata import atom_identity, load_topology

from .config import TrajectoryAnalysisConfig, TrajectorySource
from .rmsf import ResidueLocation, residue_rmsf_series


def write_psf(topology: Any, path: Path) -> None:
    """Write exact atom ordering/connectivity; PSF does not assert bond orders."""
    import parmed as pmd
    from parmed.charmm import CharmmPsfFile

    structure = pmd.Structure()
    for atom in topology.atoms:
        element = atom.element
        added = pmd.Atom(
            name=atom.name,
            type=element.symbol if element else "X",
            atomic_number=element.atomic_number if element else 0,
            mass=element.mass if element else 0,
        )
        structure.add_atom(
            added,
            atom.residue.name,
            atom.residue.index + 1,
            chain=str(atom.residue.chain.index),
        )
    for bond in topology.bonds:
        structure.bonds.append(
            pmd.Bond(structure.atoms[bond[0].index], structure.atoms[bond[1].index])
        )
    CharmmPsfFile.write_psf(structure, str(path))


def _prepare_frame(
    frame: Any, fit: Any, reconstruct: bool, imaging_plan: dict | None = None
) -> Any:
    """Use verified topology bonds and explicit anchors, including triclinic boxes."""
    import numpy as np

    if not reconstruct or frame.unitcell_vectors is None:
        return frame
    if not np.isfinite(frame.unitcell_vectors).all() or np.any(
        np.linalg.det(frame.unitcell_vectors) <= 0
    ):
        raise ValueError("Trajectory contains an invalid periodic box")
    topology = frame.topology
    if not topology.n_bonds:
        raise ValueError(
            "Periodic reconstruction requires explicit topology bonds; supply a PSF, prmtop or producer topology.json"
        )
    frame.unitcell_vectors = frame.unitcell_vectors.astype(np.float32)
    plan = imaging_plan if imaging_plan is not None else {}
    if not plan:
        molecules = topology.find_molecules()
        selected = set(map(int, fit))
        anchors = [m for m in molecules if any(a.index in selected for a in m)]
        if any(len(m) == 1 for m in anchors) and len(selected) > 1:
            raise ValueError(
                "Fit atoms have incomplete connectivity; supply an authoritative bonded topology"
            )
        # Cache the shared explicit-bond traversal once per source. Older
        # supported MDTraj releases do not expose Trajectory._sort_bonds.
        _, tree = bond_spanning_forest(
            topology.n_atoms, ((a.index, b.index) for a, b in topology.bonds)
        )
        plan.update(
            anchor_molecules=anchors,
            other_molecules=[m for m in molecules if m not in anchors],
            sorted_bonds=np.asarray(tree, dtype=np.int32).reshape(-1, 2),
        )
    frame.image_molecules(inplace=True, **plan)
    return frame


def _selection(topology: Any, expression: str, label: str) -> Any:
    try:
        if expression in {"protein and backbone", "protein and name CA"}:
            from types import SimpleNamespace

            import numpy as np

            from cadd_md.trajectory_common import protein_atom_indices

            protein = set(
                protein_atom_indices(SimpleNamespace(topology=topology), None)
            )
            names = (
                {"N", "CA", "C", "O"}
                if expression == "protein and backbone"
                else {"CA"}
            )
            indices = np.asarray(
                [
                    a.index
                    for a in topology.atoms
                    if a.index in protein and a.name in names
                ]
            )
        else:
            indices = topology.select(expression)
    except Exception as exc:
        raise ValueError(
            f"Invalid {label} selection: {expression}. {exc}. Nonprotein systems require explicit selections."
        ) from exc
    if not len(indices):
        raise ValueError(
            f"{label} selection is empty: {expression}. Nonprotein systems require explicit selections."
        )
    return indices


def analyze_source(
    config: TrajectoryAnalysisConfig,
    source: TrajectorySource,
    out: Path,
    *,
    budget: int,
    observer_factory=None,
    duration_ns: float | None = None,
    max_plot_points: int = 2000,
    max_preview_frames: int | None = None,
) -> dict:
    """Two streaming passes; memory scales with chunk and bounded preview size."""
    import mdtraj as md
    import numpy as np

    topology = load_topology(source.topology_path)
    fit = _selection(topology, config.fit_selection, "Fit")
    rmsd = _selection(topology, config.rmsd_selection, "RMSD")
    rmsf = _selection(topology, config.rmsf_selection, "RMSF")
    preview_atoms = _selection(topology, config.preview_selection, "Preview")
    if len(fit) < 3:
        raise ValueError("Fit selection needs at least three atoms")

    # Counting is a bounded streaming pass; it also validates the atom pairing.
    def chunks() -> Iterator[Any]:
        return md.iterload(
            str(source.trajectory_path), top=topology, chunk=config.chunk_frames
        )

    total, selected_count = 0, 0
    raw_segment, raw_previous = 0, None
    declared_boundaries = set(source.segment_start_frames) | {
        s.first_frame for s in source.frame_time_segments
    }
    time_starts = [s.first_frame for s in source.frame_time_segments]

    def physical_frame_time(index: int, saved_time: float) -> float:
        position = bisect_right(time_starts, index) - 1
        if position >= 0:
            segment = source.frame_time_segments[position]
            if index < segment.stop_frame:
                return (
                    segment.first_time_ps
                    + (index - segment.first_frame) * segment.interval_ps
                )
        return float(saved_time)

    selected_segments = set()
    time_bounds = {}
    reporter = current_reporter()
    if reporter:
        reporter.stage("indexing", summary=f"Reading saved frames for {source.id}")
    for chunk in chunks():
        if chunk.n_atoms != topology.n_atoms:
            raise ValueError(
                "Trajectory atom count differs from the explicitly paired topology"
            )
        for offset, physical_time in enumerate(chunk.time):
            index = total + offset
            physical_time = physical_frame_time(index, physical_time)
            if not np.isfinite(physical_time):
                raise ValueError("Saved trajectory contains non-finite physical time")
            if (raw_previous is not None and physical_time <= raw_previous) or (
                index > 0 and index in declared_boundaries
            ):
                raw_segment += 1
            raw_previous = physical_time
            if (
                index >= config.start_frame
                and (config.stop_frame is None or index < config.stop_frame)
                and (index - config.start_frame) % config.stride == 0
            ):
                bounds = time_bounds.setdefault(
                    raw_segment, [physical_time, physical_time]
                )
                if (
                    duration_ns is not None
                    and physical_time - bounds[0] > duration_ns * 1000
                ):
                    continue
                selected_count += 1
                selected_segments.add(raw_segment)
                bounds[1] = physical_time
        total += len(chunk)
    if any(segment.stop_frame > total for segment in source.frame_time_segments):
        raise ValueError("Engine time mapping extends beyond the saved trajectory")
    if any(index >= total for index in declared_boundaries):
        raise ValueError("Declared execution boundary is outside the saved trajectory")
    if len(selected_segments) > 1024:
        raise ValueError(
            "More than 1024 restart segments selected; split this trajectory into separate sources"
        )
    if not selected_count:
        raise ValueError("Frame range selects no saved frames")
    capacity = min(
        max_preview_frames or config.preview_max_frames,
        budget // (len(preview_atoms) * 12),
    )
    if capacity < 1:
        raise ValueError(
            "Preview selection exceeds the coordinate budget even for one frame; select fewer atoms"
        )
    preview_ordinals = set(
        np.linspace(
            0, selected_count - 1, min(capacity, selected_count), dtype=int
        ).tolist()
    )
    reference = None
    imaging_plan: dict = {}
    if config.reference_path:
        reference = md.load(str(config.reference_path))
        if len(reference) != 1 or atom_identity(reference.topology) != atom_identity(
            topology
        ):
            raise ValueError(
                "Common reference must contain one frame with identical ordered atom identities"
            )
        reference.topology = topology
        reference = _prepare_frame(reference, fit, config.reconstruct_pbc, imaging_plan)
    out.mkdir(parents=True, exist_ok=True)
    write_psf(topology.subset(preview_atoms), out / "preview.psf")
    if (out / "preview.psf").stat().st_size > 32 * 1024 * 1024:
        raise ValueError("Preview topology exceeds 32 MiB; select fewer preview atoms")
    if reporter:
        reporter.stage(
            "analysis", selected_count, unit="frames", summary=f"Analyzing {source.id}"
        )
    series, previews, mapping, segments = [], [], [], []
    source_index, ordinal, segment_id, previous_time = 0, 0, -1, None
    raw_segment, selected_segment = 0, None
    count, mean, m2, segment_reference = 0, None, None, None
    series_path = out / "rmsd.csv"
    rmsf_rows = []
    rmsf_ordinal = 0
    rmsf_plot_stride = max(
        1, math.ceil(len(selected_segments) * len(rmsf) / max_plot_points)
    )

    def finish_segment() -> None:
        nonlocal rmsf_ordinal
        if count:
            values = np.sqrt(np.sum(m2 / count, axis=1)) * 10
            for atom_index, value in zip(rmsf, values):
                a = topology.atom(int(atom_index))
                row = {
                    "segment": segment_id,
                    "atom_index": int(atom_index),
                    "residue": f"{a.residue.chain.index}:{a.residue.name}{a.residue.resSeq}",
                    "rmsf_angstrom": float(value),
                    "residue_number": a.residue.resSeq,
                    "chain_index": a.residue.chain.index,
                }
                rmsf_writer.writerow(row)
                if rmsf_ordinal % rmsf_plot_stride == 0:
                    rmsf_rows.append(row)
                rmsf_ordinal += 1
            segments[-1]["frames"] = count

    observer = (
        observer_factory(config, source, topology, out, total)
        if observer_factory
        else nullcontext()
    )
    with (
        observer as measurements,
        series_path.open("w", newline="") as handle,
        (out / "rmsf.csv").open("w", newline="") as rmsf_handle,
    ):
        rmsf_writer = csv.DictWriter(
            rmsf_handle,
            fieldnames=[
                "segment",
                "atom_index",
                "residue",
                "rmsf_angstrom",
                "residue_number",
                "chain_index",
            ],
        )
        rmsf_writer.writeheader()
        writer = csv.DictWriter(
            handle, fieldnames=["segment", "source_frame", "time_ns", "rmsd_angstrom"]
        )
        writer.writeheader()
        # Bound plotted points without altering full metrics/CSV or the analysis stride.
        plot_stride = max(1, math.ceil(selected_count / max_plot_points))
        for chunk in chunks():
            for frame in chunk:
                index = source_index
                source_index += 1
                physical_time = physical_frame_time(index, frame.time[0])
                if (previous_time is not None and physical_time <= previous_time) or (
                    index > 0 and index in declared_boundaries
                ):
                    raw_segment += 1
                previous_time = physical_time
                if (
                    index < config.start_frame
                    or (config.stop_frame is not None and index >= config.stop_frame)
                    or (index - config.start_frame) % config.stride
                    or (
                        duration_ns is not None
                        and physical_time > time_bounds[raw_segment][1]
                    )
                ):
                    continue
                if selected_segment != raw_segment:
                    selected_segment = raw_segment
                    finish_segment()
                    segment_id += 1
                    count, mean, m2 = 0, None, None
                    segment_reference = None
                    segments.append(
                        {
                            "id": segment_id,
                            "first_source_frame": index,
                            "reference": "common reference"
                            if reference
                            else "first selected saved frame",
                            "first_time_ps": physical_time,
                        }
                    )
                if (
                    config.reconstruct_pbc
                    and frame.unitcell_vectors is not None
                    and source.topology_path.suffix.lower()
                    in {".pdb", ".cif", ".mmcif"}
                ):
                    raise ValueError(
                        "Periodic reconstruction needs authoritative connectivity: use a producer topology.json, PSF or prmtop instead of a coordinate-only topology"
                    )
                if not np.isfinite(frame.xyz).all():
                    raise ValueError("Trajectory contains non-finite coordinates")
                frame.time[0] = physical_time
                frame = _prepare_frame(frame, fit, config.reconstruct_pbc, imaging_plan)
                if segment_reference is None:
                    segment_reference = reference or frame[:]
                frame.superpose(segment_reference, atom_indices=fit, parallel=False)
                if measurements is not None:
                    measurements.observe(
                        segment_id,
                        index,
                        physical_time,
                        time_bounds[raw_segment],
                        frame,
                        segment_reference,
                    )
                coordinates = frame.xyz[0, rmsf].astype(np.float64)
                count += 1
                if mean is None:
                    mean = coordinates.copy()
                    m2 = np.zeros_like(coordinates)
                else:
                    delta = coordinates - mean
                    mean += delta / count
                    m2 += delta * (coordinates - mean)
                rmsd_value = float(
                    np.sqrt(
                        np.mean(
                            np.sum(
                                (frame.xyz[0, rmsd] - segment_reference.xyz[0, rmsd])
                                ** 2,
                                axis=1,
                            )
                        )
                    )
                    * 10
                )
                row = {
                    "segment": segment_id,
                    "source_frame": index,
                    "time_ns": physical_time / 1000,
                    "rmsd_angstrom": rmsd_value,
                }
                writer.writerow(row)
                if ordinal % plot_stride == 0:
                    series.append(row)
                if ordinal in preview_ordinals:
                    preview_frame = frame.atom_slice(preview_atoms)
                    # Fitting rotates coordinates; the original periodic cell is
                    # no longer their coordinate frame. Playback is nonperiodic.
                    preview_frame.unitcell_vectors = None
                    previews.append(preview_frame)
                    mapping.append(
                        {
                            "source_frame": index,
                            "time_ns": physical_time / 1000,
                            "segment": segment_id,
                        }
                    )
                ordinal += 1
                if reporter:
                    reporter.advance(ordinal)
        finish_segment()
    md.join(previews, check_topology=True).save_xtc(str(out / "preview.xtc"))
    if (out / "preview.xtc").stat().st_size > 64 * 1024 * 1024:
        raise ValueError(
            "Encoded preview exceeds 64 MiB; reduce preview atoms or frames"
        )
    preview_bytes = len(previews) * len(preview_atoms) * 12
    provenance = {
        "source_id": source.id,
        "source_job_id": source.source_job_id,
        "topology_sha256": file_sha256(source.topology_path),
        "trajectory_sha256": file_sha256(source.trajectory_path),
        "topology_path": str(source.topology_path),
        "trajectory_path": str(source.trajectory_path),
        "atom_count": topology.n_atoms,
        "source_frames": total,
        "analyzed_frames": selected_count,
        "frame_range": [config.start_frame, config.stop_frame, config.stride],
        **({"duration_ns": duration_ns} if duration_ns is not None else {}),
        "declared_segment_start_frames": source.segment_start_frames,
        "engine_time_segments": [
            segment.model_dump() for segment in source.frame_time_segments
        ],
        "time_policy": "Actual producer engine times where recorded; otherwise saved trajectory times",
        "fit_selection": config.fit_selection,
        "rmsd_selection": config.rmsd_selection,
        "rmsf_selection": config.rmsf_selection,
        "rmsf_definition": "sqrt(mean squared displacement around aligned mean); population variance",
        "rmsf_plot_axis": "Topology residue number (resSeq); separate series per chain; atom values are not averaged",
        "fit_atom_indices": fit.tolist(),
        "rmsd_atom_indices": rmsd.tolist(),
        "rmsf_atom_indices": rmsf.tolist(),
        "preview_atom_indices": preview_atoms.tolist(),
        "preview_coordinate_frame": "Fitted coordinates; periodic cell omitted after fitting",
        "reconstruct_pbc": config.reconstruct_pbc,
        "reference_sha256": file_sha256(config.reference_path)
        if config.reference_path
        else None,
        "segments": segments,
        "no_equilibration_discard": True,
        "thermodynamic_data_scope": "All recorded native state samples, independently of structural frame slicing",
        "software": {"mdtraj": md.__version__, "numpy": np.__version__},
        "bond_orders": "PSF preview preserves connectivity; bond orders are unspecified",
    }
    provenance["preview_atom_mapping"] = [
        {
            "preview_index": index,
            "source_index": int(source_index),
            "name": topology.atom(int(source_index)).name,
            "source_residue_index": topology.atom(int(source_index)).residue.index,
            "source_residue_name": topology.atom(int(source_index)).residue.name,
            "source_residue_number": topology.atom(int(source_index)).residue.resSeq,
            "source_chain_index": topology.atom(int(source_index)).residue.chain.index,
        }
        for index, source_index in enumerate(preview_atoms)
    ]
    atomic_write_json(out / "provenance.json", provenance)
    result = {
        "id": source.id,
        "frames": selected_count,
        "segments": segments,
        "series": [
            {
                "label": f"{source.id} · RMSD",
                "x_label": "Time",
                "x_unit": "ns",
                "y_label": "RMSD",
                "y_unit": "Å",
                "points": [
                    [r["time_ns"], r["rmsd_angstrom"], r["segment"]] for r in series
                ],
                "csv": f"{source.id}/rmsd.csv",
            },
            *residue_rmsf_series(
                {
                    "label": f"{source.id} · Cα / selected-atom RMSF",
                    "x_label": "Atom index",
                    "x_unit": "",
                    "y_label": "RMSF",
                    "y_unit": "Å",
                    "points": [
                        [r["atom_index"], r["rmsf_angstrom"], r["segment"]]
                        for r in rmsf_rows[:: max(1, math.ceil(len(rmsf_rows) / 2000))]
                    ],
                    "csv": f"{source.id}/rmsf.csv",
                },
                {
                    row["atom_index"]: ResidueLocation(
                        row["residue_number"], row["chain_index"]
                    )
                    for row in rmsf_rows
                },
            ),
        ],
        "trajectory": {
            "label": source.id,
            "topology": f"{source.id}/preview.psf",
            "coordinates": f"{source.id}/preview.xtc",
            "frames": mapping,
            "atom_count": len(preview_atoms),
            "coordinate_bytes": preview_bytes,
            "bond_orders": "unspecified",
        },
    }
    if source.state_data_path:
        result["series"].extend(
            state_series(
                source.state_data_path, out, source.id, max_points=max_plot_points
            )
        )
    for series in result["series"]:
        series["group"] = source.id
    from matplotlib.figure import Figure

    result["images"] = []
    for index, series in enumerate(result["series"]):
        figure = Figure(figsize=(7, 3.5), constrained_layout=True)
        axis = figure.subplots()
        points = np.asarray(series["points"])
        if len(points):
            for segment in np.unique(points[:, 2]):
                selected = points[points[:, 2] == segment]
                axis.plot(
                    selected[:, 0],
                    selected[:, 1],
                    marker="." if len(selected) == 1 else None,
                    label=f"Segment {int(segment) + 1}",
                )
            axis.legend()
        axis.set(
            xlabel=f"{series['x_label']} ({series['x_unit']})"
            if series["x_unit"]
            else series["x_label"],
            ylabel=f"{series['y_label']} ({series['y_unit']})",
            title=series["label"],
        )
        image = f"plot-{index}.png"
        figure.savefig(out / image, dpi=140)
        result["images"].append(
            {"path": f"{source.id}/{image}", "label": series["label"]}
        )
    if measurements is not None:
        measurements.complete(result, max_plot_points)
    return result


def state_series(
    path: Path, out: Path, source_id: str, *, max_points: int = 2000
) -> list[dict]:
    """Parse native OpenMM CSV headers with actual units and restart boundaries."""
    import re

    selected = {
        "Temperature": ("Temperature", "K"),
        "Potential Energy": ("Potential energy", "kJ/mole"),
        "Density": ("Density", "g/mL"),
        "Box Volume": ("Volume", "nm^3"),
    }
    series = {}
    sample_strides = {}
    sample_counts = {}
    segment, previous = 0, None
    csv_target = out / "state-data.csv"
    copy_verified(path, csv_target)
    with path.open(newline="") as handle:
        reader = csv.reader(handle)
        headers = None
        for row in reader:
            if not row:
                continue
            if row[0].startswith("#"):
                if headers is not None and previous is not None:
                    segment += 1
                previous = None
                headers = [r.lstrip("#").strip('"') for r in row]
                continue
            if not headers or len(row) != len(headers):
                continue
            values = dict(zip(headers, row))
            if "Time (ps)" not in values:
                continue
            time = float(values["Time (ps)"]) / 1000
            if previous is not None and time <= previous:
                segment += 1
            previous = time
            for header, raw in values.items():
                match = re.fullmatch(r"(.+) \((.+)\)", header)
                if not match or match[1] not in selected:
                    continue
                label, _expected = selected[match[1]]
                # No guessed conversion: expose exactly the engine's declared unit.
                value = float(raw)
                if not math.isfinite(time) or not math.isfinite(value):
                    raise ValueError("Non-finite native thermodynamic state data")
                item = series.setdefault(
                    header,
                    {
                        "label": f"{source_id} · {label}",
                        "x_label": "Time",
                        "x_unit": "ns",
                        "y_label": label,
                        "y_unit": match[2],
                        "points": [],
                        "csv": f"{source_id}/state-data.csv",
                    },
                )
                sample_counts[header] = sample_counts.get(header, 0) + 1
                sample_strides.setdefault(header, 1)
                if (sample_counts[header] - 1) % sample_strides[header] == 0:
                    item["points"].append([time, value, segment])
                # Repeated thinning bounds memory for arbitrarily long state logs.
                if len(item["points"]) > 2 * max_points:
                    item["points"] = item["points"][::2]
                    sample_strides[header] *= 2
    return list(series.values())

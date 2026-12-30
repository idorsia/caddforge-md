"""Representative-structure selection stage for the grand tool.

This stage selects a single representative protein-ligand-water structure from
the GCMC trajectory, excluding per-frame ghost waters, and produces the
representative complex, a protein-only structure, an optional template-corrected
ligand SDF, and a selection summary.

All trajectory loading, atom-index
selection, coordinate-based representative-frame selection, ghost-water parsing,
and template-based ligand SDF export delegate to the shared helpers in
:mod:`cadd_md.trajectory_common` rather than being re-implemented here
(Requirement 4.6, 10.3, 10.4, 10.6).
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

from ..structure_contract import read_pdb

from ..trajectory_common import (
    FrameSelection,
    FrameSlice,
    cluster_representative_by_coordinates,
    ligand_atom_indices,
    load_selected_trajectory,
    protein_atom_indices,
    read_ghost_water_file,
    write_json,
    write_ligand_sdf_from_template,
)

if TYPE_CHECKING:  # pragma: no cover - typing only
    from .workflow import GrandConfig

logger = logging.getLogger(__name__)

# Coordinate-clustering distance threshold (nm) used by the shared representative
# selector when picking the representative frame from the ligand-pose geometry.
# Mirrors the ``cluster-representative`` tool's documented default so both tools
# behave consistently.
_DEFAULT_CLUSTER_DISTANCE_THRESHOLD_NM = 0.2


@dataclass(frozen=True)
class SelectionStageResult:
    """Outputs produced by the representative-structure selection stage.

    Attributes:
        representative_complex: Path to the written representative complex PDB
            (ligand residue + protein atoms + active non-ghost waters).
        representative_protein: Path to the protein-only representative PDB, or
            ``None`` when it was not produced.
        representative_ligand: Path to the template-corrected representative
            ligand SDF, or ``None`` when it was not produced (for example when
            template export failed after a frame was selected).
        summary_path: Path to the selection summary JSON.
        representative_frame_index: Original trajectory frame index of the
            selected representative frame.
        selection_succeeded: Whether a representative frame was selected and the
            representative complex was written.
        ligand_export_error: Recorded error message when template-based ligand
            SDF export failed after a frame was selected, otherwise ``None``.
    """

    representative_complex: Path | None
    representative_protein: Path | None
    representative_ligand: Path | None
    summary_path: Path
    representative_frame_index: int
    selection_succeeded: bool
    ligand_export_error: str | None
    protein_states_path: Path | None = None
    protein_links_path: Path | None = None
    representative_pocket_complex: Path | None = None
    pocket_manifest_path: Path | None = None


def _validate_protein_export(topology_record: Any, path: Path, manifest: Any) -> None:
    """Verify mapped states and links against the sampled topology's decisions."""
    if topology_record.protein_states is None and topology_record.protein_links is None:
        return  # Older companions have structural validation but no state policy.
    if topology_record.protein_states is None or topology_record.protein_links is None:
        raise ValueError("Incomplete protein chemistry in GRAND topology companion")
    from ..protein_handoff import export_residue_mapping, remap_protein_records, canonicalize_protein_states
    from ..protein_states import validate_state_output, PROTEIN_NAMES
    from ..protein_links import validate_protein_links
    from ..structure_contract import write_record

    structure = read_pdb(path)
    mapping = export_residue_mapping([r for r in topology_record.residues if r.name in PROTEIN_NAMES], structure, manifest)
    states, links = remap_protein_records(topology_record.protein_states, topology_record.protein_links, mapping)
    canonicalize_protein_states(path, states, report_path=path.with_suffix(".protein_states.json"))
    validate_state_output(path, states, report_path=path.with_suffix(".protein_states.json"))
    measurements = validate_protein_links(structure, links)
    write_record(path.with_suffix(".protein_links.json"), links)
    write_record(path.with_suffix(".protein_validation.json"), {"valid": True, "links": measurements})


def run_selection_stage(
    config: "GrandConfig",
    *,
    topology_path: Path,
    trajectory_path: Path,
    ghost_water_path: Path,
    output_dir: Path,
    archive_path: Path | None = None,
) -> SelectionStageResult:
    """Select one representative protein-ligand-water structure from a trajectory.

    The trajectory is loaded restricted to the configured frame analysis
    interval, the per-frame ghost-water residues are parsed from the ghost-water
    state file, a single representative frame is deterministically selected via
    the shared coordinate-based selector, and the representative complex (ligand
    residue, protein atoms, and the active non-ghost waters present at the
    selected frame) is written together with a protein-only structure, an
    optional template-corrected ligand SDF, and a selection summary.

    Args:
        config: The validated grand configuration.
        topology_path: Path to the topology (hydrated-complex) structure.
        trajectory_path: Path to the GCMC trajectory.
        ghost_water_path: Path to the per-frame ghost-water state file.
        output_dir: Directory into which the selection outputs are written.

    Returns:
        SelectionStageResult: The paths and provenance of the selection outputs.

    Raises:
        ValueError: If no valid representative frame exists, where a valid
            representative frame is a frame within the configured frame analysis
            interval that contains the ligand residue and at least one protein
            atom (Requirement 4.7).
    """

    output_dir.mkdir(parents=True, exist_ok=True)

    logger.info(
        "Selection stage: loading trajectory %s (topology %s) analysing every %d frame(s).",
        trajectory_path,
        topology_path,
        config.frame_analysis_interval,
    )

    # 1. Load the trajectory restricted to the configured frame analysis interval
    #    using the shared loader (Requirement 4.1, 4.6, 10.6).
    selection = FrameSelection(frame_slice=FrameSlice(step=config.frame_analysis_interval))
    topology_record = None
    if topology_path.suffix == ".json":
        from .topology import read_topology

        topology_record = read_topology(topology_path)
        topology_input = topology_record.to_mdtraj()
    else:
        read_pdb(topology_path, report_path=output_dir / "selection_input.validation.json")
        topology_input = topology_path
    selected = load_selected_trajectory(topology_input, trajectory_path, selection)
    trajectory = selected.trajectory
    n_frames = int(trajectory.n_frames)
    if n_frames <= 0:
        raise ValueError(
            "Selection stage found no analysable frames within the configured "
            f"frame analysis interval ({config.frame_analysis_interval})."
        )

    # 1b. Parse the per-frame ghost-water residue sets with the shared parser
    #     (Requirement 4.1, 4.6, 10.6).
    ghost_rows = read_ghost_water_file(ghost_water_path)

    # A valid representative frame must contain the ligand residue and at least one
    # protein atom; ``ligand_atom_indices``/``protein_atom_indices`` raise when the
    # selection is empty, which surfaces as the FAILED-run condition (Requirement 4.7).
    try:
        ligand_indices = ligand_atom_indices(trajectory, config.ligand_resname)
        protein_indices = protein_atom_indices(trajectory, config.ligand_resname)
    except ValueError as exc:
        raise ValueError(
            "No valid representative frame: the analysed trajectory must contain "
            f"the ligand residue {config.ligand_resname!r} and at least one protein "
            f"atom ({exc})."
        ) from exc

    ligand_heavy_indices = ligand_atom_indices(trajectory, config.ligand_resname, heavy_only=True)

    # 2. Deterministically select exactly one representative frame via the shared
    #    coordinate-based selector applied to the ligand-pose geometry
    #    (Requirement 4.2, 10.4).
    cluster_summary = cluster_representative_by_coordinates(
        trajectory=trajectory,
        atom_indices=ligand_heavy_indices,
        distance_threshold_nm=_DEFAULT_CLUSTER_DISTANCE_THRESHOLD_NM,
    )
    representative_sliced_index = cluster_summary.representative_sliced_index
    representative_frame_index = int(selected.original_indices[representative_sliced_index])

    # Ghost-water residues to exclude for the selected frame (Requirement 4.1).
    if 0 <= representative_frame_index < len(ghost_rows):
        ghost_residues = ghost_rows[representative_frame_index]
    else:
        raise ValueError(
            f"Selected frame {representative_frame_index} has no corresponding ghost-water row "
            f"(ghost file has {len(ghost_rows)} rows)"
        )

    representative = trajectory[representative_sliced_index]

    pocket_path = pocket_manifest_path = None
    pocket_xyz = None
    if archive_path is not None:
        import mdtraj as md
        import numpy as np
        from .archive import read_periodic_archive
        from .pocket import select_pocket, pocket_coordinates, write_pocket, PocketManifest
        from ..structure_contract import sha256_file, write_record

        try:
            archive = read_periodic_archive(archive_path)
            if topology_record is None:
                raise ValueError("Pocket selection requires the lossless topology companion")
            for field, supplied in (("topology", topology_path), ("view_trajectory", trajectory_path), ("ghost_rows", ghost_water_path)):
                if (archive_path.parent / getattr(archive, field)).resolve() != supplied.resolve():
                    raise ValueError(f"Pocket selection input does not match archive {field}")
            if archive.sphere.radius_angstrom != config.sphere_radius_angstrom:
                raise ValueError("Pocket radius does not match the recorded sampling sphere")
            raw_index = archive.view_to_raw_frame[representative_frame_index]
            raw = md.load_frame(str(archive_path.parent / archive.raw_trajectory), raw_index, top=topology_input)
            if raw.unitcell_vectors is None:
                raise ValueError("Selected raw frame has no periodic box")
            if not np.allclose(raw.unitcell_vectors[0], archive.box_vectors_nm[raw_index], atol=1e-6):
                raise ValueError("Selected raw cell does not match its archive metadata")
            pocket_selection = select_pocket(topology_record, raw.xyz[0], raw.unitcell_vectors[0],
                ghost_residues, archive.sphere, ligand_resname=config.ligand_resname)
            pocket_xyz, pocket_center = pocket_coordinates(topology_record, raw.xyz[0], representative.xyz[0], pocket_selection,
                raw_periodic=archive.view_role == "raw_periodic_fallback",
                frame_context=f"raw frame {raw_index}, view frame {representative_frame_index};",
            )
            if archive.view_role == "raw_periodic_fallback":
                from .imaging import BondedImager, box_lengths

                # Every export must share the whole ligand's coordinate frame,
                # including the legacy complex and template-derived SDF.
                imager = BondedImager(
                    range(len(topology_record.atoms)),
                    (b.atoms for b in topology_record.bonds),
                    (a.index for a in topology_record.atoms if a.element not in {"H", "D"}),
                )
                representative.xyz[0] = imager.image(
                    raw.xyz[0], box_lengths(raw.unitcell_vectors[0]), pocket_center,
                    anchor_index=archive.sphere.reference_atom_indices[0],
                )
                representative.unitcell_vectors = None
            pocket_path = output_dir / config.representative_pocket_complex_filename
            pocket_structure = write_pocket(topology_record, pocket_xyz, pocket_path, pocket_selection,
                frame_index=raw_index, center_view_nm=pocket_center, ligand_resname=config.ligand_resname)
            _validate_protein_export(topology_record, pocket_path, pocket_structure)
            pocket_manifest_path = pocket_path.with_suffix(".hydration.json")
            write_record(pocket_manifest_path, PocketManifest(
                structure=pocket_structure, selection=pocket_selection,
                complex_sha256=sha256_file(pocket_path), source_archive_sha256=sha256_file(archive_path),
                ligand_resname=config.ligand_resname,
                protein_states_file=(pocket_path.with_suffix(".protein_states.json").name if topology_record.protein_states is not None else None),
                protein_links_file=(pocket_path.with_suffix(".protein_links.json").name if topology_record.protein_links is not None else None),
            ))
            write_record(output_dir / "pocket.validation.json", {"valid": True, "manifest": pocket_manifest_path.name})
        except Exception as exc:
            write_record(output_dir / "pocket.validation.json", {"valid": False, "error": str(exc)})
            raise

    # Active (non-ghost) water atom indices present at the selected frame.
    active_water_indices = _active_water_atom_indices(trajectory, ghost_residues)

    # Assemble the representative complex: ligand + protein + active waters.
    import numpy as np

    complex_indices = np.unique(
        np.concatenate(
            [
                np.asarray(ligand_indices, dtype=int),
                np.asarray(protein_indices, dtype=int),
                np.asarray(active_water_indices, dtype=int),
            ]
        )
    )
    representative_complex_output = representative.atom_slice(complex_indices)
    representative_complex = output_dir / config.representative_complex_filename
    from ..structure_contract import PdbExportCapacityError
    legacy_export_error = None
    ligand_record_count = 0
    try:
        if topology_record is not None:
            from .topology import write_trajectory_subset

            complex_export = write_trajectory_subset(topology_record, representative.xyz[0], representative_complex,
                                    complex_indices.tolist(), ligand_resname=config.ligand_resname)
            _validate_protein_export(topology_record, representative_complex, complex_export)
        else:
            representative_complex_output.save_pdb(str(representative_complex))
        ligand_record_count = _normalize_ligand_pdb_records(representative_complex, config.ligand_resname)
        read_pdb(representative_complex, report_path=representative_complex.with_suffix(".validation.json"))
    except PdbExportCapacityError as exc:
        if pocket_path is None:
            raise
        legacy_export_error = str(exc)
        representative_complex = None
    logger.info(
        "Selection stage: wrote representative complex %s (frame %d, %d atoms, "
        "%d ligand HETATM records, %d active waters, %d ghost waters excluded).",
        representative_complex,
        representative_frame_index,
        int(representative_complex_output.n_atoms),
        ligand_record_count,
        len(active_water_indices),
        len(ghost_residues),
    )

    # Protein-only representative structure.
    representative_protein = output_dir / config.representative_protein_filename
    if topology_record is not None:
        protein_export = write_trajectory_subset(topology_record, pocket_xyz if pocket_xyz is not None else representative.xyz[0], representative_protein,
                                np.asarray(protein_indices, dtype=int).tolist(), ligand_resname=config.ligand_resname)
        _validate_protein_export(topology_record, representative_protein, protein_export)
    else:
        representative.atom_slice(np.asarray(protein_indices, dtype=int)).save_pdb(str(representative_protein))
    read_pdb(representative_protein,
             report_path=representative_protein.with_suffix(".validation.json"))

    # 3. Template-corrected representative ligand SDF (Requirement 4.3). On export
    #    failure after the frame is selected, record the error and still keep the
    #    complex (non-strict, Requirement 4.4).
    representative_ligand: Path | None = None
    ligand_export_error: str | None = None
    resolved_reference = topology_record is not None and topology_record.schema_version == 2
    export_template = (topology_path.parent / topology_record.resolved_ligand_file
                       if resolved_reference else config.ligand_template_sdf)
    if export_template and config.ligand_resname:
        ligand_sdf = output_dir / config.representative_ligand_filename
        try:
            if archive_path is not None and (topology_record is None or not topology_record.ligand_atom_mapping):
                raise ValueError("Scientific ligand export requires the recorded template atom mapping; reprepare legacy GRAND data")
            write_ligand_sdf_from_template(
                trajectory=representative,
                frame_index=0,
                ligand_indices=ligand_indices,
                template_sdf=export_template,
                output_sdf=ligand_sdf,
                **({"template_atom_mapping": topology_record.ligand_atom_mapping,
                    "template_sha256": (topology_record.resolved_ligand_sha256 if resolved_reference else topology_record.ligand_template_sha256)}
                   if topology_record is not None and topology_record.ligand_atom_mapping else {}),
            )
            if pocket_manifest_path and topology_record and topology_record.ligand_atom_mapping:
                manifest = PocketManifest.model_validate_json(pocket_manifest_path.read_text())
                write_record(pocket_manifest_path, manifest.model_copy(update={
                    "ligand_sha256": sha256_file(ligand_sdf),
                    "ligand_template_sha256": sha256_file(export_template),
                    "ligand_atom_mapping": topology_record.ligand_atom_mapping,
                }))
            representative_ligand = ligand_sdf
        except Exception as exc:  # noqa: BLE001 - non-strict per Requirement 4.4
            ligand_export_error = str(exc)
            logger.warning(
                "Selection stage: representative ligand SDF export failed after a "
                "frame was selected; keeping the representative complex. Error: %s",
                exc,
            )

    # 4. Write the selection summary (Requirement 4.5).
    summary_payload: dict[str, Any] = {
        "selection_status": "succeeded",
        "selection_succeeded": True,
        "representative_frame_index": representative_frame_index,
        "representative_sliced_index": int(representative_sliced_index),
        "n_frames_analysed": n_frames,
        "frame_analysis_interval": int(config.frame_analysis_interval),
        "ligand_resname": config.ligand_resname,
        "atoms_extracted": int(representative_complex_output.n_atoms),
        "active_water_atoms": int(len(active_water_indices)),
        "excluded_ghost_residues": int(len(ghost_residues)),
        "representative_complex": representative_complex,
        "representative_protein": representative_protein,
        "representative_ligand": representative_ligand,
        "ligand_export_error": ligand_export_error,
        "representative_pocket_complex": pocket_path,
        "pocket_manifest": pocket_manifest_path,
        "legacy_complex_export_error": legacy_export_error,
    }
    summary_path = output_dir / config.selection_summary_filename
    write_json(summary_path, summary_payload)
    logger.info("Selection stage: wrote selection summary %s.", summary_path)

    chemistry_source = pocket_path or representative_complex
    return SelectionStageResult(
        representative_complex=representative_complex,
        representative_protein=representative_protein,
        representative_ligand=representative_ligand,
        summary_path=summary_path,
        representative_frame_index=representative_frame_index,
        selection_succeeded=True,
        ligand_export_error=ligand_export_error,
        protein_states_path=(chemistry_source.with_suffix(".protein_states.json")
                             if topology_record is not None and topology_record.protein_states is not None else None),
        protein_links_path=(chemistry_source.with_suffix(".protein_links.json")
                            if topology_record is not None and topology_record.protein_links is not None else None),
        representative_pocket_complex=pocket_path,
        pocket_manifest_path=pocket_manifest_path,
    )


def _normalize_ligand_pdb_records(path: Path, ligand_resname: str) -> int:
    """Write the configured ligand as HETATM regardless of MDTraj defaults."""
    lines = path.read_text(encoding="utf-8", errors="ignore").splitlines(keepends=True)
    normalized: list[str] = []
    ligand_record_count = 0
    for line in lines:
        record_name = line[:6].strip()
        if record_name in {"ATOM", "HETATM"} and line[17:20].strip() == ligand_resname:
            line = f"HETATM{line[6:]}"
            ligand_record_count += 1
        normalized.append(line)
    if ligand_record_count == 0:
        raise ValueError(
            f"Representative complex contains no ATOM/HETATM records for ligand "
            f"residue {ligand_resname!r}: {path}"
        )

    temporary = path.with_name(f".{path.name}.tmp")
    try:
        temporary.write_text("".join(normalized), encoding="utf-8")
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)
    return ligand_record_count


def _active_water_atom_indices(trajectory: Any, ghost_residues: set[int]) -> "Any":
    """Return atom indices of active (non-ghost) water residues.

    Water residues whose zero-based topology residue index appears in
    ``ghost_residues`` are inactive GCMC ghost waters and are excluded from all
    downstream selection and output (Requirement 4.1).

    Args:
        trajectory: An MDTraj-like trajectory exposing ``topology.residues``.
        ghost_residues: Zero-based residue indices of the inactive ghost waters
            for the selected frame.

    Returns:
        A sorted integer array of the active water atom indices.
    """

    import numpy as np

    indices: list[int] = []
    for residue in trajectory.topology.residues:
        if not getattr(residue, "is_water", False):
            continue
        if int(residue.index) in ghost_residues:
            continue
        indices.extend(int(atom.index) for atom in residue.atoms)
    return np.asarray(sorted(indices), dtype=int)

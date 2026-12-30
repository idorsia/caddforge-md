"""Select whole pocket waters using the sampled periodic frame and its ghost row."""

from __future__ import annotations

from collections import Counter, defaultdict
from pathlib import Path
from typing import Literal

import numpy as np
from pydantic import Field

from ..protein_states import PROTEIN_NAMES, residue_key
from ..structure_contract import (
    ContractRecord,
    StructureManifest,
    WATER_NAMES,
    write_record,
)
from .topology import TrajectoryTopology, write_trajectory_subset
from .imaging import (
    BondedImager,
    GEOMETRY_ATOL_NM,
    representative_rotation,
    box_lengths as _box_lengths,
    minimum_image as _minimum_image,
)

# Only ordinary monatomic salt is discarded. Bound metals and cofactors require
# an explicit parameter/identity contract, which this preparation does not offer.
_MOBILE_IONS = {
    "NA": "Na",
    "NA+": "Na",
    "Na+": "Na",
    "CL": "Cl",
    "CL-": "Cl",
    "Cl-": "Cl",
    "K": "K",
    "K+": "K",
}


class SphereDefinition(ContractRecord):
    schema_version: Literal[1] = 1
    reference_atom_indices: list[int]
    radius_angstrom: float = Field(gt=0)
    center_method: Literal["unweighted_reference_mean_minimum_image"] = (
        "unweighted_reference_mean_minimum_image"
    )
    membership: Literal["oxygen_distance_lte_radius"] = "oxygen_distance_lte_radius"


class PocketSelection(ContractRecord):
    sphere: SphereDefinition
    center_raw_nm: tuple[float, float, float]
    source_box_vectors_nm: list[list[float]]
    protein_atom_indices: list[int]
    ligand_atom_indices: list[int]
    selected_atom_indices: list[int]
    retained_water_residue_indices: list[int]
    excluded_bulk_water_residue_indices: list[int]
    ghost_residue_indices: list[int]
    removed_mobile_ion_residue_indices: list[int]
    active_total_waters: int


class PocketManifest(ContractRecord):
    schema_version: Literal[2] = 2
    solute_imaging_policy: Literal["bonded_components_near_ligand"] = (
        "bonded_components_near_ligand"
    )
    role: Literal["pocket_hydrated"] = "pocket_hydrated"
    structure: StructureManifest
    selection: PocketSelection
    ligand_sha256: str | None = None
    ligand_template_sha256: str | None = None
    ligand_atom_mapping: dict[int,int] | None = None
    complex_sha256: str
    source_archive_sha256: str
    ligand_resname: str
    protein_states_file: str | None = None
    protein_links_file: str | None = None


def select_pocket(
    topology: TrajectoryTopology,
    coordinates_nm: np.ndarray,
    box_nm: np.ndarray,
    ghosts: set[int],
    sphere: SphereDefinition,
    *,
    ligand_resname: str,
) -> PocketSelection:
    """Use original topology indices; neither PDB labels nor insertion-pool origin matter."""
    xyz = np.asarray(coordinates_nm, dtype=float)
    if xyz.shape != (len(topology.atoms), 3) or not np.isfinite(xyz).all():
        raise ValueError("Pocket coordinates do not match the finite source topology")
    lengths = _box_lengths(box_nm)
    if sphere.radius_angstrom / 10 > min(lengths) / 2:
        raise ValueError("Pocket radius exceeds half the sampled box length")
    residues: dict[int, list[int]] = defaultdict(list)
    for atom in topology.atoms:
        residues[atom.residue_index].append(atom.index)
    bonds = {frozenset(b.atoms) for b in topology.bonds}
    protein, ligand, waters, ions, unsupported = [], [], {}, [], []
    ligand_residues = []
    for residue in topology.residues:
        indices = residues[residue.index]
        if residue.name == ligand_resname:
            ligand.extend(indices)
            ligand_residues.append(residue.index)
        elif residue.name in PROTEIN_NAMES:
            protein.extend(indices)
        elif residue.name in WATER_NAMES:
            elements = Counter(topology.atoms[i].element for i in indices)
            if elements != {"O": 1, "H": 2}:
                raise ValueError(
                    f"Unsupported water composition at topology residue {residue.index}: {dict(elements)}"
                )
            oxygen = next(i for i in indices if topology.atoms[i].element == "O")
            if any(frozenset((oxygen, i)) not in bonds for i in indices if i != oxygen):
                raise ValueError(
                    f"Water residue {residue.index} lacks complete O-H connectivity"
                )
            waters[residue.index] = oxygen
        elif len(indices) == 1 and topology.atoms[
            indices[0]
        ].element == _MOBILE_IONS.get(residue.name):
            ions.append(residue.index)
        else:
            unsupported.append(
                {"index": residue.index, "name": residue.name, "atoms": len(indices)}
            )
    if unsupported:
        raise ValueError(
            f"Unsupported structural components in pocket handoff: {unsupported}"
        )
    if len(ligand_residues) != 1 or not protein:
        raise ValueError(
            "Pocket handoff requires protein and exactly one ligand residue"
        )
    if not ghosts <= set(waters):
        raise ValueError(
            f"Ghost row refers to non-water or absent residues: {sorted(ghosts - set(waters))}"
        )
    refs = sphere.reference_atom_indices
    heavy_ligand = {i for i in ligand if topology.atoms[i].element not in {"H", "D"}}
    if not refs or len(set(refs)) != len(refs) or set(refs) != heavy_ligand:
        raise ValueError(
            "Recorded sphere references must match the sampled ligand heavy atoms"
        )
    origin = xyz[refs[0]]
    center = np.mean(origin + _minimum_image(xyz[refs] - origin, lengths), axis=0)
    retained, bulk = [], []
    for residue, oxygen in waters.items():
        if residue in ghosts:
            continue
        distance = np.linalg.norm(_minimum_image(xyz[oxygen] - center, lengths))
        (retained if distance <= sphere.radius_angstrom / 10 else bulk).append(residue)
    indices = sorted(protein + ligand + [i for r in retained for i in residues[r]])
    return PocketSelection(
        sphere=sphere,
        center_raw_nm=tuple(center),
        source_box_vectors_nm=np.asarray(box_nm).tolist(),
        protein_atom_indices=protein,
        ligand_atom_indices=ligand,
        selected_atom_indices=indices,
        retained_water_residue_indices=retained,
        excluded_bulk_water_residue_indices=bulk,
        ghost_residue_indices=sorted(ghosts),
        removed_mobile_ion_residue_indices=ions,
        active_total_waters=len(waters) - len(ghosts),
    )


def pocket_coordinates(
    topology: TrajectoryTopology,
    raw_nm: np.ndarray,
    view_nm: np.ndarray,
    selection: PocketSelection,
    *,
    raw_periodic: bool = False,
    frame_context: str = "",
) -> tuple[np.ndarray, np.ndarray]:
    """Place selected complete waters near the ligand in the representative view.

    Bond vectors recover the view's rotation independently of molecule imaging.
    Fit residuals reject mismatched frames before any water coordinates are used.
    """
    raw, view = np.asarray(raw_nm, dtype=float), np.asarray(view_nm, dtype=float)
    lengths = _box_lengths(np.asarray(selection.source_box_vectors_nm))
    if (
        raw.shape != view.shape
        or raw.shape != (len(topology.atoms), 3)
        or not np.isfinite(raw).all()
        or not np.isfinite(view).all()
    ):
        raise ValueError("Raw and representative coordinates do not match")
    solute = set(selection.protein_atom_indices + selection.ligand_atom_indices)
    pairs = [b.atoms for b in topology.bonds if set(b.atoms) <= solute]
    if raw_periodic:
        if not np.allclose(raw, view, atol=GEOMETRY_ATOL_NM, rtol=0):
            raise ValueError("Raw periodic fallback does not match the selected raw frame")
        rotation = np.eye(3)
    else:
        rotation = representative_rotation(
            raw, view, lengths, pairs,
            labels=[
                f"{topology.residues[a.residue_index].name}:{a.residue_index}:{a.name}"
                for a in topology.atoms
            ],
            context=frame_context,
        )
    refs = selection.sphere.reference_atom_indices
    center_raw = np.asarray(selection.center_raw_nm)
    imager = BondedImager(
        solute, (b.atoms for b in topology.bonds),
        (a.index for a in topology.atoms if a.element not in {"H", "D"}),
    )
    rebuilt = imager.image(raw, lengths, center_raw, anchor_index=refs[0])
    center_view = rebuilt[refs].mean(axis=0) if raw_periodic else view[refs].mean(axis=0)
    unwrapped_refs = raw[refs[0]] + _minimum_image(raw[refs] - raw[refs[0]], lengths)
    if not np.allclose(
        (unwrapped_refs - center_raw) @ rotation + center_view,
        rebuilt[refs] if raw_periodic else view[refs], atol=GEOMETRY_ATOL_NM, rtol=0,
    ):
        raise ValueError(
            "Representative ligand is split or does not match the selected raw frame"
        )
    result = view.copy()
    protein = selection.protein_atom_indices
    result[protein] = (rebuilt[protein] - center_raw) @ rotation + center_view
    if raw_periodic:
        result[selection.ligand_atom_indices] = rebuilt[selection.ligand_atom_indices]
    by_residue: dict[int, list[int]] = defaultdict(list)
    for atom in topology.atoms:
        by_residue[atom.residue_index].append(atom.index)
    for residue in selection.retained_water_residue_indices:
        atoms = by_residue[residue]
        oxygen = next(i for i in atoms if topology.atoms[i].element == "O")
        oxygen_vector = _minimum_image(raw[oxygen] - center_raw, lengths)
        result[atoms] = (
            oxygen_vector + _minimum_image(raw[atoms] - raw[oxygen], lengths)
        ) @ rotation + center_view
    return result, center_view


def write_pocket(
    topology: TrajectoryTopology,
    coordinates_nm: np.ndarray,
    path: Path,
    selection: PocketSelection,
    *,
    frame_index: int,
    center_view_nm: np.ndarray,
    ligand_resname: str,
) -> StructureManifest:
    """Write a bounded, nonperiodic structure with reversible source identities."""
    manifest = write_trajectory_subset(
        topology,
        coordinates_nm,
        path,
        selection.selected_atom_indices,
        ligand_resname=ligand_resname,
    )
    manifest.role = "pocket_hydrated"
    manifest.coordinate_frame = f"representative_view:raw_frame:{frame_index}"
    manifest.source_frame = frame_index
    manifest.retained_water_indices = selection.retained_water_residue_indices
    manifest.excluded_water_indices = selection.excluded_bulk_water_residue_indices
    manifest.ghost_residue_indices = selection.ghost_residue_indices
    manifest.sphere_center_angstrom = tuple(float(v) for v in center_view_nm * 10)
    manifest.sphere_radius_angstrom = selection.sphere.radius_angstrom
    if topology.protein_states is not None:
        residue_indices = {
            residue_key(r): r.index
            for r in topology.residues
            if r.name in PROTEIN_NAMES
        }
        manifest.protein_states = {
            residue_indices[residue_key(r.residue)]: r.state
            for r in topology.protein_states.residues
            if r.state is not None
        }
    write_record(path.with_suffix(".identity.json"), manifest)
    return manifest

"""Direct-coordinate clustering for PheSA-aligned template poses."""

from __future__ import annotations

import math
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Iterable

import numpy as np
from rdkit import Chem
from rdkit.ML.Cluster import Butina

from .models import TemplatePoseRecord, TemplatePoseStatus


@dataclass(frozen=True)
class TemplateClusteringResult:
    """All updated pose records and the retained cluster representatives."""

    records: tuple[TemplatePoseRecord, ...]
    representatives: tuple[TemplatePoseRecord, ...]


@dataclass(frozen=True)
class _PoseCoordinates:
    """Heavy-atom identity and coordinates for one aligned pose."""

    signature: tuple[tuple[int, int, int], ...]
    coordinates: np.ndarray


def direct_heavy_atom_rmsd(first: np.ndarray, second: np.ndarray) -> float:
    """Compute heavy-atom RMSD without translating, rotating, or aligning coordinates."""
    first_array = np.asarray(first, dtype=float)
    second_array = np.asarray(second, dtype=float)
    if first_array.shape != second_array.shape:
        raise ValueError(
            "Direct RMSD coordinate shapes differ: "
            f"{first_array.shape} != {second_array.shape}."
        )
    if first_array.ndim != 2 or first_array.shape[1] != 3 or first_array.shape[0] == 0:
        raise ValueError("Direct RMSD requires a non-empty N x 3 coordinate array.")
    squared_distances = np.sum(np.square(first_array - second_array), axis=1)
    return float(np.sqrt(np.mean(squared_distances)))


def cluster_template_poses(
    records: Iterable[TemplatePoseRecord],
    *,
    rmsd_cutoff_angstrom: float,
) -> TemplateClusteringResult:
    """Cluster successful alignments and select deterministic representatives."""
    if not math.isfinite(rmsd_cutoff_angstrom) or rmsd_cutoff_angstrom <= 0:
        raise ValueError("rmsd_cutoff_angstrom must be finite and greater than zero.")

    ordered_records = tuple(sorted(records, key=lambda record: (record.pp_weight, record.pose_id)))
    candidates = tuple(
        record for record in ordered_records if record.status is TemplatePoseStatus.ALIGNED
    )
    if not candidates:
        raise ValueError("Cannot cluster template poses because no PheSA alignments succeeded.")

    loaded = tuple(_load_pose_coordinates(record) for record in candidates)
    reference_signature = loaded[0].signature
    for record, pose in zip(candidates[1:], loaded[1:]):
        if pose.signature != reference_signature:
            raise ValueError(
                "Aligned template poses do not preserve query heavy-atom identity/order; "
                f"pose {record.pose_id} differs from {candidates[0].pose_id}."
            )

    condensed_distances = _condensed_distance_matrix(loaded)
    raw_clusters = Butina.ClusterData(
        condensed_distances,
        len(candidates),
        rmsd_cutoff_angstrom,
        isDistData=True,
        reordering=True,
    )

    cluster_members: list[tuple[TemplatePoseRecord, tuple[TemplatePoseRecord, ...]]] = []
    for indices in raw_clusters:
        members = tuple(candidates[index] for index in indices)
        representative = min(members, key=_representative_sort_key)
        cluster_members.append((representative, members))
    cluster_members.sort(key=lambda item: item[0].pose_id)

    updates: dict[str, TemplatePoseRecord] = {}
    representatives: list[TemplatePoseRecord] = []
    for cluster_index, (representative, members) in enumerate(cluster_members, start=1):
        cluster_id = f"cluster-{cluster_index:04d}"
        member_ids = {member.pose_id for member in members}
        for member in members:
            is_representative = member.pose_id == representative.pose_id
            updated = replace(
                member,
                status=(
                    TemplatePoseStatus.RETAINED
                    if is_representative
                    else TemplatePoseStatus.CLUSTER_MEMBER
                ),
                cluster_id=cluster_id,
                cluster_size=len(member_ids),
                is_cluster_representative=is_representative,
            )
            updates[member.pose_id] = updated
            if is_representative:
                representatives.append(updated)

    updated_records = tuple(updates.get(record.pose_id, record) for record in ordered_records)
    return TemplateClusteringResult(
        records=updated_records,
        representatives=tuple(representatives),
    )


def _load_pose_coordinates(record: TemplatePoseRecord) -> _PoseCoordinates:
    if record.aligned_ligand_sdf is None:
        raise ValueError(f"Aligned pose {record.pose_id} has no aligned_ligand_sdf path.")
    path = Path(record.aligned_ligand_sdf)
    if not path.is_file():
        raise ValueError(f"Aligned pose file not found for {record.pose_id}: {path}")
    supplier = Chem.SDMolSupplier(str(path), removeHs=False)
    if len(supplier) != 1 or supplier[0] is None:
        raise ValueError(f"Aligned pose {record.pose_id} must contain one readable molecule: {path}")
    molecule = supplier[0]
    if molecule.GetNumConformers() != 1 or not molecule.GetConformer().Is3D():
        raise ValueError(f"Aligned pose {record.pose_id} must contain one 3D conformer: {path}")

    heavy_atoms = tuple(atom for atom in molecule.GetAtoms() if atom.GetAtomicNum() > 1)
    if not heavy_atoms:
        raise ValueError(f"Aligned pose {record.pose_id} contains no heavy atoms: {path}")
    signature = tuple(
        (atom.GetAtomicNum(), atom.GetFormalCharge(), atom.GetIsotope()) for atom in heavy_atoms
    )
    conformer = molecule.GetConformer()
    coordinates = np.asarray(
        [
            [
                conformer.GetAtomPosition(atom.GetIdx()).x,
                conformer.GetAtomPosition(atom.GetIdx()).y,
                conformer.GetAtomPosition(atom.GetIdx()).z,
            ]
            for atom in heavy_atoms
        ],
        dtype=float,
    )
    return _PoseCoordinates(signature=signature, coordinates=coordinates)


def _condensed_distance_matrix(poses: tuple[_PoseCoordinates, ...]) -> list[float]:
    distances: list[float] = []
    for current_index in range(1, len(poses)):
        for previous_index in range(current_index):
            distances.append(
                direct_heavy_atom_rmsd(
                    poses[current_index].coordinates,
                    poses[previous_index].coordinates,
                )
            )
    return distances


def _representative_sort_key(record: TemplatePoseRecord) -> tuple[float, float, str]:
    if record.total_similarity is None or not math.isfinite(record.total_similarity):
        raise ValueError(f"Aligned pose {record.pose_id} has no finite total PheSA similarity.")
    return (-record.total_similarity, record.pp_weight, record.pose_id)


__all__ = [
    "TemplateClusteringResult",
    "cluster_template_poses",
    "direct_heavy_atom_rmsd",
]

"""Stable pose and provenance records shared by Inducia stages."""

from __future__ import annotations

import csv
import json
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any, Iterable, Literal

from .config import PHESA_PP_WEIGHTS
from .failures import write_manifest_failures


class TemplatePoseStatus(str, Enum):
    """Lifecycle states for one fixed-weight template pose."""

    ALIGNED = "aligned"
    PHESA_FAILED = "phesa_failed"
    CLUSTER_MEMBER = "cluster_member"
    RETAINED = "retained"
    CLASH_FAILED = "clash_failed"


@dataclass(frozen=True)
class TemplatePoseRecord:
    """One PheSA-weight pose with template-stage provenance."""

    pose_id: str
    pp_weight: float
    status: TemplatePoseStatus
    source_pose_index: int = 1
    phesa_job_id: str | None = None
    aligned_ligand_sdf: Path | None = None
    total_similarity: float | None = None
    pharmacophore_similarity: float | None = None
    shape_similarity: float | None = None
    volume_contribution: float | None = None
    cluster_id: str | None = None
    cluster_size: int | None = None
    is_cluster_representative: bool = False
    clashing_residues: tuple[str, ...] = ()
    flexible_residues: tuple[str, ...] = ()
    flexibility_exclusions: tuple[str, ...] = ()
    failure_stage: str | None = None
    failure_message: str | None = None
    diagnostic_paths: dict[str, str] = field(default_factory=dict)
    failure_kind: str | None = None

    def to_manifest_row(self) -> dict[str, Any]:
        """Return a stable CSV row for this pose record."""
        return {
            "pose_id": self.pose_id,
            "mode": "template",
            "source_pose_index": self.source_pose_index,
            "pp_weight": _format_float(self.pp_weight),
            "status": self.status.value,
            "phesa_job_id": self.phesa_job_id or "",
            "aligned_ligand_sdf": str(self.aligned_ligand_sdf or ""),
            "total_similarity": _format_optional_float(self.total_similarity),
            "pharmacophore_similarity": _format_optional_float(
                self.pharmacophore_similarity
            ),
            "shape_similarity": _format_optional_float(self.shape_similarity),
            "volume_contribution": _format_optional_float(self.volume_contribution),
            "cluster_id": self.cluster_id or "",
            "cluster_size": self.cluster_size if self.cluster_size is not None else "",
            "cluster_representative": self.is_cluster_representative,
            "clashing_residue_count": len(self.clashing_residues),
            "clashing_residues": ";".join(self.clashing_residues),
            "flexible_residues": ";".join(self.flexible_residues),
            "flexibility_exclusions": ";".join(self.flexibility_exclusions),
            "diagnostic_paths": json.dumps(self.diagnostic_paths, sort_keys=True),
            "failure_kind": self.failure_kind or "",
            "failure_stage": self.failure_stage or "",
            "failure_message": self.failure_message or "",
        }


@dataclass(frozen=True)
class TemplatePreparationResult:
    """Completed template-preparation records and retained representatives."""

    records: tuple[TemplatePoseRecord, ...]
    representatives: tuple[TemplatePoseRecord, ...]
    alignment_manifest_path: Path
    manifest_path: Path
    protein_links_path: Path | None = None


@dataclass(frozen=True)
class GninaPoseRecord:
    """One normalized gnina pose with exact downstream structure paths."""

    pose_id: str
    mode: Literal["template", "auto"]
    gnina_pose_rank: int
    gnina_job_id: str
    complex_pdb: Path
    protein_pdb: Path
    ligand_sdf: Path
    source_pose_id: str | None = None
    source_pose_index: int = 1
    pp_weight: float | None = None
    total_similarity: float | None = None
    pharmacophore_similarity: float | None = None
    shape_similarity: float | None = None
    volume_contribution: float | None = None
    cluster_id: str | None = None
    cluster_size: int | None = None
    clashing_residues: tuple[str, ...] = ()
    flexible_residues: tuple[str, ...] = ()
    minimized_affinity: float | None = None
    cnn_score: float | None = None
    cnn_affinity: float | None = None
    cnn_vs: float | None = None
    cnn_affinity_variance: float | None = None
    flexibility_exclusions: tuple[str, ...] = ()
    protein_links_path: Path | None = None
    protein_states_path: Path | None = None

    def to_manifest_row(self) -> dict[str, Any]:
        """Return this successful pose in the normalized gnina manifest schema."""
        return {
            "pose_id": self.pose_id,
            "mode": self.mode,
            "status": "completed",
            "source_pose_id": self.source_pose_id or "",
            "source_pose_index": self.source_pose_index,
            "pp_weight": _format_optional_float(self.pp_weight),
            "total_similarity": _format_optional_float(self.total_similarity),
            "pharmacophore_similarity": _format_optional_float(
                self.pharmacophore_similarity
            ),
            "shape_similarity": _format_optional_float(self.shape_similarity),
            "volume_contribution": _format_optional_float(self.volume_contribution),
            "cluster_id": self.cluster_id or "",
            "cluster_size": self.cluster_size if self.cluster_size is not None else "",
            "clashing_residues": ";".join(self.clashing_residues),
            "flexible_residues": ";".join(self.flexible_residues),
            "gnina_job_id": self.gnina_job_id,
            "gnina_pose_rank": self.gnina_pose_rank,
            "minimized_affinity": _format_optional_float(self.minimized_affinity),
            "cnn_score": _format_optional_float(self.cnn_score),
            "cnn_affinity": _format_optional_float(self.cnn_affinity),
            "cnn_vs": _format_optional_float(self.cnn_vs),
            "cnn_affinity_variance": _format_optional_float(self.cnn_affinity_variance),
            "complex_pdb": str(self.complex_pdb),
            "protein_pdb": str(self.protein_pdb),
            "ligand_sdf": str(self.ligand_sdf),
            "failure_message": "",
            "flexibility_exclusions": ";".join(self.flexibility_exclusions),
            "protein_links_path": str(self.protein_links_path or ""),
            "protein_states_path": str(self.protein_states_path or ""),
        }


@dataclass(frozen=True)
class GninaPoseFailure:
    """Failure provenance for one gnina child or expected pose source."""

    pose_id: str
    mode: Literal["template", "auto"]
    failure_message: str
    source_pose_id: str | None = None
    gnina_job_id: str | None = None
    pp_weight: float | None = None
    diagnostic_paths: dict[str, str] = field(default_factory=dict)
    failure_kind: str | None = None

    def to_manifest_row(self) -> dict[str, Any]:
        """Return this failure in the normalized gnina manifest schema."""
        row = {field_name: "" for field_name in GNINA_POSE_MANIFEST_FIELDS}
        row.update(
            {
                "pose_id": self.pose_id,
                "mode": self.mode,
                "status": "failed",
                "source_pose_id": self.source_pose_id or "",
                "gnina_job_id": self.gnina_job_id or "",
                "failure_message": self.failure_message,
                "pp_weight": _format_optional_float(self.pp_weight),
                "diagnostic_paths": json.dumps(self.diagnostic_paths, sort_keys=True),
                "failure_kind": self.failure_kind or "",
            }
        )
        return row


@dataclass(frozen=True)
class GninaGenerationResult:
    """Normalized successes, failures, and manifest for one gnina generation phase."""

    poses: tuple[GninaPoseRecord, ...]
    failures: tuple[GninaPoseFailure, ...]
    manifest_path: Path


@dataclass(frozen=True)
class DownstreamPoseRecord:
    """GRAND, shortlist, and OpenBPMD provenance for one GNINA survivor."""

    pose: GninaPoseRecord
    grand_job_id: str | None = None
    grand_status: Literal["pending", "completed", "failed"] = "pending"
    hydrated_complex_pdb: Path | None = None
    hydrated_pocket_manifest: Path | None = None
    hydrated_protein_pdb: Path | None = None
    hydrated_ligand_sdf: Path | None = None
    hydrated_protein_states_path: Path | None = None
    hydrated_protein_links_path: Path | None = None
    cnnscore_rank: int | None = None
    selected_for_openbpmd: bool = False
    selection_status: Literal["pending", "selected", "not_selected", "failed"] = (
        "pending"
    )
    openbpmd_job_id: str | None = None
    openbpmd_status: Literal["not_run", "completed", "failed"] = "not_run"
    comp_score: float | None = None
    pose_score: float | None = None
    contact_score: float | None = None
    failure_stage: str | None = None
    failure_message: str | None = None
    diagnostic_paths: dict[str, str] = field(default_factory=dict)
    failure_kind: str | None = None

    def to_manifest_row(self) -> dict[str, Any]:
        """Return a flat downstream provenance row."""
        pose_row = self.pose.to_manifest_row()
        return {
            "pose_id": self.pose.pose_id,
            "mode": self.pose.mode,
            "source_pose_id": self.pose.source_pose_id or "",
            "source_pose_index": self.pose.source_pose_index,
            "pp_weight": _format_optional_float(self.pose.pp_weight),
            "total_similarity": _format_optional_float(self.pose.total_similarity),
            "pharmacophore_similarity": _format_optional_float(
                self.pose.pharmacophore_similarity
            ),
            "shape_similarity": _format_optional_float(self.pose.shape_similarity),
            "volume_contribution": _format_optional_float(
                self.pose.volume_contribution
            ),
            "cluster_id": self.pose.cluster_id or "",
            "cluster_size": (
                self.pose.cluster_size if self.pose.cluster_size is not None else ""
            ),
            "clashing_residues": ";".join(self.pose.clashing_residues),
            "flexible_residues": ";".join(self.pose.flexible_residues),
            "gnina_job_id": self.pose.gnina_job_id,
            "gnina_pose_rank": self.pose.gnina_pose_rank,
            "minimized_affinity": pose_row["minimized_affinity"],
            "cnn_score": pose_row["cnn_score"],
            "cnn_affinity": pose_row["cnn_affinity"],
            "cnn_vs": pose_row["cnn_vs"],
            "cnn_affinity_variance": pose_row["cnn_affinity_variance"],
            "gnina_complex_pdb": str(self.pose.complex_pdb),
            "gnina_protein_pdb": str(self.pose.protein_pdb),
            "gnina_ligand_sdf": str(self.pose.ligand_sdf),
            "grand_job_id": self.grand_job_id or "",
            "grand_status": self.grand_status,
            "hydrated_complex_pdb": str(self.hydrated_complex_pdb or ""),
            "hydrated_pocket_manifest": str(self.hydrated_pocket_manifest or ""),
            "hydrated_protein_pdb": str(self.hydrated_protein_pdb or ""),
            "hydrated_ligand_sdf": str(self.hydrated_ligand_sdf or ""),
            "hydrated_protein_states_path": str(
                self.hydrated_protein_states_path or ""
            ),
            "hydrated_protein_links_path": str(self.hydrated_protein_links_path or ""),
            "cnnscore_rank": self.cnnscore_rank or "",
            "selected_for_openbpmd": self.selected_for_openbpmd,
            "selection_status": self.selection_status,
            "openbpmd_job_id": self.openbpmd_job_id or "",
            "openbpmd_status": self.openbpmd_status,
            "comp_score": _format_optional_float(self.comp_score),
            "pose_score": _format_optional_float(self.pose_score),
            "contact_score": _format_optional_float(self.contact_score),
            "failure_stage": self.failure_stage or "",
            "failure_message": self.failure_message or "",
            "diagnostic_paths": json.dumps(self.diagnostic_paths, sort_keys=True),
            "failure_kind": self.failure_kind or "",
        }


@dataclass(frozen=True)
class DownstreamFanoutResult:
    """Complete per-pose state and manifest after GRAND/OpenBPMD fan-out."""

    records: tuple[DownstreamPoseRecord, ...]
    manifest_path: Path

    @property
    def scored(self) -> tuple[DownstreamPoseRecord, ...]:
        """Return records with successful finite OpenBPMD scores."""
        return tuple(
            record
            for record in self.records
            if record.openbpmd_status == "completed" and record.comp_score is not None
        )


TEMPLATE_POSE_MANIFEST_FIELDS: tuple[str, ...] = (
    "pose_id",
    "mode",
    "source_pose_index",
    "pp_weight",
    "status",
    "phesa_job_id",
    "aligned_ligand_sdf",
    "total_similarity",
    "pharmacophore_similarity",
    "shape_similarity",
    "volume_contribution",
    "cluster_id",
    "cluster_size",
    "cluster_representative",
    "clashing_residue_count",
    "clashing_residues",
    "flexible_residues",
    "flexibility_exclusions",
    "failure_stage",
    "failure_message",
    "diagnostic_paths",
    "failure_kind",
)

GNINA_POSE_MANIFEST_FIELDS: tuple[str, ...] = (
    "pose_id",
    "mode",
    "status",
    "source_pose_id",
    "source_pose_index",
    "pp_weight",
    "total_similarity",
    "pharmacophore_similarity",
    "shape_similarity",
    "volume_contribution",
    "cluster_id",
    "cluster_size",
    "clashing_residues",
    "flexible_residues",
    "flexibility_exclusions",
    "protein_links_path",
    "protein_states_path",
    "gnina_job_id",
    "gnina_pose_rank",
    "minimized_affinity",
    "cnn_score",
    "cnn_affinity",
    "cnn_vs",
    "cnn_affinity_variance",
    "complex_pdb",
    "protein_pdb",
    "ligand_sdf",
    "failure_message",
    "diagnostic_paths",
    "failure_kind",
)

DOWNSTREAM_MANIFEST_FIELDS: tuple[str, ...] = (
    "pose_id",
    "mode",
    "source_pose_id",
    "source_pose_index",
    "pp_weight",
    "total_similarity",
    "pharmacophore_similarity",
    "shape_similarity",
    "volume_contribution",
    "cluster_id",
    "cluster_size",
    "clashing_residues",
    "flexible_residues",
    "gnina_job_id",
    "gnina_pose_rank",
    "minimized_affinity",
    "cnn_score",
    "cnn_affinity",
    "cnn_vs",
    "cnn_affinity_variance",
    "gnina_complex_pdb",
    "gnina_protein_pdb",
    "gnina_ligand_sdf",
    "grand_job_id",
    "grand_status",
    "hydrated_complex_pdb",
    "hydrated_pocket_manifest",
    "hydrated_protein_pdb",
    "hydrated_ligand_sdf",
    "hydrated_protein_states_path",
    "hydrated_protein_links_path",
    "cnnscore_rank",
    "selected_for_openbpmd",
    "selection_status",
    "openbpmd_job_id",
    "openbpmd_status",
    "comp_score",
    "pose_score",
    "contact_score",
    "failure_stage",
    "failure_message",
    "diagnostic_paths",
    "failure_kind",
)


def template_pose_id(pp_weight: float) -> str:
    """Return the stable pose identifier for one fixed PheSA weight."""
    if not any(abs(pp_weight - expected) <= 1.0e-8 for expected in PHESA_PP_WEIGHTS):
        raise ValueError(
            f"pp_weight is not in the fixed Inducia PheSA schedule: {pp_weight}"
        )
    hundredths = round(pp_weight * 100)
    return f"template-w{hundredths:03d}"


def write_template_pose_manifest(
    records: Iterable[TemplatePoseRecord],
    path: Path,
) -> Path:
    """Atomically write template pose provenance in deterministic record order."""
    target = path.resolve()
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_name(f".{target.name}.tmp")
    ordered_records = sorted(
        records, key=lambda record: (record.pp_weight, record.pose_id)
    )
    with temporary.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=TEMPLATE_POSE_MANIFEST_FIELDS)
        writer.writeheader()
        for record in ordered_records:
            writer.writerow(record.to_manifest_row())
    temporary.replace(target)
    write_manifest_failures(target, "template")
    return target


def write_gnina_pose_manifest(
    poses: Iterable[GninaPoseRecord],
    failures: Iterable[GninaPoseFailure],
    path: Path,
) -> Path:
    """Atomically write normalized gnina successes and failures."""
    target = path.resolve()
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_name(f".{target.name}.tmp")
    rows = [pose.to_manifest_row() for pose in poses]
    rows.extend(failure.to_manifest_row() for failure in failures)
    rows.sort(
        key=lambda row: (
            str(row["mode"]),
            str(row["pose_id"]),
            str(row["status"]),
        )
    )
    with temporary.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=GNINA_POSE_MANIFEST_FIELDS)
        writer.writeheader()
        for row in rows:
            writer.writerow(
                {
                    field_name: row.get(field_name, "")
                    for field_name in GNINA_POSE_MANIFEST_FIELDS
                }
            )
    temporary.replace(target)
    write_manifest_failures(target, "gnina")
    return target


def write_downstream_manifest(
    records: Iterable[DownstreamPoseRecord],
    path: Path,
) -> Path:
    """Atomically persist downstream records in stable pose order."""
    target = path.resolve()
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_name(f".{target.name}.tmp")
    ordered_records = sorted(records, key=lambda record: record.pose.pose_id)
    with temporary.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=DOWNSTREAM_MANIFEST_FIELDS)
        writer.writeheader()
        for record in ordered_records:
            writer.writerow(record.to_manifest_row())
    temporary.replace(target)
    write_manifest_failures(target, "downstream")
    return target


def _format_optional_float(value: object) -> str:
    if value is None:
        return ""
    try:
        return _format_float(float(value))
    except (TypeError, ValueError):
        return str(value)


def _format_float(value: float) -> str:
    return format(float(value), ".12g")


__all__ = [
    "DOWNSTREAM_MANIFEST_FIELDS",
    "DownstreamFanoutResult",
    "DownstreamPoseRecord",
    "GNINA_POSE_MANIFEST_FIELDS",
    "GninaGenerationResult",
    "GninaPoseFailure",
    "GninaPoseRecord",
    "TEMPLATE_POSE_MANIFEST_FIELDS",
    "TemplatePoseRecord",
    "TemplatePoseStatus",
    "TemplatePreparationResult",
    "template_pose_id",
    "write_gnina_pose_manifest",
    "write_downstream_manifest",
    "write_template_pose_manifest",
]

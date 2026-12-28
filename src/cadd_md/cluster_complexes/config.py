"""Validated configuration for ``md/cluster-complexes``."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any, Literal

from caddforge.config import BaseConfig
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

_RESIDUE = re.compile(r"^(?P<chain>[^:\s]+):(?P<number>-?\d+)(?P<icode>[A-Za-z]?)$")
_PREFIX = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]{0,31}$")


class PocketSettings(BaseModel):
    """Which receptor residues define the binding site."""

    model_config = ConfigDict(extra="forbid")

    mode: Literal["auto", "residues"] = Field(
        default="auto",
        description=(
            "auto: residues with any heavy atom within cutoff_angstrom of any ligand heavy "
            "atom of any pose in the group (union, evaluated in each pose's own complex). "
            "residues: the listed residues."
        ),
    )
    residues: list[str] = Field(
        default_factory=list,
        description=(
            "Pocket as 'chain:number[insertion code]' in the numbering of the group's "
            "reference receptor (mode: residues)."
        ),
        examples=[["A:194", "A:195"]],
    )
    cutoff_angstrom: float = Field(default=6.0, gt=0, description="Heavy-atom distance for mode auto.")
    min_residues: int = Field(
        default=3, ge=3, description="Minimum pocket residues with C-alpha atoms for superposition."
    )

    @field_validator("residues")
    @classmethod
    def _residues(cls, values: list[str]) -> list[str]:
        for value in values:
            parse_residue_key(value)
        if len(set(values)) != len(values):
            raise ValueError("pocket.residues must be unique")
        return values

    @model_validator(mode="after")
    def _mode(self) -> PocketSettings:
        if self.mode == "residues" and len(self.residues) < self.min_residues:
            raise ValueError(f"pocket.mode residues needs at least {self.min_residues} residues")
        if self.mode == "auto" and self.residues:
            raise ValueError("pocket.residues requires pocket.mode: residues")
        return self


class SuperpositionSettings(BaseModel):
    """Pairwise Kabsch superposition on pocket C-alpha atoms."""

    model_config = ConfigDict(extra="forbid")

    outlier_cutoff_angstrom: float = Field(
        default=2.0,
        gt=0,
        description=(
            "C-alpha atoms deviating more than this after a fit are excluded from the next "
            "fit. Reported pocket C-alpha RMSD always uses every common pocket C-alpha."
        ),
    )
    max_iterations: int = Field(default=5, ge=1, description="Maximum outlier-rejection rounds.")
    min_core_fraction: float = Field(
        default=0.5, gt=0, le=1, description="Never fit on fewer than this fraction of common C-alpha atoms."
    )


class CriteriaSettings(BaseModel):
    """Joint clustering criteria; null disables a criterion.

    Two hypotheses can join a cluster only if every enabled criterion is within its
    threshold (complete linkage on ``max(metric / threshold)``). These are starting
    values that require benchmarking, not validated defaults.
    """

    model_config = ConfigDict(extra="forbid")

    ligand_rmsd_angstrom: float | None = Field(
        default=1.5, gt=0, description="Symmetry-corrected ligand heavy-atom RMSD after pocket superposition."
    )
    pocket_ca_rmsd_angstrom: float | None = Field(default=1.0, gt=0, description="Pocket C-alpha RMSD.")
    sidechain_rmsd_angstrom: float | None = Field(
        default=1.5, gt=0, description="Pocket side-chain heavy-atom RMSD with flip-equivalent atoms."
    )
    sidechain_aggregate: Literal["pooled", "max_residue"] = Field(
        default="pooled",
        description=(
            "pooled: RMSD over all comparable pocket side-chain atoms (a single residue's "
            "rotamer change is diluted by the pocket size). max_residue: the largest "
            "per-residue side-chain RMSD (sensitive to one residue, including flexible "
            "rim residues). Both are always reported."
        ),
    )
    interaction_similarity: float | None = Field(
        default=0.8,
        ge=0,
        lt=1,
        description="Minimum Tanimoto similarity of the residue contact fingerprints.",
    )

    @model_validator(mode="after")
    def _any(self) -> CriteriaSettings:
        if all(
            value is None
            for value in (
                self.ligand_rmsd_angstrom,
                self.pocket_ca_rmsd_angstrom,
                self.sidechain_rmsd_angstrom,
                self.interaction_similarity,
            )
        ):
            raise ValueError("Enable at least one clustering criterion")
        return self


class ContactSettings(BaseModel):
    """Heavy-atom contact fingerprint (geometric; no hydrogen or angle terms)."""

    model_config = ConfigDict(extra="forbid")

    contact_cutoff_angstrom: float = Field(default=4.0, gt=0, description="Any heavy-atom contact.")
    polar_cutoff_angstrom: float = Field(
        default=3.5, gt=0, description="Ligand N/O to residue N/O (hydrogen-bond-like, no angle check)."
    )
    hydrophobic_cutoff_angstrom: float = Field(
        default=4.0, gt=0, description="Ligand C/Cl/Br/I to residue side-chain carbon."
    )
    ionic_cutoff_angstrom: float = Field(
        default=4.0,
        gt=0,
        description=(
            "Formally charged ligand atom to an oppositely charged residue group, assuming "
            "standard states (Asp/Glu negative, Lys/Arg positive)."
        ),
    )


class PreferenceRule(BaseModel):
    """Ordered preference on one manifest column for representative selection."""

    model_config = ConfigDict(extra="forbid")

    column: str = Field(description="Manifest column, for example qc_class.", examples=["qc_class"])
    values: list[str] = Field(
        min_length=1,
        description="Values from most to least preferred; unlisted or missing values rank last.",
        examples=[["plausible", "repairable"]],
    )

    @field_validator("values")
    @classmethod
    def _unique(cls, values: list[str]) -> list[str]:
        if len(set(values)) != len(values):
            raise ValueError("representative.prefer values must be unique")
        return values


class RepresentativeSettings(BaseModel):
    """How each cluster's representative is chosen.

    Members are ranked by the ``prefer`` rules in order, then by summed distance to
    the other members (the medoid), then by ``pose_id``. Without rules the
    representative is the medoid. Do not prefer by native confidence scores across
    engines; they are not comparable.
    """

    model_config = ConfigDict(extra="forbid")

    prefer: list[PreferenceRule] = Field(
        default_factory=list,
        description="Ordered column preferences applied before the medoid criterion.",
    )

    @field_validator("prefer")
    @classmethod
    def _columns(cls, rules: list[PreferenceRule]) -> list[PreferenceRule]:
        columns = [rule.column for rule in rules]
        if len(set(columns)) != len(columns):
            raise ValueError("representative.prefer columns must be unique")
        return rules


class ClusterComplexesConfig(BaseConfig):
    """Joint receptor-ligand clustering of complexes from any producer."""

    model_config = ConfigDict(extra="forbid")

    pose_manifest_paths: list[Path] = Field(
        min_length=1,
        description=(
            "Pose manifests (CSV) with pose_id, pose_file, source_record_index and "
            "receptor_file; relative paths resolve against each manifest's directory."
        ),
    )
    group_by: list[str] = Field(
        default_factory=lambda: ["ligand_id"],
        min_length=1,
        description="Manifest columns defining independent clustering groups (one ligand graph per group).",
    )
    residue_mapping: Literal["numbering", "sequence_alignment"] = Field(
        default="numbering",
        description=(
            "numbering: residues correspond by chain id, number and insertion code (exact "
            "for predictions of one sequence and receptors derived from them). "
            "sequence_alignment: per-chain global alignment to the group's reference receptor."
        ),
    )
    min_pocket_residue_identity: float = Field(
        default=0.9,
        ge=0,
        le=1,
        description=(
            "Minimum fraction of mapped pocket residues whose residue name matches the "
            "reference; lower values make the pose unprocessable (catches shifted numbering)."
        ),
    )
    pocket: PocketSettings = Field(default_factory=PocketSettings)
    superposition: SuperpositionSettings = Field(default_factory=SuperpositionSettings)
    criteria: CriteriaSettings = Field(default_factory=CriteriaSettings)
    contacts: ContactSettings = Field(default_factory=ContactSettings)
    representative: RepresentativeSettings = Field(default_factory=RepresentativeSettings)
    cluster_id_prefix: str | None = Field(
        default=None,
        description=(
            "Prefix of cluster ids (for example c1 and c2 for two clustering stages of the "
            "same groups), so ids from different runs over the same groups never collide."
        ),
    )
    max_symmetry_matches: int = Field(
        default=10000, ge=1, description="Maximum ligand graph automorphisms for symmetry-corrected RMSD."
    )
    support_columns: list[str] = Field(
        default_factory=lambda: ["source", "engine", "seed"],
        description="Optional provenance columns whose value counts are recorded per cluster.",
    )
    allow_excluded_poses: bool = Field(
        default=False,
        description=(
            "Accept unprocessable poses (unreadable files, ligand graph mismatch, no pocket "
            "superposition). They are always reported; by default they fail the job."
        ),
    )
    write_pairwise_metrics: bool = Field(
        default=True, description="Write every pairwise metric to pairwise_metrics.csv.gz."
    )

    @model_validator(mode="after")
    def _validate(self) -> ClusterComplexesConfig:
        # Workers start in the run directory; inputs must not depend on the cwd.
        self.pose_manifest_paths = [Path(path).expanduser().resolve() for path in self.pose_manifest_paths]
        if len(set(self.pose_manifest_paths)) != len(self.pose_manifest_paths):
            raise ValueError("pose_manifest_paths must be unique")
        if len(set(self.group_by)) != len(self.group_by):
            raise ValueError("group_by columns must be unique")
        if self.cluster_id_prefix is not None and not _PREFIX.match(self.cluster_id_prefix):
            raise ValueError("cluster_id_prefix uses letters, digits, '-' and '_' (at most 32 characters)")
        return self

    @classmethod
    def example_dict(cls) -> dict[str, Any]:
        """Editable example exposing every field."""
        example = super().example_dict()
        example.update(
            {
                "pose_manifest_paths": ["results/predict/usable_pose_manifest.csv"],
                "group_by": ["microstate_id"],
                "residue_mapping": "numbering",
                "min_pocket_residue_identity": 0.9,
                "pocket": PocketSettings().model_dump(mode="json"),
                "superposition": SuperpositionSettings().model_dump(mode="json"),
                "criteria": CriteriaSettings().model_dump(mode="json"),
                "contacts": ContactSettings().model_dump(mode="json"),
                "representative": {"prefer": [{"column": "qc_class", "values": ["plausible", "repairable"]}]},
                "cluster_id_prefix": None,
                "max_symmetry_matches": 10000,
                "support_columns": ["source", "engine", "seed"],
                "allow_excluded_poses": False,
                "write_pairwise_metrics": True,
            }
        )
        return example


ResidueKey = tuple[str, int, str]


def parse_residue_key(value: str) -> ResidueKey:
    """Parse ``chain:number[icode]`` (for example ``A:194`` or ``H:100A``)."""
    match = _RESIDUE.match(value.strip())
    if match is None:
        raise ValueError(f"Residue {value!r} must be 'chain:number[insertion code]'")
    return match["chain"], int(match["number"]), match["icode"]


def format_residue_key(key: ResidueKey) -> str:
    """Inverse of :func:`parse_residue_key`."""
    chain, number, icode = key
    return f"{chain}:{number}{icode}"

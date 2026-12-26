"""Validated configuration models for the Inducia workflow."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, StrictInt, model_validator

from caddforge.config import BaseConfig

PHESA_PP_WEIGHTS: tuple[float, ...] = tuple(index / 20 for index in range(21))


class _SettingsModel(BaseModel):
    """Strict base model for one Inducia child-stage settings group."""

    model_config = ConfigDict(extra="forbid")


class PhesaSettings(_SettingsModel):
    """Settings for the fixed-weight PheSA alignment phase."""

    max_confs: int = Field(default=200, ge=1)


class ClusteringSettings(_SettingsModel):
    """Settings for clustering PheSA-aligned template poses."""

    rmsd_cutoff_angstrom: float = Field(default=1.0, gt=0)


class ClashDetectionSettings(_SettingsModel):
    """Settings for protein-ligand van der Waals clash detection."""

    allowed_vdw_overlap_angstrom: float = Field(default=0.4, ge=0)


def _installed(role: str, **kwargs: Any) -> dict[str, Any]:
    """Identify worker-owned defaults in client forms without restricting native use."""
    return {"x-caddforge-resource": {"role": role, "host_source": "the installed engine defaults"}, **kwargs}


class GninaSettings(_SettingsModel):
    """Settings owned by Inducia and forwarded to gnina child jobs."""

    gnina_executable: str = Field(default="gnina", min_length=1, json_schema_extra=_installed("executable"))
    auto_flex_radius_angstrom: float = Field(default=3.5, gt=0)
    auto_max_flexible_residues: int = Field(default=12, ge=1)
    num_modes: int = Field(default=9, ge=1)
    exhaustiveness: int | None = Field(default=None, ge=1)
    min_rmsd_filter: float | None = Field(default=None, ge=0)
    scoring: Literal[
        "dkoes_fast",
        "ad4_scoring",
        "dkoes_scoring",
        "dkoes_scoring_old",
        "vina",
        "vinardo",
    ] | None = None
    cnn_scoring: Literal[
        "rescore",
        "refinement",
        "metrorescore",
        "metrorefine",
        "all",
    ] = "rescore"
    cnn: str | None = Field(default=None, json_schema_extra=_installed("engine resource"))
    cnn_model: Path | None = Field(default=None, json_schema_extra=_installed("engine resource"))
    cpu: int | None = Field(default=None, ge=1)
    seed: int | None = Field(default=None, ge=0)
    add_hydrogens: Literal["on", "off"] | None = None
    device: int | None = Field(default=None, ge=0)
    no_gpu: bool | None = None
    pose_sort_order: Literal["CNNscore", "CNNaffinity", "Energy"] = "CNNscore"
    autobox_add: float = Field(default=4.0, ge=0)
    autobox_extend: int | None = Field(default=None, ge=0)
    extra_gnina_args: list[str] = Field(default_factory=list, json_schema_extra=_installed("arguments", default=[]))

    @model_validator(mode="after")
    def _validate_settings(self) -> "GninaSettings":
        self.gnina_executable = self.gnina_executable.strip()
        if not self.gnina_executable:
            raise ValueError("gnina.gnina_executable must not be blank.")
        if self.device is not None and self.no_gpu:
            raise ValueError("gnina.device and gnina.no_gpu cannot be configured together.")
        if self.cnn_model is not None:
            model_path = self.cnn_model.expanduser()
            if not model_path.is_file():
                raise ValueError(f"gnina.cnn_model not found: {self.cnn_model}")
            self.cnn_model = model_path.resolve()
        reserved_protocol_args = {
            "--cnn_scoring",
            "--flex",
            "--flexdist",
            "--flexdist_ligand",
            "--flex_max",
            "--flexres",
            "--ligand",
            "--minimize",
            "--num_modes",
            "--out",
            "--out_flex",
            "--pose_sort_order",
            "--receptor",
        }
        duplicated = sorted(set(self.extra_gnina_args) & reserved_protocol_args)
        if duplicated:
            joined = ", ".join(duplicated)
            raise ValueError(
                "gnina.extra_gnina_args cannot override Inducia protocol options: "
                f"{joined}."
            )
        return self


class GrandSettings(_SettingsModel):
    """Scientific settings forwarded to GRAND child jobs."""

    sphere_radius_angstrom: float = Field(default=10.0, gt=0)
    n_ghost_waters: int = Field(default=150, ge=1)
    nonbonded_cutoff_nm: float = Field(default=0.9, gt=0)
    temperature_kelvin: float = Field(default=300.0, gt=0)
    initialization_passes: int = Field(default=7500, ge=1)
    max_production_passes: int = Field(default=100000, ge=1)
    ph: float = 7.4
    padding_nm: float = Field(default=1.2, gt=0)
    ionic_strength_molar: float = Field(default=0.15, ge=0)
    align_selection: str | None = None
    frame_analysis_interval: int = Field(default=1, ge=1)

    @model_validator(mode="after")
    def _normalize_alignment_selection(self) -> "GrandSettings":
        if self.align_selection is not None:
            self.align_selection = self.align_selection.strip() or None
        return self


class OpenBPMDSettings(_SettingsModel):
    """Settings for the CNNscore-shortlisted OpenBPMD child jobs."""

    max_input_complexes: int | None = Field(default=None, ge=1)
    ligand_net_charge: StrictInt | None = None
    solvent_padding_angstrom: float = Field(default=10.0, gt=0, allow_inf_nan=False)
    openbpmd_script_path: Path | None = Field(default=None, json_schema_extra=_installed("engine resource"))
    nreps: int = Field(default=10, ge=1)
    hill_height: float = Field(default=0.05, gt=0)
    deposit_interval_ps: float = Field(default=1.0, gt=0)

    @model_validator(mode="after")
    def _validate_script_path(self) -> "OpenBPMDSettings":
        if self.openbpmd_script_path is not None:
            script_path = self.openbpmd_script_path.expanduser()
            if not script_path.is_file():
                raise ValueError(
                    f"openbpmd.openbpmd_script_path not found: {self.openbpmd_script_path}"
                )
            self.openbpmd_script_path = script_path.resolve()
        return self


class ProgressSettings(_SettingsModel):
    """Operational progress reporting settings for composite child phases."""

    interval_seconds: int = Field(default=30, ge=1, le=3600)


class InduciaConfig(BaseConfig):
    """Validated configuration for the two-mode Inducia protocol."""

    model_config = ConfigDict(arbitrary_types_allowed=True, extra="forbid")

    mode: Literal["template", "auto"]
    receptor_pdb_path: Path
    residue_states: dict[str, str] = Field(
        default_factory=dict,
        description="Preserved receptor states keyed by chain:number[:insertion].",
    )
    query_ligand_sdf_path: Path
    template_ligand_sdf_path: Path | None = None
    autobox_ligand_path: Path | None = None
    box_center: tuple[float, float, float] | None = None
    box_size: tuple[float, float, float] | None = None
    ligand_resname: str = Field(default="LIG", min_length=1, max_length=3)
    max_local_workers: int = Field(default=1, ge=1)

    phesa: PhesaSettings = Field(default_factory=PhesaSettings)
    clustering: ClusteringSettings = Field(default_factory=ClusteringSettings)
    clash_detection: ClashDetectionSettings = Field(default_factory=ClashDetectionSettings)
    gnina: GninaSettings = Field(default_factory=GninaSettings)
    grand: GrandSettings = Field(default_factory=GrandSettings)
    openbpmd: OpenBPMDSettings = Field(default_factory=OpenBPMDSettings)
    progress: ProgressSettings = Field(default_factory=ProgressSettings)

    output_dir_name: str = "output"
    ranking_table_filename: str = "ranking_table.csv"
    pose_manifest_filename: str = "pose_manifest.csv"
    best_complex_filename: str = "best_complex.pdb"
    best_protein_filename: str = "best_protein.pdb"
    best_ligand_filename: str = "best_ligand.sdf"

    @model_validator(mode="after")
    def _validate_protocol(self) -> "InduciaConfig":
        self.receptor_pdb_path = self._validate_file(
            self.receptor_pdb_path,
            field_name="receptor_pdb_path",
            suffixes={".pdb"},
        )
        self.query_ligand_sdf_path = self._validate_single_3d_sdf(
            self.query_ligand_sdf_path,
            field_name="query_ligand_sdf_path",
        )
        if self.template_ligand_sdf_path is not None:
            self.template_ligand_sdf_path = self._validate_single_3d_sdf(
                self.template_ligand_sdf_path,
                field_name="template_ligand_sdf_path",
            )
        if self.autobox_ligand_path is not None:
            self.autobox_ligand_path = self._validate_single_3d_sdf(
                self.autobox_ligand_path,
                field_name="autobox_ligand_path",
            )

        has_center = self.box_center is not None
        has_size = self.box_size is not None
        has_manual_box = has_center and has_size
        if has_center != has_size:
            raise ValueError("box_center and box_size must be configured together.")
        if self.box_center is not None and not all(math.isfinite(value) for value in self.box_center):
            raise ValueError("box_center values must be finite.")
        if self.box_size is not None and not all(
            math.isfinite(value) and value > 0 for value in self.box_size
        ):
            raise ValueError("box_size values must be finite and greater than zero.")

        if self.mode == "template":
            if self.template_ligand_sdf_path is None:
                raise ValueError("template_ligand_sdf_path is required in template mode.")
            if self.autobox_ligand_path is not None or has_center or has_size:
                raise ValueError(
                    "Template mode uses template_ligand_sdf_path as its autobox reference; "
                    "autobox_ligand_path and manual box fields are not allowed."
                )
        else:
            if self.template_ligand_sdf_path is not None:
                raise ValueError("template_ligand_sdf_path is not allowed in auto mode.")
            if has_manual_box == (self.autobox_ligand_path is not None):
                raise ValueError(
                    "Auto mode requires exactly one search-space definition: "
                    "box_center with box_size, or autobox_ligand_path."
                )

        self.ligand_resname = self.ligand_resname.strip().upper()
        if (
            not self.ligand_resname
            or any(character.isspace() for character in self.ligand_resname)
            or "/" in self.ligand_resname
            or "\\" in self.ligand_resname
        ):
            raise ValueError(
                "ligand_resname must contain 1 to 3 non-whitespace characters and no path separator."
            )
        if self.backend not in {"local", "slurm"}:
            raise ValueError("backend must be either 'local' or 'slurm'.")
        self._validate_output_names()
        return self

    @staticmethod
    def _validate_file(path: Path, *, field_name: str, suffixes: set[str]) -> Path:
        normalized = path.expanduser()
        if not normalized.is_file():
            raise ValueError(f"{field_name} not found: {path}")
        if normalized.suffix.lower() not in suffixes:
            expected = ", ".join(sorted(suffixes))
            raise ValueError(f"{field_name} must use one of these suffixes: {expected}.")
        return normalized.resolve()

    @classmethod
    def _validate_single_3d_sdf(cls, path: Path, *, field_name: str) -> Path:
        normalized = cls._validate_file(
            path,
            field_name=field_name,
            suffixes={".sd", ".sdf"},
        )
        try:
            from rdkit import Chem
        except Exception as exc:  # pragma: no cover - required package dependency
            raise RuntimeError("Inducia configuration validation requires RDKit.") from exc

        supplier = Chem.SDMolSupplier(str(normalized), removeHs=False)
        if len(supplier) != 1 or supplier[0] is None:
            raise ValueError(f"{field_name} must contain exactly one readable molecule.")
        molecule = supplier[0]
        if molecule.GetNumConformers() != 1 or not molecule.GetConformer().Is3D():
            raise ValueError(f"{field_name} must contain exactly one 3D conformer.")
        return normalized

    def _validate_output_names(self) -> None:
        names = {
            "output_dir_name": self.output_dir_name,
            "ranking_table_filename": self.ranking_table_filename,
            "pose_manifest_filename": self.pose_manifest_filename,
            "best_complex_filename": self.best_complex_filename,
            "best_protein_filename": self.best_protein_filename,
            "best_ligand_filename": self.best_ligand_filename,
        }
        for field_name, value in names.items():
            if not value.strip():
                raise ValueError(f"{field_name} must not be empty.")
            if Path(value).name != value or "/" in value or "\\" in value:
                raise ValueError(f"{field_name} must be a name, not a path.")
        expected_suffixes = {
            "ranking_table_filename": ".csv",
            "pose_manifest_filename": ".csv",
            "best_complex_filename": ".pdb",
            "best_protein_filename": ".pdb",
            "best_ligand_filename": ".sdf",
        }
        for field_name, suffix in expected_suffixes.items():
            if Path(getattr(self, field_name)).suffix.lower() != suffix:
                raise ValueError(f"{field_name} must end with {suffix}.")

    @classmethod
    def example_dict(cls) -> dict[str, Any]:
        """Return a complete template-mode example for CLI configuration discovery."""
        example = super().example_dict()
        example.update(
            {
                "backend": "local",
                "mode": "template",
                "receptor_pdb_path": "receptor.pdb",
                "query_ligand_sdf_path": "query_ligand.sdf",
                "template_ligand_sdf_path": "known_binder.sdf",
                "autobox_ligand_path": None,
                "box_center": None,
                "box_size": None,
                "ligand_resname": "LIG",
                "max_local_workers": 1,
                "phesa": PhesaSettings().model_dump(mode="json"),
                "clustering": ClusteringSettings().model_dump(mode="json"),
                "clash_detection": ClashDetectionSettings().model_dump(mode="json"),
                "gnina": GninaSettings().model_dump(mode="json"),
                "grand": GrandSettings().model_dump(mode="json"),
                "openbpmd": OpenBPMDSettings().model_dump(mode="json"),
                "progress": ProgressSettings().model_dump(mode="json"),
                "output_dir_name": "output",
                "ranking_table_filename": "ranking_table.csv",
                "pose_manifest_filename": "pose_manifest.csv",
                "best_complex_filename": "best_complex.pdb",
                "best_protein_filename": "best_protein.pdb",
                "best_ligand_filename": "best_ligand.sdf",
            }
        )
        return example


__all__ = [
    "ClashDetectionSettings",
    "ClusteringSettings",
    "GninaSettings",
    "GrandSettings",
    "InduciaConfig",
    "OpenBPMDSettings",
    "PHESA_PP_WEIGHTS",
    "PhesaSettings",
    "ProgressSettings",
]

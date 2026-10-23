"""Validated, unit-explicit GaMD simulation and analysis contracts."""

from __future__ import annotations

from pathlib import Path
from typing import Annotated, Literal, Any
import math

from pydantic import BaseModel, ConfigDict, Field, StrictInt, model_validator
from caddforge.config import BaseConfig

Positive = Annotated[float, Field(gt=0, allow_inf_nan=False)]


class Record(BaseModel):
    """Strict nested scientific configuration."""

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)


class CV(Record):
    """One audited coordinate, in nm or degrees unless externally labelled."""

    name: str = Field(pattern=r"^[A-Za-z][A-Za-z0-9_-]*$")
    kind: Literal["distance", "dihedral", "rmsd", "external"]
    selections: list[str] = Field(default_factory=list)
    align_selection: str = "protein and backbone"
    reference_path: Path | None = None
    column: str | None = None
    units: str | None = None
    periodic: bool = False

    @model_validator(mode="after")
    def validate_coordinate(self) -> "CV":
        expected = {"distance": 2, "dihedral": 4, "rmsd": 1, "external": 0}[self.kind]
        if len(self.selections) != expected:
            raise ValueError(f"{self.kind} requires {expected} selections")
        if self.kind == "external" and (not self.column or not self.units):
            raise ValueError("External CVs require column and units")
        if self.kind != "rmsd" and self.reference_path is not None:
            raise ValueError("reference_path applies only to RMSD")
        if self.kind != "external" and self.column is not None:
            raise ValueError("column applies only to external CVs")
        if self.periodic and self.kind not in {"dihedral", "external"}:
            raise ValueError("Only dihedral/external CV histogram domains may be periodic")
        if self.kind == "dihedral":
            self.periodic = True
        if self.kind != "external":
            expected_units = "degree" if self.kind == "dihedral" else "nm"
            if self.units is not None and self.units != expected_units:
                raise ValueError(f"{self.kind} is reported in {expected_units}")
            self.units = expected_units
        return self


class Profile(Record):
    """A histogram with explicit, shared bin edges."""

    name: str = Field(pattern=r"^[A-Za-z][A-Za-z0-9_-]*$")
    cvs: list[str] = Field(min_length=1, max_length=2)
    edges: list[list[float]]

    @model_validator(mode="after")
    def validate_edges(self) -> "Profile":
        if len(self.edges) != len(self.cvs) or len(set(self.cvs)) != len(self.cvs):
            raise ValueError("Each profile axis requires distinct CV and bin edges")
        if any(
            len(e) < 3
            or any(not math.isfinite(x) for x in e)
            or any(b <= a for a, b in zip(e, e[1:]))
            for e in self.edges
        ):
            raise ValueError("Bin edges must be finite and strictly increasing")
        return self


class AnalysisConfig(Record):
    """Reweighting choices; sampling thresholds are explicit screening heuristics."""

    cvs: list[CV] = Field(default_factory=list)
    profiles: list[Profile] = Field(default_factory=list)
    external_tables: list[Path] = Field(default_factory=list)
    min_bin_frames: int = Field(default=50, ge=2)
    bootstrap_samples: int = Field(default=1000, ge=20)
    minimum_block_ps: Positive = 100.0
    minimum_blocks: int = Field(default=10, ge=2)
    anharmonicity_warning: Positive = 0.1

    @model_validator(mode="after")
    def validate_names(self) -> "AnalysisConfig":
        names = [c.name for c in self.cvs]
        if len(names) != len(set(names)) or len({p.name for p in self.profiles}) != len(
            self.profiles
        ):
            raise ValueError("CV and profile names must be unique")
        if any(set(p.cvs) - set(names) for p in self.profiles):
            raise ValueError("Profile references unknown CV")
        definitions = {cv.name: cv for cv in self.cvs}
        for profile in self.profiles:
            for name, edges in zip(profile.cvs, profile.edges):
                if definitions[name].kind == "dihedral" and not math.isclose(
                    edges[-1] - edges[0], 360, abs_tol=1e-8
                ):
                    raise ValueError("Dihedral profiles require a full 360 degree domain")
        return self


class Phases(Record):
    """Individual durations, never the upstream cumulative counters."""

    pilot_npt_ns: Positive = 2.0
    pilot_max_ns: Positive = 10.0
    pilot_extension_ns: Positive = 1.0
    heating_ns: Positive = 0.1
    restraint_release_ns: Positive = 0.3
    nvt_relaxation_ns: Positive = 1.0
    conventional_prep_ns: Positive = 0.5
    conventional_statistics_ns: Positive = 5.0
    boost_prep_ns: Positive = 0.5
    adaptive_ns: Positive = 5.0
    fixed_bias_relaxation_ns: Positive = 0.5

    @model_validator(mode="after")
    def validate_pilot(self) -> "Phases":
        if self.pilot_npt_ns < 1.5 or self.pilot_max_ns < self.pilot_npt_ns:
            raise ValueError("Pilot requires at least three 0.5 ns blocks and max >= initial")
        if any(
            not math.isclose(v * 2, round(v * 2), abs_tol=1e-8)
            for v in (self.pilot_npt_ns, self.pilot_max_ns, self.pilot_extension_ns)
        ):
            raise ValueError("Pilot durations must be multiples of 0.5 ns")
        return self


class GaMDConfig(BaseConfig):
    """Protein/complex GaMD and reproducible analysis-only execution."""

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)
    mode: Literal["simulate", "analyze"] = "simulate"
    protein_pdb_path: Path | None = None
    complex_pdb_path: Path | None = None
    ligand_path: Path | None = None
    lig_resname: str = "LIG"
    ligand_atom_map_path: Path | None = None
    ligand_net_charge: StrictInt | None = None
    protein_states_path: Path | None = None
    protein_links_path: Path | None = None
    residue_states: dict[str, str] = Field(default_factory=dict)
    amber_topology_path: Path | None = None
    amber_coordinates_path: Path | None = None
    amber_mapping_path: Path | None = None
    source_result_path: Path | None = None
    repeats: int = Field(default=1, ge=1, le=10000)
    seed: StrictInt | None = Field(default=None, ge=0, le=2**63 - 1)
    production_ns: Positive | None = None
    temperature_kelvin: Positive = 310.0
    pressure_bar: Positive = 1.0
    timestep_fs: Positive = 2.0
    friction_per_ps: Positive = 1.0
    cutoff_nm: Positive = 1.2
    switch_nm: Positive = 1.0
    ewald_tolerance: Annotated[float, Field(gt=0, lt=1)] = 0.0005
    padding_nm: Positive = 1.5
    salt_molar: Annotated[float, Field(ge=0)] = 0.15
    boost_type: Literal["lower-total", "lower-dihedral", "lower-dual"] = "lower-dual"
    sigma0_total_kcal_mol: Positive = 6.0
    sigma0_dihedral_kcal_mol: Positive = 6.0
    averaging_window_ps: Positive = 100.0
    report_interval_ps: Positive = 5.0
    coordinate_storage: Literal["trajectory", "full_precision"] = Field(
        default="trajectory",
        description="Completed replicas use a verified trajectory archive; full_precision retains float64 NPY chunks. Incomplete runs always retain NPY chunks.",
    )
    trajectory_format: Literal["xtc", "dcd"] = Field(
        default="xtc", description="Coordinate archive and exchange trajectory format; pinned on resume for trajectory-backed jobs."
    )
    checkpoint_interval_ps: Positive = Field(
        default=100.0,
        description="Replica checkpoint interval in ps; retain the latest three after safe publication.",
    )
    log_sync_interval_seconds: int = Field(default=30, ge=1, le=3600)
    result_sync_interval_seconds: Positive = 5.0
    input_retry_attempts: int = Field(default=3, ge=1, le=20)
    input_retry_delay_seconds: Positive = 1.0
    phases: Phases = Field(default_factory=Phases)
    analysis: AnalysisConfig = Field(default_factory=AnalysisConfig)
    platform: Literal["auto", "CPU", "Reference", "CUDA"] = "auto"
    precision: Literal["mixed", "double"] = "mixed"
    strict_quality: bool = False
    resume: bool = False

    def steps(self, picoseconds: float) -> int:
        """Convert explicitly; refuse silent time truncation."""
        value = picoseconds * 1000 / self.timestep_fs
        if not math.isclose(value, round(value), abs_tol=1e-6):
            raise ValueError("Duration is not an integral number of MD steps")
        if round(value) < 1:
            raise ValueError("Duration must contain at least one MD step")
        return int(round(value))

    @model_validator(mode="after")
    def validate_science(self) -> "GaMDConfig":
        if self.timestep_fs > 2:
            raise ValueError("GaMD v1 supports timesteps <= 2 fs without HMR")
        if self.switch_nm >= self.cutoff_nm or self.padding_nm <= self.cutoff_nm:
            raise ValueError("Require switch < cutoff < solvent padding")
        if bool(self.protein_states_path) != bool(self.protein_links_path):
            raise ValueError("Supply protein state and link records together")
        if (
            not self.lig_resname.isascii()
            or not self.lig_resname.isalnum()
            or len(self.lig_resname) > 3
        ):
            raise ValueError("Ligand residue name must be 1-3 ASCII alphanumerics")
        amber = [self.amber_topology_path, self.amber_coordinates_path, self.amber_mapping_path]
        if any(amber) and not all(amber):
            raise ValueError("Prepared Amber input requires topology, coordinates, and mapping")
        if self.mode == "analyze":
            if self.source_result_path is None:
                raise ValueError("Analysis mode requires source_result_path")
        else:
            if (self.protein_pdb_path is None) == (self.complex_pdb_path is None):
                raise ValueError("Supply exactly one protein or complex PDB")
            if self.complex_pdb_path is not None and self.ligand_path is None:
                raise ValueError("Complex input requires authoritative ligand SDF")
            if self.production_ns is None:
                raise ValueError("production_ns must be supplied explicitly")
            report = self.steps(self.report_interval_ps)
            self.steps(self.phases.heating_ns * 1000 / 10)
            self.steps(self.phases.restraint_release_ns * 1000 / 3)
            self.steps(self.phases.nvt_relaxation_ns * 1000)
            window = self.steps(self.averaging_window_ps)
            if window < 2 or report < 1:
                raise ValueError("Report interval and averaging window are too short")
            if window % report:
                raise ValueError("Averaging windows must contain whole report intervals")
            for name in (
                "conventional_prep_ns",
                "conventional_statistics_ns",
                "boost_prep_ns",
                "adaptive_ns",
            ):
                if self.steps(getattr(self.phases, name) * 1000) % window:
                    raise ValueError(f"{name} must contain whole averaging windows")
            for duration in [
                self.production_ns * 1000,
                self.phases.fixed_bias_relaxation_ns * 1000,
                self.checkpoint_interval_ps,
            ]:
                if self.steps(duration) % report:
                    raise ValueError(
                        "Production, relaxation and checkpoint intervals must contain whole report intervals"
                    )
        for name in type(self).model_fields:
            value = getattr(self, name)
            if isinstance(value, Path):
                setattr(self, name, value.expanduser().resolve())
        self.analysis.external_tables = [
            p.expanduser().resolve() for p in self.analysis.external_tables
        ]
        for cv in self.analysis.cvs:
            if cv.reference_path is not None:
                cv.reference_path = cv.reference_path.expanduser().resolve()
        return self

    @classmethod
    def example_dict(cls) -> dict[str, Any]:
        """Return every user option, with editable inputs and nested analysis examples."""
        example = {
            name: value.model_dump(mode="json") if isinstance(value, BaseModel) else value
            for name, value in super().example_dict().items()
        }
        example.update(
            protein_pdb_path="protein.pdb",
            production_ns=200.0,
            repeats=3,
            seed=42,
            platform="CUDA",
        )
        # Empty lists would hide the configurable CV/profile item fields.
        # These examples are valid for a protein run; model defaults stay empty.
        example["analysis"]["cvs"] = [
            CV(name="backbone_rmsd", kind="rmsd", selections=["protein and backbone"]).model_dump(
                mode="json"
            )
        ]
        example["analysis"]["profiles"] = [
            Profile(
                name="backbone_rmsd",
                cvs=["backbone_rmsd"],
                edges=[[0, 0.1, 0.2, 0.3, 0.5, 0.75, 1.0]],
            ).model_dump(mode="json")
        ]
        return example

"""Validated, explicit inputs for a single docked complex."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

from caddforge.config import BaseConfig
from caddforge.core.compression import logical_suffix
from pydantic import BaseModel, ConfigDict, Field, model_validator


class PoseOptions(BaseModel):
    window_fraction: float = Field(
        default=0.5,
        gt=0,
        le=1,
        description="Final fraction of elapsed time per selected segment.",
    )
    cutoff_angstrom: float = Field(default=2.5, gt=0, allow_inf_nan=False)
    site_radius_angstrom: float = Field(default=6.0, gt=0, allow_inf_nan=False)
    contact_angstrom: float = Field(default=4.0, gt=0, allow_inf_nan=False)
    protein_limit_angstrom: float = Field(default=4.0, gt=0, allow_inf_nan=False)
    protein_slope_limit: float = Field(
        default=0.05,
        gt=0,
        allow_inf_nan=False,
        description="Maximum Cα RMSD slope in Å/ns over the last 20 ns.",
    )
    symmetry_permutations: list[list[int]] = Field(
        default_factory=list,
        description="Additional chemically equivalent orderings of zero-based ligand heavy-atom positions.",
    )


class PoseStabilityConfig(BaseConfig, PoseOptions):
    """One noncovalent complex. Production time excludes equilibration."""

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)
    complex_pdb_path: Path = Field(
        description="Docked complex, authoritative for both protein and ligand coordinates."
    )
    ligand_path: Path = Field(
        description="One SDF molecule specifying bound ligand chemistry."
    )
    lig_resname: str = Field(default="LIG", pattern=r"^[A-Za-z0-9]{1,3}$")
    ligand_atom_map_path: Path | None = None
    protein_states_path: Path | None = None
    protein_links_path: Path | None = None
    ph: float = Field(default=7.4, ge=0, le=14)
    padding: float = Field(
        default=1.2, gt=0, description="OpenMM solvent padding in nm."
    )
    simulation_time_ns: float = Field(
        default=100, gt=0, description="Unrestrained production in ns."
    )
    report_interval: int = Field(
        default=5000, gt=0, description="Production output interval in 2 fs steps."
    )
    checkpoint_interval: int = Field(default=50000, gt=0)
    seed: int | None = Field(default=None, gt=0, le=2147483647)
    repeats: int = Field(default=1, ge=1, le=500)
    equilibration: bool = True
    initial_restraints: Literal["nonsolute", "solute_heavy"] = "nonsolute"
    restraint_k: float = Field(
        default=25, gt=0, description="Harmonic spring constant in kcal/mol/Å²."
    )
    analysis_times_ns: list[float] = Field(
        default_factory=lambda: [0.1, 0.25, 0.5, 1, 2, 5, 10, 20, 50, 100],
        description="Cumulative production windows. Longer windows are skipped. The full run is always scored.",
    )

    @property
    def production_steps(self):
        return round(self.simulation_time_ns * 500000)

    @model_validator(mode="after")
    def validate_pose(self):
        if bool(self.protein_states_path) != bool(self.protein_links_path):
            raise ValueError("Provide both protein states and links for this complex")
        for key in (
            "complex_pdb_path",
            "ligand_path",
            "ligand_atom_map_path",
            "protein_states_path",
            "protein_links_path",
        ):
            path = getattr(self, key)
            if path is not None:
                if not path.is_file():
                    raise ValueError(f"Missing {key}: {path}")
                setattr(self, key, path.resolve())
        if (
            logical_suffix(self.complex_pdb_path) != ".pdb"
            or logical_suffix(self.ligand_path) != ".sdf"
        ):
            raise ValueError("Supply a complex PDB and one ligand SDF")
        if any(t <= 0 for t in self.analysis_times_ns):
            raise ValueError("Analysis times must be positive")
        for t in [*self.analysis_times_ns, self.simulation_time_ns]:
            if t > self.simulation_time_ns:
                continue
            steps = t * 500000
            if (
                abs(steps - round(steps)) > 1e-6
                or round(steps) % self.report_interval
                or round(steps) < 2 * self.report_interval
            ):
                raise ValueError(
                    "Each requested duration must span at least two whole reporting intervals. Adjust report_interval or analysis_times_ns."
                )
        return self

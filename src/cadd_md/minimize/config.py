"""Validated input chemistry contract for minimization."""

from __future__ import annotations

from pathlib import Path
from typing import Annotated, Any, Literal

from pydantic import ConfigDict, Field, StrictInt, model_validator

from caddforge.config import BaseConfig
from cadd_md.structure_contract import ContractRecord

PositiveFinite = Annotated[float, Field(gt=0, allow_inf_nan=False, strict=True)]
RestraintStrength = PositiveFinite | Literal["weak", "moderate", "very_strong"]
MinimizeMode = Literal[
    "ligand_only",
    "sidechains_free_backbone_fixed",
    "sidechains_free_backbone_restrained",
    "pocket_restrained",
    "pocket_free_shell_restrained",
]
QUALITY_FLAG_CODES = frozenset(
    {
        "convergence_unverified",
        "large_ligand_rmsd",
        "large_ligand_displacement",
        "large_backbone_rmsd",
        "large_receptor_displacement",
        "extreme_initial_energy_per_atom",
        "extreme_final_energy_per_atom",
        "extreme_initial_force",
        "extreme_final_force",
        "residual_nonbonded_clashes",
        "residual_one_four_overlaps",
        "metal_coordination_changed",
        "objective_increased",
    }
)


class ComponentMobility(ContractRecord):
    """Explicit whole-component override for a nonprotein, nontarget residue."""

    mobility: Literal["fixed", "free", "restrained"]
    restraint_strength: RestraintStrength = "very_strong"


class CofactorSpec(ContractRecord):
    """Authoritative chemistry for a single noncovalent organic residue."""

    residue_index: int = Field(
        ge=0, description="Zero-based residue index in the input structure manifest."
    )
    chemistry_path: Path
    atom_map_path: Path | None = None


class MetalSite(ContractRecord):
    """Explicit modeling provenance; never inferred from a PDB element label."""

    atom_index: int = Field(ge=0)
    oxidation_state: StrictInt
    coordinating_atom_indices: list[int] = Field(default_factory=list)
    parameter_source: str = Field(min_length=1)


class PreparedAmberMapping(ContractRecord):
    """Topology-order correspondence to the input PDB, bound by checksums."""

    schema_version: int = 1
    input_sha256: str
    topology_sha256: str
    coordinates_sha256: str
    input_atom_indices: list[int | None]
    input_residue_indices: list[int]
    # A null source index is allowed only for a newly added hydrogen.


class QualityThresholds(ContractRecord):
    """Review triggers, not universal scientific validity boundaries."""

    ligand_rmsd_angstrom: PositiveFinite = 1.0
    ligand_max_displacement_angstrom: PositiveFinite = 2.0
    pocket_backbone_rmsd_angstrom: PositiveFinite = 0.5
    receptor_max_displacement_angstrom: PositiveFinite = 2.0
    absolute_energy_per_atom_kj_mol: PositiveFinite = 1e4
    maximum_force_kj_mol_nm: PositiveFinite = 1e5
    allowed_vdw_overlap_angstrom: Annotated[float, Field(ge=0, allow_inf_nan=False)] = (
        0.6
    )
    coordination_distance_change_angstrom: PositiveFinite = 0.3
    objective_increase_absolute_kj_mol: PositiveFinite = 0.01
    objective_increase_relative: PositiveFinite = 1e-8


class MinimizeConfig(BaseConfig):
    """One complex per job, with explicit chemistry and preparation choices."""

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    complex_pdb_path: Path | None = None
    protein_pdb_path: Path | None = None
    terminal_oxt: Literal["require", "reconstruct"] = Field(
        default="require",
        description=(
            "require: a free C-terminus without OXT is a missing heavy atom and fails preparation. "
            "reconstruct: place a missing OXT geometrically (planar carboxylate) on chain termini, "
            "for example for predicted structures that omit it. Charged-terminal repair also normalizes "
            "oxygen aliases and removes recognized terminal acid protons; edits are recorded in preparation/inputs."
        ),
    )
    ligand_path: Path
    lig_resname: str = "LIG"
    ligand_atom_map_path: Path | None = None
    ligand_net_charge: StrictInt | None = None
    protein_states_path: Path | None = None
    protein_links_path: Path | None = None
    residue_states: dict[str, str] = Field(default_factory=dict)
    cofactors: list[CofactorSpec] = Field(default_factory=list)
    isolated_ion_residue_indices: list[int] = Field(default_factory=list)
    metal_sites: list[MetalSite] = Field(default_factory=list)
    amber_topology_path: Path | None = None
    amber_coordinates_path: Path | None = None
    amber_mapping_path: Path | None = None
    ligand_parameters_path: Path | None = Field(
        default=None,
        description=(
            "ligand_parameters.json from md/ligand-parameters: reuse its GAFF2/AM1-BCC parameters for the "
            "target ligand instead of running antechamber. The pose must have the same ordered ligand "
            "graph (atom order, elements, charges, bonds); its coordinates replace the parameter "
            "conformer and the result is validated like generated parameters."
        ),
    )
    mode: MinimizeMode = "ligand_only"
    pocket_radius_angstrom: PositiveFinite = 5.0
    shell_radius_angstrom: PositiveFinite = 5.0
    pocket_residues: list[str] | None = Field(
        default=None,
        description="Input residue keys chain:number[:insertion], using _ for a blank chain.",
    )
    backbone_restraint_strength: RestraintStrength = "moderate"
    shell_restraint_strength: RestraintStrength = "very_strong"
    restrain_hydrogens: bool = False
    component_mobility: dict[int, ComponentMobility] = Field(
        default_factory=dict, description="Overrides keyed by input residue index."
    )
    constraints: Literal["none", "mobile_hbonds"] = "none"
    tolerance_kj_mol_nm: PositiveFinite = 10.0
    max_iterations: Annotated[StrictInt, Field(ge=1)] = 1000
    constraint_tolerance: Annotated[float, Field(gt=0, lt=1, allow_inf_nan=False)] = (
        1e-5
    )
    platform: Literal["CPU", "Reference", "CUDA", "OpenCL", "HIP"] = "CPU"
    precision: Literal["single", "mixed", "double"] | None = None
    cpu_threads: Annotated[StrictInt, Field(ge=1)] = 1
    quality_thresholds: QualityThresholds = Field(default_factory=QualityThresholds)
    strict_quality: bool = False
    strict_quality_flags: list[str] | None = Field(
        default=None,
        description="Null fails on every quality flag in strict mode; otherwise fail on the listed codes.",
    )

    @model_validator(mode="after")
    def validate_inputs(self) -> "MinimizeConfig":
        if self.strict_quality_flags is not None and (
            not self.strict_quality_flags
            or set(self.strict_quality_flags) - QUALITY_FLAG_CODES
        ):
            raise ValueError(
                "strict_quality_flags must contain known, nonempty quality flag codes"
            )
        if self.pocket_residues is not None and (
            not self.pocket_residues
            or len(set(self.pocket_residues)) != len(self.pocket_residues)
        ):
            raise ValueError(
                "pocket_residues must be nonempty and unique when supplied"
            )
        if (self.complex_pdb_path is None) == (self.protein_pdb_path is None):
            raise ValueError(
                "Supply exactly one of complex_pdb_path or protein_pdb_path"
            )
        if not (
            1 <= len(self.lig_resname) <= 3
            and self.lig_resname.isascii()
            and self.lig_resname.isalnum()
        ):
            raise ValueError("lig_resname must contain 1–3 ASCII alphanumerics")
        if (self.protein_states_path is None) != (self.protein_links_path is None):
            raise ValueError(
                "protein_states_path and protein_links_path must be supplied together"
            )
        amber = (
            self.amber_topology_path,
            self.amber_coordinates_path,
            self.amber_mapping_path,
        )
        if any(p is not None for p in amber) and not all(p is not None for p in amber):
            raise ValueError(
                "Prepared Amber requires topology, coordinates, and mapping"
            )
        if self.amber_topology_path is not None and self.complex_pdb_path is None:
            raise ValueError(
                "Prepared Amber requires complex_pdb_path for identity mapping"
            )
        if self.metal_sites and self.amber_topology_path is None:
            raise ValueError(
                "Metal-site parameterization requires prepared Amber input"
            )
        if self.ligand_parameters_path is not None and self.amber_topology_path is not None:
            raise ValueError(
                "ligand_parameters_path applies to automatic preparation; prepared Amber input "
                "already contains the ligand parameters"
            )
        if self.terminal_oxt == "reconstruct" and (
            self.ligand_atom_map_path is not None
            or any(component.atom_map_path is not None for component in self.cofactors)
        ):
            raise ValueError(
                "Reconstruct terminal OXT before generating atom maps. Supply the repaired "
                "structure and matching maps with terminal_oxt=require."
            )
        if self.terminal_oxt == "reconstruct" and (
            self.amber_topology_path is not None or self.protein_states_path is not None
        ):
            raise ValueError(
                "terminal_oxt: reconstruct changes the input structure; it cannot be combined "
                "with prepared Amber input or supplied protein-state records"
            )
        indices = [c.residue_index for c in self.cofactors]
        if len(set(indices)) != len(indices):
            raise ValueError("Duplicate cofactor residue indices")
        if len(set(self.isolated_ion_residue_indices)) != len(
            self.isolated_ion_residue_indices
        ):
            raise ValueError("Duplicate isolated ion residue indices")
        for name in (
            "complex_pdb_path",
            "protein_pdb_path",
            "ligand_path",
            "ligand_atom_map_path",
            "protein_states_path",
            "protein_links_path",
            "amber_topology_path",
            "amber_coordinates_path",
            "amber_mapping_path",
            "ligand_parameters_path",
        ):
            value = getattr(self, name)
            if value is not None:
                if not value.is_file():
                    raise ValueError(f"{name} not found: {value}")
                setattr(self, name, value.resolve())
        if self.ligand_atom_map_path is not None:
            from cadd_md.ligand_binding import validate_map_inputs

            if self.complex_pdb_path is None:
                raise ValueError("Explicit ligand atom maps require a supplied complex")
            validate_map_inputs(self.ligand_atom_map_path, self.complex_pdb_path, self.ligand_path)

        for component in self.cofactors:
            for name in ("chemistry_path", "atom_map_path"):
                value = getattr(component, name)
                if value is not None:
                    if not value.is_file():
                        raise ValueError(f"Cofactor {name} not found: {value}")
                    setattr(component, name, value.resolve())
        return self

    @classmethod
    def example_dict(cls) -> dict[str, Any]:
        return {
            **super().example_dict(),
            "complex_pdb_path": "complex.pdb",
            "ligand_path": "ligand.sdf",
            "quality_thresholds": QualityThresholds().model_dump(),
        }

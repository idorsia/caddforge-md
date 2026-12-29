"""STRIPES extraction and comparison settings."""

from pathlib import Path
from typing import Literal

from caddforge.config import BaseConfig
from pydantic import BaseModel, ConfigDict, Field, model_validator

from ..trajectory_analysis.config import FrameTimeSegment

Metric = Literal["original_jaccard", "weighted_jaccard"]


class InteractionSettings(BaseModel):
    """CADDForge geometry thresholds in angstroms and degrees."""

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)
    hbond_distances: tuple[float, float, float] = (2.8, 3.2, 3.5)
    hbond_angles: tuple[float, float, float] = (160, 145, 130)
    hydrophobic: float = Field(4.5, gt=0)
    salt_bridge: float = Field(4.5, gt=0)
    halogen: float = Field(3.5, gt=0)
    halogen_angle: float = Field(150, ge=0, le=180)
    stacking: float = Field(5.5, gt=0)
    lateral_offset: float = Field(1.5, gt=0)
    stacking_angles: tuple[float, float] = (30, 60)
    cation_pi: float = Field(6, gt=0)
    cation_angles: tuple[float, float] = (30, 60)

    @model_validator(mode="after")
    def validate_bins(self):
        d, a = self.hbond_distances, self.hbond_angles
        if not (0 < d[0] <= d[1] <= d[2] and 180 >= a[0] >= a[1] >= a[2] >= 0):
            raise ValueError(
                "Expected increasing hydrogen bond distances and decreasing angles"
            )
        for low, high in (self.stacking_angles, self.cation_angles):
            if not 0 <= low < high <= 90:
                raise ValueError("Expected increasing acute angle boundaries")
        return self


class StripesConfig(BaseConfig):
    """One bonded topology, trajectory and ligand template."""

    model_config = ConfigDict(extra="forbid")
    topology_path: Path
    trajectory_path: Path
    ligand_template_sdf: Path
    ligand_atom_map_path: Path | None = None
    ligand_selection: str = "resname LIG"
    protein_selection: str = "protein"
    mol_id: str = Field(min_length=1, pattern=r"^[A-Za-z0-9_.-]+$")
    start_frame: int = Field(0, ge=0)
    stop_frame: int | None = Field(None, gt=0)
    stride: int = Field(1, ge=1)
    chunk_frames: int = Field(100, ge=1, le=1000)
    frame_time_segments: list[FrameTimeSegment] = Field(default_factory=list)
    segment_start_frames: list[int] = Field(default_factory=list)
    reconstruct_pbc: bool = True
    interaction_profile: Literal["caddforge-v1"] = "caddforge-v1"
    thresholds: InteractionSettings = Field(default_factory=InteractionSettings)

    @classmethod
    def example_dict(cls):
        # A fabricated producer clock would overwrite real trajectory times.
        return dict(
            super().example_dict(),
            topology_path="data/topology.json",
            trajectory_path="data/traj.xtc",
            ligand_template_sdf="data/ligand.sdf",
            mol_id="compound_001",
            frame_time_segments=[],
        )

    @model_validator(mode="after")
    def check_source(self):
        if self.stop_frame is not None and self.stop_frame <= self.start_frame:
            raise ValueError("stop_frame must exceed start_frame")
        for key, ext in (
            ("topology_path", (".json", ".psf", ".prmtop")),
            ("trajectory_path", (".xtc", ".dcd", ".trr")),
            ("ligand_template_sdf", (".sdf",)),
        ):
            if getattr(self, key).suffix.lower() not in ext:
                raise ValueError(f"{key} expects one of {ext}")
        if any(
            b.first_frame < a.stop_frame
            for a, b in zip(self.frame_time_segments, self.frame_time_segments[1:])
        ):
            raise ValueError("Time mappings must be ordered and nonoverlapping")
        if self.segment_start_frames != sorted(set(self.segment_start_frames)) or any(
            i < 0 for i in self.segment_start_frames
        ):
            raise ValueError("Segment starts must be nonnegative, unique and ordered")
        return self


class StripesSimilarityConfig(BaseConfig):
    """Compare profiles or evaluate paired predictions against size-matched controls."""

    model_config = ConfigDict(extra="forbid")
    input_paths: list[Path] = Field(min_length=1)
    reference_paths: list[Path] = Field(default_factory=list)
    mode: Literal["pairwise", "reference", "paired"] = "pairwise"
    metrics: list[Metric] = Field(
        default_factory=lambda: ["original_jaccard", "weighted_jaccard"], min_length=1
    )
    size_matched_control: bool | None = None
    expected_frames: int | None = Field(None, ge=1)
    allow_large_comparison: bool = False

    @classmethod
    def example_dict(cls):
        return dict(
            super().example_dict(),
            input_paths=["data/stripes-a.csv", "data/stripes-b.csv"],
        )

    @model_validator(mode="after")
    def validate_mode(self):
        if (self.mode == "reference") != bool(self.reference_paths):
            raise ValueError(
                "Specify reference_paths only and always for reference mode"
            )
        if self.size_matched_control is None:
            self.size_matched_control = self.mode == "paired"
        if self.size_matched_control and self.mode != "paired":
            raise ValueError(
                "Size-matched controls require intended pairs in paired mode"
            )
        if len(set(self.metrics)) != len(self.metrics):
            raise ValueError("Repeated metric")
        return self

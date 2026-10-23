"""Validated inputs for reusable saved-trajectory analysis."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

from caddforge.config import BaseConfig
from pydantic import BaseModel, Field, model_validator


class FrameTimeSegment(BaseModel):
    """Actual engine times for a contiguous producer-written frame range."""

    first_frame: int = Field(ge=0, examples=[0])
    stop_frame: int = Field(gt=0, examples=[1])
    first_time_ps: float = Field(allow_inf_nan=False, examples=[0.0])
    interval_ps: float = Field(gt=0, allow_inf_nan=False, examples=[1.0])

    @model_validator(mode="after")
    def validate_range(self) -> "FrameTimeSegment":
        if self.stop_frame <= self.first_frame:
            raise ValueError("Frame time segment must have a nonempty range")
        return self


class TrajectorySource(BaseModel):
    """One exact ordered topology/trajectory pair, analyzed independently."""

    id: str = Field(default="replica", pattern=r"^[A-Za-z0-9_-]+$")
    topology_path: Path
    trajectory_path: Path
    trajectory_format: Literal["xtc", "dcd", "trr"] = "xtc"
    state_data_path: Path | None = None
    sampling_semantics: Literal["biased", "unbiased", "unknown"] = "unknown"
    source_job_id: str | None = None
    frame_time_segments: list[FrameTimeSegment] = Field(
        default_factory=list,
        description="Optional actual engine-time mappings supplied by the producer; do not infer these from filenames.",
    )
    segment_start_frames: list[int] = Field(
        default_factory=list,
        description="Optional exact producer execution boundaries, as zero-based saved-frame indices.",
    )

    @model_validator(mode="after")
    def validate_paths(self) -> "TrajectorySource":
        if any(
            a.stop_frame > b.first_frame
            for a, b in zip(self.frame_time_segments, self.frame_time_segments[1:])
        ):
            raise ValueError("Frame time segments must be ordered and nonoverlapping")
        if any(
            type(index) is not int or index < 0 for index in self.segment_start_frames
        ) or self.segment_start_frames != sorted(set(self.segment_start_frames)):
            raise ValueError(
                "Segment start frames must be unique, nonnegative and sorted"
            )
        for key in ("topology_path", "trajectory_path", "state_data_path"):
            path = getattr(self, key)
            if path is not None:
                if not path.is_file():
                    raise ValueError(f"{key} does not exist: {path}")
                setattr(self, key, path.resolve())
        return self


class TrajectoryAnalysisConfig(BaseConfig):
    """Selections use MDTraj syntax; times are taken from the saved trajectory."""

    sources: list[TrajectorySource] = Field(
        min_length=1,
        max_length=500,
        description="Explicit topology/trajectory pairs; replicas are never averaged together.",
    )
    source_job_ids: list[str] = Field(
        default_factory=list,
        description="Provenance links only; independent job lifecycle.",
    )
    start_frame: int = Field(
        default=0,
        ge=0,
        description="First source frame, zero based. No automatic equilibration discard.",
    )
    stop_frame: int | None = Field(
        default=None,
        gt=0,
        description="Exclusive source-frame stop; null analyzes to the end.",
    )
    stride: int = Field(
        default=1,
        ge=1,
        description="Analysis stride in saved frames, independent of preview sampling.",
    )
    fit_selection: str = Field(
        default="protein and backbone",
        description="Atoms for fitting to the first selected saved frame of each segment.",
    )
    rmsd_selection: str = Field(
        default="protein and backbone",
        description="Atoms for RMSD after fitting, in Å.",
    )
    rmsf_selection: str = Field(
        default="protein and name CA",
        description="Atoms for RMSF around the aligned mean, in Å.",
    )
    reference_path: Path | None = Field(
        default=None,
        description="Optional common reference with identical ordered atom identities.",
    )
    reconstruct_pbc: bool = Field(
        default=True,
        description="Make bonded molecules whole and image around explicit fit-selection anchors before fitting.",
    )
    preview_selection: str = Field(
        default="not water",
        description="Atoms retained in the bounded playback preview.",
    )
    preview_max_frames: int = Field(
        default=500,
        ge=1,
        le=500,
        description="Total preview frame budget across all source replicas.",
    )
    preview_max_bytes: int = Field(
        default=64 * 1024 * 1024,
        ge=12,
        le=64 * 1024 * 1024,
        description="Maximum raw float32 coordinate bytes across all previews.",
    )
    chunk_frames: int = Field(
        default=100, ge=1, le=1000, description="Maximum frames per streaming read."
    )

    @model_validator(mode="after")
    def validate_analysis(self) -> "TrajectoryAnalysisConfig":
        if len(self.sources) > self.preview_max_frames:
            raise ValueError(
                "Preview needs at least one frame per source; increase the preview frame budget or split the analysis"
            )
        if len({s.id for s in self.sources}) != len(self.sources):
            raise ValueError("Source IDs must be unique")
        if self.stop_frame is not None and self.stop_frame <= self.start_frame:
            raise ValueError("stop_frame must exceed start_frame")
        if self.reference_path is not None:
            if not self.reference_path.is_file():
                raise ValueError("Reference file does not exist")
            self.reference_path = self.reference_path.resolve()
        return self

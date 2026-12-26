"""Validated configuration for ``md/ligand-parameters``."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from caddforge.config import BaseConfig
from pydantic import ConfigDict, Field, StrictInt, field_validator


class LigandParametersConfig(BaseConfig):
    """GAFF2/AM1-BCC parameters for one ligand, reusable by md/minimize."""

    model_config = ConfigDict(extra="forbid")

    ligand_path: Path = Field(
        description=(
            "Authoritative ligand (one explicitly hydrogenated 3D record, SDF/MOL/MOL2). Its atom order "
            "binds the parameters: poses must use the same atom order to reuse them."
        ),
    )
    lig_resname: str = Field(
        default="LIG", min_length=1, max_length=3, description="Amber residue name (must match md/minimize)."
    )
    ligand_net_charge: StrictInt | None = Field(
        default=None, description="Expected net charge; checked against the formal charges when set."
    )

    @field_validator("ligand_path")
    @classmethod
    def _existing(cls, value: Path) -> Path:
        value = Path(value).expanduser().resolve()
        if not value.is_file():
            raise ValueError(f"ligand_path not found: {value}")
        return value

    @field_validator("lig_resname")
    @classmethod
    def _residue_name(cls, value: str) -> str:
        if not (value.isascii() and value.isalnum()):
            raise ValueError("lig_resname must be 1-3 ASCII alphanumerics")
        return value

    @classmethod
    def example_dict(cls) -> dict[str, Any]:
        return {**super().example_dict(), "ligand_path": "ligand.sdf", "lig_resname": "LIG", "ligand_net_charge": None}

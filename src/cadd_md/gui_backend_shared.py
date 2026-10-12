"""Shared helpers for MD GUI API modules."""

from __future__ import annotations

from pathlib import Path
import shutil
from typing import Any

from caddforge.core.backends.slurm import SlurmBackend
from caddforge.core.runtime_helpers import (
    build_slurm_backend_from_config,
    detect_available_backends as shared_detect_available_backends,
)


def detect_available_backends() -> dict[str, Any]:
    """Detect compute backends available on this machine."""
    return shared_detect_available_backends(which=shutil.which)


def build_slurm_backend(config: Any) -> SlurmBackend:
    """Build a Slurm backend from validated config."""
    return build_slurm_backend_from_config(config, runs_root=Path("runs"))


def parse_optional_path(value: str | None) -> Path | None:
    """Parse an optional filesystem path from text input."""
    if value is None:
        return None
    stripped = value.strip()
    if not stripped:
        return None
    return Path(stripped)


def parse_optional_int(value: str | None) -> int | None:
    """Parse an optional integer from text input."""
    if value is None:
        return None
    stripped = value.strip()
    if not stripped:
        return None
    return int(stripped)


def parse_optional_float(value: str | None) -> float | None:
    """Parse an optional float from text input."""
    if value is None:
        return None
    stripped = value.strip()
    if not stripped:
        return None
    return float(stripped)


def parse_list(value: str | None) -> list[str]:
    """Parse multi-line or comma-separated input into a string list."""
    if not value:
        return []
    parts: list[str] = []
    for piece in value.replace(",", "\n").splitlines():
        text = piece.strip()
        if text:
            parts.append(text)
    return parts

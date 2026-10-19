"""Gaussian accelerated MD and independent-replica free-energy analysis."""

from .config import GaMDConfig, AnalysisConfig, CV, Profile
from .workflow import GaMDWorkflow
from pathlib import Path
from typing import Any


def analyze_gamd(
    source_result_path: Path, config: AnalysisConfig, output_dir: Path, *, seed: int = 1
) -> dict[str, Any]:
    """Load the scientific analysis runtime only when explicitly requested."""
    from .analysis import analyze_gamd as analyze

    return analyze(source_result_path, config, output_dir, seed=seed)


__all__ = ["GaMDConfig", "GaMDWorkflow", "AnalysisConfig", "CV", "Profile", "analyze_gamd"]

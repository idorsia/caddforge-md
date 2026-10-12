"""Grand tool package: GCMC water sampling and representative-structure selection.

This package provides the ``grand`` MD tool, which runs Grand Canonical Monte
Carlo (GCMC) water sampling in a ligand-centred pocket region and then selects a
single representative protein-ligand-water structure from the resulting
trajectory. ``GrandConfig`` and ``GrandWorkflow`` are defined in :mod:`workflow`
and populated by later implementation tasks.
"""

from .workflow import GrandConfig, GrandWorkflow

__all__ = ["GrandConfig", "GrandWorkflow"]

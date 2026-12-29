"""CADDForge STRIPES analysis and the molML reference scorer."""

from .config import InteractionSettings, StripesConfig, StripesSimilarityConfig
from .workflow import StripesSimilarityWorkflow, StripesWorkflow

__all__ = [
    "InteractionSettings",
    "StripesConfig",
    "StripesSimilarityConfig",
    "StripesSimilarityWorkflow",
    "StripesWorkflow",
    "original_similarity",
    "parse_stripes",
    "weighted_similarity",
]


def __getattr__(name):
    if name in {"parse_stripes", "original_similarity", "weighted_similarity"}:
        from . import similarity

        return getattr(similarity, name)
    raise AttributeError(name)

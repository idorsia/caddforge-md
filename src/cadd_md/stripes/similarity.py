"""Validated profiles and the two atom-assignment scores."""

import re
from collections import Counter
from dataclasses import dataclass
from functools import lru_cache
from hashlib import sha256

import numpy as np
from scipy.optimize import linear_sum_assignment

from .vendor import similarity_function_hungarian as upstream

UPSTREAM_COMMIT = "8830cb6696b524d371da555c629a1a2dca5478d6"
UPSTREAM_LIMIT = 3000
# New interaction labels are allowed. Composite frame tokens remain indivisible.
_LABEL = r"[A-Za-z0-9_]+(?:\([A-Za-z0-9_+\-]+\))?"
_TOKEN = re.compile(
    rf"-|{_LABEL}|\[[A-Za-z0-9_]+(?:\([A-Za-z0-9_+\-]+\)[A-Za-z0-9_]*)*\]"
)


def parse_stripes(value: str) -> list[list[str]]:
    """Read the authors' atom-major format without truncation or empty atoms."""
    if (
        not isinstance(value, str)
        or not value.strip()
        or any(not s.strip() for s in value.split(";"))
    ):
        raise ValueError("Empty STRIPES profile or atom")
    atoms = upstream.parse_stripe(value, max_tokens=max(UPSTREAM_LIMIT, len(value)))
    if not atoms or len({len(a) for a in atoms}) != 1:
        raise ValueError("Inconsistent frame counts across atoms")
    for t in {t for a in atoms for t in a}:
        if not _TOKEN.fullmatch(t):
            raise ValueError(f"Malformed frame token {t[:64]!r}")
    return atoms


@dataclass
class Profile:
    name: str
    frames: int
    vectors: list[list[int]]
    frequencies: list[tuple]
    history_digest: bytes

    @property
    def size(self):
        return len(self.vectors)

    @property
    def extended(self):
        return self.frames * self.size > UPSTREAM_LIMIT

    @classmethod
    def read(cls, name, value, index):
        atoms = parse_stripes(value)
        n = len(atoms[0])
        # The original scorer uses token sets. Collapse duplicates once for
        # storage, retaining the complete counts separately for weighted scores.
        counts = [Counter(atom) for atom in atoms]
        vectors = upstream.precompute_atom_vectors([list(c) for c in counts], index)
        frequencies = [
            tuple(sorted((index[t], k / n) for t, k in c.items())) for c in counts
        ]
        return cls(name, n, vectors, frequencies, sha256(value.encode()).digest())


@lru_cache(maxsize=32768)
def _weighted_atom(a, b):
    other = dict(b)
    overlap = sum(min(p, other.get(t, 0)) for t, p in a)
    # Both histograms have unit mass, so sum(max) = 2 - sum(min).
    return min(1.0, overlap / (2 - overlap))


def score(a: Profile, b: Profile, metric: str) -> float:
    if metric == "original_jaccard":
        return upstream.hungarian_similarity(a.vectors, b.vectors)
    if metric != "weighted_jaccard":
        raise ValueError(f"Unknown score {metric}")
    matrix = np.array(
        [[_weighted_atom(x, y) for y in b.frequencies] for x in a.frequencies]
    )
    rows, cols = linear_sum_assignment(matrix, maximize=True)
    small, large = sorted((a.size, b.size))
    return float(matrix[rows, cols].sum() * small / large**2)


def _pair(first, second, metric):
    index = {}
    return score(
        Profile.read("first", first, index),
        Profile.read("second", second, index),
        metric,
    )


def original_similarity(first: str, second: str) -> float:
    """Authors' set Jaccard assignment, with the parser limit lifted."""
    return _pair(first, second, "original_jaccard")


def weighted_similarity(first: str, second: str) -> float:
    """Jaccard of per-frame token frequencies with the same atom-count penalty."""
    return _pair(first, second, "weighted_jaccard")

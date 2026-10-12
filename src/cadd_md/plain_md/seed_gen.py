"""Deterministic seed generation for MD replicas."""

from __future__ import annotations

import hashlib
import random

_MAX_SEED = 2**31 - 1


def generate_replica_seeds(
    base_seed: int | None,
    repeats: int,
) -> list[int]:
    """Generate deterministic, unique seeds for replica simulations.

    Args:
        base_seed: Base seed value. If None, uses system randomness.
        repeats: Number of seeds to generate.

    Returns:
        list[int]: Ordered list of unique integer seeds in [0, 2^31-1].

    Raises:
        ValueError: If repeats exceeds the available seed space.
    """
    if repeats > _MAX_SEED:
        raise ValueError(
            f"Cannot generate {repeats} unique seeds; maximum seed space is {_MAX_SEED}."
        )

    if base_seed is None:
        # Non-reproducible: use system entropy
        rng = random.Random()
    else:
        # Reproducible: seed the RNG deterministically
        rng = random.Random(base_seed)

    seeds: set[int] = set()
    result: list[int] = []
    for i in range(repeats):
        if base_seed is not None:
            # Deterministic derivation: hash(base_seed, replica_index)
            digest = hashlib.sha256(f"{base_seed}:{i}".encode()).digest()
            candidate = int.from_bytes(digest[:4], "big") % (_MAX_SEED + 1)
        else:
            candidate = rng.randint(0, _MAX_SEED)

        # Handle (extremely unlikely) collisions via linear probing
        while candidate in seeds:
            candidate = (candidate + 1) % (_MAX_SEED + 1)

        seeds.add(candidate)
        result.append(candidate)

    return result

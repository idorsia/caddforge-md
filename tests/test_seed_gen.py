"""Unit tests for the deterministic seed generation module."""

from __future__ import annotations

import pytest

from cadd_md.plain_md.seed_gen import generate_replica_seeds

_MAX_SEED = 2**31 - 1


class TestDeterminism:
    """Tests that seed generation is deterministic given the same inputs."""

    def test_same_base_seed_and_repeats_gives_identical_output(self) -> None:
        """Calling with the same base_seed and repeats produces identical lists."""
        seeds_a = generate_replica_seeds(base_seed=42, repeats=5)
        seeds_b = generate_replica_seeds(base_seed=42, repeats=5)
        assert seeds_a == seeds_b

    def test_determinism_across_multiple_calls(self) -> None:
        """Multiple invocations remain stable (not just two)."""
        results = [generate_replica_seeds(base_seed=12345, repeats=10) for _ in range(5)]
        assert all(r == results[0] for r in results)

    def test_different_base_seeds_give_different_output(self) -> None:
        """Different base seeds produce different seed lists."""
        seeds_a = generate_replica_seeds(base_seed=1, repeats=5)
        seeds_b = generate_replica_seeds(base_seed=2, repeats=5)
        assert seeds_a != seeds_b


class TestUniqueness:
    """Tests that all generated seeds are distinct within a single call."""

    def test_all_seeds_unique_small(self) -> None:
        """All seeds are unique for a small repeat count."""
        seeds = generate_replica_seeds(base_seed=99, repeats=10)
        assert len(set(seeds)) == len(seeds)

    def test_all_seeds_unique_larger(self) -> None:
        """All seeds are unique for a larger repeat count."""
        seeds = generate_replica_seeds(base_seed=7, repeats=100)
        assert len(set(seeds)) == len(seeds)


class TestRange:
    """Tests that all seeds fall within [0, 2^31-1]."""

    def test_seeds_within_range(self) -> None:
        """Every generated seed is in the valid range."""
        seeds = generate_replica_seeds(base_seed=0, repeats=20)
        for seed in seeds:
            assert 0 <= seed <= _MAX_SEED

    def test_seeds_within_range_large_base_seed(self) -> None:
        """Seeds are bounded even with a large base seed value."""
        seeds = generate_replica_seeds(base_seed=2**31 - 1, repeats=10)
        for seed in seeds:
            assert 0 <= seed <= _MAX_SEED


class TestNullSeed:
    """Tests behavior when base_seed is None (non-reproducible mode)."""

    def test_null_seed_returns_correct_count(self) -> None:
        """Null base_seed still returns the requested number of seeds."""
        seeds = generate_replica_seeds(base_seed=None, repeats=5)
        assert len(seeds) == 5

    def test_null_seed_all_unique(self) -> None:
        """Null base_seed produces unique seeds within a single call."""
        seeds = generate_replica_seeds(base_seed=None, repeats=20)
        assert len(set(seeds)) == len(seeds)

    def test_null_seed_within_range(self) -> None:
        """Null base_seed produces seeds in the valid range."""
        seeds = generate_replica_seeds(base_seed=None, repeats=10)
        for seed in seeds:
            assert 0 <= seed <= _MAX_SEED


class TestRepeatsOne:
    """Tests that repeats=1 returns a single-element list."""

    def test_single_element_list(self) -> None:
        """repeats=1 returns a list with exactly one seed."""
        seeds = generate_replica_seeds(base_seed=42, repeats=1)
        assert len(seeds) == 1

    def test_single_element_in_range(self) -> None:
        """The single seed is within the valid range."""
        seeds = generate_replica_seeds(base_seed=42, repeats=1)
        assert 0 <= seeds[0] <= _MAX_SEED


class TestErrorCase:
    """Tests that invalid inputs raise appropriate errors."""

    def test_repeats_exceeds_seed_space_raises_value_error(self) -> None:
        """repeats > 2^31 raises ValueError."""
        with pytest.raises(ValueError, match="Cannot generate"):
            generate_replica_seeds(base_seed=42, repeats=2**31 + 1)

    def test_repeats_at_boundary_raises_value_error(self) -> None:
        """repeats == 2^31 (exactly at limit) also raises ValueError."""
        # 2^31 == 2147483648, which exceeds _MAX_SEED (2^31 - 1 == 2147483647)
        with pytest.raises(ValueError, match="Cannot generate"):
            generate_replica_seeds(base_seed=42, repeats=2**31)

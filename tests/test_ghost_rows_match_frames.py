"""Property-based test for the ghost/frame count validator.

Property 10: Ghost rows equal trajectory frames.
Validates: Requirements 3.2
"""

from __future__ import annotations

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from cadd_md.trajectory_common import validate_ghost_rows_match_frames


def _make_rows(n_rows: int) -> list[set[int]]:
    """Build ``n_rows`` ghost-water rows (empty sets are sufficient for count checks)."""

    return [set() for _ in range(n_rows)]


@settings(max_examples=100, deadline=None)
@given(
    n_frames=st.integers(min_value=0, max_value=200),
    n_rows=st.integers(min_value=0, max_value=200),
)
def test_ghost_rows_match_frames_validation(n_frames: int, n_rows: int) -> None:
    rows = _make_rows(n_rows)

    if n_rows == n_frames:
        # Equal counts are frame-aligned and must be accepted (no raise).
        validate_ghost_rows_match_frames(rows, n_frames)
    else:
        # Unequal counts are not frame-aligned and must be rejected.
        with pytest.raises(ValueError):
            validate_ghost_rows_match_frames(rows, n_frames)

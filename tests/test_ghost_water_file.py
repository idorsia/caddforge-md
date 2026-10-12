"""Property-based tests for the shared ghost-water file reader/writer.

Property 11: Ghost-water file round trip.
Validates: Requirements 3.2, 4.1
"""

from __future__ import annotations

from pathlib import Path

from hypothesis import given, settings
from hypothesis import strategies as st

from cadd_md.trajectory_common import read_ghost_water_file, write_ghost_water_file

# One frame's ghost-water state: a set of distinct non-negative residue indices.
_ghost_row = st.sets(st.integers(min_value=0, max_value=10_000), max_size=12)

# A full ghost-water state: one row per trajectory frame, including empty rows and
# an empty list of rows (a trajectory with zero frames).
_ghost_rows = st.lists(_ghost_row, max_size=20)


@settings(max_examples=100, deadline=None)
@given(rows=_ghost_rows)
def test_ghost_water_file_round_trip(rows: list[set[int]], tmp_path_factory) -> None:
    """write_ghost_water_file followed by read_ghost_water_file is the identity.

    For any list of distinct non-negative residue-index sets (including empty
    rows), writing the ghost-water file and reading it back yields an equal list,
    preserving both the per-frame contents and the number of rows/frames.
    """

    path = tmp_path_factory.mktemp("ghost") / "ghost_water_state.txt"

    write_ghost_water_file(path, rows)
    round_tripped = read_ghost_water_file(path)

    assert round_tripped == rows
    # The row/frame correspondence is preserved (Requirements 3.2, 4.1).
    assert len(round_tripped) == len(rows)

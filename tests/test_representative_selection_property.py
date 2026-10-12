"""Property-based tests for the shared representative-frame selector.

Property 13: Representative-frame selection is deterministic and singular.
Validates: Requirements 4.2
"""

from __future__ import annotations

import numpy as np
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st
from hypothesis.extra import numpy as hnp

from cadd_md.trajectory_common import cluster_representative_by_coordinates


class _FakeTrajectory:
    """Lightweight MDTraj-like stub exposing only ``n_frames`` and ``xyz``.

    ``xyz`` is a numpy array of shape ``(n_frames, n_atoms, 3)`` matching the
    attributes accessed by ``cluster_representative_by_coordinates``.
    """

    def __init__(self, xyz: np.ndarray) -> None:
        self.xyz = xyz
        self.n_frames = int(xyz.shape[0])


@st.composite
def _selection_inputs(draw: st.DrawFn) -> tuple[_FakeTrajectory, np.ndarray, float]:
    """Generate a small synthetic trajectory, atom indices, and a threshold."""

    n_frames = draw(st.integers(min_value=1, max_value=6))
    n_atoms = draw(st.integers(min_value=1, max_value=4))
    xyz = draw(
        hnp.arrays(
            dtype=np.float64,
            shape=(n_frames, n_atoms, 3),
            elements=st.floats(
                min_value=-50.0,
                max_value=50.0,
                allow_nan=False,
                allow_infinity=False,
                width=64,
            ),
        )
    )
    atom_indices = np.arange(n_atoms)
    distance_threshold_nm = draw(
        st.floats(min_value=0.01, max_value=10.0, allow_nan=False, allow_infinity=False)
    )
    return _FakeTrajectory(xyz), atom_indices, distance_threshold_nm


@settings(max_examples=100, deadline=None, suppress_health_check=[HealthCheck.too_slow])
@given(_selection_inputs())
def test_representative_selection_is_deterministic_and_singular(
    inputs: tuple[_FakeTrajectory, np.ndarray, float],
) -> None:
    trajectory, atom_indices, distance_threshold_nm = inputs

    first = cluster_representative_by_coordinates(
        trajectory=trajectory,
        atom_indices=atom_indices,
        distance_threshold_nm=distance_threshold_nm,
    )
    second = cluster_representative_by_coordinates(
        trajectory=trajectory,
        atom_indices=atom_indices,
        distance_threshold_nm=distance_threshold_nm,
    )

    # Singular: exactly one representative frame index, a plain int within range.
    representative = first.representative_sliced_index
    assert isinstance(representative, int)
    assert not isinstance(representative, bool)
    assert 0 <= representative < trajectory.n_frames

    # Deterministic: identical inputs yield the same representative frame index.
    assert first.representative_sliced_index == second.representative_sliced_index

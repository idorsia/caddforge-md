from __future__ import annotations

import numpy as np

from cadd_md.trajectory_common import (
    FrameSelection,
    FrameSlice,
    cluster_representative_by_coordinates,
    resolve_frame_indices,
)


def test_resolve_frame_index() -> None:
    indices = resolve_frame_indices(FrameSelection(frame_index=2), [0.0, 1.0, 2.0, 3.0], 4)

    assert indices == [2]


def test_resolve_last_ns_uses_picosecond_times() -> None:
    indices = resolve_frame_indices(FrameSelection(last_ns=2.0), [0.0, 1000.0, 2000.0, 3000.0, 4000.0], 5)

    assert indices == [2, 3, 4]


def test_resolve_frame_slice_uses_python_semantics() -> None:
    indices = resolve_frame_indices(FrameSelection(frame_slice=FrameSlice(start=1, stop=6, step=2)), list(range(10)), 10)

    assert indices == [1, 3, 5]


def test_resolve_empty_slice_fails() -> None:
    try:
        resolve_frame_indices(FrameSelection(frame_slice=FrameSlice(start=5, stop=1)), list(range(10)), 10)
    except ValueError as exc:
        assert "selected no frames" in str(exc)
    else:
        raise AssertionError("Expected empty slice to fail")


def test_cluster_representative_handles_single_frame() -> None:
    class Trajectory:
        n_frames = 1
        xyz = np.zeros((1, 2, 3), dtype=float)

    summary = cluster_representative_by_coordinates(
        trajectory=Trajectory(),
        atom_indices=np.array([0, 1]),
        distance_threshold_nm=0.2,
    )

    assert summary.labels == [0]
    assert summary.cluster_sizes == {0: 1}
    assert summary.representative_sliced_index == 0


def test_cluster_representative_selects_largest_cluster_medoid() -> None:
    class Trajectory:
        n_frames = 4
        xyz = np.array(
            [
                [[0.0, 0.0, 0.0]],
                [[0.1, 0.0, 0.0]],
                [[0.2, 0.0, 0.0]],
                [[5.0, 0.0, 0.0]],
            ],
            dtype=float,
        )

    summary = cluster_representative_by_coordinates(
        trajectory=Trajectory(),
        atom_indices=np.array([0]),
        distance_threshold_nm=0.25,
    )

    assert summary.cluster_sizes[summary.largest_cluster_label] == 3
    assert summary.largest_cluster_members == [0, 1, 2]
    assert summary.representative_sliced_index == 1


def test_multiple_medoids_rank_by_population_and_preserve_candidate_indices() -> None:
    from types import SimpleNamespace

    x = np.array([0.0, 0.05, 0.15, 5.0, 5.125, 10.0])
    trajectory = SimpleNamespace(n_frames=len(x), xyz=np.stack([x, x * 0, x * 0], axis=-1)[:, None, :])
    summary = cluster_representative_by_coordinates(
        trajectory=trajectory, atom_indices=np.array([0]), distance_threshold_nm=0.3,
        candidate_frames=[5, 4, 3, 2, 1, 0], n_representatives=10,
    )
    assert [len(record.members) for record in summary.representatives] == [3, 2, 1]
    assert [record.representative_sliced_index for record in summary.representatives] == [1, 4, 5]
    assert summary.representative_sliced_index == 1
    assert summary.largest_cluster_members == [2, 1, 0]


def test_population_ties_use_cluster_labels() -> None:
    from types import SimpleNamespace

    trajectory = SimpleNamespace(n_frames=3, xyz=np.array([[[0., 0., 0.]], [[5., 0., 0.]], [[10., 0., 0.]]]))
    summary = cluster_representative_by_coordinates(
        trajectory=trajectory, atom_indices=np.array([0]), distance_threshold_nm=0.2,
        n_representatives=2,
    )
    assert [record.cluster_label for record in summary.representatives] == sorted(summary.cluster_sizes)[:2]
    assert summary.representatives[0].representative_sliced_index == summary.representative_sliced_index

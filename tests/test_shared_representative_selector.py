"""Regression tests for the shared representative-frame selector refactor.

Task 2.1 made ``trajectory_common.cluster_representative_by_coordinates`` the single
shared coordinate-based representative-frame selector (adding an optional
``candidate_frames`` parameter). These tests guard Requirements 10.4 and 10.6:

- The ``cluster-representative`` tool invokes the shared selector at runtime rather
  than a private re-implementation (runtime spy).
- The shared selector is a single source of truth: every consuming tool references
  the *same* ``trajectory_common`` symbol instead of holding its own copy.
"""

from __future__ import annotations

import importlib
import inspect
from pathlib import Path

import numpy as np
import pytest

import cadd_md.trajectory_common as trajectory_common
from cadd_md.cluster_representative import workflow as cr_workflow
from cadd_md.cluster_representative.workflow import ClusterRepresentativeConfig, ClusterRepresentativeWorkflow


def _write(path: Path, text: str = "x") -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return path


class _FakeTopology:
    """Minimal MDTraj-like topology: every selection returns the single atom."""

    def select(self, selection: str) -> np.ndarray:  # noqa: D401 - test double
        return np.array([0])


class _FakeOutput:
    def __init__(self, n_atoms: int) -> None:
        self.n_atoms = n_atoms

    def save_pdb(self, path: str) -> None:
        Path(path).write_text("REMARK fake representative\n", encoding="utf-8")


class _FakeFrame:
    def atom_slice(self, indices: np.ndarray) -> _FakeOutput:
        return _FakeOutput(len(indices))


class _FakeTrajectory:
    """MDTraj-like trajectory with real ``xyz`` so the shared selector can cluster."""

    def __init__(self) -> None:
        self.xyz = np.array(
            [
                [[0.0, 0.0, 0.0]],
                [[0.1, 0.0, 0.0]],
                [[5.0, 0.0, 0.0]],
            ],
            dtype=float,
        )
        self.n_frames = 3
        self.topology = _FakeTopology()

    def __getitem__(self, index: int) -> _FakeFrame:
        return _FakeFrame()


class _FakeSelected:
    def __init__(self, trajectory: _FakeTrajectory) -> None:
        self.trajectory = trajectory
        self.original_indices = [10, 11, 12]
        self.original_times_ps = [10000.0, 11000.0, 12000.0]


def test_cluster_representative_workflow_invokes_shared_selector(tmp_path: Path, monkeypatch) -> None:
    """The cluster-representative run delegates to the shared selector symbol."""
    topology = _write(tmp_path / "system.pdb")
    trajectory = _write(tmp_path / "traj.xtc")
    cfg = ClusterRepresentativeConfig(
        topology_path=topology,
        trajectory_path=trajectory,
        last_ns=1.0,
        run_directory=tmp_path / "runs",
        registry_path=tmp_path / "registry.sqlite",
    )
    wf = ClusterRepresentativeWorkflow(cfg)

    fake_traj = _FakeTrajectory()
    monkeypatch.setattr(cr_workflow, "load_selected_trajectory", lambda *a, **k: _FakeSelected(fake_traj))

    calls: list[dict] = []
    real_selector = trajectory_common.cluster_representative_by_coordinates

    def spy(**kwargs):
        calls.append(kwargs)
        return real_selector(**kwargs)

    monkeypatch.setattr(cr_workflow, "cluster_representative_by_coordinates", spy)

    output_dir = tmp_path / "out"
    output_dir.mkdir()
    payload = wf._process_clustering(output_dir)

    assert len(calls) == 1, "cluster-representative must invoke the shared selector exactly once"
    assert calls[0]["trajectory"] is fake_traj
    assert (output_dir / cfg.output_complex_filename).exists()
    # representative index resolves to the medoid of the largest cluster (frames 0/1).
    assert payload["representative_sliced_index"] in (0, 1)


def test_cluster_representative_references_single_shared_symbol() -> None:
    """cluster-representative references the shared symbol, not a private copy."""
    assert (
        cr_workflow.cluster_representative_by_coordinates
        is trajectory_common.cluster_representative_by_coordinates
    ), "cluster-representative must use the shared trajectory_common selector"


def test_shared_selector_defined_only_in_trajectory_common() -> None:
    """The selector's single definition lives in trajectory_common (no forks)."""
    source_module = inspect.getmodule(trajectory_common.cluster_representative_by_coordinates)
    assert source_module is trajectory_common
    # The extended shared signature exposes the optional candidate-frames subset param.
    params = inspect.signature(trajectory_common.cluster_representative_by_coordinates).parameters
    assert "candidate_frames" in params


def test_grand_selection_stage_uses_shared_selector_when_implemented() -> None:
    """Grand's selection stage must reference the shared symbol once implemented.

    The grand selection stage is a scaffolding stub at this point in the build
    (implemented in a later task). This test asserts the shared-symbol contract as
    soon as the stage references the selector, and skips until then so the shared
    selector remains the single source of truth for both tools (Req 10.4, 10.6).
    """
    selection_stage = importlib.import_module("cadd_md.grand.selection_stage")
    selector = getattr(selection_stage, "cluster_representative_by_coordinates", None)
    if selector is None:
        pytest.skip("grand selection stage not yet implemented (see tasks 8.x)")
    assert selector is trajectory_common.cluster_representative_by_coordinates

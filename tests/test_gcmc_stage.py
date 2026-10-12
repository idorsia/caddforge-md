"""Integration tests for the GCMC water-sampling stage orchestration.

These tests exercise the *orchestration and ordering* logic of
``cadd_md.grand.gcmc_stage.run_gcmc_stage`` with the heavy GCMC compute engine
fully mocked. The real GCMC/MD engine is never imported: the lazy-import boundary
``_import_gcmc_runtime`` is monkeypatched to return a dict of lightweight fakes,
and the expensive internal helpers (``_prepare_complex``, ``_run_sampling_stage``,
``_build_platform``, ``_close_dcd_reporter``, ``_write_active_structure``,
``_postprocess_trajectory``, ``_compute_adams_b``) are stubbed so the real
``run_gcmc_stage`` control flow is what gets exercised.

The stubs write real placeholder files (checkpoint, raw trajectory, ghost file,
topology, hydrated complex, processed trajectory) so path/existence assertions
hold, and the checkpoint-before-readback ordering is proven by recording the
real ``simulation.saveCheckpoint`` and ``md.load`` calls into a shared ordering
list threaded through the genuine ``run_gcmc_stage`` orchestration.

Validates: Requirements 3.1, 3.3, 3.4, 3.5
"""

from __future__ import annotations

import concurrent.futures
import json
import threading
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from cadd_md.grand import gcmc_stage


# Number of trajectory frames the mocked engine reports. The mocked ghost file is
# written with exactly this many rows so the real frame/ghost alignment checks in
# run_gcmc_stage succeed.
_N_FRAMES = 3


def test_system_generator_initialization_is_serialized() -> None:
    """Concurrent GRAND children cannot race OpenMM force-field discovery."""
    worker_count = 8
    start = threading.Barrier(worker_count)
    state_lock = threading.Lock()
    active = 0
    maximum_active = 0

    def fake_system_generator(**kwargs: Any) -> dict[str, Any]:
        nonlocal active, maximum_active
        with state_lock:
            active += 1
            maximum_active = max(maximum_active, active)
        try:
            time.sleep(0.01)
            return kwargs
        finally:
            with state_lock:
                active -= 1

    def initialize(index: int) -> dict[str, Any]:
        start.wait()
        return gcmc_stage._initialize_system_generator(
            fake_system_generator,
            worker=index,
        )

    with concurrent.futures.ThreadPoolExecutor(max_workers=worker_count) as executor:
        results = list(executor.map(initialize, range(worker_count)))

    assert maximum_active == 1
    assert [result["worker"] for result in results] == list(range(worker_count))


# ---------------------------------------------------------------------------
# Lightweight fakes
# ---------------------------------------------------------------------------


class _FakeUnit:
    """Fake unit module: every attribute is the scalar ``1.0``.

    This lets the plain ``config_value * unit.<name>`` and ``unit.<name> ** 3``
    expressions in ``run_gcmc_stage`` evaluate to ordinary floats without pulling
    in a real units library. The Adams-B computation is stubbed separately, so
    the unit-conversion internals are never touched.
    """

    def __getattr__(self, _name: str) -> float:
        return 1.0


class _FakeContext:
    """Minimal simulation context used by the real velocity/positions calls."""

    def setPositions(self, _positions: Any) -> None:  # noqa: N802
        pass

    def setPeriodicBoxVectors(self, *_vectors: Any) -> None:  # noqa: N802
        pass

    def setVelocitiesToTemperature(self, *_args: Any, **_kwargs: Any) -> None:  # noqa: N802
        pass

    def getState(self, **_kwargs: Any) -> Any:  # noqa: N802
        return object()


class _FakeSimulation:
    """Fake simulation whose ``saveCheckpoint`` records call ordering.

    ``saveCheckpoint`` writes a real (non-empty) placeholder file so the
    existence/size guard in ``run_gcmc_stage`` passes, and appends to the shared
    ordering list so the checkpoint-before-readback ordering can be asserted.
    """

    currentStep = 0

    def __init__(self, order: list[str]) -> None:
        self.context = _FakeContext()
        self._order = order

    def saveCheckpoint(self, path: str) -> None:  # noqa: N802
        self._order.append("saveCheckpoint")
        Path(path).write_text("CHECKPOINT", encoding="utf-8")

    def minimizeEnergy(self, **_kwargs: Any) -> None:  # noqa: N802
        pass

    def step(self, _steps: int) -> None:
        pass


class _FakeTrajectory:
    """Fake mdtraj trajectory with a fixed frame count and a real dcd writer."""

    def __init__(self) -> None:
        self.n_frames = _N_FRAMES

    def save_dcd(self, path: str, force_overwrite: bool = True) -> None:
        Path(path).write_text("RAW-TRAJECTORY-FALLBACK", encoding="utf-8")


class _FakeGcmcSampler:
    """Fake GCMC sampler; writes the raw ghost + trajectory placeholder files.

    The constructor receives the ``ghostFile`` and ``dcd`` paths that the real
    engine would populate, so it writes a frame-aligned ghost file (one row per
    frame) and a placeholder raw trajectory. This keeps the real ghost read/write
    and frame-alignment checks inside ``run_gcmc_stage`` on the genuine path.
    """

    def __init__(self, **kwargs: Any) -> None:
        self.ref_atoms = [0]
        ghost_file = Path(kwargs["ghostFile"])
        dcd_file = Path(kwargs["dcd"])
        # One row per frame: some ghosts, some empty rows.
        ghost_rows = ["0", "1,2", ""]
        assert len(ghost_rows) == _N_FRAMES
        ghost_file.write_text("\n".join(ghost_rows) + "\n", encoding="utf-8")
        dcd_file.write_text("RAW-TRAJECTORY", encoding="utf-8")

    def initialise(self, _context: Any, _ghost_ids: Any) -> None:
        pass

    def deleteWatersInGCMCSphere(self) -> None:  # noqa: N802
        pass


def _make_runtime(order: list[str]) -> dict[str, Any]:
    """Build the fake runtime dict returned by the patched lazy importer."""

    def _md_load(path: str, top: Any = None, **_kwargs: Any) -> _FakeTrajectory:
        # Record the trajectory readback so ordering vs. the checkpoint can be
        # asserted. This is the real readback call inside run_gcmc_stage.
        order.append("md_load")
        return _FakeTrajectory()

    md = SimpleNamespace(
        Topology=SimpleNamespace(from_openmm=lambda _topology: object()),
        load=_md_load,
    )

    app = SimpleNamespace(Simulation=lambda *args, **kwargs: _FakeSimulation(order))
    grand = SimpleNamespace(
        samplers=SimpleNamespace(StandardGCMCSphereSampler=_FakeGcmcSampler)
    )

    return {
        "md": md,
        "openmm": SimpleNamespace(),
        "app": app,
        "unit": _FakeUnit(),
        "BAOABIntegrator": lambda *a, **k: object(),
        "SystemGenerator": lambda *a, **k: object(),
        "Molecule": SimpleNamespace(),
        "off_unit": _FakeUnit(),
        "to_openmm": lambda *a, **k: object(),
        "grand": grand,
    }


def _make_config() -> SimpleNamespace:
    """Fake GrandConfig exposing only the fields run_gcmc_stage reads."""

    return SimpleNamespace(
        trajectory_filename="gcmc_trajectory.dcd",
        ghost_water_filename="ghost_water_state.txt",
        checkpoint_filename="gcmc_checkpoint.chk",
        hydrated_complex_filename="hydrated_complex.pdb",
        gcmc_summary_filename="gcmc_summary.json",
        temperature_kelvin=300.0,
        sphere_radius_angstrom=10.0,
        nonbonded_cutoff_nm=0.9,
        n_ghost_waters=150,
        initialization_passes=5,
        max_production_passes=10,
        ligand_resname="LIG",
        complex_pdb_path=Path("/fake/complex.pdb"),
        ligand_template_sdf=Path("/fake/ligand.sdf"),
    )


def _install_fakes(
    monkeypatch: pytest.MonkeyPatch,
    order: list[str],
    *,
    postprocess_raises: bool = False,
) -> None:
    """Patch the lazy-import boundary and the heavy internal helpers.

    The orchestration (checkpoint write, ghost read/write, trajectory readback,
    summary write, non-strict post-processing) stays on the genuine
    ``run_gcmc_stage`` path; only the engine-touching pieces are stubbed.
    """

    runtime = _make_runtime(order)
    monkeypatch.setattr(gcmc_stage, "_import_gcmc_runtime", lambda: runtime)

    # Adams-B conversion needs real units; bypass it with a plain float.
    monkeypatch.setattr(gcmc_stage, "_compute_adams_b", lambda *a, **k: 0.0)

    # Platform selection would probe the real engine; hand back inert fakes.
    monkeypatch.setattr(gcmc_stage, "_build_platform", lambda _openmm: (object(), {}))

    def _fake_prepare_complex(config: Any, output_dir: Path, runtime: dict[str, Any]) -> dict[str, Any]:
        topology_reference_path = Path(output_dir) / "gcmc_topology.pdb"
        topology_reference_path.write_text("TOPOLOGY", encoding="utf-8")
        topology = SimpleNamespace(getPeriodicBoxVectors=lambda: (1.0, 1.0, 1.0))
        return {
            "system": object(),
            "topology": topology,
            "positions": object(),
            "ghost_residue_ids": [0, 1],
            "reference_atoms": [{"name": "C1", "resname": "LIG", "resid": "1"}],
            "ligand": object(),
            "topology_reference_path": topology_reference_path,
            "input_sha256": {"complex": "a" * 64, "ligand_template": "b" * 64},
        }

    monkeypatch.setattr(gcmc_stage, "_prepare_complex", _fake_prepare_complex)

    def _fake_run_sampling_stage(**kwargs: Any) -> dict[str, Any]:
        return {
            "stage": kwargs["stage_name"],
            "passes_completed": kwargs["target_passes"],
            "target_passes": kwargs["target_passes"],
            "final_water_count": 42,
        }

    monkeypatch.setattr(gcmc_stage, "_run_sampling_stage", _fake_run_sampling_stage)

    def _fake_close_dcd_reporter(_gcmc: Any, dcd_path: Path) -> None:
        order.append("close_dcd")

    monkeypatch.setattr(gcmc_stage, "_close_dcd_reporter", _fake_close_dcd_reporter)

    def _fake_write_active_structure(_sim: Any, _top: Any, _gcmc: Any, output_path: Path, *, app: Any) -> int:
        Path(output_path).write_text("HYDRATED-COMPLEX", encoding="utf-8")
        return 0

    monkeypatch.setattr(gcmc_stage, "_write_active_structure", _fake_write_active_structure)

    def _fake_postprocess_trajectory(**kwargs: Any) -> None:
        if postprocess_raises:
            raise RuntimeError("synthetic post-processing failure")
        Path(kwargs["output_trajectory_path"]).write_text("PROCESSED-TRAJECTORY", encoding="utf-8")

    monkeypatch.setattr(gcmc_stage, "_postprocess_trajectory", _fake_postprocess_trajectory)
    monkeypatch.setattr("cadd_md.grand.archive.write_periodic_archive",
                        lambda path, **kwargs: path.write_text("{}"))


def _run(tmp_path: Path) -> tuple[gcmc_stage.GcmcStageResult, Path]:
    """Run the stage against a mocked engine and return (result, output_dir)."""

    output_dir = tmp_path / "output"
    stdout_path = tmp_path / "stdout.log"
    result = gcmc_stage.run_gcmc_stage(_make_config(), output_dir, stdout_path)
    return result, output_dir


def test_gcmc_stage_writes_completed_progress_snapshot(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    order: list[str] = []
    _install_fakes(monkeypatch, order)
    output_dir = tmp_path / "output"
    progress_path = tmp_path / "progress.json"

    gcmc_stage.run_gcmc_stage(
        _make_config(),
        output_dir,
        tmp_path / "stdout.log",
        progress_path=progress_path,
    )

    payload = json.loads(progress_path.read_text(encoding="utf-8"))
    assert payload["stage"] == "completed"
    assert payload["n_frames"] == _N_FRAMES
    assert "completed" in payload["summary"]


# ---------------------------------------------------------------------------
# Requirement 3.1 - expected output-path set and frame count
# ---------------------------------------------------------------------------


def test_gcmc_stage_returns_expected_output_set_and_frame_count(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """The stage returns the full output-path set with the mocked frame count.

    Validates: Requirements 3.1
    """

    order: list[str] = []
    _install_fakes(monkeypatch, order)

    result, output_dir = _run(tmp_path)

    # Every declared output path is present on the result and exists on disk.
    expected_paths = {
        result.trajectory_path: output_dir / "gcmc_trajectory.dcd",
        result.ghost_water_path: output_dir / "ghost_water_state.txt",
        result.checkpoint_path: output_dir / "gcmc_checkpoint.chk",
        result.hydrated_complex_path: output_dir / "hydrated_complex.pdb",
        result.topology_path: output_dir / "gcmc_topology.pdb",
        result.summary_path: output_dir / "gcmc_summary.json",
    }
    for actual, expected in expected_paths.items():
        assert actual == expected, f"{actual} != {expected}"
        assert actual.exists(), f"missing output file: {actual}"

    # Frame count matches the mocked trajectory readback.
    assert result.n_frames == _N_FRAMES
    assert result.sampling_succeeded is True
    assert result.postprocessing_error is None


# ---------------------------------------------------------------------------
# Requirement 3.3 - checkpoint written before any trajectory readback
# ---------------------------------------------------------------------------


def test_gcmc_stage_checkpoints_before_trajectory_readback(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """saveCheckpoint is recorded before the md.load trajectory readback.

    The ordering is captured through the genuine run_gcmc_stage control flow: the
    real ``simulation.saveCheckpoint`` and ``md.load`` calls append to a shared
    list, which proves the checkpoint is secured before any readback.

    Validates: Requirements 3.3
    """

    order: list[str] = []
    _install_fakes(monkeypatch, order)

    _run(tmp_path)

    assert "saveCheckpoint" in order, "checkpoint was never written"
    assert "md_load" in order, "trajectory readback never happened"
    assert order.index("saveCheckpoint") < order.index("md_load"), (
        f"checkpoint must precede trajectory readback, got order: {order}"
    )
    # The reporter is also closed only after the checkpoint is secured.
    assert order.index("saveCheckpoint") < order.index("close_dcd"), (
        f"checkpoint must precede reporter close/readback, got order: {order}"
    )


# ---------------------------------------------------------------------------
# Requirement 3.4 - non-strict post-processing failure
# ---------------------------------------------------------------------------


def test_gcmc_stage_nonstrict_postprocessing_failure_preserves_outputs(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """A post-processing failure is recorded but preserves checkpoint/trajectory.

    Validates: Requirements 3.4
    """

    order: list[str] = []
    _install_fakes(monkeypatch, order, postprocess_raises=True)

    # The run must NOT raise despite the post-processing failure.
    result, output_dir = _run(tmp_path)

    # The checkpoint and a usable trajectory file are both preserved.
    assert result.checkpoint_path.exists(), "checkpoint must be preserved on postproc failure"
    assert result.trajectory_path.exists(), "trajectory must be preserved on postproc failure"

    # The error is recorded and the stage still reports sampling success.
    assert result.postprocessing_error is not None
    assert "synthetic post-processing failure" in result.postprocessing_error
    assert result.sampling_succeeded is True

    # The recorded error is also captured in the summary file (3.4 + 3.5).
    summary = json.loads(result.summary_path.read_text(encoding="utf-8"))
    assert summary["postprocessing_error"] is not None


# ---------------------------------------------------------------------------
# Requirement 3.5 - summary contents
# ---------------------------------------------------------------------------


def test_gcmc_stage_summary_records_paths_frames_and_status(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """The gcmc summary records produced paths, frame count, and success status.

    Validates: Requirements 3.5
    """

    order: list[str] = []
    _install_fakes(monkeypatch, order)

    result, output_dir = _run(tmp_path)

    assert result.summary_path.exists()
    summary = json.loads(result.summary_path.read_text(encoding="utf-8"))

    # Frame count and success/failure indication are recorded.
    assert summary["n_frames"] == _N_FRAMES
    assert summary["sampling_succeeded"] is True

    # Produced output paths are recorded in the summary.
    outputs = summary["outputs"]
    assert outputs["trajectory"] == str(result.trajectory_path)
    assert outputs["ghost_water"] == str(result.ghost_water_path)
    assert outputs["checkpoint"] == str(result.checkpoint_path)
    assert outputs["topology"] == str(result.topology_path)
    assert outputs["hydrated_complex"] == str(result.hydrated_complex_path)

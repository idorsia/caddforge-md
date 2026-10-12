"""Property test for the grand workflow's successful Result surface.

This module implements design correctness Property 8 for the ``grand`` tool
(spec: ``.kiro/specs/grand``):

- Property 8 (task 10.6) — Successful runs expose the required paths, ports, and
  metrics.

Validates: Requirements 1.4, 5.2, 5.4.

The GCMC compute engine is never imported here. Instead the two heavy stage
bodies (:func:`cadd_md.grand.workflow.run_gcmc_stage` and
:func:`cadd_md.grand.workflow.run_selection_stage`) are monkeypatched with
lightweight fakes that write placeholder output files into the work directory and
return ``GcmcStageResult`` / ``SelectionStageResult`` instances describing those
files. The workflow then runs on the ``local`` backend (no scratch, so the work
directory coincides with the job-directory output directory), and the produced
``Result`` is asserted against the required ``paths``/``metrics`` keys and against
the ``GrandTool`` output-port ``result_path_key`` set (port/paths consistency).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from caddforge.core.job import JobStatus

from cadd_md.grand import gcmc_stage as gcmc_module
from cadd_md.grand import selection_stage as selection_module
from cadd_md.grand.gcmc_stage import GcmcStageResult
from cadd_md.grand.selection_stage import SelectionStageResult
from cadd_md.grand.workflow import GrandConfig, GrandWorkflow
from cadd_md.tool import GrandTool


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #

# Required Result.paths keys on a successful run (Requirement 5.2).
_REQUIRED_PATH_KEYS = (
    "results_json",
    "output_dir",
    "representative_complex",
    "trajectory",
    "checkpoint",
    "stdout_log",
    "stderr_log",
)

# Required Result.metrics keys on a successful run (Requirement 5.4).
_REQUIRED_METRIC_KEYS = ("n_frames_sampled", "representative_frame_index")


def _write(path: Path, text: str = "x") -> Path:
    """Write a placeholder file (creating parents) and return its path."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return path


def _make_config(root: Path) -> GrandConfig:
    """Build a valid ``GrandConfig`` with placeholder inputs on the local backend.

    The ``run_directory`` and ``registry_path`` live under ``root`` so each
    Hypothesis example runs in isolation, and the ``local`` backend guarantees the
    stages execute in place (work root == job-directory output dir), so no scratch
    copy-back is exercised.
    """
    inputs = root / "inputs"
    complex_pdb = _write(inputs / "complex.pdb")
    ligand_sdf = _write(inputs / "ligand_template.sdf")
    return GrandConfig(
        complex_pdb_path=complex_pdb,
        ligand_template_sdf=ligand_sdf,
        ligand_resname="LIG",
        backend="local",
        run_directory=root / "runs",
        registry_path=root / "registry.sqlite",
    )


def _install_fake_stages(
    monkeypatch: Any,
    *,
    n_frames: int,
    representative_frame_index: int,
    produce_protein: bool,
    produce_ligand: bool,
) -> None:
    """Monkeypatch the two stage entry points with placeholder-writing fakes.

    Both stages are patched in the ``cadd_md.grand.workflow`` namespace (where the
    workflow imported them) so the real GCMC engine is never touched. Each fake
    writes its declared output files into the ``output_dir`` the workflow passes in
    and returns a stage-result dataclass pointing at those files.
    """

    def fake_run_gcmc_stage(config: GrandConfig, output_dir: Path, stdout_path: Path) -> GcmcStageResult:
        output_dir.mkdir(parents=True, exist_ok=True)
        trajectory = _write(output_dir / config.trajectory_filename)
        ghost = _write(output_dir / config.ghost_water_filename)
        checkpoint = _write(output_dir / config.checkpoint_filename)
        hydrated = _write(output_dir / config.hydrated_complex_filename)
        topology = _write(output_dir / "topology.pdb")
        summary = _write(output_dir / config.gcmc_summary_filename, "{}")
        return GcmcStageResult(
            trajectory_path=trajectory,
            ghost_water_path=ghost,
            checkpoint_path=checkpoint,
            hydrated_complex_path=hydrated,
            topology_path=topology,
            summary_path=summary,
            n_frames=n_frames,
            sampling_succeeded=True,
            postprocessing_error=None,
        )

    def fake_run_selection_stage(
        config: GrandConfig,
        *,
        topology_path: Path,
        trajectory_path: Path,
        ghost_water_path: Path,
        output_dir: Path,
    ) -> SelectionStageResult:
        output_dir.mkdir(parents=True, exist_ok=True)
        complex_path = _write(output_dir / config.representative_complex_filename)
        protein_path: Path | None = None
        ligand_path: Path | None = None
        if produce_protein:
            protein_path = _write(output_dir / config.representative_protein_filename)
        if produce_ligand:
            ligand_path = _write(output_dir / config.representative_ligand_filename)
        summary = _write(output_dir / config.selection_summary_filename, "{}")
        return SelectionStageResult(
            representative_complex=complex_path,
            representative_protein=protein_path,
            representative_ligand=ligand_path,
            summary_path=summary,
            representative_frame_index=representative_frame_index,
            selection_succeeded=True,
            ligand_export_error=None if produce_ligand else "ligand export skipped",
        )

    monkeypatch.setattr("cadd_md.grand.workflow.run_gcmc_stage", fake_run_gcmc_stage)
    monkeypatch.setattr("cadd_md.grand.workflow.run_selection_stage", fake_run_selection_stage)


# --------------------------------------------------------------------------- #
# Property 8 (task 10.6): Successful runs expose required paths, ports, metrics.
# Validates: Requirements 1.4, 5.2, 5.4
# --------------------------------------------------------------------------- #


@settings(max_examples=100, deadline=None, suppress_health_check=[HealthCheck.function_scoped_fixture])
@given(
    n_frames=st.integers(min_value=1, max_value=10_000),
    representative_frame_index=st.integers(min_value=0, max_value=10_000),
    produce_protein=st.booleans(),
    produce_ligand=st.booleans(),
)
def test_property8_successful_run_exposes_paths_ports_and_metrics(
    n_frames: int,
    representative_frame_index: int,
    produce_protein: bool,
    produce_ligand: bool,
    tmp_path_factory,
    monkeypatch,
) -> None:
    """Property 8: a successful grand run exposes required paths, ports, and metrics.

    For any successful run (mocked stages writing placeholder files), the produced
    ``Result``:

    - has status COMPLETED,
    - has ``paths`` containing the representative complex, GCMC trajectory, run
      checkpoint, output directory, stdout log, and stderr log (Requirement 5.2),
      plus ``representative_protein`` / ``representative_ligand`` when produced
      (Requirement 5.3),
    - has every populated ``GrandTool`` output-port ``result_path_key`` present as a
      key in ``Result.paths`` (Requirement 1.4), and
    - has ``metrics`` containing ``n_frames_sampled`` and
      ``representative_frame_index`` (Requirement 5.4).
    """
    root = tmp_path_factory.mktemp("p8")
    config = _make_config(root)
    _install_fake_stages(
        monkeypatch,
        n_frames=n_frames,
        representative_frame_index=representative_frame_index,
        produce_protein=produce_protein,
        produce_ligand=produce_ligand,
    )

    workflow = GrandWorkflow(config)
    job = workflow.prepare_job()
    result = workflow.run(job)

    # The run completed successfully.
    assert result.status == JobStatus.COMPLETED

    # Required Result.paths keys are present (Requirement 5.2).
    for key in _REQUIRED_PATH_KEYS:
        assert key in result.paths, f"missing required Result.paths key: {key}"

    # Optional representative outputs appear iff produced (Requirement 5.3).
    assert ("representative_protein" in result.paths) == produce_protein
    assert ("representative_ligand" in result.paths) == produce_ligand

    # Required Result.metrics keys are present with the expected values (Req 5.4).
    for key in _REQUIRED_METRIC_KEYS:
        assert key in result.metrics, f"missing required Result.metrics key: {key}"
    assert result.metrics["n_frames_sampled"] == n_frames
    assert result.metrics["representative_frame_index"] == representative_frame_index

    # Port/paths consistency (Requirement 1.4): every populated output-port
    # result_path_key is a key in Result.paths. representative_complex and
    # output_dir are always populated; representative_protein / representative_ligand
    # are populated only when the corresponding optional output was produced.
    populated_by_flag = {
        "representative_complex": True,
        "output_dir": True,
        "representative_protein": produce_protein,
        "representative_ligand": produce_ligand,
    }
    for port in GrandTool.output_ports:
        key = port.result_path_key
        if populated_by_flag.get(key, False):
            assert key in result.paths, (
                f"populated output-port result_path_key {key!r} is not a key in Result.paths"
            )

"""Unit tests for :class:`GrandWorkflow` orchestration with mocked stages.

These tests exercise the ``grand`` workflow *orchestration* layer without running
the heavy GCMC / selection science. Both stages are monkeypatched at their import
site in :mod:`cadd_md.grand.workflow` (``run_gcmc_stage`` and
``run_selection_stage``) with lightweight fakes that record their invocation order
and write placeholder output files into the ``output_dir`` they are handed. This
lets the tests assert the workflow contract directly:

- GCMC-before-selection ordering and the "no selection when GCMC yields no
  frames" rule (Requirement 5.1).
- Local-mode execution writes stage outputs and the standardized Result under the
  job directory ``results/<output_dir_name>/`` (Requirements 6.1, 7.2).
- Slurm-mode execution runs in a monkeypatched scratch work root, copies the
  output tree back to the job directory, and cleans the scratch directory
  (Requirements 7.1, 7.6), mirroring the established cluster-representative slurm
  test pattern.
- A scratch-removal failure logs a warning without changing the Result status
  (Requirement 7.7).
- The six lifecycle log events are emitted (Requirement 11.5).
- The standard job-directory layout is produced (Requirements 11.1-11.4, 11.6).
- Failure in either stage persists metadata and the FAILED registry status
  (Requirement 5.7).
"""

from __future__ import annotations

import logging
import shutil
from pathlib import Path
from typing import Any, Callable

import pytest

from caddforge.core.execution import load_result_for_job
from caddforge.core.job import JobStatus
from caddforge.core.job_registry import get_job

import cadd_md.grand.workflow as workflow_module
from cadd_md.grand.gcmc_stage import GcmcStageResult
from cadd_md.grand.selection_stage import SelectionStageResult
from cadd_md.grand.workflow import GrandConfig, GrandWorkflow

WORKFLOW_LOGGER = "cadd_md.grand.workflow"


# --------------------------------------------------------------------------- #
# Helpers / fakes
# --------------------------------------------------------------------------- #


def _write(path: Path, text: str = "x") -> Path:
    """Write a placeholder file and return its path."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return path


def _make_config(tmp_path: Path, *, backend: str = "local", **overrides: Any) -> GrandConfig:
    """Build a valid ``GrandConfig`` with placeholder inputs and a tmp run dir."""
    complex_pdb = _write(tmp_path / "inputs" / "complex.pdb")
    ligand_sdf = _write(tmp_path / "inputs" / "ligand.sdf")
    return GrandConfig(
        complex_pdb_path=complex_pdb,
        ligand_template_sdf=ligand_sdf,
        ligand_resname="LIG",
        run_directory=tmp_path / "runs" / "grand",
        registry_path=tmp_path / "registry.sqlite",
        backend=backend,
        **overrides,
    )


def _fake_gcmc(
    call_order: list[str], *, n_frames: int = 3
) -> Callable[[Any, Path, Path], GcmcStageResult]:
    """Return a fake ``run_gcmc_stage`` that writes placeholder GCMC outputs.

    The fake mirrors the real stage's contract: it writes every produced file
    into the ``output_dir`` it receives and returns a :class:`GcmcStageResult`
    whose paths point at those files. ``n_frames`` controls the reported frame
    count (``< 1`` drives the FAILED / no-selection path).
    """

    def _run(config: Any, output_dir: Path, stdout_path: Path) -> GcmcStageResult:
        call_order.append("gcmc")
        output_dir.mkdir(parents=True, exist_ok=True)
        # A GCMC stage writes its engine progress to the stdout log it is handed.
        _write(stdout_path, "gcmc progress\n")
        trajectory = _write(output_dir / config.trajectory_filename, "traj")
        ghost = _write(output_dir / config.ghost_water_filename, "\n")
        checkpoint = _write(output_dir / config.checkpoint_filename, "chk")
        hydrated = _write(output_dir / config.hydrated_complex_filename, "pdb")
        topology = _write(output_dir / "gcmc_topology.pdb", "top")
        summary = _write(output_dir / config.gcmc_summary_filename, "{}")
        return GcmcStageResult(
            trajectory_path=trajectory,
            ghost_water_path=ghost,
            checkpoint_path=checkpoint,
            hydrated_complex_path=hydrated,
            topology_path=topology,
            summary_path=summary,
            n_frames=n_frames,
            sampling_succeeded=n_frames >= 1,
            postprocessing_error=None,
            raw_trajectory_path=_write(output_dir / "raw.dcd", "raw"),
            archive_path=_write(output_dir / "periodic_archive.json", "{}"),
        )

    return _run


def _fake_selection(call_order: list[str]) -> Callable[..., SelectionStageResult]:
    """Return a fake ``run_selection_stage`` that writes placeholder outputs."""

    def _run(
        config: Any,
        *,
        topology_path: Path,
        trajectory_path: Path,
        ghost_water_path: Path,
        output_dir: Path,
        archive_path: Path | None = None,
    ) -> SelectionStageResult:
        call_order.append("selection")
        output_dir.mkdir(parents=True, exist_ok=True)
        complex_pdb = _write(output_dir / config.representative_complex_filename, "pdb")
        protein_pdb = _write(output_dir / config.representative_protein_filename, "pdb")
        ligand_sdf = _write(output_dir / config.representative_ligand_filename, "sdf")
        summary = _write(output_dir / config.selection_summary_filename, "{}")
        return SelectionStageResult(
            representative_complex=complex_pdb,
            representative_protein=protein_pdb,
            representative_ligand=ligand_sdf,
            summary_path=summary,
            representative_frame_index=2,
            selection_succeeded=True,
            ligand_export_error=None,
            representative_pocket_complex=_write(output_dir / config.representative_pocket_complex_filename, "pocket"),
            pocket_manifest_path=_write(output_dir / "pocket.hydration.json", "{}"),
        )

    return _run


def _install_stage_fakes(
    monkeypatch: pytest.MonkeyPatch,
    call_order: list[str],
    *,
    gcmc_frames: int = 3,
    selection: Callable[..., SelectionStageResult] | None = None,
) -> None:
    """Patch both stage entry points in the workflow module with fakes."""
    monkeypatch.setattr(workflow_module, "run_gcmc_stage", _fake_gcmc(call_order, n_frames=gcmc_frames))
    monkeypatch.setattr(
        workflow_module,
        "run_selection_stage",
        selection if selection is not None else _fake_selection(call_order),
    )


# --------------------------------------------------------------------------- #
# Requirement 5.1: GCMC-before-selection ordering
# --------------------------------------------------------------------------- #


def test_gcmc_runs_before_selection(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The GCMC stage runs before the selection stage (Requirement 5.1)."""
    call_order: list[str] = []
    _install_stage_fakes(monkeypatch, call_order)
    wf = GrandWorkflow(_make_config(tmp_path))

    job = wf.prepare_job()
    result = wf.run(job)

    assert result.status == JobStatus.COMPLETED
    assert call_order == ["gcmc", "selection"]


def test_selection_skipped_when_gcmc_yields_no_frames(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Selection is not called and the run FAILS when GCMC yields <1 frame (5.1)."""
    call_order: list[str] = []
    _install_stage_fakes(monkeypatch, call_order, gcmc_frames=0)
    wf = GrandWorkflow(_make_config(tmp_path))

    job = wf.prepare_job()
    result = wf.run(job)

    assert result.status == JobStatus.FAILED
    assert call_order == ["gcmc"]
    assert "selection" not in call_order


# --------------------------------------------------------------------------- #
# Requirements 6.1, 7.2: local-mode writes results under the job dir
# --------------------------------------------------------------------------- #


def test_local_mode_writes_results_under_job_dir(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Local-mode stage outputs land under results/<output_dir_name>/ (6.1, 7.2)."""
    call_order: list[str] = []
    _install_stage_fakes(monkeypatch, call_order)
    cfg = _make_config(tmp_path)
    wf = GrandWorkflow(cfg)
    run_dir = Path(cfg.run_directory)
    output_dir = run_dir / "results" / cfg.output_dir_name

    job = wf.prepare_job()
    result = wf.run(job)

    assert result.status == JobStatus.COMPLETED
    # Stage outputs are written directly inside the job-directory output dir; no
    # stray top-level output directory is created (Requirement 7.2).
    assert (output_dir / cfg.trajectory_filename).exists()
    assert (output_dir / cfg.representative_complex_filename).exists()
    assert not (run_dir / cfg.output_dir_name).exists()

    # Result paths point at the job-directory locations (Requirement 6.1).
    assert result.paths["output_dir"] == output_dir
    assert result.paths["representative_complex"] == output_dir / cfg.representative_complex_filename
    assert result.paths["trajectory"] == output_dir / cfg.trajectory_filename

    # The persisted Result is retrievable by job id (Requirement 6.1).
    loaded = load_result_for_job(job)
    assert loaded is not None
    assert loaded.status == JobStatus.COMPLETED
    assert loaded.metrics["n_frames_sampled"] == 3
    assert loaded.metrics["representative_frame_index"] == 2


# --------------------------------------------------------------------------- #
# Requirements 7.1, 7.6: slurm-mode scratch execution, copy-back, cleanup
# --------------------------------------------------------------------------- #


def test_slurm_mode_copies_back_and_cleans_scratch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Slurm-mode copies the output tree back and removes scratch (7.1, 7.6)."""
    call_order: list[str] = []
    _install_stage_fakes(monkeypatch, call_order)
    cfg = _make_config(tmp_path, backend="slurm")
    wf = GrandWorkflow(cfg)
    run_dir = Path(cfg.run_directory)
    scratch = tmp_path / "scratch"
    output_dir = run_dir / "results" / cfg.output_dir_name

    monkeypatch.setenv("SLURM_JOB_ID", "123")
    # Mirror the cluster-representative slurm test: force the work root to scratch.
    monkeypatch.setattr(wf, "_resolve_work_root", lambda _run_dir: scratch)

    job = wf.prepare_job()
    result = wf.run(job)

    assert result.status == JobStatus.COMPLETED
    assert call_order == ["gcmc", "selection"]
    # Every produced file exists at its corresponding relative path in the job dir.
    assert (output_dir / cfg.trajectory_filename).exists()
    assert (output_dir / cfg.representative_complex_filename).exists()
    assert (output_dir / cfg.gcmc_summary_filename).exists()
    assert (output_dir / cfg.selection_summary_filename).exists()
    for key in ("representative_pocket_complex", "pocket_manifest", "raw_periodic_trajectory", "periodic_archive", "ghost_water_states", "aligned_trajectory"):
        assert result.paths[key].is_relative_to(output_dir)
        assert result.paths[key].is_file()
    # Scratch is cleaned up after copy-back (Requirement 7.6).
    assert not scratch.exists()


# --------------------------------------------------------------------------- #
# Requirement 7.7: scratch-removal failure logs a warning, status unchanged
# --------------------------------------------------------------------------- #


def test_scratch_removal_failure_logs_warning_without_changing_status(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """A failed scratch removal logs a warning but keeps status COMPLETED (7.7)."""
    call_order: list[str] = []
    _install_stage_fakes(monkeypatch, call_order)
    cfg = _make_config(tmp_path, backend="slurm")
    wf = GrandWorkflow(cfg)
    scratch = tmp_path / "scratch"

    monkeypatch.setenv("SLURM_JOB_ID", "123")
    monkeypatch.setattr(wf, "_resolve_work_root", lambda _run_dir: scratch)

    def _boom(*_args: Any, **_kwargs: Any) -> None:
        raise OSError("cannot remove scratch")

    # Only the finally-block scratch removal calls rmtree on a fresh run (the
    # success copy-back uses copytree); make that removal raise.
    monkeypatch.setattr(workflow_module.shutil, "rmtree", _boom)

    job = wf.prepare_job()
    with caplog.at_level(logging.WARNING, logger=WORKFLOW_LOGGER):
        result = wf.run(job)

    assert result.status == JobStatus.COMPLETED
    warnings = [rec.getMessage() for rec in caplog.records if rec.levelno == logging.WARNING]
    assert any("Failed to remove scratch work root" in message for message in warnings)
    # The scratch directory remains because removal failed.
    assert scratch.exists()


# --------------------------------------------------------------------------- #
# Requirement 11.5: lifecycle log events
# --------------------------------------------------------------------------- #


def test_lifecycle_log_events_emitted(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """The six lifecycle log events are emitted at INFO (Requirement 11.5)."""
    call_order: list[str] = []
    _install_stage_fakes(monkeypatch, call_order)
    wf = GrandWorkflow(_make_config(tmp_path))

    with caplog.at_level(logging.INFO, logger=WORKFLOW_LOGGER):
        job = wf.prepare_job()
        result = wf.run(job)

    assert result.status == JobStatus.COMPLETED
    messages = [rec.getMessage() for rec in caplog.records]
    joined = "\n".join(messages)

    # job-preparation start
    assert any("Preparing grand job" in message for message in messages)
    # GCMC start + completion
    assert "Starting GCMC water-sampling stage" in joined
    assert "GCMC water-sampling stage completed" in joined
    # selection start + completion
    assert "Starting representative-selection stage" in joined
    assert "Representative-selection stage completed" in joined
    # job finish
    assert any(
        ("finished; both stages completed" in message)
        or ("completed successfully" in message)
        for message in messages
    )


# --------------------------------------------------------------------------- #
# Requirements 11.1-11.4, 11.6: standard job-directory layout
# --------------------------------------------------------------------------- #


def test_job_directory_layout(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The standard job-directory layout is produced (11.1-11.4, 11.6)."""
    call_order: list[str] = []
    _install_stage_fakes(monkeypatch, call_order)
    cfg = _make_config(tmp_path)
    wf = GrandWorkflow(cfg)
    run_dir = Path(cfg.run_directory)

    job = wf.prepare_job()

    # config.json and metadata.json exist before either stage runs (Requirement 11.1).
    assert (run_dir / "config.json").exists()
    assert (run_dir / "metadata.json").exists()

    result = wf.run(job)
    assert result.status == JobStatus.COMPLETED

    # stdout.log / stderr.log (Requirement 11.3).
    assert (run_dir / "stdout.log").exists()
    assert (run_dir / "stderr.log").exists()

    # results/results.json + results/result_record.json (Requirement 11.6).
    results_dir = run_dir / "results"
    assert (results_dir / "results.json").exists()
    assert (results_dir / "result_record.json").exists()

    # stage outputs under results/<output_dir_name>/ (Requirement 11.4).
    output_dir = results_dir / cfg.output_dir_name
    assert output_dir.is_dir()
    assert (output_dir / cfg.trajectory_filename).exists()
    assert (output_dir / cfg.representative_complex_filename).exists()


# --------------------------------------------------------------------------- #
# Requirement 5.7: FAILED paths persist metadata and registry status
# --------------------------------------------------------------------------- #


def test_stage_failure_persists_metadata_and_registry_status(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A raising stage yields a FAILED Result, metadata, and registry status (5.7)."""
    call_order: list[str] = []

    def _raising_gcmc(config: Any, output_dir: Path, stdout_path: Path) -> GcmcStageResult:
        call_order.append("gcmc")
        raise RuntimeError("input preparation failed")

    monkeypatch.setattr(workflow_module, "run_gcmc_stage", _raising_gcmc)
    monkeypatch.setattr(workflow_module, "run_selection_stage", _fake_selection(call_order))
    cfg = _make_config(tmp_path)
    wf = GrandWorkflow(cfg)
    run_dir = Path(cfg.run_directory)

    job = wf.prepare_job()
    result = wf.run(job)

    # Result is FAILED and records the failure reason (Requirement 5.7).
    assert result.status == JobStatus.FAILED
    assert "input preparation failed" in str(result.metrics.get("error", ""))
    assert call_order == ["gcmc"]

    # metadata.json is persisted with FAILED status (Requirement 5.7).
    assert (run_dir / "metadata.json").exists()

    # The FAILED result record is persisted and reloadable (Requirement 5.7).
    loaded = load_result_for_job(job)
    assert loaded is not None
    assert loaded.status == JobStatus.FAILED

    # The job registry records the FAILED status (Requirement 5.7).
    registered = get_job(job.id, registry_path=cfg.registry_path)
    assert registered is not None
    assert registered.status == JobStatus.FAILED


@pytest.mark.parametrize('scratch_copy_failure', [False, True])
def test_failure_preserves_structure_validation_reports(tmp_path, monkeypatch, scratch_copy_failure):
    import json

    def fail_with_report(config, output_dir, stdout_path):
        output_dir.mkdir(parents=True, exist_ok=True)
        (output_dir / 'generated.validation.json').write_text('{"valid": false}\n')
        raise ValueError('generated invalid structure')

    monkeypatch.setattr(workflow_module, 'run_gcmc_stage', fail_with_report)
    workflow = GrandWorkflow(_make_config(tmp_path))
    if scratch_copy_failure:
        scratch = tmp_path / 'scratch'
        monkeypatch.setattr(workflow, '_resolve_work_root', lambda *args, **kwargs: scratch)
        monkeypatch.setattr(workflow, '_copytree_with_metadata_fallback',
                            lambda *args: (_ for _ in ()).throw(OSError('generated copy failure')))
    result = workflow.run(workflow.prepare_job())
    assert result.status is JobStatus.FAILED
    report = Path(result.paths['validation_generated.validation'])
    assert report.is_file()
    assert json.loads(report.read_text()) == {'valid': False}
    if scratch_copy_failure:
        assert scratch.is_dir()


@pytest.mark.parametrize("failure", [False, True])
@pytest.mark.parametrize("copy_damage", [None, "missing", "changed"])
def test_binding_artifacts_survive_scratch_publication(tmp_path, monkeypatch, failure, copy_damage):
    _install_stage_fakes(monkeypatch, [])
    original_stage = workflow_module.run_gcmc_stage

    def stage(config, output_dir, stdout_path):
        output_dir.mkdir(parents=True, exist_ok=True)
        (output_dir / "ligand_binding.json").write_text('{"status":"completed"}')
        (output_dir / "resolved_ligand.sdf").write_text("generated ligand")
        if failure:
            raise ValueError("generated downstream failure")
        return original_stage(config, output_dir, stdout_path)

    monkeypatch.setattr(workflow_module, "run_gcmc_stage", stage)
    workflow = GrandWorkflow(_make_config(tmp_path))
    scratch = tmp_path / "scratch"
    monkeypatch.setattr(workflow, "_resolve_work_root", lambda *a, **k: scratch)
    copy = workflow._copytree_with_metadata_fallback

    def damaged_copy(source, target):
        copy(source, target)
        artifact = target / "resolved_ligand.sdf"
        if copy_damage == "missing":
            artifact.unlink()
        elif copy_damage == "changed":
            artifact.write_text("X" * len(artifact.read_text()))

    monkeypatch.setattr(workflow, "_copytree_with_metadata_fallback", damaged_copy)
    job = workflow.prepare_job()
    result = workflow.run(job)
    assert result.status is (JobStatus.FAILED if failure or copy_damage else JobStatus.COMPLETED)
    assert Path(result.paths["resolved_ligand"]).read_text() == "generated ligand"
    assert Path(result.paths["ligand_binding"]).read_text() == '{"status":"completed"}'
    assert scratch.exists() == bool(copy_damage)
    assert load_result_for_job(job).to_dict() == result.to_dict()

"""GaMD workbench contracts and independent analysis use synthetic scientific data."""

import csv
import json
from pathlib import Path

import numpy as np
import pytest
from cadd_md.gamd import GaMDConfig
from cadd_md.gamd.analysis_workflow import GaMDAnalysisConfig, GaMDAnalysisWorkflow
from cadd_md.gamd.engine import run_replica
from cadd_md.gamd.gui import retain_gui_inputs, review, tool_specs
from cadd_md.gamd.gui_results import csv_preview
from caddforge.core import Job, JobStatus, Result
from caddforge.core.execution import load_result_for_job
from test_gamd_execution import short_config, toy_prepared


def source(tmp_path):
    prepared = toy_prepared(tmp_path / "preparation")
    out = tmp_path / "simulation"
    record = run_replica(
        prepared,
        short_config(coordinate_storage="trajectory"),
        out,
        42,
        0,
        {
            "model_hash": prepared.summary["model_hash"],
            "temperature_kelvin": 310,
            "box_nm": (np.eye(3) * 4).tolist(),
        },
        1,
    )
    return out / "simulation.json", record


def test_registration_defaults_and_review_do_not_invent_scientific_settings(tmp_path):
    specs = tool_specs()
    assert [s.tool_id for s in specs] == ["md/gamd", "md/gamd-analysis"]
    cfg = GaMDConfig(
        protein_pdb_path=tmp_path / "protein.pdb", production_ns=200, repeats=5
    )
    assert cfg.analysis.cvs == [] and cfg.analysis.profiles == []
    details = review(cfg)
    assert details["rows"]["Total requested production (ns)"] == 1000
    assert specs[0].editors[0].config_fields == ("analysis",)
    assert specs[0].input_choices[0].alternatives[1].fields[:2] == (
        "complex_pdb_path",
        "ligand_path",
    )


@pytest.mark.parametrize(
    ("extra", "reason"),
    [
        ({"unavailable_sources": ["legacy-replica"]}, "no subset"),
        ({"sources": [{}] * 501}, "500-source"),
    ],
)
def test_trajectory_action_never_silently_omits_unavailable_or_excess_sources(
    tmp_path, extra, reason
):
    from cadd_md.gamd.gui import trajectory_draft

    path = tmp_path / "simulation-manifest.json"
    path.write_text(json.dumps({"version": 1, "sources": [], **extra}))
    job = Job("ensemble", "gamd", run_directory=tmp_path)
    result = Result(
        job.id, job.tool_name, JobStatus.COMPLETED, paths={"simulation_manifest": path}
    )
    with pytest.raises(ValueError, match=reason):
        trajectory_draft(job, result)


def test_independent_analysis_reuses_archive_without_dynamics_or_full_trajectory_copy(
    tmp_path, monkeypatch
):
    src, record = source(tmp_path / "original")
    import cadd_md.gamd.engine as engine

    monkeypatch.setattr(
        engine, "run_replica", lambda *a, **k: pytest.fail("Analysis ran dynamics")
    )
    cfg = GaMDAnalysisConfig(
        source_result_path=src,
        run_directory=tmp_path / "analysis",
        registry_path=tmp_path / "registry.sqlite",
        source_job_ids=["original"],
    )
    job = GaMDAnalysisWorkflow(cfg).submit()
    result = load_result_for_job(job)
    assert result.status == JobStatus.COMPLETED, result.to_dict()
    assert result.metrics["analysis_status"] == "diagnostics_only"
    assert not list(Path(job.run_directory).rglob("trajectory.xtc"))
    assert not list(Path(job.run_directory).rglob("*.npy"))
    index = result.paths["gui_analysis_manifest"]
    with index.open() as handle:
        views = list(csv.DictReader(handle))
    assert {v["view_id"] for v in views} == {"overview", "diagnostics"}
    payload = json.loads(
        (
            index.parent
            / next(v["manifest"] for v in views if v["view_id"] == "diagnostics")
        ).read_text()
    )
    assert len(payload["series"][0]["points"]) == 20
    assert payload["series"][0]["x_unit"] == "ns"
    calibration_row = next(v for v in views if v["group_id"] == "0-calibration")
    calibration = json.loads((index.parent / calibration_row["manifest"]).read_text())
    assert len(calibration["images"]) == 2
    assert len(calibration["series"]) == 4
    assert calibration["series"][0]["x_unit"] == "ns"
    assert calibration["series"][0]["y_unit"] == "kJ/mol"
    assert calibration["series"][0]["points"][-1][0] == 0
    assert all((index.parent / image["path"]).is_file() for image in calibration["images"])
    with (index.parent / calibration["table_path"]).open() as handle:
        assert len(list(csv.DictReader(handle))) == 2
    assert Path(result.paths["analysis"]).parent in (index.parent / calibration["table_path"]).resolve().parents
    assert get_metadata(job)["source_job_ids"] == ["original"]


def get_metadata(job):
    return json.loads((Path(job.run_directory) / "metadata.json").read_text())[
        "metadata"
    ]


def test_calibration_artifacts_are_delivered_by_shared_gui(tmp_path):
    gui = pytest.importorskip("caddforge_gui.analysis")
    from caddforge.gui import discover_gui_extensions
    from caddforge_gui.config import GuiConfig
    from caddforge_gui.workbench import Workbench

    src, _ = source(tmp_path / "original")
    cfg = GaMDAnalysisConfig(
        source_result_path=src, run_directory=tmp_path / "runs/analysis",
        registry_path=tmp_path / "registry.sqlite",
    )
    job = GaMDAnalysisWorkflow(cfg).submit()
    extension = next(e for e in discover_gui_extensions() if e.plugin_id == "md")
    store = gui.AnalysisStore(Workbench(
        GuiConfig(runs_root=tmp_path / "runs", registry_path=cfg.registry_path), [extension],
    ))
    page = store.page(job.id, view_id="diagnostics", group_id="0-calibration")
    assert len(page["images"]) == 2
    assert len(page["series"]) == 4
    assert all(s["csv"].startswith(f"/api/v1/jobs/{job.id}/artifacts/") for s in page["series"])
    assert all(len(s["points"]) <= 4000 for s in page["series"])
    assert page["total"] == 2


def test_partial_ensemble_requires_explicit_completed_replica_selection(tmp_path):
    src, _ = source(tmp_path / "original")
    manifest = tmp_path / "replicas.csv"
    with manifest.open("w", newline="") as handle:
        writer = csv.DictWriter(
            handle, ["replica_index", "status", "simulation_record", "job_id"]
        )
        writer.writeheader()
        writer.writerows(
            [
                {
                    "replica_index": 0,
                    "status": "COMPLETED",
                    "simulation_record": str(src),
                    "job_id": "good",
                },
                {
                    "replica_index": 1,
                    "status": "FAILED",
                    "simulation_record": "",
                    "job_id": "failed",
                },
            ]
        )
    cfg = GaMDAnalysisConfig(
        source_result_path=manifest,
        run_directory=tmp_path / "all",
        registry_path=tmp_path / "registry.sqlite",
    )
    all_job = GaMDAnalysisWorkflow(cfg).submit()
    assert load_result_for_job(all_job).status == JobStatus.FAILED
    selected = GaMDAnalysisWorkflow(
        cfg.model_copy(
            update={"run_directory": tmp_path / "selected", "replica_indices": [0]}
        )
    ).submit()
    result = load_result_for_job(selected)
    assert result.status == JobStatus.COMPLETED
    assert result.extra["selected_replica_indices"] == [0]
    with result.paths["gui_analysis_manifest"].open() as handle:
        row = next(csv.DictReader(handle))
    summary = json.loads(
        (result.paths["gui_analysis_manifest"].parent / row["manifest"]).read_text()
    )
    assert any("1 of 2" in w for w in summary["warnings"])


def test_preview_preserves_support_gaps_and_recorded_confidence_intervals(tmp_path):
    path = tmp_path / "profile.csv"
    path.write_text(
        "x,free_energy_kj_mol,ci_lower_kj_mol,ci_upper_kj_mol,supported\n0,1,0,2,True\n1,,,,False\n2,3,2,4,True\n"
    )
    points, intervals = csv_preview(path, "x", "free_energy_kj_mol", supported=True)
    assert points == [[0.0, 1.0, 0], [2.0, 3.0, 1]] and intervals == [
        [0.0, 2.0],
        [2.0, 4.0],
    ]


def test_retained_gui_upload_provenance_excludes_mutating_registry(tmp_path):
    path = tmp_path / "uploaded.pdb"
    path.write_text("synthetic input")
    registry = tmp_path / "registry.sqlite"
    registry.write_text("not a scientific input")
    cfg = GaMDConfig(protein_pdb_path=path, production_ns=1, registry_path=registry)
    job = Job("job", "gamd")
    retain_gui_inputs(cfg, job)
    assert str(path.resolve()) in job.metadata["input_sha256"]
    assert str(registry.resolve()) not in job.metadata["input_sha256"]


def test_reviewed_gamd_resume_reuses_completed_archive_and_continues_failed_replica(
    tmp_path, monkeypatch
):
    from cadd_md.gamd import GaMDWorkflow, engine
    from caddforge.core.execution_state import read_state
    from caddforge.core.filesystem import file_sha256
    from caddforge.core.job_registry import get_job
    from caddforge.core.job_resume import plan_job_resume, resume_recorded_job
    from test_gamd_execution import install_toy_preparation_and_pilot

    install_toy_preparation_and_pilot(tmp_path, monkeypatch)
    protein = tmp_path / "protein.pdb"
    protein.write_text("synthetic fixture")
    cfg = short_config(coordinate_storage="trajectory").model_copy(
        update={
            "protein_pdb_path": protein,
            "repeats": 2,
            "seed": 42,
            "run_directory": tmp_path / "runs/parent",
            "registry_path": tmp_path / "registry.sqlite",
        }
    )
    real = engine._advance

    def crash(simulation, count, progress):
        if progress.stage == "replica/1/production" and progress.current >= 10:
            raise RuntimeError("synthetic interrupted production")
        return real(simulation, count, progress)

    monkeypatch.setattr(engine, "_advance", crash)
    job = GaMDWorkflow(cfg).submit()
    assert load_result_for_job(job).status == JobStatus.FAILED
    completed = get_job(
        job.metadata["replica_job_ids"][0], registry_path=cfg.registry_path
    )
    previous_attempt = read_state(completed)["attempt_id"]
    trajectory = load_result_for_job(completed).paths["trajectory"]
    digest = file_sha256(trajectory)
    monkeypatch.setattr(engine, "_advance", real)
    plan = plan_job_resume(
        job, registry_path=cfg.registry_path, runs_root=tmp_path / "runs"
    )
    assert plan.eligible, plan.blockers
    assert any(t.action == "continue checkpoint" for t in plan.tasks)
    resumed = resume_recorded_job(
        job,
        registry_path=cfg.registry_path,
        runs_root=tmp_path / "runs",
        idempotency_key="native-gamd-resume-intent",
        expected_fingerprint=plan.fingerprint,
        local_async=False,
    )
    result = load_result_for_job(resumed)
    assert result.status == JobStatus.COMPLETED, result.to_dict()
    assert read_state(completed)["attempt_id"] == previous_attempt
    assert file_sha256(trajectory) == digest
    assert result.metrics["repeats_completed"] == 2

    from cadd_md.gamd.gui import trajectory_draft
    from cadd_md.trajectory_analysis.analysis import analyze_source
    from cadd_md.trajectory_analysis.config import TrajectoryAnalysisConfig

    draft = trajectory_draft(resumed, result)
    analysis = TrajectoryAnalysisConfig(
        **draft,
        fit_selection="all",
        rmsd_selection="all",
        rmsf_selection="all",
        preview_selection="all",
    )
    assert len(analysis.sources) == 2
    assert all(s.sampling_semantics == "biased" for s in analysis.sources)
    for index, source in enumerate(analysis.sources):
        topology = json.loads(source.topology_path.read_text())
        assert len(topology["atoms"]) == 4 and len(topology["bonds"]) == 3
        observed = analyze_source(
            analysis, source, tmp_path / f"structural-analysis-{index}", budget=100000
        )
        assert len(observed["segments"]) == (1 if index == 0 else 2)
        first_time = source.frame_time_segments[0].first_time_ps / 1000
        assert observed["trajectory"]["frames"][0]["time_ns"] == pytest.approx(
            first_time
        )

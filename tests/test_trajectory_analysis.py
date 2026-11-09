"""Analytic streaming fixtures; no external simulation engine or private data."""

import csv
import json

import mdtraj as md
import numpy as np
import pytest

from cadd_md.trajectory_analysis.analysis import (
    _prepare_frame,
    analyze_source,
    state_series,
)
from cadd_md.trajectory_analysis.config import (
    TrajectoryAnalysisConfig,
    TrajectorySource,
)
from cadd_md.trajectory_metadata import topology_record


def source_fixture(
    tmp_path,
    *,
    times=(0, 100, 200, 300),
    periodic=False,
    residue_numbers=(1, 2, 3, 4),
    chain_indices=(0, 0, 0, 0),
):
    topology = md.Topology()
    chains = {index: topology.add_chain() for index in sorted(set(chain_indices))}
    for number, chain_index in zip(residue_numbers, chain_indices):
        residue = topology.add_residue("ALA", chains[chain_index], resSeq=number)
        topology.add_atom("CA", md.element.carbon, residue)
    for i in range(3):
        topology.add_bond(topology.atom(i), topology.atom(i + 1))
    xyz = np.array([[0, 0, 0], [0.2, 0, 0], [0, 0.2, 0], [0, 0, 0.2]], dtype=np.float32)
    coords = np.stack([xyz + [i * 0.05, i * 0.03, 0] for i in range(len(times))])
    traj = md.Trajectory(coords, topology, time=np.array(times))
    if periodic:
        traj.unitcell_vectors = np.tile(np.eye(3) * 2, (len(times), 1, 1))
    top = tmp_path / "topology.json"
    top.write_text(json.dumps(topology_record(topology.to_openmm())))
    trajectory = tmp_path / "source.xtc"
    traj.save_xtc(str(trajectory))
    return TrajectorySource(
        id="replica", topology_path=top, trajectory_path=trajectory
    ), traj


def config(source, **kwargs):
    return TrajectoryAnalysisConfig(
        sources=[source],
        fit_selection="all",
        rmsd_selection="all",
        rmsf_selection="all",
        preview_selection="all",
        **kwargs,
    )


def test_streaming_rigid_transform_metrics_and_exact_preview(tmp_path, monkeypatch):
    source, _ = source_fixture(tmp_path)
    native = md.iterload
    sizes = []

    def streamed(*args, **kwargs):
        sizes.append(kwargs["chunk"])
        return native(*args, **kwargs)

    monkeypatch.setattr(md, "iterload", streamed)
    out = tmp_path / "analysis"
    result = analyze_source(
        config(source, chunk_frames=2, preview_max_frames=2), source, out, budget=100000
    )
    assert sizes == [2, 2]
    assert result["frames"] == 4
    assert [f["source_frame"] for f in result["trajectory"]["frames"]] == [0, 3]
    assert [f["time_ns"] for f in result["trajectory"]["frames"]] == pytest.approx(
        [0, 0.3]
    )
    assert max(abs(p[1]) for p in result["series"][0]["points"]) < 0.02
    assert max(abs(p[1]) for p in result["series"][1]["points"]) < 0.02
    assert len(md.load(str(out / "preview.xtc"), top=str(out / "preview.psf"))) == 2
    assert md.load_topology(str(out / "preview.psf")).n_bonds == 3
    provenance = json.loads((out / "provenance.json").read_text())
    assert provenance["no_equilibration_discard"]
    assert provenance["fit_atom_indices"] == [0, 1, 2, 3]
    assert len(list(csv.DictReader((out / "rmsd.csv").open()))) == 4


def test_restart_segments_are_never_stitched(tmp_path):
    source, _ = source_fixture(tmp_path, times=[100, 200, 100, 200])
    result = analyze_source(config(source), source, tmp_path / "analysis", budget=10000)
    assert [s["frames"] for s in result["segments"]] == [2, 2]
    assert [p[2] for p in result["series"][0]["points"]] == [0, 0, 1, 1]


def test_periodic_reconstruction_requires_connectivity_and_handles_triclinic(tmp_path):
    _, trajectory = source_fixture(tmp_path, periodic=True)
    trajectory.unitcell_vectors = np.tile(
        np.array([[2, 0, 0], [0.3, 2, 0], [0.2, 0.1, 2]]), (4, 1, 1)
    )
    trajectory.xyz[:, 1] += [2, 0, 0]
    _prepare_frame(trajectory, np.arange(4), True)
    assert np.linalg.norm(trajectory.xyz[0, 1] - trajectory.xyz[0, 0]) == pytest.approx(
        0.2, abs=0.001
    )
    bad = md.Topology()
    residue = bad.add_residue("LIG", bad.add_chain())
    for i in range(4):
        bad.add_atom(f"C{i}", md.element.carbon, residue)
    trajectory.topology = bad
    with pytest.raises(ValueError, match="explicit topology bonds"):
        _prepare_frame(trajectory, np.arange(4), True)


@pytest.mark.parametrize("triclinic", [False, True])
def test_reconstruction_uses_cached_declared_bonds_without_private_mdtraj_api(monkeypatch, triclinic):
    topology = md.Topology()
    residue = topology.add_residue("LIG", topology.add_chain())
    for index in range(9):
        topology.add_atom(f"C{index}", md.element.carbon, residue)
    bonds = [(4, 1), (5, 4), (1, 3), (3, 0), (0, 2), (2, 1), (6, 7)]
    for first, second in bonds:
        topology.add_bond(topology.atom(first), topology.atom(second))
    # Deliberately shuffled branches, a cycle, another molecule and an isolated atom.
    xyz = np.array([[0, 0, 0], [.2, .1, 0], [.1, .1, 0], [.2, 0, 0],
                    [.3, .1, 0], [.4, .1, 0], [.6, .2, 0], [.7, .2, 0], [.8, .3, 0]])
    box = np.array([[2, 0, 0], [.3, 2, 0], [.2, .1, 2]]) if triclinic else np.eye(3) * 2
    shifts = np.random.default_rng(12).integers(-3, 4, (9, 3)) @ box
    frame = md.Trajectory((xyz + shifts)[None], topology)
    frame.unitcell_vectors = box[None]

    def forbidden(*args, **kwargs):
        pytest.fail("Periodic reconstruction must not require private MDTraj APIs")

    monkeypatch.setattr(md.Trajectory, "_sort_bonds", forbidden, raising=False)
    plan = {}
    _prepare_frame(frame, np.arange(6), True, plan)
    cached_bonds = plan["sorted_bonds"]
    _prepare_frame(frame, np.arange(6), True, plan)
    assert plan["sorted_bonds"] is cached_bonds
    for first, second in bonds:
        np.testing.assert_allclose(frame.xyz[0, second] - frame.xyz[0, first],
                                   xyz[second] - xyz[first], atol=2e-6, rtol=0)


def test_preview_budget_does_not_change_analysis_stride(tmp_path):
    source, _ = source_fixture(tmp_path)
    result = analyze_source(
        config(source, stride=2), source, tmp_path / "analysis", budget=48
    )
    assert result["frames"] == 2
    assert len(result["trajectory"]["frames"]) == 1
    assert result["trajectory"]["coordinate_bytes"] == 48
    with pytest.raises(ValueError, match="budget"):
        analyze_source(config(source), source, tmp_path / "small", budget=47)


def test_bad_selection_and_reference_are_explicit_errors(tmp_path):
    source, trajectory = source_fixture(tmp_path)
    cfg = config(source)
    cfg.fit_selection = "resname MISSING"
    with pytest.raises(ValueError, match="empty"):
        analyze_source(cfg, source, tmp_path / "analysis", budget=10000)
    reference = tmp_path / "wrong.pdb"
    changed = trajectory[0].atom_slice([0, 1, 2])
    changed.save_pdb(str(reference))
    with pytest.raises(ValueError, match="identical ordered atom"):
        analyze_source(
            config(source, reference_path=reference),
            source,
            tmp_path / "analysis",
            budget=10000,
        )


def test_native_state_units_and_segments(tmp_path):
    path = tmp_path / "native.csv"
    path.write_text(
        '#"Step","Time (ps)","Potential Energy (kJ/mole)","Temperature (K)"\n1,100,-5,300\n2,200,-6,301\n#"Step","Time (ps)","Potential Energy (kJ/mole)","Temperature (K)"\n1,100,-4,302\n'
    )
    out = tmp_path / "out"
    out.mkdir()
    values = state_series(path, out, "r")
    assert values[0]["y_unit"] == "kJ/mole"
    assert [p[2] for p in values[0]["points"]] == [0, 0, 1]
    assert values[1]["points"][0][:2] == [0.1, 300]


def test_independent_job_metadata_and_verified_publication(tmp_path):
    from caddforge.core.execution import load_result_for_job

    from cadd_md.trajectory_analysis import TrajectoryAnalysisWorkflow

    source, _ = source_fixture(tmp_path)
    cfg = config(
        source,
        source_job_ids=["source-job"],
        run_directory=tmp_path / "run",
        registry_path=tmp_path / "registry.sqlite",
    )
    workflow = TrajectoryAnalysisWorkflow(cfg)
    job = workflow.prepare_job()
    assert job.metadata["source_job_ids"] == ["source-job"]
    assert "parent_job_id" not in job.metadata
    result = workflow.run(job)
    assert result.status.value == "COMPLETED"
    assert load_result_for_job(job).paths["analysis_manifest"].is_file()


def test_rmsf_is_aligned_mean_population_variance_and_angstrom(tmp_path):
    source, trajectory = source_fixture(tmp_path, times=[0, 100])
    # Fixed three-atom fit, independently moving fourth atom, 0.1 nm displacement.
    trajectory.xyz[1] = trajectory.xyz[0]
    trajectory.xyz[1, 3, 2] += 0.1
    trajectory.save_xtc(str(source.trajectory_path))
    cfg = config(source)
    cfg.fit_selection = "index 0 to 2"
    cfg.rmsd_selection = "index 3"
    cfg.rmsf_selection = "index 3"
    result = analyze_source(cfg, source, tmp_path / "analysis", budget=10000)
    assert [p[1] for p in result["series"][0]["points"]] == pytest.approx(
        [0, 1], abs=0.02
    )
    assert result["series"][1]["points"][0][1] == pytest.approx(0.5, abs=0.02)
    assert result["series"][1]["points"][0][0] == 4


def test_rmsf_axis_preserves_topology_residue_numbers_and_restart_segments(tmp_path):
    source, _ = source_fixture(
        tmp_path, times=[100, 200, 100, 200], residue_numbers=(41, 42, 49, 57)
    )
    out = tmp_path / "analysis"
    result = analyze_source(config(source), source, out, budget=10000)
    plot = result["series"][1]
    assert plot["x_label"] == "Residue number"
    assert [p[0] for p in plot["points"]] == [41, 42, 49, 57] * 2
    assert [p[2] for p in plot["points"]] == [0] * 4 + [1] * 4
    with (out / "rmsf.csv").open() as handle:
        rows = list(csv.DictReader(handle))
    assert [int(r["residue_number"]) for r in rows] == [41, 42, 49, 57] * 2
    assert [int(r["atom_index"]) for r in rows] == [0, 1, 2, 3] * 2
    assert [float(r["rmsf_angstrom"]) for r in rows] == [p[1] for p in plot["points"]]


def test_rmsf_keeps_chains_with_overlapping_residue_numbers_separate(tmp_path):
    source, _ = source_fixture(
        tmp_path, residue_numbers=(10, 12, 10, 13), chain_indices=(0, 0, 1, 1)
    )
    result = analyze_source(config(source), source, tmp_path / "analysis", budget=10000)
    first, second = result["series"][1:]
    assert [p[0] for p in first["points"]] == [10, 12]
    assert [p[0] for p in second["points"]] == [10, 13]
    assert first["label"].endswith("Chain 1")
    assert second["label"].endswith("Chain 2")
    assert first["group"] == second["group"] == "replica"
    assert first["csv"] == second["csv"] == "replica/rmsf.csv"
    assert len(result["images"]) == 3


def test_residue_axis_does_not_average_multiple_selected_atoms_in_one_residue():
    from cadd_md.trajectory_analysis.rmsf import ResidueLocation, residue_rmsf_series

    series = {
        "label": "RMSF",
        "x_label": "Atom index",
        "group": "replica",
        "points": [[7, 0.2, 0], [8, 0.5, 0], [7, 0.1, 1]],
        "csv": "rmsf.csv",
    }
    plots = residue_rmsf_series(
        series, {7: ResidueLocation(42, 0), 8: ResidueLocation(42, 0)}
    )
    assert plots[0]["points"] == [[42, 0.2, 0], [42, 0.5, 0], [42, 0.1, 1]]
    assert series["points"][0][0] == 7


def legacy_rmsf_fixture(tmp_path):
    from types import SimpleNamespace

    root = tmp_path / "job"
    directory = root / "results/analysis"
    source = directory / "replica"
    source.mkdir(parents=True)
    manifest = directory / "analysis-manifest.json"
    manifest.write_text(
        json.dumps(
            {
                "version": 1,
                "series": [
                    {
                        "label": "replica · RMSF",
                        "group": "replica",
                        "x_label": "Atom index",
                        "x_unit": "",
                        "y_label": "RMSF",
                        "y_unit": "Å",
                        "csv": "replica/rmsf.csv",
                        "points": [[0, 0.2, 0], [1, 0.5, 0], [0, 0.1, 1]],
                    }
                ],
            }
        )
    )
    provenance = source / "provenance.json"
    provenance.write_text(
        json.dumps(
            {
                "preview_atom_mapping": [
                    {
                        "source_index": 0,
                        "source_residue_number": 42,
                        "source_chain_index": 0,
                    },
                    {
                        "source_index": 1,
                        "source_residue_number": 42,
                        "source_chain_index": 1,
                    },
                ]
            }
        )
    )
    return (
        SimpleNamespace(run_directory=root),
        SimpleNamespace(paths={"analysis_manifest": manifest}),
        provenance,
    )


def test_legacy_rmsf_uses_committed_residue_mapping_without_rewriting_results(tmp_path):
    from cadd_md.trajectory_analysis.gui import analysis_view

    job, result, provenance = legacy_rmsf_fixture(tmp_path)
    before = {
        path: path.read_bytes()
        for path in [provenance, result.paths["analysis_manifest"]]
    }
    page = analysis_view(job, result)
    assert len(page["series"]) == 2
    assert page["series"][0]["points"] == [[42, 0.2, 0], [42, 0.1, 1]]
    assert page["series"][1]["points"] == [[42, 0.5, 0]]
    assert all(s["x_label"] == "Residue number" for s in page["series"])
    assert len(page["warnings"]) == 1
    assert all(path.read_bytes() == content for path, content in before.items())


@pytest.mark.parametrize("mapping", ["missing", "incomplete", "outside", "oversized"])
def test_legacy_rmsf_without_safe_complete_mapping_retains_honest_atom_axis(
    tmp_path, mapping
):
    from cadd_md.trajectory_analysis.gui import analysis_view

    job, result, provenance = legacy_rmsf_fixture(tmp_path)
    if mapping == "missing":
        provenance.unlink()
    elif mapping == "incomplete":
        data = json.loads(provenance.read_text())
        data["preview_atom_mapping"].pop()
        provenance.write_text(json.dumps(data))
    elif mapping == "outside":
        other = tmp_path / "other-job.json"
        provenance.rename(other)
        provenance.symlink_to(other)
    else:
        with provenance.open("w") as handle:
            handle.truncate(8 * 1024 * 1024 + 1)
    page = analysis_view(job, result)
    assert len(page["series"]) == 1
    assert page["series"][0]["x_label"] == "Atom index"
    assert page["series"][0]["points"][0][0] == 0
    assert "Rerun trajectory analysis" in page["warnings"][0]


def test_real_cli_example_contract(tmp_path, monkeypatch):
    from caddforge.cli.main import app
    from caddforge.plugins import get_tool
    from typer.testing import CliRunner

    from cadd_md.tool import PlainMDTool

    monkeypatch.setenv(
        "CADD_FORGE_DEV_PLUGINS",
        "cadd_md.tool:PlainMDTool,cadd_md.tool:TrajectoryAnalysisTool",
    )
    assert not next(
        p for p in PlainMDTool.input_ports if p.name == "molecules"
    ).required
    assert get_tool("md", "trajectory-analysis").config_cls is TrajectoryAnalysisConfig
    response = CliRunner().invoke(app, ["show-config", "md", "trajectory-analysis"])
    assert response.exit_code == 0, response.output
    assert "trajectory_path:" in response.output and "topology_path:" in response.output
    import yaml

    template = yaml.safe_load(response.output)
    assert set(template["sources"][0]) == set(TrajectorySource.model_fields)
    generated, _ = source_fixture(tmp_path)
    template["sources"][0]["topology_path"] = str(generated.topology_path)
    template["sources"][0]["trajectory_path"] = str(generated.trajectory_path)
    TrajectoryAnalysisConfig.model_validate(template)


def test_stride_cannot_hide_restart_and_declared_monotonic_boundaries(tmp_path):
    source, trajectory = source_fixture(tmp_path, times=[0, 100, 50, 200])
    result = analyze_source(
        config(source, stride=3), source, tmp_path / "strided", budget=10000
    )
    assert [s["frames"] for s in result["segments"]] == [1, 1]
    trajectory.time = np.array([0, 100, 200, 300])
    trajectory.save_xtc(str(source.trajectory_path))
    source.segment_start_frames = [0, 2]
    result = analyze_source(config(source), source, tmp_path / "declared", budget=10000)
    assert [s["frames"] for s in result["segments"]] == [2, 2]


def test_explicit_engine_times_correct_native_append_offsets_without_editing_source(
    tmp_path,
):
    from caddforge.core.filesystem import file_sha256

    from cadd_md.trajectory_analysis.config import FrameTimeSegment

    source, _ = source_fixture(tmp_path, times=[10, 20, 50, 60])
    before = file_sha256(source.trajectory_path)
    source.frame_time_segments = [
        FrameTimeSegment(first_frame=0, stop_frame=2, first_time_ps=10, interval_ps=10),
        FrameTimeSegment(first_frame=2, stop_frame=4, first_time_ps=30, interval_ps=10),
    ]
    result = analyze_source(config(source), source, tmp_path / "timed", budget=10000)
    assert [p[0] for p in result["series"][0]["points"]] == pytest.approx(
        [0.01, 0.02, 0.03, 0.04]
    )
    assert [p[2] for p in result["series"][0]["points"]] == [0, 0, 1, 1]
    assert file_sha256(source.trajectory_path) == before


def test_failed_analysis_has_its_own_committed_failure_and_preserves_source(tmp_path):
    from caddforge.core.execution import load_result_for_job
    from caddforge.core.filesystem import file_sha256

    from cadd_md.trajectory_analysis import TrajectoryAnalysisWorkflow

    source, _ = source_fixture(tmp_path)
    before = file_sha256(source.trajectory_path)
    cfg = config(
        source,
        source_job_ids=["independent-source"],
        run_directory=tmp_path / "failure",
        registry_path=tmp_path / "registry.sqlite",
    )
    cfg.fit_selection = "resname MISSING"
    workflow = TrajectoryAnalysisWorkflow(cfg)
    job = workflow.prepare_job()
    with pytest.raises(ValueError, match="empty"):
        workflow.run(job)
    result = load_result_for_job(job)
    assert result.status.value == "FAILED"
    assert job.metadata["source_job_ids"] == ["independent-source"]
    assert "parent_job_id" not in job.metadata
    assert file_sha256(source.trajectory_path) == before


def test_gui_registration():
    pytest.importorskip("fastapi")
    from cadd_md.gui_extension import MDGuiExtension

    assert {"md/plain-md", "md/trajectory-analysis"}.issubset(
        {s.tool_id for s in MDGuiExtension.tools}
    )


def test_replicas_share_preview_budget_and_keep_independent_plot_groups(tmp_path):
    from cadd_md.trajectory_analysis import TrajectoryAnalysisWorkflow

    source, _ = source_fixture(tmp_path)
    second = source.model_copy(update={"id": "replica_2"})
    cfg = config(
        source,
        preview_max_frames=4,
        run_directory=tmp_path / "multi",
        registry_path=tmp_path / "registry.sqlite",
    )
    cfg.sources = [source, second]
    workflow = TrajectoryAnalysisWorkflow(cfg)
    result = workflow.run(workflow.prepare_job())
    manifest = json.loads(result.paths["analysis_manifest"].read_text())
    assert [len(preview["frames"]) for preview in manifest["trajectories"]] == [2, 2]
    assert {series["group"] for series in manifest["series"]} == {
        "replica",
        "replica_2",
    }
    assert [source["frames"] for source in manifest["sources"]] == [4, 4]

    # Exercise the real committed-artifact adapter when the optional host is installed.
    from importlib.util import find_spec

    if find_spec("caddforge_gui") and find_spec("fastapi"):
        from types import SimpleNamespace

        from caddforge.gui import GuiToolSpec
        from caddforge_gui.analysis import AnalysisStore

        from cadd_md.trajectory_analysis.gui import analysis_view

        host = SimpleNamespace(
            config=SimpleNamespace(registry_path=cfg.registry_path),
            tools={
                "md/trajectory-analysis": (
                    GuiToolSpec(
                        "md/trajectory-analysis",
                        "Analysis",
                        "Example",
                        analysis_adapter=analysis_view,
                    ),
                    None,
                )
            },
        )
        page = AnalysisStore(host).page(result.job_id)
        assert len(page["trajectories"]) == 2
        assert len(page["series"]) == 4
        assert page["series"][1]["x_label"] == "Residue number"
        assert page["series"][0]["csv"].startswith(
            f"/api/v1/jobs/{result.job_id}/artifacts/"
        )

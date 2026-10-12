from __future__ import annotations

from pathlib import Path

from caddforge.core.job import JobStatus

from cadd_md.extract_frames.workflow import ExtractFramesConfig, ExtractFramesWorkflow
from cadd_md.tool import ExtractFramesTool
from cadd_md.trajectory_common import FrameSlice


def _write(path: Path, text: str = "x") -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return path


def test_tool_metadata_points_to_extract_frames_classes(tmp_path: Path) -> None:
    topology = _write(tmp_path / "system.pdb")
    trajectory = _write(tmp_path / "traj.xtc")
    cfg = ExtractFramesConfig(topology_path=topology, trajectory_path=trajectory, frame_index=0)

    assert ExtractFramesTool.section == "md"
    assert ExtractFramesTool.name == "extract-frames"
    assert ExtractFramesTool.config_cls is ExtractFramesConfig
    assert ExtractFramesTool.workflow_cls is ExtractFramesWorkflow
    assert cfg.frame_index == 0
    assert cfg.last_ns is None
    assert cfg.extract_selection == "all"


def test_config_requires_exactly_one_frame_selector(tmp_path: Path) -> None:
    topology = _write(tmp_path / "system.pdb")
    trajectory = _write(tmp_path / "traj.xtc")

    try:
        ExtractFramesConfig(topology_path=topology, trajectory_path=trajectory)
    except Exception as exc:
        assert "Configure exactly one" in str(exc)
    else:
        raise AssertionError("Expected missing frame selector to fail")

    try:
        ExtractFramesConfig(topology_path=topology, trajectory_path=trajectory, frame_index=0, last_ns=1.0)
    except Exception as exc:
        assert "Configure exactly one" in str(exc)
    else:
        raise AssertionError("Expected multiple frame selectors to fail")


def test_config_requires_ligand_resname_for_template(tmp_path: Path) -> None:
    topology = _write(tmp_path / "system.pdb")
    trajectory = _write(tmp_path / "traj.xtc")
    template = _write(tmp_path / "ligand.sdf")

    try:
        ExtractFramesConfig(
            topology_path=topology,
            trajectory_path=trajectory,
            ligand_template_sdf=template,
            frame_slice=FrameSlice(start=0, stop=1),
        )
    except Exception as exc:
        assert "ligand_resname is required" in str(exc)
    else:
        raise AssertionError("Expected ligand template without residue name to fail")


def test_config_normalizes_relative_paths(tmp_path: Path, monkeypatch) -> None:
    cwd = tmp_path / "submit"
    topology = _write(cwd / "system.pdb")
    trajectory = _write(cwd / "traj.xtc")
    monkeypatch.chdir(cwd)

    cfg = ExtractFramesConfig(topology_path=Path("system.pdb"), trajectory_path=Path("traj.xtc"), frame_index=0)

    assert cfg.topology_path == topology.resolve()
    assert cfg.trajectory_path == trajectory.resolve()


def test_output_name_defaults_and_validation(tmp_path: Path) -> None:
    topology = _write(tmp_path / "system.pdb")
    trajectory = _write(tmp_path / "production.dcd")
    cfg = ExtractFramesConfig(topology_path=topology, trajectory_path=trajectory, frame_index=0)
    wf = ExtractFramesWorkflow(cfg)

    assert wf._output_trajectory_filename() == "production-frames.dcd"
    assert wf._output_structure_filename() == "production-frames_first_complex.pdb"

    try:
        ExtractFramesConfig(
            topology_path=topology,
            trajectory_path=trajectory,
            frame_index=0,
            output_trajectory_filename="nested/out.xtc",
        )
    except Exception as exc:
        assert "output_trajectory_filename must be a filename" in str(exc)
    else:
        raise AssertionError("Expected path-like output filename to fail")


def test_config_rejects_empty_extract_selection(tmp_path: Path) -> None:
    topology = _write(tmp_path / "system.pdb")
    trajectory = _write(tmp_path / "production.dcd")

    try:
        ExtractFramesConfig(topology_path=topology, trajectory_path=trajectory, frame_index=0, extract_selection=" ")
    except Exception as exc:
        assert "extract_selection must not be empty" in str(exc)
    else:
        raise AssertionError("Expected empty extract_selection to fail")


def test_run_local_mode_writes_results(tmp_path: Path, monkeypatch) -> None:
    topology = _write(tmp_path / "system.pdb")
    trajectory = _write(tmp_path / "traj.xtc")
    run_dir = tmp_path / "runs" / "extract"
    cfg = ExtractFramesConfig(
        topology_path=topology,
        trajectory_path=trajectory,
        frame_index=0,
        run_directory=run_dir,
        registry_path=tmp_path / "registry.sqlite",
    )
    wf = ExtractFramesWorkflow(cfg)

    def fake_process(output_dir: Path) -> dict:
        output_structure = _write(output_dir / "first.pdb")
        manifest = _write(output_dir / "frame_manifest.json", "{}")
        return {
            "frames_extracted": 1,
            "atoms_extracted": 10,
            "extract_selection": "all",
            "original_frame_indices": [7],
            "original_times_ps": [7000.0],
            "output_structure": output_structure,
            "manifest": manifest,
        }

    monkeypatch.setattr(wf, "_process_frames", fake_process)
    job = wf.prepare_job()
    result = wf.run(job)

    assert result.status == JobStatus.COMPLETED
    assert result.metrics["frames_extracted"] == 1
    assert "output_trajectory" not in result.paths
    assert not (run_dir / "results" / "output" / "frames.xtc").exists()
    assert not (run_dir / "output").exists()


def test_run_slurm_mode_copies_back_results_and_cleans_scratch(tmp_path: Path, monkeypatch) -> None:
    topology = _write(tmp_path / "system.pdb")
    trajectory = _write(tmp_path / "traj.xtc")
    run_dir = tmp_path / "runs" / "extract_slurm"
    scratch = tmp_path / "scratch"
    cfg = ExtractFramesConfig(
        topology_path=topology,
        trajectory_path=trajectory,
        frame_index=0,
        run_directory=run_dir,
        registry_path=tmp_path / "registry.sqlite",
        backend="slurm",
    )
    wf = ExtractFramesWorkflow(cfg)
    monkeypatch.setenv("SLURM_JOB_ID", "123")
    monkeypatch.setattr(wf, "_resolve_work_root", lambda _run_dir: scratch)

    def fake_process(output_dir: Path) -> dict:
        output_trajectory = _write(output_dir / "frames.xtc")
        output_structure = _write(output_dir / "first.pdb")
        manifest = _write(output_dir / "frame_manifest.json", "{}")
        return {
            "frames_extracted": 2,
            "atoms_extracted": 10,
            "extract_selection": "all",
            "original_frame_indices": [1, 2],
            "original_times_ps": [1000.0, 2000.0],
            "output_trajectory": output_trajectory,
            "output_structure": output_structure,
            "manifest": manifest,
        }

    monkeypatch.setattr(wf, "_process_frames", fake_process)
    job = wf.prepare_job()
    result = wf.run(job)

    assert result.status == JobStatus.COMPLETED
    assert (run_dir / "results" / "output" / "frames.xtc").exists()
    assert not scratch.exists()

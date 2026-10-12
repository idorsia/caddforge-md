from __future__ import annotations

from pathlib import Path

from caddforge.core.job import JobStatus

from cadd_md.cluster_representative.workflow import ClusterRepresentativeConfig, ClusterRepresentativeWorkflow
from cadd_md.tool import ClusterRepresentativeTool
from cadd_md.trajectory_common import FrameSlice


def _write(path: Path, text: str = "x") -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return path


def test_tool_metadata_points_to_cluster_representative_classes(tmp_path: Path) -> None:
    topology = _write(tmp_path / "system.pdb")
    trajectory = _write(tmp_path / "traj.xtc")
    cfg = ClusterRepresentativeConfig(topology_path=topology, trajectory_path=trajectory, last_ns=5.0)

    assert ClusterRepresentativeTool.section == "md"
    assert ClusterRepresentativeTool.name == "cluster-representative"
    assert ClusterRepresentativeTool.config_cls is ClusterRepresentativeConfig
    assert ClusterRepresentativeTool.workflow_cls is ClusterRepresentativeWorkflow
    assert cfg.distance_threshold_nm == 0.2
    assert cfg.extract_selection == "all"


def test_config_requires_exactly_one_cluster_selector(tmp_path: Path) -> None:
    topology = _write(tmp_path / "system.pdb")
    trajectory = _write(tmp_path / "traj.xtc")

    try:
        ClusterRepresentativeConfig(topology_path=topology, trajectory_path=trajectory)
    except Exception as exc:
        assert "Configure exactly one" in str(exc)
    else:
        raise AssertionError("Expected missing selector to fail")

    try:
        ClusterRepresentativeConfig(
            topology_path=topology,
            trajectory_path=trajectory,
            last_ns=1.0,
            frame_slice=FrameSlice(start=0, stop=10),
        )
    except Exception as exc:
        assert "Configure exactly one" in str(exc)
    else:
        raise AssertionError("Expected multiple selectors to fail")


def test_config_requires_ligand_resname_for_template(tmp_path: Path) -> None:
    topology = _write(tmp_path / "system.pdb")
    trajectory = _write(tmp_path / "traj.xtc")
    template = _write(tmp_path / "ligand.sdf")

    try:
        ClusterRepresentativeConfig(
            topology_path=topology,
            trajectory_path=trajectory,
            ligand_template_sdf=template,
            last_ns=1.0,
        )
    except Exception as exc:
        assert "ligand_resname is required" in str(exc)
    else:
        raise AssertionError("Expected ligand template without residue name to fail")


def test_cluster_selection_defaults_to_ligand_heavy_atoms(tmp_path: Path) -> None:
    topology = _write(tmp_path / "system.pdb")
    trajectory = _write(tmp_path / "traj.xtc")
    cfg = ClusterRepresentativeConfig(
        topology_path=topology,
        trajectory_path=trajectory,
        ligand_resname="UNK",
        frame_slice=FrameSlice(start=0, stop=10),
    )

    assert ClusterRepresentativeWorkflow(cfg)._cluster_selection() == "resname UNK and not element H"


def test_output_name_validation(tmp_path: Path) -> None:
    topology = _write(tmp_path / "system.pdb")
    trajectory = _write(tmp_path / "traj.xtc")

    try:
        ClusterRepresentativeConfig(
            topology_path=topology,
            trajectory_path=trajectory,
            last_ns=1.0,
            output_complex_filename="nested/representative.pdb",
        )
    except Exception as exc:
        assert "output_complex_filename must be a filename" in str(exc)
    else:
        raise AssertionError("Expected path-like output filename to fail")


def test_config_rejects_empty_extract_selection(tmp_path: Path) -> None:
    topology = _write(tmp_path / "system.pdb")
    trajectory = _write(tmp_path / "traj.xtc")

    try:
        ClusterRepresentativeConfig(
            topology_path=topology,
            trajectory_path=trajectory,
            last_ns=1.0,
            extract_selection=" ",
        )
    except Exception as exc:
        assert "extract_selection must not be empty" in str(exc)
    else:
        raise AssertionError("Expected empty extract_selection to fail")


def test_run_local_mode_writes_results(tmp_path: Path, monkeypatch) -> None:
    topology = _write(tmp_path / "system.pdb")
    trajectory = _write(tmp_path / "traj.xtc")
    run_dir = tmp_path / "runs" / "cluster"
    cfg = ClusterRepresentativeConfig(
        topology_path=topology,
        trajectory_path=trajectory,
        last_ns=1.0,
        run_directory=run_dir,
        registry_path=tmp_path / "registry.sqlite",
    )
    wf = ClusterRepresentativeWorkflow(cfg)

    def fake_process(output_dir: Path) -> dict:
        complex_structure = _write(output_dir / "representative.pdb")
        clustering_summary = _write(output_dir / "clustering_summary.json", "{}")
        return {
            "frames_clustered": 3,
            "atoms_extracted": 42,
            "cluster_selection": "protein and backbone",
            "extract_selection": "all",
            "cluster_labels": [0, 0, 1],
            "cluster_sizes": {"0": 2, "1": 1},
            "n_clusters": 2,
            "largest_cluster_label": 0,
            "largest_cluster_size": 2,
            "largest_cluster_fraction": 2 / 3,
            "representative_sliced_index": 1,
            "representative_original_frame_index": 11,
            "representative_time_ps": 11000.0,
            "representative_time_ns": 11.0,
            "complex_structure": complex_structure,
            "clustering_summary": clustering_summary,
        }

    monkeypatch.setattr(wf, "_process_clustering", fake_process)
    job = wf.prepare_job()
    result = wf.run(job)

    assert result.status == JobStatus.COMPLETED
    assert result.metrics["n_clusters"] == 2
    assert (run_dir / "results" / "output" / "representative.pdb").exists()
    assert not (run_dir / "output").exists()


def test_run_slurm_mode_copies_back_results_and_cleans_scratch(tmp_path: Path, monkeypatch) -> None:
    topology = _write(tmp_path / "system.pdb")
    trajectory = _write(tmp_path / "traj.xtc")
    run_dir = tmp_path / "runs" / "cluster_slurm"
    scratch = tmp_path / "scratch"
    cfg = ClusterRepresentativeConfig(
        topology_path=topology,
        trajectory_path=trajectory,
        last_ns=1.0,
        run_directory=run_dir,
        registry_path=tmp_path / "registry.sqlite",
        backend="slurm",
    )
    wf = ClusterRepresentativeWorkflow(cfg)
    monkeypatch.setenv("SLURM_JOB_ID", "123")
    monkeypatch.setattr(wf, "_resolve_work_root", lambda _run_dir: scratch)

    def fake_process(output_dir: Path) -> dict:
        complex_structure = _write(output_dir / "representative.pdb")
        clustering_summary = _write(output_dir / "clustering_summary.json", "{}")
        return {
            "frames_clustered": 1,
            "atoms_extracted": 42,
            "cluster_selection": "protein and backbone",
            "extract_selection": "all",
            "cluster_labels": [0],
            "cluster_sizes": {"0": 1},
            "n_clusters": 1,
            "largest_cluster_label": 0,
            "largest_cluster_size": 1,
            "largest_cluster_fraction": 1.0,
            "representative_sliced_index": 0,
            "representative_original_frame_index": 5,
            "representative_time_ps": 5000.0,
            "representative_time_ns": 5.0,
            "complex_structure": complex_structure,
            "clustering_summary": clustering_summary,
        }

    monkeypatch.setattr(wf, "_process_clustering", fake_process)
    job = wf.prepare_job()
    result = wf.run(job)

    assert result.status == JobStatus.COMPLETED
    assert (run_dir / "results" / "output" / "representative.pdb").exists()
    assert not scratch.exists()

"""Analytic ligand displacements in OpenMM atom order, saved as XTC."""

import csv
import json

import mdtraj as md
import numpy as np
import pytest

from cadd_md.pose_stability import PoseAnalysisConfig, PoseAnalysisWorkflow
from cadd_md.trajectory_analysis.config import TrajectorySource
from cadd_md.trajectory_metadata import topology_record


def make_source(
    tmp_path, shifts, name="replica", swap=False, times=None, periodic=False
):
    top = md.Topology()
    chain = top.add_chain()
    for _ in range(3):
        top.add_atom("CA", md.element.carbon, top.add_residue("ALA", chain))
    top.add_atom("N", md.element.nitrogen, top.residue(2))
    top.add_atom("H", md.element.hydrogen, top.residue(2))
    lig = top.add_residue("LIG", top.add_chain())
    for label, element in zip(["O1", "C", "O2", "H"], ["O", "C", "O", "H"]):
        top.add_atom(label, md.element.get_by_symbol(element), lig)
    for i, j in [(0, 1), (1, 2), (2, 3), (3, 4), (5, 6), (6, 7), (6, 8)]:
        top.add_bond(top.atom(i), top.atom(j))
    coords = np.array(
        [
            [0, 2, 0],
            [0, 0, 2],
            [0, 1, 1],
            [0, 0, 0],
            [1, 0, 0],
            [3, 0, 0],
            [4, 0, 0],
            [5, 0, 0],
            [4, 1, 0],
        ],
        float,
    )
    xyz = np.tile(coords, (len(shifts), 1, 1))
    xyz[:, 5:, 0] += np.array(shifts)[:, None]
    if swap:
        xyz[1:, [5, 7]] = xyz[1:, [7, 5]]
    xyz += np.arange(len(shifts))[:, None, None] * 0.4
    trajectory = md.Trajectory(
        xyz / 10,
        top,
        time=np.arange(len(shifts)) * 1000 if times is None else np.array(times),
    )
    if periodic:
        trajectory.unitcell_vectors = np.tile(np.eye(3) * 3, (len(shifts), 1, 1))
        trajectory.xyz[1:, 5:, 0] += 3
    path = tmp_path / f"{name}.xtc"
    trajectory.save_xtc(str(path))
    topology = tmp_path / f"{name}.json"
    topology.write_text(json.dumps(topology_record(top.to_openmm())))
    return TrajectorySource(id=name, topology_path=topology, trajectory_path=path)


def analyze(tmp_path, sources, **kwargs):
    cfg = PoseAnalysisConfig(
        sources=sources,
        run_directory=tmp_path / "run",
        registry_path=tmp_path / "registry.sqlite",
        chunk_frames=2,
        **kwargs,
    )
    workflow = PoseAnalysisWorkflow(cfg)
    result = workflow.run(workflow.prepare_job())
    summary = json.loads(result.paths["pose_summary"].read_text())
    assert len(list(csv.DictReader(result.paths["pose_table"].open()))) == len(
        summary["segments"]
    )
    return summary


def test_translation_and_replica_agreement(tmp_path):
    a = make_source(tmp_path, [0, 0, 0, 0, 0], periodic=True)
    b = make_source(tmp_path, [0, 0, 3, 4, 5], "moving")
    summary = analyze(tmp_path, [a, b], compare_replicas=True)
    fixed, moving = summary["segments"]
    assert fixed["decision"] == "keep"
    assert fixed["contact_retention"] == fixed["fingerprint_similarity"] == 1
    assert fixed["hbond_occupancy"] == [{"donor": 3, "acceptor": 5, "fraction": 1}]
    assert moving["decision"] == "reject"
    assert moving["window_frames"] == 3
    assert moving["short_run"] and not moving["protein_slope_enforced"]
    for key in ("ligand_rmsd", "com_displacement", "site_rmsd"):
        assert moving[key] == pytest.approx(4, abs=0.01)
    assert moving["internal_rmsd"] < 0.01
    assert moving["ligand_slope"] == pytest.approx(1, abs=0.01)
    assert moving["ligand_rmsd_std"] == pytest.approx(np.std([3, 4, 5]), abs=0.01)
    assert moving["hbond_retention"] == moving["contact_retention"] == 0
    assert summary["metrics"]["replica_pair_agreement"] == 0


def test_symmetry_and_restart_boundaries(tmp_path):
    source = make_source(
        tmp_path, [0] * 6, swap=True, times=[0, 1000, 2000, 0, 1000, 2000]
    )
    first, second = analyze(tmp_path, [source], symmetry_permutations=[[2, 1, 0]])[
        "segments"
    ]
    assert first["ligand_rmsd"] > 1.5
    assert first["symmetry_rmsd"] < 0.01
    assert second["ligand_rmsd"] < 0.01


def test_short_prefix_review(tmp_path):
    source = make_source(tmp_path, [0, 1, 3, 4, 5])
    row = analyze(tmp_path, [source], stop_frame=2)["segments"][0]
    assert row["decision"] == "review"
    assert row["qc_flags"] == "insufficient_frames"


def test_biased_and_ambiguous_inputs(tmp_path):
    source = make_source(tmp_path, [0] * 3)
    with pytest.raises(ValueError, match="unbiased"):
        PoseAnalysisConfig(
            sources=[source.model_copy(update={"sampling_semantics": "biased"})]
        )
    with pytest.raises(ValueError, match="complete"):
        analyze(tmp_path, [source], ligand_selection="name O1")


def test_physical_duration_and_late_frames(tmp_path):
    source = make_source(tmp_path, [0, 1, 1, 9, 9], times=[200, 750, 1200, 1300, 3000])
    row = analyze(tmp_path, [source], duration_ns=1)["segments"][0]
    assert row["elapsed_ns"] == 1
    assert row["window_frames"] == 2
    assert row["ligand_rmsd"] == pytest.approx(1, abs=0.01)
    assert row["decision"] == "keep"


def test_long_protein_drift_requires_review(tmp_path):
    source = make_source(
        tmp_path, [0] * 6, times=[0, 80000, 85000, 90000, 95000, 100000]
    )
    from cadd_md.trajectory_metadata import load_topology

    trajectory = md.load(
        str(source.trajectory_path), top=load_topology(source.topology_path)
    )
    trajectory.xyz[:, 0, 1] += np.linspace(0, 0.6, 6)
    trajectory.save_xtc(str(source.trajectory_path))
    row = analyze(tmp_path, [source])["segments"][0]
    assert row["qc_frames"] == 5
    assert row["protein_slope_enforced"]
    assert "protein_drift" in row["qc_flags"]
    assert row["decision"] == "review"


def test_gui_pose_action():
    pytest.importorskip("fastapi")
    from cadd_md.gui_extension import MDGuiExtension

    tools = {s.tool_id: s for s in MDGuiExtension.tools}
    assert "md/pose-stability" in tools
    assert "md/pose-stability-analysis" in tools
    assert "md/pose-stability-analysis" in {
        a.target_tool_id for a in tools["md/plain-md"].result_actions
    }


def test_incomplete_dcd_time_mapping(tmp_path):
    from cadd_md.trajectory_metadata import load_topology

    source = make_source(tmp_path, [0] * 5)
    path = tmp_path / "test.dcd"
    md.load(
        str(source.trajectory_path), top=load_topology(source.topology_path)
    ).save_dcd(str(path))
    dcd = TrajectorySource(
        topology_path=source.topology_path,
        trajectory_path=path,
        trajectory_format="dcd",
        frame_time_segments=[
            {"first_frame": 0, "stop_frame": 3, "first_time_ps": 0, "interval_ps": 10}
        ],
    )
    with pytest.raises(ValueError, match="cover all frames"):
        analyze(tmp_path, [dcd])

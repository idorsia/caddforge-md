"""Native exchange formats preserve samples, boxes, clocks and atomic publication."""

import numpy as np
import pytest

from cadd_md.gamd.trajectory import trajectory_writer


@pytest.fixture
def exchange_samples():
    from openmm import Vec3, app, unit

    topology = app.Topology()
    residue = topology.addResidue("UNK", topology.addChain())
    for i in range(12):
        topology.addAtom(f"C{i}", app.element.carbon, residue)
    box = tuple(Vec3(*v) for v in np.diag([4.1, 4.2, 4.3])) * unit.nanometer
    topology.setPeriodicBoxVectors(box)
    # More than nine atoms exercises XTC's reduced-precision compression path.
    xyz = np.random.default_rng(42).uniform(0.5, 3.5, size=(3, 12, 3))
    return topology, box, xyz


@pytest.mark.parametrize("trajectory_format", ["xtc", "dcd"])
def test_exchange_round_trip_coordinates_box_and_nondefault_clock(
    tmp_path, exchange_samples, trajectory_format,
):
    from openmm import app, unit
    import MDAnalysis as mda
    import mdtraj as md

    topology, box, xyz = exchange_samples
    pdb, path = tmp_path / "topology.pdb", tmp_path / f"trajectory.{trajectory_format}"
    with pdb.open("w") as handle:
        app.PDBFile.writeFile(topology, xyz[0] * unit.nanometer, handle)
    with trajectory_writer(path, topology, 2.0, 123000, 2500) as writer:
        for frame in xyz:
            writer.writeModel(frame * unit.nanometer, periodicBoxVectors=box)
        assert not path.exists()

    loaded = md.load(str(path), top=str(pdb))
    assert loaded.n_frames == 3
    tolerance = 0.00051 if trajectory_format == "xtc" else 1e-6
    assert loaded.xyz == pytest.approx(xyz, abs=tolerance)
    assert loaded.unitcell_lengths == pytest.approx(np.tile([4.1, 4.2, 4.3], (3, 1)))
    expected_times = [246.0, 251.0, 256.0]
    with mda.Universe(str(pdb), str(path)).trajectory as reader:
        assert [float(ts.time) for ts in reader] == pytest.approx(expected_times)
    if trajectory_format == "xtc":
        assert loaded.time == pytest.approx(expected_times)
        with md.formats.XTCTrajectoryFile(str(path)) as reader:
            _, times, steps, _ = reader.read()
        assert times == pytest.approx(expected_times)
        assert steps.tolist() == [123000, 125500, 128000]
    assert not list(tmp_path.glob("*.pending"))


@pytest.mark.parametrize("trajectory_format", ["xtc", "dcd"])
def test_failed_export_preserves_previous_closed_trajectory(
    tmp_path, exchange_samples, trajectory_format,
):
    from openmm import unit

    topology, box, xyz = exchange_samples
    path = tmp_path / f"trajectory.{trajectory_format}"
    path.write_bytes(b"previous closed export")
    with pytest.raises(RuntimeError, match="interrupted"):
        with trajectory_writer(path, topology, 2, 2500, 2500) as writer:
            writer.writeModel(xyz[0] * unit.nanometer, periodicBoxVectors=box)
            raise RuntimeError("interrupted")
    assert path.read_bytes() == b"previous closed export"
    assert not list(tmp_path.glob("*.pending"))

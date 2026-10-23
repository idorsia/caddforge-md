"""Synthetic periodic geometry and native State preservation regressions."""

from __future__ import annotations

import numpy as np
import pytest

from cadd_md.periodic_geometry import PeriodicAssembly


def test_separate_molecular_images_have_the_same_assembly_view():
    positions = np.array(
        [[1.0, 1.0, 1.0], [1.2, 1.0, 1.0], [1.4, 1.0, 1.0], [1.6, 1.0, 1.0]]
    )
    box = np.full(3, 4.0)
    assembly = PeriodicAssembly(4, list(range(4)), [(0, 1), (2, 3)])
    expected = assembly.coordinates(positions, box)
    for first, second in [((0, 0, 0), (1, 0, 0)), ((-3, 2, 1), (2, -4, 3))]:
        imaged = positions + np.repeat(np.array([first, second]), 2, axis=0) * box
        before = imaged.copy()
        assert assembly.coordinates(imaged, box) == pytest.approx(expected, abs=1e-12)
        assert assembly.image_contact(imaged, box, 1.2) is None
        np.testing.assert_array_equal(imaged, before)


def test_bonds_reconstruct_split_molecules_including_unselected_connectors():
    positions = np.array(
        [[3.7, 1.0, 1.0], [3.9, 1.0, 1.0], [4.1, 1.0, 1.0], [4.3, 1.0, 1.0]]
    )
    assembly = PeriodicAssembly(4, [0, 3], [(0, 1), (1, 2), (2, 3)])
    imaged = positions.copy()
    imaged[1] += [8, -4, 0]
    imaged[2] -= [4, 0, 0]
    box = np.full(3, 4.0)
    np.testing.assert_allclose(
        np.diff(assembly.coordinates(imaged, box), axis=0), [[0.6, 0, 0]], atol=1e-12
    )
    assert assembly.image_contact(imaged, box, 1.2) is None


def test_long_bonded_protein_still_contacts_its_own_image():
    positions = np.column_stack((np.linspace(0.2, 3.2, 11), np.ones((11, 2))))
    assembly = PeriodicAssembly(11, list(range(11)), [(i, i + 1) for i in range(10)])
    contact = assembly.image_contact(positions, np.full(3, 4.0), 1.2)
    assert contact is not None
    assert contact.distance_nm == pytest.approx(1.0)
    assert {contact.atom_index, contact.other_atom_index} == {0, 10}
    assert contact.image in {(-1, 0, 0), (1, 0, 0)}


def test_assembly_imaging_does_not_hide_additional_interchain_image_contacts():
    first = np.column_stack((np.linspace(0.1, 2.1, 7), np.ones((7, 2))))
    second = first + [1.7, 0.3, 0]
    positions = np.concatenate([first, second])
    edges = [(i, i + 1) for i in range(6)] + [(i, i + 1) for i in range(7, 13)]
    assembly = PeriodicAssembly(14, list(range(14)), edges)
    for shift in [(0, 0, 0), (3, -2, 1)]:
        imaged = positions.copy()
        imaged[7:] += np.array(shift) * 4
        contact = assembly.image_contact(imaged, np.full(3, 4.0), 1.2)
        assert contact is not None
        assert contact.distance_nm < 1.2


def test_diagonal_extent_is_not_itself_an_image_contact():
    positions = np.column_stack(
        (np.linspace(0.2, 3.2, 11), np.linspace(0.2, 2.2, 11), np.ones(11))
    )
    assembly = PeriodicAssembly(11, list(range(11)), [(i, i + 1) for i in range(10)])
    assert assembly.image_contact(positions, np.full(3, 4.0), 1.2) is None


def test_periodically_winding_bonded_cycle_cannot_be_hidden_by_reconstruction():
    positions = np.array([[0.1, 1, 1], [1.1, 1, 1], [2.1, 1, 1], [3.1, 1, 1]])
    assembly = PeriodicAssembly(4, list(range(4)), [(0, 1), (1, 2), (2, 3), (3, 0)])
    with pytest.raises(ValueError, match="connectivity winds"):
        assembly.image_contact(positions, np.full(3, 4.0), 1.2)


def test_cutoff_boundary_and_new_box_are_checked_on_every_view():
    positions = np.column_stack((np.linspace(0, 2.75, 12), np.ones((12, 2))))
    assembly = PeriodicAssembly(12, list(range(12)), [(i, i + 1) for i in range(11)])
    assert assembly.image_contact(positions, np.full(3, 4.0), 1.25) is None
    assert assembly.image_contact(positions, np.full(3, 4.0), 1.25001) is not None
    assert assembly.image_contact(positions, np.full(3, 4.5), 1.25001) is None


def test_invalid_indices_and_missing_connectivity_are_explicit():
    with pytest.raises(ValueError, match="explicit topology bonds"):
        PeriodicAssembly(3, [0, 1], [])
    with pytest.raises(ValueError, match="valid atom indices"):
        PeriodicAssembly(3, [0, 3], [(0, 1)])


def test_three_components_are_invariant_under_random_atom_and_molecule_imaging():
    rng = np.random.default_rng(42)
    positions = np.concatenate(
        [
            rng.uniform(-0.1, 0.1, (6, 3)) + center
            for center in ([1, 1, 1], [1.5, 1.2, 1], [2.2, 1.6, 1.5])
        ]
    )
    assembly = PeriodicAssembly(
        18,
        list(range(18)),
        [(start + j, start + j + 1) for start in (0, 6, 12) for j in range(5)],
    )
    box = np.array([4.0, 5.0, 6.0])
    expected = assembly.coordinates(positions, box)
    for _ in range(20):
        imaged = positions + rng.integers(-4, 5, positions.shape) * box
        np.testing.assert_allclose(
            assembly.coordinates(imaged, box), expected, rtol=0, atol=1e-12
        )
        assert assembly.image_contact(imaged, box, 1.2) is None


@pytest.fixture
def simulation():
    mm = pytest.importorskip("openmm")
    from openmm import app, unit

    topology, system = app.Topology(), mm.System()
    bonds, nonbonded = mm.HarmonicBondForce(), mm.NonbondedForce()
    nonbonded.setNonbondedMethod(mm.NonbondedForce.CutoffPeriodic)
    nonbonded.setCutoffDistance(1.2)
    atoms = []
    for _ in range(2):
        residue = topology.addResidue("ALA", topology.addChain())
        for name in ("N", "CA"):
            atoms.append(topology.addAtom(name, app.element.carbon, residue))
            system.addParticle(12)
            nonbonded.addParticle(0, 0.1, 0.01)
    for i, j in [(0, 1), (2, 3)]:
        topology.addBond(atoms[i], atoms[j])
        bonds.addBond(i, j, 0.2, 100)
    system.addForce(bonds)
    system.addForce(nonbonded)
    vectors = tuple(mm.Vec3(*row) for row in np.eye(3) * 4) * unit.nanometer
    system.setDefaultPeriodicBoxVectors(*vectors)
    topology.setPeriodicBoxVectors(vectors)
    integrator = mm.LangevinMiddleIntegrator(300, 1, 0.002)
    integrator.setRandomNumberSeed(42)
    simulation = app.Simulation(
        topology, system, integrator, mm.Platform.getPlatformByName("Reference")
    )
    simulation.context.setPositions(
        np.array([[1, 1, 1], [1.2, 1, 1], [5.4, 1, 1], [5.6, 1, 1]]) * unit.nanometer
    )
    simulation.context.setVelocitiesToTemperature(300, 17)
    simulation.currentStep = 123
    simulation.context.setTime(2.5 * unit.picosecond)
    yield simulation
    del simulation, integrator


def test_native_check_preserves_state_and_reuses_only_static_connectivity(simulation):
    from openmm import unit

    from cadd_md.gamd.engine import check_state

    before = simulation.context.getState(getPositions=True, getVelocities=True)
    state = check_state(simulation, 1.2, [0, 1, 2, 3])
    guard = simulation._caddforge_periodic_assembly[1]
    check_state(simulation, 1.2, [0, 1, 2, 3])
    assert simulation._caddforge_periodic_assembly[1] is guard
    after = simulation.context.getState(getPositions=True, getVelocities=True)
    np.testing.assert_array_equal(
        before.getPositions(asNumpy=True), state.getPositions(asNumpy=True)
    )
    np.testing.assert_array_equal(
        before.getPositions(asNumpy=True), after.getPositions(asNumpy=True)
    )
    np.testing.assert_array_equal(
        before.getVelocities(asNumpy=True), after.getVelocities(asNumpy=True)
    )
    assert simulation.currentStep == 123
    assert after.getTime().value_in_unit(unit.picosecond) == 2.5


def test_native_genuine_image_contact_reports_a_pair_box_step_and_distance(simulation):
    from openmm import unit

    from cadd_md.gamd.engine import check_state

    # This assembly contacts both the selected native component image and an
    # additional periodic copy, so choosing whole molecules must not hide it.
    simulation.context.setPositions(
        np.array([[0.1, 1, 1], [1.8, 1, 1], [2.1, 1.3, 1], [3.8, 1.3, 1]])
        * unit.nanometer
    )
    with pytest.raises(
        ValueError, match="Protein approaches its periodic image"
    ) as error:
        check_state(simulation, 1.2, [0, 1, 2, 3])
    message = str(error.value)
    assert "atoms " in message and "distance " in message and "image " in message
    assert "step 123" in message and "time 2.5 ps" in message
    assert "box [4.0, 4.0, 4.0] nm" in message


def test_native_check_preserves_seeded_checkpoint_continuation(simulation):
    from cadd_md.gamd.engine import check_state

    simulation.step(1)
    checkpoint = simulation.context.createCheckpoint()
    # Match the original guard's State request, then compare the continuation
    # with the corrected geometry check from the identical native checkpoint.
    simulation.context.getState(getPositions=True, getEnergy=True)
    simulation.step(10)
    baseline = simulation.context.getState(getPositions=True, getVelocities=True)
    simulation.context.loadCheckpoint(checkpoint)
    check_state(simulation, 1.2, [0, 1, 2, 3])
    simulation.step(10)
    observed = simulation.context.getState(getPositions=True, getVelocities=True)
    np.testing.assert_array_equal(
        baseline.getPositions(asNumpy=True), observed.getPositions(asNumpy=True)
    )
    np.testing.assert_array_equal(
        baseline.getVelocities(asNumpy=True), observed.getVelocities(asNumpy=True)
    )
    assert baseline.getTime() == observed.getTime()

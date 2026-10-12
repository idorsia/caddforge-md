"""Large runtime states retain exact identities without PDB intermediates."""

import numpy as np
import pytest
from openmm import app, unit

from cadd_md.openbpmd.runtime_coordinates import (
    write_coordinates,
    read_coordinates,
    coordinate_universe,
)


def topology(count=6):
    result = app.Topology()
    chain = result.addChain("A")
    for index in range(count):
        residue = result.addResidue("WAT", chain, str(index + 1))
        result.addAtom("O", app.element.oxygen, residue)
    return result


def test_runtime_coordinates_roundtrip_more_than_one_hundred_thousand_atoms(tmp_path):
    top = topology(100002)
    xyz = np.arange(top.getNumAtoms() * 3, dtype=np.float64).reshape(-1, 3) * 0.00001
    box = np.eye(3) * 4
    path = tmp_path / "runtime.npz"
    write_coordinates(path, top, xyz * unit.nanometer, box * unit.nanometer)
    observed, observed_box = read_coordinates(path, top)
    assert np.array_equal(observed.value_in_unit(unit.nanometer), xyz)
    assert np.array_equal(observed_box.value_in_unit(unit.nanometer), box)
    next(top.atoms()).name = "renamed"
    with pytest.raises(ValueError, match="topology atom order"):
        read_coordinates(path, top)


def test_analysis_uses_parameter_topology_and_matching_cell(tmp_path):
    top = topology()
    xyz = np.arange(18).reshape(6, 3) * 0.01
    path = tmp_path / "runtime.npz"
    write_coordinates(path, top, xyz * unit.nanometer, np.eye(3) * 4 * unit.nanometer)
    universe = coordinate_universe(path, top)
    assert list(universe.atoms.names) == ["O"] * 6
    assert np.allclose(universe.atoms.positions, xyz * 10)
    assert np.allclose(universe.dimensions, [40, 40, 40, 90, 90, 90])


def test_corrupt_runtime_state_is_rejected_before_dynamics(tmp_path):
    top = topology()
    path = tmp_path / "runtime.npz"
    with pytest.raises(ValueError, match="non-finite"):
        write_coordinates(
            path,
            top,
            np.full((6, 3), np.nan) * unit.nanometer,
            np.eye(3) * unit.nanometer,
        )

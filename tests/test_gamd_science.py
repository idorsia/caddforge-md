"""Independent equations, unit contracts, force derivatives and actual OpenMM steps."""

import numpy as np
import pytest
from pydantic import ValidationError

from cadd_md.gamd import GaMDConfig, AnalysisConfig, CV, Profile
from cadd_md.gamd.science import Boost, dual_bias, stream_seed


def test_offset_invariance_and_parameter_formula():
    b = Boost.calibrate(-1000, -900, -950, 10, 6)
    shifted = Boost.calibrate(0, 100, 50, 10, 6)
    assert b.k == pytest.approx(min(1, 0.6 * 100 / 50) / 100)
    for energy in [-1000, -950, -900, -850]:
        assert b.evaluate(energy) == pytest.approx(shifted.evaluate(energy + 1000))


@pytest.mark.parametrize("shift", [0, -100000, 100000])
def test_dual_force_chain_rule_with_finite_differences(shift):
    torsion = Boost(10, 0.03, -10, 10, 0, 2)
    total = Boost(100 + shift, 0.002, -100 + shift, 100 + shift, shift, 20)
    x = 0.7

    def potential(x):
        u, d = 2 * x * x + shift, 3 * x * x
        bias = dual_bias(u + d, d, total, torsion)
        return u + d + bias["boost_kj_mol"]

    epsilon = 1e-5
    numerical = -(potential(x + epsilon) - potential(x - epsilon)) / (2 * epsilon)
    result = dual_bias(5 * x * x + shift, 3 * x * x, total, torsion)
    force = result["force_scale_other"] * (-4 * x) + result["force_scale_dihedral"] * (-6 * x)
    assert force == pytest.approx(numerical, abs=1e-6)


def test_bad_statistics_and_negative_scaling_fail():
    with pytest.raises(ValueError, match="variation"):
        Boost.calibrate(0, 0, 0, 0, 6)
    with pytest.raises(ValueError, match="nonmonotonic"):
        Boost(10, 1, 0, 10, 5, 2).evaluate(-10)
    with pytest.raises(ValueError, match="Nonfinite"):
        Boost(10, 0.01, 0, 10, 5, 2).evaluate(float("nan"))


def test_streams_reproducible_and_explicit():
    labels = [
        f"replica/{i}/{stage}"
        for i in range(20)
        for stage in ("velocities", "gamd", "equilibration")
    ]
    seeds = [stream_seed(42, label) for label in labels]
    assert len(seeds) == len(set(seeds))
    assert all(0 < seed < 2**31 for seed in seeds)
    assert seeds == [stream_seed(42, label) for label in labels]


@pytest.mark.parametrize(
    "update",
    [
        {"repeats": 0},
        {"timestep_fs": 4},
        {"switch_nm": 1.3},
        {"production_ns": 0.001},
        {"temperature_kelvin": float("nan")},
        {"extra_unknown": 1},
    ],
)
def test_config_rejects_invalid_science(update):
    with pytest.raises(ValidationError):
        (
            GaMDConfig(protein_pdb_path="protein.pdb", production_ns=1, **update)
            if "production_ns" not in update
            else GaMDConfig(protein_pdb_path="protein.pdb", **update)
        )


def test_profiles_require_explicit_valid_definitions():
    with pytest.raises(ValidationError):
        Profile(name="x", cvs=["r"], edges=[[0, 1, 1]])
    with pytest.raises(ValidationError):
        AnalysisConfig(profiles=[Profile(name="x", cvs=["r"], edges=[[0, 1, 2]])])


@pytest.mark.parametrize("boost_type", ["lower-total", "lower-dihedral", "lower-dual"])
def test_actual_integrator_first_step_and_friction(boost_type):
    mm = pytest.importorskip("openmm")
    from openmm import unit
    from cadd_md.gamd.engine import make_integrator

    config = GaMDConfig(protein_pdb_path="protein.pdb", production_ns=1, boost_type=boost_type)
    system = mm.System()
    system.addParticle(12)
    force = mm.CustomExternalForce("10*x*x")
    force.addParticle(0, [])
    system.addForce(force)
    integrator = make_integrator(config, system, 42)
    context = mm.Context(system, integrator, mm.Platform.getPlatformByName("Reference"))
    context.setPositions([[0.1, 0, 0]])
    context.setVelocities([[0, 0, 0]])
    integrator.step(1)
    velocity = (
        context.getState(getVelocities=True)
        .getVelocities(asNumpy=True)
        .value_in_unit(unit.nanometer / unit.picosecond)
    )
    assert np.linalg.norm(velocity) > 0
    assert integrator.getGlobalVariableByName("vscale") == pytest.approx(np.exp(-0.002))
    integrator.setFriction(2 / unit.picosecond)
    integrator.step(1)
    assert integrator.getGlobalVariableByName("vscale") == pytest.approx(np.exp(-0.004))

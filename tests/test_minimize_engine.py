"""Independent analytic checks of convergence, budgets, and scientific flags."""

import json

import numpy as np
import pytest

from cadd_md.minimize.config import MinimizeConfig
from cadd_md.minimize.engine import minimize_complex, MinimizationFailure
from cadd_md.minimize.regions import select_regions
from cadd_md.minimize.diagnostics import (
    constrained_force_rms,
    geometry_diagnostics,
    quality_flags,
)
from cadd_md.minimize.validation import PreparedComplex
from cadd_md.structure_contract import (
    PdbStructure,
    PdbAtom,
    AtomIdentity,
    ResidueIdentity,
)


def analytic_model(
    target=0.4, ligand_position=0.3, fixed_target=0.0, anisotropic=False
):
    import openmm

    system = openmm.System()
    for _ in range(2):
        system.addParticle(12)
    energy = "0.5*100*(x-target)^2+0.5*1000*(y-y0)^2+0.5*100*z^2"
    force = openmm.CustomExternalForce(energy)
    force.addPerParticleParameter("target")
    force.addPerParticleParameter("y0")
    force.addParticle(0, [fixed_target, 0])
    force.addParticle(1, [target, 0.1 if anisotropic else 0])
    system.addForce(force)
    solvent = openmm.CustomExternalForce("-2")
    solvent.addParticle(0, [])
    solvent.setForceGroup(1)
    system.addForce(solvent)
    positions = np.array([[0, 0, 0], [ligand_position, 0, 0]], dtype=float)
    residues = [
        ResidueIdentity(index=0, chain_index=0, chain_id="A", number="1", name="ALA"),
        ResidueIdentity(index=1, chain_index=1, chain_id="L", number="1", name="LIG"),
    ]
    atoms = [
        PdbAtom(
            identity=AtomIdentity(
                index=i, residue_index=i, name="CA" if i == 0 else "C1", element="C"
            ),
            serial=i + 1,
            record="ATOM",
            xyz=tuple(xyz * 10),
        )
        for i, xyz in enumerate(positions)
    ]
    structure = PdbStructure(
        atoms=atoms,
        residues=residues,
        source_sha256="a" * 64,
        raw_atom_count=2,
        ter_count=0,
    )
    return PreparedComplex(
        system,
        None,
        positions,
        structure,
        [0, 1],
        [0, 1],
        {0: "protein", 1: "ligand"},
        {1: 0},
        None,
        {},
    )


def options(**kwargs):
    return MinimizeConfig.model_construct(platform="Reference", **kwargs)


def run(model, config, tmp_path):
    return minimize_complex(model, select_regions(model, config), config, tmp_path)


def test_analytic_energies_and_independent_convergence(tmp_path):
    model = analytic_model()
    result = run(model, options(tolerance_kj_mol_nm=0.01), tmp_path)
    report = result.diagnostics
    assert report["initial"]["energy_kj_mol"]["molecular_mechanics"] == pytest.approx(
        0.5
    )
    assert report["initial"]["energy_kj_mol"]["implicit_solvent"] == -2
    assert report["initial"]["energy_kj_mol"]["physical"] == pytest.approx(-1.5)
    assert report["convergence"]["status"] == "verified_converged"
    assert result.positions_nm[1, 0] == pytest.approx(0.4, abs=1e-5)
    assert report["final"]["energy_kj_mol"]["positional_restraint"] == 0
    assert report["displacement"]["ligand"][
        "heavy_atom_rmsd_angstrom"
    ] == pytest.approx(1, abs=1e-4)
    trace = [
        json.loads(line)
        for line in (tmp_path / "iterations.jsonl").read_text().splitlines()
    ]
    assert trace
    assert all(row["temporary_constraint_penalty_kj_mol"] == 0 for row in trace)


def test_initially_converged_and_fixed_forces_do_not_affect_convergence(tmp_path):
    model = analytic_model(target=0.3, fixed_target=1e4)
    result = run(model, options(), tmp_path)
    assert result.diagnostics["convergence"]["status"] == "verified_converged"
    assert result.diagnostics["convergence"]["iterations"] == 0
    assert (
        result.diagnostics["initial"]["physical_forces"]["fixed"]["max_kj_mol_nm"] > 1e5
    )
    assert "extreme_initial_force" in {
        f["code"] for f in result.diagnostics["quality_flags"]
    }


def test_iteration_budget_and_strict_quality_preserve_finite_coordinates(tmp_path):
    config = options(
        max_iterations=1,
        tolerance_kj_mol_nm=1e-8,
        strict_quality=True,
        strict_quality_flags=["convergence_unverified"],
    )
    result = run(analytic_model(anisotropic=True), config, tmp_path)
    assert result.diagnostics["convergence"]["iterations"] == 1
    assert result.diagnostics["convergence"]["iteration_budget_reached"]
    assert result.diagnostics["convergence"]["status"] == "iteration_limit"
    assert result.strict_quality_failed
    assert (tmp_path / "minimized_positions_nm.npy").is_file()
    assert result.diagnostics["status"] == "quality_failed"


def test_displacement_and_residual_clash_flags(tmp_path):
    result = run(
        analytic_model(target=0.01), options(tolerance_kj_mol_nm=0.01), tmp_path
    )
    codes = {f["code"] for f in result.diagnostics["quality_flags"]}
    assert {
        "large_ligand_rmsd",
        "large_ligand_displacement",
        "residual_nonbonded_clashes",
    } <= codes
    assert not result.strict_quality_failed
    assert result.diagnostics["final"]["geometry"]["nonbonded_clash_count"] == 1


@pytest.mark.parametrize(
    "failure", ["nan_positions", "nan_force", "unsupported_precision"]
)
def test_hard_failures_keep_diagnostics(tmp_path, failure):
    import openmm

    model = analytic_model()
    config = options()
    if failure == "nan_positions":
        model.positions_nm[1, 0] = np.nan
        # Construct the static selection before injecting invalid coordinates.
        clean = analytic_model()
        regions = select_regions(clean, config)
    else:
        regions = select_regions(model, config)
        if failure == "nan_force":
            # A valid expression with a singular starting coordinate tests the
            # runtime guard without invoking undefined constant simplification.
            force = openmm.CustomExternalForce("1/(x-0.3)")
            force.addParticle(1, [])
            model.system.addForce(force)
        else:
            config.precision = "double"
    with pytest.raises(MinimizationFailure):
        minimize_complex(model, regions, config, tmp_path)
    record = json.loads((tmp_path / "diagnostics.json").read_text())
    assert record["status"] == "failed"
    assert record["convergence"]["status"] == "failed"


def test_constraint_projection_discards_radial_force_but_keeps_tangent_force():
    import openmm

    system = openmm.System()
    system.addParticle(1)
    system.addParticle(1)
    system.addConstraint(0, 1, 0.1)
    xyz = np.array([[0, 0, 0], [0.1, 0, 0]])
    radial = np.array([[100, 0, 0], [-100, 0, 0]], dtype=float)
    rms, error = constrained_force_rms(system, xyz, radial, np.arange(2))
    assert rms == pytest.approx(0, abs=1e-10)
    assert error == 0
    radial[:, 1] = 3
    rms, _ = constrained_force_rms(system, xyz, radial, np.arange(2))
    assert rms == pytest.approx(np.sqrt(3))
    _, error = constrained_force_rms(system, xyz * 1.1, radial, np.arange(2))
    assert error == pytest.approx(0.1)


def test_mobile_hbond_constraint_verification(tmp_path):
    from test_minimize_regions import region_model

    model, labels = region_model.__wrapped__()
    model.positions_nm[labels[(6, "H1")], 1] -= 0.03
    config = options(constraints="mobile_hbonds", tolerance_kj_mol_nm=0.1)
    result = run(model, config, tmp_path)
    assert result.diagnostics["convergence"]["status"] == "verified_converged"
    assert (
        result.diagnostics["final"]["maximum_relative_constraint_error"]
        <= config.constraint_tolerance
    )
    assert result.diagnostics["final"]["projected_mobile_force_rms_kj_mol_nm"] <= 0.1


def test_positional_penalty_separate_from_physical_energy(tmp_path):
    model = analytic_model(fixed_target=0.2)
    config = options(
        mode="sidechains_free_backbone_restrained", tolerance_kj_mol_nm=0.001
    )
    result = run(model, config, tmp_path)
    energies = result.diagnostics["final"]["energy_kj_mol"]
    # Protein x minimizes 0.5*100*(x-.2)^2 + 0.5*1000*x^2.
    assert result.positions_nm[0, 0] == pytest.approx(0.2 / 11, abs=1e-5)
    assert energies["positional_restraint"] == pytest.approx(
        0.5 * 1000 * (0.2 / 11) ** 2, abs=1e-4
    )
    assert energies["objective"] == pytest.approx(
        energies["physical"] + energies["positional_restraint"]
    )


def test_one_four_and_declared_coordination_are_separate():
    from test_minimize_regions import region_model
    from cadd_md.minimize.config import MetalSite

    model, labels = region_model.__wrapped__()
    config = options(
        metal_sites=[
            MetalSite(
                atom_index=labels[(4, "SG")],
                oxidation_state=2,
                coordinating_atom_indices=[labels[(5, "SG")]],
                parameter_source="Analytic contact classification fixture",
            )
        ]
    )
    geometry = geometry_diagnostics(model, config, model.positions_nm)
    assert geometry["metal_coordination"][0]["distance_angstrom"] == pytest.approx(2.03)
    assert geometry["one_four_overlap_count"] > 0
    declared = set(geometry["metal_coordination"][0]["atom_indices"])
    assert all(
        set(pair["atom_indices"]) != declared
        for pair in geometry["worst_nonbonded_clashes"]
    )


def test_objective_increase_flag_uses_explicit_numeric_tolerance(tmp_path):
    result = run(analytic_model(), options(), tmp_path)
    report = result.diagnostics
    initial = report["initial"]["energy_kj_mol"]["objective"]
    report["final"]["energy_kj_mol"]["objective"] = initial + 0.005
    assert "objective_increased" not in {
        x["code"] for x in quality_flags(report, options(), 2)
    }
    report["final"]["energy_kj_mol"]["objective"] = initial + 1
    assert "objective_increased" in {
        x["code"] for x in quality_flags(report, options(), 2)
    }


def test_budget_is_cumulative_across_reporter_restarts(tmp_path, monkeypatch):
    import openmm

    def simulated_restarts(context, tolerance, maxIterations, reporter):
        xyz = np.asarray(
            context.getState(getPositions=True)
            .getPositions(asNumpy=True)
            .value_in_unit(openmm.unit.nanometer)
        )
        args = {
            "system energy": 1,
            "restraint energy": 2,
            "restraint strength": 1000,
            "max constraint error": 0.01,
        }
        for _ in range(10):
            reporter.report(0, xyz.reshape(-1), np.ones(xyz.size), args)
        pytest.fail("Reporter did not stop repeated constraint restarts")

    monkeypatch.setattr(openmm.LocalEnergyMinimizer, "minimize", simulated_restarts)
    result = run(
        analytic_model(anisotropic=True),
        options(max_iterations=2, tolerance_kj_mol_nm=0.001),
        tmp_path,
    )
    assert result.diagnostics["convergence"]["iterations"] == 2
    assert result.diagnostics["convergence"]["constraint_restarts_observed"] == 1
    assert result.diagnostics["convergence"]["status"] == "iteration_limit"


def test_fixed_atom_movement_is_a_hard_failure(tmp_path, monkeypatch):
    import openmm

    def broken_minimizer(context, *args):
        xyz = np.asarray(
            context.getState(getPositions=True)
            .getPositions(asNumpy=True)
            .value_in_unit(openmm.unit.nanometer)
        )
        xyz[0, 0] += 0.01
        context.setPositions(xyz)

    monkeypatch.setattr(openmm.LocalEnergyMinimizer, "minimize", broken_minimizer)
    with pytest.raises(MinimizationFailure, match="Fixed atoms moved"):
        run(analytic_model(anisotropic=True), options(), tmp_path)
    assert (tmp_path / "failed_positions_nm.npy").is_file()


def test_normal_minimizer_return_is_not_assumed_to_mean_convergence(
    tmp_path, monkeypatch
):
    import openmm

    monkeypatch.setattr(openmm.LocalEnergyMinimizer, "minimize", lambda *args: None)
    result = run(
        analytic_model(anisotropic=True), options(tolerance_kj_mol_nm=0.001), tmp_path
    )
    assert result.diagnostics["convergence"]["status"] == "not_verified"
    assert "convergence_unverified" in {
        flag["code"] for flag in result.diagnostics["quality_flags"]
    }


def test_receptor_and_backbone_motion_are_flagged(tmp_path):
    result = run(
        analytic_model(fixed_target=1),
        options(mode="pocket_free_shell_restrained", tolerance_kj_mol_nm=0.01),
        tmp_path,
    )
    codes = {flag["code"] for flag in result.diagnostics["quality_flags"]}
    assert {"large_receptor_displacement", "large_backbone_rmsd"} <= codes


@pytest.mark.external
def test_real_prepared_complex_all_modes_have_verified_or_flagged_outcomes(tmp_path):
    from test_openbpmd_real_preparation import generated_input
    from cadd_md.minimize.preparation import prepare_complex

    complex_path, ligand_path, _ = generated_input(
        tmp_path, contacting=True, ligand_smiles="CCO"
    )
    config = MinimizeConfig(complex_pdb_path=complex_path, ligand_path=ligand_path)
    prepared = prepare_complex(config, tmp_path / "prep")
    for mode in (
        "ligand_only",
        "sidechains_free_backbone_fixed",
        "sidechains_free_backbone_restrained",
        "pocket_restrained",
        "pocket_free_shell_restrained",
    ):
        config.mode = mode
        regions = select_regions(prepared, config)
        result = minimize_complex(prepared, regions, config, tmp_path / mode)
        report = result.diagnostics
        assert report["status"] == "completed"
        assert report["energy_changes_kj_mol"]["objective"] <= 0.01
        np.testing.assert_array_equal(
            result.positions_nm[regions.fixed_indices],
            prepared.positions_nm[regions.fixed_indices],
        )
        assert report["convergence"]["iterations"] <= config.max_iterations
        if report["convergence"]["status"] == "verified_converged":
            assert (
                report["final"]["projected_mobile_force_rms_kj_mol_nm"]
                <= config.tolerance_kj_mol_nm
            )
        else:
            assert "convergence_unverified" in {
                flag["code"] for flag in report["quality_flags"]
            }

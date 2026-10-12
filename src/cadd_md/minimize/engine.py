"""Bounded OpenMM L-BFGS with independent scientific outcome verification."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from cadd_md.structure_contract import write_record
from .config import MinimizeConfig
from .diagnostics import (
    constrained_force_rms,
    displacement_metrics,
    force_statistics,
    geometry_diagnostics,
    quality_flags,
)
from .regions import RegionSelection, build_minimization_system
from .validation import PreparedComplex


class IterationLimit(RuntimeError):
    """Internal reporter signal enforcing one budget across constraint restarts."""


class MinimizationFailure(RuntimeError):
    """A hard scientific/runtime failure with retained diagnostics."""


@dataclass
class MinimizationOutcome:
    positions_nm: np.ndarray
    diagnostics: dict[str, Any]
    strict_quality_failed: bool


def _snapshot(
    context: Any,
    prepared: PreparedComplex,
    regions: RegionSelection,
    config: MinimizeConfig,
) -> tuple[dict[str, Any], np.ndarray, np.ndarray]:
    """Sample the same coordinates for each force group; reject nonfinite states."""
    from openmm import unit

    energy_unit = unit.kilojoule_per_mole
    force_unit = energy_unit / unit.nanometer
    positions = np.asarray(
        context.getState(getPositions=True)
        .getPositions(asNumpy=True)
        .value_in_unit(unit.nanometer)
    )
    energies = {}
    for label, groups in (
        ("molecular_mechanics", {0}),
        ("implicit_solvent", {1}),
        ("positional_restraint", {2}),
    ):
        energies[label] = float(
            context.getState(getEnergy=True, groups=groups)
            .getPotentialEnergy()
            .value_in_unit(energy_unit)
        )
    energies["physical"] = (
        energies["molecular_mechanics"] + energies["implicit_solvent"]
    )
    energies["objective"] = energies["physical"] + energies["positional_restraint"]
    physical = np.asarray(
        context.getState(getForces=True, groups={0, 1})
        .getForces(asNumpy=True)
        .value_in_unit(force_unit)
    )
    total = np.asarray(
        context.getState(getForces=True, groups={0, 1, 2})
        .getForces(asNumpy=True)
        .value_in_unit(force_unit)
    )
    if not all(
        np.isfinite(x).all()
        for x in (positions, physical, total, list(energies.values()))
    ):
        raise MinimizationFailure("Nonfinite coordinates, energy, or forces")
    groups = {
        "all": np.arange(len(positions)),
        "mobile": regions.mobile_indices,
        "fixed": regions.fixed_indices,
    }
    rms, error = constrained_force_rms(
        context.getSystem(), positions, total, regions.mobile_indices
    )
    return (
        {
            "energy_kj_mol": energies,
            "physical_forces": {
                name: force_statistics(physical, idx) for name, idx in groups.items()
            },
            "total_forces": {
                name: force_statistics(total, idx) for name, idx in groups.items()
            },
            "projected_mobile_force_rms_kj_mol_nm": rms,
            "maximum_relative_constraint_error": error,
            "geometry": geometry_diagnostics(prepared, config, positions),
        },
        positions,
        total,
    )


def minimize_complex(
    prepared: PreparedComplex,
    regions: RegionSelection,
    config: MinimizeConfig,
    directory: Path,
) -> MinimizationOutcome:
    """Minimize one pose, retaining finite flagged results and failure evidence."""
    import openmm
    from openmm import unit

    directory.mkdir(parents=True, exist_ok=True)
    (directory / "iterations.jsonl").write_text("")
    record_path = directory / "diagnostics.json"
    record: dict[str, Any] = {
        "schema_version": 1,
        "status": "running",
        "mode": config.mode,
        "convergence": {"status": "not_verified"},
        "preparation": prepared.summary.get("validation", {}),
        "tolerance_kj_mol_nm": config.tolerance_kj_mol_nm,
        "constraint_tolerance": config.constraint_tolerance,
        "iteration_budget": config.max_iterations,
        "quality_thresholds": config.quality_thresholds.model_dump(),
        "rmsd_alignment": "none; original coordinate frame",
        "restraint_energy_convention": "0.5*k*distance_nm^2; k in kJ mol^-1 nm^-2",
    }
    context = None
    reporter = None
    try:
        system = build_minimization_system(prepared, regions, config)
        platform = openmm.Platform.getPlatformByName(config.platform)
        properties = {}
        supported = set(platform.getPropertyNames())
        if config.platform == "CPU":
            properties["Threads"] = str(config.cpu_threads)
        if config.precision is not None:
            if "Precision" not in supported:
                raise ValueError(
                    f"Platform {config.platform} does not expose a Precision setting"
                )
            properties["Precision"] = config.precision
        integrator = openmm.VerletIntegrator(0.001 * unit.picosecond)
        integrator.setConstraintTolerance(config.constraint_tolerance)
        integrator.setIntegrationForceGroups({0, 1, 2})
        context = openmm.Context(system, integrator, platform, properties)
        record["platform"] = {
            "name": platform.getName(),
            "properties": {
                name: platform.getPropertyValue(context, name)
                for name in platform.getPropertyNames()
            },
            "openmm_version": openmm.__version__,
        }
        initial = np.asarray(prepared.positions_nm, dtype=float)
        if not np.isfinite(initial).all():
            raise MinimizationFailure("Nonfinite initial coordinates")
        context.setPositions(initial)
        record["initial"], _, _ = _snapshot(context, prepared, regions, config)
        write_record(record_path, record)

        class Reporter(openmm.MinimizationReporter):
            def __init__(self) -> None:
                super().__init__()
                self.iterations = 0
                self.restart = 0
                self.previous_iteration = -1
                self.budget_hit = False
                self.last_positions = initial.copy()

            def report(self, iteration: int, x: Any, grad: Any, args: Any) -> bool:
                positions = np.asarray(x, dtype=float).reshape((-1, 3))
                gradient = np.asarray(grad, dtype=float)
                values = {str(k): float(v) for k, v in args.items()}
                if not all(
                    np.isfinite(v).all()
                    for v in (positions, gradient, list(values.values()))
                ):
                    raise MinimizationFailure("Nonfinite minimization reporter state")
                if iteration <= self.previous_iteration:
                    self.restart += 1
                self.previous_iteration = iteration
                self.iterations += 1
                self.last_positions = positions.copy()
                row = {
                    "iteration": self.iterations,
                    "restart": self.restart,
                    "restart_local_iteration": iteration,
                    "system_objective_kj_mol": values["system energy"],
                    "temporary_constraint_penalty_kj_mol": values["restraint energy"],
                    "temporary_constraint_strength_kj_mol_nm2": values[
                        "restraint strength"
                    ],
                    "maximum_relative_constraint_error": values["max constraint error"],
                    "optimizer_gradient_rms_kj_mol_nm": float(
                        np.sqrt(np.mean(gradient * gradient))
                    ),
                }
                with (directory / "iterations.jsonl").open("a") as handle:
                    handle.write(json.dumps(row, allow_nan=False) + "\n")
                if self.iterations >= config.max_iterations:
                    self.budget_hit = True
                    # Returning True stops only the current inner minimization;
                    # an exception also terminates OpenMM's constraint restarts.
                    raise IterationLimit("Cumulative L-BFGS iteration budget reached")
                return False

        reporter = Reporter()
        initial_converged = (
            record["initial"]["projected_mobile_force_rms_kj_mol_nm"]
            <= config.tolerance_kj_mol_nm
            and record["initial"]["maximum_relative_constraint_error"]
            <= config.constraint_tolerance
        )
        if not initial_converged:
            try:
                openmm.LocalEnergyMinimizer.minimize(
                    context, config.tolerance_kj_mol_nm, config.max_iterations, reporter
                )
            except IterationLimit:
                context.setPositions(reporter.last_positions)
        # OpenMM 8.2's final projection does not always use the requested tighter
        # tolerance. Explicitly project mobile-only constraints and verify below.
        if system.getNumConstraints():
            context.applyConstraints(config.constraint_tolerance)
        record["final"], final, _ = _snapshot(context, prepared, regions, config)
        if not np.array_equal(
            final[regions.fixed_indices], initial[regions.fixed_indices]
        ):
            raise MinimizationFailure("Fixed atoms moved during minimization")
        rms = record["final"]["projected_mobile_force_rms_kj_mol_nm"]
        error = record["final"]["maximum_relative_constraint_error"]
        converged = (
            rms <= config.tolerance_kj_mol_nm and error <= config.constraint_tolerance
        )
        record["convergence"] = {
            "status": "verified_converged"
            if converged
            else "iteration_limit"
            if reporter.budget_hit
            else "not_verified",
            "iterations": reporter.iterations,
            "constraint_restarts_observed": reporter.restart,
            "iteration_budget_reached": reporter.budget_hit,
            "initially_converged": initial_converged,
            "projected_mobile_force_rms_kj_mol_nm": rms,
            "maximum_relative_constraint_error": error,
            "mobile_atom_count": len(regions.mobile_indices),
            "fixed_atom_count": len(regions.fixed_indices),
            "verification": "independent tangent-space force RMS over 3*Nmobile and relative constraint errors",
        }
        record["displacement"] = displacement_metrics(prepared, regions, final)
        record["energy_changes_kj_mol"] = {
            key: record["final"]["energy_kj_mol"][key] - value
            for key, value in record["initial"]["energy_kj_mol"].items()
        }
        record["quality_flags"] = quality_flags(record, config, len(final))
        selected = (
            set(config.strict_quality_flags)
            if config.strict_quality_flags is not None
            else None
        )
        failed = config.strict_quality and any(
            selected is None or flag["code"] in selected
            for flag in record["quality_flags"]
        )
        record.update(
            status="quality_failed" if failed else "completed",
            quality_passed=not record["quality_flags"],
        )
        np.save(directory / "minimized_positions_nm.npy", final)
        return MinimizationOutcome(final, record, failed)
    except Exception as error:
        record.update(status="failed", error=f"{type(error).__name__}: {error}")
        record["convergence"] = {
            "status": "failed",
            "iterations": reporter.iterations if reporter is not None else 0,
        }
        if context is not None:
            try:
                positions = (
                    context.getState(getPositions=True)
                    .getPositions(asNumpy=True)
                    .value_in_unit(unit.nanometer)
                )
                if np.isfinite(positions).all():
                    np.save(directory / "failed_positions_nm.npy", positions)
            except Exception:
                pass
        raise MinimizationFailure(record["error"]) from error
    finally:
        write_record(record_path, record)

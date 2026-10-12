"""GCMC water-sampling stage for the grand tool.

This stage prepares the input complex, runs Grand Canonical Monte Carlo (GCMC)
insertion and deletion sampling within a ligand-centred spherical pocket region,
and produces a trajectory, a per-frame ghost-water state file, a run checkpoint,
a hydrated-complex structure, and a stage summary.

The GCMC sampling engine and the force-field libraries are heavy, optional
runtime dependencies. They are imported lazily inside :func:`_import_gcmc_runtime`
so that this module imports cleanly in environments where they are not installed
(for example, when only the pure-logic layer is exercised). A runtime-requirement
error is raised when they are unavailable.

"""

from __future__ import annotations

import json
import logging
import math
import os
import struct
import threading
import time
import traceback
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence
from uuid import uuid4

import numpy as np

from cadd_md.provenance import software_provenance
from cadd_md.trajectory_common import (
    read_ghost_water_file,
    validate_ghost_rows_match_frames,
    write_ghost_water_file,
    write_json,
)

logger = logging.getLogger(__name__)


def _write_progress_snapshot(path: Path | None, payload: dict[str, Any]) -> None:
    """Atomically write best-effort progress without affecting sampling."""
    if path is None:
        return
    temporary = path.with_name(f".{path.name}.{uuid4().hex}.tmp")
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        temporary.replace(path)
    except OSError:
        pass
    finally:
        try:
            temporary.unlink(missing_ok=True)
        except OSError:
            pass


# ---------------------------------------------------------------------------
# Fixed protocol constants (not user-configurable)
# ---------------------------------------------------------------------------

# Force-field selections used to parameterize the protein, water, ions, and the
# small-molecule ligand. These are declarative string identifiers passed to the
# force-field system generator.
_PROTEIN_FORCEFIELD = "amber/ff14SB.xml"
_WATER_FORCEFIELD = "amber/tip3p_standard.xml"
_ION_FORCEFIELD = "amber/tip3p_HFE_multivalent.xml"
_SMALL_MOLECULE_FORCEFIELD = "gaff-2.2.20"

# Integrator settings.
_TIME_STEP_PS = 0.002
_FRICTION_PER_PS = 1.0

# Distance (nm) subtracted from the nonbonded cutoff to obtain the switching
# distance for the direct-space interaction switch.
_SWITCH_MARGIN_NM = 0.1

# Strongly restrain protein/ligand/cofactor heavy atoms toward the input pose
# during pocket solvation. Waters and single-atom ions remain mobile.
_SOLUTE_HEAVY_ATOM_RESTRAINT_K = 1000.0  # kJ/mol/nm^2

# Remove all active waters from the ligand-centred region at the start so the
# local solvent population is rebuilt by GCMC insertion moves.
_EMPTY_REGION_AT_START = True

# Ten insertion/deletion attempts per pass give an expected five insertion
# and five deletion attempts.
_MOVES_PER_PASS = 10

# Group many passes into one sampling-engine call to avoid per-pass Python-side
# sphere bookkeeping.
_PASSES_PER_BLOCK = 100

# Short restrained relaxation between blocks approximates water
# translation/rotation moves. 50 steps = 0.1 ps after every 100 passes.
_RELAXATION_STEPS_PER_BLOCK = 50

# Reporting / checkpoint cadence in emulated passes.
_REPORT_EVERY_PASSES = 1_000
_CHECKPOINT_EVERY_PASSES = 5_000

# Convergence controls for the running water-count check.
_CONVERGENCE_WINDOW_PASSES = 10_000
_STD_SLOPE_THRESHOLD_PER_PASS = 1.0e-5
_MEAN_SLOPE_THRESHOLD_PER_PASS = 1.0e-4
_CONSECUTIVE_CONVERGED_CHECKS = 3
_MIN_PRODUCTION_PASSES = _CONVERGENCE_WINDOW_PASSES

# Standard reference water volume used to convert the excess chemical potential
# into the dimensionless Adams B value for a spherical sampling region.
_STANDARD_WATER_VOLUME_ANGSTROM3 = 30.345

# Excess chemical potential (kcal/mol) calibrated for the TIP3P production setup,
# plus the additional loading offset applied during the initialization stage.
_PRODUCTION_MU_KCAL_PER_MOL = -6.09
_INITIAL_LOADING_OFFSET_KCAL_PER_MOL = 0.97

# Deterministic velocity seed so repeated runs on the same inputs behave
# reproducibly.
_VELOCITY_SEED = 20260330

# Platform preference order for the compute context.
_PREFERRED_PLATFORMS = ("CUDA", "OpenCL", "CPU")
_GPU_PRECISION = "mixed"
_GPU_DEVICE_INDEX = "0"

# OpenMM discovers third-party force-field directories lazily through entry
# points.  That one-time discovery mutates process-global state and is not
# thread-safe, so concurrent GRAND children must not construct their first
# SystemGenerator simultaneously.
_SYSTEM_GENERATOR_INITIALIZATION_LOCK = threading.Lock()

# Internal (non-configurable) intermediate output filenames.
_RAW_TRAJECTORY_FILENAME = "gcmc_raw_trajectory.dcd"
_RAW_GHOST_FILENAME = "gcmc_ghost_raw.txt"
_ENGINE_LOG_FILENAME = "gcmc_engine.log"
_TOPOLOGY_FILENAME = "gcmc_topology.json"
_PREPARED_COMPLEX_FILENAME = "prepared_solvated_complex.pdb"
_GHOST_COMPLEX_FILENAME = "complex_with_ghosts.pdb"
_PARAMETER_CACHE_FILENAME = "small_molecule_parameters.json"


# ---------------------------------------------------------------------------
# Stage errors and result
# ---------------------------------------------------------------------------


class GcmcRuntimeDependencyError(RuntimeError):
    """Raised when the GCMC sampling runtime dependencies are unavailable."""


class GcmcPreparationError(RuntimeError):
    """Raised when input-complex preparation fails before sampling begins.

    The workflow maps this error to a FAILED result that identifies the
    input-preparation step (Requirement 3.7).
    """


class GcmcSamplingError(RuntimeError):
    """Raised when sampling cannot produce a readable trajectory with frames.

    The workflow maps this error to a FAILED result and preserves any partial
    outputs already written (Requirement 3.6).
    """


@dataclass(frozen=True)
class GcmcStageResult:
    """Concrete outputs and frame count produced by the GCMC sampling stage.

    Attributes:
        trajectory_path: The produced GCMC trajectory file.
        ghost_water_path: The per-frame ghost-water state file (one row per
            trajectory frame).
        checkpoint_path: The final-state checkpoint, written before any
            trajectory readback or post-processing.
        hydrated_complex_path: The hydrated-complex structure with inactive
            ghost waters removed.
        topology_path: The topology used for trajectory readback and downstream
            selection.
        summary_path: The stage summary JSON.
        n_frames: The number of frames in the produced trajectory.
        sampling_succeeded: Whether GCMC sampling produced a readable trajectory.
        postprocessing_error: A description of a non-fatal post-processing
            failure, or ``None`` when post-processing succeeded.
    """

    trajectory_path: Path
    ghost_water_path: Path
    checkpoint_path: Path
    hydrated_complex_path: Path
    topology_path: Path
    summary_path: Path
    n_frames: int
    sampling_succeeded: bool
    postprocessing_error: str | None
    raw_trajectory_path: Path | None = None
    archive_path: Path | None = None


# ---------------------------------------------------------------------------
# Lazy runtime import
# ---------------------------------------------------------------------------


def _import_gcmc_runtime() -> dict[str, Any]:
    """Import the GCMC sampling engine and force-field libraries lazily.

    Mirrors the lazy-import pattern used by the plain-md workflow so that this
    module imports cleanly without the heavy compute dependencies installed.

    Returns:
        dict[str, Any]: A mapping of the runtime objects used by the stage.

    Raises:
        GcmcRuntimeDependencyError: If any required runtime dependency is missing.
    """

    try:
        import mdtraj as md
        import openmm
        from openmm import app, unit
        from openmmtools.integrators import BAOABIntegrator
        from openmmforcefields.generators import SystemGenerator
        from openff.toolkit import Molecule
        from openff.units import unit as off_unit
        from openff.units.openmm import to_openmm
        import grand
    except Exception as exc:  # noqa: BLE001
        raise GcmcRuntimeDependencyError(
            "The grand tool requires the GCMC sampling engine, the molecular "
            "dynamics runtime, and the force-field libraries in the runtime "
            "environment."
        ) from exc

    return {
        "md": md,
        "openmm": openmm,
        "app": app,
        "unit": unit,
        "BAOABIntegrator": BAOABIntegrator,
        "SystemGenerator": SystemGenerator,
        "Molecule": Molecule,
        "off_unit": off_unit,
        "to_openmm": to_openmm,
        "grand": grand,
    }


# ---------------------------------------------------------------------------
# Small, mostly pure helpers
# ---------------------------------------------------------------------------


def _atom_element_symbol(atom: Any) -> str:
    """Return an atom's element symbol across topology object variants."""

    element = getattr(atom, "element", None)
    if element is None:
        return ""
    symbol = getattr(element, "symbol", element)
    return str(symbol).strip()


def _is_hydrogen(atom: Any) -> bool:
    """Report whether an atom is a hydrogen (or has no element symbol)."""

    symbol = _atom_element_symbol(atom)
    return (not symbol) or symbol.upper() == "H"


def _set_velocities_to_temperature(context: Any, temperature: Any, seed: int) -> None:
    """Set Maxwell-Boltzmann velocities across runtime API versions."""

    try:
        context.setVelocitiesToTemperature(temperature, randomSeed=int(seed))
        return
    except TypeError:
        pass
    try:
        context.setVelocitiesToTemperature(temperature, int(seed))
        return
    except TypeError:
        context.setVelocitiesToTemperature(temperature)


def _dimensionless_float(value: Any, unit: Any) -> float:
    """Convert a dimensionless quantity or a plain scalar to ``float``."""

    if hasattr(value, "value_in_unit"):
        return float(value.value_in_unit(unit.dimensionless))
    return float(value)


def _compute_adams_b(
    excess_chemical_potential: Any,
    temperature: Any,
    sphere_radius: Any,
    standard_volume: Any,
    *,
    unit: Any,
) -> float:
    """Calculate the dimensionless Adams B value for a spherical region."""

    k_t = unit.BOLTZMANN_CONSTANT_kB * unit.AVOGADRO_CONSTANT_NA * temperature
    sphere_volume = 4.0 * math.pi * sphere_radius ** 3 / 3.0

    reduced_mu = _dimensionless_float(excess_chemical_potential / k_t, unit)
    volume_ratio = _dimensionless_float(sphere_volume / standard_volume, unit)

    if not math.isfinite(reduced_mu):
        raise ValueError(f"Reduced chemical potential is not finite: {reduced_mu}")
    if not math.isfinite(volume_ratio) or volume_ratio <= 0.0:
        raise ValueError(
            "The sampling-sphere-to-standard-volume ratio must be positive and "
            f"finite, but is {volume_ratio}."
        )
    return float(reduced_mu + math.log(volume_ratio))


def _add_solute_heavy_atom_restraints(
    system: Any,
    topology: Any,
    reference_positions: Any,
    *,
    openmm: Any,
    unit: Any,
    ligand_resname: str,
) -> int:
    """Restrain non-water, non-ion heavy atoms toward the input structure.

    Single-atom residues other than the ligand are treated as ions and remain
    mobile; multi-atom cofactors are treated as part of the solute.

    Returns:
        int: The number of restrained heavy atoms.
    """

    force = openmm.CustomExternalForce("0.5*k*periodicdistance(x, y, z, x0, y0, z0)^2")
    force.addGlobalParameter(
        "k",
        _SOLUTE_HEAVY_ATOM_RESTRAINT_K * unit.kilojoule_per_mole / unit.nanometer ** 2,
    )
    force.addPerParticleParameter("x0")
    force.addPerParticleParameter("y0")
    force.addPerParticleParameter("z0")

    restrained = 0
    for residue in topology.residues():
        atoms = list(residue.atoms())
        if residue.name == "HOH":
            continue
        if len(atoms) == 1 and residue.name != ligand_resname:
            continue
        for atom in atoms:
            if _is_hydrogen(atom):
                continue
            xyz = reference_positions[atom.index].value_in_unit(unit.nanometer)
            force.addParticle(atom.index, [float(xyz[0]), float(xyz[1]), float(xyz[2])])
            restrained += 1

    system.addForce(force)
    return restrained


def _running_std_slope(values: np.ndarray) -> float:
    """Fit the slope of the cumulative standard deviation over one window."""

    values = np.asarray(values, dtype=float)
    if len(values) < 100:
        return float("inf")

    n_points = min(100, len(values))
    endpoints = np.linspace(max(20, len(values) // n_points), len(values), n_points, dtype=int)
    endpoints = np.unique(endpoints)
    std_values = np.asarray(
        [np.std(values[:end], ddof=1) if end > 1 else 0.0 for end in endpoints],
        dtype=float,
    )
    return float(np.polyfit(endpoints.astype(float), std_values, 1)[0])


def _linear_mean_slope(values: np.ndarray) -> float:
    """Fit water-count drift in waters per emulated pass."""

    values = np.asarray(values, dtype=float)
    if len(values) < 2:
        return float("inf")
    x = np.arange(len(values), dtype=float)
    return float(np.polyfit(x, values, 1)[0])


def _convergence_diagnostics(pass_water_counts: Sequence[int]) -> dict[str, Any]:
    """Return convergence diagnostics for the most recent pass window."""

    if len(pass_water_counts) < _CONVERGENCE_WINDOW_PASSES:
        return {
            "available": False,
            "converged": False,
            "std_slope_per_pass": None,
            "mean_slope_per_pass": None,
            "window_mean": None,
            "window_std": None,
        }

    window = np.asarray(pass_water_counts[-_CONVERGENCE_WINDOW_PASSES:], dtype=float)
    std_slope = _running_std_slope(window)
    mean_slope = _linear_mean_slope(window)

    std_ok = abs(std_slope) < _STD_SLOPE_THRESHOLD_PER_PASS
    mean_ok = (
        True
        if _MEAN_SLOPE_THRESHOLD_PER_PASS is None
        else abs(mean_slope) < _MEAN_SLOPE_THRESHOLD_PER_PASS
    )
    return {
        "available": True,
        "converged": bool(std_ok and mean_ok),
        "std_slope_per_pass": std_slope,
        "mean_slope_per_pass": mean_slope,
        "window_mean": float(np.mean(window)),
        "window_std": float(np.std(window, ddof=1)),
    }


# ---------------------------------------------------------------------------
# Stdout progress logging
# ---------------------------------------------------------------------------


def _log_stdout(stdout_path: Path, message: str) -> None:
    """Append a progress line to the stdout log file.

    Users monitoring the job via ``stdout.log`` see protocol
    parameters, convergence diagnostics, stage transitions, and the final
    output summary.
    """
    stdout_path.parent.mkdir(parents=True, exist_ok=True)
    with stdout_path.open("a", encoding="utf-8") as handle:
        handle.write(message + "\n")


# ---------------------------------------------------------------------------
# Sampling loop
# ---------------------------------------------------------------------------


def _run_sampling_stage(
    *,
    stage_name: str,
    target_passes: int,
    adams_b: float,
    simulation: Any,
    gcmc: Any,
    allow_early_termination: bool,
    output_dir: Path,
    stdout_path: Path | None = None,
    progress_path: Path | None = None,
) -> dict[str, Any]:
    """Run one insertion/deletion sampling stage in emulated passes.

    Runs blocks of GCMC moves, records the running end-of-pass water counts, and
    applies the running water-count convergence check when early termination is
    allowed (Requirement 3.1). A final trajectory/ghost-state record is always
    emitted so the trajectory and ghost file stay frame-aligned.

    Returns:
        dict[str, Any]: A per-stage summary of the sampling that was performed.
    """

    gcmc.B = float(adams_b)
    gcmc.reset()

    stage_pass_counts: list[int] = []
    stage_passes_done = 0
    next_report = _REPORT_EVERY_PASSES
    next_checkpoint = _CHECKPOINT_EVERY_PASSES
    consecutive_converged = 0
    stopped_by_convergence = False
    last_diagnostics = _convergence_diagnostics([])
    stage_started = time.monotonic()
    _write_progress_snapshot(
        progress_path,
        {
            "schema_version": 1,
            "tool": "grand",
            "stage": stage_name,
            "passes_completed": 0,
            "target_passes": target_passes,
            "summary": f"{stage_name}: 0/{target_passes} passes",
        },
    )

    logger.info(
        "Starting %s stage: Adams B=%.6f, target passes=%d, moves/pass=%d",
        stage_name,
        gcmc.B,
        target_passes,
        _MOVES_PER_PASS,
    )
    if stdout_path is not None:
        _log_stdout(stdout_path, "")
        _log_stdout(stdout_path, f"Starting {stage_name}")
        _log_stdout(stdout_path, f"  Adams B: {gcmc.B:.6f}")
        _log_stdout(stdout_path, f"  Target passes: {target_passes:,}")
        _log_stdout(stdout_path, f"  Moves/pass: {_MOVES_PER_PASS}")

    while stage_passes_done < target_passes:
        block_passes = min(_PASSES_PER_BLOCK, target_passes - stage_passes_done)
        block_moves = block_passes * _MOVES_PER_PASS

        n_before = len(gcmc.Ns)
        gcmc.move(simulation.context, block_moves)
        new_move_counts = np.asarray(gcmc.Ns[n_before:], dtype=int)

        if len(new_move_counts) != block_moves:
            raise GcmcSamplingError(
                f"Expected {block_moves} water-count samples from the sampler, "
                f"received {len(new_move_counts)}."
            )

        block_pass_counts = new_move_counts[_MOVES_PER_PASS - 1 :: _MOVES_PER_PASS]
        if len(block_pass_counts) != block_passes:
            raise GcmcSamplingError("Could not map sampler move history to emulated passes.")

        stage_pass_counts.extend(int(value) for value in block_pass_counts)
        stage_passes_done += block_passes

        if _RELAXATION_STEPS_PER_BLOCK > 0:
            scaled_steps = max(
                1,
                int(round(_RELAXATION_STEPS_PER_BLOCK * block_passes / _PASSES_PER_BLOCK)),
            )
            simulation.step(scaled_steps)

        if stage_passes_done >= next_report:
            gcmc.report(simulation)
            next_report += _REPORT_EVERY_PASSES
            elapsed = max(time.monotonic() - stage_started, 1.0e-9)
            rate = stage_passes_done / elapsed
            remaining = max(0, target_passes - stage_passes_done)
            acceptance = (
                100.0 * gcmc.n_accepted / gcmc.n_moves
                if getattr(gcmc, "n_moves", 0)
                else 0.0
            )
            summary = (
                f"{stage_name}: {stage_passes_done}/{target_passes} passes, "
                f"acceptance={acceptance:.2f}%, water_count={int(gcmc.N)}, "
                f"eta={remaining / rate:.0f}s"
            )
            _write_progress_snapshot(
                progress_path,
                {
                    "schema_version": 1,
                    "tool": "grand",
                    "stage": stage_name,
                    "passes_completed": stage_passes_done,
                    "target_passes": target_passes,
                    "moves": int(getattr(gcmc, "n_moves", 0)),
                    "accepted_moves": int(getattr(gcmc, "n_accepted", 0)),
                    "acceptance_percent": acceptance,
                    "water_count": int(gcmc.N),
                    "elapsed_seconds": elapsed,
                    "passes_per_second": rate,
                    "eta_seconds": remaining / rate,
                    "summary": summary,
                },
            )
            if stdout_path is not None:
                _log_stdout(stdout_path, f"  progress: {summary}")

        if stage_passes_done >= next_checkpoint:
            simulation.saveCheckpoint(str(output_dir / f"{stage_name}_checkpoint.chk"))
            next_checkpoint += _CHECKPOINT_EVERY_PASSES

        if allow_early_termination and stage_passes_done >= _MIN_PRODUCTION_PASSES:
            last_diagnostics = _convergence_diagnostics(stage_pass_counts)
            if last_diagnostics["converged"]:
                consecutive_converged += 1
            else:
                consecutive_converged = 0

            if stage_passes_done % _REPORT_EVERY_PASSES == 0 and last_diagnostics["available"]:
                logger.info(
                    "%s convergence: passes=%d, mean=%.3f, std=%.3f, std_slope=%.3e, "
                    "mean_slope=%.3e, consecutive=%d/%d",
                    stage_name,
                    stage_passes_done,
                    last_diagnostics["window_mean"],
                    last_diagnostics["window_std"],
                    last_diagnostics["std_slope_per_pass"],
                    last_diagnostics["mean_slope_per_pass"],
                    consecutive_converged,
                    _CONSECUTIVE_CONVERGED_CHECKS,
                )
                if stdout_path is not None:
                    _log_stdout(
                        stdout_path,
                        f"  convergence: passes={stage_passes_done:,}, "
                        f"mean={last_diagnostics['window_mean']:.3f}, "
                        f"std={last_diagnostics['window_std']:.3f}, "
                        f"std_slope={last_diagnostics['std_slope_per_pass']:.3e}, "
                        f"mean_slope={last_diagnostics['mean_slope_per_pass']:.3e}, "
                        f"consecutive={consecutive_converged}/{_CONSECUTIVE_CONVERGED_CHECKS}",
                    )

            if consecutive_converged >= _CONSECUTIVE_CONVERGED_CHECKS:
                stopped_by_convergence = True
                logger.info(
                    "Early termination after %d passes: water-number statistics converged.",
                    stage_passes_done,
                )
                if stdout_path is not None:
                    _log_stdout(
                        stdout_path,
                        f"  Early termination after {stage_passes_done:,} passes: "
                        "water-number statistics converged.",
                    )
                break

    # Guarantee a final trajectory/ghost-state record for this stage.
    gcmc.report(simulation)
    elapsed = max(time.monotonic() - stage_started, 1.0e-9)
    _write_progress_snapshot(
        progress_path,
        {
            "schema_version": 1,
            "tool": "grand",
            "stage": stage_name,
            "passes_completed": stage_passes_done,
            "target_passes": target_passes,
            "moves": int(getattr(gcmc, "n_moves", 0)),
            "accepted_moves": int(getattr(gcmc, "n_accepted", 0)),
            "acceptance_percent": (
                100.0 * gcmc.n_accepted / gcmc.n_moves
                if getattr(gcmc, "n_moves", 0)
                else 0.0
            ),
            "water_count": int(gcmc.N),
            "elapsed_seconds": elapsed,
            "passes_per_second": stage_passes_done / elapsed,
            "eta_seconds": 0.0,
            "summary": f"{stage_name} complete after {stage_passes_done} passes",
        },
    )

    if stage_pass_counts:
        mean_n = float(np.mean(stage_pass_counts))
        std_n = float(np.std(stage_pass_counts, ddof=1)) if len(stage_pass_counts) > 1 else 0.0
    else:
        mean_n = float("nan")
        std_n = float("nan")

    return {
        "stage": stage_name,
        "passes_completed": stage_passes_done,
        "target_passes": target_passes,
        "moves": int(getattr(gcmc, "n_moves", 0)),
        "accepted_moves": int(getattr(gcmc, "n_accepted", 0)),
        "acceptance_percent": (
            100.0 * gcmc.n_accepted / gcmc.n_moves if getattr(gcmc, "n_moves", 0) else 0.0
        ),
        "final_water_count": int(gcmc.N),
        "mean_pass_water_count": mean_n,
        "std_pass_water_count": std_n,
        "adams_b": float(gcmc.B),
        "stopped_by_convergence": stopped_by_convergence,
        "convergence": last_diagnostics,
    }


# ---------------------------------------------------------------------------
# Trajectory finalization and post-processing
# ---------------------------------------------------------------------------


def _close_dcd_reporter(gcmc: Any, dcd_path: Path) -> None:
    """Close the sampler's trajectory reporter and validate the file header.

    The trajectory backend does not expose a flush, so the on-disk data may not
    be readable until the reporter is closed. Relying on interpreter shutdown is
    unsafe when the same process immediately reads the trajectory back.
    """

    reporter = getattr(gcmc, "dcd", None)
    if reporter is None:
        return

    close_method = getattr(reporter, "close", None)
    if callable(close_method):
        close_method()
    else:
        trajectory_file = getattr(reporter, "_traj_file", None)
        backend_close = getattr(trajectory_file, "close", None)
        if not callable(backend_close):
            raise GcmcSamplingError("Could not close the sampler's trajectory reporter.")
        backend_close()

    # Prevent accidental reports after the writer has been closed.
    gcmc.dcd = None

    if not dcd_path.exists():
        raise GcmcSamplingError(
            f"Trajectory reporter closed, but the file does not exist: {dcd_path}"
        )

    # Best-effort directory metadata sync before readback.
    try:
        directory_fd = os.open(str(dcd_path.parent), os.O_RDONLY)
        try:
            os.fsync(directory_fd)
        finally:
            os.close(directory_fd)
    except OSError:
        pass

    size_bytes = int(dcd_path.stat().st_size)
    if size_bytes < 100:
        raise GcmcSamplingError(
            f"Raw trajectory is too small to contain a valid header: {size_bytes} bytes."
        )

    with dcd_path.open("rb") as handle:
        prefix = handle.read(12)
    if len(prefix) < 12:
        raise GcmcSamplingError(f"Could not read a complete trajectory header from {dcd_path}.")

    record_little = struct.unpack("<i", prefix[:4])[0]
    record_big = struct.unpack(">i", prefix[:4])[0]
    signature = prefix[4:8]
    valid_record = record_little in {84, 164} or record_big in {84, 164}
    valid_signature = signature in {b"CORD", b"VELD"}
    if not (valid_record and valid_signature):
        raise GcmcSamplingError(
            f"Raw trajectory has an invalid header after the reporter was closed: {dcd_path}."
        )


def _shift_ghost_waters(trajectory: Any, ghost_rows: list[set[int]], *, np_module: Any) -> Any:
    """Shift inactive ghost waters out of view using exact residue indices."""

    if trajectory.n_frames != len(ghost_rows):
        raise ValueError(
            f"Trajectory has {trajectory.n_frames} frames but the ghost file "
            f"contains {len(ghost_rows)} rows."
        )
    if trajectory.unitcell_lengths is None:
        raise ValueError("Cannot shift ghost waters without trajectory unit-cell lengths.")

    residues = list(trajectory.topology.residues)
    n_residues = len(residues)
    residue_atom_indices = [
        np_module.asarray([atom.index for atom in residue.atoms], dtype=int) for residue in residues
    ]

    shifted = trajectory[:]
    for frame_index, ghost_residue_indices in enumerate(ghost_rows):
        box_lengths = shifted.unitcell_lengths[frame_index]
        if not np_module.all(np_module.isfinite(box_lengths)) or np_module.any(box_lengths <= 0.0):
            raise ValueError(f"Invalid unit-cell lengths in frame {frame_index}: {box_lengths}")
        for residue_index in sorted(ghost_residue_indices):
            if residue_index < 0 or residue_index >= n_residues:
                raise IndexError(
                    f"Ghost residue index {residue_index} in frame {frame_index} is "
                    f"outside topology range 0..{n_residues - 1}."
                )
            atom_indices = residue_atom_indices[residue_index]
            shifted.xyz[frame_index, atom_indices, :] += 5.0 * box_lengths
    return shifted


def _write_active_structure(
    simulation: Any,
    topology: Any,
    gcmc: Any,
    output_path: Path,
    *,
    app: Any,
) -> int:
    """Write the hydrated complex with inactive ghost waters removed.

    Returns:
        int: The number of ghost-water residues that were removed.
    """

    state = simulation.context.getState(getPositions=True, enforcePeriodicBox=False)
    gcmc.updateGCMCSphere(state)
    ghost_residue_indices = {int(value) for value in gcmc.getWaterStatusResids(0)}

    topology_residues = list(topology.residues())
    invalid = sorted(
        index for index in ghost_residue_indices if index < 0 or index >= len(topology_residues)
    )
    if invalid:
        raise GcmcSamplingError(
            f"Sampler reported ghost residue indices outside the topology: {invalid[:20]}"
        )

    modeller = app.Modeller(topology, state.getPositions())
    modeller_residues = list(modeller.topology.residues())
    residues_to_delete = [modeller_residues[index] for index in sorted(ghost_residue_indices)]
    if residues_to_delete:
        modeller.delete(residues_to_delete)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w") as handle:
        app.PDBFile.writeFile(modeller.topology, modeller.positions, handle, keepIds=False)

    if not output_path.exists() or output_path.stat().st_size == 0:
        raise GcmcSamplingError(f"Hydrated-complex PDB was not written: {output_path}")
    return len(ghost_residue_indices)


def _postprocess_trajectory(
    *,
    raw_trajectory_path: Path,
    ghost_rows: list[set[int]],
    topology: Any,
    ligand_resname: str,
    output_trajectory_path: Path,
    md: Any,
    grand: Any,
    np_module: Any,
) -> None:
    """Recenter on the ligand, align to protein C-alpha atoms, and shift ghosts.

    Writes the processed trajectory to ``output_trajectory_path``. Raises on any
    failure; the caller treats a failure as non-fatal (Requirement 3.4).
    """

    md_topology = md.Topology.from_openmm(topology)
    raw_trajectory = md.load(
        str(raw_trajectory_path), top=md_topology, discard_overlapping_frames=False
    )
    if raw_trajectory.n_frames < 1:
        raise GcmcSamplingError("The raw trajectory contains no frames.")
    if raw_trajectory.unitcell_lengths is None:
        raise GcmcSamplingError("The raw trajectory has no periodic unit-cell lengths.")

    validate_ghost_rows_match_frames(ghost_rows, int(raw_trajectory.n_frames))

    from ..protein_states import PROTEIN_NAMES
    from .imaging import BondedImager, box_lengths, representative_rotation

    trajectory = raw_trajectory[:]
    atoms = list(md_topology.atoms)
    ligand_residues = [r for r in md_topology.residues if r.name == ligand_resname]
    if len(ligand_residues) != 1:
        raise GcmcSamplingError(
            f"Expected exactly one ligand residue named {ligand_resname!r}, "
            f"found {len(ligand_residues)}."
        )
    ligand_atoms = list(ligand_residues[0].atoms)
    heavy = {a.index for a in atoms if _atom_element_symbol(a).upper() not in {"H", "D"}}
    ligand_heavy = [a.index for a in ligand_atoms if a.index in heavy]
    if not ligand_heavy:
        raise GcmcSamplingError("Ligand has no heavy atoms for imaging.")
    anchor = ligand_heavy[0]
    pairs = [(a.index, b.index) for a, b in md_topology.bonds]
    imager = BondedImager(range(len(atoms)), pairs, heavy)
    ligand_imager = BondedImager([a.index for a in ligand_atoms], pairs, heavy)
    for index in range(trajectory.n_frames):
        lengths = box_lengths(raw_trajectory.unitcell_vectors[index])
        raw = raw_trajectory.xyz[index]
        whole_ligand = ligand_imager.image(raw, lengths, raw[anchor], anchor_index=anchor)
        center = whole_ligand[ligand_heavy].mean(axis=0)
        trajectory.xyz[index] = imager.image(raw, lengths, center, anchor_index=anchor)
    trajectory = _shift_ghost_waters(trajectory, ghost_rows, np_module=np_module)
    protein_ca = [
        a.index for a in atoms
        if a.residue.name in PROTEIN_NAMES
        and a.residue.name != ligand_resname and a.name == "CA"
    ]
    if len(protein_ca) < 3:
        raise GcmcSamplingError("Fewer than three protein C-alpha atoms available for alignment.")
    for index in range(trajectory.n_frames):
        coords = trajectory.xyz[index, protein_ca].astype(float)
        if np_module.linalg.matrix_rank(coords - coords.mean(axis=0), tol=1e-6) < 2:
            raise GcmcSamplingError(f"Insufficient independent C-alpha geometry in frame {index}.")
    aligned = trajectory.superpose(trajectory, atom_indices=protein_ca)
    solute = {
        a.index for a in atoms
        if a.residue.name in PROTEIN_NAMES or a.residue.name == ligand_resname
    }
    solute_pairs = [(a, b) for a, b in pairs if a in solute and b in solute]
    labels = [f"{a.residue.name}:{a.residue.index}:{a.name}" for a in atoms]
    for index in range(aligned.n_frames):
        representative_rotation(
            raw_trajectory.xyz[index].astype(float), aligned.xyz[index].astype(float),
            box_lengths(raw_trajectory.unitcell_vectors[index]), solute_pairs,
            labels=labels, context=f"raw frame {index}, view frame {index};",
        )
    output_trajectory_path.parent.mkdir(parents=True, exist_ok=True)
    # The Kabsch fit rotates coordinates but not the periodic vectors; drop the
    # now-stale cell so downstream viewers do not rewrap the aligned structure.
    aligned.unitcell_vectors = None
    aligned.save_dcd(str(output_trajectory_path), force_overwrite=True)

    # Validate the serialized view as well: DCD stores single-precision positions.
    for index, persisted in enumerate(
        md.iterload(str(output_trajectory_path), top=md_topology, chunk=1)
    ):
        representative_rotation(
            raw_trajectory.xyz[index].astype(float), persisted.xyz[0].astype(float),
            box_lengths(raw_trajectory.unitcell_vectors[index]), solute_pairs,
            labels=labels, context=f"raw frame {index}, view frame {index};",
        )

    if not output_trajectory_path.exists() or output_trajectory_path.stat().st_size == 0:
        raise GcmcSamplingError(f"Alignment did not produce a non-empty trajectory: {output_trajectory_path}")


# ---------------------------------------------------------------------------
# Input preparation
# ---------------------------------------------------------------------------


def _load_one_ligand(path: Path, *, Molecule: Any) -> Any:
    """Load exactly one 3D molecule from an SDF ligand template."""

    molecules = Molecule.from_file(str(path), file_format="sdf", allow_undefined_stereo=False)
    if not isinstance(molecules, list):
        ligand = molecules
    else:
        if len(molecules) != 1:
            raise ValueError(f"Expected exactly one molecule in {path}, found {len(molecules)}.")
        ligand = molecules[0]
    if ligand.conformers is None or len(ligand.conformers) == 0:
        raise ValueError(f"{path} does not contain 3D coordinates; a bound-pose conformer is required.")
    return ligand


def _prepare_complex(config: Any, output_dir: Path, runtime: dict[str, Any]) -> dict[str, Any]:
    """Prepare the input complex for GCMC sampling.

    Binds template chemistry to the complex ligand pose, adds missing ligand
    hydrogens and preserves supplied protein states, then builds the system and
    solvates with padding and ionic strength, adds ghost waters, restrains solute
    heavy atoms, and defines the ligand-centred sampling sphere (Requirement 3.1).

    Returns:
        dict[str, Any]: The prepared ``system``, ``topology``, ``positions``,
        ghost residue ids, sphere reference atoms, the parameterized ``ligand``,
        and the topology reference PDB path.

    Raises:
        GcmcPreparationError: If any preparation step fails before sampling.
    """

    app = runtime["app"]
    unit = runtime["unit"]
    grand = runtime["grand"]
    Molecule = runtime["Molecule"]
    to_openmm = runtime["to_openmm"]
    SystemGenerator = runtime["SystemGenerator"]

    ligand_resname = config.ligand_resname

    try:
        from ..structure_contract import read_pdb, write_pdb_subset, write_record
        from .topology import write_topology
        from ..protein_states import ProteinStateRecord, plan_protein_states, validate_heavy_inventory
        from ..protein_links import ProteinLinkRecord, detect_protein_links, apply_protein_links, validate_protein_links
        from ..protein_handoff import export_residue_mapping, remap_protein_records, add_preserved_protein_hydrogens

        input_identity = read_pdb(config.complex_pdb_path,
                                  report_path=output_dir / "input_structure.validation.json")
        write_record(output_dir / "input_structure.identity.json", input_identity.manifest())
        normalized_input = output_dir / "input_complex.pdb"
        export = write_pdb_subset(input_identity, normalized_input, list(range(len(input_identity.atoms))),
                                 preserve_box=True)
        if config.protein_states_path is not None:
            protein_states = ProteinStateRecord.model_validate_json(config.protein_states_path.read_text())
            protein_links = ProteinLinkRecord.model_validate_json(config.protein_links_path.read_text())
            if (protein_states.output_sha256 or protein_states.source_sha256) != input_identity.source_sha256:
                raise ValueError("Protein-state record checksum does not match GRAND input complex")
            validate_heavy_inventory(input_identity, protein_states)
            validate_protein_links(input_identity, protein_links)
        else:
            protein_links = detect_protein_links(input_identity)
            protein_states = plan_protein_states(input_identity, states=config.residue_states,
                disulfide_residues=protein_links.disulfide_residue_indices(), ph=config.ph)
        protein_states, protein_links = remap_protein_records(protein_states, protein_links,
            export_residue_mapping(input_identity.residues, read_pdb(normalized_input), export))
        complex_pdb = app.PDBFile(str(normalized_input))
        apply_protein_links(complex_pdb.topology, protein_links)

        pdb_ligand_residues = [
            residue
            for residue in complex_pdb.topology.residues()
            if residue.name == ligand_resname
        ]
        if len(pdb_ligand_residues) != 1:
            raise ValueError(
                f"Expected exactly one residue named {ligand_resname!r} in the complex, "
                f"found {len(pdb_ligand_residues)}."
            )
        pdb_ligand_residue = pdb_ligand_residues[0]
        ligand_residue_number = pdb_ligand_residue.id or "1"
        ligand_chain_id = pdb_ligand_residue.chain.id or "L"

        from ..ligand_chemistry import map_ligand_molecule
        from ..ligand_pose import resolve_ligand

        authoritative_ligand, ligand_evidence = resolve_ligand(
            config.ligand_template_sdf, input_identity, ligand_resname, output_dir,
            atom_map_path=getattr(config, "ligand_atom_map_path", None))
        try:
            ligand = Molecule.from_rdkit(authoritative_ligand,
                allow_undefined_stereo=False, hydrogens_are_explicit=True)
            imported_to_template = map_ligand_molecule(authoritative_ligand, ligand.to_rdkit())
        except Exception as error:
            ligand_evidence.update(status="failed", stage="importer_validation",
                                   error=f"{type(error).__name__}: {error}")
            write_record(output_dir / "ligand_binding.json", ligand_evidence)
            raise
        write_record(output_dir / "ligand_input.validation.json", ligand_evidence)

        # Attach residue metadata to the resolved ligand.
        ligand.name = ligand_resname
        ligand.generate_unique_atom_names()
        for atom in ligand.atoms:
            atom.metadata["residue_name"] = ligand_resname
            atom.metadata["residue_number"] = str(ligand_residue_number)
            atom.metadata["chain_id"] = str(ligand_chain_id)

        forcefield_kwargs = {"constraints": app.HBonds, "rigidWater": True, "removeCMMotion": False}
        cutoff = config.nonbonded_cutoff_nm * unit.nanometer
        switch_distance = max(config.nonbonded_cutoff_nm - _SWITCH_MARGIN_NM, 0.0) * unit.nanometer
        periodic_forcefield_kwargs = {
            "nonbondedMethod": app.PME,
            "nonbondedCutoff": cutoff,
            "switchDistance": switch_distance,
        }
        system_generator = _initialize_system_generator(
            SystemGenerator,
            forcefields=[_PROTEIN_FORCEFIELD, _WATER_FORCEFIELD, _ION_FORCEFIELD],
            small_molecule_forcefield=_SMALL_MOLECULE_FORCEFIELD,
            molecules=[ligand],
            forcefield_kwargs=forcefield_kwargs,
            periodic_forcefield_kwargs=periodic_forcefield_kwargs,
            cache=str(output_dir / _PARAMETER_CACHE_FILENAME),
        )

        # Replace the PDB ligand with resolved chemistry in the original bound pose.
        modeller = app.Modeller(complex_pdb.topology, complex_pdb.positions)
        modeller.delete([pdb_ligand_residue])
        ligand_topology = ligand.to_topology().to_openmm(ensure_unique_atom_names="residues")
        ligand_positions = to_openmm(ligand.conformers[0])
        modeller.add(ligand_topology, ligand_positions)

        # Restore known links before explicitly pinned hydrogen placement.
        add_preserved_protein_hydrogens(modeller, system_generator.forcefield, protein_states, protein_links)
        write_record(output_dir / "protein_states.json", protein_states)
        write_record(output_dir / "protein_links.json", protein_links)

        # Add bulk solvent.
        modeller.addSolvent(
            system_generator.forcefield,
            model="tip3p",
            padding=config.padding_nm * unit.nanometer,
            ionicStrength=config.ionic_strength_molar * unit.molar,
            neutralize=True,
        )
        if modeller.topology.getPeriodicBoxVectors() is None:
            raise ValueError("The prepared system has no periodic box after solvation.")

        with (output_dir / _PREPARED_COMPLEX_FILENAME).open("w") as handle:
            app.PDBFile.writeFile(modeller.topology, modeller.positions, handle, keepIds=True)

        # Add ghost waters for GCMC insertion/deletion.
        topology, positions, ghost_residue_ids = grand.utils.add_ghosts(
            modeller.topology,
            modeller.positions,
            n=config.n_ghost_waters,
            pdb=str(output_dir / _GHOST_COMPLEX_FILENAME),
        )

        # Trajectory indices and connectivity must not depend on fixed-width PDB IDs.
        topology_reference_path = output_dir / _TOPOLOGY_FILENAME
        write_topology(topology, topology_reference_path,
                       source_identity_path="input_complex.identity.json",
                       protein_states=protein_states, protein_links=protein_links,
                       ligand_template_sha256=ligand_evidence["template_sha256"],
                       resolved_ligand_path=output_dir / "resolved_ligand.sdf",
                       ligand_binding_path=output_dir / "ligand_binding.json",
                       ligand_atom_mapping={
                           atom.index: imported_to_template[next(i for i, original in enumerate(ligand.atoms) if original.name == atom.name)]
                           for residue in topology.residues() if residue.name == ligand_resname
                           for atom in residue.atoms()
                       })
        # This compatibility artifact is for viewing only; it can wrap identifiers.
        with (output_dir / "gcmc_topology.pdb").open("w") as handle:
            app.PDBFile.writeFile(topology, positions, handle, keepIds=False)

        # Define the ligand-centred sampling sphere reference atoms.
        final_ligand_residues = [
            residue for residue in topology.residues() if residue.name == ligand_resname
        ]
        if len(final_ligand_residues) != 1:
            raise ValueError(
                f"Expected one {ligand_resname!r} residue after preparation, "
                f"found {len(final_ligand_residues)}."
            )
        final_ligand_residue = final_ligand_residues[0]
        reference_atoms = [
            {"name": atom.name, "resname": final_ligand_residue.name, "resid": final_ligand_residue.id}
            for atom in final_ligand_residue.atoms()
            if not _is_hydrogen(atom)
        ]
        if not reference_atoms:
            raise ValueError("No ligand heavy atoms were found to centre the sampling sphere.")

        system = system_generator.create_system(topology, molecules=[ligand])
        restrained = _add_solute_heavy_atom_restraints(
            system, topology, positions, openmm=runtime["openmm"], unit=unit, ligand_resname=ligand_resname
        )
        logger.info("Added positional restraints to %d solute heavy atoms.", restrained)
    except Exception as exc:  # noqa: BLE001
        raise GcmcPreparationError(
            f"Input-complex preparation failed before GCMC sampling began: "
            f"{type(exc).__name__}: {exc}"
        ) from exc

    return {
        "system": system,
        "topology": topology,
        "positions": positions,
        "ghost_residue_ids": ghost_residue_ids,
        "reference_atoms": reference_atoms,
        "ligand": ligand,
        "topology_reference_path": topology_reference_path,
        "input_sha256": {"complex": input_identity.source_sha256,
                         "ligand_template": ligand_evidence["template_sha256"]},
    }


def _initialize_system_generator(factory: Any, **kwargs: Any) -> Any:
    """Construct one SystemGenerator after serialized force-field discovery.

    OpenMM populates its process-global force-field search directories on the
    first ForceField construction.  During local Inducia fan-out, multiple
    GRAND workflows share a process and can otherwise observe that directory
    list before third-party entry-point discovery has completed.
    """
    with _SYSTEM_GENERATOR_INITIALIZATION_LOCK:
        return factory(**kwargs)


def _build_platform(openmm: Any) -> tuple[Any, dict[str, str]]:
    """Select the best available compute platform, falling back to CPU."""

    for name in _PREFERRED_PLATFORMS:
        try:
            platform = openmm.Platform.getPlatformByName(name)
        except Exception:  # noqa: BLE001
            continue
        properties: dict[str, str] = {}
        if name in {"CUDA", "OpenCL"}:
            properties["Precision"] = _GPU_PRECISION
            properties["DeviceIndex"] = _GPU_DEVICE_INDEX
            if name == "CUDA":
                properties["UseBlockingSync"] = "false"
        logger.info("Using compute platform: %s", name)
        return platform, properties
    raise GcmcSamplingError("No usable compute platform is available.")


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------


def run_gcmc_stage(
    config: Any,
    output_dir: Path,
    stdout_path: Path,
    progress_path: Path | None = None,
) -> GcmcStageResult:
    """Run the GCMC water-sampling stage.

    Prepares the input complex, runs GCMC insertion/deletion sampling in a
    ligand-centred sphere, writes the final-state checkpoint before any
    trajectory readback, then produces the trajectory, the per-frame ghost-water
    state file, and the hydrated-complex structure. Trajectory post-processing is
    non-strict: a failure is recorded in the stage summary while the checkpoint
    and trajectory are preserved (Requirement 3.1-3.5, 3.7).

    Args:
        config: The validated ``GrandConfig`` providing sampling parameters and
            output filenames.
        output_dir: Directory that receives all stage outputs.
        stdout_path: Path to the run stdout log (reserved for progress output).

    Returns:
        GcmcStageResult: The produced output paths, the trajectory frame count,
        the sampling-success flag, and any non-fatal post-processing error.

    Raises:
        GcmcRuntimeDependencyError: If the GCMC runtime dependencies are missing.
        GcmcPreparationError: If input-complex preparation fails before sampling.
        GcmcSamplingError: If sampling cannot produce a readable trajectory with
            at least one frame.
    """

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    trajectory_path = output_dir / config.trajectory_filename
    ghost_water_path = output_dir / config.ghost_water_filename
    checkpoint_path = output_dir / config.checkpoint_filename
    hydrated_complex_path = output_dir / config.hydrated_complex_filename
    summary_path = output_dir / config.gcmc_summary_filename
    raw_trajectory_path = output_dir / _RAW_TRAJECTORY_FILENAME
    raw_ghost_path = output_dir / _RAW_GHOST_FILENAME

    logger.info("Importing GCMC sampling runtime.")
    runtime = _import_gcmc_runtime()
    openmm = runtime["openmm"]
    app = runtime["app"]
    unit = runtime["unit"]
    md = runtime["md"]
    grand = runtime["grand"]
    BAOABIntegrator = runtime["BAOABIntegrator"]

    logger.info("Preparing input complex for GCMC sampling.")
    prepared = _prepare_complex(config, output_dir, runtime)
    _log_stdout(stdout_path, "")
    _log_stdout(stdout_path, "Preparing input complex for GCMC sampling...")
    _write_progress_snapshot(
        progress_path,
        {
            "schema_version": 1,
            "tool": "grand",
            "stage": "preparation",
            "summary": "preparing the solvated GCMC system",
        },
    )
    _log_stdout(stdout_path, f"  complex: {config.complex_pdb_path}")
    _log_stdout(stdout_path, f"  ligand template: {config.ligand_template_sdf}")
    _log_stdout(stdout_path, f"  ligand residue name: {config.ligand_resname}")
    system = prepared["system"]
    topology = prepared["topology"]
    positions = prepared["positions"]
    ghost_residue_ids = prepared["ghost_residue_ids"]
    reference_atoms = prepared["reference_atoms"]
    topology_reference_path = prepared["topology_reference_path"]

    # Chemical-potential schedule and Adams B values for both stages.
    temperature = config.temperature_kelvin * unit.kelvin
    sphere_radius = config.sphere_radius_angstrom * unit.angstrom
    standard_volume = _STANDARD_WATER_VOLUME_ANGSTROM3 * unit.angstrom ** 3
    production_mu = _PRODUCTION_MU_KCAL_PER_MOL * unit.kilocalorie_per_mole
    initial_mu = production_mu + _INITIAL_LOADING_OFFSET_KCAL_PER_MOL * unit.kilocalorie_per_mole
    initial_b = _compute_adams_b(initial_mu, temperature, sphere_radius, standard_volume, unit=unit)
    production_b = _compute_adams_b(
        production_mu, temperature, sphere_radius, standard_volume, unit=unit
    )

    logger.info(
        "Sampling sphere radius=%.2f angstrom, initialization passes=%d, max production passes=%d",
        config.sphere_radius_angstrom,
        config.initialization_passes,
        config.max_production_passes,
    )

    # Write the protocol summary to stdout.log.
    _log_stdout(stdout_path, "")
    _log_stdout(stdout_path, "GCMC water-sampling protocol:")
    _log_stdout(stdout_path, f"  sphere radius: {config.sphere_radius_angstrom:.2f} angstrom")
    _log_stdout(stdout_path, f"  nonbonded cutoff: {config.nonbonded_cutoff_nm:.2f} nm")
    _log_stdout(stdout_path, f"  temperature: {config.temperature_kelvin:.1f} K")
    _log_stdout(stdout_path, f"  n ghost waters: {config.n_ghost_waters}")
    _log_stdout(stdout_path, f"  initialization Adams B: {initial_b:.6f}")
    _log_stdout(stdout_path, f"  production Adams B: {production_b:.6f}")
    _log_stdout(stdout_path, f"  initialization passes: {config.initialization_passes:,}")
    _log_stdout(stdout_path, f"  maximum production passes: {config.max_production_passes:,}")
    _log_stdout(stdout_path, f"  moves per pass: {_MOVES_PER_PASS}")

    gcmc = grand.samplers.StandardGCMCSphereSampler(
        system=system,
        topology=topology,
        temperature=temperature,
        excessChemicalPotential=production_mu,
        standardVolume=standard_volume,
        referenceAtoms=reference_atoms,
        sphereRadius=sphere_radius,
        ghostFile=str(raw_ghost_path),
        log=str(output_dir / _ENGINE_LOG_FILENAME),
        dcd=str(raw_trajectory_path),
        rst=None,
        overwrite=True,
    )

    integrator = BAOABIntegrator(temperature, _FRICTION_PER_PS / unit.picosecond, _TIME_STEP_PS * unit.picoseconds)
    platform, platform_properties = _build_platform(openmm)
    simulation = app.Simulation(topology, system, integrator, platform, platform_properties)
    simulation.context.setPositions(positions)
    box_vectors = topology.getPeriodicBoxVectors()
    if box_vectors is None:
        raise GcmcSamplingError("Periodic box vectors are missing after preparation.")
    simulation.context.setPeriodicBoxVectors(*box_vectors)

    # Initialize sampler, clear the pocket, and relax the restrained system.
    gcmc.initialise(simulation.context, ghost_residue_ids)
    if _EMPTY_REGION_AT_START:
        gcmc.deleteWatersInGCMCSphere()
    logger.info("Minimizing restrained solvated system.")
    _log_stdout(stdout_path, "")
    _log_stdout(stdout_path, "Minimizing restrained solvated system...")
    simulation.minimizeEnergy(maxIterations=5000)
    _set_velocities_to_temperature(simulation.context, temperature, _VELOCITY_SEED)

    logger.info("Running GCMC initialization stage.")
    initialization_summary = _run_sampling_stage(
        stage_name="initialization",
        target_passes=config.initialization_passes,
        adams_b=initial_b,
        simulation=simulation,
        gcmc=gcmc,
        allow_early_termination=False,
        output_dir=output_dir,
        stdout_path=stdout_path,
        progress_path=progress_path,
    )
    logger.info("Running GCMC production stage.")
    production_summary = _run_sampling_stage(
        stage_name="production",
        target_passes=config.max_production_passes,
        adams_b=production_b,
        simulation=simulation,
        gcmc=gcmc,
        allow_early_termination=True,
        output_dir=output_dir,
        stdout_path=stdout_path,
        progress_path=progress_path,
    )

    # Secure the completed simulation state BEFORE any trajectory readback or
    # post-processing (Requirement 3.3).
    logger.info("Writing final-state checkpoint before trajectory readback.")
    _write_progress_snapshot(
        progress_path,
        {
            "schema_version": 1,
            "tool": "grand",
            "stage": "postprocessing",
            "summary": "writing checkpoint and selecting a representative complex",
        },
    )
    simulation.saveCheckpoint(str(checkpoint_path))
    if not checkpoint_path.exists() or checkpoint_path.stat().st_size == 0:
        raise GcmcSamplingError(f"Final checkpoint was not written: {checkpoint_path}")

    # Finalize and validate the raw trajectory before reading it back.
    _close_dcd_reporter(gcmc, raw_trajectory_path)

    # Read the sampler ghost rows and re-write them through the shared writer so
    # the produced ghost file has exactly one row per frame (Requirement 3.2).
    ghost_rows = read_ghost_water_file(raw_ghost_path)
    write_ghost_water_file(ghost_water_path, [set(row) for row in ghost_rows])

    # Read the raw trajectory back to confirm at least one frame exists.
    md_topology = md.Topology.from_openmm(topology)
    raw_trajectory = md.load(
        str(raw_trajectory_path), top=md_topology, discard_overlapping_frames=False
    )
    n_frames = int(raw_trajectory.n_frames)
    if n_frames < 1:
        raise GcmcSamplingError("The finalized trajectory contains no frames.")
    validate_ghost_rows_match_frames(ghost_rows, n_frames)
    logger.info("GCMC sampling produced %d trajectory frames.", n_frames)

    # Write the hydrated-complex structure (with inactive ghost waters removed).
    hydrated_error: str | None = None
    try:
        removed = _write_active_structure(simulation, topology, gcmc, hydrated_complex_path, app=app)
        logger.info("Wrote hydrated complex (%d inactive ghost residues removed).", removed)
    except Exception:  # noqa: BLE001
        hydrated_error = traceback.format_exc()
        logger.warning("Hydrated-complex structure could not be written; run continues.")

    # Non-strict trajectory post-processing (Requirement 3.4).
    postprocessing_error: str | None = None
    try:
        logger.info("Post-processing trajectory (recenter, align, shift ghosts).")
        _postprocess_trajectory(
            raw_trajectory_path=raw_trajectory_path,
            ghost_rows=ghost_rows,
            topology=topology,
            ligand_resname=config.ligand_resname,
            output_trajectory_path=trajectory_path,
            md=md,
            grand=grand,
            np_module=np,
        )
    except Exception:  # noqa: BLE001
        postprocessing_error = traceback.format_exc()
        logger.warning(
            "Trajectory post-processing failed; preserving checkpoint and raw trajectory."
        )
        # Preserve a usable trajectory at the configured path by falling back to
        # the validated raw trajectory.
        try:
            raw_trajectory.save_dcd(str(trajectory_path), force_overwrite=True)
        except Exception:  # noqa: BLE001
            logger.warning("Could not copy the raw trajectory to the output trajectory path.")

    from .archive import write_periodic_archive
    from .pocket import SphereDefinition

    archive_path = output_dir / "periodic_archive.json"
    write_periodic_archive(
        archive_path, raw_path=raw_trajectory_path, view_path=trajectory_path,
        topology_path=topology_reference_path, ghost_path=ghost_water_path,
        raw_trajectory=raw_trajectory,
        sphere=SphereDefinition(reference_atom_indices=list(gcmc.ref_atoms),
                                radius_angstrom=config.sphere_radius_angstrom),
        aligned=postprocessing_error is None,
    )
    sampling_succeeded = True
    summary = {
        "schema_version": 1,
        "sampling_succeeded": sampling_succeeded,
        "scientific_preparation_policy_version": 1,
        "input_sha256": prepared["input_sha256"],
        "software": software_provenance([Path(__file__), Path(__file__).with_name("imaging.py"), Path(__file__).parents[1] / "ligand_binding.py", Path(__file__).parents[1] / "ligand_pose.py"]),
        "n_frames": n_frames,
        "sphere_radius_angstrom": config.sphere_radius_angstrom,
        "nonbonded_cutoff_nm": config.nonbonded_cutoff_nm,
        "temperature_kelvin": config.temperature_kelvin,
        "initialization_passes": config.initialization_passes,
        "max_production_passes": config.max_production_passes,
        "moves_per_pass": _MOVES_PER_PASS,
        "initialization": initialization_summary,
        "production": production_summary,
        "postprocessing_error": postprocessing_error,
        "hydrated_complex_error": hydrated_error,
        "outputs": {
            "trajectory": str(trajectory_path),
            "raw_trajectory": str(raw_trajectory_path),
            "ghost_water": str(ghost_water_path),
            "checkpoint": str(checkpoint_path),
            "hydrated_complex": (str(hydrated_complex_path) if hydrated_error is None else None),
            "topology": str(topology_reference_path),
        },
    }
    write_json(summary_path, summary)
    logger.info("Wrote GCMC stage summary: %s", summary_path)

    # Write the final output report to stdout.log.
    _log_stdout(stdout_path, "")
    _log_stdout(stdout_path, "Finished GCMC water sampling.")
    _log_stdout(stdout_path, f"  Final checkpoint: {checkpoint_path}")
    _log_stdout(stdout_path, f"  Topology: {topology_reference_path}")
    _log_stdout(stdout_path, f"  Raw trajectory: {raw_trajectory_path} ({n_frames} validated frames)")
    _log_stdout(stdout_path, f"  Ghost water file: {ghost_water_path}")
    if hydrated_error is None:
        _log_stdout(stdout_path, f"  Hydrated complex: {hydrated_complex_path}")
    else:
        _log_stdout(stdout_path, "  Hydrated complex: FAILED")
    if postprocessing_error is None:
        _log_stdout(stdout_path, f"  Aligned trajectory: {trajectory_path}")
    else:
        _log_stdout(stdout_path, "  Aligned trajectory: FAILED (raw trajectory preserved)")
    _log_stdout(stdout_path, f"  Stage summary: {summary_path}")
    _write_progress_snapshot(
        progress_path,
        {
            "schema_version": 1,
            "tool": "grand",
            "stage": "completed",
            "summary": f"completed with {n_frames} trajectory frame(s)",
            "n_frames": n_frames,
        },
    )

    return GcmcStageResult(
        trajectory_path=trajectory_path,
        ghost_water_path=ghost_water_path,
        checkpoint_path=checkpoint_path,
        hydrated_complex_path=hydrated_complex_path,
        topology_path=topology_reference_path,
        summary_path=summary_path,
        n_frames=n_frames,
        sampling_succeeded=sampling_succeeded,
        postprocessing_error=postprocessing_error,
        raw_trajectory_path=raw_trajectory_path,
        archive_path=archive_path,
    )


__all__ = [
    "GcmcStageResult",
    "GcmcRuntimeDependencyError",
    "GcmcPreparationError",
    "GcmcSamplingError",
    "run_gcmc_stage",
]

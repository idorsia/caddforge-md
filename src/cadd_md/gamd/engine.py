"""NPT volume calibration and checkpointed, strictly NVT GaMD execution."""

from __future__ import annotations

import csv
import hashlib
import json
import logging
import time
import uuid
from pathlib import Path
from typing import Any

import numpy as np
from caddforge.core.progress import StageProgress

from .checkpoints import commit_checkpoint
from .config import GaMDConfig
from .preparation import PreparedSystem, atomic_json
from .science import dual_bias, parameter_record, parameters, stream_seed

logger = logging.getLogger(__name__)


def _progress(
    config: GaMDConfig, stage: str, total: int, out: Path | None,
    *, initial: int = 0, **details: Any,
) -> StageProgress:
    def snapshot(record: dict[str, Any]) -> None:
        record.update(
            simulated_ns=record["current"] * config.timestep_fs / 1e6,
            target_ns=record["total"] * config.timestep_fs / 1e6,
            ns_per_day=record["rate_per_second"] * config.timestep_fs / 1e6 * 86400,
        )
        atomic_json(out / "progress.json", record)

    logger.info("Entering %s: target duration %.6g ns", stage, total * config.timestep_fs / 1e6)
    return StageProgress(
        stage, total, initial=initial, logger=logger,
        interval_seconds=config.progress_update_interval_seconds,
        on_update=snapshot if out is not None else None, **details,
    )


def _advance(simulation: Any, steps: int, progress: StageProgress) -> None:
    """Keep stage progress responsive without changing physical durations."""
    while steps:
        count = min(1000, steps)
        simulation.step(count)
        progress.update(
            progress.current + count,
            measurement_timeout_seconds=max(90, progress.interval * 3),
            measured_elapsed_seconds=max(1e-9, time.monotonic() - progress.started),
        )
        steps -= count


def platform(config: GaMDConfig, cpus: int = 1) -> tuple[Any, dict[str, str]]:
    """Respect scheduler-visible device numbering; never silently replace an explicit platform."""
    import openmm as mm

    names = [mm.Platform.getPlatform(i).getName() for i in range(mm.Platform.getNumPlatforms())]
    name = config.platform
    if name == "auto":
        name = "CUDA" if "CUDA" in names else "CPU"
    result = mm.Platform.getPlatformByName(name)
    props = (
        {"Precision": config.precision}
        if name == "CUDA"
        else {"Threads": str(cpus)} if name == "CPU" else {}
    )
    return result, props


def clone_system(prepared: PreparedSystem) -> Any:
    """Protect the authoritative System from temporary equilibration forces."""
    from openmm import XmlSerializer

    return XmlSerializer.deserialize(XmlSerializer.serialize(prepared.system))


def check_state(simulation: Any, cutoff: float, solute_indices: list[int]) -> Any:
    """Check a temporary whole assembly without modifying the engine State."""
    from openmm import unit

    state = simulation.context.getState(getPositions=True, getEnergy=True)
    xyz = state.getPositions(asNumpy=True).value_in_unit(unit.nanometer)
    box = state.getPeriodicBoxVectors(asNumpy=True).value_in_unit(unit.nanometer)
    energy = state.getPotentialEnergy().value_in_unit(unit.kilojoules_per_mole)
    if not np.isfinite(xyz).all() or not np.isfinite(energy) or not np.isfinite(box).all():
        raise ValueError("Nonfinite positions, energy, or box")
    if not np.allclose(box, np.diag(np.diag(box)), atol=1e-9) or min(np.diag(box)) <= 2 * cutoff:
        raise ValueError("Require an orthogonal periodic box wider than twice the cutoff")
    if solute_indices:
        from cadd_md.periodic_geometry import PeriodicAssembly

        # Connectivity is static for one Simulation. Cache only that geometry;
        # every check uses the actual positions and box of the current State.
        topology = simulation.topology
        key = (id(topology), tuple(solute_indices))
        cached = getattr(simulation, "_caddforge_periodic_assembly", None)
        if cached is None or cached[0] != key:
            assembly = PeriodicAssembly(
                len(xyz), solute_indices,
                ((a.index, b.index) for a, b in topology.bonds()),
            )
            simulation._caddforge_periodic_assembly = (key, assembly)
        else:
            assembly = cached[1]
        contact = assembly.image_contact(xyz, np.diag(box), cutoff)
        if contact is not None:
            raise ValueError(
                "Protein approaches its periodic image within the short-range cutoff: "
                f"atoms {contact.atom_index} and {contact.other_atom_index} (zero-based), "
                f"distance {contact.distance_nm:.8g} nm < cutoff {cutoff:.8g} nm, "
                f"image {contact.image}, step {simulation.currentStep}, "
                f"time {state.getTime().value_in_unit(unit.picosecond):.8g} ps, "
                f"box {np.diag(box).tolist()} nm"
            )
    return state


def initial_relaxation(
    simulation: Any, prepared: PreparedSystem, config: GaMDConfig, master: int, label: str,
    out: Path | None = None,
) -> None:
    """Minimize, heat and release restraints without changing the production model."""
    from openmm import unit

    simulation.context.setPositions(prepared.positions)
    simulation.context.applyConstraints(1e-6)
    simulation.context.computeVirtualSites()
    from caddforge.core.reporting import report_stage
    report_stage(label + "/minimization", summary="Energy minimization; convergence duration is unknown")
    logger.info("%s/minimization: starting (up to 10000 iterations; ETA unavailable)", label)
    simulation.minimizeEnergy(maxIterations=10000)
    logger.info("%s/minimization: finished", label)
    simulation.context.setVelocitiesToTemperature(
        100 * unit.kelvin, stream_seed(master, label + "/velocities")
    )
    heating = _progress(config, label + "/heating", config.steps(config.phases.heating_ns * 1000), out)
    for i in range(10):
        temperature = 100 + (config.temperature_kelvin - 100) * (i + 1) / 10
        simulation.integrator.setTemperature(temperature * unit.kelvin)
        logger.info("%s/heating: target temperature %.1f K", label, temperature)
        _advance(simulation, config.steps(config.phases.heating_ns * 1000 / 10), heating)
    release = _progress(config, label + "/restraint-release", config.steps(config.phases.restraint_release_ns * 1000), out)
    for strength in (1000.0, 100.0, 0.0):
        simulation.context.setParameter("gamd_restraint_k", strength)
        _advance(simulation, config.steps(config.phases.restraint_release_ns * 1000 / 3), release)


def restrained_system(prepared: PreparedSystem) -> Any:
    """Add image-invariant temporary restraints to real solute heavy atoms."""
    import openmm as mm
    from openmm import unit

    system = clone_system(prepared)
    # CUDA can wrap molecules to another periodic image without changing their
    # physical configuration. Cartesian displacement would then introduce an
    # artificial box-sized spring extension during minimization or heating.
    restraint = mm.CustomExternalForce(
        "gamd_restraint_k*periodicdistance(x,y,z,x0,y0,z0)^2/2"
    )
    restraint.addGlobalParameter("gamd_restraint_k", 1000.0)
    for name in ("x0", "y0", "z0"):
        restraint.addPerParticleParameter(name)
    xyz = prepared.positions.value_in_unit(unit.nanometer)
    allowed = set(prepared.summary["solute_indices"])
    for atom in prepared.topology.atoms():
        if atom.index in allowed and atom.element is not None and atom.element.symbol != "H":
            restraint.addParticle(atom.index, list(xyz[atom.index]))
    system.addForce(restraint)
    return system


def _pilot_converged(journal: dict[str, Any], config: GaMDConfig) -> bool:
    """Apply the same volume screen to fresh and resumed completed blocks."""
    elapsed = journal["elapsed_ns"]
    extension = (elapsed - config.phases.pilot_npt_ns) / config.phases.pilot_extension_ns
    eligible = elapsed >= config.phases.pilot_npt_ns and (
        np.isclose(extension, round(extension)) or elapsed >= config.phases.pilot_max_ns
    )
    means = [b["volume_nm3"] for b in journal["blocks"][-3:]]
    return bool(eligible and len(means) == 3 and np.ptp(means) / np.mean(means) <= 0.01)


def run_pilot(
    prepared: PreparedSystem,
    config: GaMDConfig,
    out: Path,
    master: int,
    cpus: int,
    publish: Any = None,
) -> dict[str, Any]:
    """Calibrate one common fixed box using conventional unrestrained NPT only."""
    import openmm as mm
    from openmm import app, unit

    out.mkdir(parents=True, exist_ok=True)
    system = restrained_system(prepared)
    barostat = mm.MonteCarloBarostat(
        config.pressure_bar * unit.bar, config.temperature_kelvin * unit.kelvin, 0
    )
    barostat.setRandomNumberSeed(stream_seed(master, "pilot/barostat"))
    system.addForce(barostat)
    integrator = mm.LangevinMiddleIntegrator(
        config.temperature_kelvin * unit.kelvin,
        config.friction_per_ps / unit.picosecond,
        config.timestep_fs * unit.femtoseconds,
    )
    integrator.setRandomNumberSeed(stream_seed(master, "pilot/thermostat"))
    identity = hashlib.sha256(
        (mm.XmlSerializer.serialize(system) + mm.XmlSerializer.serialize(integrator)).encode()
    ).hexdigest()
    p, props = platform(config, cpus)
    simulation = app.Simulation(prepared.topology, system, integrator, p, props)
    journal_path = out / "pilot_progress.json"
    if config.resume and journal_path.exists():
        journal = json.loads(journal_path.read_text())
        if (
            journal.get("execution_sha256") != identity
            or hashlib.sha256((out / journal["checkpoint"]).read_bytes()).hexdigest()
            != journal["checkpoint_sha256"]
        ):
            raise ValueError("NPT pilot checkpoint or execution identity changed")
        barostat.setFrequency(25)
        simulation.context.reinitialize(preserveState=False)
        simulation.loadCheckpoint(str(out / journal["checkpoint"]))
        simulation.currentStep = journal["step"]
        commit_checkpoint(journal_path, journal, [], publish)
    else:
        initial_relaxation(simulation, prepared, config, master, "pilot", out)
        barostat.setFrequency(25)
        simulation.context.reinitialize(preserveState=True)
        journal = {"elapsed_ns": 0.0, "blocks": [], "execution_sha256": identity}
    converged = _pilot_converged(journal, config)
    progress = _progress(
        config, "pilot/NPT (ETA to maximum duration; may converge earlier)",
        config.steps(config.phases.pilot_max_ns * 1000), out,
        initial=config.steps(journal["elapsed_ns"] * 1000) if journal["elapsed_ns"] else 0,
        eta_scope="maximum pilot duration; may converge earlier; excludes scheduler wait",
        eta_kind="maximum-duration",
    )
    while not converged and journal["elapsed_ns"] < config.phases.pilot_max_ns - 1e-10:
        volumes, energies = [], []
        for _ in range(50):
            _advance(simulation, config.steps(10), progress)
            state = check_state(
                simulation,
                config.cutoff_nm,
                prepared.summary.get("protein_indices", prepared.summary["solute_indices"]),
            )
            box = state.getPeriodicBoxVectors(asNumpy=True).value_in_unit(unit.nanometer)
            volumes.append(float(np.linalg.det(box)))
            energies.append(state.getPotentialEnergy().value_in_unit(unit.kilojoules_per_mole))
        journal["elapsed_ns"] += 0.5
        journal["blocks"].append(
            {
                "volume_nm3": float(np.mean(volumes)),
                "volumes_nm3": volumes,
                "energy_kj_mol": float(np.mean(energies)),
            }
        )
        filename = f"pilot-{journal['elapsed_ns']:.1f}.chk"
        simulation.saveCheckpoint(str(out / filename))
        journal.update(
            checkpoint=filename,
            step=simulation.currentStep,
            checkpoint_sha256=hashlib.sha256((out / filename).read_bytes()).hexdigest(),
        )
        commit_checkpoint(journal_path, journal, [out / filename], publish)
        converged = _pilot_converged(journal, config)
        logger.info(
            "pilot/NPT: completed %.1f ns; volume=%.3f nm^3; volume screen=%s",
            journal["elapsed_ns"], journal["blocks"][-1]["volume_nm3"],
            "passed" if converged else "awaiting three stable block means",
        )
    if not converged:
        raise ValueError(
            "NPT volume calibration did not pass the 1% block-mean screening criterion"
        )
    progress.update(progress.current, force=True, status="completed", stop_reason="volume_screen_passed")
    volume = np.mean([b["volume_nm3"] for b in journal["blocks"][-2:]])
    original = np.asarray(
        [v.value_in_unit(unit.nanometer) for v in prepared.system.getDefaultPeriodicBoxVectors()]
    )
    box = original * (volume / np.linalg.det(original)) ** (1 / 3)
    record = {
        "schema_version": 1,
        "model_hash": prepared.summary["model_hash"],
        "box_nm": box.tolist(),
        "temperature_kelvin": config.temperature_kelvin,
        "particle_count": prepared.system.getNumParticles(),
        "volume_nm3": float(volume),
        "volume_screening_passed": True,
        "pilot_ns": journal["elapsed_ns"],
        "scope": "Conventional NPT volume calibration; not conformational convergence",
    }
    record.update(platform=p.getName(), platform_properties=props)
    atomic_json(out / "calibration.json", record)
    return record


def make_integrator(config: GaMDConfig, system: Any, seed: int) -> Any:
    """Build the reviewed lower-bound integrator with explicit cumulative counters."""
    from openmm import unit

    from .vendor.langevin.dihedral_boost_integrators import (
        LowerBoundIntegrator as Dihedral,
    )
    from .vendor.langevin.dual_boost_integrators import LowerBoundIntegrator as Dual
    from .vendor.langevin.total_boost_integrators import LowerBoundIntegrator as Total

    for force in system.getForces():
        force.setForceGroup(
            2 if type(force).__name__ in {"PeriodicTorsionForce", "CMAPTorsionForce"} else 0
        )
    phase = config.phases
    cmdprep = config.steps(phase.conventional_prep_ns * 1000)
    cmd = cmdprep + config.steps(phase.conventional_statistics_ns * 1000)
    boostprep = config.steps(phase.boost_prep_ns * 1000)
    adapt = boostprep + config.steps(phase.adaptive_ns * 1000)
    total = (
        cmd + adapt + config.steps((phase.fixed_bias_relaxation_ns + config.production_ns) * 1000)
    )
    kwargs = dict(
        dt=config.timestep_fs * unit.femtoseconds,
        ntcmdprep=cmdprep,
        ntcmd=cmd,
        ntebprep=boostprep,
        nteb=adapt,
        nstlim=total,
        ntave=config.steps(config.averaging_window_ps),
        temperature=config.temperature_kelvin * unit.kelvin,
        collision_rate=config.friction_per_ps / unit.picosecond,
    )
    if config.boost_type == "lower-dual":
        integrator = Dual(
            2,
            sigma0p=config.sigma0_total_kcal_mol * unit.kilocalories_per_mole,
            sigma0d=config.sigma0_dihedral_kcal_mol * unit.kilocalories_per_mole,
            **kwargs,
        )
    elif config.boost_type == "lower-total":
        integrator = Total(
            sigma0=config.sigma0_total_kcal_mol * unit.kilocalories_per_mole, **kwargs
        )
    else:
        integrator = Dihedral(
            2, sigma0=config.sigma0_dihedral_kcal_mol * unit.kilocalories_per_mole, **kwargs
        )
    integrator.setRandomNumberSeed(seed)
    integrator.setConstraintTolerance(1e-6)
    return integrator


def common_box_positions(prepared: PreparedSystem, box: np.ndarray) -> np.ndarray:
    """Scale solvent molecule centres and translate the solute as one assembly."""
    from openmm import unit

    xyz = np.asarray(prepared.positions.value_in_unit(unit.nanometer), dtype=float).copy()
    old = np.asarray(
        [v.value_in_unit(unit.nanometer) for v in prepared.system.getDefaultPeriodicBoxVectors()]
    )
    scale = np.diag(box) / np.diag(old)
    solute = set(prepared.summary["solute_indices"])
    center = xyz[sorted(solute)].mean(axis=0)
    xyz[sorted(solute)] += center * (scale - 1)
    for residue in prepared.topology.residues():
        indices = [a.index for a in residue.atoms()]
        if any(i in solute for i in indices):
            continue
        center = xyz[indices].mean(axis=0)
        xyz[indices] += center * (scale - 1)
    return xyz


def run_replica(
    prepared: PreparedSystem,
    config: GaMDConfig,
    out: Path,
    master: int,
    replica_index: int,
    calibration: dict[str, Any],
    cpus: int,
    publish: Any = None,
) -> dict[str, Any]:
    """Run every GaMD phase with atomic checkpoint/frame/bias commit records."""
    import openmm as mm
    from openmm import app, unit

    out.mkdir(parents=True, exist_ok=True)
    if calibration["model_hash"] != prepared.summary["model_hash"]:
        raise ValueError(
            "Replica physical model does not match the volume pilot: "
            f"pilot model_hash={calibration['model_hash']}, "
            f"replica model_hash={prepared.summary['model_hash']}"
        )
    if calibration["temperature_kelvin"] != config.temperature_kelvin:
        raise ValueError(
            "Replica temperature does not match the volume pilot: "
            f"pilot={calibration['temperature_kelvin']} K, "
            f"replica={config.temperature_kelvin} K"
        )
    box = np.asarray(calibration["box_nm"], dtype=float)
    prepared.system.setDefaultPeriodicBoxVectors(*(mm.Vec3(*v) * unit.nanometer for v in box))
    # Use the construction box when transforming coordinates, then install the
    # common box on both the actual system and topology.
    from openmm import XmlSerializer

    original_system = XmlSerializer.deserialize(
        (prepared.topology_path.parent / "physical_system.xml").read_text()
    )
    current = prepared.system
    prepared.system = original_system
    positions = common_box_positions(prepared, box)
    prepared.system = current
    prepared.positions = positions * unit.nanometer
    prepared.topology.setPeriodicBoxVectors(tuple(mm.Vec3(*v) for v in box) * unit.nanometer)
    label = f"replica/{replica_index}"
    p, props = platform(config, cpus)
    integrator = make_integrator(config, prepared.system, stream_seed(master, label + "/gamd"))
    identity = hashlib.sha256(mm.XmlSerializer.serialize(integrator).encode()).hexdigest()
    manifest_path = out / "committed.json"
    if config.resume and manifest_path.exists():
        manifest = json.loads(manifest_path.read_text())
        policy = manifest.get("coordinate_storage")
        if policy is None:
            config = config.model_copy(update={"coordinate_storage": "full_precision"})
        elif policy != config.coordinate_storage:
            raise ValueError("Resume coordinate storage differs from the committed policy")
        if policy == "trajectory" and manifest.get("storage_trajectory_format", manifest.get("trajectory_format")) != config.trajectory_format:
            raise ValueError("Resume trajectory format differs from the committed archive policy")
        if manifest.get("integrator_sha256") != identity:
            raise ValueError("Resume integrator differs from the committed execution")
        if manifest.get("schema_version") == 2:
            from .archive import archive_chunks, ensure_retirement_intent

            if not manifest.get("production_complete") or config.coordinate_storage != "trajectory":
                raise ValueError("Invalid completed archive or changed resume storage policy")
            for _ in archive_chunks(out, manifest, prepared.topology.getNumAtoms()):
                pass
            for chunk in manifest["chunks"]:
                for name, digest in chunk["sha256"].items():
                    if hashlib.sha256((out / name).read_bytes()).hexdigest() != digest:
                        raise ValueError("Committed checkpoint/bias checksum mismatch")
            if json.loads((out / "simulation.json").read_text()) != manifest:
                raise ValueError("Completed archive authorities disagree")
            ensure_retirement_intent(out, manifest)
            logger.info("%s: verified completed trajectory archive; no integration required", label)
            return manifest
        for chunk in manifest["chunks"]:
            for name, digest in chunk["sha256"].items():
                if hashlib.sha256((out / name).read_bytes()).hexdigest() != digest:
                    raise ValueError("Committed trajectory/checkpoint checksum mismatch")
        if manifest["checkpoint"] not in manifest["chunks"][-1]["sha256"]:
            raise ValueError("Latest checkpoint has no committed checksum")
        simulation = app.Simulation(prepared.topology, prepared.system, integrator, p, props)
        simulation.loadCheckpoint(str(out / manifest["checkpoint"]))
        simulation.currentStep = manifest["step"]
        commit_checkpoint(manifest_path, manifest, [], publish)
    else:
        warm_integrator = mm.LangevinMiddleIntegrator(
            config.temperature_kelvin * unit.kelvin,
            config.friction_per_ps / unit.picosecond,
            config.timestep_fs * unit.femtoseconds,
        )
        warm_integrator.setRandomNumberSeed(stream_seed(master, label + "/equilibration"))
        warm = app.Simulation(
            prepared.topology, restrained_system(prepared), warm_integrator, p, props
        )
        initial_relaxation(warm, prepared, config, master, label, out)
        relaxation = _progress(config, label + "/NVT-relaxation", config.steps(config.phases.nvt_relaxation_ns * 1000), out)
        _advance(warm, relaxation.total, relaxation)
        state = check_state(
            warm,
            config.cutoff_nm,
            prepared.summary.get("protein_indices", prepared.summary["solute_indices"]),
        )
        # Release the equilibration Context before allocating production GPU
        # resources; only the independent State snapshot crosses this boundary.
        del warm, warm_integrator
        simulation = app.Simulation(prepared.topology, prepared.system, integrator, p, props)
        simulation.context.setState(state)
        # State also carries the warm-up clock. GaMD's phase counters and the
        # checkpoint journal start at zero in the new production Context.
        simulation.currentStep = 0
        simulation.context.setTime(0 * unit.picosecond)
        simulation.context.setVelocitiesToTemperature(
            config.temperature_kelvin * unit.kelvin,
            stream_seed(master, label + "/production_velocities"),
        )
        manifest = {
            "schema_version": 1,
            "coordinate_storage": config.coordinate_storage,
            "storage_trajectory_format": config.trajectory_format,
            "chunks": [],
            "step": 0,
            "calibration_windows": [],
            "integrator_sha256": identity,
        }
    boundaries = [
        integrator.stage_1_end,
        integrator.stage_2_end,
        integrator.stage_3_end,
        integrator.stage_4_end,
        integrator.stage_4_end + config.steps(config.phases.fixed_bias_relaxation_ns * 1000),
        integrator.stage_5_end,
    ]
    start_production = boundaries[-2]
    frozen = manifest.get("parameters")
    parameter_id = manifest.get("parameter_id")
    report = config.steps(config.report_interval_ps)
    interval = config.steps(config.checkpoint_interval_ps)
    stage_names = [
        "conventional-preparation", "conventional-statistics", "boost-preparation",
        "boost-adaptation", "fixed-bias-relaxation", "production",
    ]
    progress, phase_index = None, None
    while manifest["step"] < boundaries[-1]:
        phase = next(i for i, bound in enumerate(boundaries) if manifest["step"] < bound)
        phase_start = boundaries[phase - 1] if phase else 0
        if phase != phase_index:
            progress = _progress(
                config, label + "/" + stage_names[phase], boundaries[phase] - phase_start,
                out, initial=manifest["step"] - phase_start,
            )
            phase_index = phase
        end = min(manifest["step"] + interval, next(b for b in boundaries if b > manifest["step"]))
        rows, frames = [], []
        while simulation.currentStep < end:
            _advance(simulation, min(report, end - simulation.currentStep), progress)
            minimum_scale = integrator.getGlobalVariableByName("minimum_force_scale")
            if not np.isfinite(minimum_scale) or minimum_scale < -1e-10:
                raise ValueError("GaMD encountered nonmonotonic force scaling between saved frames")
            step = simulation.currentStep
            state = check_state(
                simulation,
                config.cutoff_nm,
                prepared.summary.get("protein_indices", prepared.summary["solute_indices"]),
            )
            if step <= boundaries[3] and step % config.steps(config.averaging_window_ps) == 0:
                manifest["calibration_windows"].append(
                    {"step": step, "statistics": integrator.get_statistics()}
                )
            if step == boundaries[3]:
                pair = parameters(integrator, config.boost_type)
                frozen = parameter_record(pair)
                parameter_id = hashlib.sha256(
                    json.dumps(frozen, sort_keys=True).encode()
                ).hexdigest()
                manifest.update(parameters=frozen, parameter_id=parameter_id)
                atomic_json(out / "boost_parameters.json", frozen)
                quality = calibration_quality(manifest["calibration_windows"][-5:])
                manifest["quality_flags"] = quality
                if config.strict_quality and quality:
                    raise ValueError("GaMD calibration screening failed: " + ", ".join(quality))
            if step > boundaries[3]:
                if parameter_record(parameters(integrator, config.boost_type)) != frozen:
                    raise ValueError("GaMD parameters changed after adaptation")
            if step > start_production:
                energy = state.getPotentialEnergy().value_in_unit(unit.kilojoules_per_mole)
                dihedral = (
                    simulation.context.getState(getEnergy=True, groups=1 << 2)
                    .getPotentialEnergy()
                    .value_in_unit(unit.kilojoules_per_mole)
                )
                pair = parameters(integrator, config.boost_type)
                bias = dual_bias(energy, dihedral, *pair)
                rows.append(
                    {
                        "step": step,
                        "time_ps": step * config.timestep_fs / 1000,
                        "replica_index": replica_index,
                        "phase": "production",
                        "parameter_id": parameter_id,
                        "physical_energy_kj_mol": energy,
                        "dihedral_energy_kj_mol": dihedral,
                        **bias,
                    }
                )
                frames.append(state.getPositions(asNumpy=True).value_in_unit(unit.nanometer))
        stem = f"chunk-{manifest['step']}-{end}-{uuid.uuid4().hex[:8]}"
        checkpoint = out / (stem + ".chk")
        simulation.saveCheckpoint(str(checkpoint))
        files = [checkpoint]
        chunk: dict[str, Any] = {"start": manifest["step"], "end": end}
        from caddforge.core.reporting import current_reporter

        reporter = current_reporter()
        if reporter is not None:
            chunk["execution_attempt"] = (
                reporter.job.metadata.get("attempt_id") or reporter.session_id
            )
        if rows:
            coords, table = out / (stem + ".npy"), out / (stem + ".csv")
            np.save(coords, np.asarray(frames))
            with table.open("w", newline="") as handle:
                writer = csv.DictWriter(handle, list(rows[0]))
                writer.writeheader()
                writer.writerows(rows)
            chunk.update(positions=coords.name, bias=table.name, frames=len(rows))
            files.extend([coords, table])
        chunk["sha256"] = {f.name: hashlib.sha256(f.read_bytes()).hexdigest() for f in files}
        manifest["chunks"].append(chunk)
        manifest.update(step=end, checkpoint=checkpoint.name)
        commit_checkpoint(
            manifest_path,
            manifest,
            [
                *files,
                *([out / "boost_parameters.json"] if (out / "boost_parameters.json").exists() else []),
            ],
            publish,
        )
        progress.update(
            end - phase_start, force=True,
            step=end, total_steps=boundaries[-1], replica_index=replica_index,
        )
    topology = out / "topology.pdb"
    logger.info("%s/export: assembling complete production trajectory from committed frames", label)
    with topology.open("w") as handle:
        app.PDBFile.writeFile(prepared.topology, prepared.positions, handle)
    from .trajectory import trajectory_writer

    trajectory_path = out / f"trajectory.{config.trajectory_format}"
    with trajectory_writer(
        trajectory_path, prepared.topology, config.timestep_fs,
        start_production + report, report,
    ) as trajectory, (out / "bias.csv").open(
        "w", newline=""
    ) as table:
        writer = None
        for chunk in manifest["chunks"]:
            if "positions" not in chunk:
                continue
            frames = np.load(out / chunk["positions"], mmap_mode="r")
            with (out / chunk["bias"]).open() as handle:
                reader = csv.DictReader(handle)
                if writer is None:
                    writer = csv.DictWriter(table, reader.fieldnames)
                    writer.writeheader()
                for xyz, row in zip(frames, reader, strict=True):
                    trajectory.writeModel(
                        xyz * unit.nanometer,
                        periodicBoxVectors=prepared.topology.getPeriodicBoxVectors(),
                    )
                    writer.writerow(row)
    manifest.update(
        model_hash=prepared.summary["model_hash"],
        box_nm=box.tolist(),
        temperature_kelvin=config.temperature_kelvin,
        replica_index=replica_index,
        trajectory=trajectory_path.name,
        trajectory_format=config.trajectory_format,
        bias="bias.csv",
        topology="topology.pdb",
        report_interval_ps=config.report_interval_ps,
        production_start_step=start_production,
        timestep_fs=config.timestep_fs,
        topology_sha256=hashlib.sha256(topology.read_bytes()).hexdigest(),
        platform=p.getName(),
        platform_properties=props,
        qualification="implementation_checks_only; target sampling requires scientific review",
    )
    atomic_json(out / "simulation.json", manifest)
    (out / "production_system.xml").write_text(mm.XmlSerializer.serialize(prepared.system))
    if config.coordinate_storage == "trajectory":
        from .archive import compact_record
        from caddforge.core.artifact_retirement import retire_artifacts

        manifest = compact_record(out, manifest, prepared.topology)
        if publish is None:
            report = retire_artifacts(out)
            if report.get("errors"):
                logger.warning("Optional coordinate cleanup deferred: %s", report["errors"])
    return manifest


def calibration_quality(windows: list[dict[str, Any]]) -> list[str]:
    """Engineering screening of recent energy statistics, not proof of convergence."""
    if len(windows) < 5:
        return ["few_calibration_windows"]
    flags = []
    for name in ("Total", "Dihedral"):
        sigmas = np.array([w["statistics"].get("sigmaV_" + name, 0) for w in windows])
        means = np.array([w["statistics"].get("Vavg_" + name, 0) for w in windows])
        if np.any(sigmas > 0) and (
            np.ptp(sigmas) > 0.1 * np.mean(sigmas) or np.ptp(means) > 0.5 * np.mean(sigmas)
        ):
            flags.append("unstable_calibration_" + name.lower())
    return flags

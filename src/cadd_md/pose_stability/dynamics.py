"""Staged OpenMM equilibration and unbiased production for one bound pose."""

from __future__ import annotations

import csv
from time import perf_counter

import numpy as np
from caddforge.core.filesystem import atomic_write_json
from caddforge.core.reporting import current_reporter

from ..trajectory_analysis.analysis import _prepare_frame
from ..trajectory_metadata import load_topology
from .analysis import PoseGeometry
from .preparation import FORCEFIELDS, SAGE, build_model

# Duration in ps. Each ramp is updated at 1 ps intervals.
STAGES = (("heating", 15), ("density", 50), ("backbone_ligand", 50), ("release", 50))


def add_restraints(system, model, cfg):
    """Use separate switches for the initial group and the reduced group."""
    from openmm import CustomExternalForce, unit

    strength = (
        cfg.restraint_k * unit.kilocalories_per_mole / unit.angstrom**2
    ).value_in_unit(unit.kilojoules_per_mole / unit.nanometer**2)
    coords = model.positions.value_in_unit(unit.nanometer)
    groups = {"initial": [], "reduced": []}
    for atom in model.topology.atoms():
        residue = atom.residue
        ligand = residue.name == cfg.lig_resname
        solvent = residue.name in {"HOH", "WAT", "SOL"} or (
            not ligand
            and len(list(residue.atoms())) == 1
            and atom.element.symbol in {"Na", "Cl"}
        )
        if (
            solvent
            if cfg.initial_restraints == "nonsolute"
            else not solvent and atom.element.atomic_number > 1
        ):
            groups["initial"].append(atom.index)
        if ligand or (not solvent and atom.name in {"N", "CA", "C", "O"}):
            groups["reduced"].append(atom.index)

    def attach(key):
        indices = groups[key]
        if not indices:
            raise ValueError(f"Empty {key} restraint selection")
        force = CustomExternalForce(
            f"0.5*{strength!r}*{key}_scale*periodicdistance(x,y,z,x0,y0,z0)^2"
        )
        force.addGlobalParameter(key + "_scale", float(key == "initial"))
        for param in ("x0", "y0", "z0"):
            force.addPerParticleParameter(param)
        for index in indices:
            force.addParticle(index, coords[index])
        system.addForce(force)
        return force

    attach("initial")
    return groups, attach("reduced")


def _anchor_reduced_restraints(context, force):
    """Start backbone and ligand restraints at the end of density equilibration."""
    from openmm import unit

    # The solute may have moved freely for 65 ps. Pulling it back to the
    # prepared coordinates can introduce a large impulse and erase pose drift.
    state = context.getState(getPositions=True)
    xyz = state.getPositions(asNumpy=True).value_in_unit(unit.nanometer)
    for slot in range(force.getNumParticles()):
        index, _ = force.getParticleParameters(slot)
        force.setParticleParameters(slot, index, xyz[index])
    force.updateParametersInContext(context)


def equilibrate(sim, barostat, seed, snapshot, reduced_force):
    """NVT warmup, NPT density and restraint release. Never stop on a stage score."""
    from openmm import unit

    context = sim.context
    stages = STAGES if reduced_force is not None else ()
    snapshot("docked")
    reporter = current_reporter()
    if reporter:
        reporter.stage("minimization", summary="Minimizing the solvated complex")
    sim.minimizeEnergy()
    snapshot("minimized")
    sim.context.setVelocitiesToTemperature((5 if stages else 298) * unit.kelvin, seed)
    for name, ps in stages:
        reporter = current_reporter()
        if reporter:
            reporter.stage("equilibration", summary=f"{name} ({ps} ps)")
        if name == "density":
            barostat.setFrequency(25)
            context.reinitialize(preserveState=True)
        if name == "backbone_ligand":
            _anchor_reduced_restraints(context, reduced_force)
            context.setParameter("initial_scale", 0)
            context.setParameter("reduced_scale", 1)
        if name in {"heating", "release"}:
            for i in range(1, ps + 1):
                if name == "heating":
                    sim.integrator.setTemperature((5 + 293 * i / ps) * unit.kelvin)
                else:
                    context.setParameter("reduced_scale", 1 - i / ps)
                sim.step(500)
        else:
            sim.step(ps * 500)
        snapshot(name)
    if stages and (
        context.getParameter("initial_scale") or context.getParameter("reduced_scale")
    ):
        raise RuntimeError("Restraints remain active before production")
    context.setTime(0 * unit.picosecond)
    sim.currentStep = 0


class StageMonitor:
    """Sample six boundaries, independently of production reporting cadence."""

    def __init__(self, sim, cfg, directory):
        self.sim = sim
        self.directory = directory
        self.top = load_topology(directory / "topology.json")
        self.plan = {}
        self.rows = []
        self.refs = {}
        residue = next(r for r in self.top.residues if r.name == cfg.lig_resname)
        self.selection = f"resid {residue.index}"
        self.metrics = PoseGeometry(cfg, self.top, self.selection)
        self.last_stage = perf_counter()

    def __call__(self, stage):
        import mdtraj as md
        from openmm import unit

        started = perf_counter()
        state = self.sim.context.getState(getPositions=True, getEnergy=True)
        xyz = state.getPositions(asNumpy=True).value_in_unit(unit.nanometer)
        box = state.getPeriodicBoxVectors(asNumpy=True).value_in_unit(unit.nanometer)
        potential = state.getPotentialEnergy().value_in_unit(unit.kilojoule_per_mole)
        if not np.isfinite(xyz).all() or not np.isfinite(potential):
            raise ValueError(f"Non-finite system at {stage}")
        frame = md.Trajectory(xyz[None], self.top)
        frame.unitcell_vectors = box[None]
        frame = _prepare_frame(frame, self.metrics.fit, True, self.plan)
        if stage == "docked":
            self.reference = frame[:]
            self.metrics.set_reference(self.reference)
        if stage in {"docked", "minimized", "density", "release"}:
            name = "equilibrated" if stage == "release" else stage
            if stage in {"docked", "minimized"}:
                self.refs[name] = frame.xyz[0].astype(float) * 10
            np.savez(self.directory / f"{name}.npz", positions_nm=xyz, box_nm=box)
        frame.superpose(self.reference, atom_indices=self.metrics.fit, parallel=False)
        values, _ = self.metrics.measure(frame)
        self.rows.append(
            {
                "stage": stage,
                "integration_wall_seconds": started - self.last_stage,
                "measurement_wall_seconds": perf_counter() - started,
                "time_ps": self.sim.currentStep * 0.002,
                "potential_kj_mol": potential,
                "would_reject": values["ligand_rmsd"]
                >= self.metrics.cfg.cutoff_angstrom,
                **values,
            }
        )
        with (self.directory / "equilibration.csv").open("w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=self.rows[0])
            writer.writeheader()
            writer.writerows(self.rows)
        self.last_stage = perf_counter()


def simulate(config, directory, seed):
    from openmm import LangevinIntegrator, unit, version
    from openmm.app import PME, HBonds, Simulation

    reporter = current_reporter()
    if reporter:
        reporter.stage(
            "preparation",
            summary="Checking bound ligand chemistry and preparing the complex",
        )
    start = perf_counter()
    plain, runtime, model, ff = build_model(config, directory, seed)
    system = ff.createSystem(
        model.topology,
        nonbondedMethod=PME,
        nonbondedCutoff=0.9 * unit.nanometer,
        switchDistance=0.8 * unit.nanometer,
        constraints=HBonds,
    )
    barostat = plain._build_barostat(runtime)
    groups = {}
    reduced_force = None
    if config.equilibration:
        barostat.setFrequency(0)
        groups, reduced_force = add_restraints(system, model, config)
    system.addForce(barostat)
    integrator = LangevinIntegrator(
        (5 if config.equilibration else 298) * unit.kelvin,
        2 / unit.picosecond,
        2 * unit.femtoseconds,
    )
    integrator.setRandomNumberSeed(seed)
    sim = Simulation(model.topology, system, integrator)
    sim.context.setPositions(model.positions)
    atomic_write_json(
        directory / "protocol.json",
        {
            "openmm": version.version,
            "platform": sim.context.getPlatform().getName(),
            "seed": seed,
            "forcefields": [*FORCEFIELDS, SAGE],
            "temperature_k": 298,
            "pressure_atm": 1,
            "water": "TIP3P",
            "padding_nm": config.padding,
            "ionic_strength_m": 0.15,
            "timestep_fs": 2,
            "friction_per_ps": 2,
            "barostat_interval_steps": 25,
            "pme_cutoff_nm": 0.9,
            "switch_nm": 0.8,
            "constraints": "HBonds",
            "equilibration_ps": dict(STAGES) if config.equilibration else {},
            "restraint_k_kcal_mol_angstrom2": config.restraint_k,
            "initial_restraints": config.initial_restraints,
            "restraint_indices": groups,
            "restraint_references": {"initial": "docked.npz", "reduced": "density.npz"}
            if config.equilibration
            else {},
            "production_ns": config.simulation_time_ns,
            "report_interval_steps": config.report_interval,
            "early_rejection": "observe_only",
        },
    )
    monitor = StageMonitor(sim, config, directory)
    prepared = perf_counter()
    equilibrate(sim, barostat, seed, monitor, reduced_force)
    equilibrated = perf_counter()
    plain._persistent_output = directory
    plain._segments = []
    plain._run_production(
        runtime,
        sim,
        directory,
        config.production_steps,
        None,
        False,
        include_start=True,
    )
    if sim.currentStep != config.production_steps:
        raise RuntimeError("Production did not reach its requested duration")
    atomic_write_json(
        directory / "timing.json",
        {
            "preparation_seconds": prepared - start,
            "minimization_and_equilibration_seconds": equilibrated - prepared,
            "production_seconds": perf_counter() - equilibrated,
        },
    )
    return monitor.selection, monitor.refs, monitor.rows

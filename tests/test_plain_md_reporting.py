"""Reporter observational parity and persistence failure regression checks."""

from pathlib import Path

import numpy as np
import pytest

from cadd_md.plain_md.workflow import PlainMDConfig, PlainMDWorkflow
from cadd_md.plain_md.reporting import ReporterObserver
from caddforge.core.job import JobStatus
from caddforge.core.reporting import job_reporting
from caddforge.core.runtime_context import context_from_job


def test_native_reporter_schedule_and_single_delegation_with_failed_observer():
    calls = []

    class Native:
        def describeNextReport(self, simulation):
            calls.append(("describe", simulation))
            return {"steps": 7, "include": ["positions"], "periodic": False}

        def report(self, simulation, state):
            calls.append(("report", simulation, state))

    def broken(*args):
        raise OSError("transient telemetry outage")

    observer = ReporterObserver(Native(), broken)
    assert observer.describeNextReport(1)["steps"] == 7
    observer.report(1, 2)
    assert calls == [("describe", 1), ("report", 1, 2)]


def test_seeded_openmm_science_and_resume_match_original_reporters(tmp_path):
    # OpenMM Reference has process-global RNG caches, so earlier tests that use
    # different particle counts can change seeded draws. Isolate this real-engine
    # parity check rather than relaxing its numerical/scientific assertions.
    import os
    import subprocess
    import sys

    if os.environ.get("CADD_FORGE_ISOLATED_MD_PARITY") != "1":
        completed = subprocess.run(
            [
                sys.executable,
                "-m",
                "pytest",
                f"{Path(__file__).resolve()}::test_seeded_openmm_science_and_resume_match_original_reporters",
                "-q",
            ],
            env={**os.environ, "CADD_FORGE_ISOLATED_MD_PARITY": "1"},
            capture_output=True,
            text=True,
            timeout=60,
        )
        assert completed.returncode == 0, completed.stdout + completed.stderr
        return
    mm = pytest.importorskip("openmm")
    from openmm import app, unit
    from caddforge.core.job import Job

    pdb = tmp_path / "system.pdb"
    pdb.write_text("ATOM\n")
    cfg = PlainMDConfig(
        system_pdb_path=pdb,
        seed=21,
        step_size_fs=2,
        simulation_time_ns=0.00008,
        report_interval=10,
        checkpoint_interval=5,
    )
    topology = app.Topology()
    residue = topology.addResidue("ALA", topology.addChain())
    for name in ("N", "CA", "C", "O"):
        topology.addAtom(name, app.element.carbon, residue)
    atoms = list(topology.atoms())
    for i in range(3):
        topology.addBond(atoms[i], atoms[i + 1])
    positions = (
        np.array([[0, 0, 0], [0.15, 0, 0], [0.15, 0.15, 0], [0.15, 0.15, 0.15]])
        * unit.nanometer
    )

    def simulation():
        system = mm.System()
        for _ in atoms:
            system.addParticle(12)
        force = mm.HarmonicBondForce()
        for i in range(3):
            force.addBond(i, i + 1, 0.15, 100)
        system.addForce(force)
        integrator = mm.LangevinMiddleIntegrator(300, 1, 0.002)
        integrator.setRandomNumberSeed(21)
        result = app.Simulation(
            topology, system, integrator, mm.Platform.getPlatformByName("Reference")
        )
        result.context.setPositions(positions)
        return result

    runtime = {
        "kelvin": unit.kelvin,
        "picosecond": unit.picosecond,
        "PDBFile": app.PDBFile,
        "XTCReporter": app.XTCReporter,
        "StateDataReporter": app.StateDataReporter,
        "CheckpointReporter": app.CheckpointReporter,
    }
    baseline_dir = tmp_path / "baseline"
    baseline_dir.mkdir()
    baseline = simulation()
    baseline.minimizeEnergy()
    baseline.context.setVelocitiesToTemperature(300, 21)
    with (baseline_dir / "native.csv").open("w") as stream:
        baseline.reporters.extend(
            [
                app.XTCReporter(str(baseline_dir / "traj.xtc"), 10),
                app.StateDataReporter(
                    stream,
                    10,
                    step=True,
                    time=True,
                    speed=True,
                    potentialEnergy=True,
                    remainingTime=True,
                    temperature=True,
                    density=True,
                    volume=True,
                    totalSteps=40,
                ),
                app.CheckpointReporter(str(baseline_dir / "checkpoint.chk"), 5),
            ]
        )
        baseline.step(40)
    observed = simulation()
    workflow = PlainMDWorkflow(cfg)
    output = tmp_path / "run/observed"
    run = tmp_path / "run"
    run.mkdir()
    job = Job(id="observed", tool_name="plain-md", run_directory=run)
    workflow._persistent_output = output
    with job_reporting(job, context_from_job(job), cfg) as reporter:
        workflow._run_simulation(runtime, observed, output, checkpoint=None)
        assert reporter._record["current"] == 40
        assert reporter._record["eta_seconds"] == 0
        assert reporter._record["rate_per_second"] > 0

    def positions_of(sim):
        return (
            sim.context.getState(positions=True)
            .getPositions(asNumpy=True)
            .value_in_unit(unit.nanometer)
        )

    np.testing.assert_allclose(
        positions_of(observed), positions_of(baseline), atol=1e-12
    )
    assert len(observed.reporters) == 3
    # Checkpoint continuation must preserve RNG state and start timing at the loaded step.
    cfg.simulation_time_ns = 0.00016
    baseline_resume = simulation()
    baseline_resume.loadCheckpoint(str(baseline_dir / "checkpoint.chk"))
    # Reference uses a platform RNG; finish the baseline before loading the
    # observed checkpoint, rather than interleaving contexts' random streams.
    with (baseline_dir / "resume.csv").open("w") as stream:
        baseline_resume.reporters.extend(
            [
                app.XTCReporter(str(baseline_dir / "resume.xtc"), 10),
                app.StateDataReporter(
                    stream,
                    10,
                    step=True,
                    time=True,
                    speed=True,
                    potentialEnergy=True,
                    remainingTime=True,
                    temperature=True,
                    density=True,
                    volume=True,
                    totalSteps=80,
                ),
                app.CheckpointReporter(str(baseline_dir / "resume.chk"), 5),
            ]
        )
        baseline_resume.step(40)
    expected_resume = positions_of(baseline_resume).copy()
    resumed = simulation()
    original_step = resumed.step
    step_calls = []

    def step(n):
        step_calls.append(n)
        return original_step(n)

    resumed.step = step
    with job_reporting(job, context_from_job(job), cfg) as reporter:
        workflow._run_simulation(
            runtime, resumed, tmp_path / "resumed", checkpoint=output / "checkpoint.chk"
        )
        assert reporter.active_stage.initial == 40
        assert reporter._record["current"] == 80
    np.testing.assert_allclose(positions_of(resumed), expected_resume, atol=1e-12)
    assert step_calls == [40]


def test_failed_copy_retains_scratch_and_never_removes_source(tmp_path, monkeypatch):
    pdb = tmp_path / "system.pdb"
    pdb.write_text("ATOM\n")
    cfg = PlainMDConfig(
        system_pdb_path=pdb,
        run_directory=tmp_path / "run",
        registry_path=tmp_path / "jobs.sqlite",
    )
    workflow = PlainMDWorkflow(cfg)
    scratch = tmp_path / "scratch"
    monkeypatch.setattr(workflow, "_resolve_work_root", lambda *args, **kw: scratch)

    def science(output, stdout):
        (output / "traj.xtc").write_bytes(b"closed trajectory")

    monkeypatch.setattr(workflow, "_execute_plain_md", science)

    def unavailable(*args):
        raise PermissionError("share unavailable")

    monkeypatch.setattr(workflow, "_copytree_with_metadata_fallback", unavailable)
    job = workflow.prepare_job()
    result = workflow.run(job)
    assert result.status == JobStatus.FAILED
    assert (scratch / "output/traj.xtc").read_bytes() == b"closed trajectory"
    assert not (tmp_path / "run/results/output/traj.xtc").exists()


def test_observer_keeps_native_scientific_failures_visible():
    called = []

    class Native:
        def report(self, *args):
            raise RuntimeError("scientific engine failed")

    with pytest.raises(RuntimeError, match="scientific engine failed"):
        ReporterObserver(Native(), lambda *args: called.append(True)).report(None, None)
    assert called == []

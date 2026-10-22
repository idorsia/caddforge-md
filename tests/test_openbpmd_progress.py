"""Production counters observe the unchanged native dynamics loop."""

import ast
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from cadd_md.openbpmd import progress
from caddforge.core.engine_progress import EngineProgressReader
from caddforge.core.job import Job, JobStatus
from caddforge.core.reporting import JobReporting, read_progress
from caddforge.core.runtime_context import context_from_job


def test_real_reference_dynamics_and_bias_are_identical_with_optional_telemetry(
    tmp_path, monkeypatch
):
    """Run the actual vendored loop on a small, deterministic checkpoint replay."""
    mm = pytest.importorskip("openmm")
    from openmm import app, unit

    # Extract only the existing production loop: full protein preparation and
    # the production script's CUDA requirement do not belong in this unit test.
    source = Path(progress.__file__).parent / "vendor/openbpmd.py"
    tree = ast.parse(source.read_text())
    produce = next(
        n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "produce"
    )
    loop = next(
        n
        for n in produce.body
        if isinstance(n, ast.For)
        and isinstance(n.target, ast.Name)
        and n.target.id == "i"
    )
    loop_code = compile(ast.Module(body=[loop], type_ignores=[]), str(source), "exec")
    results, calls = [], []
    initial_checkpoint = None
    for mode in ("off", "on", "unwritable"):
        system, topology = mm.System(), app.Topology()
        residue = topology.addResidue("MOL", topology.addChain())
        for name in ("C1", "C2"):
            system.addParticle(12)
            topology.addAtom(name, app.element.carbon, residue)
        bond = mm.HarmonicBondForce()
        bond.addBond(0, 1, 0.2, 100)
        system.addForce(bond)
        cv = mm.CustomBondForce("r")
        cv.addBond(0, 1, [])
        meta = app.Metadynamics(
            system,
            [app.BiasVariable(cv, 0.05, 1, 0.02, False)],
            300 * unit.kelvin,
            4,
            0.05 * unit.kilojoule_per_mole,
            250,
        )
        integrator = mm.LangevinMiddleIntegrator(
            300 * unit.kelvin, 1 / unit.picosecond, 0.001 * unit.picosecond
        )
        integrator.setRandomNumberSeed(42)
        simulation = app.Simulation(
            topology, system, integrator, mm.Platform.getPlatformByName("Reference")
        )
        simulation.context.setPositions(
            np.array([[0, 0, 0], [0.2, 0, 0]]) * unit.nanometer
        )
        simulation.context.setVelocitiesToTemperature(300 * unit.kelvin, 42)
        if initial_checkpoint is None:
            # Initialize Reference's lazy random stream before capturing its
            # checkpoint. An uninitialized RNG is not a replay oracle.
            simulation.step(1)
            simulation.currentStep = 0
            simulation.context.setTime(0 * unit.picosecond)
            initial_checkpoint = simulation.context.createCheckpoint()
        simulation.context.loadCheckpoint(initial_checkpoint)
        directory = tmp_path / mode
        directory.mkdir()
        path = directory / "events"
        if mode == "unwritable":
            path.mkdir()
        monkeypatch.setenv(progress.PATH_ENV, str(path))
        monkeypatch.setenv(progress.INVOCATION_ENV, "invocation")
        telemetry = None if mode == "off" else progress.OpenBPMDTelemetry()
        steps = 1200
        if telemetry is not None:
            telemetry.start(0, steps)
        chunks = []
        original_step = meta.step

        def step(sim, count, _chunks=chunks, _step=original_step):
            _chunks.append(count)
            return _step(sim, count)

        meta.step = step
        namespace = {
            "np": np,
            "os": __import__("os"),
            "range": range,
            "int": int,
            "min": min,
            "write_dir": str(directory),
            "colvar_array": np.array([meta.getCollectiveVariables(simulation)]),
            "meta": meta,
            "simulation": simulation,
            "steps": steps,
            "idx": 0,
            "_telemetry": telemetry,
        }
        exec(loop_code, namespace)  # noqa: S102 - execute only the checked-in native loop
        xyz = (
            simulation.context.getState(getPositions=True)
            .getPositions(asNumpy=True)
            .value_in_unit(unit.nanometer)
        )
        results.append(
            (xyz.copy(), meta._totalBias.copy(), namespace["colvar_array"].copy())
        )
        calls.append(chunks)
        if mode == "on":
            records = [json.loads(line) for line in path.read_text().splitlines()]
            assert records[0]["current"] == 0
            assert records[-1]["current"] == records[-1]["total"] == 1200
        if mode == "unwritable":
            assert telemetry.writer.disabled
        del simulation, integrator
    assert calls == [[500, 500, 200]] * 3
    for actual in results[1:]:
        for baseline, observed in zip(results[0], actual, strict=True):
            assert np.array_equal(baseline, observed)


def test_native_samples_reach_existing_gui_and_blocking_equilibration_is_unknown(
    tmp_path, monkeypatch
):
    path = tmp_path / "events"
    monkeypatch.setenv(progress.PATH_ENV, str(path))
    monkeypatch.setenv(progress.INVOCATION_ENV, "invocation")
    monkeypatch.setenv(progress.INTERVAL_ENV, ".001")
    job = Job(
        "job", "openbpmd", run_directory=tmp_path / "run", status=JobStatus.RUNNING
    )
    with JobReporting(job, context_from_job(job)) as reporter:
        reader = EngineProgressReader(path, "invocation", reporter)
        telemetry = progress.OpenBPMDTelemetry()
        telemetry.stage("equilibration")
        reader.poll()
        snapshot = read_progress(job)
        assert snapshot["percent"] is None and snapshot["eta_seconds"] is None
        assert "blocking" in snapshot["eta_unavailable_reason"]
        telemetry.start(1, 1000)
        telemetry.started -= 4
        telemetry.advance(1, 250, 1000, force=True)
        reader.poll()
        reporter._heartbeat()
        snapshot = read_progress(job)
        assert snapshot["stage"] == "Replica 2 · production"
        assert snapshot["percent"] == 25
        assert snapshot["eta_seconds"] == pytest.approx(12, abs=0.2)
        telemetry.stage("postprocessing", 1)
        reader.poll()
        assert read_progress(job)["eta_seconds"] is None


def test_current_openmm_csv_remaining_time_header_is_supported(tmp_path):
    from cadd_md.openbpmd.workflow import OpenBPMDWorkflow

    workflow = object.__new__(OpenBPMDWorkflow)
    workflow.config = SimpleNamespace(nreps=1)
    directory = tmp_path / "rep_0"
    directory.mkdir()
    (directory / "sim_log.csv").write_text(
        '#"Progress (%)","Time Remaining","Speed (ns/day)"\n40.0,0:15,25.5\n'
    )
    assert workflow._replica_progress(tmp_path)["remaining_time"] == "0:15"

"""Actual OpenMM phase transitions, checkpoint replay and terminal reduction."""

from pathlib import Path
import csv
import json

import numpy as np
import pytest

from cadd_md.gamd import GaMDConfig, GaMDWorkflow, AnalysisConfig, CV, Profile
from cadd_md.gamd.preparation import PreparedSystem, physical_fingerprint
from cadd_md.gamd.engine import run_replica
from cadd_md.gamd.analysis import analyze_gamd
from caddforge.core import Job, JobStatus


def toy_prepared(directory):
    """A generated torsional toy model; software testing only, no protein claims."""
    mm = pytest.importorskip("openmm")
    from openmm import app, unit

    directory.mkdir(parents=True, exist_ok=True)
    system, topology = mm.System(), app.Topology()
    residue = topology.addResidue("ALA", topology.addChain())
    atoms = [topology.addAtom(name, app.element.carbon, residue) for name in ("N", "CA", "C", "CB")]
    positions = np.array([[1, 1, 1], [1.15, 1, 1], [1.2, 1.15, 1], [1.25, 1.2, 1.15]])
    bonds = mm.HarmonicBondForce()
    restraint = mm.CustomExternalForce("10*((x-x0)^2+(y-y0)^2+(z-z0)^2)")
    for name in ("x0", "y0", "z0"):
        restraint.addPerParticleParameter(name)
    for i in range(4):
        system.addParticle(12)
        restraint.addParticle(i, positions[i])
        if i:
            topology.addBond(atoms[i - 1], atoms[i])
            bonds.addBond(i - 1, i, np.linalg.norm(positions[i] - positions[i - 1]), 100)
    torsion = mm.PeriodicTorsionForce()
    torsion.addTorsion(0, 1, 2, 3, 3, 0, 2)
    for force in (bonds, torsion, restraint):
        system.addForce(force)
    vectors = tuple(mm.Vec3(*row) for row in np.eye(3) * 4) * unit.nanometer
    system.setDefaultPeriodicBoxVectors(*vectors)
    topology.setPeriodicBoxVectors(vectors)
    (directory / "physical_system.xml").write_text(mm.XmlSerializer.serialize(system))
    topology_path = directory / "topology.pdb"
    with topology_path.open("w") as handle:
        app.PDBFile.writeFile(topology, positions * unit.nanometer, handle)
    summary = {
        "model_hash": physical_fingerprint(system, topology),
        "solute_indices": list(range(4)),
    }
    return PreparedSystem(system, topology, positions * unit.nanometer, summary, topology_path)


def short_config(**kwargs):
    kwargs.setdefault("coordinate_storage", "full_precision")
    return GaMDConfig(
        protein_pdb_path="software-test.pdb",
        production_ns=0.00004,
        sigma0_total_kcal_mol=0.00001,
        sigma0_dihedral_kcal_mol=0.00001,
        platform="Reference",
        report_interval_ps=0.002,
        checkpoint_interval_ps=0.02,
        averaging_window_ps=0.02,
        phases={
            "heating_ns": 0.00002,
            "restraint_release_ns": 0.00006,
            "nvt_relaxation_ns": 0.00002,
            "conventional_prep_ns": 0.00002,
            "conventional_statistics_ns": 0.00004,
            "boost_prep_ns": 0.00002,
            "adaptive_ns": 0.00004,
            "fixed_bias_relaxation_ns": 0.00002,
        },
        **kwargs,
    )


@pytest.mark.parametrize("platform_name", ["Reference", "CPU", "CUDA"])
@pytest.mark.parametrize("reference_image", [(0, 0, 0), (-1, 2, 1)])
def test_warmup_restraint_energy_and_forces_ignore_periodic_images(
    tmp_path, platform_name, reference_image
):
    """Image changes must not alter the analytic positional-restraint force."""
    mm = pytest.importorskip("openmm")
    from openmm import unit
    from cadd_md.gamd.engine import restrained_system

    names = {
        mm.Platform.getPlatform(i).getName()
        for i in range(mm.Platform.getNumPlatforms())
    }
    if platform_name not in names:
        pytest.skip(f"{platform_name} platform is not installed")
    platform = mm.Platform.getPlatformByName(platform_name)
    properties = {"Threads": "1"} if platform_name == "CPU" else {}
    if platform_name == "CUDA":
        # A registered CUDA plugin need not have a usable GPU/driver. Probe
        # availability separately so failures in the actual restraint do fail.
        probe_system, probe_integrator = mm.System(), mm.VerletIntegrator(0.001)
        probe_system.addParticle(12)
        try:
            probe = mm.Context(probe_system, probe_integrator, platform)
        except mm.OpenMMException as error:
            pytest.skip(f"CUDA context unavailable: {error}")
        del probe, probe_integrator
        properties = {"Precision": "mixed"}

    prepared = toy_prepared(tmp_path)
    box = np.eye(3) * 4
    reference = (
        prepared.positions.value_in_unit(unit.nanometer)
        + np.asarray(reference_image) @ box
    )
    prepared.positions = reference * unit.nanometer
    # Enable periodic coordinate handling, including CUDA molecule wrapping.
    nonbonded = mm.NonbondedForce()
    nonbonded.setNonbondedMethod(mm.NonbondedForce.CutoffPeriodic)
    nonbonded.setCutoffDistance(1.2)
    for _ in range(prepared.system.getNumParticles()):
        nonbonded.addParticle(0, 0.3, 0)
    prepared.system.addForce(nonbonded)
    original_forces = prepared.system.getNumForces()
    system = restrained_system(prepared)
    restraint = system.getForce(system.getNumForces() - 1)
    restraint.setForceGroup(31)
    assert prepared.system.getNumForces() == original_forces
    integrator = mm.VerletIntegrator(0.001)
    context = mm.Context(system, integrator, platform, properties)
    count = len(reference)
    for displacement in (np.zeros(3), np.array([0.03, -0.04, 0.05])):
        expected_energy = count * 1000 * np.dot(displacement, displacement) / 2
        expected_forces = np.tile(-1000 * displacement, (count, 1))
        for image in ((0, 0, 0), (1, -1, 2), (-2, 1, -1)):
            context.setPositions(
                (reference + displacement + np.asarray(image) @ box) * unit.nanometer
            )
            state = context.getState(getEnergy=True, getForces=True, groups=1 << 31)
            assert state.getPotentialEnergy().value_in_unit(unit.kilojoule_per_mole) == pytest.approx(
                expected_energy, abs=1e-4
            )
            forces = state.getForces(asNumpy=True).value_in_unit(
                unit.kilojoule_per_mole / unit.nanometer
            )
            assert forces == pytest.approx(expected_forces, abs=1e-3)
    context.setParameter("gamd_restraint_k", 0)
    released = context.getState(getEnergy=True, getForces=True, groups=1 << 31)
    assert released.getPotentialEnergy().value_in_unit(unit.kilojoule_per_mole) == 0
    assert np.count_nonzero(released.getForces(asNumpy=True)) == 0


@pytest.mark.parametrize("mode", ["lower-total", "lower-dihedral", "lower-dual"])
@pytest.mark.parametrize("offset", [-100000.0, 0.0, 100000.0])
@pytest.mark.parametrize("displacement", [0.0, 2.0])
def test_actual_boosts_and_force_weights_match_independent_equations(
    tmp_path, mode, offset, displacement
):
    mm = pytest.importorskip("openmm")
    from openmm import unit
    from cadd_md.gamd.engine import make_integrator
    from cadd_md.gamd.science import Boost, dual_bias

    prepared = toy_prepared(tmp_path)
    constant = mm.CustomExternalForce(str(offset))
    constant.addParticle(0, [])
    prepared.system.addForce(constant)
    integrator = make_integrator(short_config(boost_type=mode), prepared.system, 42)
    integrator.setGlobalVariableByName("thermal_energy", 0)
    integrator.setGlobalVariableByName("stepCount", integrator.stage_5_start - 1)
    total = (
        Boost(100 + offset, 0.001, -100 + offset, 100 + offset, offset, 20)
        if mode != "lower-dihedral"
        else None
    )
    torsion = Boost(10, 0.03, -10, 10, 0, 2) if mode != "lower-total" else None
    for suffix, boost in (("Total", total), ("Dihedral", torsion)):
        if boost is None:
            continue
        for key, value in {
            "threshold_energy": boost.threshold,
            "k0": boost.k * (boost.vmax - boost.vmin),
            "Vmin": boost.vmin,
            "Vmax": boost.vmax,
            "Vavg": boost.mean,
            "sigmaV": boost.sigma,
        }.items():
            integrator.setGlobalVariableByName(key + "_" + suffix, value)
    context = mm.Context(prepared.system, integrator, mm.Platform.getPlatformByName("Reference"))
    context.setPositions(prepared.positions + np.array([displacement, 0, 0]) * unit.nanometer)
    context.setVelocities(np.zeros((4, 3)))
    state0 = context.getState(getEnergy=True, getForces=True, groups=1)
    state2 = context.getState(getEnergy=True, getForces=True, groups=4)
    u = (state0.getPotentialEnergy() + state2.getPotentialEnergy()).value_in_unit(
        unit.kilojoule_per_mole
    )
    d = state2.getPotentialEnergy().value_in_unit(unit.kilojoule_per_mole)
    reference = dual_bias(u, d, total, torsion)
    force = reference["force_scale_other"] * state0.getForces(asNumpy=True).value_in_unit(
        unit.kilojoule_per_mole / unit.nanometer
    ) + reference["force_scale_dihedral"] * state2.getForces(asNumpy=True).value_in_unit(
        unit.kilojoule_per_mole / unit.nanometer
    )
    integrator.step(1)
    if total is not None:
        assert integrator.getGlobalVariableByName("StartingPotentialEnergy_Total") == pytest.approx(
            u + reference["boost_dihedral_kj_mol"]
        )
    velocities = (
        context.getState(getVelocities=True)
        .getVelocities(asNumpy=True)
        .value_in_unit(unit.nanometer / unit.picosecond)
    )
    assert velocities == pytest.approx(
        force / 12 * integrator.getGlobalVariableByName("fscale"), abs=1e-10
    )
    for suffix, boost, name in (
        ("Total", total, "boost_total_kj_mol"),
        ("Dihedral", torsion, "boost_dihedral_kj_mol"),
    ):
        if boost is not None:
            assert integrator.getGlobalVariableByName("BoostPotential_" + suffix) == pytest.approx(
                reference[name]
            )


@pytest.mark.parametrize("boost", ["lower-total", "lower-dihedral", "lower-dual"])
def test_all_phases_and_resume_preserve_frames_and_frozen_parameters(tmp_path, boost):
    config = short_config(boost_type=boost)
    prepared = toy_prepared(tmp_path / "preparation")
    calibration = {
        "model_hash": prepared.summary["model_hash"],
        "temperature_kelvin": 310,
        "box_nm": (np.eye(3) * 4).tolist(),
    }
    out = tmp_path / "simulation"
    record = run_replica(prepared, config, out, 42, 0, calibration, 1)
    with (out / "bias.csv").open() as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == 20
    assert len({row["parameter_id"] for row in rows}) == 1
    assert [int(row["step"]) for row in rows] == list(
        range(record["production_start_step"] + 1, record["step"] + 1)
    )
    assert len({c["checkpoint"] for c in record["chunks"]}) == len(record["chunks"])
    assert len(list(out.glob("*.chk"))) == 3
    assert {p.name for p in out.glob("*.chk")} == set(record["checkpoint_retention"]["retained"])
    # Roll back to a committed checkpoint within production, preserving old
    # immutable chunks, then prove that resume duplicates no sampled steps.
    committed = json.loads((out / "committed.json").read_text())
    committed["chunks"] = committed["chunks"][:-1]
    last = committed["chunks"][-1]
    committed.update(
        step=last["end"], checkpoint=next(n for n in last["sha256"] if n.endswith(".chk"))
    )
    (out / "committed.json").write_text(json.dumps(committed))
    resumed = toy_prepared(tmp_path / "preparation")
    record2 = run_replica(
        resumed, config.model_copy(update={"resume": True}), out, 42, 0, calibration, 1
    )
    with (out / "bias.csv").open() as handle:
        rows2 = list(csv.DictReader(handle))
    assert [r["step"] for r in rows2] == [r["step"] for r in rows]
    assert record2["parameters"] == record["parameters"]
    assert rows2 == rows
    assert len(list(out.glob("*.chk"))) == 3
    # Reanalysis executes actual MDTraj CVs from chunked lossless coordinates.
    external = tmp_path / "external.csv"
    with external.open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["replica_index", "step", "measured"])
        writer.writerows((0, row["step"], 0.5) for row in reversed(rows))
    analysis = AnalysisConfig(
        cvs=[
            CV(name="r", kind="distance", selections=["index 0", "index 3"]),
            CV(name="phi", kind="dihedral", selections=[f"index {i}" for i in range(4)]),
            CV(
                name="rmsd",
                kind="rmsd",
                selections=["all"],
                align_selection="index 0 1 2",
                reference_path=prepared.topology_path,
            ),
            CV(name="measured", kind="external", units="nm", column="measured"),
        ],
        external_tables=[external],
        profiles=[
            Profile(name="distance", cvs=["r"], edges=[[0, 0.2, 0.4, 0.6]]),
            Profile(
                name="torsion-distance",
                cvs=["phi", "r"],
                edges=[[-180, -90, 0, 90, 180], [0, 0.2, 0.4, 0.6]],
            ),
        ],
        min_bin_frames=2,
        bootstrap_samples=20,
    )
    report = analyze_gamd(out / "simulation.json", analysis, tmp_path / "analysis")
    assert report["analysis_status"] == "insufficient_sampling"
    assert (tmp_path / "analysis" / "distance.png").is_file()
    assert (tmp_path / "analysis" / "cv_diagnostics" / "rmsd.png").is_file()
    assert "rmsd" in report["cv_diagnostics"]
    assert (tmp_path / "analysis" / "torsion-distance.png").is_file()
    assert report["resolved_cv_selections"]["r"] == [[0], [3]]
    with (tmp_path / "analysis" / "replica_0-coordinates.csv").open() as handle:
        cv_rows = list(csv.DictReader(handle))
    assert all(float(r["measured"]) == 0.5 and np.isfinite(float(r["rmsd"])) for r in cv_rows)
    chunk = record2["chunks"][-1]
    bad = out / chunk["positions"]
    bad.write_bytes(bad.read_bytes() + b"tampered")
    with pytest.raises(ValueError, match="checksum"):
        run_replica(
            toy_prepared(tmp_path / "preparation"),
            config.model_copy(update={"resume": True}),
            out,
            42,
            0,
            calibration,
            1,
        )
    from cadd_md.gamd.trajectory import export_ensemble

    with pytest.raises(ValueError, match="checksum"):
        export_ensemble(out / "simulation.json", tmp_path / "bad-export")
    assert not (tmp_path / "bad-export/trajectory.xtc").exists()
    assert not list((tmp_path / "bad-export").glob("*.pending"))


@pytest.mark.parametrize("changed", ["model_hash", "temperature_kelvin"])
def test_replica_guard_distinguishes_parameter_and_temperature_mismatches(tmp_path, changed):
    prepared = toy_prepared(tmp_path / "prepared")
    calibration = {
        "model_hash": prepared.summary["model_hash"],
        "temperature_kelvin": 310,
        "box_nm": (np.eye(3) * 4).tolist(),
    }
    calibration[changed] = "changed-charge-model" if changed == "model_hash" else 300
    message = "pilot model_hash=changed-charge-model" if changed == "model_hash" else "pilot=300 K"
    with pytest.raises(ValueError, match=message):
        run_replica(prepared, short_config(), tmp_path / "simulation", 42, 0, calibration, 1)


def test_workflow_records_inputs_and_rejects_changed_resume(tmp_path):
    protein = tmp_path / "protein.pdb"
    protein.write_text("identity evidence")
    config = GaMDConfig(
        protein_pdb_path=protein,
        production_ns=1,
        seed=42,
        run_directory=tmp_path / "run",
        registry_path=tmp_path / "registry.sqlite",
    )
    workflow = GaMDWorkflow(config)
    job = workflow.prepare_job()
    assert job.metadata["master_seed"] == 42
    assert str(protein) in job.metadata["input_sha256"]
    assert len(set(job.metadata["stream_seeds"].values())) == len(job.metadata["stream_seeds"])
    protein.write_text("changed")
    with pytest.raises(ValueError, match="checksum"):
        GaMDWorkflow(config.model_copy(update={"resume": True})).prepare_job()


def test_terminal_reducer_preserves_failed_ensemble_without_analysis(tmp_path):
    from caddforge.core import Job, Result
    from caddforge.core.runtime_context import context_from_job

    cfg = GaMDConfig(
        protein_pdb_path="unused.pdb",
        production_ns=1,
        run_directory=tmp_path / "parent",
        registry_path=tmp_path / "registry.sqlite",
    )
    pilot = Job(id="pilot", tool_name="gamd", run_directory=tmp_path / "pilot")
    child = Job(
        id="replica", tool_name="gamd", run_directory=tmp_path / "replica", metadata={"seed": 1}
    )
    parent = Job(id="parent", tool_name="gamd", run_directory=cfg.run_directory)
    Result("pilot", "gamd", JobStatus.FAILED).save(tmp_path / "pilot/results/result_record.json")
    result = GaMDWorkflow(cfg, role="finalize", pilot_job=pilot, replica_jobs=[child]).run(
        parent, context_from_job(parent)
    )
    assert result.status == JobStatus.FAILED
    assert result.paths["replicas_manifest"].is_file()
    assert "analysis" not in result.paths


def install_toy_preparation_and_pilot(tmp_path, monkeypatch, allocated=False):
    """Share deterministic model/charge preparation across lifecycle regressions."""
    from cadd_md.gamd.preparation import atomic_json
    from cadd_md.gamd import engine, preparation

    preparation_calls = []

    def prepare(cfg, out, seed):
        from cadd_md.structure_contract import sha256_file

        preparation_calls.append(cfg.amber_topology_path)
        prepared = toy_prepared(out)
        if cfg.amber_topology_path is None:
            # A second automatic fit could return different ligand charges.
            assert len(preparation_calls) == 1
        else:
            assert cfg.amber_topology_path.read_text() == "fixed parameters"
            assert cfg.amber_coordinates_path.read_text() == "pristine coordinates"
            assert cfg.amber_mapping_path.read_text() == "{}"
            if allocated:
                assert cfg.amber_topology_path.is_relative_to(tmp_path / "node-scratch")
        (out / "prepared.prmtop").write_text("fixed parameters")
        (out / "prepared.inpcrd").write_text("pristine coordinates")
        (out / "atom_mapping.json").write_text("{}")
        prepared.summary.update(
            status="completed",
            file_sha256={
                name: sha256_file(out / name)
                for name in ("prepared.prmtop", "prepared.inpcrd", "atom_mapping.json")
            },
        )
        atomic_json(out / "preparation_summary.json", prepared.summary)
        return prepared

    monkeypatch.setattr(preparation, "prepare_system", prepare)

    def pilot(prepared, cfg, out, master, cpus, publish=None):
        record = {
            "model_hash": prepared.summary["model_hash"],
            "temperature_kelvin": 310,
            "box_nm": (np.eye(3) * 4).tolist(),
            "pilot_ns": 2.0,
        }
        atomic_json(out / "calibration.json", record)
        return record

    monkeypatch.setattr(engine, "run_pilot", pilot)
    return preparation_calls


@pytest.mark.parametrize("fail_replica", [False, True])
@pytest.mark.parametrize("allocated", [False, True])
@pytest.mark.parametrize("trajectory_format", ["xtc", "dcd"])
def test_submission_runs_registered_independent_replicas_and_reducer(
    tmp_path, monkeypatch, fail_replica, allocated, trajectory_format
):
    from cadd_md.gamd.preparation import atomic_json
    from cadd_md.gamd import engine
    from caddforge.core.execution import load_result_for_job

    monkeypatch.chdir(tmp_path)

    if allocated:
        from caddforge.core.runtime_context import allocated_runtime_context

        monkeypatch.setenv("SLURM_JOB_ID", "123")
        monkeypatch.setenv("SLURM_TMPDIR", str(tmp_path / "node-scratch"))
        monkeypatch.setattr(
            "caddforge.core.backends.local.local_runtime_context", allocated_runtime_context
        )

    protein = tmp_path / "placeholder.pdb"
    protein.write_text("software fixture")
    config = short_config().model_copy(
        update={
            "protein_pdb_path": protein,
            "repeats": 3,
            "seed": 42,
            "trajectory_format": trajectory_format,
            "run_directory": tmp_path / "parent",
            "registry_path": tmp_path / "registry.sqlite",
            "export_results": True,
            "job_name": "ensemble",
        }
    )
    if allocated:
        config.analysis = AnalysisConfig(
            cvs=[
                CV(name="r", kind="distance", selections=["index 0", "index 3"]),
                CV(name="fit", kind="rmsd", selections=["all"], align_selection="index 0 1 2"),
            ],
            profiles=[Profile(name="distance", cvs=["r"], edges=[[0, 0.2, 0.4, 0.6]])],
            min_bin_frames=2,
            bootstrap_samples=20,
        )
    preparation_calls = install_toy_preparation_and_pilot(tmp_path, monkeypatch, allocated)
    original = engine.run_replica

    def replica(prepared, cfg, out, master, index, *args, **kwargs):
        if fail_replica and index == 1:
            raise ValueError("deliberate replica failure")
        return original(prepared, cfg, out, master, index, *args, **kwargs)

    monkeypatch.setattr(engine, "run_replica", replica)
    job = GaMDWorkflow(config).submit()
    result = load_result_for_job(job)
    assert result.status == (JobStatus.FAILED if fail_replica else JobStatus.COMPLETED)
    assert result.metrics["repeats_total"] == 3
    assert result.metrics["repeats_completed"] == (2 if fail_replica else 3)
    export = tmp_path / "ensemble"
    assert len(list(tmp_path.glob("ensemble*"))) == 1
    assert (export / "gamd/replicas_manifest.csv").is_file()
    assert (export / "pilot/gamd/simulation/calibration.json").is_file()
    assert (export / "export_index.json").is_file()
    if not fail_replica:
        assert (export / f"gamd/trajectory.{trajectory_format}").is_file()
    assert len(set(job.metadata["seeds"])) == 3
    assert len(preparation_calls) == 4
    assert sum(p is None for p in preparation_calls) == 1
    pilot_result = load_result_for_job(
        Job.from_metadata_dict(json.loads((tmp_path / "parent/pilot/metadata.json").read_text()))
    )
    for index in range(3):
        replica_job = Job.from_metadata_dict(
            json.loads((tmp_path / f"parent/replica_{index}/metadata.json").read_text())
        )
        child_result = load_result_for_job(replica_job)
        assert replica_job.metadata["export_results"] is False
        assert (export / f"replica_{index}/result_record.json").is_file()
        if not fail_replica or index != 1:
            assert child_result.extra["preparation_source_job_id"] == pilot_result.job_id
            assert len(list((child_result.paths["simulation_record"].parent).glob("*.chk"))) == 3
    with result.paths["replicas_manifest"].open() as handle:
        entries = list(csv.DictReader(handle))
    assert len(entries) == 3
    if not fail_replica:
        import mdtraj as md

        analysis = json.loads(result.paths["analysis"].read_text())
        for diagnostic in analysis["boost_diagnostics"]:
            calibration = diagnostic["calibration"]
            for path in [calibration["history_csv"], calibration["screen_csv"],
                         *(figure["path"] for figure in calibration["figures"])]:
                assert Path(path).is_file()
                assert Path(path).is_relative_to(result.paths["output_dir"])
                exported = export / "gamd" / Path(path).relative_to(result.paths["output_dir"])
                assert exported.is_file()
        assert result.paths["trajectory"].parent == result.paths["output_dir"]
        assert result.paths["trajectory"].suffix == f".{trajectory_format}"
        combined = md.load(str(result.paths["trajectory"]), top=str(result.paths["topology"]))
        assert combined.n_frames == 60
        if trajectory_format == "xtc":
            assert combined.time == pytest.approx(np.arange(1, 61) * config.report_interval_ps)
        with result.paths["trajectory_manifest"].open() as handle:
            ranges = list(csv.DictReader(handle))
        assert [int(r["start_frame"]) for r in ranges] == [0, 20, 40]
        assert [int(r["end_frame_exclusive"]) for r in ranges] == [20, 40, 60]
        for i, entry in enumerate(entries):
            assert Path(entry["trajectory"]).suffix == f".{trajectory_format}"
            child = md.load(entry["trajectory"], top=entry["topology"])
            assert combined.xyz[i * 20:(i + 1) * 20] == pytest.approx(child.xyz, abs=1e-6)
            if trajectory_format == "xtc":
                with Path(entry["bias"]).open() as handle:
                    times = [float(row["time_ps"]) for row in csv.DictReader(handle)]
                assert child.time == pytest.approx(times)
        # Existing completed runs can acquire new exports/plots without MD.
        analysis_config = GaMDConfig(
            mode="analyze", source_result_path=result.paths["result_record"],
            analysis=config.analysis, run_directory=tmp_path / "reanalyzed",
            registry_path=config.registry_path,
            trajectory_format="dcd" if trajectory_format == "xtc" else "xtc",
        )
        reanalyzed = GaMDWorkflow(analysis_config).submit()
        reanalysis_result = load_result_for_job(reanalyzed)
        assert reanalysis_result.status == JobStatus.COMPLETED
        assert reanalysis_result.paths["trajectory"].suffix != result.paths["trajectory"].suffix
        exported = md.load(str(reanalysis_result.paths["trajectory"]),
                           top=str(reanalysis_result.paths["topology"]))
        assert exported.xyz == pytest.approx(combined.xyz, abs=0.00051)
        if allocated:
            report = reanalysis_result.paths["analysis"].read_text()
            assert "/.inputs/" not in report
            assert "/node-scratch/" not in report
    assert ("analysis" in result.paths) != fail_replica
    if allocated and not fail_replica:
        report = json.loads(result.paths["analysis"].read_text())
        assert "/.inputs/" not in json.dumps(report)
        assert "/node-scratch/" not in json.dumps(report)
        for profile in report["profiles"].values():
            assert all(Path(p).is_file() for p in profile["tables"])
    if fail_replica:
        # Resume an older completed pilot whose Result predates explicit Amber
        # output ports, and replace a failed replica's independently fitted model.
        pilot_result.paths.pop("prepared_topology")
        pilot_result.paths.pop("prepared_coordinates")
        pilot_result.extra.pop("preparation_summary_sha256")
        atomic_json(pilot_result.paths["result_record"], pilot_result.to_dict())
        failed_preparation = tmp_path / "parent/replica_1/results/gamd/preparation"
        cached = json.loads((failed_preparation / "preparation_summary.json").read_text())
        cached["model_hash"] = "old-independent-charge-fit"
        atomic_json(failed_preparation / "preparation_summary.json", cached)
        monkeypatch.setattr(engine, "run_replica", original)
        if not allocated and trajectory_format == "xtc":
            # Exercise the documented CLI continuation using the saved parent
            # config, alongside the Python path in the other graph variants.
            from importlib import metadata

            import yaml
            from typer.testing import CliRunner
            from caddforge import plugins
            from caddforge.cli.main import app

            entries = [
                e for e in metadata.entry_points(group="caddforge.tools") if e.name == "md-gamd"
            ]
            monkeypatch.setattr(plugins, "_iter_tool_entry_points", lambda: entries)
            monkeypatch.delenv("CADD_FORGE_DEV_PLUGINS", raising=False)
            monkeypatch.chdir(tmp_path)
            payload = json.loads((config.run_directory / "config.json").read_text())
            payload.update(resume=True, run_directory=str(config.run_directory))
            resume_path = tmp_path / "resume.yaml"
            resume_path.write_text(yaml.safe_dump(payload))
            continued = CliRunner().invoke(app, ["run", "md", "gamd", "--config", str(resume_path)])
            assert continued.exit_code == 0, continued.output
            resumed = Job.from_metadata_dict(json.loads((config.run_directory / "metadata.json").read_text()))
            assert resumed.id == job.id
        else:
            resumed = GaMDWorkflow(config.model_copy(update={"resume": True})).submit()
        resumed_result = load_result_for_job(resumed)
        assert resumed_result.status == JobStatus.COMPLETED
        assert resumed_result.metrics["repeats_completed"] == 3
        assert len(preparation_calls) == 5
        assert sum(p is None for p in preparation_calls) == 1
        archives = list(failed_preparation.parent.glob("preparation-attempt-*"))
        assert len(archives) == 1
        archived = json.loads((archives[0] / "preparation_summary.json").read_text())
        assert archived["model_hash"] == "old-independent-charge-fit"
    if not fail_replica:
        from caddforge.pipeline.executor import PipelineExecutor
        from caddforge.pipeline.spec import PipelineSpec
        from cadd_md.tool import GaMDTool

        spec = PipelineSpec(
            name="artifacts",
            defaults={
                "run_directory": tmp_path / "pipeline",
                "registry_path": tmp_path / "registry.sqlite",
            },
            stages=[{"id": "sampling", "tool": "md/gamd"}],
        )
        artifacts = PipelineExecutor(spec)._artifacts_from_result(spec.stages[0], result, GaMDTool)
        assert len(artifacts["trajectories"].paths) == 3
        assert len(artifacts["topologies"].paths) == 3
        assert len(artifacts["bias_tables"].paths) == 3
        assert artifacts["trajectories"].metadata["path_collection"] is True
        assert all(p.is_file() for p in artifacts["trajectories"].paths)
        # The same canonical result can be analyzed as a new standard job.
        config2 = GaMDConfig(
            mode="analyze",
            source_result_path=result.paths["result_record"],
            seed=42,
            run_directory=tmp_path / "analysis-job",
            registry_path=tmp_path / "registry.sqlite",
        )
        result2 = load_result_for_job(GaMDWorkflow(config2).submit())
        assert result2.status == JobStatus.COMPLETED
        assert result2.paths["analysis"].is_file()


def test_cv_preflight_rejects_empty_selection_before_dynamics(tmp_path):
    from cadd_md.gamd.analysis import validate_cv_contract

    prepared = toy_prepared(tmp_path)
    config = AnalysisConfig(cvs=[CV(name="r", kind="distance", selections=["index 0", "index 99"])])
    with pytest.raises(ValueError, match="Empty CV"):
        validate_cv_contract(prepared.topology_path, config)


def test_pilot_extensions_and_resume_after_last_committed_block(tmp_path, monkeypatch):
    pytest.importorskip("openmm")
    from types import SimpleNamespace
    from openmm import app, unit
    from cadd_md.gamd import engine

    prepared = toy_prepared(tmp_path / "preparation")
    config = short_config().model_copy(
        update={
            "phases": short_config().phases.model_copy(
                update={"pilot_npt_ns": 2.0, "pilot_max_ns": 3.0, "pilot_extension_ns": 1.0}
            )
        }
    )
    volumes = [64.0, 70.0, 67.0, 65.0, 65.0, 65.0]
    interrupted = False

    class Simulation:
        def __init__(self, *args, **kwargs):
            self.currentStep = 0
            self.context = SimpleNamespace(reinitialize=lambda **kw: None)

        def step(self, steps):
            self.currentStep += steps

        def saveCheckpoint(self, path):
            nonlocal interrupted
            Path(path).write_text(str(self.currentStep))
            if Path(path).name == "pilot-2.0.chk" and not interrupted:
                interrupted = True
                raise RuntimeError("pilot worker crashed before commit")

        def loadCheckpoint(self, path):
            self.currentStep = int(Path(path).read_text())

    def state(sim, *args):
        block = (sim.currentStep - 1) // config.steps(500)
        box = np.eye(3) * volumes[block] ** (1 / 3) * unit.nanometer
        return SimpleNamespace(
            getPeriodicBoxVectors=lambda **kw: box,
            getPotentialEnergy=lambda: 0 * unit.kilojoule_per_mole,
        )

    monkeypatch.setattr(app, "Simulation", Simulation)
    monkeypatch.setattr(engine, "initial_relaxation", lambda *args: None)
    monkeypatch.setattr(engine, "check_state", state)
    out = tmp_path / "pilot"
    with pytest.raises(RuntimeError, match="pilot worker crashed"):
        engine.run_pilot(prepared, config, out, 42, 1)
    assert json.loads((out / "pilot_progress.json").read_text())["elapsed_ns"] == 1.5
    record = engine.run_pilot(prepared, config.model_copy(update={"resume": True}), out, 42, 1)
    assert record["pilot_ns"] == 3
    assert record["volume_nm3"] == pytest.approx(65)
    assert {p.name for p in out.glob("*.chk")} == {"pilot-2.0.chk", "pilot-2.5.chk", "pilot-3.0.chk"}
    (out / "calibration.json").unlink()
    resumed = engine.run_pilot(prepared, config.model_copy(update={"resume": True}), out, 42, 1)
    assert resumed["box_nm"] == record["box_nm"]


@pytest.mark.parametrize("prefix_length", [1, 2, 4, 5, 6, 7, 8])
def test_checkpoint_replay_across_each_gamd_phase_is_exact_on_reference(tmp_path, prefix_length):
    import shutil

    from cadd_md.gamd.checkpoints import prune_checkpoints

    prepared = toy_prepared(tmp_path / "preparation")
    config = short_config()
    calibration = {
        "model_hash": prepared.summary["model_hash"],
        "temperature_kelvin": 310,
        "box_nm": (np.eye(3) * 4).tolist(),
    }
    baseline = tmp_path / "baseline"
    out = tmp_path / "interrupted"

    def preserve_crash_frontier(*, files):
        committed = json.loads((baseline / "committed.json").read_text())
        prune_checkpoints(baseline, committed)
        if len(committed["chunks"]) == prefix_length:
            # Capture the same stochastic execution before it continues. An
            # independent seeded Context is not a checkpoint replay oracle.
            out.mkdir()
            for path in baseline.iterdir():
                shutil.copyfile(path, out / path.name)

    run_replica(prepared, config, baseline, 42, 0, calibration, 1, publish=preserve_crash_frontier)
    expected = (baseline / "bias.csv").read_text()
    assert len(list(out.glob("*.chk"))) == min(3, prefix_length)

    def crash_after_commit(*, files):
        committed = json.loads((out / "committed.json").read_text())
        prune_checkpoints(out, committed)
        if len(committed["chunks"]) == prefix_length + 1:
            raise RuntimeError("worker interrupted after checkpoint commit")

    resume = config.model_copy(update={"resume": True})
    with pytest.raises(RuntimeError, match="worker interrupted"):
        run_replica(
            toy_prepared(tmp_path / "preparation"),
            resume,
            out,
            42,
            0,
            calibration,
            1,
            publish=crash_after_commit,
        )
    assert len(list(out.glob("*.chk"))) == min(3, prefix_length + 1)
    run_replica(
        toy_prepared(tmp_path / "preparation"),
        resume,
        out, 42, 0, calibration, 1,
    )
    assert len(list(out.glob("*.chk"))) == 3
    assert (out / "bias.csv").read_text() == expected


def test_legacy_checkpoint_history_is_migrated_after_verified_resume(tmp_path):
    from cadd_md.structure_contract import sha256_file

    config = short_config()
    prepared = toy_prepared(tmp_path / "preparation")
    calibration = {
        "model_hash": prepared.summary["model_hash"], "temperature_kelvin": 310,
        "box_nm": (np.eye(3) * 4).tolist(),
    }
    out = tmp_path / "legacy"
    # Retain all native files to recreate an existing pre-retention run.
    run_replica(prepared, config, out, 42, 0, calibration, 1, publish=lambda **kwargs: None)
    expected = (out / "bias.csv").read_bytes()
    manifest = json.loads((out / "committed.json").read_text())
    manifest.pop("checkpoint_retention")
    for chunk in manifest["chunks"]:
        name = chunk.pop("checkpoint")
        chunk["sha256"][name] = sha256_file(out / name)
    (out / "committed.json").write_text(json.dumps(manifest))
    assert len(list(out.glob("*.chk"))) > 3
    record = run_replica(
        toy_prepared(tmp_path / "preparation"), config.model_copy(update={"resume": True}),
        out, 42, 0, calibration, 1,
    )
    assert len(list(out.glob("*.chk"))) == 3
    assert (out / "bias.csv").read_bytes() == expected
    assert sum(n.endswith(".chk") for c in record["chunks"] for n in c["sha256"]) == 3


@pytest.mark.parametrize("changed", ["checkpoint", "positions"])
def test_resume_still_rejects_changed_committed_data_after_checkpoint_pruning(tmp_path, changed):
    config = short_config()
    prepared = toy_prepared(tmp_path / "preparation")
    calibration = {
        "model_hash": prepared.summary["model_hash"], "temperature_kelvin": 310,
        "box_nm": (np.eye(3) * 4).tolist(),
    }
    out = tmp_path / "simulation"
    record = run_replica(prepared, config, out, 42, 0, calibration, 1)
    name = record["checkpoint"] if changed == "checkpoint" else next(
        c["positions"] for c in record["chunks"] if "positions" in c
    )
    (out / name).write_bytes(b"corrupted data")
    with pytest.raises(ValueError, match="checksum mismatch"):
        run_replica(
            toy_prepared(tmp_path / "preparation"), config.model_copy(update={"resume": True}),
            out, 42, 0, calibration, 1,
        )

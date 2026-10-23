"""Synthetic production verifies precision, retirement and nonintegrating recovery."""

import csv
import json

import numpy as np
import pytest
from cadd_md.gamd.engine import run_replica
from cadd_md.gamd.trajectory import export_ensemble, production_chunks
from test_gamd_execution import short_config, toy_prepared


@pytest.mark.parametrize("format", ["xtc", "dcd"])
def test_archive_retires_only_after_verified_production_and_recovers_without_integration(
    tmp_path, monkeypatch, format
):
    config = short_config(coordinate_storage="trajectory", trajectory_format=format)
    prepared = toy_prepared(tmp_path / "preparation")
    calibration = {
        "model_hash": prepared.summary["model_hash"],
        "temperature_kelvin": 310,
        "box_nm": (np.eye(3) * 4).tolist(),
    }
    out = tmp_path / "simulation"
    record = run_replica(prepared, config, out, 42, 0, calibration, 1)
    assert record["schema_version"] == 2
    assert record["coordinate_archive"]["frames"] == 20
    assert not list(out.glob("*.npy"))
    assert len(list(out.glob("*.chk"))) == 3
    assert (
        json.loads((out / "artifact_retirement.json").read_text())["state"]
        == "complete"
    )
    chunks = list(production_chunks(out, record, 4))
    assert sum(len(xyz) for _, xyz, _ in chunks) == 20
    with (out / "bias.csv").open() as handle:
        assert [r for _, _, data in chunks for r in data] == list(
            csv.DictReader(handle)
        )
    from cadd_md.gamd import CV, AnalysisConfig, Profile
    from cadd_md.gamd.analysis import analyze_gamd

    analysis = AnalysisConfig(
        cvs=[CV(name="distance", kind="distance", selections=["index 0", "index 3"])],
        profiles=[Profile(name="distance", cvs=["distance"], edges=[[0, 0.5, 1]])],
        min_bin_frames=2,
        bootstrap_samples=20,
    )
    result = analyze_gamd(out / "simulation.json", analysis, tmp_path / "analysis")
    assert result["resolved_cv_selections"]["distance"] == [[0], [3]]
    # Recover the narrow crash window after authority commit but before intent.
    (out / "artifact_retirement.json").unlink()
    before = (out / "bias.csv").read_bytes()
    import cadd_md.gamd.engine as engine

    monkeypatch.setattr(
        engine,
        "_advance",
        lambda *a, **k: pytest.fail("Completed archive reintegrated"),
    )
    replay = run_replica(
        toy_prepared(tmp_path / "preparation"),
        config.model_copy(update={"resume": True}),
        out,
        42,
        0,
        calibration,
        1,
    )
    assert replay == record
    assert (out / "artifact_retirement.json").exists()
    assert (out / "bias.csv").read_bytes() == before
    export = export_ensemble(
        out / "simulation.json", tmp_path / "combined", trajectory_format=format
    )
    assert export["trajectory"].is_file()
    # A changed authority must fail closed; no integration/reconstruction fallback.
    with (out / f"trajectory.{format}").open("ab") as handle:
        handle.write(b"corrupt")
    with pytest.raises(ValueError, match="checksum"):
        list(production_chunks(out, record, 4))


def test_compaction_failure_keeps_original_chunks_and_journal(tmp_path, monkeypatch):
    from cadd_md.gamd.archive import compact_record
    from openmm import app

    config = short_config()
    prepared = toy_prepared(tmp_path / "preparation")
    out = tmp_path / "simulation"
    record = run_replica(
        prepared,
        config,
        out,
        42,
        0,
        {
            "model_hash": prepared.summary["model_hash"],
            "temperature_kelvin": 310,
            "box_nm": (np.eye(3) * 4).tolist(),
        },
        1,
    )
    # Wrong frame coordinates must never authorize deletion.
    import cadd_md.gamd.archive as archive

    real = archive.read_frames
    monkeypatch.setattr(archive, "read_frames", lambda *args: real(*args) + 1)
    before = (out / "committed.json").read_bytes()
    with pytest.raises(ValueError, match="rounding"):
        compact_record(out, record, app.PDBFile(str(out / "topology.pdb")).topology)
    assert list(out.glob("*.npy"))
    assert not (out / "artifact_retirement.json").exists()
    assert (out / "committed.json").read_bytes() == before


def test_storage_policy_is_observational_and_partial_runs_keep_lossless_chunks(
    tmp_path, monkeypatch
):
    import cadd_md.gamd.engine as engine

    prepared = toy_prepared(tmp_path / "preparation")
    calibration = {
        "model_hash": prepared.summary["model_hash"],
        "temperature_kelvin": 310,
        "box_nm": (np.eye(3) * 4).tolist(),
    }
    config = short_config()
    full = tmp_path / "full"
    run_replica(prepared, config, full, 42, 0, calibration, 1)
    compact = tmp_path / "compact"
    record = run_replica(
        toy_prepared(tmp_path / "preparation"),
        config.model_copy(update={"coordinate_storage": "trajectory"}),
        compact,
        42,
        0,
        calibration,
        1,
    )
    assert (compact / "bias.csv").read_bytes() == (full / "bias.csv").read_bytes()
    full_record = json.loads((full / "simulation.json").read_text())
    assert (compact / record["checkpoint"]).read_bytes() == (
        full / full_record["checkpoint"]
    ).read_bytes()
    real = engine._advance

    def crash(simulation, count, progress):
        if progress.stage.endswith("/production") and progress.current >= 10:
            raise RuntimeError("synthetic crash")
        return real(simulation, count, progress)

    # Crash at a later production boundary, leaving a committed NPY chunk.
    monkeypatch.setattr(engine, "_advance", crash)
    partial = tmp_path / "partial"
    with pytest.raises(RuntimeError, match="synthetic crash"):
        run_replica(
            toy_prepared(tmp_path / "preparation"),
            config.model_copy(update={"coordinate_storage": "trajectory"}),
            partial,
            42,
            0,
            calibration,
            1,
        )
    assert list(partial.glob("*.npy"))
    assert json.loads((partial / "committed.json").read_text())["schema_version"] == 1
    assert not (partial / "artifact_retirement.json").exists()


def test_archive_publication_outage_preserves_scratch_chunks_and_blocks_retirement(
    tmp_path, monkeypatch
):
    from cadd_md.gamd.runtime import RuntimeFiles
    from caddforge.core.artifact_retirement import retire_artifacts
    from caddforge.core.artifact_sync import ArtifactSyncQueue
    from caddforge.core.filesystem import copy_verified
    from test_gamd_runtime import runtime_job

    runtime_config, job, context = runtime_job(tmp_path, monkeypatch)
    config = short_config(coordinate_storage="trajectory")
    prepared = toy_prepared(tmp_path / "preparation")
    calibration = {
        "model_hash": prepared.summary["model_hash"],
        "temperature_kelvin": 310,
        "box_nm": (np.eye(3) * 4).tolist(),
    }
    real = ArtifactSyncQueue._copy_atomically

    def outage(source, destination):
        if destination.suffix == ".xtc":
            raise OSError("synthetic trajectory publication outage")
        return real(source, destination)

    monkeypatch.setattr(ArtifactSyncQueue, "_copy_atomically", staticmethod(outage))
    with RuntimeFiles(runtime_config, context, job.id) as runtime:
        monkeypatch.setattr(runtime.queue, "start", lambda: None)
        run_replica(
            prepared,
            config,
            runtime.work / "simulation",
            42,
            0,
            calibration,
            1,
            publish=runtime.publish,
        )
        runtime.publish(final=True)
    assert not runtime.sync_report()["complete"]
    local = runtime.work / "simulation"
    shared = runtime.output / "simulation"
    assert list(local.glob("*.npy"))
    assert list(shared.glob("*.npy"))
    assert not (shared / "trajectory.xtc").exists()
    # Recover the closed tree; only then may either copy of the NPY data expire.
    for source in local.iterdir():
        if source.is_file() and not source.name.startswith("."):
            copy_verified(source, shared / source.name)
    assert retire_artifacts(shared)["state"] == "complete"
    assert retire_artifacts(local)["state"] == "complete"
    assert not list(shared.glob("*.npy"))
    assert not list(local.glob("*.npy"))


def test_default_and_legacy_resume_storage_policies(tmp_path):
    from cadd_md.gamd import GaMDConfig, GaMDWorkflow

    source = tmp_path / "protein.pdb"
    source.write_text("synthetic identity")
    config = GaMDConfig(
        protein_pdb_path=source,
        production_ns=1,
        run_directory=tmp_path / "run",
        registry_path=tmp_path / "registry.sqlite",
    )
    assert config.coordinate_storage == "trajectory"
    job = GaMDWorkflow(config).prepare_job()
    assert job.metadata["coordinate_storage"] == "trajectory"
    with pytest.raises(ValueError, match="pinned job policy"):
        GaMDWorkflow(
            config.model_copy(
                update={"resume": True, "coordinate_storage": "full_precision"}
            )
        ).prepare_job()
    with pytest.raises(ValueError, match="pinned archive policy"):
        GaMDWorkflow(
            config.model_copy(update={"resume": True, "trajectory_format": "dcd"})
        ).prepare_job()
    job.metadata.pop("coordinate_storage")
    job.metadata.pop("storage_trajectory_format")
    job.save_metadata(job.run_directory / "metadata.json")
    legacy = config.model_copy(update={"resume": True})
    GaMDWorkflow(legacy).prepare_job()
    assert legacy.coordinate_storage == "full_precision"


def test_compressed_xtc_preserves_sample_mapping_with_declared_rounding(tmp_path):
    """More than nine atoms exercises XTC compression, rather than raw floats."""
    from cadd_md.gamd.archive import compact_record
    from cadd_md.gamd.trajectory import trajectory_writer
    from caddforge.core.filesystem import file_sha256
    from openmm import Vec3, app, unit

    topology = app.Topology()
    chain = topology.addChain()
    for index in range(16):
        topology.addAtom("CA", app.element.carbon, topology.addResidue("ALA", chain))
    box = tuple(Vec3(*row) for row in np.eye(3) * 5) * unit.nanometer
    topology.setPeriodicBoxVectors(box)
    rng = np.random.default_rng(55)
    xyz = rng.uniform(1, 3, (20, 16, 3))
    np.save(tmp_path / "chunk.npy", xyz)
    rows = [
        {
            "step": str(i + 1),
            "time_ps": str((i + 1) * 0.002),
            "phase": "production",
            "parameter_id": "frozen",
            "replica_index": "0",
        }
        for i in range(20)
    ]
    for name in ("chunk.csv", "bias.csv"):
        with (tmp_path / name).open("w", newline="") as handle:
            writer = csv.DictWriter(handle, list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    with (tmp_path / "topology.pdb").open("w") as handle:
        app.PDBFile.writeFile(topology, xyz[0] * unit.nanometer, handle)
    with trajectory_writer(tmp_path / "trajectory.xtc", topology, 2, 1, 1) as writer:
        for frame in xyz:
            writer.writeModel(frame * unit.nanometer, periodicBoxVectors=box)
    record = {
        "schema_version": 1,
        "trajectory": "trajectory.xtc",
        "trajectory_format": "xtc",
        "bias": "bias.csv",
        "topology": "topology.pdb",
        "topology_sha256": file_sha256(tmp_path / "topology.pdb"),
        "timestep_fs": 2,
        "report_interval_ps": 0.002,
        "production_start_step": 0,
        "step": 20,
        "replica_index": 0,
        "parameter_id": "frozen",
        "box_nm": (np.eye(3) * 5).tolist(),
        "chunks": [
            {
                "start": 0,
                "end": 20,
                "positions": "chunk.npy",
                "bias": "chunk.csv",
                "frames": 20,
                "sha256": {
                    name: file_sha256(tmp_path / name)
                    for name in ("chunk.npy", "chunk.csv")
                },
            }
        ],
    }
    archive = compact_record(tmp_path, record, topology)
    assert 1e-5 < archive["coordinate_archive"]["max_observed_error_nm"] < 0.000501
    batches = list(production_chunks(tmp_path, archive, 16))
    decoded = np.concatenate([batch for _, batch, _ in batches])
    assert np.max(np.abs(decoded - xyz)) < 0.000501
    assert [row for _, _, data in batches for row in data] == rows

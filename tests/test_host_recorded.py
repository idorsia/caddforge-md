"""Replay deterministic outputs through the installed bridge without engine sampling."""

from pathlib import Path
import base64
import json
from uuid import uuid4
import pytest
from caddforge.core import Job, Result, JobStatus
from caddforge.core.filesystem import file_sha256
from caddforge.core.lifecycle import persist_result
from caddforge.host.conformance import check_descriptor
from test_host_structures import client


def replay(
    client,
    name,
    directory,
    paths,
    metrics=None,
    status=JobStatus.COMPLETED,
    binding=None,
):
    root = Path(client.env["CADDFORGE_HOST_ROOT"])
    descriptor = check_descriptor(client, "md/" + name)
    identifier = uuid4().hex
    reviews = root / "reviews"
    reviews.mkdir(exist_ok=True)
    (reviews / f"{identifier}.json").write_text(
        json.dumps(dict(snapshot=dict(descriptor=descriptor)))
    )
    job = Job(
        identifier,
        name,
        backend="local",
        run_directory=directory,
        metadata=dict(
            host_review=identifier,
            section="md",
            host_input_sha256={"ligand_template": ["c" * 64]} if binding else {},
            host_preparation={"binding": binding or {}},
            host_outputs=[port["result_path_key"] for port in descriptor["outputs"]],
            host_projection=True,
        ),
    )
    result = Result(identifier, name, status, metrics=metrics or {}, paths=paths)
    persist_result(job, result, registry_path=root / "registry.sqlite")
    return {
        r["name"]: r["asset"]
        for r in client.call("results", job=identifier)["rows"]
        if r.get("available")
    }


@pytest.fixture
def directory(client):
    if (
        "producer-review.v1"
        not in client.call("hello", protocol=[1, 0])["capabilities"]
    ):
        pytest.skip("Requires coordinated Host producer review")
    path = Path(client.env["CADDFORGE_HOST_ROOT"]) / "runs" / uuid4().hex
    path.mkdir(parents=True)
    return path


@pytest.mark.parametrize("name", ["grand", "inducia"])
@pytest.mark.parametrize("fault", ["none", "swapped", "absent", "map"])
def test_pocket(client, directory, name, fault):
    from rdkit import Chem
    from test_grand_pocket import (
        generated_system,
        select,
        pocket_coordinates,
        write_pocket,
    )
    from cadd_md.grand.pocket import PocketManifest

    topology, xyz = generated_system()
    selection = select(topology, xyz)
    output, center = pocket_coordinates(topology, xyz, xyz, selection)
    pdb = directory / "complex.pdb"
    structure = write_pocket(
        topology,
        output,
        pdb,
        selection,
        frame_index=7,
        center_view_nm=center,
        ligand_resname="LIG",
    )
    ligand = directory / "ligand.sdf"
    mol = Chem.MolFromSmiles("C")
    conf = Chem.Conformer(1)
    conf.SetAtomPosition(0, output[3] * 10)
    mol.AddConformer(conf)
    with Chem.SDWriter(str(ligand)) as writer:
        writer.write(mol)
    source = directory / "manifest.json"
    source.write_text(
        PocketManifest(
            structure=structure,
            selection=selection,
            complex_sha256=file_sha256(pdb),
            source_archive_sha256="a" * 64,
            ligand_resname="LIG",
            ligand_template_sha256="b" * 64,
            ligand_sha256=file_sha256(ligand),
            ligand_atom_mapping={3: 1 if fault == "map" else 0},
        ).model_dump_json()
    )
    if fault == "swapped":
        ligand.write_text("unrelated")
    if fault == "absent":
        ligand.unlink()
    paths = (
        dict(
            representative_pocket_complex=pdb,
            pocket_manifest=source,
            representative_ligand=ligand,
        )
        if name == "grand"
        else dict(best_complex=pdb, best_pocket_manifest=source, best_ligand=ligand)
    )
    files = replay(
        client,
        name,
        directory,
        paths,
        {"best_pose_id": "pose-3"},
        binding=dict(template_sha256="c" * 64, resolved_ligand_sha256="b" * 64),
    )
    data = json.loads(
        base64.b64decode(
            client.call("download", handle=files["pocket_identity"]["handle"])["data"]
        )
    )
    assert data["status"] == ("verified" if fault == "none" else "partial")
    assert data["selection"]["structure"]["source_frame"] == 7
    if name == "grand" and fault == "none":
        changed = replay(
            client,
            name,
            directory,
            paths,
            binding=dict(template_sha256="c" * 64, resolved_ligand_sha256="a" * 64),
        )
        evidence = json.loads(
            base64.b64decode(
                client.call("download", handle=changed["pocket_identity"]["handle"])[
                    "data"
                ]
            )
        )
        assert evidence["status"] == "partial"


@pytest.mark.parametrize("name", ["plain-md", "gamd"])
def test_production_clock(client, directory, name):
    from test_host_structures import sample
    from test_host_handoffs import run
    from cadd_md.trajectory_metadata import topology_record
    from openmm.app import PDBFile
    import csv, io
    from zipfile import ZipFile

    pdb, traj = sample(directory, "xtc")
    topology = directory / "topology.json"
    topology.write_text(json.dumps(topology_record(PDBFile(str(pdb)).topology)))
    manifest = directory / "simulation.json"
    manifest.write_text(
        json.dumps(
            dict(
                sources=[
                    dict(
                        id=f"rep_{n}",
                        topology_path=str(topology),
                        trajectory_path=str(traj),
                        trajectory_format="xtc",
                        sampling_semantics="biased" if name == "gamd" else "unbiased",
                        frame_time_segments=[
                            dict(
                                first_frame=0,
                                stop_frame=3,
                                first_time_ps=50.0,
                                interval_ps=2.0,
                            )
                        ],
                    )
                    for n in range(2)
                ]
            )
        )
    )
    paths = dict(simulation_manifest=manifest, trajectory=traj, topology=topology)
    files = replay(client, name, directory, paths)
    assert paths["simulation_manifest"] == manifest and paths["trajectory"] == traj
    tool = check_descriptor(client, "md/extract-frames")
    pair = dict(
        topology=[files["topology.0"]["handle"]],
        trajectory=[files["trajectory.0"]["handle"]],
    )
    settings = dict(extract_selection="all", frame_slice={"start": 0, "step": 2})
    assert "error" in client.request(
        "validate",
        tool=tool["id"],
        descriptor=tool["descriptor_fingerprint"],
        inputs=dict(pair, trajectory=[files["trajectory.1"]["handle"]]),
        settings=settings,
    )
    subset = run(client, tool, pair, settings, "extract")
    selection = json.loads(
        base64.b64decode(
            client.call("download", handle=subset["selection"]["handle"])["data"]
        )
    )
    assert selection["time_ps"] == [50.0, 54.0]
    pair = dict(
        topologies=[subset["output_structure"]["handle"]],
        sources=[subset["output_trajectory"]["handle"]],
    )
    settings = dict(
        fit_selection="all",
        rmsd_selection="all",
        rmsf_selection="all",
        preview_selection="all",
        reconstruct_pbc=False,
    )
    output = run(
        client,
        check_descriptor(client, "md/trajectory-analysis"),
        pair,
        settings,
        "analyse",
    )
    with ZipFile(
        io.BytesIO(
            base64.b64decode(
                client.call("download", handle=output["analysis_tables"]["handle"])[
                    "data"
                ]
            )
        )
    ) as archive:
        rows = list(
            csv.DictReader(io.StringIO(archive.read("rep_0/rmsd.csv").decode()))
        )
        assert [int(r["original_frame"]) for r in rows] == [0, 2]
        assert [float(r["time_ns"]) for r in rows] == pytest.approx([0.05, 0.054])


def test_stability_summary(client, directory):
    from cadd_md.openbpmd.scoring import commit_replica, POLICY
    from test_host_structures import sample
    import numpy as np

    result_dir = directory / "results"
    result_dir.mkdir()
    summary = result_dir / "results.json"
    summary.write_text(json.dumps(dict(nreps=1, analysis={"PoseScore": 0.7})))
    runtime = directory / "runtime.json"
    parameters = directory / "solvated.prm7"
    parameters.write_bytes(amber(directory, 3).read_bytes())
    runtime.write_text(
        json.dumps(
            dict(
                input_sha256=dict(parameters=file_sha256(parameters)),
                trajectory_interval_steps=100,
            )
        )
    )
    replica = directory / "rep_0"
    replica.mkdir()
    _, traj = sample(replica, "dcd")
    traj.rename(replica / "trj.dcd")
    np.save(replica / "COLVAR.npy", np.array([0.0, 1.0]))
    (replica / "bpm_results.csv").write_text("PoseScore\n0.6\n0.7\n")
    record = dict(
        policy=POLICY,
        scientific_validation="verified",
        frame_steps=[200, 300],
        timestep_ps=0.004,
        score_units={"PoseScore": "angstrom"},
    )
    commit_replica(replica, record)
    paths = dict(
        runtime_summary=runtime,
        results_json=summary,
        preparation_dir=directory,
        simulation_output_dir=directory,
    )
    files = replay(client, "openbpmd", directory, paths)

    def get(key):
        return json.loads(
            base64.b64decode(
                client.call("download", handle=files[key]["handle"])["data"]
            )
        )

    assert get("host_stability")["analysis"]["PoseScore"] == 0.7
    assert get("host_simulation")["members"]["trajectory.0"]["score_frame_origin"] == 1
    assert (
        get("host_simulation")["members"]["trajectory.0"]["frame_time_segments"][0][
            "first_time_ps"
        ]
        == 0.4
    )
    from test_host_handoffs import run

    extracted = run(
        client,
        check_descriptor(client, "md/extract-frames"),
        dict(
            topology=[files["topology.0"]["handle"]],
            trajectory=[files["trajectory.0"]["handle"]],
        ),
        dict(frame_slice=dict(start=0, step=2), extract_selection="all"),
        "score-extract",
    )
    selected = json.loads(
        base64.b64decode(
            client.call("download", handle=extracted["selection"]["handle"])["data"]
        )
    )
    assert selected["steps"] == [100, 300]
    assert selected["time_ps"] == pytest.approx([0.4, 1.2])
    from cadd_md.host_results import _openbpmd

    result = Result("example", "openbpmd", JobStatus.COMPLETED, paths=paths)
    summary.write_text(json.dumps(dict(nreps=1)))
    commit_replica(replica, dict(record, frame_steps=[300]))
    with pytest.raises(ValueError, match="Missing scored"):
        _openbpmd(result, result_dir)
    parameters.write_text("changed")
    with pytest.raises(ValueError, match="topology"):
        _openbpmd(result, result_dir)


def test_minimization_warning(client, directory):
    path = directory / "diagnostics.json"
    path.write_text(json.dumps(dict(converged=False, warnings=["iteration limit"])))
    files = replay(client, "minimize", directory, dict(diagnostics=path))
    data = json.loads(
        base64.b64decode(
            client.call("download", handle=files["diagnostics"]["handle"])["data"]
        )
    )
    assert data == dict(converged=False, warnings=["iteration limit"])


def amber(directory, count):
    import parmed
    from parmed.topologyobjects import AtomType

    structure = parmed.Structure()
    carbon = AtomType("CT", 1, 12, 6)
    carbon.set_lj_params(0.1, 1.9)
    for i in range(count):
        atom = parmed.Atom(name="CA", type="CT", atomic_number=6, mass=12)
        atom.atom_type = carbon
        structure.add_atom(atom, "ALA", i + 1)
    path = directory / f"{count}.prmtop"
    structure.save(str(path))
    return path


def test_amber_counts(client, directory):
    from test_host_structures import sample, upload

    _, traj = sample(directory, "xtc")
    tool = check_descriptor(client, "md/extract-frames")
    for n in (3, 4):
        result = client.request(
            "validate",
            tool=tool["id"],
            descriptor=tool["descriptor_fingerprint"],
            inputs=dict(
                topology=upload(client, amber(directory, n)),
                trajectory=upload(client, traj),
            ),
            settings=dict(extract_selection="all", frame_index=0),
        )
        assert ("error" not in result) == (n == 3), result


def test_explicit_gamd_selection(client, directory):
    manifest = directory / "replicas_manifest.csv"
    manifest.write_text(
        "replica_index,job_id,status,simulation_record\n0,a,COMPLETED,record.json\n1,b,FAILED,\n"
    )
    files = replay(client, "gamd", directory, dict(replicas_manifest=manifest))
    tool = check_descriptor(client, "md/gamd-analysis")
    for indices in (None, [1], [4], [0]):
        result = client.request(
            "validate",
            tool=tool["id"],
            descriptor=tool["descriptor_fingerprint"],
            inputs=dict(source=[files["replicas_manifest"]["handle"]]),
            settings=dict(replica_indices=indices),
        )
        assert ("error" not in result) == (indices == [0]), result

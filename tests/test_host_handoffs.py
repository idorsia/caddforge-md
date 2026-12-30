"""Installed Host handoffs with physical clocks and explicit source identities."""

from __future__ import annotations

import base64
import csv
import io
import json
import time
from pathlib import Path
from zipfile import ZipFile

import pytest
from caddforge.host.conformance import check_descriptor
from test_host_structures import client, sample, upload


def run(client, tool, inputs, settings, key):
    draft = dict(
        tool=tool["id"],
        descriptor=tool["descriptor_fingerprint"],
        inputs=inputs,
        settings=settings,
    )
    review = client.call("review", **draft)
    job = client.call(
        "submit", key=key, review=review["review"], fingerprint=review["fingerprint"]
    )["job"]
    for i in range(30):
        state = client.call("status", job=job)
        if state["status"] not in {"RUNNING", "PENDING"}:
            break
        time.sleep(0.25)
    assert state["status"] == "COMPLETED", client.call("logs", job=job, source=1)
    return {
        r["name"]: r["asset"]
        for r in client.call("results", job=job)["rows"]
        if r["kind"] == "artifact" and r["available"]
    }


@pytest.mark.parametrize(
    "fmt,times", [("xtc", [12.5, 12.75, 13.5]), ("dcd", [2.5, 3.0, 3.5])]
)
def test_issued_source(client, tmp_path, fmt, times):
    if "grouped-files.v1" not in client.call("hello", protocol=[1, 0])["capabilities"]:
        pytest.skip("Requires coordinated Core grouped input capability")
    pdb, traj = sample(tmp_path, fmt)
    center = check_descriptor(client, "md/center-and-align")
    inputs = dict(topology=upload(client, pdb), trajectory=upload(client, traj))
    files = run(
        client,
        center,
        inputs,
        dict(
            keep_selection="all",
            center_selection="all",
            center=False,
            unwrap=False,
            wrap=False,
        ),
        "center",
    )
    tool = check_descriptor(client, "md/trajectory-analysis")
    pair = dict(
        topologies=[files["output_structure"]["handle"]],
        sources=[files["output_trajectory"]["handle"]],
    )
    request = dict(tool=tool["id"], descriptor=tool["descriptor_fingerprint"])
    assert "error" in client.request(
        "validate", **request, inputs=dict(pair, topologies=inputs["topology"])
    )
    assert "error" in client.request(
        "validate", **request, inputs=pair, settings={"stop_frame": 4}
    )
    settings = dict(
        fit_selection="all",
        rmsd_selection="all",
        rmsf_selection="all",
        preview_selection="all",
        reconstruct_pbc=False,
    )
    assets = run(client, tool, pair, settings, "analysis")
    archive = client.call("download", handle=assets["analysis_tables"]["handle"])
    with ZipFile(io.BytesIO(base64.b64decode(archive["data"]))) as stream:
        sources = json.loads(stream.read("sources.json"))
        assert sources["inputs"]["sources"] == [files["output_trajectory"]["sha256"]]
        rows = list(
            csv.DictReader(io.StringIO(stream.read("source_0/rmsd.csv").decode()))
        )
    assert [int(r["source_frame"]) for r in rows] == [0, 1, 2]
    assert [float(r["time_ns"]) * 1000 for r in rows] == pytest.approx(times)
    assert max(float(r["rmsd_angstrom"]) for r in rows) < 0.01


def test_mapped_cofactor(tmp_path, client):
    from rdkit import Chem
    from test_openbpmd_ligand_contract import generated_ligand
    from test_openbpmd_real_preparation import generated_input

    from cadd_md.host_profiles import cofactors
    from cadd_md.host_structures import review
    from cadd_md.minimize.config import MinimizeConfig
    from cadd_md.minimize.inputs import _append_ligand
    from cadd_md.structure_contract import read_pdb, sha256_file, write_pdb_subset

    source, ligand, _ = generated_input(tmp_path, contacting=True, ligand_smiles="CCO")
    template = tmp_path / "cofactor.sdf"
    mol = generated_ligand(template, "CO")
    conformer = mol.GetConformer()
    for i, xyz in enumerate(conformer.GetPositions()):
        conformer.SetAtomPosition(i, xyz + [0, 12, 0])
    with Chem.SDWriter(str(template)) as writer:
        writer.write(mol)
    structure = _append_ligand(read_pdb(source), mol, "COF")
    write_pdb_subset(structure, source, list(range(len(structure.atoms))))
    atoms = read_pdb(source).atoms[-mol.GetNumAtoms() :]
    mapping = tmp_path / "map.json"
    pairs = [
        dict(complex_atom_serial=a.serial, template_atom_index=i)
        for i, a in enumerate(atoms)
    ]

    def validate():
        mapping.write_text(
            json.dumps(
                dict(
                    complex_sha256=sha256_file(source),
                    template_sha256=sha256_file(template),
                    atom_pairs=pairs,
                )
            )
        )
        components = cofactors(
            "cofactors",
            dict(cofactor_maps=[mapping], cofactor_templates=[template]),
            {},
            {},
            bound=dict(complex_pdb_path=source),
        )
        return review(
            MinimizeConfig(
                complex_pdb_path=source, ligand_path=ligand, cofactors=components
            ),
            {},
        )

    assert any(v["role"] == "cofactor" for v in validate()["components"].values())
    if "producer-review.v1" in client.call("hello", protocol=[1, 0])["capabilities"]:
        tool = check_descriptor(client, "md/minimize")
        inputs = dict(
            complex=upload(client, source),
            ligand=upload(client, ligand),
            cofactor_maps=upload(client, mapping),
            cofactor_templates=upload(client, template),
        )
        reviewed = client.call(
            "validate",
            tool=tool["id"],
            descriptor=tool["descriptor_fingerprint"],
            inputs=inputs,
        )
        assert any(
            v["role"] == "cofactor"
            for v in reviewed["diagnostics"]["components"].values()
        )
    pairs[-1]["template_atom_index"] = 12345
    with pytest.raises(ValueError):
        validate()
    pairs[-1]["complex_atom_serial"] = 99999
    with pytest.raises(ValueError):
        validate()

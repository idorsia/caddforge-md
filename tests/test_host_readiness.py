"""Check each installed MD registration with target-specific evidence."""

import json
import os
import sys
from importlib import metadata

import pytest

pytest.importorskip("caddforge.host.conformance")
from caddforge.host import Requirement, Requirements, readiness
from caddforge.host.conformance import Client, check_descriptor
from test_host_structures import client, sample, upload  # noqa: F401
from test_inducia_config import _write_sdf


def test_all_profiles(client):
    tools = {
        tool["id"]: tool
        for tool in client.call("catalog")["tools"]
        if tool["id"].startswith("md/")
    }
    assert len(tools) == 16
    for name, tool in tools.items():
        requirements = Requirements.model_validate(tool["spec"]["requirements"])
        assert requirements.planning is not None and requirements.local
        assert requirements.local == requirements.allocated
        if name in {
            "md/cluster-complexes",
            "md/ligand-parameters",
            "md/gamd",
            "md/gamd-analysis",
            "md/openbpmd",
            "md/plain-md",
            "md/pose-stability",
            "md/pose-stability-analysis",
            "md/trajectory-analysis",
        }:
            assert tool["blockers"]["execution"]

    def local_packages(name):
        return {c["name"] for c in tools["md/" + name]["spec"]["requirements"]["local"]}

    analysis = local_packages("pose-stability-analysis")
    assert analysis == local_packages("trajectory-analysis")
    assert "openmm" not in analysis
    simulation = local_packages("pose-stability")
    assert analysis | local_packages("plain-md") <= simulation
    assert {
        "rdkit",
        "openff-interchange",
        "openforcefields",
        "openff-nagl",
        "openff-nagl-models",
    } <= simulation

    for name in ["fix-structure", "minimize", "gamd"]:
        checks = tools["md/" + name]["spec"]["requirements"]["local"]
        assert any(c["name"] == "openmm" and c["extra"] == name for c in checks)
    assert (
        client.call("readiness", tool="md/gamd", target="allocated")["status"]
        == "unknown"
    )
    assert (
        client.call("readiness", tool="md/gamd", target="planning")["status"] == "ready"
    )


def test_missing_engine_isolated(tmp_path):
    no_engines = Client(
        sys.executable,
        dict(
            os.environ, PATH=str(tmp_path), CADDFORGE_HOST_ROOT=str(tmp_path / "host")
        ),
    )
    tool = check_descriptor(no_engines, "md/inducia")
    local = no_engines.call("readiness", tool=tool["id"], target="local")
    assert local["status"] == "blocked"
    assert any(
        c["requirement"]["name"] == "gnina"
        and c["status"] == "missing"
        and "GNINA" in c["requirement"]["remedy"]
        for c in local["checks"]
    )
    assert (
        no_engines.call("readiness", tool="md/extract-frames", target="local")["status"]
        == "ready"
    )
    assert (
        no_engines.call("readiness", tool="md/inducia", target="planning")["status"]
        == "ready"
    )


def test_installed_openmm_profiles(client, monkeypatch, tmp_path):
    from cadd_md.requirements import requirements

    try:
        metadata.version("openmm")
    except metadata.PackageNotFoundError:
        expected = "blocked"
    else:
        expected = "ready"
    for name in ("fix-structure", "minimize", "gamd"):
        local = client.call("readiness", tool="md/" + name, target="local")
        assert local["status"] == expected
    monkeypatch.setenv("PATH", str(tmp_path))
    if "required_without_input" in Requirement.model_fields:
        for name in ("minimize", "gamd"):
            plan = requirements(name)
            assert (
                readiness(plan, "local", bound_inputs=frozenset()).status == "blocked"
            )
            assert (
                readiness(
                    plan, "local", bound_inputs=frozenset({"amber_topology"})
                ).status
                == expected
            )


def test_reject_unbound_map(client, tmp_path):
    tool = check_descriptor(client, "md/minimize")
    top, _ = sample(tmp_path, "xtc")
    ligand = _write_sdf(tmp_path / "ligand.sdf")
    path = tmp_path / "map.json"
    path.write_text(json.dumps({"indices": [0, 0, 0]}))
    inputs = {
        "complex": upload(client, top),
        "ligand": upload(client, ligand),
        "ligand_atom_map": upload(client, path),
    }
    response = client.request(
        "validate",
        tool=tool["id"],
        descriptor=tool["descriptor_fingerprint"],
        inputs=inputs,
    )
    assert "error" in response


def test_checked_amber_profile(monkeypatch, tmp_path):
    from cadd_md.engine_probe import main

    monkeypatch.setenv("PATH", str(tmp_path))
    monkeypatch.setenv("AMBERHOME", str(tmp_path))
    monkeypatch.setattr(sys, "argv", ["caddforge-md-check", "automatic"])
    for name in ("parmchk2", "sqm"):
        executable = tmp_path / name
        executable.write_text("#!/bin/sh\necho 'Usage: parmchk2' >&2\nexit 1\n")
        executable.chmod(0o700)
    assert main() == 1
    data = tmp_path / "dat/leap/cmd"
    data.mkdir(parents=True)
    for name in ("protein.ff14SB", "water.tip3p", "gaff2"):
        (data / ("leaprc." + name)).write_text("example")
    assert main() == 0
    (tmp_path / "parmchk2").write_text("#!/bin/sh\nexit 1\n")
    assert main() == 1


@pytest.mark.parametrize("mode", ["grand", "minimize"])
def test_map_is_one_to_one_and_bound(mode, tmp_path):
    from cadd_md.grand.workflow import GrandConfig
    from cadd_md.minimize.config import MinimizeConfig
    from cadd_md.structure_contract import sha256_file
    from test_ligand_binding import case

    ligand, _, structure = case(tmp_path)
    atom_map = tmp_path / "map.json"
    settings = dict(
        complex_pdb_path=tmp_path / "complex.pdb", ligand_atom_map_path=atom_map
    )
    if mode == "grand":
        config = GrandConfig
        settings.update(ligand_template_sdf=ligand, ligand_resname="LIG")
    else:
        config = MinimizeConfig
        settings.update(ligand_path=ligand)
    pairs = [
        {"complex_atom_serial": a.serial, "template_atom_index": i}
        for i, a in enumerate(structure.atoms)
    ]
    record = dict(
        complex_sha256=structure.source_sha256,
        template_sha256=sha256_file(ligand),
        atom_pairs=pairs,
    )
    atom_map.write_text(json.dumps(record))
    config(**settings)
    atom_map.write_text(json.dumps(dict(record, atom_pairs=pairs + [pairs[0]])))
    with pytest.raises(ValueError, match="one-to-one"):
        config(**settings)
    atom_map.write_text(json.dumps(dict(record, template_sha256="wrong")))
    with pytest.raises(ValueError, match="checksum"):
        config(**settings)


def test_cuda_check_uses_target_runtime(monkeypatch, tmp_path):
    from cadd_md.requirements import requirements

    plan = requirements("inducia")
    checks = tuple(c for c in plan.local if c.arguments == ("cuda",))
    assert len(checks) == 1 and checks[0].required
    helper = tmp_path / "caddforge-md-check"
    helper.write_text('#!/bin/sh\ntest "$1" = cuda\n')
    helper.chmod(0o700)
    monkeypatch.setenv("PATH", str(tmp_path))
    gate = Requirements(local=checks, allocated=checks)
    assert readiness(gate, "local").status == "ready"
    assert readiness(gate, "allocated").status == "unknown"
    helper.write_text("#!/bin/sh\nexit 1\n")
    assert readiness(gate, "local").status == "blocked"


def test_reuse_requires_a_complete_local_bundle():
    from cadd_md.tool import MinimizeTool

    assert "ligand_parameters" in {port.name for port in MinimizeTool.input_ports}
    assert "ligand_parameters" not in {port.name for port in MinimizeTool.host_input_ports}
    assert "ligand_parameters_path" not in MinimizeTool.host_spec.editable

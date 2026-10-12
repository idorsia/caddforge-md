"""GUI submissions obey the same explicit chemistry and solvent policy as Python."""

from pathlib import Path

import pytest

pytest.importorskip("caddforge_gui")
from fastapi import FastAPI
from fastapi.testclient import TestClient

from cadd_md.gui_api import openbpmd_api


@pytest.fixture
def gui(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(openbpmd_api, "detect_available_backends", lambda: {"available": ["local"]})
    captured = []

    def registry(config):
        config.registry_path = tmp_path / "registry.sqlite"

    def submit(config, workflow, job, **kwargs):
        captured.append(config)
        return {"job_id": job.id, "backend": "local"}

    monkeypatch.setattr(openbpmd_api, "normalize_registry_path", registry)
    monkeypatch.setattr(openbpmd_api, "submit_gui_workflow", submit)
    app = FastAPI()
    app.include_router(openbpmd_api.router)
    return TestClient(app), captured


@pytest.mark.parametrize("charge,kind", [("", "dry"), ("0", "pocket_hydrated")])
def test_complex_plus_ligand_upload_retains_charge_policy_and_manifest(gui, charge, kind):
    client, captured = gui
    files = {
        "complex_file": ("complex.pdb", b"generated structural placeholder"),
        "ligand_file": ("ligand.sdf", b"generated chemistry placeholder"),
    }
    if kind == "pocket_hydrated":
        files["structure_manifest_file"] = ("pocket.hydration.json", b"{}")
    response = client.post("/openbpmd/run-upload", files=files, data={
        "ligand_net_charge": charge, "input_system_kind": kind,
        "solvent_padding_angstrom": "12", "ionic_strength_molar": "0.15",
    })
    assert response.status_code == 200, response.text
    config = captured[0]
    assert config.ligand_net_charge == (None if charge == "" else 0)
    assert config.input_system_kind == kind
    assert config.hydrogen_policy == "preserve"
    assert config.solvent_padding_angstrom == 12
    assert config.ionic_strength_molar == 0.15
    assert config.complex_pdb_path.is_file() and config.ligand_path.is_file()
    if kind == "pocket_hydrated":
        assert config.structure_manifest_path.is_file()
        assert "uploads" in config.structure_manifest_path.parts


def test_complex_only_gui_submission_fails_before_job_submission(gui):
    client, captured = gui
    response = client.post("/openbpmd/run-upload", files={"complex_file": ("complex.pdb", b"generated")})
    assert response.status_code == 400
    assert "Authoritative ligand chemistry is required" in response.text
    assert not captured

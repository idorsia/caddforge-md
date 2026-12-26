"""md/ligand-parameters and their reuse by md/minimize (real AmberTools/OpenMM)."""

import json
from pathlib import Path

import numpy as np
import pytest

from cadd_md.ligand_parameters import (
    LigandParameterError,
    LigandParametersConfig,
    LigandParametersWorkflow,
    ligand_graph_sha256,
    read_manifest,
)
from cadd_md.minimize.config import MinimizeConfig
from cadd_md.minimize.preparation import prepare_complex
from test_openbpmd_real_preparation import generated_input


def _shift_ligand(source: Path, destination: Path, offset: float) -> Path:
    """Same molecule and atom order, different conformer coordinates."""
    from rdkit import Chem

    molecule = Chem.SDMolSupplier(str(source), removeHs=False)[0]
    conformer = molecule.GetConformer()
    for index, xyz in enumerate(conformer.GetPositions()):
        conformer.SetAtomPosition(index, (xyz + [0.0, 0.0, offset]).tolist())
    writer = Chem.SDWriter(str(destination))
    writer.write(molecule)
    writer.close()
    return destination


@pytest.fixture
def parameterized(tmp_path):
    complex_path, ligand_path, _ = generated_input(tmp_path, contacting=True, ligand_smiles="CCO")
    workflow = LigandParametersWorkflow(
        LigandParametersConfig(ligand_path=ligand_path, run_directory=tmp_path / "params",
                               registry_path=tmp_path / "registry.sqlite")
    )
    result = workflow.run(workflow.prepare_job())
    return complex_path, ligand_path, result


def test_graph_digest_covers_order_charge_and_bonds():
    from rdkit import Chem

    ethanol = Chem.AddHs(Chem.MolFromSmiles("CCO"))
    reordered = Chem.RenumberAtoms(ethanol, list(reversed(range(ethanol.GetNumAtoms()))))
    ethoxide = Chem.AddHs(Chem.MolFromSmiles("CC[O-]"))
    assert ligand_graph_sha256(ethanol) == ligand_graph_sha256(Chem.Mol(ethanol))
    assert ligand_graph_sha256(ethanol) != ligand_graph_sha256(reordered)
    assert ligand_graph_sha256(ethanol) != ligand_graph_sha256(ethoxide)


@pytest.mark.external
def test_generated_parameters_are_published_and_checksummed(parameterized):
    _, ligand_path, result = parameterized
    assert result.status.value == "COMPLETED", result.metrics
    manifest_path = result.paths["ligand_parameters"]
    manifest = read_manifest(manifest_path)
    assert manifest["forcefield"] == "GAFF2" and manifest["charges"] == "AM1-BCC"
    assert manifest["net_charge"] == 0 and manifest["atom_count"] == 9
    assert manifest["source"]["path"] == str(ligand_path)
    assert sorted(manifest["mol2_atom_to_ligand_atom"].values()) == list(range(9))
    # A changed parameter file is detected before use.
    mol2 = Path(manifest_path).parent / manifest["mol2"]["file"]
    mol2.write_text(mol2.read_text() + "\n")
    with pytest.raises(LigandParameterError, match="digest"):
        read_manifest(manifest_path)


@pytest.mark.external
def test_minimize_reuses_parameters_with_pose_coordinates(parameterized, tmp_path):
    complex_path, ligand_path, result = parameterized
    manifest_path = result.paths["ligand_parameters"]
    generated = prepare_complex(MinimizeConfig(complex_pdb_path=complex_path, ligand_path=ligand_path),
                                tmp_path / "generated")
    supplied = prepare_complex(
        MinimizeConfig(complex_pdb_path=complex_path, ligand_path=ligand_path,
                       ligand_parameters_path=manifest_path),
        tmp_path / "supplied",
    )
    # No antechamber run when parameters are supplied.
    assert not any(Path(entry["argv"][0]).name == "antechamber" for entry in supplied.summary["commands"])
    assert "supplied by md/ligand-parameters" in supplied.summary["physical_model"]["charges"]
    evidence = next(iter(supplied.summary["generated_parameters"].values()))
    assert evidence["supplied_parameters"]["ligand_graph_sha256"] == read_manifest(manifest_path)[
        "ligand_graph_sha256"]
    # Same pose coordinates and the same charges as a fresh parameterization of this conformer.
    np.testing.assert_array_equal(supplied.positions_nm, generated.positions_nm)
    reference = next(iter(generated.summary["generated_parameters"].values()))["charges_by_name"]
    assert evidence["charges_by_name"] == pytest.approx(reference, abs=1e-6)


@pytest.mark.external
def test_parameters_follow_a_moved_pose_and_reject_another_ligand(parameterized, tmp_path):
    from cadd_md.ligand_parameters import apply_ligand_parameters
    from cadd_md.ligand_chemistry import load_authoritative_ligand

    _, ligand_path, result = parameterized
    manifest_path = result.paths["ligand_parameters"]
    moved = load_authoritative_ligand(_shift_ligand(ligand_path, tmp_path / "moved.sdf", 3.0))
    mol2, _, evidence = apply_ligand_parameters(manifest_path, moved, tmp_path / "pose", residue_name="LIG")
    rows = [line.split() for line in mol2.read_text().split("@<TRIPOS>ATOM")[1].split("@<TRIPOS>")[0]
            .strip().splitlines()]
    mapping = json.loads(Path(manifest_path).read_text())["mol2_atom_to_ligand_atom"]
    xyz = moved.GetConformer().GetPositions()
    for row in rows:
        np.testing.assert_allclose([float(v) for v in row[2:5]], xyz[mapping[row[0]]], atol=1e-4)
    assert evidence["formal_charge"] == 0

    from rdkit import Chem
    from rdkit.Chem import AllChem

    other = Chem.AddHs(Chem.MolFromSmiles("CCN"))
    AllChem.EmbedMolecule(other, randomSeed=1)
    with pytest.raises(LigandParameterError, match="another ordered ligand graph"):
        apply_ligand_parameters(manifest_path, other, tmp_path / "other", residue_name="LIG")
    with pytest.raises(LigandParameterError, match="residue name"):
        apply_ligand_parameters(manifest_path, moved, tmp_path / "renamed", residue_name="UNL")


def test_config_and_tool_registration(tmp_path):
    from cadd_md.tool import LigandParametersTool, MinimizeTool

    ligand = tmp_path / "ligand.sdf"
    ligand.write_text("placeholder\n")
    with pytest.raises(ValueError, match="alphanumerics"):
        LigandParametersConfig(ligand_path=ligand, lig_resname="L-1")
    assert LigandParametersTool.name == "ligand-parameters"
    assert any(port.config_field == "ligand_parameters_path" for port in MinimizeTool.input_ports)
    with pytest.raises(ValueError, match="not found"):
        MinimizeConfig(complex_pdb_path=ligand, ligand_path=ligand, ligand_parameters_path=tmp_path / "missing.json")


@pytest.mark.external
def test_reuse_carboxylate_with_original_ac_evidence(tmp_path):
    from cadd_md.ligand_parameters import apply_ligand_parameters
    from cadd_md.ligand_chemistry import load_authoritative_ligand

    from rdkit import Chem
    from rdkit.Chem import AllChem

    ligand = tmp_path / "acetate.sdf"
    molecule = Chem.AddHs(Chem.MolFromSmiles("CC(=O)[O-]"))
    assert AllChem.EmbedMolecule(molecule, randomSeed=2026) == 0
    assert AllChem.MMFFOptimizeMolecule(molecule) == 0
    with Chem.SDWriter(str(ligand)) as writer:
        writer.write(molecule)
    workflow = LigandParametersWorkflow(LigandParametersConfig(
        ligand_path=ligand, run_directory=tmp_path / "params", registry_path=tmp_path / "db"
    ))
    result = workflow.run(workflow.prepare_job())
    assert result.status.value == "COMPLETED", result.metrics
    path = result.paths["ligand_parameters"]
    for shift in (0.0, 3.0):
        pose = load_authoritative_ligand(_shift_ligand(ligand, tmp_path / "copy.sdf", shift))
        _, _, info = apply_ligand_parameters(path, pose, tmp_path / str(shift), residue_name="LIG")
        assert abs(info["partial_charge_sum"] + 1) <= 1e-8
    manifest = read_manifest(path)
    for key, value in (("charges", "RESP"), ("forcefield", "GAFF"), ("net_charge", 1), ("atom_count", 8)):
        path.write_text(json.dumps({**manifest, key: value}))
        with pytest.raises(LigandParameterError):
            apply_ligand_parameters(path, pose, tmp_path / key, residue_name="LIG")
    path.write_text(json.dumps(manifest))
    (path.parent / manifest["ac"]["file"]).write_text("")
    with pytest.raises(LigandParameterError, match="digest"):
        read_manifest(path)


@pytest.mark.parametrize("fault", [False, True])
def test_allocated_publication_commits_manifest_last(tmp_path, monkeypatch, fault):
    import os
    import shutil
    from caddforge.core.runtime_context import RuntimeContext
    from cadd_md.ligand_parameters import workflow as worker
    from cadd_md.ligand_parameters.core import FILES, MANIFEST_NAME
    from cadd_md.structure_contract import sha256_file

    _, ligand, _ = generated_input(tmp_path, contacting=True, ligand_smiles="CCO")
    root, scratch = tmp_path / "run", tmp_path / "scratch"
    scratch.mkdir()
    workflow = LigandParametersWorkflow(LigandParametersConfig(
        ligand_path=ligand, run_directory=root, registry_path=tmp_path / "db"
    ))
    job = workflow.prepare_job()
    context = RuntimeContext(root, root/"results", root/"out", root/"err", scratch, allocated_runtime=True)

    def generate(molecule, directory, **kwargs):
        manifest = dict(atom_count=9, net_charge=0, ligand_graph_sha256=ligand_graph_sha256(molecule))
        for key, name in FILES.items():
            path = directory / name
            path.parent.mkdir(exist_ok=True, parents=True)
            path.write_text(key)
            manifest[key] = {"sha256": sha256_file(path)}
        (directory / MANIFEST_NAME).write_text(json.dumps(manifest))
        return manifest

    def denied(*args, **kwargs):
        raise PermissionError("metadata denied")

    original = shutil.copyfile

    def copy(source, target, *args, **kwargs):
        if fault and Path(source).name == FILES["ac"].split("/")[-1]:
            raise OSError("data copy failed")
        if Path(source).name == MANIFEST_NAME:
            assert all((Path(target).parent / name).is_file() for name in FILES.values())
        return original(source, target, *args, **kwargs)

    monkeypatch.setattr(worker, "generate_ligand_parameters", generate)
    monkeypatch.setattr(shutil, "copyfile", copy)
    monkeypatch.setattr(shutil, "copystat", denied)
    monkeypatch.setattr(os, "chmod", denied)
    monkeypatch.setattr(os, "utime", denied)
    result = workflow.run(job, context)
    assert result.status.value == ("FAILED" if fault else "COMPLETED")
    assert (scratch / ".caddforge-retain").exists() == fault
    assert (root/"results"/worker.OUTPUT_NAME/MANIFEST_NAME).exists() != fault
    if fault:
        assert (Path(result.extra["retained_scratch"]) / "recovery.json").is_file()


@pytest.mark.parametrize("cofactor", [True, False])
def test_reconstruction_requires_new_atom_maps(tmp_path, cofactor):
    complex_path, ligand, _ = generated_input(tmp_path, contacting=True, ligand_smiles="CCO")
    options = {"cofactors": [{"residue_index": 0, "chemistry_path": ligand, "atom_map_path": ligand}]} if cofactor else {"ligand_atom_map_path": ligand}
    with pytest.raises(ValueError, match="before generating atom maps"):
        MinimizeConfig(complex_pdb_path=complex_path, ligand_path=ligand, terminal_oxt="reconstruct", **options)

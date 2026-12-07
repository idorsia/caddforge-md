"""Actual workflow execution, scientific exports, and backend-neutral persistence."""

import gzip
import json
from pathlib import Path

try:
    import tomllib
except ModuleNotFoundError:
    import tomli as tomllib

import numpy as np
import pytest

from caddforge.core.execution import load_result_for_job
from caddforge.core.job import JobStatus
from caddforge.core.runtime_context import context_from_job
from cadd_md.minimize import MinimizeConfig, MinimizeWorkflow
from cadd_md.tool import MinimizeTool
from cadd_md.structure_contract import read_pdb, sha256_file
from test_openbpmd_real_preparation import generated_input


@pytest.fixture
def workflow(tmp_path):
    complex_path, ligand_path, _ = generated_input(
        tmp_path, contacting=True, ligand_smiles="CCO"
    )
    return MinimizeWorkflow(
        MinimizeConfig(
            complex_pdb_path=complex_path,
            ligand_path=ligand_path,
            run_directory=tmp_path / "run",
            registry_path=tmp_path / "registry.sqlite",
        )
    )


@pytest.mark.external
def test_local_workflow_canonical_results_and_handoffs(workflow):
    from rdkit import Chem
    from cadd_md.protein_states import ProteinStateRecord, validate_heavy_inventory
    from cadd_md.protein_links import ProteinLinkRecord, validate_protein_links
    from caddforge.core.backends.local import LocalBackend

    job = workflow.prepare_job()
    backend = LocalBackend(registry_path=workflow.config.registry_path)
    backend.submit(job, workflow.run)
    result = load_result_for_job(job)
    assert result is not None and result.status is JobStatus.COMPLETED
    assert all(path.exists() for path in result.paths.values())
    for port in MinimizeTool.output_ports:
        if port.required:
            assert port.result_path_key in result.paths
    assert result.metrics["iterations"] <= 1000
    coordinates = np.load(result.paths["minimized_positions"])
    complex_structure = read_pdb(result.paths["minimized_complex"])
    np.testing.assert_allclose(
        np.array([a.xyz for a in complex_structure.atoms]),
        coordinates * 10,
        atol=0.00051,
        rtol=0,
    )
    for prefix, path_key in (
        ("", "minimized_complex"),
        ("receptor_", "minimized_protein"),
    ):
        path = result.paths[path_key]
        states = ProteinStateRecord.model_validate_json(
            result.paths[f"{prefix}protein_states"].read_text()
        )
        links = ProteinLinkRecord.model_validate_json(
            result.paths[f"{prefix}protein_links"].read_text()
        )
        assert states.output_sha256 == links.source_sha256 == sha256_file(path)
        validate_heavy_inventory(read_pdb(path), states)
        validate_protein_links(read_pdb(path), links)
    ligand = Chem.SDMolSupplier(str(result.paths["minimized_ligand"]), removeHs=False)[
        0
    ]
    assert ligand is not None
    mapping = json.loads(result.paths["output_mapping"].read_text())[
        "ligand_atom_mapping"
    ]
    for i, j in mapping.items():
        np.testing.assert_allclose(
            ligand.GetConformer().GetPositions()[j],
            coordinates[int(i)] * 10,
            atol=0.000051,
            rtol=0,
        )


@pytest.mark.external
def test_allocated_runtime_copyback_uses_persistent_paths(workflow, tmp_path):
    job = workflow.prepare_job()
    context = context_from_job(
        job, allocated_runtime=True, scratch_dir=tmp_path / "scratch"
    )
    result = workflow.run(job, context)
    assert result.status is JobStatus.COMPLETED
    assert all(path.exists() for path in result.paths.values())
    assert all("scratch" not in path.parts for path in result.paths.values())
    assert (job.run_directory / "preparation_progress.json").is_file()


@pytest.mark.external
def test_runtime_gzip_inputs_use_core_staging(workflow, tmp_path):
    from caddforge.core.runtime_inputs import (
        build_runtime_input_plan,
        wrap_runtime_inputs,
    )

    original = workflow.config.ligand_path
    compressed = tmp_path / "ligand.sdf.gz"
    with gzip.open(compressed, "wb") as handle:
        handle.write(original.read_bytes())
    workflow.config.ligand_path = compressed
    plan = build_runtime_input_plan(workflow.config, MinimizeTool.input_ports)
    assert len(plan.bindings) == 1
    run = wrap_runtime_inputs(workflow.run, plan, staging_mode="shared")
    job = workflow.prepare_job()
    result = run(job, context_from_job(job, allocated_runtime=False))
    assert result.status is JobStatus.COMPLETED
    assert workflow.config.ligand_path == compressed


@pytest.mark.external
def test_failure_and_copyback_failure_keep_recovery_artifacts(
    workflow, tmp_path, monkeypatch
):
    job = workflow.prepare_job()
    context = context_from_job(
        job, allocated_runtime=True, scratch_dir=tmp_path / "scratch"
    )
    monkeypatch.setattr(workflow, "_copy_partial_output", lambda *args: False)
    result = workflow.run(job, context)
    assert result.status is JobStatus.FAILED
    assert Path(result.extra["retained_scratch"]).is_dir()
    assert result.paths["diagnostics"].is_file()
    assert result.paths["minimized_complex"].is_file()


@pytest.mark.external
def test_strict_quality_failure_still_publishes_finite_pose(workflow):
    workflow.config.max_iterations = 1
    workflow.config.tolerance_kj_mol_nm = 1e-8
    workflow.config.strict_quality = True
    result = workflow.run(workflow.prepare_job())
    assert result.status is JobStatus.FAILED
    assert result.paths["minimized_ligand"].is_file()
    assert result.metrics["quality_flag_count"] > 0
    assert result.extra["strict_quality_failed"] is True


def test_tool_entrypoint_and_example_are_discoverable(monkeypatch):
    import yaml
    from caddforge.plugins import get_tool

    project = tomllib.loads((Path(__file__).parents[1] / "pyproject.toml").read_text())
    assert (
        project["project"]["entry-points"]["caddforge.tools"]["md-minimize"]
        == "cadd_md.tool:MinimizeTool"
    )
    monkeypatch.setenv("CADD_FORGE_DEV_PLUGINS", "cadd_md.tool:MinimizeTool")
    spec = get_tool("md", "minimize")
    assert spec.config_cls is MinimizeConfig
    example = yaml.safe_load(yaml.safe_dump(spec.config_cls.example_dict()))
    assert example["mode"] == "ligand_only"
    assert example["quality_thresholds"]["ligand_rmsd_angstrom"] == 1


@pytest.mark.external
def test_cli_configuration_and_local_execution(workflow, monkeypatch, tmp_path):
    import yaml
    from typer.testing import CliRunner
    from caddforge.cli.main import app

    monkeypatch.setenv("CADD_FORGE_DEV_PLUGINS", "cadd_md.tool:MinimizeTool")
    monkeypatch.chdir(tmp_path)
    runner = CliRunner()
    shown = runner.invoke(app, ["show-config", "md", "minimize"])
    assert shown.exit_code == 0, shown.output
    assert yaml.safe_load(shown.output)["mode"] == "ligand_only"
    config_path = tmp_path / "config.yaml"
    config_path.write_text(yaml.safe_dump(workflow.config.model_dump(mode="json")))
    executed = runner.invoke(
        app, ["run", "md", "minimize", "--config", str(config_path)]
    )
    assert executed.exit_code == 0, (executed.output, executed.exception)
    record = json.loads(
        (workflow.config.run_directory / "results/result_record.json").read_text()
    )
    assert record["status"] == JobStatus.COMPLETED.value


@pytest.mark.external
@pytest.mark.parametrize("nodes", [1, 2])
def test_slurm_runtime_staging_contract(workflow, tmp_path, nodes):
    from caddforge.core.execution import prepare_runtime_callable

    original = workflow.config.ligand_path
    compressed = tmp_path / "ligand.sdf.gz"
    with gzip.open(compressed, "wb") as handle:
        handle.write(original.read_bytes())
    workflow.config.ligand_path = compressed
    run = prepare_runtime_callable(
        workflow.run,
        workflow.config,
        MinimizeTool.input_ports,
        backend_name="slurm",
        slurm_nodes=nodes,
    )
    job = workflow.prepare_job()
    context = context_from_job(
        job, allocated_runtime=True, scratch_dir=tmp_path / "scratch"
    )
    result = run(job, context)
    assert result.status is JobStatus.COMPLETED
    assert all(path.exists() for path in result.paths.values())
    assert all("scratch" not in path.parts for path in result.paths.values())
    assert workflow.config.ligand_path == compressed


@pytest.mark.external
@pytest.mark.parametrize("path_collection", [False, True])
def test_scatter_collect_filter_preserves_ligand_and_pose_provenance(
    workflow, tmp_path, monkeypatch, path_collection
):
    import csv
    import yaml
    from rdkit import Chem
    from caddforge.core.artifacts import ArtifactRef, ArtifactKind
    from caddforge.pipeline.executor import PipelineExecutor
    from caddforge.pipeline.spec import PipelineSpec
    from cadd_md.structure_contract import write_pdb_subset

    monkeypatch.setenv("CADD_FORGE_DEV_PLUGINS", "cadd_md.tool:MinimizeTool")
    structure = read_pdb(workflow.config.complex_pdb_path)
    protein_path = tmp_path / "receptor.pdb"
    write_pdb_subset(
        structure,
        protein_path,
        [
            i
            for i, atom in enumerate(structure.atoms)
            if structure.residues[atom.identity.residue_index].name != "LIG"
        ],
    )
    molecule = Chem.SDMolSupplier(str(workflow.config.ligand_path), removeHs=False)[0]
    paths = []
    multisdf = tmp_path / "poses.sdf"
    with Chem.SDWriter(str(multisdf)) as combined:
        for i in range(2):
            molecule.SetProp("_Name", f"ethanol-pose-{i}")
            molecule.SetProp("pose_id", f"ethanol__pose_{i:04d}")
            molecule.SetProp("source_property", "preserve me")
            path = tmp_path / f"pose_{i}.sdf"
            with Chem.SDWriter(str(path)) as writer:
                writer.write(molecule)
            combined.write(molecule)
            paths.append(path)
    sample = Path(__file__).parents[1] / "examples/minimize/pipeline_scatter.yaml"
    data = yaml.safe_load(sample.read_text())
    data["defaults"].update(
        run_directory=tmp_path / "pipeline", registry_path=tmp_path / "registry.sqlite"
    )
    data["stages"][0]["config"].update(
        protein_pdb_path=protein_path, ligand_path=multisdf
    )
    spec = PipelineSpec.model_validate(data)
    executor = PipelineExecutor(spec)
    if path_collection:
        # Seed the same typed artifact that poses.extract publishes; then exercise
        # the real tool, scatter manifest, reducers and built-in consumers.
        manifest = tmp_path / "poses.csv"
        with manifest.open("w", newline="") as handle:
            writer = csv.DictWriter(
                handle, fieldnames=["ligand", "pose_id", "pose_file"]
            )
            writer.writeheader()
            for i, path in enumerate(paths):
                writer.writerow(
                    dict(
                        ligand="ethanol",
                        pose_id=f"ethanol__pose_{i:04d}",
                        pose_file=str(path),
                    )
                )
        executor.artifacts["extract.poses"] = ArtifactRef(
            id="extract.poses",
            kind=ArtifactKind.POSE_COLLECTION,
            producer_stage_id="extract",
            paths=paths,
            metadata={"manifest": str(manifest), "path_collection": True},
        )
        spec.stages[0].inputs = {"ligand": "extract.poses"}
        for stage in spec.stages:
            if stage.tool:
                executor._run_tool(stage)
            else:
                executor._run_builtin(stage)
        artifacts = executor.artifacts
    else:
        artifacts = executor.run().artifacts
    rows = list(csv.DictReader(artifacts["collect.table"].primary_path().open()))
    assert len(rows) == 2
    if path_collection:
        assert [row["pose_id"] for row in rows] == [
            f"ethanol__pose_{i:04d}" for i in range(2)
        ]
        assert [row["ligand"] for row in rows] == ["ethanol", "ethanol"]
        assert "scatter_manifest" in artifacts["minimize.results"].metadata
    for i, row in enumerate(rows):
        final = Chem.SDMolSupplier(row["minimized_ligand_file"], removeHs=False)[0]
        assert final.GetProp("_Name") == f"ethanol-pose-{i}"
        assert final.GetProp("pose_id") == f"ethanol__pose_{i:04d}"
        assert final.GetProp("source_property") == "preserve me"
    accepted = list(
        csv.DictReader(artifacts["accepted.filtered_table"].primary_path().open())
    )
    assert len(accepted) == sum(float(row["quality_passed"]) == 1 for row in rows)


def test_documented_configuration_examples_validate(tmp_path):
    import yaml

    placeholder = tmp_path / "input"
    placeholder.touch()

    def bind_paths(value):
        if isinstance(value, dict):
            return {
                key: str(placeholder)
                if isinstance(key, str) and key.endswith("_path")
                else bind_paths(item)
                for key, item in value.items()
            }
        if isinstance(value, list):
            return [bind_paths(item) for item in value]
        return value

    examples = Path(__file__).parents[1] / "examples/minimize"
    for path in examples.glob("*.yaml"):
        if path.name != "pipeline_scatter.yaml":
            MinimizeConfig.model_validate(bind_paths(yaml.safe_load(path.read_text())))


def test_existing_output_directory_is_not_reused(workflow):
    output = workflow.config.run_directory / "results/minimize"
    output.mkdir(parents=True)
    sentinel = output / "diagnostics.json"
    sentinel.write_text('{"previous_job": true}')
    with pytest.raises(ValueError, match="choose a fresh directory"):
        workflow.prepare_job()
    assert json.loads(sentinel.read_text())["previous_job"] is True


def test_plugin_discovery_does_not_require_openmm():
    import os
    import subprocess
    import sys

    script = """
import importlib.abc
import sys
class BlockScientificRuntime(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname == "openmm" or fullname.startswith("openmm."):
            raise ImportError("OpenMM deliberately unavailable during discovery")
sys.meta_path.insert(0, BlockScientificRuntime())
from caddforge.plugins import get_tool
assert get_tool("md", "minimize").config_cls.example_dict()["mode"] == "ligand_only"
assert "openmm" not in sys.modules
"""
    environment = dict(os.environ, CADD_FORGE_DEV_PLUGINS="cadd_md.tool:MinimizeTool")
    result = subprocess.run(
        [sys.executable, "-c", script], env=environment, capture_output=True, text=True
    )
    assert result.returncode == 0, result.stderr

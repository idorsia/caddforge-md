"""Milestone 1 tests for the Inducia plugin and pipeline contract."""

from __future__ import annotations

from pathlib import Path

try:
    import tomllib
except ModuleNotFoundError:
    import tomli as tomllib

from typer.testing import CliRunner

from caddforge.core import ArtifactKind
from caddforge.cli.main import app

from cadd_md.inducia import InduciaConfig, InduciaWorkflow
from cadd_md.tool import InduciaTool


def test_tool_identity_and_types() -> None:
    assert InduciaTool.section == "md"
    assert InduciaTool.name == "inducia"
    assert InduciaTool.config_cls is InduciaConfig
    assert InduciaTool.workflow_cls is InduciaWorkflow


def test_input_ports_match_conditional_mode_contract() -> None:
    ports = {port.name: port for port in InduciaTool.input_ports}
    assert set(ports) == {
        "receptor",
        "query_ligand",
        "template_ligand",
        "autobox_ligand",
    }
    assert (ports["receptor"].config_field, ports["receptor"].kind) == (
        "receptor_pdb_path",
        ArtifactKind.PROTEIN_STRUCTURE,
    )
    assert (ports["query_ligand"].config_field, ports["query_ligand"].kind) == (
        "query_ligand_sdf_path",
        ArtifactKind.MOLECULE_COLLECTION,
    )
    assert ports["receptor"].required
    assert ports["query_ligand"].required
    assert not ports["template_ligand"].required
    assert not ports["autobox_ligand"].required


def test_output_ports_expose_best_and_collection_artifacts() -> None:
    ports = {port.name: port for port in InduciaTool.output_ports}
    assert set(ports) == {
        "complex",
        "pocket_complex",
        "pocket_manifest",
        "protein",
        "ligand",
        "ranking_table",
        "template_failures",
        "gnina_failures",
        "downstream_failures",
        "pose_manifest",
        "complexes",
        "proteins",
        "ligands",
        "output_dir",
    }
    assert all(not ports[key].required for key in ("template_failures", "gnina_failures", "downstream_failures"))
    assert ports["ranking_table"].kind is ArtifactKind.TABULAR_SCORES
    assert ports["pose_manifest"].kind is ArtifactKind.POSE_MANIFEST
    assert ports["complexes"].path_collection_column == "final_complex"
    assert ports["proteins"].path_collection_column == "final_protein"
    assert ports["ligands"].path_collection_column == "final_ligand"


def test_query_ligand_declares_sdf_split_contract() -> None:
    assert len(InduciaTool.split_contracts) == 1
    contract = InduciaTool.split_contracts[0]
    assert contract.input_field == "query_ligand_sdf_path"
    assert contract.kind is ArtifactKind.MOLECULE_COLLECTION
    assert contract.strategy == "sdf"
    assert contract.merge_outputs["ranking_table"] == "csv"
    assert contract.merge_outputs["best_ligand"] == "sdf"


def test_pyproject_registers_entry_point_and_dependencies() -> None:
    repo_root = Path(__file__).parents[1]
    payload = tomllib.loads((repo_root / "pyproject.toml").read_text(encoding="utf-8"))
    assert payload["project"]["entry-points"]["caddforge.tools"]["md-inducia"] == (
        "cadd_md.tool:InduciaTool"
    )
    dependencies = set(payload["project"]["dependencies"])
    assert "caddforge-core>=0.23.1.dev0" in dependencies
    assert "caddforge-descriptors>=0.8.0" in dependencies
    assert "caddforge-docking>=0.3.0" in dependencies


def test_cli_discovers_inducia_and_shows_complete_config(monkeypatch) -> None:
    monkeypatch.setenv("CADD_FORGE_DEV_PLUGINS", "cadd_md.tool:InduciaTool")
    runner = CliRunner()

    listed = runner.invoke(app, ["list-tools"])
    assert listed.exit_code == 0, listed.output
    assert "[md]" in listed.output
    assert "  - inducia" in listed.output

    shown = runner.invoke(app, ["show-config", "md", "inducia"])
    assert shown.exit_code == 0, shown.output
    assert "mode: template" in shown.output
    assert "max_input_complexes: null" in shown.output
    assert "cnn_scoring: rescore" in shown.output

"""Release-readiness checks for Inducia documentation and examples."""

from __future__ import annotations

import re
from pathlib import Path

try:
    import tomllib
except ModuleNotFoundError:
    import tomli as tomllib
from typing import Any

import pytest
import yaml
from rdkit import Chem
from rdkit.Chem import AllChem
from typer.testing import CliRunner

from caddforge.cli.main import app
from caddforge.pipeline.spec import load_pipeline_spec

from cadd_md.inducia import InduciaConfig
from cadd_md.inducia.config import (
    ClashDetectionSettings,
    ClusteringSettings,
    GninaSettings,
    GrandSettings,
    OpenBPMDSettings,
    PhesaSettings,
)
from cadd_md.tool import InduciaTool

REPO_ROOT = Path(__file__).resolve().parents[1]
README_PATH = REPO_ROOT / "README.md"
PYPROJECT_PATH = REPO_ROOT / "pyproject.toml"
EXAMPLE_DIR = REPO_ROOT / "examples"
MODE_EXAMPLES = {
    "template": EXAMPLE_DIR / "inducia_template.yaml",
    "auto": EXAMPLE_DIR / "inducia_auto.yaml",
}
PIPELINE_EXAMPLE = EXAMPLE_DIR / "inducia_pipeline_scatter.yaml"
NESTED_MODELS = {
    "phesa": PhesaSettings,
    "clustering": ClusteringSettings,
    "clash_detection": ClashDetectionSettings,
    "gnina": GninaSettings,
    "grand": GrandSettings,
    "openbpmd": OpenBPMDSettings,
}


def _readme_inducia_section() -> str:
    text = README_PATH.read_text(encoding="utf-8")
    heading = "## Tool: `inducia`"
    start = text.index(heading)
    following = re.search(r"^## ", text[start + len(heading) :], re.MULTILINE)
    end = start + len(heading) + following.start() if following else len(text)
    return text[start:end]


def _write_sdf(path: Path, *, name: str) -> Path:
    molecule = Chem.AddHs(Chem.MolFromSmiles("CCO"))
    molecule.SetProp("_Name", name)
    assert AllChem.EmbedMolecule(molecule, randomSeed=307) == 0
    writer = Chem.SDWriter(str(path))
    try:
        writer.write(molecule)
    finally:
        writer.close()
    return path


def _load_mode_example(path: Path) -> dict[str, Any]:
    payload = yaml.safe_load(path.read_text(encoding="utf-8"))
    assert isinstance(payload, dict)
    return payload


def _materialize_example(payload: dict[str, Any], tmp_path: Path) -> dict[str, Any]:
    materialized = dict(payload)
    receptor = tmp_path / "receptor.pdb"
    receptor.write_text("HEADER    SYNTHETIC DOCUMENTATION TEST\nEND\n", encoding="utf-8")
    materialized.update(
        {
            "receptor_pdb_path": receptor,
            "query_ligand_sdf_path": _write_sdf(tmp_path / "query.sdf", name="query"),
            "run_directory": tmp_path / "run",
            "registry_path": tmp_path / "registry.sqlite",
        }
    )
    if materialized["mode"] == "template":
        materialized["template_ligand_sdf_path"] = _write_sdf(
            tmp_path / "template.sdf",
            name="known-binder",
        )
    return materialized


def _iter_path_values(payload: Any, *, key: str = ""):
    if isinstance(payload, dict):
        for nested_key, value in payload.items():
            yield from _iter_path_values(value, key=str(nested_key))
    elif isinstance(payload, list):
        for value in payload:
            yield from _iter_path_values(value, key=key)
    elif payload is not None and (key.endswith("_path") or key.endswith("_directory")):
        yield key, Path(str(payload))


def test_readme_inducia_section_has_required_release_subsections() -> None:
    section = _readme_inducia_section()
    headings = (
        "What it does",
        "External dependencies and compute requirements",
        "CLI usage",
        "Python API usage",
        "Inputs and mode selection",
        "Protocol and child-job behavior",
        "Configuration options",
        "Failure semantics",
        "Outputs and pipeline artifacts",
        "Examples",
    )
    for heading in headings:
        assert f"### {heading}" in section
    assert len(section) > 10_000


def test_readme_names_every_config_field_and_nested_setting() -> None:
    section = _readme_inducia_section()
    for field_name in InduciaConfig.model_fields:
        assert f"`{field_name}`" in section, field_name
    for prefix, model in NESTED_MODELS.items():
        for field_name in model.model_fields:
            qualified_name = f"{prefix}.{field_name}"
            assert f"`{qualified_name}`" in section, qualified_name


def test_readme_names_every_pipeline_input_and_output_port() -> None:
    section = _readme_inducia_section()
    for port in InduciaTool.input_ports:
        assert f"`{port.name}`" in section, port.name
        assert f"`{port.config_field}`" in section, port.config_field
    for port in InduciaTool.output_ports:
        assert f"- `{port.name}`:" in section, port.name
        assert f"`{port.result_path_key}`" in section, port.result_path_key


def test_readme_states_mandatory_grand_and_both_score_directions() -> None:
    section = _readme_inducia_section().lower()
    assert "mandatory grand" in section
    assert re.search(r"descending gnina cnnscore, where higher is better", section)
    assert re.search(r"ascending openbpmd compscore, where lower is better", section)
    assert "openbpmd.max_input_complexes" in section


def test_readme_commands_and_python_example_are_valid() -> None:
    section = _readme_inducia_section()
    commands = (
        "caddforge show-config md inducia",
        "caddforge run md inducia --config examples/inducia_template.yaml",
        "caddforge run md inducia --config examples/inducia_auto.yaml",
        "caddforge pipeline run examples/inducia_pipeline_scatter.yaml",
    )
    for command in commands:
        assert command in section
    snippet_match = re.search(
        r"### Python API usage\s*```python\n(?P<code>.*?)```",
        section,
        re.DOTALL,
    )
    assert snippet_match is not None
    compile(snippet_match.group("code"), "README.md:inducia-python-example", "exec")


def test_readme_example_links_resolve() -> None:
    section = _readme_inducia_section()

    for example_path in (*MODE_EXAMPLES.values(), PIPELINE_EXAMPLE):
        relative_path = example_path.relative_to(REPO_ROOT).as_posix()
        assert f"]({relative_path})" in section
        assert example_path.is_file()


@pytest.mark.parametrize("mode", ["template", "auto"])
def test_mode_example_is_complete_and_valid(mode: str, tmp_path: Path) -> None:
    payload = _load_mode_example(MODE_EXAMPLES[mode])

    assert set(payload) == set(InduciaConfig.model_fields)
    for field_name, model in NESTED_MODELS.items():
        assert set(payload[field_name]) == set(model.model_fields)
    config = InduciaConfig.model_validate(_materialize_example(payload, tmp_path))
    assert config.mode == mode


@pytest.mark.parametrize("path", [*MODE_EXAMPLES.values(), PIPELINE_EXAMPLE])
def test_examples_contain_only_relative_placeholders_and_no_credentials(path: Path) -> None:
    text = path.read_text(encoding="utf-8")
    lowered = text.lower()
    for prohibited in (
        "/home/",
        "/opt/",
        "idorsia",
        "nexus",
        "password",
        "secret",
        "token",
        "http://",
        "https://",
        "${",
    ):
        assert prohibited not in lowered
    payload = yaml.safe_load(text)
    assert isinstance(payload, dict)
    for field_name, configured_path in _iter_path_values(payload):
        assert not configured_path.is_absolute(), (field_name, configured_path)


def test_pipeline_scatter_example_matches_inducia_split_contract() -> None:
    spec = load_pipeline_spec(PIPELINE_EXAMPLE)

    assert spec.name == "inducia-template-library"
    assert len(spec.stages) == 1
    stage = spec.stages[0]
    assert stage.id == "inducia"
    assert stage.tool == "md/inducia"
    assert stage.scatter is not None
    assert stage.scatter.by == "query_ligand_sdf_path"
    assert stage.scatter.chunk_size == 1
    assert isinstance(stage.config, dict)
    assert stage.config["query_ligand_sdf_path"] == "query_library.sdf"
    contract = InduciaTool.split_contracts[0]
    assert stage.scatter.by == contract.input_field
    assert contract.strategy == "sdf"


def test_cli_show_config_command_emits_complete_schema(monkeypatch) -> None:
    monkeypatch.setenv("CADD_FORGE_DEV_PLUGINS", "cadd_md.tool:InduciaTool")
    result = CliRunner().invoke(app, ["show-config", "md", "inducia"])

    assert result.exit_code == 0, result.output
    payload = yaml.safe_load(result.output)
    assert set(payload) == set(InduciaConfig.model_fields)
    for field_name, model in NESTED_MODELS.items():
        assert set(payload[field_name]) == set(model.model_fields)


def test_release_metadata_records_explicit_version() -> None:
    project = tomllib.loads(PYPROJECT_PATH.read_text(encoding="utf-8"))

    from packaging.version import Version

    version = Version(project["project"]["version"])
    assert not version.is_devrelease and version.local is None
    assert "version" not in project["project"].get("dynamic", [])
    assert set(project["project"]["optional-dependencies"]["test"]) == {
        "hypothesis>=6.0",
        "pytest>=8.0",
        "tomli>=2; python_version < '3.11'",
    }

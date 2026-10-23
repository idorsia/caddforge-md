"""Check the complete public GaMD configuration through the CLI."""

from importlib import metadata
from pathlib import Path
from typing import Any

from pydantic import BaseModel
from typer.testing import CliRunner
import yaml

from caddforge.cli.main import app
from cadd_md.gamd import GaMDConfig


def assert_complete(payload: dict[str, Any], model: BaseModel) -> None:
    """Require all model fields, including fields of nested list entries."""
    assert set(payload) == set(type(model).model_fields)
    for name in type(model).model_fields:
        value = getattr(model, name)
        if isinstance(value, BaseModel):
            assert_complete(payload[name], value)
        elif isinstance(value, list):
            for item, parsed in zip(payload[name], value):
                if isinstance(parsed, BaseModel):
                    assert_complete(item, parsed)


def test_show_config_exposes_all_options_and_round_trips(tmp_path: Path, monkeypatch) -> None:
    """Exercise installed plugin discovery, YAML serialization and nested completeness."""
    from caddforge import plugins

    # Isolate this CLI test from unrelated installed tool distributions.
    entries = [
        entry for entry in metadata.entry_points(group="caddforge.tools") if entry.name == "md-gamd"
    ]
    assert len(entries) == 1
    monkeypatch.setattr(plugins, "_iter_tool_entry_points", lambda: entries)
    monkeypatch.delenv("CADD_FORGE_DEV_PLUGINS", raising=False)
    result = CliRunner().invoke(app, ["show-config", "md", "gamd"])
    assert result.exit_code == 0, result.output
    payload = yaml.safe_load(result.output)
    config_path = tmp_path / "gamd.yaml"
    config_path.write_text(result.output)
    parsed = GaMDConfig.from_yaml(config_path)
    assert_complete(payload, parsed)
    assert payload["analysis"]["cvs"]
    assert payload["analysis"]["profiles"]
    assert parsed.mode == "simulate"
    assert parsed.production_ns == 200
    assert payload["trajectory_format"] == parsed.trajectory_format == "xtc"


def test_example_preserves_defaults_and_does_not_change_analysis_defaults() -> None:
    """Only the documented editable inputs and analysis examples override defaults."""
    from cadd_md.gamd.config import AnalysisConfig

    example = GaMDConfig.example_dict()
    overrides = {"protein_pdb_path", "production_ns", "repeats", "seed", "platform", "analysis"}
    for name, field in GaMDConfig.model_fields.items():
        if name in overrides:
            continue
        default = field.get_default(call_default_factory=True)
        if isinstance(default, BaseModel):
            default = default.model_dump(mode="json")
        assert example[name] == default, name
    defaults = AnalysisConfig().model_dump(mode="json")
    assert defaults["cvs"] == defaults["profiles"] == []
    for name in defaults.keys() - {"cvs", "profiles"}:
        assert example["analysis"][name] == defaults[name], name


def test_trajectory_format_is_validated_and_preserves_legacy_resume_fingerprints():
    """Exchange format does not change the dynamics or older resume identities."""
    import hashlib
    import json
    import pytest
    from caddforge.config import BaseConfig
    from cadd_md.gamd.workflow import _fingerprint_config

    config = GaMDConfig(protein_pdb_path="protein.pdb", production_ns=1)
    assert _fingerprint_config(config) == _fingerprint_config(
        config.model_copy(update={"trajectory_format": "dcd"})
    )
    assert _fingerprint_config(config) == _fingerprint_config(
        config.model_copy(update={"coordinate_storage": "full_precision"})
    )
    legacy = config.model_dump(mode="json", exclude={
        *BaseConfig.model_fields, "resume", "trajectory_format", "coordinate_storage",
        "log_sync_interval_seconds", "result_sync_interval_seconds",
        "input_retry_attempts", "input_retry_delay_seconds",
    })
    assert _fingerprint_config(config) == hashlib.sha256(
        json.dumps(legacy, sort_keys=True).encode()
    ).hexdigest()
    with pytest.raises(ValueError, match="trajectory_format"):
        GaMDConfig(protein_pdb_path="protein.pdb", production_ns=1, trajectory_format="trr")

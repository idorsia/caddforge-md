"""Opt-in scientific smoke test for the complete Inducia protocol.

No structure is bundled with the repository and this module never downloads data implicitly.
Provide an openly licensed test system through a complete Inducia YAML configuration and opt in
explicitly. The ordinary test suite therefore remains deterministic, offline, and independent of
scientific executables.
"""

from __future__ import annotations

import importlib.util
import os
import shutil
from pathlib import Path

import pytest
import yaml

from caddforge.core.execution import load_result_for_job, submit_workflow
from caddforge.core.job import JobStatus

from cadd_md.inducia import InduciaConfig, InduciaWorkflow
from cadd_md.tool import InduciaTool

pytestmark = [pytest.mark.external, pytest.mark.slow]

_OPT_IN_VARIABLE = "CADDFORGE_INDUCIA_EXTERNAL_CONFIG"
_RUNTIME_MODULES = (
    "MDAnalysis",
    "grand",
    "mdtraj",
    "pandas",
    "parmed",
    "openff.toolkit",
    "openff.units",
    "openmm",
    "openmmforcefields",
    "openmmtools",
    "pyocl.chem.phesa",
    "simtk.openmm",
)
_RUNTIME_COMMANDS = ("antechamber", "parmchk2", "pdb4amber", "tleap")


def _module_available(module_name: str) -> bool:
    try:
        return importlib.util.find_spec(module_name) is not None
    except (ImportError, ModuleNotFoundError, ValueError):
        return False


def _load_external_config(tmp_path: Path) -> InduciaConfig:
    configured_path = os.environ.get(_OPT_IN_VARIABLE, "").strip()
    if not configured_path:
        pytest.skip(
            f"Set {_OPT_IN_VARIABLE} to an openly licensed Inducia YAML configuration "
            "to run the external/slow protocol test."
        )
    config_path = Path(configured_path).expanduser()
    if not config_path.is_file():
        pytest.skip(f"External Inducia configuration is unavailable: {config_path}")
    payload = yaml.safe_load(config_path.read_text(encoding="utf-8")) or {}
    if not isinstance(payload, dict):
        pytest.fail("External Inducia YAML must contain a configuration mapping.")
    config_root = config_path.resolve().parent
    for field_name in (
        "receptor_pdb_path",
        "query_ligand_sdf_path",
        "template_ligand_sdf_path",
        "autobox_ligand_path",
    ):
        value = payload.get(field_name)
        if value and not Path(value).is_absolute():
            payload[field_name] = config_root / value
    for group_name, field_name in (
        ("gnina", "cnn_model"),
        ("openbpmd", "openbpmd_script_path"),
    ):
        group = payload.get(group_name)
        if isinstance(group, dict):
            value = group.get(field_name)
            if value and not Path(value).is_absolute():
                group[field_name] = config_root / value
    payload.update(
        {
            "backend": "local",
            "run_directory": tmp_path / "run",
            "registry_path": tmp_path / "registry.sqlite",
            "job_name": "inducia-external-smoke",
        }
    )
    return InduciaConfig.model_validate(payload)


def _require_external_runtime(config: InduciaConfig) -> None:
    missing_modules = [name for name in _RUNTIME_MODULES if not _module_available(name)]
    commands = (*_RUNTIME_COMMANDS, config.gnina.gnina_executable)
    missing_commands = [name for name in commands if shutil.which(name) is None]
    if missing_modules or missing_commands:
        details: list[str] = []
        if missing_modules:
            details.append("Python modules: " + ", ".join(missing_modules))
        if missing_commands:
            details.append("commands: " + ", ".join(missing_commands))
        pytest.skip(
            "External Inducia runtime dependencies are unavailable ("
            + "; ".join(details)
            + ")."
        )


def test_complete_inducia_protocol_with_external_system(tmp_path: Path) -> None:
    """Run the real child workflows when a licensed system and all runtimes are supplied."""
    config = _load_external_config(tmp_path)
    _require_external_runtime(config)
    workflow = InduciaWorkflow(config)

    job = submit_workflow(
        workflow,
        config,
        backend_name="local",
        input_ports=InduciaTool.input_ports,
    )
    result = load_result_for_job(job)

    assert result is not None
    assert result.status is JobStatus.COMPLETED
    required_paths = {
        port.result_path_key
        for port in InduciaTool.output_ports
        if port.required
    }
    assert required_paths <= set(result.paths)
    assert all(result.paths[key].exists() for key in required_paths)

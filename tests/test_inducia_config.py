"""Milestone 1 tests for the clean-room Inducia configuration contract."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
import yaml
from pydantic import ValidationError
from rdkit import Chem
from rdkit.Chem import AllChem

from caddforge.config import BaseConfig

from cadd_md.inducia import PHESA_PP_WEIGHTS, InduciaConfig, InduciaWorkflow


def _write_receptor(path: Path) -> Path:
    path.write_text("HEADER    SYNTHETIC TEST RECEPTOR\nEND\n", encoding="utf-8")
    return path


def _write_sdf(path: Path, *, records: int = 1, is_3d: bool = True) -> Path:
    writer = Chem.SDWriter(str(path))
    try:
        for index in range(records):
            molecule = Chem.AddHs(Chem.MolFromSmiles("CCO"))
            if is_3d:
                status = AllChem.EmbedMolecule(molecule, randomSeed=100 + index)
                assert status == 0
            else:
                AllChem.Compute2DCoords(molecule)
            molecule.SetProp("_Name", f"synthetic_{index}")
            writer.write(molecule)
    finally:
        writer.close()
    return path


def _inputs(tmp_path: Path) -> tuple[Path, Path, Path, Path]:
    receptor = _write_receptor(tmp_path / "receptor.pdb")
    query = _write_sdf(tmp_path / "query.sdf")
    template = _write_sdf(tmp_path / "template.sdf")
    autobox = _write_sdf(tmp_path / "autobox.sdf")
    return receptor, query, template, autobox


def _template_kwargs(tmp_path: Path) -> dict[str, Any]:
    receptor, query, template, _autobox = _inputs(tmp_path)
    return {
        "mode": "template",
        "receptor_pdb_path": receptor,
        "query_ligand_sdf_path": query,
        "template_ligand_sdf_path": template,
        "run_directory": tmp_path / "run",
        "registry_path": tmp_path / "registry.sqlite",
    }


def test_template_mode_defaults_and_path_normalization(tmp_path: Path) -> None:
    config = InduciaConfig(**_template_kwargs(tmp_path))

    assert config.mode == "template"
    assert config.receptor_pdb_path.is_absolute()
    assert config.query_ligand_sdf_path.is_absolute()
    assert config.template_ligand_sdf_path is not None
    assert config.template_ligand_sdf_path.is_absolute()
    assert config.phesa.max_confs == 200
    assert config.clustering.rmsd_cutoff_angstrom == 1.0
    assert config.clash_detection.allowed_vdw_overlap_angstrom == 0.4
    assert config.gnina.auto_flex_radius_angstrom == 3.5
    assert config.gnina.auto_max_flexible_residues == 12
    assert config.gnina.cnn_scoring == "rescore"
    assert config.gnina.pose_sort_order == "CNNscore"
    assert config.openbpmd.max_input_complexes is None
    assert PHESA_PP_WEIGHTS == tuple(index / 20 for index in range(21))


def test_auto_mode_accepts_manual_box(tmp_path: Path) -> None:
    receptor, query, _template, _autobox = _inputs(tmp_path)

    config = InduciaConfig(
        mode="auto",
        receptor_pdb_path=receptor,
        query_ligand_sdf_path=query,
        box_center=(1.0, 2.0, 3.0),
        box_size=(20.0, 21.0, 22.0),
    )

    assert config.box_center == (1.0, 2.0, 3.0)
    assert config.box_size == (20.0, 21.0, 22.0)
    assert config.autobox_ligand_path is None


def test_auto_mode_accepts_autobox_ligand(tmp_path: Path) -> None:
    receptor, query, _template, autobox = _inputs(tmp_path)

    config = InduciaConfig(
        mode="auto",
        receptor_pdb_path=receptor,
        query_ligand_sdf_path=query,
        autobox_ligand_path=autobox,
    )

    assert config.autobox_ligand_path == autobox.resolve()
    assert config.box_center is None
    assert config.box_size is None


@pytest.mark.parametrize(
    ("updates", "message"),
    [
        ({"template_ligand_sdf_path": None}, "required in template mode"),
        ({"box_center": (0.0, 0.0, 0.0), "box_size": (10.0, 10.0, 10.0)}, "Template mode"),
        ({"autobox_ligand_path": "AUTBOX"}, "Template mode"),
    ],
)
def test_template_mode_rejects_missing_or_auto_inputs(
    tmp_path: Path,
    updates: dict[str, Any],
    message: str,
) -> None:
    kwargs = _template_kwargs(tmp_path)
    if updates.get("autobox_ligand_path") == "AUTBOX":
        updates = {"autobox_ligand_path": _write_sdf(tmp_path / "other_box.sdf")}
    kwargs.update(updates)

    with pytest.raises(ValidationError, match=message):
        InduciaConfig(**kwargs)


def test_auto_mode_requires_exactly_one_box_strategy(tmp_path: Path) -> None:
    receptor, query, _template, autobox = _inputs(tmp_path)
    base = {
        "mode": "auto",
        "receptor_pdb_path": receptor,
        "query_ligand_sdf_path": query,
    }

    with pytest.raises(ValidationError, match="exactly one search-space definition"):
        InduciaConfig(**base)
    with pytest.raises(ValidationError, match="exactly one search-space definition"):
        InduciaConfig(
            **base,
            box_center=(0.0, 0.0, 0.0),
            box_size=(10.0, 10.0, 10.0),
            autobox_ligand_path=autobox,
        )


def test_auto_mode_rejects_template_ligand(tmp_path: Path) -> None:
    receptor, query, template, _autobox = _inputs(tmp_path)
    with pytest.raises(ValidationError, match="not allowed in auto mode"):
        InduciaConfig(
            mode="auto",
            receptor_pdb_path=receptor,
            query_ligand_sdf_path=query,
            template_ligand_sdf_path=template,
            box_center=(0.0, 0.0, 0.0),
            box_size=(10.0, 10.0, 10.0),
        )


@pytest.mark.parametrize("legacy_field", ["reference_sdf_path", "flexres", "run_grand"])
def test_legacy_draft_fields_are_forbidden(tmp_path: Path, legacy_field: str) -> None:
    kwargs = _template_kwargs(tmp_path)
    kwargs[legacy_field] = True
    with pytest.raises(ValidationError, match="Extra inputs are not permitted"):
        InduciaConfig(**kwargs)


@pytest.mark.parametrize("unsupported_mode", ["reference", "independent"])
def test_only_template_and_auto_modes_are_supported(tmp_path: Path, unsupported_mode: str) -> None:
    kwargs = _template_kwargs(tmp_path)
    kwargs["mode"] = unsupported_mode
    with pytest.raises(ValidationError, match="template.*auto"):
        InduciaConfig(**kwargs)


def test_sdf_inputs_require_one_readable_3d_molecule(tmp_path: Path) -> None:
    kwargs = _template_kwargs(tmp_path)
    kwargs["query_ligand_sdf_path"] = _write_sdf(tmp_path / "two.sdf", records=2)
    with pytest.raises(ValidationError, match="exactly one readable molecule"):
        InduciaConfig(**kwargs)

    kwargs["query_ligand_sdf_path"] = _write_sdf(tmp_path / "two_dimensional.sdf", is_3d=False)
    with pytest.raises(ValidationError, match="exactly one 3D conformer"):
        InduciaConfig(**kwargs)


def test_openbpmd_limit_and_cnn_scoring_are_strict(tmp_path: Path) -> None:
    kwargs = _template_kwargs(tmp_path)
    kwargs["openbpmd"] = {"max_input_complexes": 0}
    with pytest.raises(ValidationError, match="max_input_complexes"):
        InduciaConfig(**kwargs)

    kwargs["openbpmd"] = {"max_input_complexes": 3}
    kwargs["gnina"] = {"cnn_scoring": "none"}
    with pytest.raises(ValidationError, match="cnn_scoring"):
        InduciaConfig(**kwargs)


@pytest.mark.parametrize("protocol_option", ["--minimize", "--flexres", "--cnn_scoring"])
def test_raw_gnina_arguments_cannot_override_protocol(
    tmp_path: Path,
    protocol_option: str,
) -> None:
    kwargs = _template_kwargs(tmp_path)
    kwargs["gnina"] = {"extra_gnina_args": [protocol_option]}
    with pytest.raises(ValidationError, match="cannot override Inducia protocol options"):
        InduciaConfig(**kwargs)


def test_phesa_weights_are_not_user_configurable(tmp_path: Path) -> None:
    kwargs = _template_kwargs(tmp_path)
    kwargs["phesa"] = {"max_confs": 200, "pp_weights": [0.0, 1.0]}
    with pytest.raises(ValidationError, match="Extra inputs are not permitted"):
        InduciaConfig(**kwargs)


def test_example_configuration_is_complete() -> None:
    example = InduciaConfig.example_dict()
    assert set(example) == set(InduciaConfig.model_fields)
    assert example["mode"] == "template"
    assert example["gnina"]["cnn_scoring"] == "rescore"
    assert example["openbpmd"]["max_input_complexes"] is None
    assert "run_grand" not in example


def test_checked_in_example_yaml_covers_all_inducia_fields() -> None:
    example_path = Path(__file__).parents[1] / "examples" / "inducia_template.yaml"
    payload = yaml.safe_load(example_path.read_text(encoding="utf-8"))
    inducia_fields = set(InduciaConfig.model_fields) - set(BaseConfig.model_fields)
    assert inducia_fields <= set(payload)


def test_workflow_prepares_registered_parent_job(tmp_path: Path) -> None:
    config = InduciaConfig(**_template_kwargs(tmp_path))
    workflow = InduciaWorkflow(config)

    job = workflow.prepare_job()

    assert job.tool_name == "inducia"
    assert job.metadata["section"] == "md"
    assert job.metadata["mode"] == "template"
    assert (Path(job.run_directory) / "config.json").is_file()
    assert (Path(job.run_directory) / "metadata.json").is_file()


def test_workflow_exposes_end_to_end_and_reusable_phase_apis(tmp_path: Path) -> None:
    config = InduciaConfig(**_template_kwargs(tmp_path))
    workflow = InduciaWorkflow(config)
    assert callable(workflow.run)
    assert callable(workflow.prepare_template_poses)
    assert callable(workflow.generate_template_gnina_poses)
    assert callable(workflow.generate_auto_gnina_poses)
    assert callable(workflow.run_downstream_poses)


@pytest.mark.parametrize("legacy_field", [
    "independent_flex_radius_angstrom", "independent_max_flexible_residues",
])
def test_old_gnina_mode_settings_are_forbidden(tmp_path: Path, legacy_field: str) -> None:
    kwargs = _template_kwargs(tmp_path)
    kwargs["gnina"] = {legacy_field: 4}
    with pytest.raises(ValidationError, match="Extra inputs are not permitted"):
        InduciaConfig(**kwargs)

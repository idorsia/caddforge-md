"""Tests for ``GrandConfig`` validation, example config, and field defaults.

This module implements the configuration-layer tests for the ``grand`` tool
(spec: ``.kiro/specs/grand``). It covers the following design correctness
properties plus a field-presence/defaults unit suite:

- Property 1  (task 5.4)  — Numeric configuration bounds are enforced.
- Property 2  (task 5.5)  — Log-sync interval range is enforced.
- Property 3  (task 5.6)  — File-type suffixes are validated.
- Property 4  (task 5.7)  — Output filenames reject path separators.
- Property 5  (task 5.8)  — Missing required input files are rejected.
- Property 6  (task 5.9)  — Ligand residue name format is validated.
- Property 7  (task 5.10) — Input paths are normalized to absolute.
- Property 9  (task 5.11) — The example configuration is complete and reloadable.
- Unit tests  (task 5.12) — Field presence and documented defaults.

Property tests use Hypothesis with ``@settings(max_examples=100)``. Because
``GrandConfig`` requires existing ``.pdb`` and ``.sdf`` input files, the helpers
below write valid placeholder input files into a temporary directory and build a
base valid kwargs dict; each property test then varies a single field at a time.

``GrandConfig`` performs all validation in a Pydantic ``model_validator``, so
invalid inputs raise ``pydantic.ValidationError`` (a subclass of ``ValueError``).
Tests catch ``ValueError`` and assert that the offending field name appears in the
error string.
"""

from __future__ import annotations

import string
from pathlib import Path
from typing import Any

import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st
from pydantic import ValidationError

from cadd_md.grand.workflow import GrandConfig


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #

# Documented non-required field defaults from Design §Data Models → GrandConfig.
_EXPECTED_DEFAULTS: dict[str, Any] = {
    "sphere_radius_angstrom": 10.0,
    "n_ghost_waters": 150,
    "nonbonded_cutoff_nm": 0.9,
    "temperature_kelvin": 300.0,
    "initialization_passes": 7500,
    "max_production_passes": 100000,
    "ph": 7.4,
    "padding_nm": 1.2,
    "ionic_strength_molar": 0.15,
    "ligand_selection": None,
    "align_selection": None,
    "frame_analysis_interval": 1,
    "log_sync_interval_seconds": 30,
    "backend": "local",
    "output_dir_name": "output",
    "trajectory_filename": "gcmc_trajectory.dcd",
    "ghost_water_filename": "ghost_water_state.txt",
    "checkpoint_filename": "gcmc_checkpoint.chk",
    "hydrated_complex_filename": "hydrated_complex.pdb",
    "gcmc_summary_filename": "gcmc_summary.json",
    "representative_complex_filename": "representative_complex.pdb",
    "representative_protein_filename": "representative_protein.pdb",
    "representative_ligand_filename": "representative_ligand.sdf",
    "selection_summary_filename": "selection_summary.json",
}

# Output-filename fields (all must reject path separators; Requirement 2.12).
_OUTPUT_FILENAME_FIELDS = (
    "trajectory_filename",
    "ghost_water_filename",
    "checkpoint_filename",
    "hydrated_complex_filename",
    "gcmc_summary_filename",
    "representative_complex_filename",
    "representative_protein_filename",
    "representative_ligand_filename",
    "selection_summary_filename",
)


def _write(path: Path, text: str = "x") -> Path:
    """Write a placeholder file and return its path."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return path


def _write_inputs(directory: Path) -> tuple[Path, Path]:
    """Create valid placeholder ``.pdb`` and ``.sdf`` input files in ``directory``.

    Returns:
        tuple[Path, Path]: (complex_pdb_path, ligand_template_sdf).
    """
    complex_pdb = _write(directory / "complex.pdb")
    ligand_sdf = _write(directory / "ligand_template.sdf")
    return complex_pdb, ligand_sdf


def _base_kwargs(directory: Path) -> dict[str, Any]:
    """Build a base valid kwargs dict for ``GrandConfig`` using placeholder inputs."""
    complex_pdb, ligand_sdf = _write_inputs(directory)
    return {
        "complex_pdb_path": complex_pdb,
        "ligand_template_sdf": ligand_sdf,
        "ligand_resname": "LIG",
    }


# --------------------------------------------------------------------------- #
# Property 1 (task 5.4): Numeric configuration bounds are enforced.
# Validates: Requirements 2.7, 2.8
# --------------------------------------------------------------------------- #

# Fields constrained to strictly positive values (a value <= 0 is invalid).
_POSITIVE_FLOAT_FIELDS = ("sphere_radius_angstrom", "nonbonded_cutoff_nm", "temperature_kelvin")
# Fields constrained to integers >= 1 (a value < 1 is invalid).
_MIN_ONE_INT_FIELDS = ("n_ghost_waters", "initialization_passes", "max_production_passes", "frame_analysis_interval")


@settings(max_examples=100, deadline=None, suppress_health_check=[HealthCheck.function_scoped_fixture])
@given(
    field=st.sampled_from(_POSITIVE_FLOAT_FIELDS),
    value=st.floats(max_value=0.0, allow_nan=False, allow_infinity=False),
)
def test_property1_positive_float_fields_reject_non_positive(field: str, value: float, tmp_path_factory) -> None:
    """Property 1: sphere_radius/nonbonded_cutoff/temperature must be > 0.

    For any value <= 0 assigned to one of these float fields, construction raises
    a validation error whose message names the offending field.
    Validates: Requirements 2.7, 2.8.
    """
    kwargs = _base_kwargs(tmp_path_factory.mktemp("p1f"))
    kwargs[field] = value

    with pytest.raises(ValueError) as exc_info:
        GrandConfig(**kwargs)
    assert field in str(exc_info.value)


@settings(max_examples=100, deadline=None, suppress_health_check=[HealthCheck.function_scoped_fixture])
@given(
    field=st.sampled_from(_MIN_ONE_INT_FIELDS),
    value=st.integers(max_value=0),
)
def test_property1_min_one_int_fields_reject_below_one(field: str, value: int, tmp_path_factory) -> None:
    """Property 1: ghost-water/pass/interval counts must be >= 1.

    For any integer < 1 assigned to one of these integer fields, construction
    raises a validation error whose message names the offending field.
    Validates: Requirements 2.7, 2.8.
    """
    kwargs = _base_kwargs(tmp_path_factory.mktemp("p1i"))
    kwargs[field] = value

    with pytest.raises(ValueError) as exc_info:
        GrandConfig(**kwargs)
    assert field in str(exc_info.value)


# --------------------------------------------------------------------------- #
# Property 2 (task 5.5): Log-sync interval range is enforced.
# Validates: Requirements 8.2, 8.3
# --------------------------------------------------------------------------- #


@settings(max_examples=100, deadline=None, suppress_health_check=[HealthCheck.function_scoped_fixture])
@given(value=st.integers(min_value=-10_000, max_value=10_000))
def test_property2_log_sync_interval_range(value: int, tmp_path_factory) -> None:
    """Property 2: construction succeeds iff log_sync_interval_seconds in 1..3600.

    Otherwise it raises a validation error naming the field and the accepted range.
    Validates: Requirements 8.2, 8.3.
    """
    kwargs = _base_kwargs(tmp_path_factory.mktemp("p2"))
    kwargs["log_sync_interval_seconds"] = value

    if 1 <= value <= 3600:
        cfg = GrandConfig(**kwargs)
        assert cfg.log_sync_interval_seconds == value
    else:
        with pytest.raises(ValueError) as exc_info:
            GrandConfig(**kwargs)
        message = str(exc_info.value)
        assert "log_sync_interval_seconds" in message
        assert "3600" in message


# --------------------------------------------------------------------------- #
# Property 3 (task 5.6): File-type suffixes are validated.
# Validates: Requirements 2.4, 2.5
# --------------------------------------------------------------------------- #

_suffix_letters = st.text(alphabet=string.ascii_lowercase, min_size=1, max_size=5)


@settings(max_examples=100, deadline=None, suppress_health_check=[HealthCheck.function_scoped_fixture])
@given(suffix=_suffix_letters.filter(lambda s: s != "pdb"))
def test_property3_structure_suffix_must_be_pdb(suffix: str, tmp_path_factory) -> None:
    """Property 3: a structure path not ending .pdb raises indicating the file type.

    The wrong-suffix file is created so the suffix check (not the existence check)
    is what triggers. Validates: Requirement 2.4.
    """
    work = tmp_path_factory.mktemp("p3pdb")
    _, ligand_sdf = _write_inputs(work)
    bad_complex = _write(work / f"structure.{suffix}")

    with pytest.raises(ValueError) as exc_info:
        GrandConfig(complex_pdb_path=bad_complex, ligand_template_sdf=ligand_sdf, ligand_resname="LIG")
    message = str(exc_info.value)
    assert "complex_pdb_path" in message
    assert "pdb" in message.lower()


@settings(max_examples=100, deadline=None, suppress_health_check=[HealthCheck.function_scoped_fixture])
@given(suffix=_suffix_letters.filter(lambda s: s not in {"sdf", "sd"}))
def test_property3_ligand_template_suffix_must_be_sdf(suffix: str, tmp_path_factory) -> None:
    """Property 3: a ligand-template path not ending .sdf/.sd raises the file type.

    The wrong-suffix file is created so the suffix check (not the existence check)
    is what triggers. Validates: Requirement 2.5.
    """
    work = tmp_path_factory.mktemp("p3sdf")
    complex_pdb = _write(work / "complex.pdb")
    bad_ligand = _write(work / f"ligand.{suffix}")

    with pytest.raises(ValueError) as exc_info:
        GrandConfig(complex_pdb_path=complex_pdb, ligand_template_sdf=bad_ligand, ligand_resname="LIG")
    message = str(exc_info.value)
    assert "ligand_template_sdf" in message
    assert "sdf" in message.lower()


# --------------------------------------------------------------------------- #
# Property 4 (task 5.7): Output filenames reject path separators.
# Validates: Requirement 2.12
# --------------------------------------------------------------------------- #

_name_part = st.text(alphabet=string.ascii_letters + string.digits + "_-.", max_size=4)


@settings(max_examples=100, deadline=None, suppress_health_check=[HealthCheck.function_scoped_fixture])
@given(
    field=st.sampled_from(("output_dir_name",) + _OUTPUT_FILENAME_FIELDS),
    left=_name_part,
    sep=st.sampled_from(("/", "\\")),
    right=st.text(alphabet=string.ascii_letters + string.digits, min_size=1, max_size=4),
)
def test_property4_output_names_reject_separators(
    field: str, left: str, sep: str, right: str, tmp_path_factory
) -> None:
    """Property 4: any value containing / or \\ for an output name field raises.

    The raised validation error names the offending field.
    Validates: Requirement 2.12.
    """
    kwargs = _base_kwargs(tmp_path_factory.mktemp("p4"))
    bad_value = f"{left}{sep}{right}"
    kwargs[field] = bad_value

    with pytest.raises(ValueError) as exc_info:
        GrandConfig(**kwargs)
    assert field in str(exc_info.value)


# --------------------------------------------------------------------------- #
# Property 5 (task 5.8): Missing required input files are rejected.
# Validates: Requirement 2.3
# --------------------------------------------------------------------------- #


@settings(max_examples=100, deadline=None, suppress_health_check=[HealthCheck.function_scoped_fixture])
@given(
    field=st.sampled_from(("complex_pdb_path", "ligand_template_sdf")),
    stem=st.text(alphabet=string.ascii_lowercase, min_size=1, max_size=8),
)
def test_property5_missing_required_input_files(field: str, stem: str, tmp_path_factory) -> None:
    """Property 5: a nonexistent required input path raises naming field and path.

    Validates: Requirement 2.3.
    """
    work = tmp_path_factory.mktemp("p5")
    complex_pdb, ligand_sdf = _write_inputs(work)

    if field == "complex_pdb_path":
        missing = work / f"{stem}_missing.pdb"
        complex_pdb = missing
    else:
        missing = work / f"{stem}_missing.sdf"
        ligand_sdf = missing

    assert not missing.exists()

    with pytest.raises(ValueError) as exc_info:
        GrandConfig(complex_pdb_path=complex_pdb, ligand_template_sdf=ligand_sdf, ligand_resname="LIG")
    message = str(exc_info.value)
    assert field in message
    assert str(missing) in message


# --------------------------------------------------------------------------- #
# Property 6 (task 5.9): Ligand residue name format is validated.
# Validates: Requirement 2.2
# --------------------------------------------------------------------------- #


def _resname_is_valid(resname: str) -> bool:
    """Mirror the spec rule: 1-4 chars, no whitespace, no path separator."""
    if not (1 <= len(resname) <= 4):
        return False
    if any(ch.isspace() for ch in resname):
        return False
    if "/" in resname or "\\" in resname:
        return False
    return True


@settings(max_examples=100, deadline=None, suppress_health_check=[HealthCheck.function_scoped_fixture])
@given(resname=st.text(max_size=8))
def test_property6_ligand_resname_format(resname: str, tmp_path_factory) -> None:
    """Property 6: construction succeeds iff ligand_resname is 1-4 chars, no space/sep.

    Validates: Requirement 2.2.
    """
    kwargs = _base_kwargs(tmp_path_factory.mktemp("p6"))
    kwargs["ligand_resname"] = resname

    if _resname_is_valid(resname):
        cfg = GrandConfig(**kwargs)
        assert cfg.ligand_resname == resname
    else:
        with pytest.raises(ValueError):
            GrandConfig(**kwargs)


# --------------------------------------------------------------------------- #
# Property 7 (task 5.10): Input paths are normalized to absolute.
# Validates: Requirement 2.9
# --------------------------------------------------------------------------- #


@settings(max_examples=50, deadline=None, suppress_health_check=[HealthCheck.function_scoped_fixture])
@given(subdir=st.text(alphabet=string.ascii_lowercase, min_size=1, max_size=8))
def test_property7_input_paths_normalized_to_absolute(subdir: str, monkeypatch, tmp_path_factory) -> None:
    """Property 7: relative input paths are stored as absolute after construction.

    Passes relative paths (by running with cwd at a temp dir) and asserts the
    stored paths are absolute and resolve to the created files.
    Validates: Requirement 2.9.
    """
    root = tmp_path_factory.mktemp("p7")
    input_dir = root / subdir
    complex_pdb, ligand_sdf = _write_inputs(input_dir)
    monkeypatch.chdir(root)

    rel_complex = Path(subdir) / "complex.pdb"
    rel_ligand = Path(subdir) / "ligand_template.sdf"
    assert not rel_complex.is_absolute()
    assert not rel_ligand.is_absolute()

    cfg = GrandConfig(complex_pdb_path=rel_complex, ligand_template_sdf=rel_ligand, ligand_resname="LIG")

    assert cfg.complex_pdb_path.is_absolute()
    assert cfg.ligand_template_sdf.is_absolute()
    assert cfg.complex_pdb_path.resolve() == complex_pdb.resolve()
    assert cfg.ligand_template_sdf.resolve() == ligand_sdf.resolve()


# --------------------------------------------------------------------------- #
# Property 9 (task 5.11): The example configuration is complete and reloadable.
# Validates: Requirement 1.5
# --------------------------------------------------------------------------- #


def test_property9_example_dict_covers_every_configurable_field() -> None:
    """Property 9: example_dict() contains an entry for every configurable field.

    Validates: Requirement 1.5.
    """
    example = GrandConfig.example_dict()
    for field_name in GrandConfig.model_fields:
        assert field_name in example, f"example_dict() missing field: {field_name}"


def test_property9_example_dict_reloads_as_valid_config(monkeypatch, tmp_path) -> None:
    """Property 9: the example dict reloads as a valid GrandConfig.

    The example references relative input paths (``complex.pdb`` and
    ``ligand_template.sdf``); after creating those files in the working directory,
    reloading the example dict must validate without raising.
    Validates: Requirement 1.5.
    """
    example = GrandConfig.example_dict()

    monkeypatch.chdir(tmp_path)
    _write(tmp_path / example["complex_pdb_path"])
    _write(tmp_path / example["ligand_template_sdf"])

    cfg = GrandConfig.model_validate(example)

    assert cfg.ligand_resname == example["ligand_resname"]
    assert cfg.complex_pdb_path.is_absolute()
    assert cfg.ligand_template_sdf.is_absolute()


# --------------------------------------------------------------------------- #
# Unit tests (task 5.12): field presence and documented defaults.
# Validates: Requirements 2.1, 2.6, 2.8, 2.10
# --------------------------------------------------------------------------- #


def test_required_input_fields_exist(tmp_path: Path) -> None:
    """Required input fields exist and are populated on a valid config (Req 2.1)."""
    kwargs = _base_kwargs(tmp_path)
    cfg = GrandConfig(**kwargs)

    for field_name in ("complex_pdb_path", "ligand_template_sdf", "ligand_resname"):
        assert field_name in GrandConfig.model_fields
    assert cfg.complex_pdb_path.name == "complex.pdb"
    assert cfg.ligand_template_sdf.name == "ligand_template.sdf"
    assert cfg.ligand_resname == "LIG"


@pytest.mark.parametrize(("field_name", "expected"), sorted(_EXPECTED_DEFAULTS.items()))
def test_configurable_field_defaults(field_name: str, expected: Any, tmp_path: Path) -> None:
    """Each non-required field has its documented default (Req 2.6, 2.8, 2.10).

    ``ligand_selection`` is derived from ``ligand_resname`` during validation, so
    the model-field default (before validation) is asserted separately below; here
    it must be ``None`` prior to derivation on a config where it is not set.
    """
    # The model-field default must match the documented default.
    field = GrandConfig.model_fields[field_name]
    default = field.get_default(call_default_factory=True)
    if isinstance(default, Path):
        default = str(default)
    assert default == expected, f"{field_name} default {default!r} != documented {expected!r}"


def test_ligand_selection_derived_when_unset(tmp_path: Path) -> None:
    """ligand_selection defaults to None but is derived from ligand_resname (Req 2.8)."""
    assert GrandConfig.model_fields["ligand_selection"].get_default(call_default_factory=True) is None
    cfg = GrandConfig(**_base_kwargs(tmp_path))
    assert cfg.ligand_selection == "resname LIG"


def test_valid_config_uses_all_documented_defaults(tmp_path: Path) -> None:
    """A minimally-specified valid config exposes the documented defaults (Req 2.6, 2.10)."""
    cfg = GrandConfig(**_base_kwargs(tmp_path))
    for field_name, expected in _EXPECTED_DEFAULTS.items():
        if field_name == "ligand_selection":
            # Derived during validation; asserted in a dedicated test.
            continue
        assert getattr(cfg, field_name) == expected, f"{field_name} != {expected!r}"

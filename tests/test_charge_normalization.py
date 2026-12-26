"""Charge-policy boundaries and preservation through Amber assembly."""

import json
from decimal import Decimal
from types import SimpleNamespace

import pytest

from cadd_md.charge_normalization import (
    normalize_generated_mol2,
    validate_generated_amber_charges,
)
from test_openbpmd_ligand_contract import generated_ligand, mol2_fixture


def raw_with_residual(tmp_path, residual, smiles="CCCCO"):
    molecule = generated_ligand(tmp_path / "ligand.sdf", smiles)
    raw = tmp_path / "raw.mol2"
    mol2_fixture(raw, molecule)
    lines = raw.read_text().splitlines(keepends=True)
    tokens = lines[3].split()
    tokens[8] = str(Decimal(tokens[8]) + Decimal(residual))
    lines[3] = " ".join(tokens) + "\n"
    raw.write_text("".join(lines))
    return raw, molecule


@pytest.mark.parametrize(
    "residual,accepted",
    [
        ("0", True),
        ("0.000000009", True),
        ("0.00000001", True),
        ("0.000000011", True),
        ("0.000999999", True),
        ("0.001", True),
        ("0.001000001", True),
        ("0.001499999", True),
        ("0.0015", True),
        ("0.001500001", False),
        ("-0.001500001", False),
    ],
)
def test_per_atom_and_final_boundaries(tmp_path, residual, accepted):
    raw, molecule = raw_with_residual(tmp_path, residual)
    assert molecule.GetNumAtoms() == 15
    output = tmp_path / "final.mol2"
    if not accepted:
        with pytest.raises(ValueError, match="bounds"):
            normalize_generated_mol2(raw, output, molecule, "LIG")
        return
    evidence = normalize_generated_mol2(raw, output, molecule, "LIG")
    status = "unchanged" if abs(Decimal(residual)) <= Decimal("1e-8") else "normalized"
    assert evidence["charge_normalization"]["status"] == status


@pytest.mark.parametrize(
    "residual,accepted",
    [
        ("0.004999999", True),
        ("0.005", True),
        ("0.005000001", False),
        ("-0.005", True),
        ("-0.005000001", False),
    ],
)
def test_total_boundaries(tmp_path, residual, accepted):
    raw, molecule = raw_with_residual(tmp_path, residual, "C" * 20)
    output = tmp_path / "final.mol2"
    if accepted:
        normalize_generated_mol2(raw, output, molecule, "LIG")
    else:
        with pytest.raises(ValueError, match="bounds"):
            normalize_generated_mol2(raw, output, molecule, "LIG")


@pytest.mark.parametrize("bad", ["nan", "inf", "-inf", "missing", "duplicate"])
def test_invalid_atom_records_are_never_corrected(tmp_path, bad):
    raw, molecule = raw_with_residual(tmp_path, "0")
    lines = raw.read_text().splitlines()
    tokens = lines[3].split()
    if bad == "missing":
        tokens.pop()
    elif bad == "duplicate":
        tokens[0] = "2"
    else:
        tokens[8] = bad
    lines[3] = " ".join(tokens)
    raw.write_text("\n".join(lines))
    original = raw.read_bytes()
    output = tmp_path / "final.mol2"
    with pytest.raises(ValueError):
        normalize_generated_mol2(raw, output, molecule, "LIG")
    assert raw.read_bytes() == original
    assert not output.exists()
    assert (
        json.loads(output.with_suffix(".charge_validation.json").read_text())["status"]
        == "rejected"
    )


def test_amber_detects_charge_changes_even_when_the_total_is_preserved(tmp_path):
    raw, molecule = raw_with_residual(tmp_path, "-0.001002")
    evidence = normalize_generated_mol2(raw, tmp_path / "final.mol2", molecule, "LIG")
    atoms = [
        SimpleNamespace(name=name, charge=charge)
        for name, charge in evidence["charges_by_name"].items()
    ]
    validate_generated_amber_charges(list(reversed(atoms)), evidence)
    atoms[0].charge += 0.0001
    atoms[1].charge -= 0.0001
    with pytest.raises(ValueError, match="atom charges"):
        validate_generated_amber_charges(atoms, evidence)
    atoms[0].name = "wrong"
    with pytest.raises(ValueError, match="mapping"):
        validate_generated_amber_charges(atoms, evidence)


@pytest.mark.external
@pytest.mark.parametrize("tool", ["minimize", "openbpmd"])
@pytest.mark.parametrize(
    "smiles", ["CCCCO", "CCCC[NH3+]", "CCCC[S-]", "CCCC(=O)[O-]", "CCC[N+](=O)[O-]"]
)
def test_real_preparation_corrects_residual_and_preserves_amber_charges(
    tmp_path, monkeypatch, tool, smiles
):
    import os
    import sys
    from pathlib import Path
    import parmed
    import cadd_md.amber as amber
    from test_openbpmd_real_preparation import generated_input

    binary_dir = Path(sys.executable).parent
    if not (binary_dir / "tleap").is_file():
        pytest.skip("AmberTools unavailable")
    monkeypatch.setenv(
        "PATH", str(binary_dir) + os.pathsep + os.environ.get("PATH", "")
    )
    monkeypatch.setenv("AMBERHOME", str(binary_dir.parent))
    normalize = amber.normalize_generated_mol2

    def inject_residual(raw, output, molecule, residue_name, **kwargs):
        # Simulate the reported generator output after real AM1-BCC assignment.
        lines = raw.read_text().splitlines(keepends=True)
        section, records = "", []
        for index, line in enumerate(lines):
            if line.startswith("@<TRIPOS>"):
                section = line[9:].strip()
            elif section == "ATOM" and line.strip():
                records.append((index, line.split()))
        target = sum(atom.GetFormalCharge() for atom in molecule.GetAtoms())
        total = sum(Decimal(tokens[8]) for _, tokens in records)
        index, tokens = records[0]
        tokens[8] = str(
            Decimal(tokens[8]) + Decimal(target) - total - Decimal("0.001002")
        )
        lines[index] = " ".join(tokens) + "\n"
        raw.write_text("".join(lines))
        return normalize(raw, output, molecule, residue_name, **kwargs)

    monkeypatch.setattr(amber, "normalize_generated_mol2", inject_residual)
    complex_path, ligand_path, _ = generated_input(
        tmp_path, contacting=True, ligand_smiles=smiles
    )
    prep = tmp_path / "prep"
    if tool == "minimize":
        from cadd_md.minimize.config import MinimizeConfig
        from cadd_md.minimize.preparation import prepare_complex

        prepare_complex(
            MinimizeConfig(complex_pdb_path=complex_path, ligand_path=ligand_path), prep
        )
        topology = prep / "physical.prmtop"
    else:
        from cadd_md.openbpmd.workflow import OpenBPMDConfig, OpenBPMDWorkflow

        config = OpenBPMDConfig(
            complex_pdb_path=complex_path,
            ligand_path=ligand_path,
            lig_resname="LIG",
            run_directory=tmp_path / "run",
            registry_path=tmp_path / "registry.sqlite",
        )
        _, topology = OpenBPMDWorkflow(config)._preprocess_system(
            prep, tmp_path, tmp_path / "stdout", tmp_path / "stderr"
        )
    summary = json.loads((prep / "preparation_summary.json").read_text())
    report = summary["charge_validation"][0]
    assert report["status"] == "normalized"
    assert report["correction"] == pytest.approx(0.001002)
    assert Path(report["report_path"]).is_file()
    parm = parmed.load_file(str(topology))
    ligand = next(r for r in parm.residues if r.name == "LIG")
    assert report["final_sum"] == pytest.approx(report["formal_charge"], abs=1e-8)
    evidence = (
        next(iter(summary["generated_parameters"].values()))
        if tool == "minimize" else summary["ligand_parameters"]
    )
    validate_generated_amber_charges(ligand.atoms, evidence)
    if tool == "openbpmd":
        assert sum(a.charge for a in parm.atoms) == pytest.approx(0, abs=0.001001)


@pytest.mark.parametrize("failure", ["generator", "charge", "graph"])
def test_shared_parameterization_retains_failure_reports(tmp_path, failure):
    from pathlib import Path
    from cadd_md.amber import parameterize_gaff2

    molecule = generated_ligand(tmp_path / "ligand.sdf", "CCCCO")
    commands, reports = [], []

    def run(argv, stage):
        commands.append(stage)
        if failure == "generator":
            raise RuntimeError("generator failed")
        raw = Path(argv[argv.index("-o") + 1])
        mol2_fixture(
            raw,
            molecule,
            charge_delta=0.01 if failure == "charge" else 0.001002,
            broken_bond=failure == "graph",
        )

        if failure == "charge":
            from test_bond_validation import amber_pair

            _, _, ac = amber_pair(tmp_path, "CCCCO")

    with pytest.raises((ValueError, RuntimeError)):
        parameterize_gaff2(
            molecule,
            sdf_path=tmp_path / "authoritative.sdf",
            mol2_path=tmp_path / "final.mol2",
            frcmod_path=tmp_path / "final.frcmod",
            residue_name="LIG",
            run=run,
            ac_path=tmp_path / "ANTECHAMBER_AC.AC",
            charge_reports=reports,
        )
    assert commands == ["antechamber"]
    assert reports[0]["status"] == "rejected"
    if failure == "charge":
        assert "normalization bounds" in reports[0]["reason"]
    assert Path(reports[0]["report_path"]).is_file()
    assert not (tmp_path / "final.mol2").exists()


def test_normalization_never_overwrites_raw_or_existing_output(tmp_path):
    raw, molecule = raw_with_residual(tmp_path, "0.001002")
    original = raw.read_bytes()
    with pytest.raises(ValueError, match="new path"):
        normalize_generated_mol2(raw, raw, molecule, "LIG")
    assert raw.read_bytes() == original
    output = tmp_path / "final.mol2"
    output.write_text("previous output")
    with pytest.raises(ValueError, match="new path"):
        normalize_generated_mol2(raw, output, molecule, "LIG")
    assert output.read_text() == "previous output"


def test_opposing_component_errors_cannot_cancel(tmp_path):
    raw, molecule = raw_with_residual(tmp_path, "0.006")
    for residual in ("0.006", "-0.006"):
        raw, molecule = raw_with_residual(tmp_path, residual)
        with pytest.raises(ValueError, match="bounds"):
            normalize_generated_mol2(raw, tmp_path / "final.mol2", molecule, "LIG")


def test_parameterization_does_not_overwrite_previous_raw_output(tmp_path):
    from cadd_md.amber import parameterize_gaff2

    raw, molecule = raw_with_residual(tmp_path, "0.001002")
    output = tmp_path / "final.mol2"
    existing = output.with_suffix(".raw.mol2")
    existing.write_bytes(raw.read_bytes())
    original = existing.read_bytes()

    def run(argv, stage):
        pytest.fail("Generator must not run over existing evidence")

    with pytest.raises(FileExistsError, match="unused output"):
        parameterize_gaff2(
            molecule,
            sdf_path=tmp_path / "authoritative.sdf",
            mol2_path=output,
            frcmod_path=tmp_path / "final.frcmod",
            residue_name="LIG",
            run=run,
            ac_path=tmp_path / "ANTECHAMBER_AC.AC",
        )
    assert existing.read_bytes() == original


def test_raw_serialization_rounding_bound_is_reported_without_overclaiming(tmp_path):
    molecule = generated_ligand(tmp_path / "ligand.sdf", "CCCCO")
    raw, output = tmp_path / "raw.mol2", tmp_path / "final.mol2"
    mol2_fixture(raw, molecule, charge_delta=0.000001)
    evidence = normalize_generated_mol2(raw, output, molecule, "LIG")
    report = evidence["charge_normalization"]
    assert report["rounding_bound"] == pytest.approx(molecule.GetNumAtoms() * 0.0000005)
    assert report["residual_classification"] == "within_mol2_rounding_bound"
    raw, molecule = raw_with_residual(tmp_path, "0.001002")
    evidence = normalize_generated_mol2(raw, tmp_path / "other.mol2", molecule, "LIG")
    assert (
        evidence["charge_normalization"]["residual_classification"]
        == "bounded_generation_residual"
    )


@pytest.mark.parametrize(
    "smiles,residual,limits",
    [
        ("CC[NH3+]", "-0.002001", ["per_atom"]),
        ("C" * 20, "0.005001", ["total"]),
        ("CCCCO", "0.0066", ["total", "per_atom"]),
    ],
)
def test_report_identifies_rejected_limits(tmp_path, smiles, residual, limits):
    raw, molecule = raw_with_residual(tmp_path, residual, smiles)
    output = tmp_path / "final.mol2"
    with pytest.raises(ValueError, match="bounds"):
        normalize_generated_mol2(raw, output, molecule, "LIG")
    report = json.loads(output.with_suffix(".charge_validation.json").read_text())
    assert report["status"] == "rejected"
    assert report["residual_classification"] == "outside_normalization_bounds"
    assert report["exceeded_limits"] == limits
    assert report["correction"] == pytest.approx(-float(residual))
    assert not output.exists()

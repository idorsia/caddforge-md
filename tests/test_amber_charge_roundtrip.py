"""Generated charge validation must respect the actual Amber topology serializer."""

import math
from decimal import Decimal
from types import SimpleNamespace

import pytest
from cadd_md.charge_normalization import validate_generated_amber_charges
from parmed.amber import AmberFormat


def amber_roundtrip(tmp_path, formal_charge=0, atom_count=49):
    raw = [
        Decimal(((i * 7919 + 505) % 20001) - 10000) / 10000 for i in range(atom_count)
    ]
    offset = (sum(raw) - formal_charge) / atom_count
    charges = [float((q - offset).quantize(Decimal("1e-12"))) for q in raw]
    expected = {f"A{i}": charge for i, charge in enumerate(charges)}
    topology = AmberFormat()
    topology.add_flag("CHARGE", "5E16.8", data=list(charges))
    path = tmp_path / "charges.prmtop"
    topology.write_parm(str(path))
    retained = AmberFormat(str(path)).parm_data["CHARGE"]
    atoms = [
        SimpleNamespace(name=name, charge=q) for name, q in zip(expected, retained)
    ]
    return atoms, {"charges_by_name": expected, "formal_charge": formal_charge}


def test_valid_49_atom_roundtrip_can_exceed_the_mol2_total_tolerance(tmp_path):
    atoms, evidence = amber_roundtrip(tmp_path)
    assert abs(math.fsum(evidence["charges_by_name"].values())) < 1e-8
    assert abs(math.fsum(a.charge for a in atoms)) > 1e-8
    validate_generated_amber_charges(list(reversed(atoms)), evidence)


@pytest.mark.parametrize("formal_charge", [-1, 0, 1])
@pytest.mark.parametrize("atom_count", [49, 103])
def test_neutral_and_charged_components_survive_amber_serialization(
    tmp_path, formal_charge, atom_count
):
    atoms, evidence = amber_roundtrip(tmp_path, formal_charge, atom_count)
    validate_generated_amber_charges(atoms, evidence)


@pytest.mark.parametrize("mutation", ["balanced", "net", "nan", "mapping", "zero_atom"])
def test_rounding_allowance_does_not_hide_charge_or_identity_changes(
    tmp_path, mutation
):
    atoms, evidence = amber_roundtrip(tmp_path)
    if mutation == "balanced":
        atoms[0].charge += 1e-5
        atoms[1].charge -= 1e-5
    elif mutation == "net":
        atoms[0].charge += 1e-5
    elif mutation == "nan":
        atoms[0].charge = float("nan")
    elif mutation == "mapping":
        atoms[0].name = atoms[1].name
    else:
        evidence["charges_by_name"]["zero"] = 0.0
        atoms.append(SimpleNamespace(name="zero", charge=1e-10))
    with pytest.raises(ValueError):
        validate_generated_amber_charges(atoms, evidence)


def test_format_allowance_does_not_loosen_normalization_of_source_charges(tmp_path):
    atoms, evidence = amber_roundtrip(tmp_path)
    evidence["formal_charge"] = 1
    with pytest.raises(ValueError, match="reference charges fail normalization"):
        validate_generated_amber_charges(atoms, evidence)

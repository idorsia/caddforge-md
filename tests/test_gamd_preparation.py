"""Real AmberTools chemistry and prepared-input round trips (external runtime)."""

from pathlib import Path
import json
import os
import shutil
import sys

import numpy as np
import pytest

from cadd_md.gamd import GaMDConfig
from cadd_md.gamd.preparation import prepare_system, validate_system


@pytest.mark.external
@pytest.mark.parametrize("complex_input", [False, True])
def test_real_ff19sb_opc_preparation_and_prepared_roundtrip(tmp_path, monkeypatch, complex_input):
    pytest.importorskip("openmm")
    pytest.importorskip("parmed")
    monkeypatch.setenv(
        "PATH", str(Path(sys.executable).parent) + os.pathsep + os.environ.get("PATH", "")
    )
    if not shutil.which("tleap"):
        pytest.skip("AmberTools is not installed")
    if complex_input:
        from test_openbpmd_real_preparation import generated_input

        protein, ligand, _ = generated_input(tmp_path, contacting=True, ligand_smiles="CCO")
        fields = {"complex_pdb_path": protein, "ligand_path": ligand}
    else:
        from test_protein_chemistry import generated_peptide

        protein = tmp_path / "protein.pdb"
        generated_peptide(protein, "AAA", "ALA")
        fields = {"protein_pdb_path": protein}
    config = GaMDConfig(**fields, production_ns=1, salt_molar=0)
    out = tmp_path / "prepared"
    prepared = prepare_system(config, out, 42)
    assert "CMAPTorsionForce" in prepared.summary["validation"]["forces"]
    assert (
        abs(prepared.summary["validation"]["total_charge_e"])
        < prepared.summary["validation"]["charge_rounding_bound_e"]
    )
    assert prepared.summary["protein_indices"]
    from cadd_md.gamd.connectivity import analysis_topology
    from cadd_md.trajectory_metadata import topology_record

    companion = out / "topology.json"
    companion.write_text(json.dumps(topology_record(prepared.topology)))
    topology = analysis_topology(prepared.topology_path, companion)
    ligand = set(prepared.summary["ligand_indices"])
    assert len(ligand) == (9 if complex_input else 0)
    expected = {
        frozenset((a.index, b.index))
        for a, b in prepared.topology.bonds() if a.index in ligand or b.index in ligand
    }
    assert len(expected) == (8 if complex_input else 0)
    assert expected == {
        frozenset((a.index, b.index))
        for a, b in topology.bonds if a.index in ligand or b.index in ligand
    }
    mapping = json.loads((out / "atom_mapping.json").read_text())
    supplied = [i for i in mapping["input_atom_indices"] if i is not None]
    assert len(supplied) == len(set(supplied))
    from cadd_md.minimize.preparation import CommandRunner

    def reject_reparameterization(*args, **kwargs):
        raise AssertionError("Importing the pilot model must not run AmberTools again")

    monkeypatch.setattr(CommandRunner, "__call__", reject_reparameterization)
    imported = prepare_system(
        config.model_copy(
            update={
                "amber_topology_path": out / "prepared.prmtop",
                "amber_coordinates_path": out / "prepared.inpcrd",
                "amber_mapping_path": out / "atom_mapping.json",
            }
        ),
        tmp_path / "imported",
        42,
    )
    assert imported.summary["model_hash"] == prepared.summary["model_hash"]
    assert imported.system is not prepared.system
    for filename in ("prepared.prmtop", "prepared.inpcrd", "physical_system.xml"):
        assert (tmp_path / "imported" / filename).read_bytes() == (out / filename).read_bytes()
    (out / "prepared.inpcrd").write_text("tampered")
    with pytest.raises(ValueError, match="checksum"):
        prepare_system(config.model_copy(update={"resume": True}), out, 42)

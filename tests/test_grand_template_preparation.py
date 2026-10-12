"""Actual force-field preparation of generated, independently templated ligands."""

from pathlib import Path

import numpy as np
import pytest
from rdkit import Chem
from rdkit.Chem import AllChem

from test_openbpmd_real_preparation import generated_input


@pytest.mark.external
@pytest.mark.parametrize("smiles,charge", [("c1cc[nH+]cc1", 1), ("c1ccoc1", 0)])
@pytest.mark.parametrize("representation", ["2d", "transformed", "missing_pose_h"])
def test_real_grand_preparation_uses_complex_pose(
    tmp_path, representation, smiles, charge
):
    from openmm import unit
    from cadd_md.grand.gcmc_stage import _prepare_complex, _import_gcmc_runtime
    from cadd_md.grand.workflow import GrandConfig
    from cadd_md.structure_contract import read_pdb
    from cadd_md.ligand_chemistry import load_authoritative_ligand
    import json

    complex_file, ligand_file, _ = generated_input(
        tmp_path, contacting=True, ligand_smiles=smiles
    )
    original = read_pdb(complex_file)
    ligand_atoms = [
        a
        for a in original.atoms
        if original.residues[a.identity.residue_index].name == "LIG"
    ]
    template = Chem.SDMolSupplier(str(ligand_file), removeHs=False)[0]
    if representation == "transformed":
        for i, xyz in enumerate(template.GetConformer().GetPositions()):
            template.GetConformer().SetAtomPosition(
                i, xyz @ np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1]]) + [50, -30, 10]
            )
    else:
        template = Chem.RemoveHs(template)
        AllChem.Compute2DCoords(template)
    writer = Chem.SDWriter(str(ligand_file))
    writer.write(template)
    writer.close()
    if representation == "missing_pose_h":
        # Remove only generated ligand H records and incident CONECT endpoints.
        removed = {a.serial for a in ligand_atoms if a.identity.element == "H"}
        lines = []
        for line in complex_file.read_text().splitlines():
            if line.startswith(("ATOM", "HETATM")) and int(line[6:11]) in removed:
                continue
            if line.startswith("CONECT"):
                serials = [
                    int(line[j : j + 5])
                    for j in range(6, len(line), 5)
                    if line[j : j + 5].strip()
                ]
                if serials[0] in removed:
                    continue
                serials = [i for i in serials if i not in removed]
                if len(serials) < 2:
                    continue
                line = "CONECT" + "".join(f"{i:5d}" for i in serials)
            lines.append(line)
        complex_file.write_text("\n".join(lines) + "\n")
    config = GrandConfig(
        complex_pdb_path=complex_file,
        ligand_template_sdf=ligand_file,
        ligand_resname="LIG",
        n_ghost_waters=5,
        sphere_radius_angstrom=5,
        run_directory=tmp_path / "run",
        registry_path=tmp_path / "registry.sqlite",
    )
    output = tmp_path / "output"
    output.mkdir()
    prepared = _prepare_complex(config, output, _import_gcmc_runtime())
    report = json.loads((output / "ligand_binding.json").read_text())
    assert report["status"] == "completed"
    assert report["formal_charge"] == charge
    assert (report["generated_hydrogens"] > 0) == (representation == "missing_pose_h")
    resolved = load_authoritative_ligand(output / "resolved_ligand.sdf")
    source = read_pdb(complex_file)
    for index, target in report["complex_atom_mapping"].items():
        assert np.allclose(
            source.atoms[int(index)].xyz,
            resolved.GetConformer().GetPositions()[target],
            atol=0.002,
            rtol=0,
        )
    actual = [a.index for a in prepared["topology"].atoms() if a.residue.name == "LIG"]
    xyz = np.asarray(prepared["positions"].value_in_unit(unit.angstrom))[actual]
    assert np.allclose(xyz, resolved.GetConformer().GetPositions(), atol=0.002, rtol=0)
    assert len(actual) == len(ligand_atoms)
    assert prepared["system"].getNumParticles() == prepared["topology"].getNumAtoms()


@pytest.mark.external
def test_importer_coordinate_change_is_diagnosed(tmp_path):
    import json
    from cadd_md.grand.gcmc_stage import (
        _prepare_complex,
        _import_gcmc_runtime,
        GcmcPreparationError,
    )
    from cadd_md.grand.workflow import GrandConfig

    complex_file, ligand_file, _ = generated_input(tmp_path, contacting=True)
    config = GrandConfig(
        complex_pdb_path=complex_file,
        ligand_template_sdf=ligand_file,
        ligand_resname="LIG",
        run_directory=tmp_path / "run",
        registry_path=tmp_path / "registry.sqlite",
    )
    runtime = _import_gcmc_runtime()

    class BrokenImporter:
        @staticmethod
        def from_rdkit(molecule, **kwargs):
            changed = Chem.Mol(molecule)
            xyz = changed.GetConformer().GetAtomPosition(0)
            changed.GetConformer().SetAtomPosition(0, (xyz.x + 1, xyz.y, xyz.z))
            from types import SimpleNamespace

            return SimpleNamespace(to_rdkit=lambda: changed)

    runtime["Molecule"] = BrokenImporter
    output = tmp_path / "output"
    output.mkdir()
    with pytest.raises(GcmcPreparationError, match="same-frame"):
        _prepare_complex(config, output, runtime)
    report = json.loads((output / "ligand_binding.json").read_text())
    assert report["status"] == "failed"
    assert report["stage"] == "importer_validation"
    assert (output / "resolved_ligand.sdf").is_file()

"""Real Amber preparation of generated chemistry; no external structural inputs."""

from pathlib import Path

import numpy as np
import pytest

from cadd_md.structure_contract import (
    PdbStructure,
    read_pdb,
    write_pdb_subset,
    write_record,
    sha256_file,
)
from test_protein_chemistry import generated_peptide, generated_disulfide, atom
from test_openbpmd_ligand_contract import generated_ligand, ligand_complex


def generated_input(
    tmp_path: Path,
    state: str = "ASH",
    hydrated: bool = False,
    contacting: bool = False,
    *,
    ligand_smiles: str = "c1cc[nH+]cc1",
):
    from rdkit import Chem
    from cadd_md.fix_structure.repair import fix_structure
    from cadd_md.grand.pocket import PocketManifest, PocketSelection, SphereDefinition

    source = tmp_path / "generated_protein.pdb"
    if state == "CYX":
        generated_disulfide(source)
    else:
        generated_peptide(source, "ADA" if state == "ASH" else "AEA", state)
    protein_file = tmp_path / "protein.pdb"
    fix_structure(
        input_pdb=source,
        output_pdb=protein_file,
        forcefields=["amber14-all.xml", "amber14/tip3p.xml"],
        quiet=True,
    )
    ligand_file = tmp_path / "ligand.sdf"
    ligand = generated_ligand(ligand_file, ligand_smiles)
    conformer = ligand.GetConformer()
    for i, xyz in enumerate(conformer.GetPositions()):
        conformer.SetAtomPosition(i, xyz + [10, 0, 0])
    if contacting:
        if hydrated:
            raise ValueError("Contact fixture starts dry; GRAND supplies its hydration")
        protein_xyz = np.asarray(
            [a.xyz for a in read_pdb(protein_file).atoms if a.identity.element != "H"]
        )
        local_xyz = conformer.GetPositions() - conformer.GetPositions().mean(axis=0)
        heavy = [a.GetIdx() for a in ligand.GetAtoms() if a.GetAtomicNum() != 1]
        for distance in np.arange(15.0, 0.0, -0.05):
            shifted = local_xyz + protein_xyz.mean(axis=0) + [0, 0, distance]
            separation = np.linalg.norm(
                shifted[heavy, None, :] - protein_xyz[None, :, :], axis=2
            ).min()
            if separation <= 3.0:
                assert separation > 2.8
                break
        else:
            raise AssertionError("Could not place generated ligand near protein")
        for i, xyz in enumerate(shifted):
            conformer.SetAtomPosition(i, xyz)
    writer = Chem.SDWriter(str(ligand_file))
    writer.write(ligand)
    writer.close()
    parts = [read_pdb(protein_file), ligand_complex(tmp_path / "ligand.pdb", ligand)]
    if hydrated:
        water_file = tmp_path / "waters.pdb"
        water_file.write_text(
            "".join(
                [
                    atom(1, "O", "HOH", 1, x=10, y=3),
                    atom(2, "H1", "HOH", 1, x=10.957, y=3),
                    atom(3, "H2", "HOH", 1, x=9.76, y=3.927),
                    atom(4, "O", "HOH", 2, x=10, y=-3),
                    atom(5, "H1", "HOH", 2, x=10.957, y=-3),
                    atom(6, "H2", "HOH", 2, x=9.76, y=-2.073),
                    "CONECT    1    2    3\nCONECT    4    5    6\n",
                ]
            )
        )
        parts.append(read_pdb(water_file))
    atoms, residues, bonds, links = [], [], [], []
    chain_offset = 0
    for part in parts:
        part = part.model_copy(deep=True)
        atom_offset, residue_offset = len(atoms), len(residues)
        for residue in part.residues:
            residue.index += residue_offset
            residue.chain_index += chain_offset
        for pdb_atom in part.atoms:
            pdb_atom.identity.index += atom_offset
            pdb_atom.identity.residue_index += residue_offset
            pdb_atom.serial = pdb_atom.identity.index + 1
        for link in part.cross_links:
            link.atom_indices = tuple(i + atom_offset for i in link.atom_indices)
        atoms.extend(part.atoms)
        residues.extend(part.residues)
        bonds.extend(
            (a + atom_offset, b + atom_offset, order) for a, b, order in part.bonds
        )
        links.extend(part.cross_links)
        chain_offset = max(r.chain_index for r in residues) + 1
    combined = PdbStructure(
        atoms=atoms,
        residues=residues,
        bonds=bonds,
        cross_links=links,
        source_sha256="a" * 64,
        raw_atom_count=len(atoms),
        ter_count=0,
    )
    complex_file = tmp_path / "complex.pdb"
    manifest = write_pdb_subset(combined, complex_file, list(range(len(atoms))))
    manifest_path = None
    if hydrated:
        protein_indices = [
            a.identity.index
            for a in atoms
            if residues[a.identity.residue_index].name not in {"LIG", "HOH"}
        ]
        ligand_indices = [
            a.identity.index
            for a in atoms
            if residues[a.identity.residue_index].name == "LIG"
        ]
        water_indices = [r.index for r in residues if r.name == "HOH"]
        selection = PocketSelection(
            sphere=SphereDefinition(
                reference_atom_indices=[
                    i for i in ligand_indices if atoms[i].identity.element != "H"
                ],
                radius_angstrom=5,
            ),
            center_raw_nm=(1, 0, 0),
            source_box_vectors_nm=(np.eye(3) * 4).tolist(),
            protein_atom_indices=protein_indices,
            ligand_atom_indices=ligand_indices,
            selected_atom_indices=list(range(len(atoms))),
            retained_water_residue_indices=water_indices,
            excluded_bulk_water_residue_indices=[],
            ghost_residue_indices=[],
            removed_mobile_ion_residue_indices=[],
            active_total_waters=2,
        )
        manifest.role = "pocket_hydrated"
        manifest.source_frame = 0
        manifest.retained_water_indices = water_indices
        manifest.sphere_center_angstrom = (10, 0, 0)
        manifest.sphere_radius_angstrom = 5
        manifest_path = tmp_path / "pocket.hydration.json"
        write_record(
            manifest_path,
            PocketManifest(
                structure=manifest,
                selection=selection,
                complex_sha256=sha256_file(complex_file),
                source_archive_sha256="b" * 64,
                ligand_resname="LIG",
            ),
        )
    return complex_file, ligand_file, manifest_path


@pytest.mark.external
@pytest.mark.parametrize(
    "state,hydrated", [("ASH", False), ("GLH", True), ("CYX", True)]
)
def test_real_amber_preparation_builds_one_neutral_box_and_preserves_pocket(
    tmp_path, monkeypatch, state, hydrated
):
    import json
    import os
    import sys
    import parmed
    from cadd_md.openbpmd.workflow import OpenBPMDConfig, OpenBPMDWorkflow

    binary_dir = Path(sys.executable).parent
    if not (binary_dir / "tleap").is_file():
        pytest.skip("AmberTools unavailable")
    monkeypatch.setenv(
        "PATH", str(binary_dir) + os.pathsep + os.environ.get("PATH", os.defpath)
    )
    monkeypatch.setenv("AMBERHOME", str(binary_dir.parent))
    complex_file, ligand_file, manifest = generated_input(tmp_path, state, hydrated)
    config = OpenBPMDConfig(
        complex_pdb_path=complex_file,
        ligand_path=ligand_file,
        lig_resname="LIG",
        input_system_kind="pocket_hydrated" if hydrated else "dry",
        structure_manifest_path=manifest,
        ionic_strength_molar=0.15,
        run_directory=tmp_path / "run",
        registry_path=tmp_path / "registry.sqlite",
    )
    prep = tmp_path / "prep"
    restart, topology = OpenBPMDWorkflow(config)._preprocess_system(
        prep, tmp_path, tmp_path / "stdout", tmp_path / "stderr"
    )
    summary = json.loads((prep / "preparation_summary.json").read_text())
    assert summary["status"] == "completed"
    assert summary["solvation_count"] == 1
    assert summary["hydrogen_policy"] == "preserve"
    assert all("--reduce" not in command["argv"] for command in summary["commands"])
    assert (prep / "leap.in").read_text().count("solvatebox") == 1
    assert "savepdb" not in (prep / "leap.in").read_text()
    assert summary["final_amber_validation"]["retained_water_count"] == (
        2 if hydrated else 0
    )
    assert (
        np.linalg.norm(
            summary["initial_amber_validation"]["removed_tleap_translation_angstrom"]
        )
        > 1
    )
    final = parmed.load_file(str(topology), xyz=str(restart))
    assert sum(a.charge for a in final.atoms) == pytest.approx(0, abs=0.001001)
    assert sum(r.name == "LIG" for r in final.residues) == 1
    assert any(r.name == state for r in final.residues)
    assert sum(b.atom1.name == b.atom2.name == "SG" for b in final.bonds) == int(
        state == "CYX"
    )
    assert (
        sum(r.name == "Na+" for r in final.residues)
        == summary["solvent"]["sodium_count"]
    )
    assert (
        sum(r.name == "Cl-" for r in final.residues)
        == summary["solvent"]["chloride_count"]
    )
    if hydrated:
        oxygens = [
            final.coordinates[a.idx]
            for r in final.residues
            if r.name == "WAT"
            for a in r.atoms
            if a.atomic_number == 8
        ]
        assert sum(np.linalg.norm(xyz - [10, 0, 0]) <= 5 for xyz in oxygens) == 2

"""Relocatable resolved chemistry and legacy GRAND archive compatibility."""

import json
import shutil

import numpy as np
import pytest
from rdkit import Chem
from rdkit.Chem import AllChem

from cadd_md.grand.archive import read_periodic_archive, write_periodic_archive
from cadd_md.grand.topology import read_topology, write_topology
from cadd_md.grand.pocket import SphereDefinition
from cadd_md.ligand_pose import resolve_ligand
from cadd_md.structure_contract import sha256_file
from test_openbpmd_ligand_contract import generated_ligand, ligand_complex


def generated_resolved_archive(root):
    import mdtraj as md
    from openmm import app
    from cadd_md.trajectory_common import write_ghost_water_file
    from cadd_md.grand.workflow import GrandConfig

    root.mkdir(parents=True)
    template = root / "input.sdf"
    ligand = generated_ligand(template, "C[C@H](O)F")
    complex_path = root / "input.pdb"
    source = ligand_complex(complex_path, ligand)
    generic = Chem.RemoveHs(ligand)
    AllChem.Compute2DCoords(generic)
    with Chem.SDWriter(str(template)) as writer:
        writer.write(generic)
    resolved, _ = resolve_ligand(template, source, "LIG", root)
    top = app.Topology()
    protein = top.addResidue("ALA", top.addChain("A"))
    protein_atoms = [
        top.addAtom(n, app.Element.getBySymbol(e), protein)
        for n, e in [("N", "N"), ("CA", "C"), ("C", "C")]
    ]
    top.addBond(protein_atoms[0], protein_atoms[1])
    top.addBond(protein_atoms[1], protein_atoms[2])
    residue = top.addResidue("LIG", top.addChain("L"))
    atoms = [
        top.addAtom(
            f"{a.GetSymbol()}{a.GetIdx()+1}",
            app.Element.getBySymbol(a.GetSymbol()),
            residue,
        )
        for a in resolved.GetAtoms()
    ]
    for bond in resolved.GetBonds():
        top.addBond(
            atoms[bond.GetBeginAtomIdx()],
            atoms[bond.GetEndAtomIdx()],
            order=int(bond.GetBondTypeAsDouble()),
        )
    top_path = root / "topology.json"
    record = write_topology(
        top,
        top_path,
        ligand_template_sha256=sha256_file(template),
        ligand_atom_mapping={a.index: i for i, a in enumerate(atoms)},
        resolved_ligand_path=root / "resolved_ligand.sdf",
        ligand_binding_path=root / "ligand_binding.json",
    )
    xyz = np.concatenate(
        (
            [[0.3, 0, 0], [0.4, 0.1, 0], [0.5, 0.1, 0.1]],
            resolved.GetConformer().GetPositions() / 10,
        )
    )
    raw = md.Trajectory(np.stack([xyz, xyz]), record.to_mdtraj(), time=[0, 2])
    raw.unitcell_vectors = np.stack([np.eye(3) * 4] * 2)
    raw.save_dcd(str(root / "raw.dcd"))
    raw.unitcell_vectors = None
    raw.save_dcd(str(root / "view.dcd"))
    write_ghost_water_file(root / "ghosts.txt", [set(), set()])
    persisted = md.load(str(root / "raw.dcd"), top=record.to_mdtraj())
    write_periodic_archive(
        root / "archive.json",
        raw_path=root / "raw.dcd",
        view_path=root / "view.dcd",
        topology_path=top_path,
        ghost_path=root / "ghosts.txt",
        raw_trajectory=persisted,
        sphere=SphereDefinition(
            reference_atom_indices=[a.index for a in atoms if a.element.symbol != "H"],
            radius_angstrom=5,
        ),
        aligned=True,
    )
    return GrandConfig(
        sphere_radius_angstrom=5,
        complex_pdb_path=complex_path,
        ligand_template_sdf=template,
        ligand_resname="LIG",
        run_directory=root / "run",
        registry_path=root / "registry.sqlite",
    )


def test_resolved_archive_reselection_without_original_inputs(tmp_path):
    from cadd_md.grand.selection_stage import run_selection_stage
    from cadd_md.ligand_chemistry import validate_ligand
    from cadd_md.structure_contract import read_pdb

    scratch = tmp_path / "scratch"
    config = generated_resolved_archive(scratch)
    durable = tmp_path / "durable"
    shutil.copytree(scratch, durable)
    shutil.rmtree(scratch)
    (durable / "input.sdf").unlink()
    (durable / "input.pdb").unlink()
    archive = read_periodic_archive(durable / "archive.json")
    assert archive.schema_version == 2
    topology = read_topology(durable / archive.topology)
    assert topology.schema_version == 2
    result = run_selection_stage(
        config,
        topology_path=durable / archive.topology,
        trajectory_path=durable / archive.view_trajectory,
        ghost_water_path=durable / archive.ghost_rows,
        archive_path=durable / "archive.json",
        output_dir=durable / "reselected",
    )
    assert result.ligand_export_error is None
    assert result.representative_ligand.is_file()
    validate_ligand(
        result.representative_ligand,
        asserted_charge=0,
        report_path=durable / "reselected.validation.json",
        complex_structure=read_pdb(result.representative_pocket_complex),
        ligand_resname="LIG",
    )


@pytest.mark.parametrize("filename", ["resolved_ligand.sdf", "ligand_binding.json"])
@pytest.mark.parametrize("damage", ["missing", "changed"])
def test_resolved_archive_rejects_damaged_ligand_artifact(tmp_path, filename, damage):
    generated_resolved_archive(tmp_path / "archive")
    root = tmp_path / "archive"
    if damage == "missing":
        (root / filename).unlink()
    else:
        with (root / filename).open("a") as handle:
            handle.write("\n")
    with pytest.raises((ValueError, FileNotFoundError)):
        read_periodic_archive(root / "archive.json")
    with pytest.raises(ValueError, match="missing or checksum"):
        read_topology(root / "topology.json")


@pytest.mark.parametrize(
    "damage", ["duplicate", "element", "bond", "escaping", "downgrade", "report"]
)
def test_resolved_topology_rejects_inconsistent_contract(tmp_path, damage):
    root = tmp_path / "archive"
    generated_resolved_archive(root)
    path = root / "topology.json"
    data = json.loads(path.read_text())
    mapping = data["ligand_atom_mapping"]
    keys = list(mapping)
    if damage == "duplicate":
        mapping[keys[0]] = mapping[keys[1]]
    elif damage == "element":
        mapping[keys[0]], mapping[keys[2]] = mapping[keys[2]], mapping[keys[0]]
    elif damage == "bond":
        data["bonds"].pop()
    elif damage == "escaping":
        data["resolved_ligand_file"] = "../resolved_ligand.sdf"
    elif damage == "downgrade":
        data["schema_version"] = 1
    elif damage == "report":
        report_path = root / "ligand_binding.json"
        report = json.loads(report_path.read_text())
        report["template_sha256"] = "0" * 64
        report_path.write_text(json.dumps(report))
        data["ligand_binding_sha256"] = sha256_file(report_path)
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError):
        read_topology(path)


def test_legacy_archive_keeps_original_template_mapping(tmp_path):
    from cadd_md.grand.selection_stage import run_selection_stage

    root = tmp_path / "legacy"
    config = generated_resolved_archive(root)
    shutil.copyfile(root / "resolved_ligand.sdf", root / "input.sdf")
    path = root / "topology.json"
    topology = json.loads(path.read_text())
    topology["schema_version"] = 1
    topology["ligand_template_sha256"] = sha256_file(root / "input.sdf")
    for key in (
        "resolved_ligand_file",
        "resolved_ligand_sha256",
        "ligand_binding_file",
        "ligand_binding_sha256",
    ):
        topology.pop(key)
    path.write_text(json.dumps(topology))
    path = root / "archive.json"
    archive = json.loads(path.read_text())
    archive["schema_version"] = 1
    for key in ("resolved_ligand", "ligand_binding"):
        archive.pop(key)
        archive["file_sha256"].pop(key)
    archive["file_sha256"]["topology"] = sha256_file(root / "topology.json")
    path.write_text(json.dumps(archive))
    (root / "resolved_ligand.sdf").unlink()
    (root / "ligand_binding.json").unlink()
    assert read_periodic_archive(path).schema_version == 1
    assert read_topology(root / "topology.json").ligand_atom_mapping == {
        int(k): v for k, v in topology["ligand_atom_mapping"].items()
    }
    result = run_selection_stage(
        config,
        topology_path=root / "topology.json",
        trajectory_path=root / "view.dcd",
        ghost_water_path=root / "ghosts.txt",
        archive_path=path,
        output_dir=root / "reselected",
    )
    assert result.ligand_export_error is None
    assert result.representative_ligand.is_file()


@pytest.mark.parametrize("damage", ["absolute", "escaping", "alias", "downgrade"])
def test_archive_rejects_invalid_resolved_references(tmp_path, damage):
    root = tmp_path / "archive"
    generated_resolved_archive(root)
    path = root / "archive.json"
    data = json.loads(path.read_text())
    if damage == "absolute":
        data["resolved_ligand"] = str(root / "resolved_ligand.sdf")
    elif damage == "escaping":
        data["resolved_ligand"] = "../archive/resolved_ligand.sdf"
    elif damage == "alias":
        shutil.copyfile(root / "resolved_ligand.sdf", root / "alias.sdf")
        data["resolved_ligand"] = "alias.sdf"
    else:
        data["schema_version"] = 1
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError):
        read_periodic_archive(path)

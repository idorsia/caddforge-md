"""Generated periodic water fixtures; no project coordinates are accessed."""

import numpy as np
import pytest

from cadd_md.grand.pocket import (
    SphereDefinition,
    select_pocket,
    pocket_coordinates,
    write_pocket,
)
from cadd_md.grand.topology import TrajectoryTopology
from cadd_md.structure_contract import read_pdb


def generated_system(remote_waters=1):
    from openmm import app

    topology = app.Topology()
    chain = topology.addChain("A")
    protein = topology.addResidue("ALA", chain)
    atoms = [
        topology.addAtom(name, element, protein)
        for name, element in (
            ("N", app.element.nitrogen),
            ("CA", app.element.carbon),
            ("C", app.element.carbon),
        )
    ]
    topology.addBond(atoms[0], atoms[1])
    topology.addBond(atoms[1], atoms[2])
    ligand = topology.addResidue("LIG", topology.addChain("L"))
    topology.addAtom("C1", app.element.carbon, ligand)
    xyz = [[3.7, 0, 0], [3.8, 0.1, 0], [3.9, 0.1, 0.1], [3.95, 0, 0]]
    water_chain = topology.addChain("W")
    # In-pocket across PBC, exactly on boundary, outside, inactive in-pocket.
    centers = [0.05, 0.45, 0.451, 0.1] + [2.0] * remote_waters
    for i, center in enumerate(centers):
        water = topology.addResidue("HOH", water_chain, id=str(i + 1))
        oxygen = topology.addAtom("O", app.element.oxygen, water)
        h1 = topology.addAtom("H1", app.element.hydrogen, water)
        h2 = topology.addAtom("H2", app.element.hydrogen, water)
        topology.addBond(oxygen, h1)
        topology.addBond(oxygen, h2)
        xyz.extend([[center, 0, 0], [center + 0.095, 0, 0], [center, 0.095, 0]])
    ion = topology.addResidue("NA", topology.addChain("I"))
    topology.addAtom("Na", app.element.sodium, ion)
    xyz.append([0.1, 0.1, 0.1])
    return TrajectoryTopology.from_openmm(topology), np.asarray(xyz)


def select(topology, xyz):
    return select_pocket(
        topology,
        xyz,
        np.eye(3) * 4,
        {5},
        SphereDefinition(reference_atom_indices=[3], radius_angstrom=5),
        ligand_resname="LIG",
    )


def test_periodic_sphere_includes_whole_active_waters_and_excludes_mobile_ions(
    tmp_path,
):
    topology, xyz = generated_system()
    selected = select(topology, xyz)
    assert selected.retained_water_residue_indices == [2, 3]
    assert selected.excluded_bulk_water_residue_indices == [4, 6]
    assert selected.active_total_waters == 4
    assert selected.ghost_residue_indices == [5]
    assert selected.removed_mobile_ion_residue_indices == [7]
    output, center = pocket_coordinates(topology, xyz, xyz, selected)
    assert output[4, 0] == pytest.approx(4.05)
    assert np.linalg.norm(output[5] - output[4]) == pytest.approx(0.095)
    path = tmp_path / "pocket.pdb"
    manifest = write_pocket(
        topology,
        output,
        path,
        selected,
        frame_index=7,
        center_view_nm=center,
        ligand_resname="LIG",
    )
    assert len(read_pdb(path).atoms) == 10
    assert manifest.source_frame == 7 and manifest.role == "pocket_hydrated"
    assert manifest.periodic is False and manifest.box_vectors_nm is None
    assert "CRYST1" not in path.read_text()


def test_water_transfer_recovers_rotated_view_and_detects_wrong_frame():
    topology, xyz = generated_system()
    selected = select(topology, xyz)
    rotation = np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1]])
    view = xyz @ rotation + [1, 2, 3]
    output, _ = pocket_coordinates(topology, xyz, view, selected)
    assert np.allclose(output[4], np.array([4.05, 0, 0]) @ rotation + [1, 2, 3])
    view[1, 0] += 0.02
    with pytest.raises(ValueError, match="bonded geometry"):
        pocket_coordinates(topology, xyz, view, selected)


def test_remote_bulk_size_does_not_grow_pocket_even_above_pdb_atom_limit(tmp_path):
    small_top, small_xyz = generated_system()
    large_top, large_xyz = generated_system(34000)
    small, large = select(small_top, small_xyz), select(large_top, large_xyz)
    assert len(large_top.atoms) > 100000
    assert large.selected_atom_indices == small.selected_atom_indices
    output, center = pocket_coordinates(large_top, large_xyz, large_xyz, large)
    path = tmp_path / "large_source_small_pocket.pdb"
    write_pocket(
        large_top,
        output,
        path,
        large,
        frame_index=0,
        center_view_nm=center,
        ligand_resname="LIG",
    )
    assert len(read_pdb(path).atoms) == 10


def test_ghost_and_component_inventory_failures_are_explicit():
    topology, xyz = generated_system()
    sphere = SphereDefinition(reference_atom_indices=[3], radius_angstrom=5)
    with pytest.raises(ValueError, match="Ghost row.*non-water"):
        select_pocket(topology, xyz, np.eye(3) * 4, {0}, sphere, ligand_resname="LIG")
    topology.residues[-1].name = "ZN"
    topology.atoms[-1].element = "Zn"
    with pytest.raises(ValueError, match="Unsupported structural components.*ZN"):
        select(topology, xyz)


def test_empty_pocket_is_successful_and_distinct_from_ghost_failure():
    topology, xyz = generated_system()
    sphere = SphereDefinition(reference_atom_indices=[3], radius_angstrom=0.1)
    result = select_pocket(
        topology, xyz, np.eye(3) * 4, {5}, sphere, ligand_resname="LIG"
    )
    assert result.retained_water_residue_indices == []
    assert len(result.selected_atom_indices) == 4


def test_oversized_pocket_fails_as_a_format_limit(tmp_path):
    from cadd_md.structure_contract import PdbExportCapacityError

    topology, xyz = generated_system(34000)
    xyz[4:-1] = [0.05, 0, 0]
    selected = select(topology, xyz)
    assert len(selected.selected_atom_indices) > 100000
    with pytest.raises(PdbExportCapacityError, match="99,999 serials"):
        write_pocket(
            topology,
            xyz,
            tmp_path / "oversized.pdb",
            selected,
            frame_index=0,
            center_view_nm=np.array(selected.center_raw_nm),
            ligand_resname="LIG",
        )
    assert (tmp_path / "oversized.validation.json").is_file()


def test_water_requires_bonded_molecule():
    topology, xyz = generated_system()
    topology.bonds = topology.bonds[:2]
    with pytest.raises(ValueError, match="O-H connectivity"):
        select(topology, xyz)


def generated_archive(tmp_path, remote_waters=1):
    import mdtraj as md
    from cadd_md.grand.archive import write_periodic_archive
    from cadd_md.structure_contract import write_record
    from cadd_md.trajectory_common import write_ghost_water_file

    topology, xyz = generated_system(remote_waters)
    top_path = tmp_path / "topology.json"
    write_record(top_path, topology)
    raw = md.Trajectory(np.stack([xyz, xyz]), topology.to_mdtraj(), time=[0, 2])
    raw.unitcell_vectors = np.stack([np.eye(3) * 4] * 2)
    raw_path = tmp_path / "raw.dcd"
    raw.save_dcd(str(raw_path))
    view = raw[:]
    view.unitcell_vectors = None
    view_path = tmp_path / "view.dcd"
    view.save_dcd(str(view_path))
    ghosts = tmp_path / "ghosts.txt"
    write_ghost_water_file(ghosts, [{5}, {2, 5}])
    archive_path = tmp_path / "archive.json"
    # Read the actual DCD so cell/time metadata describe the persisted artifact.
    persisted = md.load(str(raw_path), top=topology.to_mdtraj())
    archive = write_periodic_archive(
        archive_path,
        raw_path=raw_path,
        view_path=view_path,
        topology_path=top_path,
        ghost_path=ghosts,
        raw_trajectory=persisted,
        sphere=SphereDefinition(reference_atom_indices=[3], radius_angstrom=5),
        aligned=True,
    )
    return archive_path, archive


def test_archive_roundtrip_and_scratch_relocation_preserve_periodic_evidence(tmp_path):
    import shutil
    import mdtraj as md
    from cadd_md.grand.archive import read_periodic_archive
    from cadd_md.grand.topology import read_topology

    scratch = tmp_path / "scratch"
    scratch.mkdir()
    path, original = generated_archive(scratch)
    durable = tmp_path / "durable"
    shutil.copytree(scratch, durable)
    shutil.rmtree(scratch)
    archive = read_periodic_archive(durable / path.name)
    assert archive == original
    top = read_topology(durable / archive.topology)
    raw = md.load(str(durable / archive.raw_trajectory), top=top.to_mdtraj())
    view = md.load(str(durable / archive.view_trajectory), top=top.to_mdtraj())
    assert np.allclose(raw.unitcell_vectors, archive.box_vectors_nm)
    assert view.unitcell_vectors is None
    assert archive.view_to_raw_frame == [0, 1]
    assert top.residues[-1].name == "NA"
    assert len(top.bonds) == 12
    (durable / archive.ghost_rows).write_text("\n")
    with pytest.raises(ValueError, match="checksum mismatch: ghost_rows"):
        read_periodic_archive(durable / path.name)


def test_archive_rejects_missing_ghost_rows_and_wrong_frame_mapping(tmp_path):
    from cadd_md.grand.archive import read_periodic_archive
    from cadd_md.structure_contract import sha256_file, write_record

    path, archive = generated_archive(tmp_path)
    archive.view_to_raw_frame = [1, 0]
    write_record(path, archive)
    with pytest.raises(ValueError, match="frame correspondence"):
        read_periodic_archive(path)
    archive.view_to_raw_frame = [0, 1]
    ghosts = tmp_path / archive.ghost_rows
    ghosts.write_text("5\n")
    archive.file_sha256["ghost_rows"] = sha256_file(ghosts)
    write_record(path, archive)
    with pytest.raises(ValueError, match="not frame-aligned"):
        read_periodic_archive(path)


@pytest.mark.parametrize("remote_waters", [1, 34000])
def test_selection_uses_selected_raw_frame_ghost_row_and_survives_large_legacy_export(
    tmp_path, monkeypatch, remote_waters
):
    import json
    from types import SimpleNamespace
    from cadd_md.grand.selection_stage import run_selection_stage
    from cadd_md.grand.pocket import PocketManifest

    archive_path, archive = generated_archive(tmp_path, remote_waters)
    monkeypatch.setattr(
        "cadd_md.grand.selection_stage.cluster_representative_by_coordinates",
        lambda **kwargs: SimpleNamespace(representative_sliced_index=1),
    )
    config = SimpleNamespace(
        frame_analysis_interval=1,
        ligand_resname="LIG",
        sphere_radius_angstrom=5,
        representative_complex_filename="legacy.pdb",
        representative_pocket_complex_filename="pocket.pdb",
        representative_protein_filename="protein.pdb",
        ligand_template_sdf=None,
        selection_summary_filename="selection.json",
    )
    result = run_selection_stage(
        config,
        topology_path=tmp_path / archive.topology,
        trajectory_path=tmp_path / archive.view_trajectory,
        ghost_water_path=tmp_path / archive.ghost_rows,
        output_dir=tmp_path / "selection",
        archive_path=archive_path,
    )
    manifest = PocketManifest.model_validate_json(
        result.pocket_manifest_path.read_text()
    )
    assert manifest.structure.source_frame == 1
    assert manifest.selection.ghost_residue_indices == [2, 5]
    assert manifest.selection.retained_water_residue_indices == [3]
    assert len(read_pdb(result.representative_pocket_complex).atoms) == 7
    summary = json.loads(result.summary_path.read_text())
    assert bool(summary["legacy_complex_export_error"]) == (remote_waters > 30000)
    assert (result.representative_complex is None) == (remote_waters > 30000)


@pytest.mark.parametrize("rotated", [False, True])
def test_protein_in_another_periodic_image_is_exported_next_to_ligand(rotated):
    topology, xyz = generated_system()
    expected = xyz.copy()
    xyz[:3] += [0, 4, 0]
    selected = select(topology, xyz)
    rotation = np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1]]) if rotated else np.eye(3)
    view = xyz @ rotation
    exported, _ = pocket_coordinates(topology, xyz, view, selected)
    assert np.allclose(exported[:4], expected[:4] @ rotation)
    assert np.linalg.norm(exported[2] - exported[3]) < 0.2
    assert np.linalg.norm(exported[0] - exported[1]) == pytest.approx(
        np.linalg.norm(xyz[0] - xyz[1])
    )

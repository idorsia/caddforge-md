"""Synthetic periodic systems only; no external scientific data are used."""

from types import SimpleNamespace

import mdtraj as md
import numpy as np
import pytest
from openmm import app

from cadd_md.grand.gcmc_stage import GcmcSamplingError, _postprocess_trajectory
from cadd_md.grand.imaging import BondedImager, box_lengths, representative_rotation
from cadd_md.grand.pocket import SphereDefinition, pocket_coordinates, select_pocket
from cadd_md.grand.topology import TrajectoryTopology
from cadd_md.protein_states import PROTEIN_NAMES


def synthetic_system():
    """A wrapped peptide with Amber variants, caps, and a cross-chain bond."""
    top = app.Topology()
    chain = top.addChain("A")
    xyz, previous, sulfurs = [], None, []
    for i, name in enumerate(["ACE", "ALA", "HID", "HIE", "CYX", "NME"]):
        residue = top.addResidue(name, chain)
        local = []
        for j, atom_name in enumerate(["N", "CA", "C"]):
            atom = top.addAtom(atom_name, app.element.carbon, residue)
            local.append(atom)
            xyz.append([3.7 + i * .16 + j * .05, .3 + (i % 2) * .1, 1 + j * .025])
            if previous is not None:
                top.addBond(previous, atom)
            previous = atom
        if name == "CYX":
            sulfurs.append(local[1])
    residue = top.addResidue("CYX", top.addChain("B"))
    cross = top.addAtom("SG", app.element.sulfur, residue)
    xyz.append([4.44, .4, 1.05])
    top.addBond(sulfurs[0], cross)
    ligand = top.addResidue("LIG", top.addChain("L"))
    ligand_atoms = []
    for i, pos in enumerate([[3.95, .5, 1], [4.08, .5, 1], [4.08, .62, 1.04]]):
        ligand_atoms.append(top.addAtom(f"C{i}", app.element.carbon, ligand))
        xyz.append(pos)
    for a, b in zip(ligand_atoms, ligand_atoms[1:]):
        top.addBond(a, b)
    waters = top.addChain("W")
    for x in [4.1, 3.9]:
        residue = top.addResidue("HOH", waters)
        oxygen = top.addAtom("O", app.element.oxygen, residue)
        h1 = top.addAtom("H1", app.element.hydrogen, residue)
        h2 = top.addAtom("H2", app.element.hydrogen, residue)
        top.addBond(oxygen, h1)
        top.addBond(oxygen, h2)
        xyz.extend([[x, .7, 1], [x + .095, .7, 1], [x, .795, 1]])
    return top, np.asarray(xyz), [a.index for a in ligand_atoms], {residue.index}


def selection(record, raw, refs, ghosts):
    return select_pocket(record, raw, np.eye(3) * 4, ghosts,
                         SphereDefinition(reference_atom_indices=refs, radius_angstrom=8),
                         ligand_resname="LIG")


@pytest.mark.parametrize("variant", ["HID", "HIE", "HIP", "HIN", "ASH", "GLH", "LYN", "CYM", "CYX", "HSD", "HSE", "HSP"])
def test_real_postprocessing_preserves_variant_bonds_ghosts_and_dcd(tmp_path, variant):
    top, whole, refs, ghosts = synthetic_system()
    list(top.residues())[2].name = variant
    rotation = np.array([[.8, -.6, 0], [.6, .8, 0], [0, 0, 1]])
    raw_xyz = np.stack([whole % 4, (whole @ rotation + [.07, -.03, .04]) % 4])
    raw = md.Trajectory(raw_xyz, md.Topology.from_openmm(top), time=[0, 2])
    raw.unitcell_vectors = np.stack([np.eye(3) * 4] * 2)
    source, dest = tmp_path / "raw.dcd", tmp_path / "view.dcd"
    raw.save_dcd(str(source))
    original = source.read_bytes()
    _postprocess_trajectory(raw_trajectory_path=source, ghost_rows=[ghosts, set()],
                            topology=top, ligand_resname="LIG", output_trajectory_path=dest,
                            md=md, grand=SimpleNamespace(), np_module=np)
    assert source.read_bytes() == original
    persisted_raw = md.load(str(source), top=raw.topology)
    view = md.load(str(dest), top=raw.topology)
    assert view.n_frames == 2 and view.n_atoms == raw.n_atoms
    assert view.unitcell_vectors is None
    record = TrajectoryTopology.from_openmm(top)
    for index, row in enumerate([ghosts, set()]):
        picked = selection(record, persisted_raw.xyz[index], refs, row)
        output, _ = pocket_coordinates(record, persisted_raw.xyz[index], view.xyz[index], picked)
        solute = set(picked.protein_atom_indices + picked.ligand_atom_indices)
        for a, b in (bond.atoms for bond in record.bonds):
            if a in solute and b in solute:
                assert np.linalg.norm(output[b] - output[a]) == pytest.approx(
                    np.linalg.norm(whole[b] - whole[a]), abs=2e-6)
        water = list(view.topology.residue(next(iter(ghosts))).atoms)[0].index
        distance = np.linalg.norm(view.xyz[index, water] - view.xyz[index, refs].mean(axis=0))
        assert distance > 20 if row else distance < 1
    assert np.allclose(view.xyz[0, refs], view.xyz[1, refs], atol=2e-6)


def test_periodic_fallback_rebuilds_ligand_and_protein_and_requires_matching_frame():
    top, whole, refs, ghosts = synthetic_system()
    raw = whole % 4
    record = TrajectoryTopology.from_openmm(top)
    picked = selection(record, raw, refs, ghosts)
    output, _ = pocket_coordinates(record, raw, raw, picked, raw_periodic=True)
    assert np.allclose(output[:refs[-1] + 1], whole[:refs[-1] + 1])
    wrong = raw.copy()
    wrong[0, 0] += .01
    with pytest.raises(ValueError, match="fallback does not match"):
        pocket_coordinates(record, raw, wrong, picked, raw_periodic=True)


def test_split_variant_and_changed_frame_remain_errors_with_bond_diagnostics():
    top, whole, refs, ghosts = synthetic_system()
    raw = whole % 4
    record = TrajectoryTopology.from_openmm(top)
    picked = selection(record, raw, refs, ghosts)
    broken = whole.copy()
    broken[6:9] += [0, 4, 0]
    with pytest.raises(ValueError, match=r"raw frame 3.*HID.*maximum residual.*tolerance"):
        pocket_coordinates(record, raw, broken, picked, frame_context="raw frame 3, view frame 3;")
    wrong = whole.copy()
    wrong[0, 0] += .02
    with pytest.raises(ValueError, match="bonded geometry"):
        pocket_coordinates(record, raw, wrong, picked)
    raw[0, 0] = np.nan
    with pytest.raises(ValueError, match="coordinates do not match"):
        pocket_coordinates(record, raw, whole, picked)


def test_imaging_rejects_winding_cycle_and_invalid_cell():
    imager = BondedImager(range(3), [(0, 1), (1, 2), (2, 0)], range(3))
    raw = np.array([[0., 0, 0], [1.4, 0, 0], [2.8, 0, 0]])
    with pytest.raises(ValueError, match="inconsistent periodic images"):
        imager.image(raw, np.ones(3) * 4, np.zeros(3))
    with pytest.raises(ValueError, match="orthogonal"):
        box_lengths(np.array([[4, 1, 0], [0, 4, 0], [0, 0, 4]]))


def test_rotation_requires_independent_bonds_unless_coordinates_are_unchanged():
    raw = np.array([[0., 0, 0], [.1, 0, 0]])
    lengths = np.ones(3) * 4
    labels = ["synthetic:0:C", "synthetic:0:N"]
    assert np.array_equal(
        representative_rotation(raw, raw, lengths, [], labels=labels), np.eye(3)
    )
    with pytest.raises(ValueError, match="No bonded geometry"):
        representative_rotation(raw, raw + 1, lengths, [], labels=labels)
    with pytest.raises(ValueError, match="Insufficient independent geometry"):
        representative_rotation(raw, raw + 1, lengths, [(0, 1)], labels=labels)


@pytest.mark.parametrize("degenerate", [False, True])
def test_postprocessing_requires_independent_ca_geometry(tmp_path, degenerate):
    top, whole, _, ghosts = synthetic_system()
    ca = [a.index for a in top.atoms() if a.name == "CA" and a.residue.name in PROTEIN_NAMES]
    if degenerate:
        whole[ca, 1:] = 1
    else:
        for a in list(top.atoms()):
            if a.index in ca[2:]:
                a.name = "CB"
    raw = md.Trajectory(whole % 4, md.Topology.from_openmm(top))
    raw.unitcell_vectors = np.array([np.eye(3) * 4])
    path = tmp_path / "raw.dcd"
    raw.save_dcd(str(path))
    with pytest.raises(GcmcSamplingError, match="independent|Fewer than three"):
        _postprocess_trajectory(raw_trajectory_path=path, ghost_rows=[ghosts], topology=top,
                                ligand_resname="LIG", output_trajectory_path=tmp_path / "view.dcd",
                                md=md, grand=None, np_module=np)


def test_selection_raw_fallback_exports_whole_ligand_in_pocket_frame(tmp_path, monkeypatch):
    from cadd_md.grand.archive import write_periodic_archive
    from cadd_md.grand.selection_stage import run_selection_stage
    from cadd_md.structure_contract import read_pdb, write_record
    from cadd_md.trajectory_common import write_ghost_water_file

    top, whole, refs, ghosts = synthetic_system()
    record = TrajectoryTopology.from_openmm(top)
    record.ligand_atom_mapping = {index: i for i, index in enumerate(refs)}
    topology_path = tmp_path / "topology.json"
    write_record(topology_path, record)
    raw = md.Trajectory(np.stack([whole % 4, (whole + [.01, .02, 0]) % 4]), record.to_mdtraj())
    raw.unitcell_vectors = np.stack([np.eye(3) * 4] * 2)
    raw_path, view_path = tmp_path / "raw.dcd", tmp_path / "view.dcd"
    raw.save_dcd(str(raw_path))
    raw.save_dcd(str(view_path))
    ghost_path = tmp_path / "ghosts.txt"
    write_ghost_water_file(ghost_path, [ghosts, ghosts])
    archive_path = tmp_path / "archive.json"
    write_periodic_archive(
        archive_path, raw_path=raw_path, view_path=view_path, topology_path=topology_path,
        ghost_path=ghost_path, raw_trajectory=md.load(str(raw_path), top=record.to_mdtraj()),
        sphere=SphereDefinition(reference_atom_indices=refs, radius_angstrom=8), aligned=False,
    )
    monkeypatch.setattr("cadd_md.grand.selection_stage.cluster_representative_by_coordinates",
                        lambda **kwargs: SimpleNamespace(representative_sliced_index=1))
    exported = []
    def export(**kwargs):
        exported.append(kwargs["trajectory"].xyz[kwargs["frame_index"], kwargs["ligand_indices"]].copy())
        kwargs["output_sdf"].write_text("generated exporter placeholder")
    monkeypatch.setattr("cadd_md.grand.selection_stage.write_ligand_sdf_from_template", export)
    config = SimpleNamespace(
        frame_analysis_interval=1, ligand_resname="LIG", sphere_radius_angstrom=8,
        representative_pocket_complex_filename="pocket.pdb", representative_complex_filename="complex.pdb",
        representative_protein_filename="protein.pdb", representative_ligand_filename="ligand.sdf",
        ligand_template_sdf=tmp_path / "synthetic-template.sdf", selection_summary_filename="selection.json",
    )
    result = run_selection_stage(config, topology_path=topology_path, trajectory_path=view_path,
                                 ghost_water_path=ghost_path, output_dir=tmp_path / "selected", archive_path=archive_path)
    assert result.representative_frame_index == 1
    assert np.allclose(exported[0], whole[refs] + [.01, .02, 0], atol=2e-6)
    # PDB exports and the SDF exporter receive the same whole ligand.
    for path in [result.representative_complex, result.representative_pocket_complex]:
        structure = read_pdb(path)
        atoms = [a for a in structure.atoms if structure.residues[a.identity.residue_index].name == "LIG"]
        assert len(atoms) == 3
        assert np.allclose(np.array([a.xyz for a in atoms]) / 10, exported[0], atol=5e-5)

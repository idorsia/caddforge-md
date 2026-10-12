"""Lossless round trips use procedurally generated systems exclusively."""

import json

import numpy as np
import pytest

pytest.importorskip("openmm")

from cadd_md.grand.topology import read_topology, write_topology
from cadd_md.trajectory_common import (
    FrameSelection,
    FrameSlice,
    load_selected_trajectory,
)


def make_topology(waters=34000):
    from openmm import app, unit

    top = app.Topology()
    chain = top.addChain("A")
    first = top.addResidue("CYX", chain, id="2", insertionCode="B")
    second = top.addResidue("CYX", chain, id="412")
    a = top.addAtom("SG", app.element.sulfur, first, id="22")
    b = top.addAtom("SG", app.element.sulfur, second, id="6698", formalCharge=0)
    top.addBond(a, b, type=app.Single, order=1)
    solvent = top.addChain("A")  # Duplicate labels must not change stable identity.
    for i in range(waters):
        res = top.addResidue("HOH", solvent, id=str(i % 9999))
        oxygen = top.addAtom("O", app.element.oxygen, res)
        for name in ("H1", "H2"):
            h = top.addAtom(name, app.element.hydrogen, res)
            top.addBond(oxygen, h)
    top.setPeriodicBoxVectors(np.eye(3) * 12 * unit.nanometer)
    return top


def test_large_topology_preserves_indices_bonds_and_ghost_identity(tmp_path):
    original = make_topology()
    path = tmp_path / "topology.json"
    record = write_topology(original, path)
    loaded = read_topology(path)
    assert len(loaded.atoms) == 102002
    assert len(loaded.residues) == 34002
    assert loaded.model_dump() == record.model_dump()
    restored = loaded.to_openmm()
    assert [(a.name, a.id, a.residue.index) for a in restored.atoms()] == [
        (a.name, a.id, a.residue.index) for a in original.atoms()
    ]
    assert [(a.index, b.index) for a, b in restored.bonds()] == [
        (a.index, b.index) for a, b in original.bonds()
    ]
    assert list(restored.residues())[0].insertionCode == "B"
    mdtop = loaded.to_mdtraj()
    for ghost_index in [2, 10001, 33999, 34001]:
        assert [a.index for a in mdtop.residue(ghost_index).atoms] == [
            a.index for a in list(original.residues())[ghost_index].atoms()
        ]
    assert mdtop.n_bonds == 68001
    assert mdtop.atom(1).formal_charge == 0


def test_topology_object_readback_never_needs_pdb(tmp_path):
    import mdtraj as md

    path = tmp_path / "topology.json"
    record = write_topology(make_topology(2), path)
    coords = np.arange(3 * 8 * 3, dtype=float).reshape((3, 8, 3)) / 100
    trajectory = md.Trajectory(coords, record.to_mdtraj(), time=[0, 1, 2])
    trajectory.unitcell_vectors = np.array([np.eye(3) * 12] * 3)
    dcd = tmp_path / "generated.dcd"
    trajectory.save_dcd(str(dcd))
    selected = load_selected_trajectory(
        read_topology(path).to_mdtraj(),
        dcd,
        FrameSelection(frame_slice=FrameSlice(step=2)),
    )
    assert selected.original_indices == [0, 2]
    np.testing.assert_allclose(selected.trajectory.xyz, coords[[0, 2]], atol=1e-6)
    np.testing.assert_allclose(
        selected.trajectory.unitcell_vectors, [np.eye(3) * 12] * 2
    )


def test_corrupt_companion_fails_instead_of_using_pdb_fallback(tmp_path):
    path = tmp_path / "topology.json"
    write_topology(make_topology(0), path)
    payload = json.loads(path.read_text())
    payload["atoms"][0]["name"] = "HG"
    path.write_text(json.dumps(payload))
    with pytest.raises(ValueError, match="checksum mismatch"):
        read_topology(path)


def test_selection_uses_json_companion_with_real_mdtraj(tmp_path):
    from openmm import app
    import mdtraj as md
    from cadd_md.grand.selection_stage import run_selection_stage
    from cadd_md.grand.workflow import GrandConfig
    from cadd_md.structure_contract import read_pdb
    from cadd_md.trajectory_common import write_ghost_water_file

    top = make_topology(1)
    ligand_chain = top.addChain("L")
    ligand = top.addResidue("LIG", ligand_chain, id="1")
    top.addAtom("C1", app.element.carbon, ligand)
    companion = tmp_path / "topology.json"
    record = write_topology(top, companion)
    coords = np.zeros((2, 6, 3))
    coords[:, 1, 0] = 0.203
    trajectory = md.Trajectory(coords, record.to_mdtraj())
    dcd = tmp_path / "generated.dcd"
    trajectory.save_dcd(str(dcd))
    # Configuration paths are generated placeholders; selection must use JSON.
    source = tmp_path / "unused_input.pdb"
    source.write_text("REMARK deliberately not a topology\n")
    template = tmp_path / "unused_template.sdf"
    template.write_text("unused\n")
    config = GrandConfig(
        complex_pdb_path=source,
        ligand_template_sdf=template,
        ligand_resname="LIG",
        frame_analysis_interval=1,
    )
    # Ligand chemistry is covered in later milestones; this test only exercises topology.
    config.ligand_template_sdf = None
    ghosts = tmp_path / "ghosts.txt"
    write_ghost_water_file(ghosts, [{2}, {2}])
    result = run_selection_stage(
        config,
        topology_path=companion,
        trajectory_path=dcd,
        ghost_water_path=ghosts,
        output_dir=tmp_path / "output",
    )
    assert result.selection_succeeded
    structure = read_pdb(result.representative_complex)
    assert len(structure.atoms) == 3
    assert len(structure.residues) == 3
    assert all(r.name != "HOH" for r in structure.residues)
    assert structure.bonds == [(0, 1, 1)]

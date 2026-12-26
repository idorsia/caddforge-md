"""GaMD must use prepared bonds even when PDB CONECT serials are ambiguous."""

import json

import numpy as np
import pytest

from cadd_md.gamd.analysis import _chunk_coordinates, validate_cv_contract
from cadd_md.gamd.config import AnalysisConfig, CV
from cadd_md.gamd.connectivity import COMPANION, analysis_topology, replica_topology
from cadd_md.trajectory_metadata import topology_record
from caddforge.core.filesystem import file_sha256


def fixture(tmp_path, connected=True):
    app = pytest.importorskip("openmm.app")
    top = app.Topology()
    chain = top.addChain()
    atoms = []
    for names in [("N", "CA", "C"), ("N", "CA")]:
        residue = top.addResidue("ALA", chain)
        for name in names:
            atoms.append(
                top.addAtom(
                    name,
                    app.element.nitrogen if name == "N" else app.element.carbon,
                    residue,
                )
            )
    for i, j in [(0, 1), (1, 2)] + ([(3, 4)] if connected else []):
        top.addBond(atoms[i], atoms[j])
    xyz = np.array([[0, 0, 0], [0.1, 0, 0], [0.1, 0.1, 0], [0.4, 0, 0], [0.5, 0, 0]])
    path = tmp_path / "topology.pdb"
    with path.open("w") as handle:
        from openmm import unit

        app.PDBFile.writeFile(top, xyz * unit.nanometer, handle)
    path.write_text(path.read_text().replace("ATOM      5", "ATOM  A0000"))
    companion = tmp_path / COMPANION
    companion.write_text(json.dumps(topology_record(top)))
    record = dict(
        topology=path.name,
        bonded_topology=COMPANION,
        bonded_topology_sha256=file_sha256(companion),
        ligand_indices=[3, 4],
        timestep_fs=2,
        box_nm=(3 * np.eye(3)).tolist(),
    )
    config = AnalysisConfig(
        cvs=[
            CV(name="distance", kind="distance", selections=["index 0", "resid 1"]),
            CV(name="ligand", kind="rmsd", selections=["resid 1"]),
        ]
    )
    return xyz, record, config, path


def test_extended_pdb_imaging_and_default_fit(tmp_path):
    xyz, record, config, path = fixture(tmp_path)
    with pytest.raises(ValueError, match="Extended"):
        analysis_topology(path)
    topology = replica_topology(tmp_path, record)
    assert [(a.index, b.index) for a, b in topology.bonds] == [(0, 1), (1, 2), (3, 4)]
    assert 4 in topology.select("protein and backbone")
    validate_cv_contract(path, config, topology=topology, ligand_indices=[3, 4])
    frames = np.repeat(xyz[None], 3, axis=0)
    frames[1, 3:, 0] += 3
    frames[2, 4, 1] -= 3
    values, definitions, _ = _chunk_coordinates(
        frames, topology, record, config, np.arange(3), tmp_path, {}
    )
    assert definitions["ligand.alignment"] == [[0, 1, 2]]
    np.testing.assert_allclose(values["distance"], 0.45, atol=1e-6)
    np.testing.assert_allclose(values["ligand"], 0, atol=1e-6)


def test_prepared_disconnect_and_correspondence(tmp_path):
    _, record, config, path = fixture(tmp_path, connected=False)
    topology = replica_topology(tmp_path, record)
    with pytest.raises(ValueError, match="one bonded molecule"):
        validate_cv_contract(path, config, topology=topology)
    path.write_text(path.read_text().replace(" CA ", " CB "))
    with pytest.raises(ValueError, match="correspondence"):
        replica_topology(tmp_path, record)
    (tmp_path / COMPANION).write_text("{}")
    with pytest.raises(ValueError, match="checksum"):
        replica_topology(tmp_path, record)


def test_virtual_particle_correspondence(tmp_path):
    app = pytest.importorskip("openmm.app")
    top = app.Topology()
    residue = top.addResidue("HOH", top.addChain())
    top.addAtom("O", app.element.oxygen, residue)
    top.addAtom("EP", None, residue)
    path = tmp_path / "topology.pdb"
    with path.open("w") as handle:
        app.PDBFile.writeFile(top, np.zeros((2, 3)), handle)
    companion = tmp_path / COMPANION
    companion.write_text(json.dumps(topology_record(top)))
    assert analysis_topology(path, companion).n_atoms == 2

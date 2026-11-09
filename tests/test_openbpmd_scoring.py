"""Procedural systems only: native definitions and periodic representation checks."""

import mdtraj as md
import numpy as np
import pytest
from openmm import app, unit
import openmm as mm

from cadd_md.openbpmd.scoring import (
    aggregate, commit_replica, joint_rmsd, score, selections, validate_start,
    verify_replica,
)


def system():
    top = app.Topology()
    chain = top.addChain()
    xyz = np.array([[-2,-1,-1],[-1,0,0],[0,1,-1],[1,1,0],
                    [-1,-2,1],[0,-1,2],[1,0,1],[2,1,2],
                    [-1,1,2],[0,2,1],[1,3,2],[2,2,3],
                    [3,0,0],[3,1,0],[3,0,1]], dtype=float) / 10
    for r in range(4):
        res = top.addResidue('ALA' if r < 3 else 'MOL', chain)
        for name in (['N','CA','C','O'] if r < 3 else ['CH1','NH1','C3']):
            top.addAtom(name, app.element.carbon, res)
    atoms = list(top.atoms())
    for start, stop in [(0,12),(12,15)]:
        for i in range(start, stop-1):
            top.addBond(atoms[i], atoms[i+1])
    return top, xyz


def trajectory(tmp_path, *, dissociate=False, shift=0, box=None):
    top, ref = system()
    box = np.eye(3)*8 if box is None else box
    frames = []
    for i, a in enumerate(np.linspace(0, np.pi/3, 100)):
        rot = np.array([[np.cos(a),-np.sin(a),0],[np.sin(a),np.cos(a),0],[0,0,1]])
        x = ref @ rot.T + shift
        if dissociate:
            x[12:,2] += i / 99
        frames.append(x)
    frames = np.asarray(frames)
    t = md.Trajectory(frames, md.Topology.from_openmm(top))
    t.unitcell_vectors = np.repeat(box[None],100,axis=0)
    path = tmp_path / 'trj.dcd'; t.save_dcd(str(path))
    indices = list(range(15))
    cv = np.array([joint_rmsd(x[indices], (ref + shift)[indices]) for x in frames])
    np.save(tmp_path / 'COLVAR.npy', np.r_[0.,cv])
    scores, record = score(top,path,'MOL',reference=ref + shift,
                           cv_indices=indices,interval=500,steps=50000)
    return scores, record, frames


@pytest.mark.parametrize('shift', [0., -80., 80.])
@pytest.mark.parametrize('skew', [False, True])
def test_rigid_rotation_and_origin_invariance(tmp_path, shift, skew):
    box = np.array([[8,0,0],[2,8,0],[1,2,8]]) if skew else np.eye(3)*8
    scores, record, _ = trajectory(tmp_path,shift=shift,box=box)
    assert np.max(scores[:,1]) < .002
    assert record['max_cv_error_nm'] < .0002
    assert record['frame_steps'][0] == 1000
    assert record['selections']['ligand_heavy'] == [12,13,14]


def test_real_displacement_is_not_reimaged_back_into_site(tmp_path):
    scores, _, _ = trajectory(tmp_path,dissociate=True)
    assert scores[-1,1] == pytest.approx(10, abs=.001)
    assert scores[-1,2] == 0


def test_split_images_rejected_and_old_rotation_artifact_reproduced():
    top, x = system(); groups = selections(top,'MOL')
    split = x.copy(); split[12:,0] += 8
    with pytest.raises(ValueError,match='different periodic images'):
        validate_start(top,split,np.eye(3)*8,groups)
    rotated = x @ np.array([[.5,-np.sqrt(.75),0],[np.sqrt(.75),.5,0],[0,0,1]]).T
    rotated[12:,0] += 8
    t = md.Trajectory(np.array([split,rotated]),md.Topology.from_openmm(top))
    t.superpose(t,0,atom_indices=groups['backbone'])
    assert np.sqrt(np.mean(np.sum((t.xyz[1,12:]-t.xyz[0,12:])**2,axis=1)))*10 == pytest.approx(80,abs=.001)


def test_cv_mismatch_and_manifest_integrity(tmp_path):
    scores, record, _ = trajectory(tmp_path)
    np.savetxt(tmp_path/'bpm_results.csv',scores,delimiter=',',header='CompScore,PoseScore,ContactScore',comments='')
    commit_replica(tmp_path,record)
    assert verify_replica(tmp_path)['scientific_validation'] == 'verified'
    np.save(tmp_path/'COLVAR.npy',np.ones(101))
    with pytest.raises(ValueError,match='checksum'):
        verify_replica(tmp_path)
    top, ref = system()
    with pytest.raises(ValueError,match='disagree'):
        score(top,tmp_path/'trj.dcd','MOL',reference=ref,cv_indices=list(range(15)),interval=500,steps=50000)


def test_native_aggregation_and_incomplete_replica():
    rows = [np.arange(297).reshape(99,3).astype(float)] * 2
    result = aggregate(rows)
    tail = rows[0][-20:]
    assert result['PoseScore'] == tail[:,1].mean()
    assert result['PoseScoreSD'] == tail[:,1].std()
    with pytest.raises(ValueError,match='mismatched'):
        aggregate([rows[0],rows[0][:-1]])


def test_scores_match_native_mdanalysis_definitions(tmp_path):
    import MDAnalysis as mda
    from MDAnalysis.analysis import contacts, rms

    scores, _, _ = trajectory(tmp_path,dissociate=True)
    top, _ = system()
    u = mda.Universe(top,str(tmp_path/'trj.dcd'))
    ligand, protein = u.atoms[[12,13,14]], u.atoms[list(range(12))]
    contact = contacts.Contacts(u,select=(ligand,protein),
                                refgroup=(ligand,protein),radius=3.5).run()
    q = contact.results.timeseries[:,1]
    baseline = q[1:10].mean()
    expected = np.minimum(q[1:]/baseline if baseline else q[1:],1)
    assert np.allclose(scores[:,2],expected,atol=1e-8)
    fit = rms.RMSD(u,select='backbone',groupselections=['resname MOL'],ref_frame=0).run()
    assert np.allclose(scores[:,1],fit.results.rmsd[1:,-1],atol=2e-5)


def test_actual_openmm_joint_cv_and_bias_forces():
    top, reference = system()
    s = mm.System()
    for _ in reference: s.addParticle(12)
    s.setDefaultPeriodicBoxVectors(mm.Vec3(8,0,0),mm.Vec3(0,8,0),mm.Vec3(0,0,8))
    bond = mm.CustomCentroidBondForce(2,'0*distance(g1,g2)')
    bond.addGroup(list(range(12)));bond.addGroup([12,13,14]);bond.addBond([0,1])
    bond.setUsesPeriodicBoundaryConditions(True);s.addForce(bond)
    cv = mm.CustomCVForce('2*r*r');cv.addCollectiveVariable('r',mm.RMSDForce(reference));s.addForce(cv)
    c = mm.Context(s,mm.VerletIntegrator(.001),mm.Platform.getPlatformByName('Reference'))
    moved = reference.copy();moved[12:,2] += .1;c.setPositions(moved)
    assert cv.getCollectiveVariableValues(c)[0] == pytest.approx(joint_rmsd(moved,reference),abs=1e-8)
    force = c.getState(getForces=True).getForces(asNumpy=True).value_in_unit(unit.kilojoule_per_mole/unit.nanometer)[12,2]
    energies=[]
    for delta in [-1e-5,1e-5]:
        x=moved.copy();x[12,2]+=delta;c.setPositions(x)
        energies.append(c.getState(getEnergy=True).getPotentialEnergy().value_in_unit(unit.kilojoule_per_mole))
    assert force == pytest.approx(-(energies[1]-energies[0])/2e-5,rel=1e-5,abs=1e-6)


def test_bad_start_geometry_and_connectivity():
    top, x = system();g=selections(top,'MOL')
    for box in [np.zeros((3,3)), np.diag([-8,8,8])]:
        with pytest.raises(ValueError,match='Invalid'):
            validate_start(top,x,box,g)
    x[1,0]+=8
    with pytest.raises(ValueError,match='split bonded'):
        validate_start(top,x,np.eye(3)*8,g)


def test_native_equilibration_keeps_components_together(tmp_path, monkeypatch):
    """Exercise the native export with OpenMM Reference, without an external engine."""
    from cadd_md.openbpmd.vendor import openbpmd as native
    from cadd_md.openbpmd.runtime_coordinates import write_coordinates, read_coordinates

    top, xyz = system()
    xyz -= [.2, 0, 0]  # protein and ligand centres lie on opposite sides of x=0
    box = np.eye(3)*8
    top.setPeriodicBoxVectors(tuple(mm.Vec3(*r) for r in box) * unit.nanometer)
    initial = tmp_path/'initial.npz'
    write_coordinates(initial,top,xyz*unit.nanometer,box*unit.nanometer)

    class Parameters:
        topology = top
        def createSystem(self, **kwargs):
            s = mm.System()
            for _ in xyz: s.addParticle(12)
            s.setDefaultPeriodicBoxVectors(*[mm.Vec3(*r) for r in box])
            nb = mm.NonbondedForce(); nb.setNonbondedMethod(nb.CutoffPeriodic)
            for _ in xyz: nb.addParticle(0,.1,0)
            s.addForce(nb)
            bonds = mm.HarmonicBondForce()
            for a,b in top.bonds(): bonds.addBond(a.index,b.index,.1,0)
            s.addForce(bonds)
            return s

    real_simulation = app.Simulation
    from types import SimpleNamespace
    monkeypatch.setattr(native, 'Platform', SimpleNamespace(
        getPlatformByName=lambda name: mm.Platform.getPlatformByName('Reference')))
    # Test adapter only: native production platform and precision stay unchanged.
    monkeypatch.setattr(native,'Simulation',lambda topology, system, integrator, platform, properties:
        real_simulation(topology,system,integrator,mm.Platform.getPlatformByName('Reference')))
    monkeypatch.setattr(native,'EQUILIBRATION_STEPS',0)
    native.equilibrate(str(initial),Parameters(),str(tmp_path),'eq.npz')
    observed,_=read_coordinates(tmp_path/'eq.npz',top)
    assert np.allclose(observed.value_in_unit(unit.nanometer),xyz,atol=1e-10)
    monkeypatch.setattr(native,'PRODUCTION_STEPS',2000)
    monkeypatch.setattr(native,'TRAJECTORY_INTERVAL',20)
    (tmp_path/'rep_0').mkdir()
    indices = native.produce(str(tmp_path),0,'MOL',str(tmp_path/'eq.npz'),
                             Parameters(),'unused.prm7','unused.rst7',.05,1.)
    scores, record = score(top,tmp_path/'rep_0/trj.dcd','MOL',reference=xyz,
                           cv_indices=indices,interval=20,steps=2000)
    assert scores.shape == (99,3)
    assert record['cv_checked_steps'] == [500,1000,1500,2000]
    assert record['max_cv_error_nm'] < 2e-4


def test_legacy_outputs_are_rejected_without_overwriting(tmp_path):
    from types import SimpleNamespace
    from cadd_md.openbpmd.vendor import openbpmd as native
    parameters=tmp_path/'parameters';parameters.write_text('generated parameters')
    coordinates=tmp_path/'coordinates';coordinates.write_text('generated coordinates')
    output=tmp_path/'output';output.mkdir()
    sentinel=output/'bpm_results.csv';sentinel.write_text('legacy evidence')
    args=SimpleNamespace(parameters=str(parameters),structure=str(coordinates),
        output=str(output),lig_resname='MOL',nreps=1,hill_height=.05,deposit_interval_ps=1.)
    with pytest.raises(ValueError,match='start a new run'):
        native.main(args)
    assert sentinel.read_text() == 'legacy evidence'
    assert not (output/'runtime_summary.json').exists()

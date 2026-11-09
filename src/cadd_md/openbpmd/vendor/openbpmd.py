#!/usr/bin/env python
# CADDForge adaptation; upstream authorship is retained below.
# Modifications: vendor/NOTICE. Copyright (c) 2022 dlukauskis.
# MIT terms: packaged THIRD_PARTY_LICENSES/OpenBPMD-MIT.txt.
descriptn = \
    """
    OpenBPMD - an open source implementation of Binding Pose Metadynamics
    (BPMD) with OpenMM. Replicates the protocol as described by
    Clark et al. 2016 (DOI: 10.1021/acs.jctc.6b00201).

    Runs ten 10 ns metadynamics simulations that biases the RMSD of the ligand.

    The stability of the ligand is calculated using the ligand RMSD (PoseScore)
    and the persistence of the original noncovalent interactions between the
    protein and the ligand (ContactScore). Stable poses have a low RMSD and
    a high fraction of the native contacts preserved until the end of the
    simulation.

    A composite score is calculated using the following formula:
    CompScore = PoseScore - 5 * ContactScore
    """

# OpenMM
from simtk.openmm import *
from simtk.openmm.app import *
from simtk.unit import *
try:
    from simtk.openmm.app.metadynamics import *
except:
    from openmm.app.metadynamics import *

# The rest
import json
import argparse
import numpy as np
import MDAnalysis as mda
from MDAnalysis.analysis import rms, contacts
import mdtraj as md
import pandas as pd
import parmed as pmd
import glob
import os
from pathlib import Path
from cadd_md.openbpmd.scoring import (POLICY, selections, validate_start, score,
    commit_replica, verify_replica, aggregate)
from cadd_md.provenance import software_provenance
from cadd_md.structure_contract import write_record, sha256_file

from cadd_md.openbpmd.runtime_coordinates import (
    write_coordinates, read_coordinates, coordinate_universe,
)

# Protocol defaults. Generated integration tests shorten these without changing
# the public production configuration or the bias/force-field parameters.
EQUILIBRATION_STEPS = 250000
PRODUCTION_STEPS = 2500000
TRAJECTORY_INTERVAL = 25000
MINIMIZATION_MAX_ITERATIONS = 0

__author__ = "Dominykas Lukauskis"
__version__ = "1.0.0"
__email__ = "dominykas.lukauskis.19@ucl.ac.uk"


def _run_protocol(args):
    """Main entry point of the app. Takes in argparse.Namespace object as
    a function argument. Carries out a sequence of steps required to obtain a
    stability score for a given ligand pose in the provided structure file.

    1. Load the structure and parameter files.
    2. If absent, create an output folder.
    3. Minimization up to ener. tolerance of 10 kJ/mol.
    4. 500 ps equilibration in NVT ensemble with position
       restraints on solute heavy atoms with the force 
       constant of 5 kcal/mol/A^2
    5. Run NREPs (default=10) of binding pose metadynamics simulations,
       writing trajectory files and a time-resolved BPM scores for each
       repeat.
    6. Collect results from the OpenBPMD simulations and
       write a final score for a given protein-ligand
       structure.

    Parameters
    ----------
    args.structure : str, default='solvated.rst7'
        Name of the structure file, either Amber or Gromacs format.
    args.parameters : str, default='solvated.prm7'
        Name of the parameter or topology file, either Amber or Gromacs
        format.
    args.output : str, default='.'
        Path to and the name of the output directory.
    args.lig_resname : str, default='LIG'
        Residue name of the ligand in the structure/parameter file.
    args.nreps : int, default=10
        Number of repeat OpenBPMD simulations to run in series.
    args.hill_height : float, default=0.05
        Size of the metadynamical hill, in kcal/mol.
    args.deposit_interval_ps : float, default=1.0
        Bias deposit interval in ps.
    """
    from cadd_md.openbpmd.progress import OpenBPMDTelemetry
    telemetry = OpenBPMDTelemetry()
    if args.structure.endswith('.gro'):
        coords = GromacsGroFile(args.structure)
        box_vectors = coords.getPeriodicBoxVectors()
        parm = GromacsTopFile(args.parameters, periodicBoxVectors=box_vectors)
    else:
        coords = AmberInpcrdFile(args.structure)
        parm = AmberPrmtopFile(args.parameters)

    if not os.path.isdir(f'{args.output}'):
        os.mkdir(f'{args.output}')

    # Minimize
    min_file_name = 'minimized_system.npz'
    if not os.path.isfile(os.path.join(args.output,min_file_name)):
        print("Minimizing...")
        telemetry.stage("minimization")
        #min_pos = minimize(parm, coords.positions, args.output)
        minimize(parm, coords.positions, args.output, min_file_name)
    min_pdb = os.path.join(args.output,min_file_name)

    # Equilibrate
    eq_file_name = 'equil_system.npz'
    if not os.path.isfile(os.path.join(args.output,eq_file_name)):
        print("Equilibrating...")
        telemetry.stage("equilibration")
        equilibrate(min_pdb, parm, args.output, eq_file_name)
    eq_pdb = os.path.join(args.output,eq_file_name)
    # Run NREPS number of production simulations
    for idx in range(0, args.nreps):
        rep_dir = os.path.join(args.output,f'rep_{idx}')
        if not os.path.isdir(rep_dir):
            os.mkdir(rep_dir)

        if os.path.isfile(os.path.join(rep_dir, 'scoring_manifest.json')):
            verify_replica(Path(rep_dir))
            continue
        cv_indices = produce(args.output, idx, args.lig_resname, eq_pdb, parm,
            args.parameters, args.structure, args.hill_height,
            args.deposit_interval_ps, _telemetry=telemetry)
        reference, _ = read_coordinates(eq_pdb, parm.topology)
        Scores, scoring_record = score(parm.topology, Path(rep_dir) / 'trj.dcd',
            args.lig_resname, reference=np.asarray(reference.value_in_unit(nanometer)),
            cv_indices=cv_indices, interval=TRAJECTORY_INTERVAL, steps=PRODUCTION_STEPS)
        scoring_record['reference_sha256'] = sha256_file(Path(eq_pdb))
        # Save a DataFrame to CSV
        df = pd.DataFrame(Scores, columns=['CompScore', 'PoseScore',
                                           'ContactScore'])
        df.to_csv(os.path.join(rep_dir,'bpm_results.csv'), index=False)
        commit_replica(Path(rep_dir), scoring_record)
                
    telemetry.stage("analysis")
    collect_results(args.output, args.output, args.nreps)

    return None
    

def main(args):
    """Record the executed protocol and retain failure evidence with its outputs."""
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    fingerprint = {
        'policy': POLICY, 'parameters': sha256_file(Path(args.parameters)),
        'coordinates': sha256_file(Path(args.structure)), 'ligand': args.lig_resname,
        'nreps': args.nreps, 'hill_height': args.hill_height,
        'deposit_interval_ps': args.deposit_interval_ps,
        'counts': [EQUILIBRATION_STEPS, PRODUCTION_STEPS, TRAJECTORY_INTERVAL],
        'sources': {name: sha256_file(Path(name)) for name in
                    (__file__, str(Path(__file__).parents[1] / 'scoring.py'),
                     str(Path(__file__).parents[1] / 'runtime_coordinates.py'))},
    }
    if any(output.iterdir()):
        previous_path = output / 'runtime_summary.json'
        previous = json.loads(previous_path.read_text()) if previous_path.exists() else {}
        if previous.get('status') != 'completed' or previous.get('fingerprint') != fingerprint:
            raise ValueError('Existing OpenBPMD outputs are partial or incompatible; start a new run')
        for name, checksum in previous['output_sha256'].items():
            if sha256_file(output / name) != checksum:
                raise ValueError('OpenBPMD runtime reference checksum mismatch')
        for idx in range(args.nreps):
            verify_replica(output / f'rep_{idx}')
    summary = {
        'fingerprint': fingerprint,
        'policy': POLICY,
        'scientific_validation': 'pending',
        "schema_version": 1,
        "scientific_preparation_policy_version": 1,
        "status": "running",
        "coordinate_format": "topology-bound npz, nanometer",
        "equilibration_steps": EQUILIBRATION_STEPS,
        "production_steps": PRODUCTION_STEPS,
        "trajectory_interval_steps": TRAJECTORY_INTERVAL,
        "software": software_provenance([Path(__file__), Path(__file__).parents[1] / "runtime_coordinates.py", Path(__file__).parents[1] / "scoring.py"]),
    }
    try:
        summary["input_sha256"] = {
            "parameters": sha256_file(Path(args.parameters)),
            "coordinates": sha256_file(Path(args.structure)),
        }
        _run_protocol(args)
        summary["output_sha256"] = {
            name: sha256_file(output / name)
            for name in ("minimized_system.npz", "equil_system.npz")
        }
        summary["status"] = "completed"
        summary["scientific_validation"] = "verified"
    except Exception as error:
        summary.update(status="failed", scientific_validation="failed", error=f"{type(error).__name__}: {error}")
        raise
    finally:
        write_record(output / "runtime_summary.json", summary)


def _committed_scores(trajectory_file):
    """Read only checksum-bound scores; arbitrary trajectory rescoring is unsupported."""
    directory = Path(trajectory_file).parent
    verify_replica(directory)
    return pd.read_csv(directory / 'bpm_results.csv')


def get_contact_score(structure_file, trajectory_file, lig_resname):
    """Return committed native ContactScore."""
    return _committed_scores(trajectory_file)['ContactScore'].to_numpy()


def get_pose_score(structure_file, trajectory_file, lig_resname):
    """Return committed PoseScore."""
    return _committed_scores(trajectory_file)['PoseScore'].to_numpy()


def minimize(parm, input_positions, out_dir, min_file_name):
    """An energy minimization function down with an energy tolerance
    of 10 kJ/mol.

    Parameters
    ----------
    parm : Parmed or OpenMM parameter file object
        Used to create the OpenMM System object.
    input_positions : OpenMM Quantity
        3D coordinates of the equilibrated system.
    out_dir : str
        Directory to write the outputs.
    min_file_name : str
        Name of the minimized coordinate archive to write.
    """
    system = parm.createSystem(
        nonbondedMethod=PME,
        nonbondedCutoff=1*nanometers,
        constraints=HBonds,
    )

    # Define platform properties
    platform = Platform.getPlatformByName('CUDA')
    properties = {'CudaPrecision': 'mixed'}

    # Set up the simulation parameters
    # Langevin integrator at 300 K w/ 1 ps^-1 friction coefficient
    # and a 2-fs timestep
    # NOTE - no dynamics performed, but required for setting up
    # the OpenMM system.
    integrator = LangevinIntegrator(300*kelvin, 1/picosecond,
                                    0.002*picoseconds)
    simulation = Simulation(parm.topology, system, integrator, platform,
                            properties)
    simulation.context.setPositions(input_positions)

    # Minimize the system - no predefined number of steps
    simulation.minimizeEnergy(maxIterations=MINIMIZATION_MAX_ITERATIONS)

    # Persist positions and their matching box without a PDB identifier limit.
    state = simulation.context.getState(getPositions=True)
    out_file = os.path.join(out_dir, min_file_name)
    write_coordinates(out_file, parm.topology, state.getPositions(),
                      state.getPeriodicBoxVectors(asNumpy=True))

    return None


def equilibrate(min_pdb, parm, out_dir, eq_file_name):
    """A function that does a 500 ps NVT equilibration with position
    restraints, with a 5 kcal/mol/A**2 harmonic constant on solute heavy
    atoms, using a 2 fs timestep.

    Parameters
    ----------
    min_pdb : str
        Name of the minimized coordinate archive.
    parm : Parmed or OpenMM parameter file object
        Used to create the OpenMM System object.
    out_dir : str
        Directory to write the outputs to.
    eq_file_name : str
        Name of the equilibrated coordinate archive to write.
    """
    # Get the solute heavy atom indices to use
    # for defining position restraints during equilibration
    universe = coordinate_universe(min_pdb, parm.topology)
    solute_heavy_atom_idx = universe.select_atoms('not resname WAT and\
                                                   not resname SOL and\
                                                   not resname HOH and\
                                                   not resname CL and \
                                                   not resname NA and \
                                                   not resname Na+ and \
                                                   not resname Cl- and \
                                                   not name H*').indices
    # Necessary conversion to int from numpy.int64,
    # b/c it breaks OpenMM C++ function
    solute_heavy_atom_idx = [int(idx) for idx in solute_heavy_atom_idx]

    # Add the restraints.
    # We add a dummy atoms with no mass, which are therefore unaffected by
    # any kind of scaling done by barostat (if used). And the atoms are
    # harmonically restrained to the dummy atom. We have to redefine the
    # system, b/c we're adding new particles and this would clash with
    # modeller.topology.
    system = parm.createSystem(
        nonbondedMethod=PME,
        nonbondedCutoff=1*nanometers,
        constraints=HBonds,
    )
    # Add the harmonic restraints on the positions
    # of specified atoms
    restraint = HarmonicBondForce()
    restraint.setUsesPeriodicBoundaryConditions(True)
    system.addForce(restraint)
    nonbonded = [force for force in system.getForces()
                 if isinstance(force, NonbondedForce)][0]
    dummyIndex = []
    input_positions, box_vectors = read_coordinates(min_pdb, parm.topology)
    positions = input_positions
    # Go through the indices of all atoms that will be restrained
    for i in solute_heavy_atom_idx:
        j = system.addParticle(0)
        # ... and add a dummy/ghost atom next to it
        nonbonded.addParticle(0, 1, 0)
        # ... that won't interact with the restrained atom 
        nonbonded.addException(i, j, 0, 1, 0)
        # ... but will be have a harmonic restraint ('bond')
        # between the two atoms
        restraint.addBond(i, j, 0*nanometers,
                          5*kilocalories_per_mole/angstrom**2)
        dummyIndex.append(j)
        input_positions.append(positions[i])

    integrator = LangevinIntegrator(300*kelvin, 1/picosecond,
                                    0.002*picoseconds)
    platform = Platform.getPlatformByName('CUDA')
    properties = {'CudaPrecision': 'mixed'}
    sim = Simulation(parm.topology, system, integrator,
                     platform, properties)
    sim.context.setPositions(input_positions)
    sim.context.setPeriodicBoxVectors(*box_vectors)
    integrator.step(EQUILIBRATION_STEPS)  # run 500 ps of equilibration
    all_positions = sim.context.getState(
        getPositions=True, enforcePeriodicBox=False).getPositions()
    # we don't want to write the dummy atoms, so we only
    # write the positions of atoms up to the first dummy atom index
    relevant_positions = all_positions[:parm.topology.getNumAtoms()]
    out_file = os.path.join(out_dir, eq_file_name)
    write_coordinates(out_file, parm.topology, relevant_positions,
                      sim.context.getState().getPeriodicBoxVectors(asNumpy=True))

    return None


def produce(out_dir, idx, lig_resname, eq_pdb, parm, parm_file,
            coords_file, set_hill_height, deposit_interval_ps, *, _telemetry=None):
    """An OpenBPMD production simulation function. Ligand RMSD is biased with
    metadynamics. The integrator uses a 4 fs time step and
    runs for 10 ns, writing a frame every 100 ps.

    Writes a 'trj.dcd', 'COLVAR.npy', 'bias_*.npy' and 'sim_log.csv' files
    during the metadynamics simulation in the '{out_dir}/rep_{idx}' directory.
    After the simulation is done, it analyses the trajectories and writes a
    'bpm_results.csv' file with time-resolved PoseScore and ContactScore.

    Parameters
    ----------
    out_dir : str
        Directory where your equilibration PDBs and 'rep_*' dirs are at.
    idx : int
        Current replica index.
    lig_resname : str
        Residue name of the ligand.
    eq_pdb : str
        Name of the coordinate archive for the equilibrated system.
    parm : Parmed or OpenMM parameter file object
        Used to create the OpenMM System object.
    parm_file : str
        The name of the parameter or topology file of the system.
    coords_file : str
        The name of the coordinate file of the system.
    set_hill_height : float
        Metadynamic hill height, in kcal/mol.
    deposit_interval_ps: float
        The bias deposit interval in ps.

    """
    # First, assign the replica directory to which we'll write the files
    write_dir = os.path.join(out_dir,f'rep_{idx}')
    # Get the anchor atoms by ...
    universe = coordinate_universe(eq_pdb, parm.topology)
    # ... finding the protein's COM ...
    groups = selections(parm.topology, lig_resname)
    input_positions, box_vectors = read_coordinates(eq_pdb, parm.topology)
    xyz = np.asarray(input_positions.value_in_unit(nanometer))
    box = np.asarray(box_vectors.value_in_unit(nanometer))
    validate_start(parm.topology, xyz, box, groups)
    prot_com = universe.atoms[groups['protein']].center_of_mass() / 10
    anchor_atom_idx = [i for i in groups['backbone']
                       if np.linalg.norm(xyz[i] - prot_com) <= 1.0]
    if len(anchor_atom_idx) < 3 or np.linalg.matrix_rank(
            xyz[anchor_atom_idx] - xyz[anchor_atom_idx].mean(0), tol=1e-6) < 2:
        raise ValueError('CV anchors require independent backbone geometry within 10 angstrom of protein COM')
    lig_ha_idx = groups['ligand_heavy']

    # Set up the system to run metadynamics
    system = parm.createSystem(
        nonbondedMethod=PME,
        nonbondedCutoff=1*nanometers,
        constraints=HBonds,
        hydrogenMass=4*amu
    )
    # get the atom positions for the system from the equilibrated
    # system
    input_positions, box_vectors = read_coordinates(eq_pdb, parm.topology)

    # Add an 'empty' flat-bottom restraint to fix the issue with PBC.
    # Without one, RMSDForce object fails to account for PBC.
    k = 0*kilojoules_per_mole  # NOTE - 0 kJ/mol constant
    upper_wall = 10.00*nanometer
    fb_eq = '(k/2)*max(distance(g1,g2) - upper_wall, 0)^2'
    upper_wall_rest = CustomCentroidBondForce(2, fb_eq)
    upper_wall_rest.addGroup(lig_ha_idx)
    upper_wall_rest.addGroup(anchor_atom_idx)
    upper_wall_rest.addBond([0, 1])
    upper_wall_rest.addGlobalParameter('k', k)
    upper_wall_rest.addGlobalParameter('upper_wall', upper_wall)
    upper_wall_rest.setUsesPeriodicBoundaryConditions(True)
    system.addForce(upper_wall_rest)

    alignment_indices = lig_ha_idx + anchor_atom_idx

    rmsd = RMSDForce(input_positions, alignment_indices)
    # Set up the typical metadynamics parameters
    grid_min, grid_max = 0.0, 1.0  # nm
    hill_height = set_hill_height*kilocalories_per_mole
    hill_width = 0.002  # nm, also known as sigma

    grid_width = hill_width / 5
    # 'grid' here refers to the number of grid points
    grid = int(abs(grid_min - grid_max) / grid_width)

    rmsd_cv = BiasVariable(rmsd, grid_min, grid_max, hill_width,
                           False, gridWidth=grid)

    # define the metadynamics object
    # deposit bias based on specified interval, BF = 4, write bias every ns
    bias_factor = 4.0
    timestep_fs = 4.0
    save_frequency = 250000
    if deposit_interval_ps <= 0:
        raise ValueError('deposit_interval_ps must be greater than 0')
    raw_deposit_steps = deposit_interval_ps * 1000.0 / timestep_fs
    deposit_steps = int(round(raw_deposit_steps))
    if abs(raw_deposit_steps - deposit_steps) > 1e-9:
        raise ValueError('deposit_interval_ps must be an integer number of integration steps')
    if deposit_steps < 1:
        raise ValueError('deposit_interval_ps is shorter than one integration step')
    if save_frequency % deposit_steps != 0:
        raise ValueError('deposit_interval_ps must produce a saveFrequency multiple')
    meta = Metadynamics(system, [rmsd_cv], 300.0*kelvin, bias_factor,
                        hill_height, deposit_steps, biasDir=write_dir,
                        saveFrequency=save_frequency)

    # Set up and run metadynamics
    integrator = LangevinIntegrator(300*kelvin, 1.0/picosecond,
                                    0.004*picoseconds)
    platform = Platform.getPlatformByName('CUDA')
    properties = {'CudaPrecision': 'mixed'}

    simulation = Simulation(parm.topology, system, integrator, platform,
                            properties)
    simulation.context.setPositions(input_positions)
    simulation.context.setPeriodicBoxVectors(*box_vectors)

    trj_name = os.path.join(write_dir,'trj.dcd')

    steps = PRODUCTION_STEPS

    simulation.reporters.append(DCDReporter(trj_name, TRAJECTORY_INTERVAL, enforcePeriodicBox=False))  # every 100 ps
    simulation.reporters.append(StateDataReporter(
                                os.path.join(write_dir,'sim_log.csv'), 250000,
                                step=True, temperature=True, progress=True,
                                remainingTime=True, speed=True,
                                totalSteps=steps, separator=','))  # every 1 ns

    colvar_array = np.array([meta.getCollectiveVariables(simulation)])
    if _telemetry is not None:
        _telemetry.start(idx, steps)
    for i in range(0, int(steps), 500):
        if i % 25000 == 0:
            # log the stored COLVAR every 100ps
            np.save(os.path.join(write_dir,'COLVAR.npy'), colvar_array)
        meta.step(simulation, min(500, steps - i))
        if _telemetry is not None:
            _telemetry.advance(idx, simulation.currentStep, steps)
        current_cvs = meta.getCollectiveVariables(simulation)
        # record the CVs every 2 ps
        colvar_array = np.append(colvar_array, [current_cvs], axis=0)
    np.save(os.path.join(write_dir,'COLVAR.npy'), colvar_array)

    if _telemetry is not None:
        _telemetry.stage("postprocessing", idx)
    # Keep continuous engine coordinates: never re-image or overwrite the DCD.
    return alignment_indices


def collect_results(in_dir, out_dir, nreps):
    """Aggregate complete, checksum-verified native replicas."""
    rows = []
    for idx in range(nreps):
        directory = Path(in_dir) / f'rep_{idx}'
        verify_replica(directory)
        rows.append(pd.read_csv(directory / 'bpm_results.csv')[
            ['CompScore', 'PoseScore', 'ContactScore']].to_numpy())
    pd.DataFrame([aggregate(rows)]).round(3).to_csv(Path(out_dir) / 'results.csv', index=False)


if __name__ == "__main__":
    """ This is executed when run from the command line """
    # Parse the CLI arguments
    parser = argparse.ArgumentParser(
        formatter_class=argparse.RawDescriptionHelpFormatter,
        description=descriptn)

    parser.add_argument("-s", "--structure", type=str, default='solvated.rst7',
                        help='input structure file name (default: %(default)s)')
    parser.add_argument("-p", "--parameters", type=str, default='solvated.prm7',
                        help='input topology file name (default: %(default)s)')
    parser.add_argument("-o", "--output", type=str, default='.',
                        help='output location (default: %(default)s)')
    parser.add_argument("-lig_resname", type=str, default='MOL',
                        help='the name of the ligand (default: %(default)s)')
    parser.add_argument("-nreps", type=int, default=10,
                        help="number of OpenBPMD repeats (default: %(default)i)")
    parser.add_argument("-hill_height", type=float, default=0.05,
                        help="the hill height in kcal/mol (default: %(default)f)")
    parser.add_argument("--deposit_interval_ps", type=float, default=1.,
                        help="the bias deposit interval in ps (default: %(default)f)")

    args = parser.parse_args()
    main(args)

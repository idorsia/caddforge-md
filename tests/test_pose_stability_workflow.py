"""Standalone screen contract, chemistry, production timing and scoring."""

import csv
import json
from types import SimpleNamespace

import numpy as np
import pytest
from rdkit import Chem
from rdkit.Chem import AllChem
from test_pose_stability import make_source

from cadd_md.pose_stability import PoseStabilityConfig, PoseStabilityWorkflow, dynamics
from cadd_md.pose_stability.dynamics import STAGES, equilibrate
from cadd_md.pose_stability.preparation import assemble_complex, resolve_inputs
from cadd_md.tool import PoseStabilityTool


def make_case(root):
    def molecule(mol):
        mol = Chem.AddHs(mol)
        assert AllChem.EmbedMolecule(mol, randomSeed=42) == 0
        AllChem.MMFFOptimizeMolecule(mol)
        return Chem.RemoveHs(mol)

    prot = molecule(Chem.MolFromSequence("GG"))
    lig = molecule(Chem.MolFromSmiles("CCO"))
    with Chem.SDWriter(str(root / "lig.sdf")) as w:
        w.write(lig)
    for i, a in enumerate(lig.GetAtoms()):
        pdb = Chem.AtomPDBResidueInfo()
        pdb.SetName(f"{a.GetSymbol()}{i}".rjust(4))
        pdb.SetResidueName("LIG")
        pdb.SetResidueNumber(1)
        pdb.SetChainId("L")
        pdb.SetIsHeteroAtom(True)
        a.SetMonomerInfo(pdb)
        pos = lig.GetConformer().GetAtomPosition(i)
        pos.z += 4
        lig.GetConformer().SetAtomPosition(i, pos)
    Chem.MolToPDBFile(Chem.CombineMols(prot, lig), str(root / "complex.pdb"))


@pytest.fixture
def inputs(tmp_path):
    make_case(tmp_path)
    return {
        "complex_pdb_path": tmp_path / "complex.pdb",
        "ligand_path": tmp_path / "lig.sdf",
        "run_directory": tmp_path / "run",
        "registry_path": tmp_path / "jobs.sqlite",
    }


def test_standalone_requires_complex_and_explicit_chemistry(inputs):
    assert {p.name for p in PoseStabilityTool.input_ports if p.required} == {
        "complex",
        "ligand",
    }
    cfg = PoseStabilityConfig(**inputs)
    assert cfg.equilibration and cfg.production_steps == 50000000 and cfg.padding == 1.2
    for key in ("complex_pdb_path", "ligand_path"):
        with pytest.raises(ValueError, match=key):
            PoseStabilityConfig(**{k: v for k, v in inputs.items() if k != key})
    with pytest.raises(ValueError, match="interval"):
        PoseStabilityConfig(**inputs, simulation_time_ns=0.123)
    with pytest.raises(ValueError, match="interval"):
        PoseStabilityConfig(**inputs, analysis_times_ns=[0.003])
    with pytest.raises(ValueError, match="states"):
        PoseStabilityConfig(**inputs, protein_states_path=inputs["complex_pdb_path"])


def test_assembled_ligand_coordinates_and_additional_hydrogens(inputs, tmp_path):
    from openmm import unit

    cfg = PoseStabilityConfig(**inputs)
    structure, ligand, evidence = resolve_inputs(cfg, tmp_path)
    model = assemble_complex(cfg, structure, ligand, evidence)
    indices = [a.index for a in model.topology.atoms() if a.residue.name == "LIG"]
    coords = np.asarray(model.positions.value_in_unit(unit.angstrom))[indices]
    assert len(indices) == 9 and evidence["generated_hydrogens"] == 6
    # The SDF ligand was deliberately placed 4 Å away from the complex.
    assert coords[:3] == pytest.approx(
        np.asarray([a.xyz for a in structure.atoms[-3:]]), abs=1e-5
    )


def test_incompatible_sdf_fails_before_simulation(inputs, tmp_path):
    with Chem.SDWriter(str(inputs["ligand_path"])) as writer:
        writer.write(Chem.MolFromSmiles("CCN"))
    with pytest.raises(ValueError, match="inventories"):
        resolve_inputs(PoseStabilityConfig(**inputs), tmp_path)
    assert (
        json.loads((tmp_path / "ligand_binding.json").read_text())["status"] == "failed"
    )


@pytest.mark.parametrize("enabled", [True, False])
def test_equilibration_schedule_and_production_reset(monkeypatch, enabled):
    from openmm import unit

    scales = {"initial_scale": 1, "reduced_scale": 0}
    calls = []
    temps = []

    class Simulator:
        currentStep = 0

        def minimizeEnergy(self):
            calls.append("minimize")

        def step(self, n):
            self.currentStep += n

    sim = Simulator()
    sim.context = SimpleNamespace(
        setVelocitiesToTemperature=lambda t, s: calls.append(
            (t.value_in_unit(unit.kelvin), s)
        ),
        reinitialize=lambda preserveState: calls.append(preserveState),
        setParameter=scales.__setitem__,
        getParameter=scales.__getitem__,
        setTime=lambda t: calls.append(t.value_in_unit(unit.picosecond)),
    )
    sim.integrator = SimpleNamespace(
        setTemperature=lambda t: temps.append(t.value_in_unit(unit.kelvin))
    )
    stages = []

    def snapshot(name):
        stages.append((name, sim.currentStep, *scales.values()))

    reduced = object() if enabled else None

    def anchor(context, force):
        assert context is sim.context and force is reduced
        assert scales["reduced_scale"] == 0
        calls.append(("anchor", sim.currentStep))

    monkeypatch.setattr(dynamics, "_anchor_reduced_restraints", anchor)
    equilibrate(sim, SimpleNamespace(setFrequency=calls.append), 11, snapshot, reduced)
    assert sim.currentStep == 0
    if not enabled:
        assert [stage[0] for stage in stages] == ["docked", "minimized"]
        assert calls == ["minimize", (298, 11), 0]
        assert not temps
        return
    assert stages == [
        ("docked", 0, 1, 0),
        ("minimized", 0, 1, 0),
        ("heating", 7500, 1, 0),
        ("density", 32500, 1, 0),
        ("backbone_ligand", 57500, 0, 1),
        ("release", 82500, 0, 0),
    ]
    assert calls == ["minimize", (5, 11), 25, True, ("anchor", 32500), 0]
    assert len(temps) == 15 and temps[-1] == 298


@pytest.mark.parametrize("repeats,decision", [(1, "keep"), (2, "review")])
def test_production_windows_and_no_early_stop(inputs, monkeypatch, repeats, decision):
    seeds = []

    def simulate(config, directory, seed):
        seeds.append(seed)
        shifts = [0, 0, 0, 4, 4] if len(seeds) == 2 else [0] * 5
        (directory / "resolved_ligand.sdf").write_bytes(config.ligand_path.read_bytes())
        src = make_source(directory, shifts, name="traj")
        src.topology_path.rename(directory / "topology.json")
        (directory / "state-data.csv").write_text(
            '#"Time (ps)","Temperature (K)"\n10,298\n20,297\n'
        )
        import mdtraj as md

        from cadd_md.trajectory_metadata import load_topology

        initial = (
            md.load(
                str(src.trajectory_path), top=load_topology(directory / "topology.json")
            ).xyz[0]
            * 10
        )
        docked = initial.copy()
        docked[5:, 0] += 4
        return (
            "resname LIG",
            {"docked": docked, "minimized": initial},
            [{"stage": "release", "would_reject": True}],
        )

    monkeypatch.setattr("cadd_md.pose_stability.workflow.simulate", simulate)
    cfg = PoseStabilityConfig(
        **inputs,
        simulation_time_ns=0.04,
        analysis_times_ns=[0.02, 0.04, 1],
        repeats=repeats,
        seed=93,
    )
    w = PoseStabilityWorkflow(cfg)
    result = w.run(w.prepare_job())
    assert len(set(seeds)) == repeats
    assert result.metrics["equilibration_would_reject"] == repeats
    assert result.metrics["decision"] == decision
    assert result.metrics["reference_disagreements"] == repeats
    if repeats == 1:
        assert (
            result.paths["retained_complex"].read_bytes()
            == inputs["complex_pdb_path"].read_bytes()
        )
        assert result.paths["retained_ligand"].is_file()
    else:
        assert "retained_ligand" not in result.paths
        assert result.metrics["replica_pair_agreement"] == 0
    with result.paths["windows"].open() as handle:
        rows = list(csv.DictReader(handle))
    assert [float(r["elapsed_ns"]) for r in rows] == [0.02, 0.04] * repeats
    assert [r["decision"] for r in rows] == ["keep", "keep", "keep", "reject"][
        : 2 * repeats
    ]
    assert float(rows[0]["docked_rmsd"]) == pytest.approx(4, abs=0.01)
    assert float(rows[0]["minimized_rmsd"]) < 0.01
    assert all(
        s["frame_time_segments"][0]["first_time_ps"] == 0
        for s in json.loads(result.paths["simulation_manifest"].read_text())["sources"]
    )


@pytest.mark.external
@pytest.mark.slow
def test_real_openmm_complex(inputs):
    pytest.importorskip("openff.toolkit")
    pytest.importorskip("openmmforcefields")
    workflow = PoseStabilityWorkflow(
        PoseStabilityConfig(
            **inputs,
            simulation_time_ns=0.0004,
            report_interval=25,
            analysis_times_ns=[0.0002],
            seed=152,
        )
    )
    result = workflow.run(workflow.prepare_job())
    summary = json.loads(result.paths["pose_summary"].read_text())
    stages = summary["stages"]["replica_1"]
    assert [r["stage"] for r in stages] == [
        "docked",
        "minimized",
        *[k for k, _ in STAGES],
    ]
    assert stages[-1]["time_ps"] == pytest.approx(165)
    assert summary["segments"][0]["elapsed_ns"] == pytest.approx(0.0004)
    directory = result.paths["equilibration"].parent
    protocol = json.loads((directory / "protocol.json").read_text())
    assert protocol["restraint_references"] == {
        "initial": "docked.npz",
        "reduced": "density.npz",
    }
    with np.load(directory / "density.npz") as data:
        assert np.isfinite(data["positions_nm"]).all()


@pytest.mark.parametrize("group", ["nonsolute", "solute_heavy"])
def test_restraint_membership_and_strength(inputs, tmp_path, group):
    from openmm import System, Vec3, app, unit

    from cadd_md.pose_stability.dynamics import add_restraints

    cfg = PoseStabilityConfig(**inputs, initial_restraints=group)
    model = assemble_complex(cfg, *resolve_inputs(cfg, tmp_path))
    top = app.Topology()
    water = top.addResidue("HOH", top.addChain())
    for atom, element in [
        ("O", app.element.oxygen),
        ("H1", app.element.hydrogen),
        ("H2", app.element.hydrogen),
    ]:
        top.addAtom(atom, element, water)
    model.add(top, [Vec3(1, 0, 0), Vec3(1.1, 0, 0), Vec3(1, 0.1, 0)] * unit.nanometer)
    system = System()
    for atom in model.topology.atoms():
        system.addParticle(atom.element.mass)
    groups, reduced = add_restraints(system, model, cfg)
    initial = [a for a in model.topology.atoms() if a.index in groups["initial"]]
    if group == "nonsolute":
        assert [a.name for a in initial] == ["O", "H1", "H2"]
    else:
        assert len(initial) == 12
        assert all(
            a.element.atomic_number > 1 and a.residue.name != "HOH" for a in initial
        )
    assert (
        len(groups["reduced"]) == 8 + 9
    )  # Two backbones and the complete hydrogenated ligand
    assert set(groups["reduced"]).isdisjoint(
        {a.index for a in model.topology.atoms() if a.residue.name == "HOH"}
    )
    assert system.getForce(0).getGlobalParameterDefaultValue(0) == 1
    assert system.getForce(1).getGlobalParameterDefaultValue(0) == 0
    assert "10460" in system.getForce(0).getEnergyFunction()
    assert reduced.getNumParticles() == len(groups["reduced"])


def test_reduced_restraints_start_without_pulling_back_a_displaced_ligand():
    from openmm import Context, Platform, System, VerletIntegrator, app, unit

    top = app.Topology()
    chain = top.addChain()
    top.addAtom("O", app.element.oxygen, top.addResidue("HOH", chain))
    top.addAtom("CA", app.element.carbon, top.addResidue("ALA", chain))
    top.addAtom("C1", app.element.carbon, top.addResidue("LIG", chain))
    model = app.Modeller(top, np.zeros((3, 3)) * unit.nanometer)
    cfg = SimpleNamespace(
        lig_resname="LIG", initial_restraints="nonsolute", restraint_k=25
    )
    system = System()
    for atom in top.atoms():
        system.addParticle(atom.element.mass)
    _, reduced = dynamics.add_restraints(system, model, cfg)
    context = Context(
        system, VerletIntegrator(0.002), Platform.getPlatformByName("Reference")
    )
    xyz = np.array([[0.0, 0, 0], [0.1, 0, 0], [0.0, 0.6, 0]])
    context.setPositions(xyz * unit.nanometer)

    def energy():
        return (
            context.getState(getEnergy=True)
            .getPotentialEnergy()
            .value_in_unit(unit.kilocalories_per_mole)
        )

    context.setParameter("initial_scale", 0)
    context.setParameter("reduced_scale", 1)
    assert energy() == pytest.approx(0.5 * 25 * (1**2 + 6**2))
    context.setParameter("reduced_scale", 0)
    dynamics._anchor_reduced_restraints(context, reduced)
    context.setParameter("reduced_scale", 1)
    assert energy() == pytest.approx(0, abs=1e-9)
    xyz[2, 1] += 0.1
    context.setPositions(xyz * unit.nanometer)
    assert energy() == pytest.approx(0.5 * 25)

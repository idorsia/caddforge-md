"""Generated scientific handoff through both Inducia parent branches.

PheSA/GNINA output is supplied as one generated contacting pose. GRAND, Amber
preparation, native OpenBPMD dynamics/scoring and parent publication run for real.
Only the native simulation step counts are shortened. No project structure is read.
"""

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from test_openbpmd_real_preparation import generated_input

pytestmark = [pytest.mark.external, pytest.mark.slow]


@pytest.mark.parametrize(
    "generic_template", [False, True], ids=["same-frame", "generic-template"]
)
@pytest.mark.parametrize("mode", ["template", "auto"])
@pytest.mark.parametrize("scratch", [False, True], ids=["local", "scratch"])
def test_generated_grand_pocket_openbpmd_parent(
    tmp_path, monkeypatch, mode, scratch, generic_template
):
    import mdtraj as md
    import parmed
    from openmm import Platform, unit
    from openmm.app import AmberPrmtopFile
    from caddforge.core.execution import load_result_for_job
    from caddforge.core.runtime_context import context_from_job
    from caddforge.core.job import JobStatus
    from cadd_md.inducia import (
        InduciaConfig,
        InduciaWorkflow,
        GninaPoseRecord,
        GninaGenerationResult,
        TemplatePreparationResult,
        TemplatePoseRecord,
        TemplatePoseStatus,
    )
    from cadd_md.grand.workflow import GrandWorkflow
    from cadd_md.grand.archive import read_periodic_archive
    from cadd_md.grand.topology import read_topology
    from cadd_md.grand.pocket import PocketManifest
    from cadd_md.openbpmd.workflow import OpenBPMDWorkflow
    from cadd_md.openbpmd.vendor import openbpmd as native
    from cadd_md.openbpmd.runtime_coordinates import read_coordinates
    from cadd_md.structure_contract import read_pdb, sha256_file
    from cadd_md.protein_states import PROTEIN_NAMES

    try:
        from openmm import Context, System, VerletIntegrator
        probe_system = System()
        probe_system.addParticle(1)
        probe = Context(probe_system, VerletIntegrator(.001), Platform.getPlatformByName("CUDA"))
        del probe
    except Exception:
        pytest.skip("Native OpenBPMD requires CUDA")
    complex_file, ligand_file, _ = generated_input(tmp_path, contacting=True)
    if generic_template:
        from rdkit import Chem
        from rdkit.Chem import AllChem
        from cadd_md.inducia.downstream import InduciaDownstreamRunner

        generic_file = tmp_path / "grand_chemistry_template.sdf"
        molecule = Chem.SDMolSupplier(str(ligand_file), removeHs=False)[0]
        if mode == "template":
            molecule = Chem.RemoveHs(molecule)
            AllChem.Compute2DCoords(molecule)
        else:
            for i, xyz in enumerate(molecule.GetConformer().GetPositions()):
                molecule.GetConformer().SetAtomPosition(i, xyz + [50, -30, 20])
        with Chem.SDWriter(str(generic_file)) as writer:
            writer.write(molecule)
        original_config = InduciaDownstreamRunner._grand_config

        def grand_config(self, pose, stage_dir):
            return original_config(self, pose, stage_dir).model_copy(
                update={"ligand_template_sdf": generic_file}
            )

        monkeypatch.setattr(InduciaDownstreamRunner, "_grand_config", grand_config)
    mode_settings = (
        {"template_ligand_sdf_path": ligand_file}
        if mode == "template"
        else {"autobox_ligand_path": ligand_file}
    )
    config = InduciaConfig(
        mode=mode,
        receptor_pdb_path=tmp_path / "protein.pdb",
        query_ligand_sdf_path=ligand_file,
        **mode_settings,
        run_directory=tmp_path / "run",
        registry_path=tmp_path / "registry.sqlite",
        max_local_workers=1,
        grand={
            "sphere_radius_angstrom": 5,
            "n_ghost_waters": 10,
            "initialization_passes": 1,
            "max_production_passes": 2,
            "padding_nm": 1.2,
            "ionic_strength_molar": 0.15,
        },
        openbpmd={"nreps": 1},
    )
    workflow = InduciaWorkflow(config)
    pose = GninaPoseRecord(
        pose_id="generated-contact",
        mode=mode,
        gnina_pose_rank=1,
        gnina_job_id="generated-upstream-fixture",
        complex_pdb=complex_file,
        protein_pdb=tmp_path / "protein.pdb",
        ligand_sdf=ligand_file,
        cnn_score=0.9,
    )
    manifest = tmp_path / "generated_upstream.csv"
    manifest.write_text("pose_id\ngenerated-contact\n")
    gnina = GninaGenerationResult(poses=(pose,), failures=(), manifest_path=manifest)
    template_pose = TemplatePoseRecord(
        pose_id=pose.pose_id,
        pp_weight=0.5,
        status=TemplatePoseStatus.RETAINED,
        aligned_ligand_sdf=ligand_file,
        is_cluster_representative=True,
    )
    template = TemplatePreparationResult(
        records=(template_pose,),
        representatives=(template_pose,),
        alignment_manifest_path=manifest,
        manifest_path=manifest,
    )
    monkeypatch.setattr(workflow, "prepare_template_poses", lambda *a, **k: template)
    monkeypatch.setattr(
        workflow, "generate_template_gnina_poses", lambda *a, **k: gnina
    )
    monkeypatch.setattr(
        workflow, "generate_auto_gnina_poses", lambda *a, **k: gnina
    )
    monkeypatch.setattr(native, "EQUILIBRATION_STEPS", 20)
    monkeypatch.setattr(native, "PRODUCTION_STEPS", 2000)
    monkeypatch.setattr(native, "TRAJECTORY_INTERVAL", 20)
    monkeypatch.setattr(native, "MINIMIZATION_MAX_ITERATIONS", 500)

    def run_native(self, structure, parameters, output, *args, **kwargs):
        native.main(
            SimpleNamespace(
                structure=str(structure),
                parameters=str(parameters),
                output=str(output),
                lig_resname=self.config.lig_resname,
                nreps=1,
                hill_height=self.config.hill_height,
                deposit_interval_ps=self.config.deposit_interval_ps,
            )
        )

    monkeypatch.setattr(OpenBPMDWorkflow, "_run_openbpmd", run_native)
    scratch_paths = []
    if scratch:

        def scratch_root(self, run_dir, **kwargs):
            path = tmp_path / "child_scratch" / self.tool_name
            scratch_paths.append(path)
            return path

        monkeypatch.setattr(GrandWorkflow, "_resolve_work_root", scratch_root)
        monkeypatch.setattr(OpenBPMDWorkflow, "_resolve_work_root", scratch_root)
    job = workflow.prepare_job()
    context = context_from_job(
        job, allocated_runtime=scratch, scratch_dir=tmp_path / "parent_scratch"
    )
    result = workflow.run(job, context)
    assert result.status is JobStatus.COMPLETED, result.to_dict()
    assert result.metrics["poses_scored"] == 1
    assert np.isfinite(result.metrics["best_comp_score"])
    assert load_result_for_job(job).to_dict() == result.to_dict()
    assert all(Path(path).exists() for path in result.paths.values())
    assert all(not path.exists() for path in scratch_paths)

    child_root = tmp_path / "run/stages/downstream"
    grand_output = child_root / "grand/generated-contact/results/output"
    bpmd_results = child_root / "openbpmd/generated-contact/results"
    archive = read_periodic_archive(grand_output / "periodic_archive.json")
    topology = read_topology(grand_output / archive.topology)
    raw = md.load_dcd(
        str(grand_output / archive.raw_trajectory), top=topology.to_mdtraj()
    )
    assert np.allclose(raw.unitcell_vectors, archive.box_vectors_nm)
    assert len(topology.bonds) > 0
    assert archive.schema_version == topology.schema_version == 2
    binding = json.loads((grand_output / archive.ligand_binding).read_text())
    assert binding["status"] == "completed"
    assert binding["heavy_atom_max_displacement_angstrom"] == 0
    assert binding["formal_charge"] == 1
    pocket = PocketManifest.model_validate_json(
        (grand_output / "representative_pocket_complex.hydration.json").read_text()
    )
    assert pocket.schema_version == 2
    assert pocket.complex_sha256 == sha256_file(
        grand_output / "representative_pocket_complex.pdb"
    )
    structure = read_pdb(grand_output / "representative_pocket_complex.pdb")
    protein = [
        a.xyz
        for a in structure.atoms
        if structure.residues[a.identity.residue_index].name in PROTEIN_NAMES
    ]
    protein_export = read_pdb(grand_output / "representative_protein.pdb")
    assert np.allclose(protein, [a.xyz for a in protein_export.atoms], atol=0.001)
    protein_heavy = [
        a.xyz
        for a in structure.atoms
        if structure.residues[a.identity.residue_index].name in PROTEIN_NAMES
        and a.identity.element != "H"
    ]
    ligand_heavy = [
        a.xyz
        for a in structure.atoms
        if structure.residues[a.identity.residue_index].name == "LIG"
        and a.identity.element != "H"
    ]
    assert (
        np.linalg.norm(np.asarray(protein_heavy)[:, None] - ligand_heavy, axis=2).min()
        < 6
    )
    prep = bpmd_results / "preparation"
    summary = json.loads((prep / "preparation_summary.json").read_text())
    assert summary["status"] == "completed" and summary["solvation_count"] == 1
    assert summary["final_amber_validation"]["retained_water_count"] == len(
        pocket.selection.retained_water_residue_indices
    )
    amber = parmed.load_file(
        str(prep / "solvated.prm7"), xyz=str(prep / "solvated.rst7")
    )
    assert any(r.name == "ASH" for r in amber.residues)
    assert sum(r.name == "LIG" for r in amber.residues) == 1
    assert sum(a.charge for a in amber.atoms) == pytest.approx(0, abs=0.001001)
    ligand = next(r for r in amber.residues if r.name == "LIG")
    assert sum(a.charge for a in ligand.atoms) == pytest.approx(1, abs=0.001001)
    assert (
        sum(r.name == "Na+" for r in amber.residues)
        == summary["solvent"]["sodium_count"]
    )
    assert (
        sum(r.name == "Cl-" for r in amber.residues)
        == summary["solvent"]["chloride_count"]
    )
    assert np.isfinite(amber.coordinates).all() and np.all(amber.box[:3] > 0)
    runtime = json.loads((bpmd_results / "output/runtime_summary.json").read_text())
    assert runtime["status"] == "completed"
    assert runtime["scientific_validation"] == "verified"
    scoring = json.loads((bpmd_results / "output/rep_0/scoring_manifest.json").read_text())
    assert scoring["max_cv_error_nm"] < 2e-4
    assert scoring["cv_checked_steps"] == [500, 1000, 1500, 2000]
    for report in (
        summary,
        runtime,
        json.loads((grand_output / "gcmc_summary.json").read_text()),
    ):
        assert report["software"]["packages"]["openmm"]
        assert report["software"]["ambertools"]["version"]
        assert report["software"]["source_sha256"]
    for name in ("minimized_system.npz", "equil_system.npz"):
        path = bpmd_results / "output" / name
        assert runtime["output_sha256"][name] == sha256_file(path)
        xyz, box = read_coordinates(
            path, AmberPrmtopFile(str(prep / "solvated.prm7")).topology
        )
        assert len(xyz) == len(amber.atoms)
        assert np.isfinite(xyz.value_in_unit(unit.nanometer)).all()
        assert np.linalg.det(box.value_in_unit(unit.nanometer)) > 0
    scores = np.genfromtxt(
        bpmd_results / "output/rep_0/bpm_results.csv", delimiter=",", names=True
    )
    assert len(scores) == 99
    assert all(np.isfinite(scores[name]).all() for name in scores.dtype.names)

from __future__ import annotations

from pathlib import Path

from caddforge.core import ArtifactKind
from caddforge.core.job import JobStatus

from cadd_md.plain_md import workflow as plain_md_workflow_mod
from cadd_md.plain_md.workflow import CHECKPOINT_NAME, PlainMDConfig, PlainMDWorkflow
from cadd_md.tool import PlainMDTool


def _write(path: Path, text: str = "x") -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return path


class _FakeResumeSimulation:
    currentStep = 1

    def __init__(self, captured: dict[str, object]) -> None:
        self.captured = captured
        self.reporters = []

    def loadCheckpoint(self, path: str) -> None:
        self.captured["checkpoint"] = path

    def step(self, steps: int) -> None:
        self.captured["steps"] = steps

    def saveState(self, path: str) -> None:
        self.captured["state"] = path


def _fake_resume_openmm(captured: dict[str, object]) -> dict[str, object]:
    class FakeXTCReporter:
        def __init__(self, path: str, interval: int, *, append: bool) -> None:
            captured["trajectory"] = path
            captured["append"] = append
            captured["interval"] = interval

    class FakeReporter:
        def __init__(self, *args, **kwargs) -> None:
            pass

    return {
        "XTCReporter": FakeXTCReporter,
        "StateDataReporter": FakeReporter,
        "CheckpointReporter": FakeReporter,
    }


class _FakeVec3(tuple):
    def __new__(cls, x: float, y: float, z: float):
        return super().__new__(cls, (x, y, z))


class _FakePreparedPositions:
    def __init__(self, positions: list[_FakeVec3]) -> None:
        self.positions = positions

    def value_in_unit(self, _unit):
        return self.positions


class _FakePreparedTopology:
    def __init__(self) -> None:
        self.box_vectors = None

    def setPeriodicBoxVectors(self, vectors) -> None:
        self.box_vectors = vectors


class _FakePreparedPDB:
    def __init__(self, positions: list[_FakeVec3]) -> None:
        self.topology = _FakePreparedTopology()
        self.positions = _FakePreparedPositions(positions)


class _FakePreparedModeller:
    def __init__(self, topology: _FakePreparedTopology, positions) -> None:
        self.topology = topology
        self.positions = positions
        self.add_hydrogens_calls = 0
        self.add_solvent_calls = 0

    def addHydrogens(self, *_args, **_kwargs) -> None:
        self.add_hydrogens_calls += 1

    def addSolvent(self, *_args, **_kwargs) -> None:
        self.add_solvent_calls += 1


class _FakeSystem:
    def __init__(self) -> None:
        self.forces = []

    def addForce(self, force) -> None:
        self.forces.append(force)


class _FakeForceFieldForSystem:
    def __init__(self, captured: dict[str, object]) -> None:
        self.captured = captured

    def createSystem(self, topology, **kwargs):
        self.captured["topology"] = topology
        self.captured["create_system_kwargs"] = kwargs
        return _FakeSystem()


class _FakeMonteCarloBarostat:
    def __init__(self, pressure, temperature, frequency=25) -> None:
        self.args = (pressure, temperature, frequency)
        self.seed = None

    def setRandomNumberSeed(self, seed: int) -> None:
        self.seed = seed


class _FakeMonteCarloMembraneBarostat:
    XYIsotropic = "XYIsotropic"
    XYAnisotropic = "XYAnisotropic"
    ZFree = "ZFree"
    ZFixed = "ZFixed"
    ConstantVolume = "ConstantVolume"

    def __init__(self, pressure, surface_tension, temperature, xy_mode, z_mode, frequency=25) -> None:
        self.args = (pressure, surface_tension, temperature, xy_mode, z_mode, frequency)
        self.seed = None

    def setRandomNumberSeed(self, seed: int) -> None:
        self.seed = seed


def _fake_system_openmm() -> dict[str, object]:
    return {
        "amu": 1.0,
        "bar": 1.0,
        "HBonds": "HBonds",
        "kelvin": 1.0,
        "MonteCarloBarostat": _FakeMonteCarloBarostat,
        "MonteCarloMembraneBarostat": _FakeMonteCarloMembraneBarostat,
        "nanometer": 1.0,
        "PME": "PME",
    }


def test_tool_metadata_points_to_plain_md_classes(tmp_path: Path) -> None:
    system_pdb = _write(tmp_path / "system.pdb", "ATOM\n")
    cfg = PlainMDConfig(system_pdb_path=system_pdb)

    assert PlainMDTool.section == "md"
    assert PlainMDTool.name == "plain-md"
    assert PlainMDTool.config_cls is PlainMDConfig
    assert PlainMDTool.workflow_cls is PlainMDWorkflow
    assert {port.name: port.result_path_key for port in PlainMDTool.output_ports} == {
        "simulation_manifest": "simulation_manifest",
        "topology": "topology",
        "state_data": "state_data",
        "replicas_manifest": "replicas_manifest",
        "trajectory": "trajectory",
        "prepared_structure": "prepared_structure",
        "minimized_structure": "minimized_structure",
        "checkpoint": "checkpoint",
        "output_dir": "output_dir",
    }
    assert (
        {port.name: port.kind for port in PlainMDTool.output_ports}["output_dir"]
        == ArtifactKind.DIRECTORY
    )
    assert cfg.temperature == 300.0
    assert cfg.step_size_fs == 4
    assert cfg.simulation_time_ns == 1.0
    assert cfg.molecule_sdf_paths == []
    assert cfg.system_preparation_mode == "solvate"
    assert cfg.prepared_box_margin == 0.0
    assert cfg.barostat == "isotropic"
    assert cfg.barostat_frequency == 25
    assert cfg.membrane_surface_tension == 0.0
    assert cfg.membrane_xy_mode == "isotropic"
    assert cfg.membrane_z_mode == "free"


def test_config_normalizes_input_paths_to_absolute(tmp_path: Path, monkeypatch) -> None:
    cwd = tmp_path / "submit_cwd"
    cwd.mkdir(parents=True)
    system_pdb = _write(cwd / "system.pdb", "ATOM\n")
    ligand = _write(cwd / "ligand.sdf", "ligand\n")
    cofactor = _write(cwd / "cofactor.sdf", "cofactor\n")
    checkpoint = _write(cwd / "checkpoint.chk", "checkpoint\n")
    trajectory = _write(cwd / "traj.xtc", "trajectory\n")

    monkeypatch.chdir(cwd)
    cfg = PlainMDConfig(
        system_pdb_path=Path("system.pdb"),
        molecule_sdf_paths=[Path("ligand.sdf"), Path("cofactor.sdf")],
        checkpoint_path=Path("checkpoint.chk"),
        original_trajectory_path=Path("traj.xtc"),
    )

    assert cfg.system_pdb_path == system_pdb.resolve()
    assert cfg.molecule_sdf_paths == [ligand.resolve(), cofactor.resolve()]
    assert cfg.checkpoint_path == checkpoint.resolve()
    assert cfg.original_trajectory_path == trajectory.resolve()


def test_config_accepts_single_molecule_sdf_path(tmp_path: Path) -> None:
    system_pdb = _write(tmp_path / "system.pdb", "ATOM\n")
    ligand = _write(tmp_path / "ligand.sdf", "ligand\n")

    cfg = PlainMDConfig(system_pdb_path=system_pdb, molecule_sdf_paths=ligand)

    assert cfg.molecule_sdf_paths == [ligand.resolve()]


def test_config_rejects_path_like_trajectory_filename(tmp_path: Path) -> None:
    system_pdb = _write(tmp_path / "system.pdb", "ATOM\n")

    try:
        PlainMDConfig(system_pdb_path=system_pdb, trajectory_filename="nested/traj.xtc")
    except Exception as exc:
        assert "trajectory_filename must be a filename" in str(exc)
    else:
        raise AssertionError("Expected validation error for path-like trajectory filename")


def test_config_rejects_non_sdf_molecule_paths(tmp_path: Path) -> None:
    system_pdb = _write(tmp_path / "system.pdb", "ATOM\n")
    molecule = _write(tmp_path / "ligand.mol2", "ligand\n")

    try:
        PlainMDConfig(system_pdb_path=system_pdb, molecule_sdf_paths=[molecule])
    except Exception as exc:
        assert "molecule_sdf_paths entries must be .sdf files" in str(exc)
    else:
        raise AssertionError("Expected validation error for non-SDF molecule path")


def test_config_accepts_prepared_system_mode(tmp_path: Path) -> None:
    system_pdb = _write(tmp_path / "system.pdb", "ATOM\n")
    cfg = PlainMDConfig(
        system_pdb_path=system_pdb,
        system_preparation_mode="prepared",
        prepared_box_margin=0.25,
    )

    assert cfg.system_preparation_mode == "prepared"
    assert cfg.prepared_box_margin == 0.25


def test_config_rejects_invalid_prepared_system_options(tmp_path: Path) -> None:
    system_pdb = _write(tmp_path / "system.pdb", "ATOM\n")

    try:
        PlainMDConfig(system_pdb_path=system_pdb, system_preparation_mode="skip")
    except Exception as exc:
        assert "system_preparation_mode" in str(exc)
    else:
        raise AssertionError("Expected validation error for invalid system_preparation_mode")

    try:
        PlainMDConfig(system_pdb_path=system_pdb, prepared_box_margin=-0.1)
    except Exception as exc:
        assert "prepared_box_margin" in str(exc)
    else:
        raise AssertionError("Expected validation error for negative prepared_box_margin")


def test_config_accepts_membrane_barostat_options(tmp_path: Path) -> None:
    system_pdb = _write(tmp_path / "system.pdb", "ATOM\n")
    cfg = PlainMDConfig(
        system_pdb_path=system_pdb,
        barostat="membrane",
        membrane_surface_tension=0.5,
        membrane_xy_mode="anisotropic",
        membrane_z_mode="constant_volume",
        barostat_frequency=50,
    )

    assert cfg.barostat == "membrane"
    assert cfg.membrane_surface_tension == 0.5
    assert cfg.membrane_xy_mode == "anisotropic"
    assert cfg.membrane_z_mode == "constant_volume"
    assert cfg.barostat_frequency == 50


def test_config_rejects_invalid_barostat_options(tmp_path: Path) -> None:
    system_pdb = _write(tmp_path / "system.pdb", "ATOM\n")

    for field, value in [
        ("barostat", "semiisotropic"),
        ("membrane_xy_mode", "coupled"),
        ("membrane_z_mode", "floating"),
    ]:
        try:
            PlainMDConfig(system_pdb_path=system_pdb, **{field: value})
        except Exception as exc:
            assert field in str(exc)
        else:
            raise AssertionError(f"Expected validation error for invalid {field}")

    try:
        PlainMDConfig(system_pdb_path=system_pdb, barostat_frequency=0)
    except Exception as exc:
        assert "barostat_frequency" in str(exc)
    else:
        raise AssertionError("Expected validation error for barostat_frequency=0")


def test_resolve_work_root_local_backend_uses_run_dir(tmp_path: Path) -> None:
    system_pdb = _write(tmp_path / "system.pdb", "ATOM\n")
    cfg = PlainMDConfig(system_pdb_path=system_pdb, backend="local")
    wf = PlainMDWorkflow(cfg, backend_name="local")
    run_dir = tmp_path / "runs" / "job"

    assert wf._resolve_work_root(run_dir) == run_dir


def test_resolve_work_root_slurm_prefers_slurm_tmpdir(tmp_path: Path, monkeypatch) -> None:
    system_pdb = _write(tmp_path / "system.pdb", "ATOM\n")
    slurm_tmp = tmp_path / "slurm_tmp"
    slurm_tmp.mkdir(parents=True)
    cfg = PlainMDConfig(system_pdb_path=system_pdb, backend="slurm")
    wf = PlainMDWorkflow(cfg, backend_name="slurm")

    monkeypatch.setenv("SLURM_TMPDIR", str(slurm_tmp))
    monkeypatch.setenv("SLURM_JOB_ID", "123")
    resolved = wf._resolve_work_root(tmp_path / "runs" / "job")

    assert resolved.parent == slurm_tmp
    assert resolved.name.startswith("caddforge_plain_md_")


def test_resolve_work_root_slurm_infers_from_env_pack_python(tmp_path: Path, monkeypatch) -> None:
    system_pdb = _write(tmp_path / "system.pdb", "ATOM\n")
    cfg = PlainMDConfig(system_pdb_path=system_pdb, backend="slurm")
    wf = PlainMDWorkflow(cfg, backend_name="slurm")
    monkeypatch.setenv("SLURM_JOB_ID", "123")
    monkeypatch.delenv("SLURM_TMPDIR", raising=False)
    monkeypatch.delenv("TMPDIR", raising=False)
    scratch_base = tmp_path / "scratch" / "slurm_x"
    fake_python = scratch_base / "caddforge_env" / "bin" / "python"
    _write(fake_python, "#!/bin/sh\n")
    monkeypatch.setattr(plain_md_workflow_mod.sys, "executable", str(fake_python))

    resolved = wf._resolve_work_root(tmp_path / "runs" / "job")

    assert str(resolved).startswith(str(scratch_base / "caddforge_plain_md_"))


def test_run_slurm_mode_runs_in_scratch_copies_back_results_and_cleans_scratch(
    tmp_path: Path,
    monkeypatch,
) -> None:
    system_pdb = _write(tmp_path / "system.pdb", "ATOM\n")
    ligand = _write(tmp_path / "ligand.sdf", "ligand\n")
    run_dir = tmp_path / "runs" / "job_slurm"
    registry = tmp_path / "runs" / "registry.sqlite"
    cfg = PlainMDConfig(
        system_pdb_path=system_pdb,
        molecule_sdf_paths=[ligand],
        run_directory=run_dir,
        registry_path=registry,
        backend="slurm",
    )
    wf = PlainMDWorkflow(cfg, backend_name="slurm")
    scratch = tmp_path / "scratch_area"
    monkeypatch.setenv("SLURM_JOB_ID", "123")
    monkeypatch.setattr(wf, "_resolve_work_root", lambda _run_dir: scratch)

    def fake_execute(output_dir: Path, _stdout_path: Path) -> None:
        assert Path.cwd() == scratch
        _write(output_dir / cfg.trajectory_filename, "xtc")
        _write(output_dir / CHECKPOINT_NAME, "checkpoint")
        _write(output_dir / "final.xml", "<state />")
        _write(output_dir / f"{system_pdb.stem}_prepared.pdb", "prepared")
        _write(output_dir / f"{system_pdb.stem}_minimized.pdb", "minimized")

    monkeypatch.setattr(wf, "_execute_plain_md", fake_execute)

    previous_cwd = Path.cwd()
    job = wf.prepare_job()
    result = wf.run(job)

    assert result.status == JobStatus.COMPLETED
    assert Path.cwd() == previous_cwd
    assert (run_dir / "results" / cfg.output_dir_name / cfg.trajectory_filename).exists()
    assert (run_dir / "results" / cfg.output_dir_name / CHECKPOINT_NAME).exists()
    assert (
        result.paths["prepared_structure"]
        == run_dir / "results" / cfg.output_dir_name / f"{system_pdb.stem}_prepared.pdb"
    )
    assert (
        result.paths["minimized_structure"]
        == run_dir / "results" / cfg.output_dir_name / f"{system_pdb.stem}_minimized.pdb"
    )
    assert not scratch.exists()


def test_run_local_mode_writes_only_results_output_dir(tmp_path: Path, monkeypatch) -> None:
    system_pdb = _write(tmp_path / "system.pdb", "ATOM\n")
    run_dir = tmp_path / "runs" / "job_local"
    registry = tmp_path / "runs" / "registry.sqlite"
    cfg = PlainMDConfig(
        system_pdb_path=system_pdb,
        run_directory=run_dir,
        registry_path=registry,
        backend="local",
    )
    wf = PlainMDWorkflow(cfg, backend_name="local")

    def fake_execute(output_dir: Path, _stdout_path: Path) -> None:
        assert output_dir == run_dir.resolve() / "results" / cfg.output_dir_name
        _write(output_dir / cfg.trajectory_filename, "xtc")
        _write(output_dir / CHECKPOINT_NAME, "checkpoint")
        _write(output_dir / "final.xml", "<state />")
        _write(output_dir / f"{system_pdb.stem}_prepared.pdb", "prepared")
        _write(output_dir / f"{system_pdb.stem}_minimized.pdb", "minimized")

    monkeypatch.setattr(wf, "_execute_plain_md", fake_execute)

    job = wf.prepare_job()
    result = wf.run(job)

    assert result.status == JobStatus.COMPLETED
    assert (run_dir / "results" / cfg.output_dir_name / cfg.trajectory_filename).exists()
    assert (
        result.paths["prepared_structure"]
        == run_dir / "results" / cfg.output_dir_name / f"{system_pdb.stem}_prepared.pdb"
    )
    assert (
        result.paths["minimized_structure"]
        == run_dir / "results" / cfg.output_dir_name / f"{system_pdb.stem}_minimized.pdb"
    )
    summary = (run_dir / "results" / "results.json").read_text(encoding="utf-8")
    assert '"system_preparation_mode": "solvate"' in summary
    assert '"prepared_box_margin": 0.0' in summary
    assert not (run_dir / cfg.output_dir_name).exists()


def test_run_slurm_mode_copies_partial_output_on_failure(tmp_path: Path, monkeypatch) -> None:
    system_pdb = _write(tmp_path / "system.pdb", "ATOM\n")
    run_dir = tmp_path / "runs" / "job_failed"
    registry = tmp_path / "runs" / "registry.sqlite"
    cfg = PlainMDConfig(
        system_pdb_path=system_pdb,
        run_directory=run_dir,
        registry_path=registry,
        backend="slurm",
    )
    wf = PlainMDWorkflow(cfg, backend_name="slurm")
    scratch = tmp_path / "scratch_failure"
    monkeypatch.setenv("SLURM_JOB_ID", "123")
    monkeypatch.setattr(wf, "_resolve_work_root", lambda _run_dir: scratch)

    def fake_execute(output_dir: Path, _stdout_path: Path) -> None:
        assert Path.cwd() == scratch
        _write(output_dir / CHECKPOINT_NAME, "checkpoint")
        raise RuntimeError("mock md failure")

    monkeypatch.setattr(wf, "_execute_plain_md", fake_execute)

    job = wf.prepare_job()
    result = wf.run(job)

    assert result.status == JobStatus.FAILED
    assert (run_dir / "results" / cfg.output_dir_name / CHECKPOINT_NAME).exists()
    assert not scratch.exists()


def test_load_files_accepts_no_molecule_sdfs(tmp_path: Path) -> None:
    system_pdb = _write(tmp_path / "system.pdb", "ATOM\n")
    cfg = PlainMDConfig(system_pdb_path=system_pdb)
    wf = PlainMDWorkflow(cfg)

    class FakePDBFile:
        def __init__(self, path: str) -> None:
            self.path = path

    openmm = {"PDBFile": FakePDBFile, "Molecule": object()}

    pdb, molecules = wf._load_files(openmm)

    assert pdb.path == str(system_pdb.resolve())
    assert molecules == []


def test_load_files_flattens_multiple_sdf_molecules(tmp_path: Path) -> None:
    system_pdb = _write(tmp_path / "system.pdb", "ATOM\n")
    ligand = _write(tmp_path / "ligand.sdf", "ligand\n")
    cofactor = _write(tmp_path / "cofactor.sdf", "cofactor\n")
    cfg = PlainMDConfig(system_pdb_path=system_pdb, molecule_sdf_paths=[ligand, cofactor])
    wf = PlainMDWorkflow(cfg)

    class FakePDBFile:
        def __init__(self, path: str) -> None:
            self.path = path

    class FakeMolecule:
        @staticmethod
        def from_file(path: str):
            if path.endswith("ligand.sdf"):
                return ["ligand-a", "ligand-b"]
            return "cofactor"

    openmm = {"PDBFile": FakePDBFile, "Molecule": FakeMolecule}

    _, molecules = wf._load_files(openmm)

    assert molecules == ["ligand-a", "ligand-b", "cofactor"]


def test_build_force_field_skips_smirnoff_without_molecules(tmp_path: Path) -> None:
    system_pdb = _write(tmp_path / "system.pdb", "ATOM\n")
    cfg = PlainMDConfig(system_pdb_path=system_pdb)
    wf = PlainMDWorkflow(cfg)

    class FakeForceField:
        def __init__(self, *names: str) -> None:
            self.names = names
            self.generators = []

        def registerTemplateGenerator(self, generator) -> None:
            self.generators.append(generator)

    class FakeSMIRNOFFTemplateGenerator:
        def __init__(self, molecules) -> None:
            raise AssertionError("SMIRNOFF should not be built when no molecules are provided")

    openmm = {
        "ForceField": FakeForceField,
        "SMIRNOFFTemplateGenerator": FakeSMIRNOFFTemplateGenerator,
    }

    forcefield = wf._build_force_field(openmm, [])

    assert forcefield.generators == []


def test_build_force_field_registers_all_molecules(tmp_path: Path) -> None:
    system_pdb = _write(tmp_path / "system.pdb", "ATOM\n")
    cfg = PlainMDConfig(system_pdb_path=system_pdb)
    wf = PlainMDWorkflow(cfg)
    captured = {}

    class FakeForceField:
        def __init__(self, *names: str) -> None:
            self.names = names
            self.generators = []

        def registerTemplateGenerator(self, generator) -> None:
            self.generators.append(generator)

    class FakeSMIRNOFFTemplateGenerator:
        def __init__(self, molecules) -> None:
            captured["molecules"] = molecules
            self.generator = "template-generator"

    openmm = {
        "ForceField": FakeForceField,
        "SMIRNOFFTemplateGenerator": FakeSMIRNOFFTemplateGenerator,
    }

    forcefield = wf._build_force_field(openmm, ["ligand", "cofactor"])

    assert captured["molecules"] == ["ligand", "cofactor"]
    assert forcefield.generators == ["template-generator"]


def test_solvent_preparation_mode_adds_hydrogens_and_solvent(tmp_path: Path) -> None:
    system_pdb = _write(tmp_path / "system.pdb", "ATOM\n")
    cfg = PlainMDConfig(system_pdb_path=system_pdb)
    wf = PlainMDWorkflow(cfg)
    pdb = _FakePreparedPDB([_FakeVec3(0.0, 0.0, 0.0)])
    openmm = {
        "Modeller": _FakePreparedModeller,
        "molar": 1.0,
        "nanometer": 1.0,
    }

    modeller = wf._prepare_system(openmm, pdb, forcefield=object())

    assert modeller.add_hydrogens_calls == 1
    assert modeller.add_solvent_calls == 1
    assert wf._prepared_box_lengths_nm is None


def test_prepared_system_mode_skips_hydrogens_solvent_and_sets_snug_box(tmp_path: Path) -> None:
    system_pdb = _write(tmp_path / "system.pdb", "ATOM\n")
    cfg = PlainMDConfig(
        system_pdb_path=system_pdb,
        system_preparation_mode="prepared",
        prepared_box_margin=0.25,
        nonbonded_cutoff=1.0,
    )
    wf = PlainMDWorkflow(cfg)
    pdb = _FakePreparedPDB([
        _FakeVec3(-1.0, 2.0, 3.0),
        _FakeVec3(2.0, 6.0, 8.0),
    ])
    openmm = {
        "Modeller": _FakePreparedModeller,
        "nanometer": 1.0,
        "Vec3": _FakeVec3,
    }

    modeller = wf._prepare_system(openmm, pdb, forcefield=object())

    assert modeller.add_hydrogens_calls == 0
    assert modeller.add_solvent_calls == 0
    assert wf._prepared_box_lengths_nm == [3.5, 4.5, 5.5]
    assert modeller.topology.box_vectors == (
        _FakeVec3(3.5, 0.0, 0.0),
        _FakeVec3(0.0, 4.5, 0.0),
        _FakeVec3(0.0, 0.0, 5.5),
    )
    assert modeller.positions == [
        _FakeVec3(0.25, 0.25, 0.25),
        _FakeVec3(3.25, 4.25, 5.25),
    ]


def test_prepared_system_mode_rejects_cutoff_larger_than_snug_box(tmp_path: Path) -> None:
    system_pdb = _write(tmp_path / "system.pdb", "ATOM\n")
    cfg = PlainMDConfig(
        system_pdb_path=system_pdb,
        system_preparation_mode="prepared",
        nonbonded_cutoff=1.0,
    )
    wf = PlainMDWorkflow(cfg)
    pdb = _FakePreparedPDB([
        _FakeVec3(0.0, 0.0, 0.0),
        _FakeVec3(1.0, 1.0, 1.0),
    ])
    openmm = {
        "Modeller": _FakePreparedModeller,
        "nanometer": 1.0,
        "Vec3": _FakeVec3,
    }

    try:
        wf._prepare_system(openmm, pdb, forcefield=object())
    except RuntimeError as exc:
        assert "Prepared-system snug box is too small" in str(exc)
    else:
        raise AssertionError("Expected snug box cutoff validation to fail")


def test_prepared_system_mode_rejects_empty_positions(tmp_path: Path) -> None:
    system_pdb = _write(tmp_path / "system.pdb", "ATOM\n")
    cfg = PlainMDConfig(system_pdb_path=system_pdb, system_preparation_mode="prepared")
    wf = PlainMDWorkflow(cfg)
    pdb = _FakePreparedPDB([])
    openmm = {
        "Modeller": _FakePreparedModeller,
        "nanometer": 1.0,
        "Vec3": _FakeVec3,
    }

    try:
        wf._prepare_system(openmm, pdb, forcefield=object())
    except RuntimeError as exc:
        assert "at least one atom position" in str(exc)
    else:
        raise AssertionError("Expected empty prepared-system positions to fail")


def test_create_system_uses_isotropic_barostat_by_default(tmp_path: Path) -> None:
    system_pdb = _write(tmp_path / "system.pdb", "ATOM\n")
    cfg = PlainMDConfig(
        system_pdb_path=system_pdb,
        pressure=1.2,
        temperature=310.0,
        nonbonded_cutoff=0.9,
        barostat_frequency=11,
        seed=123,
    )
    wf = PlainMDWorkflow(cfg)
    captured: dict[str, object] = {}
    forcefield = _FakeForceFieldForSystem(captured)
    modeller = _FakePreparedModeller(_FakePreparedTopology(), [])

    system = wf._create_system(_fake_system_openmm(), modeller, forcefield)

    assert len(system.forces) == 1
    barostat = system.forces[0]
    assert isinstance(barostat, _FakeMonteCarloBarostat)
    assert barostat.args == (1.2, 310.0, 11)
    assert barostat.seed == 123
    assert captured["topology"] is modeller.topology
    assert captured["create_system_kwargs"]["nonbondedMethod"] == "PME"
    assert captured["create_system_kwargs"]["nonbondedCutoff"] == 0.9
    assert captured["create_system_kwargs"]["constraints"] == "HBonds"
    assert captured["create_system_kwargs"]["hydrogenMass"] == 1.5


def test_create_system_uses_membrane_barostat_when_configured(tmp_path: Path) -> None:
    system_pdb = _write(tmp_path / "system.pdb", "ATOM\n")
    cfg = PlainMDConfig(
        system_pdb_path=system_pdb,
        barostat="membrane",
        pressure=1.1,
        membrane_surface_tension=0.2,
        temperature=305.0,
        membrane_xy_mode="anisotropic",
        membrane_z_mode="fixed",
        barostat_frequency=17,
        seed=77,
    )
    wf = PlainMDWorkflow(cfg)
    forcefield = _FakeForceFieldForSystem({})
    modeller = _FakePreparedModeller(_FakePreparedTopology(), [])

    system = wf._create_system(_fake_system_openmm(), modeller, forcefield)

    assert len(system.forces) == 1
    barostat = system.forces[0]
    assert isinstance(barostat, _FakeMonteCarloMembraneBarostat)
    assert barostat.args == (
        1.1,
        0.2,
        305.0,
        _FakeMonteCarloMembraneBarostat.XYAnisotropic,
        _FakeMonteCarloMembraneBarostat.ZFixed,
        17,
    )
    assert barostat.seed == 77


def test_membrane_barostat_maps_constant_volume_z_mode(tmp_path: Path) -> None:
    system_pdb = _write(tmp_path / "system.pdb", "ATOM\n")
    cfg = PlainMDConfig(
        system_pdb_path=system_pdb,
        barostat="membrane",
        membrane_z_mode="constant_volume",
    )
    wf = PlainMDWorkflow(cfg)

    barostat = wf._build_barostat(_fake_system_openmm())

    assert barostat.args[4] == _FakeMonteCarloMembraneBarostat.ConstantVolume


def test_total_steps_uses_ns_and_fs(tmp_path: Path) -> None:
    system_pdb = _write(tmp_path / "system.pdb", "ATOM\n")
    cfg = PlainMDConfig(
        system_pdb_path=system_pdb,
        simulation_time_ns=2.0,
        step_size_fs=4,
    )
    wf = PlainMDWorkflow(cfg)

    assert wf._total_steps() == 500000


def test_checkpoint_resume_without_original_trajectory_does_not_append(tmp_path: Path) -> None:
    system_pdb = _write(tmp_path / "system.pdb", "ATOM\n")
    checkpoint = _write(tmp_path / "checkpoint.chk", "checkpoint\n")
    outdir = tmp_path / "output"
    cfg = PlainMDConfig(
        system_pdb_path=system_pdb,
        checkpoint_path=checkpoint,
        simulation_time_ns=0.001,
        step_size_fs=1000,
    )
    wf = PlainMDWorkflow(cfg)
    captured: dict[str, object] = {}

    wf._run_simulation(
        _fake_resume_openmm(captured),
        _FakeResumeSimulation(captured),
        outdir,
        checkpoint=checkpoint,
    )

    assert captured["checkpoint"] == str(checkpoint.resolve())
    assert captured["append"] is False
    assert captured["trajectory"] == str(outdir / cfg.trajectory_filename)
    assert not (outdir / cfg.trajectory_filename).exists()


def test_checkpoint_resume_with_original_trajectory_copies_and_appends(tmp_path: Path) -> None:
    system_pdb = _write(tmp_path / "system.pdb", "ATOM\n")
    checkpoint = _write(tmp_path / "checkpoint.chk", "checkpoint\n")
    original_trajectory = _write(tmp_path / "previous.xtc", "previous trajectory\n")
    outdir = tmp_path / "output"
    cfg = PlainMDConfig(
        system_pdb_path=system_pdb,
        checkpoint_path=checkpoint,
        original_trajectory_path=original_trajectory,
        simulation_time_ns=0.001,
        step_size_fs=1000,
    )
    wf = PlainMDWorkflow(cfg)
    captured: dict[str, object] = {}

    wf._run_simulation(
        _fake_resume_openmm(captured),
        _FakeResumeSimulation(captured),
        outdir,
        checkpoint=checkpoint,
    )

    copied_trajectory = outdir / cfg.trajectory_filename
    assert captured["checkpoint"] == str(checkpoint.resolve())
    assert captured["append"] is True
    assert captured["trajectory"] == str(copied_trajectory)
    assert copied_trajectory.read_text(encoding="utf-8") == "previous trajectory\n"

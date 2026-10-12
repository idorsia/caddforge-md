from __future__ import annotations

from pathlib import Path

from caddforge.core.job import JobStatus

from cadd_md.center_and_align.workflow import CenterAndAlignConfig, CenterAndAlignWorkflow
from cadd_md.tool import CenterAndAlignTool


def _write(path: Path, text: str = "x") -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return path


def test_tool_metadata_points_to_center_and_align_classes(tmp_path: Path) -> None:
    topology = _write(tmp_path / "system.pdb", "ATOM\n")
    trajectory = _write(tmp_path / "traj.xtc", "xtc\n")
    cfg = CenterAndAlignConfig(topology_path=topology, trajectory_path=trajectory)

    assert CenterAndAlignTool.section == "md"
    assert CenterAndAlignTool.name == "center-and-align"
    assert CenterAndAlignTool.config_cls is CenterAndAlignConfig
    assert CenterAndAlignTool.workflow_cls is CenterAndAlignWorkflow
    assert cfg.center_selection == "all"
    assert cfg.keep_selection == "all"
    assert cfg.align_selection is None


def test_config_normalizes_input_paths_to_absolute(tmp_path: Path, monkeypatch) -> None:
    cwd = tmp_path / "submit_cwd"
    cwd.mkdir(parents=True)
    topology = _write(cwd / "system.pdb", "ATOM\n")
    trajectory = _write(cwd / "traj.dcd", "dcd\n")

    monkeypatch.chdir(cwd)
    cfg = CenterAndAlignConfig(topology_path=Path("system.pdb"), trajectory_path=Path("traj.dcd"))

    assert cfg.topology_path == topology.resolve()
    assert cfg.trajectory_path == trajectory.resolve()


def test_config_rejects_path_like_output_filenames(tmp_path: Path) -> None:
    topology = _write(tmp_path / "system.pdb", "ATOM\n")
    trajectory = _write(tmp_path / "traj.xtc", "xtc\n")

    try:
        CenterAndAlignConfig(
            topology_path=topology,
            trajectory_path=trajectory,
            output_trajectory_filename="nested/traj.xtc",
        )
    except Exception as exc:
        assert "output_trajectory_filename must be a filename" in str(exc)
    else:
        raise AssertionError("Expected validation error for path-like output filename")


def test_output_names_derive_from_input_trajectory_suffix(tmp_path: Path) -> None:
    topology = _write(tmp_path / "system.pdb", "ATOM\n")
    trajectory = _write(tmp_path / "production.dcd", "dcd\n")
    cfg = CenterAndAlignConfig(topology_path=topology, trajectory_path=trajectory)
    wf = CenterAndAlignWorkflow(cfg)

    assert wf._output_trajectory_filename() == "production-centered.dcd"
    assert wf._output_structure_filename() == "production-centered.pdb"


def test_output_name_overrides_support_other_formats(tmp_path: Path) -> None:
    topology = _write(tmp_path / "system.pdb", "ATOM\n")
    trajectory = _write(tmp_path / "traj.xtc", "xtc\n")
    cfg = CenterAndAlignConfig(
        topology_path=topology,
        trajectory_path=trajectory,
        output_trajectory_filename="aligned.trr",
        output_structure_filename="aligned.gro",
    )
    wf = CenterAndAlignWorkflow(cfg)

    assert wf._output_trajectory_filename() == "aligned.trr"
    assert wf._output_structure_filename() == "aligned.gro"


def test_select_required_rejects_empty_selection() -> None:
    class EmptyAtoms:
        n_atoms = 0

    class FakeUniverse:
        def select_atoms(self, _selection: str) -> EmptyAtoms:
            return EmptyAtoms()

    try:
        CenterAndAlignWorkflow._select_required(FakeUniverse(), "protein", "align_selection")
    except ValueError as exc:
        assert "selected zero atoms" in str(exc)
    else:
        raise AssertionError("Expected zero-atom selection to fail")


def test_ensure_fragment_topology_adds_empty_bonds_when_missing() -> None:
    class FakeAtoms:
        fragments_available = False

        @property
        def fragments(self) -> list[object]:
            if not self.fragments_available:
                raise AttributeError("AtomGroup.fragments not available; this requires bonds.")
            return []

    class FakeUniverse:
        def __init__(self) -> None:
            self.atoms = FakeAtoms()
            self.added_attrs: list[tuple[str, list[object]]] = []

        def add_TopologyAttr(self, name: str, values: list[object]) -> None:
            self.added_attrs.append((name, values))
            self.atoms.fragments_available = True

    universe = FakeUniverse()

    CenterAndAlignWorkflow._ensure_fragment_topology(universe)

    assert universe.added_attrs == [("bonds", [])]


def test_ensure_fragment_topology_keeps_existing_fragments() -> None:
    class FakeAtoms:
        @property
        def fragments(self) -> list[object]:
            return [object()]

    class FakeUniverse:
        def __init__(self) -> None:
            self.atoms = FakeAtoms()
            self.added_attrs: list[tuple[str, list[object]]] = []

        def add_TopologyAttr(self, name: str, values: list[object]) -> None:
            self.added_attrs.append((name, values))

    universe = FakeUniverse()

    CenterAndAlignWorkflow._ensure_fragment_topology(universe)

    assert universe.added_attrs == []


def test_build_reference_alignment_prepares_fragment_topology_before_transformations(tmp_path: Path) -> None:
    topology = _write(tmp_path / "system.pdb", "ATOM\n")
    trajectory = _write(tmp_path / "traj.xtc", "xtc\n")
    cfg = CenterAndAlignConfig(topology_path=topology, trajectory_path=trajectory, align_selection="protein")
    wf = CenterAndAlignWorkflow(cfg)

    class FakeAtoms:
        def __init__(self, events: list[str]) -> None:
            self.events = events
            self.fragments_available = False

        @property
        def fragments(self) -> list[object]:
            if not self.fragments_available:
                raise AttributeError("AtomGroup.fragments not available; this requires bonds.")
            return []

    class FakeAtomGroup:
        n_atoms = 1

        def __init__(self, selection: str) -> None:
            self.selection = selection

    class FakeTrajectory:
        def __init__(self, events: list[str]) -> None:
            self.events = events
            self.transformations: tuple[object, ...] = ()

        def add_transformations(self, *transformations: object) -> None:
            self.events.append("add_transformations")
            self.transformations = transformations

        def __getitem__(self, _index: int) -> object:
            self.events.append("frame")
            return object()

    class FakeUniverse:
        def __init__(self, *_args: str) -> None:
            self.events: list[str] = []
            self.atoms = FakeAtoms(self.events)
            self.trajectory = FakeTrajectory(self.events)

        def add_TopologyAttr(self, name: str, values: list[object]) -> None:
            self.events.append(f"add_{name}_{len(values)}")
            self.atoms.fragments_available = True

        def select_atoms(self, selection: str) -> FakeAtomGroup:
            self.events.append(f"select_{selection}")
            return FakeAtomGroup(selection)

    class FakeMDA:
        def __init__(self) -> None:
            self.universe: FakeUniverse | None = None

        def Universe(self, *args: str) -> FakeUniverse:  # noqa: N802 - mirrors MDAnalysis API
            self.universe = FakeUniverse(*args)
            return self.universe

    class FakeTransformations:
        @staticmethod
        def unwrap(_atoms: FakeAtomGroup) -> str:
            return "unwrap"

        @staticmethod
        def center_in_box(_atoms: FakeAtomGroup, *, center: str, wrap: bool) -> tuple[str, str, bool]:
            return ("center", center, wrap)

        @staticmethod
        def wrap(_atoms: FakeAtomGroup, *, compound: str) -> tuple[str, str]:
            return ("wrap", compound)

    fake_mda = FakeMDA()

    align_atoms = wf._build_reference_alignment(fake_mda, FakeTransformations)

    assert align_atoms.selection == "protein"
    assert fake_mda.universe is not None
    assert fake_mda.universe.events[:3] == ["add_bonds_0", "select_all", "select_protein"]
    assert fake_mda.universe.trajectory.transformations[0] == "unwrap"


def test_run_slurm_mode_copies_back_results_and_cleans_scratch(tmp_path: Path, monkeypatch) -> None:
    topology = _write(tmp_path / "system.pdb", "ATOM\n")
    trajectory = _write(tmp_path / "traj.dcd", "dcd\n")
    run_dir = tmp_path / "runs" / "job_slurm"
    registry = tmp_path / "runs" / "registry.sqlite"
    cfg = CenterAndAlignConfig(
        topology_path=topology,
        trajectory_path=trajectory,
        output_trajectory_filename="centered.xtc",
        output_structure_filename="centered.pdb",
        run_directory=run_dir,
        registry_path=registry,
        backend="slurm",
    )
    wf = CenterAndAlignWorkflow(cfg, backend_name="slurm")
    scratch = tmp_path / "scratch_area"
    monkeypatch.setenv("SLURM_JOB_ID", "123")
    monkeypatch.setattr(wf, "_resolve_work_root", lambda _run_dir: scratch)

    def fake_process(output_trajectory: Path, output_structure: Path) -> dict[str, int]:
        assert output_trajectory.parent == scratch / cfg.output_dir_name
        _write(output_trajectory, "trajectory")
        _write(output_structure, "structure")
        return {"frames_processed": 3, "atoms_written": 42}

    monkeypatch.setattr(wf, "_process_trajectory", fake_process)

    job = wf.prepare_job()
    result = wf.run(job)

    assert result.status == JobStatus.COMPLETED
    assert result.metrics["frames_processed"] == 3
    assert (run_dir / "results" / cfg.output_dir_name / "centered.xtc").exists()
    assert (run_dir / "results" / cfg.output_dir_name / "centered.pdb").exists()
    assert not scratch.exists()


def test_run_local_mode_writes_only_results_output_dir(tmp_path: Path, monkeypatch) -> None:
    topology = _write(tmp_path / "system.pdb", "ATOM\n")
    trajectory = _write(tmp_path / "traj.xtc", "xtc\n")
    run_dir = tmp_path / "runs" / "job_local"
    registry = tmp_path / "runs" / "registry.sqlite"
    cfg = CenterAndAlignConfig(
        topology_path=topology,
        trajectory_path=trajectory,
        output_trajectory_filename="centered.xtc",
        output_structure_filename="centered.pdb",
        run_directory=run_dir,
        registry_path=registry,
        backend="local",
    )
    wf = CenterAndAlignWorkflow(cfg, backend_name="local")

    def fake_process(output_trajectory: Path, output_structure: Path) -> dict[str, int]:
        assert output_trajectory.parent == run_dir.resolve() / "results" / cfg.output_dir_name
        _write(output_trajectory, "trajectory")
        _write(output_structure, "structure")
        return {"frames_processed": 2, "atoms_written": 10}

    monkeypatch.setattr(wf, "_process_trajectory", fake_process)

    job = wf.prepare_job()
    result = wf.run(job)

    assert result.status == JobStatus.COMPLETED
    assert (run_dir / "results" / cfg.output_dir_name / "centered.xtc").exists()
    assert not (run_dir / cfg.output_dir_name).exists()


def test_run_slurm_mode_copies_partial_output_on_failure(tmp_path: Path, monkeypatch) -> None:
    topology = _write(tmp_path / "system.pdb", "ATOM\n")
    trajectory = _write(tmp_path / "traj.xtc", "xtc\n")
    run_dir = tmp_path / "runs" / "job_failed"
    registry = tmp_path / "runs" / "registry.sqlite"
    cfg = CenterAndAlignConfig(
        topology_path=topology,
        trajectory_path=trajectory,
        run_directory=run_dir,
        registry_path=registry,
        backend="slurm",
    )
    wf = CenterAndAlignWorkflow(cfg, backend_name="slurm")
    scratch = tmp_path / "scratch_failure"
    monkeypatch.setenv("SLURM_JOB_ID", "123")
    monkeypatch.setattr(wf, "_resolve_work_root", lambda _run_dir: scratch)

    def fake_process(output_trajectory: Path, _output_structure: Path) -> dict[str, int]:
        _write(output_trajectory, "partial")
        raise RuntimeError("mock trajectory failure")

    monkeypatch.setattr(wf, "_process_trajectory", fake_process)

    job = wf.prepare_job()
    result = wf.run(job)

    assert result.status == JobStatus.FAILED
    assert (run_dir / "results" / cfg.output_dir_name / "traj-centered.xtc").exists()
    assert not scratch.exists()

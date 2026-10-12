"""Integration tests for the grand representative-selection stage.

Task 8.3. These tests exercise ``cadd_md.grand.selection_stage.run_selection_stage``
against lightweight MDTraj-like fakes so that no real trajectory engine, mdtraj, or
rdkit runtime is required. They assert:

- The stage reuses the shared ``trajectory_common`` helpers rather than local
  re-implementations: ``load_selected_trajectory``, the shared representative-frame
  selector ``cluster_representative_by_coordinates``, and
  ``write_ligand_sdf_from_template`` are all invoked (Requirements 4.6, 10.3, 10.4,
  10.6). Spies are installed on the ``cadd_md.grand.selection_stage`` module namespace
  and delegate to fakes.
- Non-strict ligand export: when template-based ligand SDF export fails *after* a
  representative frame has been selected, the representative complex is still written,
  ``SelectionStageResult.representative_ligand`` is ``None``,
  ``ligand_export_error`` is recorded, and the run does not raise (Requirement 4.4).
- The FAILED-raise path: when no valid representative frame exists (no analysable
  frames, or a trajectory missing the ligand residue / with no protein atoms),
  ``run_selection_stage`` raises ``ValueError`` (Requirement 4.7).
- The selection summary records the selected representative frame index and a
  success/failure status (Requirement 4.5).

Requirements traceability: 4.4, 4.5, 4.6, 4.7, 10.3, 10.4, 10.6.
"""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

import cadd_md.grand.selection_stage as selection_stage
from cadd_md.grand.selection_stage import SelectionStageResult, run_selection_stage
from cadd_md.grand.workflow import GrandConfig
from cadd_md.trajectory_common import write_ghost_water_file

LIGAND_RESNAME = "LIG"

# Atom-index layout used by the fake topology's ``select`` implementation.
_LIGAND_ATOMS = [0, 1, 2, 3]          # resname LIG (includes one hydrogen)
_LIGAND_HEAVY_ATOMS = [0, 1, 2]       # resname LIG and not element H
_PROTEIN_ATOMS = [4, 5, 6, 7]         # protein and not resname LIG


class _FakeAtom:
    def __init__(self, index: int) -> None:
        self.index = index


class _FakeResidue:
    def __init__(self, index: int, *, is_water: bool, atom_indices: list[int]) -> None:
        self.index = index
        self.is_water = is_water
        self._atoms = [_FakeAtom(i) for i in atom_indices]

    @property
    def atoms(self):
        return list(self._atoms)


class _FakeTopology:
    """Minimal MDTraj-like topology: string selections map to atom-index arrays."""

    def __init__(self, residues: list[_FakeResidue], select_map: dict[str, list[int]]) -> None:
        self._residues = residues
        self._select_map = select_map

    @property
    def residues(self):
        return list(self._residues)

    def select(self, selection: str) -> np.ndarray:
        return np.asarray(self._select_map.get(selection, []), dtype=int)


class _FakeOutput:
    """Result of ``atom_slice``; records n_atoms and can write a placeholder PDB."""

    def __init__(self, atom_indices: np.ndarray) -> None:
        self.atom_indices = [int(index) for index in atom_indices]
        self.n_atoms = len(self.atom_indices)

    def save_pdb(self, path: str) -> None:
        lines: list[str] = []
        for serial, atom_index in enumerate(self.atom_indices, start=1):
            if atom_index in _LIGAND_ATOMS:
                atom_name, resname, chain, resseq = f"C{atom_index}", LIGAND_RESNAME, "L", 1
            elif atom_index in _PROTEIN_ATOMS:
                atom_name, resname, chain, resseq = f"C{atom_index}", "ALA", "A", 1
            else:
                atom_name, resname, chain, resseq = "O", "HOH", "W", atom_index
            lines.append(
                f"ATOM  {serial:5d} {atom_name:>4s} {resname:>3s} {chain}{resseq:4d}    "
                f"{0.0:8.3f}{0.0:8.3f}{0.0:8.3f}  1.00  0.00           C\n"
            )
        lines.append("END\n")
        Path(path).write_text("".join(lines), encoding="utf-8")


class _FakeFrame:
    def atom_slice(self, indices: np.ndarray) -> _FakeOutput:
        return _FakeOutput(indices)


class _FakeTrajectory:
    """MDTraj-like trajectory exposing the attributes the stage touches."""

    def __init__(self, *, n_frames: int, topology: _FakeTopology) -> None:
        self.n_frames = n_frames
        self.topology = topology
        # xyz is not consulted because the coordinate selector and SDF export are
        # faked, but provide a sensibly-shaped array for robustness.
        self.xyz = np.zeros((max(n_frames, 1), 32, 3), dtype=float)

    def __getitem__(self, index: int) -> _FakeFrame:
        return _FakeFrame()


def _build_topology(*, include_ligand: bool = True, include_protein: bool = True) -> _FakeTopology:
    """Build a fake topology with a ligand residue, a protein residue, and waters."""

    select_map: dict[str, list[int]] = {
        f"resname {LIGAND_RESNAME}": _LIGAND_ATOMS if include_ligand else [],
        f"resname {LIGAND_RESNAME} and not element H": _LIGAND_HEAVY_ATOMS if include_ligand else [],
        f"protein and not resname {LIGAND_RESNAME}": _PROTEIN_ATOMS if include_protein else [],
    }
    residues = [
        _FakeResidue(0, is_water=False, atom_indices=_PROTEIN_ATOMS),
        _FakeResidue(1, is_water=False, atom_indices=_LIGAND_ATOMS),
        _FakeResidue(10, is_water=True, atom_indices=[8, 9, 10]),
        _FakeResidue(11, is_water=True, atom_indices=[11, 12, 13]),
        _FakeResidue(12, is_water=True, atom_indices=[14, 15, 16]),
    ]
    return _FakeTopology(residues, select_map)


def _make_config(tmp_path: Path) -> GrandConfig:
    """Build a valid GrandConfig backed by placeholder input files in ``tmp_path``."""

    complex_pdb = tmp_path / "complex.pdb"
    complex_pdb.write_text("ATOM      1  CA  ALA A   1       0.000   0.000   0.000  1.00  0.00           C\n", encoding="utf-8")
    ligand_sdf = tmp_path / "ligand.sdf"
    ligand_sdf.write_text("placeholder\n$$$$\n", encoding="utf-8")
    return GrandConfig(
        complex_pdb_path=complex_pdb,
        ligand_template_sdf=ligand_sdf,
        ligand_resname=LIGAND_RESNAME,
        run_directory=tmp_path / "runs",
        registry_path=tmp_path / "registry.sqlite",
    )


def _write_ghost_file(tmp_path: Path) -> Path:
    """Write a real ghost-water file via the shared writer (5 frames)."""

    ghost_path = tmp_path / "ghost_water_state.txt"
    # Frame 2 (the selected original frame) marks residue 11 as an inactive ghost,
    # leaving water residues 10 and 12 active.
    rows: list[set[int]] = [set(), set(), {11}, set(), set()]
    write_ghost_water_file(ghost_path, rows)
    return ghost_path


class _Spy:
    """Callable that records invocations and delegates to a fake implementation."""

    def __init__(self, fake) -> None:
        self._fake = fake
        self.calls: list[tuple[tuple, dict]] = []

    def __call__(self, *args, **kwargs):
        self.calls.append((args, kwargs))
        return self._fake(*args, **kwargs)

    @property
    def call_count(self) -> int:
        return len(self.calls)


def _install_happy_path_spies(monkeypatch, *, trajectory: _FakeTrajectory, ligand_writer):
    """Install spies for the three shared helpers on the stage module namespace.

    Returns a mapping of helper name to its :class:`_Spy` so tests can assert
    invocation. ``load_selected_trajectory`` returns a selected object whose
    trajectory is ``trajectory`` and whose ``original_indices`` map sliced index 1
    to original frame index 2; the coordinate selector deterministically returns
    sliced index 1; ``write_ligand_sdf_from_template`` delegates to ``ligand_writer``.
    """

    def fake_load(topology_path, trajectory_path, selection):
        return SimpleNamespace(
            trajectory=trajectory,
            original_indices=[0, 2, 4],
            original_times_ps=[0.0, 2000.0, 4000.0],
        )

    def fake_cluster(*, trajectory, atom_indices, distance_threshold_nm, **_kwargs):
        return SimpleNamespace(representative_sliced_index=1)

    load_spy = _Spy(fake_load)
    cluster_spy = _Spy(fake_cluster)
    ligand_spy = _Spy(ligand_writer)

    monkeypatch.setattr(selection_stage, "load_selected_trajectory", load_spy)
    monkeypatch.setattr(selection_stage, "cluster_representative_by_coordinates", cluster_spy)
    monkeypatch.setattr(selection_stage, "write_ligand_sdf_from_template", ligand_spy)

    return {
        "load_selected_trajectory": load_spy,
        "cluster_representative_by_coordinates": cluster_spy,
        "write_ligand_sdf_from_template": ligand_spy,
    }


def test_selection_stage_invokes_shared_helpers(tmp_path: Path, monkeypatch) -> None:
    """The stage reuses the shared trajectory helpers (Req 4.6, 10.3, 10.4, 10.6)."""

    config = _make_config(tmp_path)
    ghost_path = _write_ghost_file(tmp_path)
    output_dir = tmp_path / "output"

    trajectory = _FakeTrajectory(n_frames=3, topology=_build_topology())

    def successful_ligand_writer(*, output_sdf: Path, **_kwargs):
        output_sdf.parent.mkdir(parents=True, exist_ok=True)
        output_sdf.write_text("fake ligand sdf\n$$$$\n", encoding="utf-8")

    spies = _install_happy_path_spies(
        monkeypatch, trajectory=trajectory, ligand_writer=successful_ligand_writer
    )

    result = run_selection_stage(
        config,
        topology_path=config.complex_pdb_path,
        trajectory_path=tmp_path / "traj.dcd",
        ghost_water_path=ghost_path,
        output_dir=output_dir,
    )

    # Each shared helper must be invoked exactly once (single source of truth).
    assert spies["load_selected_trajectory"].call_count == 1
    assert spies["cluster_representative_by_coordinates"].call_count == 1
    assert spies["write_ligand_sdf_from_template"].call_count == 1

    # The shared coordinate selector receives the loaded trajectory (delegation).
    _, cluster_kwargs = spies["cluster_representative_by_coordinates"].calls[0]
    assert cluster_kwargs["trajectory"] is trajectory

    # The representative complex and template-corrected ligand are both written.
    assert result.representative_complex.exists()
    complex_lines = result.representative_complex.read_text(encoding="utf-8").splitlines()
    ligand_lines = [line for line in complex_lines if line[17:20].strip() == LIGAND_RESNAME]
    assert ligand_lines
    assert all(line.startswith("HETATM") for line in ligand_lines)
    assert result.representative_ligand is not None and result.representative_ligand.exists()
    assert result.ligand_export_error is None
    assert result.selection_succeeded is True
    # Sliced index 1 maps to original frame index 2 via original_indices.
    assert result.representative_frame_index == 2


def test_non_strict_ligand_export_failure_still_writes_complex(tmp_path: Path, monkeypatch) -> None:
    """Ligand-export failure after frame selection is non-strict (Req 4.4)."""

    config = _make_config(tmp_path)
    ghost_path = _write_ghost_file(tmp_path)
    output_dir = tmp_path / "output"

    trajectory = _FakeTrajectory(n_frames=3, topology=_build_topology())

    def failing_ligand_writer(**_kwargs):
        raise RuntimeError("template atom-count mismatch")

    _install_happy_path_spies(monkeypatch, trajectory=trajectory, ligand_writer=failing_ligand_writer)

    # The run must NOT raise despite the ligand-export failure.
    result = run_selection_stage(
        config,
        topology_path=config.complex_pdb_path,
        trajectory_path=tmp_path / "traj.dcd",
        ghost_water_path=ghost_path,
        output_dir=output_dir,
    )

    assert isinstance(result, SelectionStageResult)
    # The representative complex is still written.
    assert result.representative_complex.exists()
    # No representative ligand, and the export error is recorded.
    assert result.representative_ligand is None
    assert result.ligand_export_error is not None
    assert "template atom-count mismatch" in result.ligand_export_error


def test_summary_records_frame_index_and_status(tmp_path: Path, monkeypatch) -> None:
    """The selection summary records the frame index and a status (Req 4.5)."""

    config = _make_config(tmp_path)
    ghost_path = _write_ghost_file(tmp_path)
    output_dir = tmp_path / "output"

    trajectory = _FakeTrajectory(n_frames=3, topology=_build_topology())

    def successful_ligand_writer(*, output_sdf: Path, **_kwargs):
        output_sdf.parent.mkdir(parents=True, exist_ok=True)
        output_sdf.write_text("fake ligand sdf\n$$$$\n", encoding="utf-8")

    _install_happy_path_spies(
        monkeypatch, trajectory=trajectory, ligand_writer=successful_ligand_writer
    )

    result = run_selection_stage(
        config,
        topology_path=config.complex_pdb_path,
        trajectory_path=tmp_path / "traj.dcd",
        ghost_water_path=ghost_path,
        output_dir=output_dir,
    )

    summary_path = output_dir / config.selection_summary_filename
    assert summary_path.exists()
    assert result.summary_path == summary_path

    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    # Records the selected representative frame index (Req 4.5).
    assert summary["representative_frame_index"] == 2
    assert summary["representative_frame_index"] == result.representative_frame_index
    # Records a selection status indicating success/failure (Req 4.5).
    assert summary["selection_status"] == "succeeded"
    assert summary["selection_succeeded"] is True


def test_run_raises_when_no_analysable_frames(tmp_path: Path, monkeypatch) -> None:
    """A trajectory with zero analysable frames raises ValueError (Req 4.7)."""

    config = _make_config(tmp_path)
    ghost_path = _write_ghost_file(tmp_path)

    empty_trajectory = _FakeTrajectory(n_frames=0, topology=_build_topology())

    def fake_load(topology_path, trajectory_path, selection):
        return SimpleNamespace(trajectory=empty_trajectory, original_indices=[], original_times_ps=[])

    monkeypatch.setattr(selection_stage, "load_selected_trajectory", _Spy(fake_load))

    with pytest.raises(ValueError):
        run_selection_stage(
            config,
            topology_path=config.complex_pdb_path,
            trajectory_path=tmp_path / "traj.dcd",
            ghost_water_path=ghost_path,
            output_dir=tmp_path / "output",
        )


def test_run_raises_when_no_protein_atoms(tmp_path: Path, monkeypatch) -> None:
    """A frame missing protein atoms yields no valid representative frame (Req 4.7)."""

    config = _make_config(tmp_path)
    ghost_path = _write_ghost_file(tmp_path)

    # Ligand present but no protein atoms -> protein_atom_indices raises -> FAILED.
    topology = _build_topology(include_ligand=True, include_protein=False)
    trajectory = _FakeTrajectory(n_frames=3, topology=topology)

    def fake_load(topology_path, trajectory_path, selection):
        return SimpleNamespace(
            trajectory=trajectory, original_indices=[0, 2, 4], original_times_ps=[0.0, 2000.0, 4000.0]
        )

    monkeypatch.setattr(selection_stage, "load_selected_trajectory", _Spy(fake_load))

    with pytest.raises(ValueError):
        run_selection_stage(
            config,
            topology_path=config.complex_pdb_path,
            trajectory_path=tmp_path / "traj.dcd",
            ghost_water_path=ghost_path,
            output_dir=tmp_path / "output",
        )

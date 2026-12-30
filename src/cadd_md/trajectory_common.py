"""Shared helpers for MD trajectory post-processing tools."""

from __future__ import annotations

import contextlib
import errno
import json
import logging
import os
import shutil
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterator, Sequence

import numpy as np
from pydantic import BaseModel, Field, model_validator

from caddforge.core.job import Job
from caddforge.core.runtime_context import RuntimeContext, context_from_job

logger = logging.getLogger(__name__)


class FrameSlice(BaseModel):
    """Python-style frame slice configuration."""

    start: int | None = Field(default=None, description="Inclusive start frame index.")
    stop: int | None = Field(default=None, description="Exclusive stop frame index.")
    step: int | None = Field(default=None, description="Slice step.")

    @model_validator(mode="after")
    def _validate_step(self) -> "FrameSlice":
        if self.step == 0:
            raise ValueError("frame_slice.step must not be 0.")
        return self


@dataclass(frozen=True)
class FrameSelection:
    """Resolved frame-selection request."""

    frame_index: int | None = None
    last_ns: float | None = None
    frame_slice: FrameSlice | None = None


@dataclass(frozen=True)
class SelectedTrajectory:
    """Trajectory plus provenance for selected frames."""

    trajectory: Any
    original_indices: list[int]
    original_times_ps: list[float | None]
    known_clock: bool = True


@dataclass(frozen=True)
class ClusterRepresentative:
    """One selected cluster and its medoid, using trajectory frame indices."""

    cluster_label: int
    members: list[int]
    representative_sliced_index: int


@dataclass(frozen=True)
class ClusterSummary:
    """Representative-frame clustering result."""

    labels: list[int]
    cluster_sizes: dict[int, int]
    largest_cluster_label: int
    largest_cluster_members: list[int]
    representative_sliced_index: int
    representatives: list[ClusterRepresentative] = field(default_factory=list)


def validate_exactly_one_frame_selector(
    *,
    frame_index: int | None = None,
    last_ns: float | None = None,
    frame_slice: FrameSlice | None = None,
) -> None:
    """Validate that exactly one supported frame-selection mode is set."""

    selectors = [frame_index is not None, last_ns is not None, frame_slice is not None]
    if sum(selectors) != 1:
        raise ValueError("Configure exactly one of frame_index, last_ns, or frame_slice.")


def validate_exactly_one_cluster_selector(*, last_ns: float | None = None, frame_slice: FrameSlice | None = None) -> None:
    """Validate clustering frame-selection modes."""

    if (last_ns is None) == (frame_slice is None):
        raise ValueError("Configure exactly one of last_ns or frame_slice.")


def resolve_frame_indices(selection: FrameSelection, times_ps: list[float] | np.ndarray, n_frames: int, *, tolerance_ps: float = 0.0) -> list[int]:
    """Resolve a frame-selection request into concrete trajectory indices."""

    if n_frames <= 0:
        raise ValueError("Trajectory contains no frames.")
    if selection.frame_index is not None:
        if selection.frame_index < 0 or selection.frame_index >= n_frames:
            raise ValueError(f"frame_index {selection.frame_index} is outside trajectory frame range 0..{n_frames - 1}.")
        return [selection.frame_index]
    if selection.last_ns is not None:
        if selection.last_ns <= 0:
            raise ValueError("last_ns must be greater than 0.")
        time_array = np.asarray(times_ps, dtype=float)
        if time_array.size != n_frames:
            raise ValueError("Trajectory time array length does not match frame count.")
        if not np.all(np.isfinite(time_array)) or np.any(np.diff(time_array)<=0):
            raise ValueError("last_ns requires a finite increasing physical clock")
        cutoff_ps = float(time_array[-1]) - selection.last_ns * 1000.0
        indices = np.where(time_array >= cutoff_ps - tolerance_ps)[0].astype(int).tolist()
        if not indices:
            raise ValueError(f"last_ns={selection.last_ns} selected no frames.")
        return indices
    if selection.frame_slice is not None:
        slc = selection.frame_slice
        indices = list(range(*slice(slc.start, slc.stop, slc.step).indices(n_frames)))
        if not indices:
            raise ValueError(f"frame_slice {slc.model_dump()} selected no frames.")
        return indices
    raise ValueError("No frame-selection mode configured.")


def load_selected_trajectory(topology_path: Path | Any, trajectory_path: Path, selection: FrameSelection, *, clock: list[dict[str,Any]] | None = None) -> SelectedTrajectory:
    """Load and slice a trajectory with MDTraj."""

    try:
        import mdtraj as md
    except Exception as exc:  # noqa: BLE001
        raise RuntimeError("trajectory tools require mdtraj in the runtime environment.") from exc

    topology = str(topology_path) if isinstance(topology_path, (str, Path)) else topology_path
    if isinstance(topology,str) and topology.endswith(".json"):
        from .trajectory_metadata import load_topology
        topology=load_topology(Path(topology))
    trajectory = md.load(str(trajectory_path), top=topology)
    from .frame_clock import restore_time
    if clock:
        times = []
        for segment in clock:
            if len(times) != segment["first_frame"]:
                raise ValueError("Incomplete producer clock")
            times.extend(segment["first_time_ps"] + i * segment["interval_ps"]
                         for i in range(segment["stop_frame"] - segment["first_frame"]))
        if len(times) != trajectory.n_frames:
            raise ValueError("Producer clock length mismatch")
        trajectory.time = np.asarray(times)
    else:
        restore_time(trajectory, trajectory_path)
    # CHARMM stores the integration step in float32. Bound cutoff error
    # by duration, independent of the absolute start of the trajectory.
    tolerance = (selection.last_ns or 0) * 1000 * float(np.finfo(np.float32).eps) if trajectory_path.suffix.lower() == ".dcd" else 0.0
    indices = resolve_frame_indices(selection, trajectory.time, int(trajectory.n_frames), tolerance_ps=tolerance)
    selected = trajectory[indices]
    times_ps = [float(trajectory.time[index]) for index in indices]
    known = bool(np.all(np.isfinite(trajectory.time)) and np.all(np.diff(trajectory.time) > 0))
    return SelectedTrajectory(trajectory=selected, original_indices=indices, original_times_ps=times_ps if known else [None] * len(indices), known_clock=known)


def protein_atom_indices(trajectory: Any, ligand_resname: str | None) -> np.ndarray:
    """Return protein atom indices, excluding ligand residue when supplied."""

    selection = "protein"
    if ligand_resname:
        selection = f"protein and not resname {ligand_resname}"
    indices = trajectory.topology.select(selection)
    # MDTraj's protein keyword excludes some explicit Amber protonation states.
    # A lossless topology must keep those names without dropping their atoms.
    variants = {"ASH", "GLH", "HID", "HIE", "HIP", "HIN", "LYN", "CYM", "CYX", "ACE", "NME"}
    variant_indices = [atom.index for residue in getattr(trajectory.topology, "residues", ())
                       if getattr(residue, "name", None) in variants and residue.name != ligand_resname
                       for atom in residue.atoms]
    if variant_indices:
        indices = np.unique(np.concatenate([indices, np.asarray(variant_indices, dtype=int)]))
    if len(indices) == 0:
        raise ValueError(f"Protein selection selected zero atoms: {selection!r}")
    return indices


def ligand_atom_indices(trajectory: Any, ligand_resname: str, *, heavy_only: bool = False) -> np.ndarray:
    """Return ligand atom indices by residue name."""

    suffix = " and not element H" if heavy_only else ""
    selection = f"resname {ligand_resname}{suffix}"
    indices = trajectory.topology.select(selection)
    if len(indices) == 0:
        raise ValueError(f"Ligand selection selected zero atoms: {selection!r}")
    return indices


def write_ligand_sdf_from_template(
    *,
    trajectory: Any,
    frame_index: int,
    ligand_indices: np.ndarray,
    template_sdf: Path,
    output_sdf: Path,
    template_atom_mapping: dict[int, int] | None = None,
    template_sha256: str | None = None,
) -> None:
    """Write one ligand SDF by transferring trajectory coordinates onto a template molecule."""

    try:
        from rdkit import Chem
        from rdkit.Geometry import Point3D
    except Exception as exc:  # noqa: BLE001
        raise RuntimeError("ligand SDF export requires rdkit in the runtime environment.") from exc

    supplier = Chem.SDMolSupplier(str(template_sdf), removeHs=False)
    lig_mol = supplier[0] if len(supplier) else None
    if lig_mol is None:
        raise ValueError(f"Could not read ligand template SDF: {template_sdf}")
    if lig_mol.GetNumAtoms() != len(ligand_indices):
        raise ValueError(
            f"Atom count mismatch: template has {lig_mol.GetNumAtoms()} atoms, "
            f"trajectory selection has {len(ligand_indices)} atoms. "
            "Make sure hydrogens and atom order match."
        )

    if template_sha256 is not None:
        from .structure_contract import sha256_file

        if sha256_file(template_sdf) != template_sha256:
            raise ValueError("Ligand template checksum differs from the sampled chemistry")
    positional = template_atom_mapping is None
    if positional:
        if len({trajectory.topology.atom(int(i)).residue.index for i in ligand_indices}) != 1:
            raise ValueError("Select exactly one ligand residue for positional export")
        template_atom_mapping = {int(i): j for j, i in enumerate(ligand_indices)}
    if template_atom_mapping is not None:
        if set(template_atom_mapping) != set(map(int, ligand_indices)) or set(template_atom_mapping.values()) != set(range(lig_mol.GetNumAtoms())):
            raise ValueError("Ligand export requires a complete bijective atom mapping")
        for index, template_index in template_atom_mapping.items():
            if trajectory.topology.atom(index).element.symbol != lig_mol.GetAtomWithIdx(template_index).GetSymbol():
                raise ValueError("Ligand export atom mapping contradicts elemental identity")
        observed_bonds = {frozenset((template_atom_mapping[a.index], template_atom_mapping[b.index]))
                          for a, b in trajectory.topology.bonds if a.index in template_atom_mapping and b.index in template_atom_mapping}
        expected_bonds = {frozenset((b.GetBeginAtomIdx(), b.GetEndAtomIdx())) for b in lig_mol.GetBonds()}
        if (observed_bonds or not positional) and observed_bonds != expected_bonds:
            raise ValueError("Ligand export atom mapping contradicts the molecular graph")
        ligand_indices = np.array(sorted(template_atom_mapping, key=template_atom_mapping.get), dtype=int)
    coords_angstrom = trajectory.xyz[frame_index, ligand_indices, :] * 10.0
    conformer = Chem.Conformer(lig_mol.GetNumAtoms())
    for atom_index, xyz in enumerate(coords_angstrom):
        conformer.SetAtomPosition(atom_index, Point3D(float(xyz[0]), float(xyz[1]), float(xyz[2])))

    lig_mol.RemoveAllConformers()
    lig_mol.AddConformer(conformer, assignId=True)
    from .ligand_chemistry import validate_ligand_stereochemistry

    validate_ligand_stereochemistry(lig_mol)
    output_sdf.parent.mkdir(parents=True, exist_ok=True)
    writer = Chem.SDWriter(str(output_sdf))
    try:
        writer.write(lig_mol)
    finally:
        writer.close()


def cluster_representative_by_coordinates(
    *,
    trajectory: Any,
    atom_indices: np.ndarray,
    distance_threshold_nm: float,
    candidate_frames: Sequence[int] | None = None,
    n_representatives: int = 1,
) -> ClusterSummary:
    """Cluster selected coordinates and choose medoids of the largest clusters.

    This is the single shared coordinate-based representative-frame selector used by
    every trajectory tool: given a trajectory, a set of atom indices, and a distance
    threshold, it clusters the candidate frames by the geometry of the selected atoms
    and returns up to n_representatives medoids in decreasing cluster population order.
    Singular result fields retain the largest cluster representative.

    Args:
        trajectory: An MDTraj-like trajectory exposing ``n_frames`` and ``xyz``.
        atom_indices: Atom indices whose coordinates drive the clustering.
        distance_threshold_nm: Agglomerative-clustering distance threshold (must be > 0).
        n_representatives: Maximum number of largest-cluster medoids to select.
            Population ties use ascending labels; medoid ties use candidate order.
            Existing singular summary fields always describe the first cluster.
        candidate_frames: Optional explicit subset of trajectory frame indices to
            consider. When ``None`` (the default) every trajectory frame is a candidate
            and behavior is unchanged. When provided, clustering and representative
            selection are restricted to those frames, and every returned frame index
            (``largest_cluster_members`` and ``representative_sliced_index``) is a
            trajectory frame index drawn from ``candidate_frames`` while ``labels``
            aligns positionally with ``candidate_frames``.

    Returns:
        A :class:`ClusterSummary` describing the clustering and the chosen representative
        trajectory frame index.
    """

    if type(n_representatives) is not int or n_representatives < 1:
        raise ValueError("n_representatives must be a positive integer.")
    if distance_threshold_nm <= 0:
        raise ValueError("distance_threshold_nm must be greater than 0.")
    if len(atom_indices) == 0:
        raise ValueError("Cannot cluster with zero selected atoms.")
    n_frames = int(trajectory.n_frames)
    if n_frames <= 0:
        raise ValueError("Cannot cluster an empty trajectory.")

    if candidate_frames is None:
        frames = list(range(n_frames))
    else:
        frames = [int(frame) for frame in candidate_frames]
        if not frames:
            raise ValueError("candidate_frames must contain at least one frame index.")
        for frame in frames:
            if frame < 0 or frame >= n_frames:
                raise ValueError(f"candidate frame index {frame} is outside trajectory frame range 0..{n_frames - 1}.")

    if len(frames) == 1:
        only_frame = frames[0]
        return ClusterSummary(
            labels=[0],
            cluster_sizes={0: 1},
            largest_cluster_label=0,
            largest_cluster_members=[only_frame],
            representative_sliced_index=only_frame,
            representatives=[ClusterRepresentative(0, [only_frame], only_frame)],
        )

    from sklearn.cluster import AgglomerativeClustering
    from sklearn.metrics import pairwise_distances

    coords = trajectory.xyz[frames][:, atom_indices, :]
    flattened = coords.reshape(len(frames), -1)
    distances = pairwise_distances(flattened, metric="euclidean") / np.sqrt(len(atom_indices))

    try:
        model = AgglomerativeClustering(
            n_clusters=None,
            metric="precomputed",
            linkage="complete",
            distance_threshold=distance_threshold_nm,
        )
    except TypeError:
        model = AgglomerativeClustering(
            n_clusters=None,
            affinity="precomputed",  # type: ignore[call-arg]
            linkage="complete",
            distance_threshold=distance_threshold_nm,
        )
    labels_array = model.fit_predict(distances)
    labels = [int(label) for label in labels_array]
    cluster_ids = sorted(set(labels))
    cluster_sizes = {cluster_id: int(np.sum(labels_array == cluster_id)) for cluster_id in cluster_ids}
    ranked_labels = sorted(cluster_sizes, key=lambda label: (-cluster_sizes[label], label))
    representatives = []
    for label in ranked_labels[:n_representatives]:
        member_positions = np.where(labels_array == label)[0].astype(int)
        cluster_distances = distances[np.ix_(member_positions, member_positions)]
        medoid_local = int(np.argmin(cluster_distances.mean(axis=1)))
        members = [int(frames[position]) for position in member_positions.tolist()]
        representative = int(frames[int(member_positions[medoid_local])])
        representatives.append(ClusterRepresentative(label, members, representative))
    first = representatives[0]
    return ClusterSummary(
        labels=labels,
        cluster_sizes=cluster_sizes,
        largest_cluster_label=first.cluster_label,
        largest_cluster_members=first.members,
        representative_sliced_index=first.representative_sliced_index,
        representatives=representatives,
    )


def write_ghost_water_file(path: Path, rows: list[set[int]]) -> None:
    """Write a ghost-water state file, one row per trajectory frame.

    The file format is newline-delimited with exactly one row per frame. Each row
    is a comma-separated list of the zero-based residue indices of the inactive
    ghost waters for that frame, written in ascending order for a deterministic,
    round-trippable representation. A frame with no ghost waters is written as an
    empty (blank) line so that the row/frame correspondence is preserved.

    Args:
        path: Destination file path. Parent directories are created if needed.
        rows: One set of zero-based ghost-water residue indices per trajectory
            frame. An empty set denotes a frame with no inactive ghost waters.

    Raises:
        ValueError: If any residue index is negative.
    """

    path.parent.mkdir(parents=True, exist_ok=True)
    lines: list[str] = []
    for frame_index, row in enumerate(rows):
        for index in row:
            if index < 0:
                raise ValueError(
                    f"Ghost residue index {index} on row {frame_index} is negative; "
                    "residue indices must be zero-based and non-negative."
                )
        lines.append(",".join(str(index) for index in sorted(row)))
    path.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")


def read_ghost_water_file(path: Path) -> list[set[int]]:
    """Read a ghost-water state file into one residue-index set per frame.

    This is the single shared, robust parser for the ghost-water file format used
    by every stage and test. It preserves empty rows (a blank line becomes an empty
    set), tolerates surrounding whitespace, and ignores empty comma-separated
    tokens. It rejects rows whose indices cannot be parsed as integers, rows that
    contain a duplicate residue index, and negative residue indices, raising a clear
    error that names the offending line and the specific problem.

    Args:
        path: Path to the ghost-water state file to read.

    Returns:
        One set of zero-based ghost-water residue indices per file row, in file
        order, so that ``len(result)`` equals the number of rows in the file.

    Raises:
        ValueError: If a row cannot be parsed as comma-separated integers, contains
            a duplicate residue index, or contains a negative residue index.
    """

    rows: list[set[int]] = []
    with Path(path).open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            stripped = line.strip()
            if not stripped:
                rows.append(set())
                continue
            try:
                parsed = [int(token.strip()) for token in stripped.split(",") if token.strip()]
            except ValueError as exc:
                raise ValueError(
                    f"Could not parse ghost residue indices on line {line_number} of {path}."
                ) from exc
            if len(parsed) != len(set(parsed)):
                raise ValueError(
                    f"Duplicate ghost residue indices on line {line_number} of {path}."
                )
            negative = [index for index in parsed if index < 0]
            if negative:
                raise ValueError(
                    f"Negative ghost residue indices {sorted(negative)} on line "
                    f"{line_number} of {path}; residue indices must be non-negative."
                )
            rows.append(set(parsed))
    return rows


def validate_ghost_rows_match_frames(rows: list[set[int]], n_frames: int) -> None:
    """Validate that the ghost-water rows are frame-aligned with the trajectory.

    The ghost-water file must contain exactly one row per trajectory frame. This
    check rejects any mismatch between the number of ghost rows and the number of
    trajectory frames with a clear error naming both counts.

    Args:
        rows: The ghost-water rows, one set of residue indices per frame.
        n_frames: The number of frames in the associated trajectory.

    Raises:
        ValueError: If the number of ghost rows differs from ``n_frames``.
    """

    if len(rows) != n_frames:
        raise ValueError(
            "Ghost-water file and trajectory are not frame-aligned: "
            f"ghost rows={len(rows)}, trajectory frames={n_frames}."
        )


def write_json(path: Path, payload: dict[str, Any]) -> None:
    """Write JSON with Path-safe defaults."""

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")


class TrajectoryWorkflowMixin:
    """Shared run-directory and scratch helpers for trajectory workflows."""

    config: Any
    tool_name: str

    def _default_run_directory(self, job_id: str) -> Path:
        if self.config.run_directory:
            return Path(self.config.run_directory)
        from caddforge.core.execution import default_run_directory

        return default_run_directory("runs", job_id)

    def _write_config(self, run_dir: Path) -> None:
        write_json(run_dir / "config.json", self.config.model_dump())

    def _resolve_output_dirs(self, work_root: Path, run_dir: Path, results_dir: Path) -> tuple[Path, Path]:
        output_dir = results_dir / self.config.output_dir_name
        if work_root == run_dir:
            return output_dir, output_dir
        return work_root / self.config.output_dir_name, output_dir

    def _resolve_work_root(self, run_dir: Path, context: RuntimeContext | None = None) -> Path:
        context = context or context_from_job(Job(id=f"{self.tool_name}-runtime", tool_name=self.tool_name, run_directory=run_dir))
        if not context.allocated_runtime:
            return run_dir
        safe_name = self.tool_name.replace("-", "_")
        return context.scratch_subdir(f"caddforge_{safe_name}_{run_dir.name}")

    @contextlib.contextmanager
    def _temporary_cwd(self, cwd: Path) -> Iterator[None]:
        previous = Path.cwd()
        cwd.mkdir(parents=True, exist_ok=True)
        os.chdir(cwd)
        try:
            yield
        finally:
            os.chdir(previous)

    def _copytree_with_metadata_fallback(self, source_dir: Path, target_dir: Path) -> None:
        try:
            shutil.copytree(source_dir, target_dir)
            return
        except shutil.Error as exc:
            if not self._is_permission_copy_error(exc):
                raise
            logger.warning("Metadata-preserving copy failed for %s -> %s; retrying without metadata copy.", source_dir, target_dir)
        except OSError as exc:
            if exc.errno != errno.EPERM:
                raise
            logger.warning("Metadata-preserving copy failed for %s -> %s (EPERM); retrying without metadata copy.", source_dir, target_dir)

        if target_dir.exists():
            shutil.rmtree(target_dir, ignore_errors=True)
        self._copytree_without_metadata(source_dir, target_dir)

    def _copy_partial_output(self, source_dir: Path, target_dir: Path) -> bool:
        if not source_dir.exists() or not any(source_dir.rglob("*")):
            return False
        if source_dir.resolve() == target_dir.resolve():
            return True
        if target_dir.exists():
            shutil.rmtree(target_dir, ignore_errors=True)
        try:
            self._copytree_with_metadata_fallback(source_dir, target_dir)
        except Exception:
            logger.exception("Failed to copy partial %s output from %s to %s", self.tool_name, source_dir, target_dir)
            return False
        return True

    @staticmethod
    def _is_permission_copy_error(exc: shutil.Error) -> bool:
        for err in exc.args[0]:
            if len(err) >= 3 and "Operation not permitted" in str(err[2]):
                return True
        return False

    @staticmethod
    def _copytree_without_metadata(source_dir: Path, target_dir: Path) -> None:
        target_dir.mkdir(parents=True, exist_ok=False)
        for path in source_dir.rglob("*"):
            rel_path = path.relative_to(source_dir)
            target = target_dir / rel_path
            if path.is_dir():
                target.mkdir(parents=True, exist_ok=True)
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(path, target)

    @staticmethod
    def _append_stdout_message(stdout_path: Path, message: str) -> None:
        stdout_path.parent.mkdir(parents=True, exist_ok=True)
        with stdout_path.open("a", encoding="utf-8") as handle:
            handle.write(message)
            handle.write("\n")

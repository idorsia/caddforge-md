"""Pose-manifest rows, ligand poses and receptor structures for complex clustering.

Rows come from any producer that follows the CADDForge pose-manifest convention:
``pose_id``, a coordinate-bearing ``pose_file`` with a one-based
``source_record_index`` and the matching ``receptor_file``. Paths are explicit
manifest values (relative ones resolve against the manifest directory); no file
naming conventions are inferred.
"""

from __future__ import annotations

import csv
import gzip
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from caddforge.core.molecule_files import iter_sdf_records

from .config import ResidueKey

logger = logging.getLogger(__name__)

REQUIRED_COLUMNS = ("pose_id", "pose_file", "source_record_index", "receptor_file")
#: Upstream outcomes that make a row unsuitable for clustering (reported, not failed).
REJECTED_QC_CLASSES = frozenset({"fatal", "not_assessed"})
BACKBONE_ATOMS = frozenset({"N", "CA", "C", "O", "OXT"})
STRUCTURE_SUFFIXES = (".pdb", ".ent", ".cif", ".mmcif")


class PoseInputError(ValueError):
    """A pose or its receptor cannot be processed (recorded as an exclusion)."""


@dataclass(frozen=True)
class PoseRow:
    """One manifest row with resolved paths."""

    pose_id: str
    manifest: Path
    row: dict[str, str]
    group_values: tuple[str, ...]
    pose_file: Path
    record_index: int
    receptor_file: Path
    complex_file: Path | None
    input_rejection: str | None


@dataclass(frozen=True)
class LigandPose:
    """Heavy-atom ligand graph and coordinates of one pose."""

    record: str
    coordinates: np.ndarray  # (n, 3), heavy atoms in file order
    elements: tuple[str, ...]
    formal_charges: tuple[int, ...]
    #: RDKit Mol of heavy atoms with single bonds; each atom's isotope label is its
    #: hydrogen count + 1. Element, hydrogen count and connectivity distinguish
    #: =CH2 from -CH3 while keeping resonance-equivalent atoms (carboxylate,
    #: amidinium, nitro oxygens/nitrogens) symmetric and Kekulé-independent.
    skeleton: Any
    hydrophobic: tuple[bool, ...]

    def graph_key(self) -> str:
        """Canonical identity of the labelled graph (used to find the group's majority graph)."""
        from rdkit import Chem

        return Chem.MolToSmiles(self.skeleton, canonical=True)


@dataclass
class Residue:
    """One amino-acid residue with heavy-atom coordinates by atom name."""

    name: str
    atoms: dict[str, np.ndarray]
    elements: dict[str, str]


@dataclass
class Receptor:
    """Polymer amino-acid residues of a receptor, heavy atoms only."""

    path: Path
    residues: dict[ResidueKey, Residue]
    chains: dict[str, list[ResidueKey]]
    atom_coordinates: np.ndarray = field(repr=False)
    atom_residues: list[ResidueKey] = field(repr=False)
    atom_names: list[str] = field(repr=False)
    _tree: Any = field(default=None, repr=False)

    def tree(self):
        """KD-tree over all heavy atoms (built on first use)."""
        if self._tree is None:
            from scipy.spatial import cKDTree

            self._tree = cKDTree(self.atom_coordinates)
        return self._tree


def read_manifests(
    paths: list[Path], group_by: list[str]
) -> tuple[list[PoseRow], list[str]]:
    """Read every manifest, validate columns and resolve paths.

    Returns:
        tuple: Rows in input order and the union of input columns (first-seen order).

    Raises:
        ValueError: Missing columns, duplicate pose ids or invalid record indices.
    """
    rows: list[PoseRow] = []
    columns: list[str] = []
    seen: dict[str, Path] = {}
    for manifest in paths:
        if not manifest.is_file():
            raise ValueError(f"Pose manifest not found: {manifest}")
        opener = gzip.open if manifest.name.lower().endswith(".gz") else open
        with opener(manifest, "rt", newline="", encoding="utf-8") as handle:
            reader = csv.DictReader(handle)
            fieldnames = list(reader.fieldnames or [])
            missing = [name for name in (*REQUIRED_COLUMNS, *group_by) if name not in fieldnames]
            if missing:
                raise ValueError(f"Pose manifest {manifest} lacks required columns: {', '.join(missing)}")
            columns.extend(name for name in fieldnames if name not in columns)
            for line, raw in enumerate(reader, start=2):
                row = {key: (value or "").strip() for key, value in raw.items() if key is not None}
                pose_id = row["pose_id"]
                if not pose_id:
                    raise ValueError(f"{manifest}:{line}: empty pose_id")
                if pose_id in seen:
                    raise ValueError(f"Duplicate pose_id {pose_id!r} in {manifest} and {seen[pose_id]}")
                seen[pose_id] = manifest
                rows.append(_pose_row(manifest, line, row, group_by))
    return rows, columns


def _pose_row(manifest: Path, line: int, row: dict[str, str], group_by: list[str]) -> PoseRow:
    rejection = None
    if row.get("execution_error"):
        rejection = f"execution_error: {row['execution_error']}"
    elif row.get("scene_error"):
        rejection = f"scene_error: {row['scene_error']}"
    elif row.get("qc_class") in REJECTED_QC_CLASSES:
        rejection = f"qc_class: {row['qc_class']}"
    elif not row["pose_file"] or not row["receptor_file"]:
        rejection = "no pose_file or receptor_file"
    index_text = row.get("source_record_index", "")
    if not index_text:
        if rejection is None:
            # The exact record is required; the first record is never assumed.
            raise ValueError(f"{manifest}:{line}: empty source_record_index for pose {row['pose_id']!r}")
        record_index = 1  # unused: the row is reported as rejected
    else:
        try:
            record_index = int(index_text)
        except ValueError as error:
            raise ValueError(
                f"{manifest}:{line}: source_record_index {index_text!r} is not an integer"
            ) from error
        if record_index < 1:
            raise ValueError(f"{manifest}:{line}: source_record_index is one-based")
    complex_value = row.get("complex_file") or ""
    return PoseRow(
        pose_id=row["pose_id"],
        manifest=manifest,
        row=row,
        group_values=tuple(row[name] for name in group_by),
        pose_file=resolve_manifest_path(manifest, row["pose_file"]) if row["pose_file"] else manifest,
        record_index=record_index,
        receptor_file=(
            resolve_manifest_path(manifest, row["receptor_file"]) if row["receptor_file"] else manifest
        ),
        complex_file=resolve_manifest_path(manifest, complex_value) if complex_value else None,
        input_rejection=rejection,
    )


def resolve_manifest_path(manifest: Path, value: str) -> Path:
    """Resolve an explicit manifest path value against the manifest directory."""
    path = Path(value).expanduser()
    return path if path.is_absolute() else (manifest.parent / path).resolve()


class StructureCache:
    """Parse each pose file and receptor once per job."""

    def __init__(self) -> None:
        self._records: dict[Path, list[str]] = {}
        self._receptors: dict[Path, Receptor] = {}

    def ligand(self, pose: PoseRow) -> LigandPose:
        """Heavy-atom graph and coordinates of the pose's SDF record."""
        path = pose.pose_file
        if path not in self._records:
            if not path.is_file():
                raise PoseInputError(f"pose_file not found: {path}")
            if not path.name.lower().removesuffix(".gz").endswith((".sdf", ".sd")):
                raise PoseInputError(f"pose_file must be an SDF: {path}")
            # OSError (for example a shared-filesystem failure) propagates: it is an
            # execution failure of the group, not a property of the pose.
            try:
                self._records[path] = list(iter_sdf_records(path))
            except UnicodeDecodeError as error:
                raise PoseInputError(f"Cannot decode {path}: {error}") from error
        records = self._records[path]
        if pose.record_index > len(records):
            raise PoseInputError(
                f"{path} has {len(records)} records; source_record_index is {pose.record_index}"
            )
        return parse_ligand(records[pose.record_index - 1], f"{path}#{pose.record_index}")

    def receptor(self, path: Path) -> Receptor:
        """Receptor structure (cached by resolved path)."""
        if path not in self._receptors:
            self._receptors[path] = read_receptor(path)
        return self._receptors[path]


def parse_ligand(record: str, label: str) -> LigandPose:
    """Parse one SDF record without sanitization (coordinates and graph are kept as written)."""
    from rdkit import Chem

    molecule = Chem.MolFromMolBlock(record, sanitize=False, removeHs=False)
    if molecule is None or molecule.GetNumConformers() != 1:
        raise PoseInputError(f"{label}: unreadable SDF record")
    heavy = [atom.GetIdx() for atom in molecule.GetAtoms() if atom.GetAtomicNum() > 1]
    if not heavy:
        raise PoseInputError(f"{label}: no heavy atoms")
    conformer = molecule.GetConformer()
    coordinates = np.array([list(conformer.GetAtomPosition(index)) for index in heavy], dtype=float)
    if not np.all(np.isfinite(coordinates)):
        raise PoseInputError(f"{label}: non-finite coordinates")
    position = {old: new for new, old in enumerate(heavy)}
    # Hydrogen counts include explicit H neighbours and valence-implied H, so the
    # label does not depend on whether a producer wrote explicit hydrogens.
    molecule.UpdatePropertyCache(strict=False)
    skeleton = Chem.RWMol()
    for old in heavy:
        source = molecule.GetAtomWithIdx(old)
        atom = Chem.Atom(source.GetAtomicNum())
        atom.SetIsotope(source.GetTotalNumHs(includeNeighbors=True) + 1)
        atom.SetNoImplicit(True)
        skeleton.AddAtom(atom)
    neighbours: dict[int, set[str]] = {index: set() for index in range(len(heavy))}
    for bond in molecule.GetBonds():
        first, second = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
        if first in position and second in position:
            skeleton.AddBond(position[first], position[second], Chem.BondType.SINGLE)
            neighbours[position[first]].add(molecule.GetAtomWithIdx(second).GetSymbol())
            neighbours[position[second]].add(molecule.GetAtomWithIdx(first).GetSymbol())
    graph = skeleton.GetMol()
    graph.UpdatePropertyCache(strict=False)
    Chem.FastFindRings(graph)
    elements = tuple(molecule.GetAtomWithIdx(index).GetSymbol() for index in heavy)
    hydrophobic = tuple(
        element in {"Cl", "Br", "I"} or (element == "C" and not neighbours[index] & {"N", "O"})
        for index, element in enumerate(elements)
    )
    return LigandPose(
        record=record,
        coordinates=coordinates,
        elements=elements,
        formal_charges=tuple(molecule.GetAtomWithIdx(index).GetFormalCharge() for index in heavy),
        skeleton=graph,
        hydrophobic=hydrophobic,
    )


def read_receptor(path: Path) -> Receptor:
    """Read polymer amino-acid residues (first model, first altloc, no H or water)."""
    import gemmi

    if not path.is_file():
        raise PoseInputError(f"receptor_file not found: {path}")
    if not path.name.lower().removesuffix(".gz").endswith(STRUCTURE_SUFFIXES):
        raise PoseInputError(f"receptor_file must be PDB or mmCIF: {path}")
    # OSError propagates as an execution failure (see StructureCache.ligand).
    try:
        structure = gemmi.read_structure(str(path))
    except (RuntimeError, ValueError) as error:
        raise PoseInputError(f"Cannot read receptor {path}: {error}") from error
    if len(structure) == 0:
        raise PoseInputError(f"Receptor {path} has no model")
    structure.remove_alternative_conformations()
    structure.remove_hydrogens()
    structure.remove_waters()
    residues: dict[ResidueKey, Residue] = {}
    chains: dict[str, list[ResidueKey]] = {}
    coordinates: list[list[float]] = []
    atom_residues: list[ResidueKey] = []
    atom_names: list[str] = []
    for chain in structure[0]:
        for residue in chain:
            info = gemmi.find_tabulated_residue(residue.name)
            if info is None or not info.is_amino_acid():
                continue
            key = (chain.name, residue.seqid.num, residue.seqid.icode.strip())
            if key in residues:
                raise PoseInputError(f"Receptor {path} has duplicate residue {key}")
            atoms: dict[str, np.ndarray] = {}
            elements: dict[str, str] = {}
            for atom in residue:
                position = np.array([atom.pos.x, atom.pos.y, atom.pos.z], dtype=float)
                atoms[atom.name] = position
                elements[atom.name] = atom.element.name
                coordinates.append(list(position))
                atom_residues.append(key)
                atom_names.append(atom.name)
            residues[key] = Residue(residue.name, atoms, elements)
            chains.setdefault(chain.name, []).append(key)
    if not residues:
        raise PoseInputError(f"Receptor {path} contains no amino-acid residues")
    return Receptor(
        path=path,
        residues=residues,
        chains=chains,
        atom_coordinates=np.asarray(coordinates, dtype=float),
        atom_residues=atom_residues,
        atom_names=atom_names,
    )


def map_residues(reference: Receptor, receptor: Receptor, mode: str) -> dict[ResidueKey, ResidueKey]:
    """Map reference residue keys to residue keys of ``receptor``.

    ``numbering`` maps identical keys. ``sequence_alignment`` aligns the residue-name
    sequence of each chain (matched by chain id) globally to the reference chain;
    aligned positions map even when the residue names differ, and side-chain
    comparison later skips such substitutions.
    """
    if mode == "numbering":
        return {key: key for key in reference.residues if key in receptor.residues}
    import gemmi

    mapping: dict[ResidueKey, ResidueKey] = {}
    for chain, reference_keys in reference.chains.items():
        keys = receptor.chains.get(chain)
        if not keys:
            continue
        alignment = gemmi.align_string_sequences(
            [receptor.residues[key].name for key in keys],
            [reference.residues[key].name for key in reference_keys],
            [],
        )
        query_index = target_index = 0
        for count, operation in _cigar(alignment.cigar_str()):
            if operation == "M":
                for offset in range(count):
                    mapping[reference_keys[target_index + offset]] = keys[query_index + offset]
                query_index += count
                target_index += count
            elif operation == "I":
                query_index += count
            elif operation == "D":
                target_index += count
    return mapping


def _cigar(text: str) -> list[tuple[int, str]]:
    operations, number = [], ""
    for character in text:
        if character.isdigit():
            number += character
        else:
            operations.append((int(number), character))
            number = ""
    return operations

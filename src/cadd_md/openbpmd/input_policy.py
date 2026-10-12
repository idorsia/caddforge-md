"""Classify and certify the compact input before Amber preparation launches."""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import numpy as np

from ..grand.pocket import PocketManifest
from ..protein_states import PROTEIN_NAMES
from ..structure_contract import (
    PdbStructure,
    StructureManifest,
    WATER_NAMES,
    write_pdb_subset,
    write_record,
)


@dataclass(frozen=True)
class InputComponents:
    protein_atoms: list[int]
    ligand_atoms: list[int]
    water_atoms: list[int]
    pocket: PocketManifest | None


def validate_system_input(
    structure: PdbStructure,
    *,
    kind: Literal["dry", "pocket_hydrated"],
    manifest_path: Path | None,
    ligand_resname: str,
    require_ligand: bool,
) -> InputComponents:
    """A crystal cell alone does not declare a reusable periodic simulation."""
    if ligand_resname in PROTEIN_NAMES | WATER_NAMES:
        raise ValueError(
            "Ligand residue name must be distinct from protein and water names"
        )
    protein_residues = {r.index for r in structure.residues if r.name in PROTEIN_NAMES}
    ligand_residues = {r.index for r in structure.residues if r.name == ligand_resname}
    water_residues = {r.index for r in structure.residues if r.name in WATER_NAMES}
    unknown = [
        r
        for r in structure.residues
        if r.index not in protein_residues | ligand_residues | water_residues
    ]
    if unknown:
        inventory = Counter(r.name for r in unknown)
        raise ValueError(
            f"Unsupported input components (including inherited ions): {dict(inventory)}"
        )
    if not protein_residues:
        raise ValueError("OpenBPMD requires protein atoms")
    if len(ligand_residues) != int(require_ligand):
        raise ValueError(
            f"Expected {int(require_ligand)} ligand residue(s) {ligand_resname}, found {len(ligand_residues)}"
        )
    pocket = None
    if kind == "dry":
        if manifest_path is not None:
            raise ValueError(
                "A pocket manifest requires input_system_kind='pocket_hydrated'"
            )
        if water_residues:
            raise ValueError(
                "Dry input contains undeclared solvent; provide a certified pocket handoff instead of a bulk box"
            )
    elif kind == "pocket_hydrated":
        if manifest_path is None or not require_ligand:
            raise ValueError(
                "Pocket-hydrated input requires a complex and its hydration manifest"
            )
        pocket = PocketManifest.model_validate_json(manifest_path.read_text())
        if pocket.complex_sha256 != structure.source_sha256:
            raise ValueError(
                "Pocket manifest checksum does not match the input complex"
            )
        contract = pocket.structure
        if (
            contract.role != "pocket_hydrated"
            or contract.periodic
            or contract.box_vectors_nm is not None
            or structure.cryst1 is not None
        ):
            raise ValueError(
                "Pocket handoff must be nonperiodic; full periodic-system reuse is unsupported"
            )
        if (
            pocket.ligand_resname != ligand_resname
            or contract.coordinate_units != "angstrom"
        ):
            raise ValueError(
                "Pocket manifest ligand identity or coordinate units conflict with preparation"
            )
        if contract.source_frame is None:
            raise ValueError(
                "Pocket manifest does not identify the selected source frame"
            )
        if (
            len(structure.atoms) != contract.inventory.atoms
            or len(structure.residues) != contract.inventory.residues
        ):
            raise ValueError(
                "Pocket component counts differ from the certified inventory"
            )
        _validate_export_mapping(structure, contract)
        retained = set(pocket.selection.retained_water_residue_indices)
        if retained != set(contract.inventory.water_residue_indices) or retained != set(
            contract.retained_water_indices
        ):
            raise ValueError(
                "Pocket water inventory conflicts with its selection record"
            )
        if retained & set(
            pocket.selection.ghost_residue_indices
            + pocket.selection.excluded_bulk_water_residue_indices
        ):
            raise ValueError("Pocket selection retains excluded or inactive waters")
        if (
            contract.sphere_radius_angstrom != pocket.selection.sphere.radius_angstrom
            or contract.sphere_center_angstrom is None
        ):
            raise ValueError("Pocket manifest has inconsistent sphere metadata")
        center = np.asarray(contract.sphere_center_angstrom)
        if not np.isfinite(center).all():
            raise ValueError("Pocket sphere center must be finite")
        water_groups = defaultdict(list)
        for atom in structure.atoms:
            if atom.identity.residue_index in water_residues:
                water_groups[atom.identity.residue_index].append(atom)
        for residue, atoms in water_groups.items():
            if Counter(a.identity.element for a in atoms) != {"O": 1, "H": 2}:
                raise ValueError(
                    f"Retained water residue {residue} is not a complete three-site water"
                )
            oxygen = next(a for a in atoms if a.identity.element == "O")
            if (
                np.linalg.norm(np.asarray(oxygen.xyz) - center)
                > contract.sphere_radius_angstrom + 0.002
            ):
                raise ValueError(
                    f"Retained water residue {residue} lies outside the certified pocket sphere"
                )
    else:
        raise ValueError(
            "Only dry or certified pocket-hydrated inputs are supported; full periodic reuse is unsupported"
        )
    return InputComponents(
        protein_atoms=[
            a.identity.index
            for a in structure.atoms
            if a.identity.residue_index in protein_residues
        ],
        ligand_atoms=[
            a.identity.index
            for a in structure.atoms
            if a.identity.residue_index in ligand_residues
        ],
        water_atoms=[
            a.identity.index
            for a in structure.atoms
            if a.identity.residue_index in water_residues
        ],
        pocket=pocket,
    )


def _validate_export_mapping(
    structure: PdbStructure, contract: StructureManifest
) -> None:
    actual = {a.serial: a for a in structure.atoms}
    if len(contract.export_atoms) != len(actual) or set(
        contract.export_atoms.values()
    ) != set(actual):
        raise ValueError("Pocket atom export mapping is incomplete or ambiguous")
    if len(contract.atoms) != len(actual) or len(contract.export_residues) != len(
        structure.residues
    ):
        raise ValueError("Pocket identity mapping does not cover every component")
    for atom in contract.atoms:
        observed = actual[contract.export_atoms[atom.index]]
        residue = structure.residues[observed.identity.residue_index]
        expected = contract.export_residues[atom.residue_index]
        if (residue.chain_id, int(residue.number), residue.insertion_code) != expected:
            raise ValueError("Pocket atom maps to the wrong exported residue")
        if atom.element != observed.identity.element or (
            atom.element not in {"H", "D"} and atom.name != observed.identity.name
        ):
            raise ValueError(
                "Pocket heavy-atom identity differs from its certified mapping"
            )


def write_retained_waters(
    structure: PdbStructure, indices: list[int], path: Path
) -> StructureManifest | None:
    """Normalize only water labels; preserve every water atom's coordinates."""
    if not indices:
        return None
    normalized = structure.model_copy(deep=True)
    names: list[dict] = []
    groups = defaultdict(list)
    for index in indices:
        groups[structure.atoms[index].identity.residue_index].append(index)
    for residue_index, residue_indices in sorted(groups.items()):
        normalized.residues[residue_index].name = "WAT"
        hydrogens = 0
        for index in residue_indices:
            atom = normalized.atoms[index]
            previous = atom.identity.name
            if atom.identity.element == "O":
                atom.identity.name = "O"
            else:
                hydrogens += 1
                atom.identity.name = f"H{hydrogens}"
            atom.record = "HETATM"
            names.append(
                {"source_atom_index": index, "from": previous, "to": atom.identity.name}
            )
    manifest = write_pdb_subset(normalized, path, indices)
    write_record(
        path.with_suffix(".normalization.json"),
        {"residue_name": "WAT", "atom_aliases": names, "coordinates_changed": False},
    )
    return manifest


def check_reduce_diagnostics(text: str) -> None:
    """Catch pdb4amber's reported sub-tool failure even when its own exit is zero."""
    import re

    if re.search(r"REDUCE returned non[- ]zero exit status", text, flags=re.IGNORECASE):
        raise RuntimeError(
            "pdb4amber reported a Reduce failure despite its process exit; see retained preparation logs and reduce_info.log"
        )

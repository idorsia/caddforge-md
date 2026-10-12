"""Carry protein chemistry through explicit coordinate and identifier changes."""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path
from typing import Any

from .protein_links import ProteinLinkRecord, apply_protein_links
from .protein_states import (
    ALIASES,
    STATE_PARENT,
    ProteinStateRecord,
    _check_hydrogens,
    protein_structure,
    residue_key,
    validate_heavy_inventory,
    validate_state_output,
    hydrogen_variants,
    finalize_protein_states,
    topology_residue_key,
    canonicalize_amber_hydrogen_names,
)
from .structure_contract import (
    PdbStructure,
    ResidueIdentity,
    StructureManifest,
    read_pdb,
    write_pdb_subset,
    write_record,
    sha256_file,
)


def normalize_pdb4amber_ter_serials(path: Path, diagnostics_dir: Path) -> None:
    """Adapt pdb4amber's TER=preceding-atom serial convention without guessing bonds.

    Only TER labels equal to the immediately preceding atom are cleared for the
    intermediate parse. Atom serial uniqueness and all CONECT references still
    undergo strict validation before a fully mapped, uniquely numbered export.
    """
    lines = path.read_text().splitlines(keepends=True)
    adapted: list[str] = []
    changes: list[dict[str, int]] = []
    previous_atom_serial = None
    for line_number, line in enumerate(lines, start=1):
        kind = line[:6].strip()
        if kind in {"ATOM", "HETATM"}:
            try:
                previous_atom_serial = int(line[6:11])
            except ValueError:
                previous_atom_serial = None
        elif kind == "TER":
            if previous_atom_serial is not None and line[6:11].strip() == str(
                previous_atom_serial
            ):
                changes.append(
                    {"line": line_number, "producer_ter_serial": previous_atom_serial}
                )
                line = line[:6] + "     " + line[11:]
            previous_atom_serial = None
        adapted.append(line)
    if not changes:
        return
    diagnostics_dir.mkdir(parents=True, exist_ok=True)
    raw = diagnostics_dir / "pdb4amber_raw.pdb"
    raw.write_bytes(path.read_bytes())
    intermediate = diagnostics_dir / "pdb4amber_ter_adapter.pdb"
    intermediate.write_text("".join(adapted))
    structure = read_pdb(
        intermediate,
        report_path=diagnostics_dir / "pdb4amber_ter_adapter.validation.json",
    )
    mapping = write_pdb_subset(
        structure, path, list(range(len(structure.atoms))), preserve_box=True
    )
    write_record(
        diagnostics_dir / "pdb4amber_ter_adapter.json",
        {
            "source_sha256": sha256_file(raw),
            "ter_convention": "preceding_atom_serial",
            "adapted_ter_records": changes,
            "export_mapping": mapping.model_dump(mode="json"),
        },
    )


def add_preserved_protein_hydrogens(
    modeller: Any, forcefield: Any, states: ProteinStateRecord, links: ProteinLinkRecord
) -> None:
    """Rebuild missing H within pinned states, using recorded sulfur connectivity."""
    if any(decision.state is None for decision in states.residues):
        raise ValueError("Downstream hydrogen repair requires resolved protein states")
    apply_protein_links(modeller.topology, links)
    variants = hydrogen_variants(modeller.topology, states)
    selected = modeller.addHydrogens(forcefield, pH=7.0, variants=variants)
    if selected is not None:
        states.selected_variants = {
            topology_residue_key(r): selected[r.index]
            for r in modeller.topology.residues()
        }
    finalize_protein_states(modeller.topology, states)


def export_residue_mapping(
    source: list[ResidueIdentity], target: PdbStructure, manifest: StructureManifest
) -> dict[str, ResidueIdentity]:
    """Bind an export's actual residues using its reversible identity manifest."""
    outputs = {
        (r.chain_id, int(r.number), r.insertion_code): r for r in target.residues
    }
    return {
        residue_key(r): outputs[manifest.export_residues[r.index]]
        for r in source
        if r.index in manifest.export_residues
    }


def remap_protein_records(
    states: ProteinStateRecord,
    links: ProteinLinkRecord,
    mapping: dict[str, ResidueIdentity],
) -> tuple[ProteinStateRecord, ProteinLinkRecord]:
    """Map decisions and link endpoints without detecting new chemistry."""
    mapped_states = states.model_copy(deep=True)
    mapped_links = links.model_copy(deep=True)
    for decision in mapped_states.residues:
        decision.residue = mapping[residue_key(decision.residue)]
    mapped_states.heavy_atoms = {
        residue_key(mapping[key]): atoms for key, atoms in states.heavy_atoms.items()
    }
    mapped_states.selected_variants = {
        residue_key(mapping[key]): state
        for key, state in states.selected_variants.items()
        if key in mapping
    }
    mapped_states.residue_mappings.append(
        {key: residue_key(value) for key, value in mapping.items()}
    )
    mapped_states.output_sha256 = None
    for link in mapped_links.links:
        for endpoint in (link.first, link.second):
            endpoint.residue = mapping[residue_key(endpoint.residue)]
    mapped_links.residue_mappings.append(
        {key: residue_key(value) for key, value in mapping.items()}
    )
    return mapped_states, mapped_links


def unchanged_residue_mapping(
    source: PdbStructure, target: PdbStructure
) -> dict[str, ResidueIdentity]:
    """Match a renumbering tool's residues by unchanged named heavy coordinates.

    PDB preparation may add/remove hydrogens, but this boundary does not authorize
    heavy-atom motion, mutation, atom-name swaps, or component removal. Ambiguous
    matches fail instead of relying only on residue order or new PDB numbers.
    """

    def fingerprints(structure: PdbStructure) -> dict[int, tuple]:
        groups: dict[int, list[tuple]] = defaultdict(list)
        for atom in structure.atoms:
            if atom.identity.element not in {"H", "D"}:
                groups[atom.identity.residue_index].append(
                    (atom.identity.name, atom.identity.element, atom.xyz)
                )
        return {key: tuple(sorted(atoms)) for key, atoms in groups.items()}

    old, new = fingerprints(source), fingerprints(target)
    by_fingerprint: dict[tuple, list[ResidueIdentity]] = defaultdict(list)
    for residue in target.residues:
        by_fingerprint[new.get(residue.index, ())].append(residue)
    mapping: dict[str, ResidueIdentity] = {}
    used: set[int] = set()
    for residue in source.residues:
        candidates = by_fingerprint.get(old.get(residue.index, ()), [])
        if len(candidates) != 1 or candidates[0].index in used:
            raise ValueError(
                f"Preparation changed or ambiguously mapped heavy atoms at {residue_key(residue)}"
            )
        mapping[residue_key(residue)] = candidates[0]
        used.add(candidates[0].index)
    if len(used) != len(target.residues):
        raise ValueError("Preparation introduced unexpected residues")
    return mapping


def canonicalize_protein_states(
    path: Path, record: ProteinStateRecord, *, report_path: Path
) -> None:
    """Validate a handoff and restore its already-decided Amber names.

    Incomplete hydrogens are repaired later using this record. Contradictory
    present hydrogens or explicit variant labels cannot be repaired by renaming.
    """
    structure = protein_structure(path)
    if structure is None:
        raise ValueError("Coordinate handoff lost all protein atoms")
    validate_heavy_inventory(structure, record)
    observed = {residue_key(r): r for r in structure.residues}
    hydrogen_names: dict[int, set[str]] = defaultdict(set)
    for atom in structure.atoms:
        if atom.identity.element in {"H", "D"}:
            hydrogen_names[atom.identity.residue_index].add(atom.identity.name)
    names: dict[str, str] = {}
    for decision in record.residues:
        key = residue_key(decision.residue)
        residue = observed.get(key)
        state = decision.state
        if residue is None or state is None:
            raise ValueError(f"Missing or unresolved protein state at {key}")
        name = ALIASES.get(residue.name, residue.name)
        if name not in {state, STATE_PARENT[state]}:
            raise ValueError(
                f"Coordinate handoff changed state at {key}: expected {state}, found {name}"
            )
        _check_hydrogens(state, hydrogen_names[residue.index], complete=False, key=key)
        names[key] = state
    lines: list[str] = []
    for line in path.read_text().splitlines(keepends=True):
        if line[:6].strip() in {"ATOM", "HETATM"}:
            key = f"{line[21].strip() or '_'}:{line[22:26].strip()}"
            if line[26].strip():
                key += f":{line[26].strip()}"
            if key in names:
                line = line[:17] + f"{names[key]:>3}" + line[20:]
        lines.append(line)
    path.write_text("".join(lines))
    amber_aliases = canonicalize_amber_hydrogen_names(path)
    if amber_aliases:
        write_record(
            path.with_suffix(".amber_aliases.json"), {"aliases": amber_aliases}
        )
    validate_state_output(path, record, report_path=report_path, complete=False)

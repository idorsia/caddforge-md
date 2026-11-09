"""Explicit protein protonation decisions, independent of hydrogen placement.

Bare parent names describe their standard state in preservation mode; HIS needs
tautomer evidence. Missing hydrogens never prove an unusual charge state. A user
map can specify a state for a parent name but cannot contradict a variant name
or an existing diagnostic hydrogen. Automatic decisions are opt-in and recorded.
"""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path
from typing import Any, Literal

from pydantic import Field

from .structure_contract import (
    ContractRecord,
    PdbStructure,
    ResidueIdentity,
    _parse_pdb,
    read_pdb,
    sha256_file,
    write_record,
)

ProtonationPolicy = Literal["preserve", "assign"]
STATE_PARENT = {
    "ASP": "ASP",
    "ASH": "ASP",
    "GLU": "GLU",
    "GLH": "GLU",
    "HID": "HIS",
    "HIE": "HIS",
    "HIP": "HIS",
    "HIN": "HIS",
    "LYS": "LYS",
    "LYN": "LYS",
    "CYS": "CYS",
    "CYM": "CYS",
    "CYX": "CYS",
}
ALIASES = {"HSD": "HID", "HSE": "HIE", "HSP": "HIP"}
PROTEIN_NAMES = (
    frozenset(STATE_PARENT)
    | frozenset(ALIASES)
    | {
        "ALA",
        "ARG",
        "ASN",
        "GLN",
        "GLY",
        "HIS",
        "ILE",
        "LEU",
        "MET",
        "PHE",
        "PRO",
        "SER",
        "THR",
        "TRP",
        "TYR",
        "VAL",
        "ACE",
        "NME",
        "MSE",
        "SEC",
        "PYL",
        "TYM",
    }
)
_DIAGNOSTIC_H = {
    "ASP": {"HD1", "HD2"},
    "GLU": {"HE1", "HE2"},
    "HIS": {"HD1", "HE2"},
    "LYS": {"HZ1", "HZ2", "HZ3"},
    "CYS": {"HG"},
}
_EXPECTED_H = {
    "ASP": set(),
    "ASH": {"HD2"},
    "GLU": set(),
    "GLH": {"HE2"},
    "HID": {"HD1"},
    "HIE": {"HE2"},
    "HIP": {"HD1", "HE2"},
    "HIN": set(),
    "LYS": {"HZ1", "HZ2", "HZ3"},
    "LYN": {"HZ1", "HZ2"},
    "CYS": {"HG"},
    "CYM": set(),
    "CYX": set(),
}


def residue_key(residue: ResidueIdentity) -> str:
    """Public map key: chain:number[:insertion-code], with '_' for blank chain."""
    key = f"{residue.chain_id.strip() or '_'}:{residue.number.strip()}"
    return (
        f"{key}:{residue.insertion_code.strip()}"
        if residue.insertion_code.strip()
        else key
    )


def topology_residue_key(residue: Any) -> str:
    key = f"{residue.chain.id.strip() or '_'}:{residue.id.strip()}"
    insertion = getattr(residue, "insertionCode", "").strip()
    return f"{key}:{insertion}" if insertion else key


class ProteinState(ContractRecord):
    residue: ResidueIdentity
    input_residue: ResidueIdentity | None = None
    state: str | None
    source: Literal["name", "hydrogens", "user_map", "cross_link", "automatic"]
    input_hydrogens: list[str] = Field(default_factory=list)
    output_hydrogens: list[str] = Field(default_factory=list)


class ProteinStateRecord(ContractRecord):
    schema_version: Literal[1] = 1
    policy: ProtonationPolicy
    source_sha256: str
    ph: float
    residues: list[ProteinState]
    selected_variants: dict[str, str | None] = Field(default_factory=dict)
    output_sha256: str | None = None
    heavy_atoms: dict[str, dict[str, str]] = Field(default_factory=dict)
    residue_mappings: list[dict[str, str]] = Field(default_factory=list)


def canonicalize_state_aliases(
    path: Path, output: Path, *, states: dict[str, str] | None = None
) -> list[dict[str, str]]:
    """Keep acid proton geometry while moving it onto Amber's second oxygen label.

    Oxygen labels must be swapped together with the proton label: renaming just
    HD1/HE1 would change which oxygen carries the observed hydrogen.
    """
    structure = protein_structure(path)
    renames: dict[tuple[str, str], str] = {}
    changes: list[dict[str, str]] = []
    if structure is not None:
        names_by_residue: dict[int, set[str]] = defaultdict(set)
        for atom in structure.atoms:
            names_by_residue[atom.identity.residue_index].add(atom.identity.name)
        for residue in structure.residues:
            key = residue_key(residue)
            names = names_by_residue[residue.index]
            state = (states or {}).get(key, residue.name).upper()
            aliases: dict[str, str] = {}
            if state in {"ASH", "GLH"}:
                prefix = "D" if state == "ASH" else "E"
                if f"H{prefix}1" in names:
                    if f"H{prefix}2" in names:
                        raise ValueError(
                            f"Two acid protons at {key} contradict {residue.name}"
                        )
                    aliases = {
                        f"H{prefix}1": f"H{prefix}2",
                        f"O{prefix}1": f"O{prefix}2",
                        f"O{prefix}2": f"O{prefix}1",
                    }
            if state == "LYN":
                hydrogens = sorted(names & {"HZ1", "HZ2", "HZ3"})
                if len(hydrogens) > 2:
                    raise ValueError(f"Three lysine protons at {key} contradict LYN")
                aliases = {
                    name: f"HZ{i + 1}"
                    for i, name in enumerate(hydrogens)
                    if name != f"HZ{i + 1}"
                }
            for old, new in aliases.items():
                renames[key, old] = new
                changes.append({"residue": key, "input_atom": old, "output_atom": new})
    lines = []
    for line in path.read_text().splitlines(keepends=True):
        if line[:6].strip() in {"ATOM", "HETATM"}:
            key = f"{line[21].strip() or '_'}:{line[22:26].strip()}"
            if line[26].strip():
                key += f":{line[26].strip()}"
            name = renames.get((key, line[12:16].strip()))
            if name:
                line = line[:12] + f"{name:>4}" + line[16:]
        lines.append(line)
    output.write_text("".join(lines))
    return changes


def canonicalize_amber_hydrogen_names(path: Path) -> list[dict[str, str]]:
    """Serialize OpenMM's terminal and neutral-lysine H names for Amber."""
    structure = protein_structure(path)
    if structure is None:
        return []
    groups: dict[int, set[str]] = defaultdict(set)
    for atom in structure.atoms:
        groups[atom.identity.residue_index].add(atom.identity.name)
    first_by_chain: dict[int, ResidueIdentity] = {}
    for residue in structure.residues:
        first_by_chain.setdefault(residue.chain_index, residue)
    renames: dict[tuple[str, str], str] = {}
    for residue in first_by_chain.values():
        names = groups[residue.index]
        if residue.name not in {"ACE", "NME"} and {"N", "H", "H2", "H3"} <= names:
            if "H1" in names:
                raise ValueError(
                    f"Ambiguous terminal hydrogen aliases at {residue_key(residue)}"
                )
            renames[residue_key(residue), "H"] = "H1"
    for residue in structure.residues:
        if residue.name != "LYN":
            continue
        names = groups[residue.index] & {"HZ1", "HZ2", "HZ3"}
        if len(names) > 2:
            raise ValueError(f"LYN has three NZ protons at {residue_key(residue)}")
        if "HZ1" in names:
            renames[residue_key(residue), "HZ1"] = "HZ2"
            if "HZ2" in names:
                renames[residue_key(residue), "HZ2"] = "HZ3"
    if not renames:
        return []
    lines = []
    for line in path.read_text().splitlines(keepends=True):
        if line[:6].strip() in {"ATOM", "HETATM"}:
            key = f"{line[21].strip() or '_'}:{line[22:26].strip()}"
            if line[26].strip():
                key += f":{line[26].strip()}"
            replacement = renames.get((key, line[12:16].strip()))
            if replacement is not None:
                line = line[:12] + f"{replacement:>4}" + line[16:]
        lines.append(line)
    path.write_text("".join(lines))
    return [
        {
            "residue": key,
            "input_atom": old,
            "output_atom": new,
            "stage": "Amber serialization",
        }
        for (key, old), new in sorted(renames.items())
    ]


def protein_structure(path: Path) -> PdbStructure | None:
    """Read protein/caps without imposing three-letter names on untouched lipids.

    Nonprotein atoms remain the hydrogen-repair tool's responsibility. An explicit
    covalent bond crossing that boundary is unsupported and must not be discarded.
    """
    lines = Path(path).read_text(encoding="ascii").splitlines()
    selected_serials: set[int] = set()
    all_serials: set[int] = set()
    protein_lines: list[str] = []
    for line in lines:
        record = line[:6].strip()
        if record in {"ATOM", "HETATM"}:
            serial = int(line[6:11])
            if serial in all_serials:
                raise ValueError(
                    f"Duplicate atom serial {serial} in hydrogen repair input"
                )
            all_serials.add(serial)
        if record in {"ATOM", "HETATM"} and line[17:20].strip() in PROTEIN_NAMES:
            selected_serials.add(int(line[6:11]))
            protein_lines.append(line)
        elif record in {"TER", "MODEL", "ENDMDL", "SSBOND"}:
            protein_lines.append(line)
    if not selected_serials:
        return None
    for line in lines:
        if line[:6].strip() != "CONECT":
            continue
        serials = [
            int(line[i : i + 5])
            for i in range(6, len(line), 5)
            if line[i : i + 5].strip()
        ]
        if any(serial not in all_serials for serial in serials):
            raise ValueError("Dangling CONECT endpoint in hydrogen repair input")
        for end in serials[1:]:
            if (serials[0] in selected_serials) != (end in selected_serials):
                raise ValueError(
                    "Unsupported covalent bond between repaired protein and untouched component"
                )
        if serials and serials[0] in selected_serials:
            protein_lines.append(line)
    return _parse_pdb(protein_lines, sha256_file(path))


def _check_hydrogens(
    state: str, names: set[str], *, complete: bool, key: str, amber_names: bool = False
) -> None:
    diagnostic = names & _DIAGNOSTIC_H[STATE_PARENT[state]]
    expected = _EXPECTED_H[state]
    if state == "LYN":
        if amber_names:
            expected = {"HZ2", "HZ3"}
        else:
            # Amber uses HZ2/HZ3 and OpenMM uses HZ1/HZ2 for the same two
            # equivalent NZ protons. Input aliases do not change protonation.
            if len(diagnostic) <= 2 and (not complete or len(diagnostic) == 2):
                return
    if diagnostic - expected or (complete and diagnostic != expected):
        raise ValueError(
            f"Protein state mismatch at {key}: {state} requires {sorted(expected)}, "
            f"observed diagnostic hydrogens {sorted(diagnostic)}"
        )


def plan_protein_states(
    structure: PdbStructure,
    *,
    policy: ProtonationPolicy = "preserve",
    states: dict[str, str] | None = None,
    disulfide_residues: set[int] | None = None,
    ph: float = 7.0,
    managed_terminal_residues: set[str] | None = None,
) -> ProteinStateRecord:
    """Resolve all deliberate states before any hydrogen is removed or added."""
    if policy not in {"preserve", "assign"}:
        raise ValueError("protonation_policy must be preserve or assign")
    supplied = dict(states or {})
    linked = disulfide_residues or set()
    groups: dict[int, list[Any]] = defaultdict(list)
    for atom in structure.atoms:
        groups[atom.identity.residue_index].append(atom)
    decisions: list[ProteinState] = []
    unresolved: list[str] = []
    for residue in structure.residues:
        name = ALIASES.get(residue.name, residue.name)
        parent = STATE_PARENT.get(name, name)
        key = residue_key(residue)
        if name == "TYM":
            raise ValueError(
                f"Unsupported tyrosinate state TYM at {key}; supply supported templates and explicit preparation"
            )
        terminal_h = {a.identity.name for a in groups[residue.index]} & {
            "HXT",
            "HOXT",
            "HO2",
            "HT2",
            "HOT",
            "HO",
        }
        if terminal_h and key not in (managed_terminal_residues or set()):
            raise ValueError(
                f"Unsupported protonated C-terminus at {key}: {sorted(terminal_h)}"
            )
        if parent not in _DIAGNOSTIC_H:
            if key in supplied:
                raise ValueError(
                    f"State map addresses unsupported titratable residue {key} ({name})"
                )
            continue
        atoms = groups[residue.index]
        hydrogen_names = {
            a.identity.name for a in atoms if a.identity.element in {"H", "D"}
        }
        state = supplied.pop(key, None)
        source = "user_map" if state is not None else "name"
        if state is not None:
            state = state.upper()
            if STATE_PARENT.get(state) != parent:
                raise ValueError(
                    f"State {state} is not a supported state of {name} at {key}"
                )
            if name != parent and name != state:
                raise ValueError(
                    f"User state {state} contradicts explicit {name} at {key}"
                )
        elif residue.index in linked:
            if parent != "CYS" or name == "CYM":
                raise ValueError(
                    f"Disulfide contradicts residue state at {key} ({name})"
                )
            state, source = "CYX", "cross_link"
        elif name == "CYX":
            raise ValueError(f"CYX at {key} has no recorded disulfide partner")
        elif name == "HIS":
            histidine_h = hydrogen_names & {"HD1", "HE2"}
            if histidine_h:
                state = (
                    "HIP"
                    if len(histidine_h) == 2
                    else "HID" if "HD1" in histidine_h else "HIE"
                )
                source = "hydrogens"
            elif policy == "assign":
                source = "automatic"
            else:
                unresolved.append(key)
        elif policy == "assign" and name == parent and not hydrogen_names:
            source = "automatic"
        else:
            state = name
        if residue.index in linked and state != "CYX":
            raise ValueError(f"State {state} at {key} contradicts recorded disulfide")
        if state == "CYX" and residue.index not in linked:
            raise ValueError(f"CYX at {key} has no recorded disulfide partner")
        if state is not None:
            _check_hydrogens(state, hydrogen_names, complete=False, key=key)
        decisions.append(
            ProteinState(
                residue=residue,
                input_residue=residue,
                state=state,
                source=source,
                input_hydrogens=sorted(hydrogen_names),
            )
        )
    if supplied:
        raise ValueError(
            f"Unknown or unused residue-state keys: {', '.join(sorted(supplied))}"
        )
    if unresolved:
        raise ValueError(
            "Unresolved histidine states at "
            + ", ".join(unresolved)
            + "; supply residue_states or explicitly request protonation_policy='assign'"
        )
    return ProteinStateRecord(
        policy=policy,
        source_sha256=structure.source_sha256,
        ph=ph,
        residues=decisions,
        heavy_atoms=heavy_atom_inventory(structure),
    )


def heavy_atom_inventory(structure: PdbStructure) -> dict[str, dict[str, str]]:
    inventory: dict[str, dict[str, str]] = {}
    for atom in structure.atoms:
        residue = structure.residues[atom.identity.residue_index]
        if residue.name in PROTEIN_NAMES and atom.identity.element not in {"H", "D"}:
            inventory.setdefault(residue_key(residue), {})[
                atom.identity.name
            ] = atom.identity.element
    return inventory


def validate_heavy_inventory(
    structure: PdbStructure, record: ProteinStateRecord
) -> None:
    current = heavy_atom_inventory(structure)
    if record.heavy_atoms and current != record.heavy_atoms:
        changed = sorted(
            key
            for key in current.keys() | record.heavy_atoms.keys()
            if current.get(key) != record.heavy_atoms.get(key)
        )
        raise ValueError(
            f"Protein heavy-atom identity changed at residues: {', '.join(changed)}"
        )


def hydrogen_variants(topology: Any, record: ProteinStateRecord) -> list[str | None]:
    """Normalize only internal parent labels; keep intended states in the record."""
    by_key = {residue_key(item.residue): item for item in record.residues}
    variants: list[str | None] = []
    for residue in topology.residues():
        decision = by_key.get(topology_residue_key(residue))
        if decision is None:
            variants.append(None)
            continue
        parent = STATE_PARENT.get(
            decision.residue.name,
            ALIASES.get(decision.residue.name, decision.residue.name),
        )
        parent = STATE_PARENT.get(parent, parent)
        residue.name = parent
        state = decision.state
        variants.append("CYX" if state == "CYM" else state)
    return variants


def finalize_protein_states(topology: Any, record: ProteinStateRecord) -> None:
    """Determine auto outcomes by atom inventory plus bonds and pin canonical names."""
    by_key = {residue_key(item.residue): item for item in record.residues}
    sulfur_links = {
        a.residue.index
        for a, b in topology.bonds()
        if a.name == b.name == "SG" and a.residue != b.residue
    }
    sulfur_links |= {
        b.residue.index
        for a, b in topology.bonds()
        if a.name == b.name == "SG" and a.residue != b.residue
    }
    seen: set[str] = set()
    for residue in topology.residues():
        key = topology_residue_key(residue)
        decision = by_key.get(key)
        if decision is None:
            continue
        seen.add(key)
        names = {
            a.name
            for a in residue.atoms()
            if a.element and a.element.symbol in {"H", "D"}
        }
        state = decision.state
        if state is None:
            parent = residue.name
            if parent == "CYS":
                state = (
                    "CYX"
                    if residue.index in sulfur_links
                    else "CYS" if "HG" in names else "CYM"
                )
            else:
                candidates = [
                    s
                    for s, p in STATE_PARENT.items()
                    if p == parent and names & _DIAGNOSTIC_H[parent] == _EXPECTED_H[s]
                ]
                if len(candidates) != 1:
                    raise ValueError(
                        f"Automatic protonation at {key} has no unique supported state"
                    )
                state = candidates[0]
            decision.state = state
        _check_hydrogens(state, names, complete=True, key=key)
        if (state == "CYX") != (residue.index in sulfur_links):
            if STATE_PARENT[state] == "CYS":
                raise ValueError(f"Sulfur bonding contradicts {state} at {key}")
        residue.name = state
        decision.output_hydrogens = sorted(names)
    missing = set(by_key) - seen
    if missing:
        raise ValueError(
            f"Protein residues disappeared during repair: {sorted(missing)}"
        )


def validate_state_output(
    path: Path,
    record: ProteinStateRecord,
    *,
    report_path: Path | None = None,
    complete: bool = True,
    allow_external_bonds: bool = False,
) -> None:
    """Verify serialized names and diagnostic hydrogen inventory against decisions.

    Omit report_path to validate without changing any artifact file.

    Validated prepared systems may retain parameterized protein–environment
    bonds. Inspect the complete structure for those callers without invoking the
    hydrogen-repair boundary check; no bond is discarded or repaired here.
    """
    structure = read_pdb(path) if allow_external_bonds else protein_structure(path)
    if structure is None and (record.residues or record.heavy_atoms):
        raise ValueError("Output lost all protein residues")
    if structure is not None:
        validate_heavy_inventory(structure, record)
        by_key = {residue_key(r): r for r in structure.residues}
        by_residue: dict[int, set[str]] = defaultdict(set)
        for atom in structure.atoms:
            if atom.identity.element in {"H", "D"}:
                by_residue[atom.identity.residue_index].add(atom.identity.name)
        for item in record.residues:
            key = residue_key(item.residue)
            output = by_key.get(key)
            if output is None or output.name != item.state:
                raise ValueError(
                    f"Serialized protein state at {key} does not match {item.state}"
                )
            _check_hydrogens(
                item.state,
                by_residue[output.index],
                complete=complete,
                key=key,
                amber_names=True,
            )
            item.output_hydrogens = sorted(by_residue[output.index])
    record.output_sha256 = sha256_file(path)
    if report_path is not None:
        write_record(report_path, record)

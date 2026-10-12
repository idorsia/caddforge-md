"""Stable structure identities and strict legacy-PDB exchange boundaries.

PDB identifiers are export labels, never trajectory indices. All fixtures for
this module can be generated without reading experimental structures.
"""

from __future__ import annotations

import hashlib
import json
import math
import string
from collections import Counter
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


class ContractRecord(BaseModel):
    """Versioned records reject undocumented fields and invalid scalar values."""

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)


class PdbExportCapacityError(ValueError):
    """A valid structure exceeds the identifier capacity of a PDB export."""


class ResidueIdentity(ContractRecord):
    index: int = Field(ge=0)
    chain_index: int = Field(ge=0)
    chain_id: str
    number: str
    insertion_code: str = ""
    name: str


class AtomIdentity(ContractRecord):
    index: int = Field(ge=0)
    residue_index: int = Field(ge=0)
    name: str
    element: str
    source_id: str = ""
    formal_charge: int | None = None


class CrossLink(ContractRecord):
    atom_indices: tuple[int, int]
    kind: str
    source: Literal["CONECT", "SSBOND", "topology", "geometry"]


class ComponentInventory(ContractRecord):
    atoms: int = Field(ge=0)
    residues: int = Field(ge=0)
    residue_names: dict[str, int] = Field(default_factory=dict)
    water_residue_indices: list[int] = Field(default_factory=list)


class StructureManifest(ContractRecord):
    schema_version: Literal[1] = 1
    role: Literal["input", "pocket_hydrated", "periodic_system", "view", "prepared"]
    coordinate_units: Literal["angstrom", "nanometer"] = "angstrom"
    coordinate_frame: str
    source_sha256: str
    periodic: bool = False
    source_frame: int | None = None
    topology_path: str | None = None
    box_vectors_nm: list[list[float]] | None = None
    residues: list[ResidueIdentity]
    atoms: list[AtomIdentity]
    cross_links: list[CrossLink] = Field(default_factory=list)
    protein_states: dict[int, str] = Field(default_factory=dict)
    inventory: ComponentInventory
    export_atoms: dict[int, int] = Field(default_factory=dict)
    export_residues: dict[int, tuple[str, int, str]] = Field(default_factory=dict)
    retained_water_indices: list[int] = Field(default_factory=list)
    excluded_water_indices: list[int] = Field(default_factory=list)
    ghost_residue_indices: list[int] = Field(default_factory=list)
    sphere_center_angstrom: tuple[float, float, float] | None = None
    sphere_radius_angstrom: float | None = None


class PdbAtom(ContractRecord):
    identity: AtomIdentity
    serial: int
    record: Literal["ATOM", "HETATM"]
    xyz: tuple[float, float, float]
    altloc: str = ""
    occupancy: float = 1.0
    temperature_factor: float = 0.0


class PdbStructure(ContractRecord):
    atoms: list[PdbAtom]
    residues: list[ResidueIdentity]
    bonds: list[tuple[int, int, int]] = Field(default_factory=list)
    cross_links: list[CrossLink] = Field(default_factory=list)
    cryst1: str | None = None
    source_sha256: str
    raw_atom_count: int
    ter_count: int

    def manifest(self, *, role: str = "input") -> StructureManifest:
        """Capture the original identities before another parser renumbers them."""
        return StructureManifest(
            role=role,
            coordinate_frame=self.source_sha256,
            source_sha256=self.source_sha256,
            atoms=[a.identity for a in self.atoms],
            residues=self.residues,
            cross_links=self.cross_links,
            inventory=ComponentInventory(
                atoms=len(self.atoms),
                residues=len(self.residues),
                residue_names=dict(Counter(r.name for r in self.residues)),
                water_residue_indices=[
                    r.index for r in self.residues if r.name in WATER_NAMES
                ],
            ),
        )


WATER_NAMES = frozenset({"HOH", "WAT", "SOL", "TIP3", "TIP3P", "DOD"})
_CHAINS = string.ascii_uppercase + string.ascii_lowercase + string.digits


def sha256_file(path: Path) -> str:
    """Hash bytes without interpreting or logging a structure's contents."""
    with Path(path).open("rb") as handle:
        digest = (
            hashlib.file_digest(handle, "sha256")
            if hasattr(hashlib, "file_digest")
            else None
        )
        if digest is None:  # Python 3.10
            digest = hashlib.sha256()
            for block in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(block)
    return digest.hexdigest()


def write_record(path: Path, record: BaseModel | dict) -> None:
    """Write a JSON record atomically, including failures on validation paths."""
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = (
        record.model_dump(mode="json") if isinstance(record, BaseModel) else record
    )
    temporary = path.with_name(f".{path.name}.tmp")
    temporary.write_text(
        json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    temporary.replace(path)


def _decimal(field: str, label: str, low: int, high: int) -> int:
    value = field.strip()
    if not value or not value.lstrip("-").isdigit():
        raise ValueError(f"{label} must use decimal PDB encoding, got {field!r}")
    number = int(value)
    if not low <= number <= high:
        raise ValueError(f"{label} outside supported range {low}..{high}: {number}")
    return number


def read_pdb(path: Path, *, report_path: Path | None = None) -> PdbStructure:
    """Validate a single PDB model and select coherent alternate locations.

    Serial references are resolved before altloc reduction. Repeated residue
    addresses in different segments are rejected: Amber-facing identities must
    remain unique even for consumers that ignore TER. Error reports contain
    counts and a reason, never a dump of molecular coordinates.
    """
    path = Path(path)
    report = {
        "schema_version": 1,
        "path": str(path),
        "format": "pdb_decimal",
        "valid": False,
    }
    try:
        lines = path.read_text(encoding="ascii").splitlines()
        report["atom_count"] = sum(
            line[:6].strip() in {"ATOM", "HETATM"} for line in lines
        )
        report["ter_count"] = sum(line[:6].strip() == "TER" for line in lines)
        structure = _parse_pdb(lines, sha256_file(path))
        report.update(
            valid=True,
            residue_count=len(structure.residues),
            selected_atom_count=len(structure.atoms),
            bond_count=len(structure.bonds),
        )
        return structure
    except (ValueError, OSError) as exc:
        report["error"] = str(exc)
        raise ValueError(
            f"Invalid PDB {path}: {exc} (atoms={report.get('atom_count', 'unknown')})"
        ) from exc
    finally:
        if report_path is not None:
            write_record(report_path, report)


def _parse_pdb(lines: list[str], checksum: str) -> PdbStructure:
    atoms: list[PdbAtom] = []
    residues: list[ResidueIdentity] = []
    addresses: set[tuple[str, str, str]] = set()
    serials: set[int] = set()
    sites: set[tuple[int, str, str]] = set()
    previous = None
    segment = -1
    models = 0
    model_ended = False
    cryst1 = None
    for line in lines:
        record = line[:6].strip()
        if record == "MODEL":
            models += 1
            if models > 1 or atoms:
                raise ValueError("Exactly one MODEL is supported")
        if record in {"TER", "ENDMDL"}:
            previous = None
            if record == "ENDMDL":
                model_ended = True
            if record == "TER" and line[6:11].strip():
                serial = _decimal(line[6:11], "TER serial", 1, 99999)
                if serial in serials:
                    raise ValueError(f"Duplicate atom/TER serial {serial}")
                serials.add(serial)
        if record == "CRYST1":
            if cryst1 is not None and cryst1 != line:
                raise ValueError("Conflicting CRYST1 records")
            cryst1 = line
        if record not in {"ATOM", "HETATM"}:
            continue
        if model_ended:
            raise ValueError("Atom records after ENDMDL are not a single model")
        if len(line) < 54 or line[11:12] != " " or line[20:21] != " ":
            raise ValueError("Malformed or overflowing ATOM/HETATM fields")
        serial = _decimal(line[6:11], "Atom serial", 1, 99999)
        if serial in serials:
            raise ValueError(
                f"Duplicate atom/TER serial {serial}; connectivity would alias"
            )
        serials.add(serial)
        number = _decimal(line[22:26], "Residue number", -999, 9999)
        address = (line[21:22], str(number), line[26:27].strip())
        name = line[17:20].strip()
        if not name:
            raise ValueError("Empty residue name")
        if address != previous:
            if address in addresses:
                raise ValueError(
                    f"Repeated residue identity {address} across segments or atom blocks"
                )
            if previous is None or address[0] != previous[0]:
                segment += 1
            addresses.add(address)
            residues.append(
                ResidueIdentity(
                    index=len(residues),
                    chain_index=segment,
                    chain_id=address[0].strip(),
                    number=str(number),
                    insertion_code=address[2],
                    name=name,
                )
            )
            previous = address
        elif residues[-1].name != name:
            raise ValueError(f"Conflicting residue names at {address}")
        atom_name = line[12:16].strip()
        altloc = line[16:17].strip()
        site = (residues[-1].index, atom_name, altloc)
        if not atom_name or site in sites:
            raise ValueError(
                f"Duplicate/empty atom name in residue {address}: {atom_name!r}"
            )
        sites.add(site)
        xyz = tuple(float(line[start : start + 8]) for start in (30, 38, 46))
        if not all(math.isfinite(x) for x in xyz):
            raise ValueError("Non-finite coordinates")
        if any(len(f"{x:8.3f}") != 8 for x in xyz):
            raise ValueError("Coordinate field overflow")
        element = line[76:78].strip().title()
        if not element:
            # PDB alignment distinguishes alpha-carbon ' CA ' from calcium 'CA  '.
            # Full-width names such as C001/H123 still have one-letter elements.
            raw_name = line[12:16]
            letters = raw_name.strip().lstrip("0123456789")
            element = (
                letters[:1]
                if (
                    raw_name[0] == " "
                    or raw_name[0].isdigit()
                    or (len(letters) > 1 and letters[1].isdigit())
                )
                else letters[:2]
            ).title()
        charge_field = line[78:80].strip()
        charge = None
        if charge_field:
            if (
                len(charge_field) != 2
                or charge_field[0] not in "123456789"
                or charge_field[1] not in "+-"
            ):
                raise ValueError("Unsupported PDB formal-charge field")
            charge = int(charge_field[0]) * (1 if charge_field[1] == "+" else -1)
        atoms.append(
            PdbAtom(
                identity=AtomIdentity(
                    index=len(atoms),
                    residue_index=residues[-1].index,
                    name=atom_name,
                    element=element,
                    source_id=str(serial),
                    formal_charge=charge,
                ),
                serial=serial,
                record=record,
                xyz=xyz,
                altloc=altloc,
                occupancy=float(line[54:60].strip() or 1),
                temperature_factor=float(line[60:66].strip() or 0),
            )
        )
    if not atoms:
        raise ValueError("No ATOM/HETATM coordinates")
    # Choose one residue-level alternate conformer (sum occupancy, then A, then lexical).
    weights: dict[int, Counter] = {}
    for atom in atoms:
        if atom.altloc:
            weights.setdefault(atom.identity.residue_index, Counter())[
                atom.altloc
            ] += atom.occupancy
    choices = {
        r: min(w, key=lambda alt: (-w[alt], alt != "A", alt))
        for r, w in weights.items()
    }
    grouped: dict[tuple[int, str], list[PdbAtom]] = {}
    for atom in atoms:
        grouped.setdefault(
            (atom.identity.residue_index, atom.identity.name), []
        ).append(atom)
    selected = []
    remap = {}
    for (residue, _name), candidates in grouped.items():
        eligible = [
            a for a in candidates if not a.altloc or a.altloc == choices.get(residue)
        ]
        if not eligible:
            raise ValueError(
                f"Incomplete alternate conformer in residue index {residue}"
            )
        chosen = min(eligible, key=lambda a: (bool(a.altloc), -a.occupancy, a.serial))
        selected.append(
            chosen.model_copy(
                update={
                    "identity": chosen.identity.model_copy(
                        update={"index": len(selected)}
                    )
                }
            )
        )
        for atom in candidates:
            remap[atom.serial] = len(selected) - 1
    raw_directed: Counter = Counter()
    for line in lines:
        if line[:6].strip() != "CONECT":
            continue
        fields = [
            line[i : i + 5] for i in range(6, len(line), 5) if line[i : i + 5].strip()
        ]
        if len(fields) < 2:
            raise ValueError("CONECT needs a source and at least one endpoint")
        endpoints = [_decimal(f, "CONECT serial", 1, 99999) for f in fields]
        if any(serial not in remap for serial in endpoints):
            raise ValueError("CONECT endpoint does not resolve to exactly one atom")
        for end in endpoints[1:]:
            pair = (remap[endpoints[0]], remap[end])
            if pair[0] == pair[1]:
                raise ValueError("CONECT self-bond after alternate-location selection")
            raw_directed[endpoints[0], end] += 1
    directed: Counter = Counter()
    for (start, end), order in raw_directed.items():
        pair = (remap[start], remap[end])
        # Parallel alternate conformers describe the same bond, not higher order.
        directed[pair] = max(directed[pair], order)
    pairs = {tuple(sorted(pair)) for pair in directed}
    bonds = [(a, b, max(directed[a, b], directed[b, a])) for a, b in sorted(pairs)]
    links = [
        CrossLink(atom_indices=(a, b), kind="covalent", source="CONECT")
        for a, b, _ in bonds
        if selected[a].identity.residue_index != selected[b].identity.residue_index
    ]
    for line in lines:
        if line[:6].strip() != "SSBOND":
            continue
        ends = []
        for chain_col, number_col, insertion_col in ((15, 17, 21), (29, 31, 35)):
            key = (
                line[chain_col : chain_col + 1].strip(),
                str(
                    _decimal(
                        line[number_col : number_col + 4], "SSBOND residue", -999, 9999
                    )
                ),
                line[insertion_col : insertion_col + 1].strip(),
            )
            matches = [
                a.identity.index
                for a in selected
                if a.identity.name == "SG"
                and (
                    residues[a.identity.residue_index].chain_id,
                    residues[a.identity.residue_index].number,
                    residues[a.identity.residue_index].insertion_code,
                )
                == key
            ]
            if len(matches) != 1:
                raise ValueError(f"SSBOND endpoint is ambiguous or absent: {key}")
            ends.append(matches[0])
        pair = tuple(sorted(ends))
        if pair[0] == pair[1]:
            raise ValueError("SSBOND self-bond")
        if pair not in pairs:
            bonds.append((*pair, 1))
            links.append(
                CrossLink(atom_indices=pair, kind="disulfide", source="SSBOND")
            )
            pairs.add(pair)
    return PdbStructure(
        atoms=selected,
        residues=residues,
        bonds=bonds,
        cross_links=links,
        cryst1=cryst1,
        source_sha256=checksum,
        raw_atom_count=len(atoms),
        ter_count=sum(line[:6].strip() == "TER" for line in lines),
    )


def write_pdb_subset(
    structure: PdbStructure,
    path: Path,
    indices: list[int],
    *,
    preserve_box: bool = False,
) -> StructureManifest:
    """Export a subset, retaining a validation report even if it cannot fit PDB."""
    report = {
        "schema_version": 1,
        "path": str(path),
        "format": "pdb_decimal",
        "valid": False,
        "atom_count": len(indices),
        "source_atom_count": len(structure.atoms),
    }
    try:
        manifest = _write_pdb_subset(
            structure, path, indices, preserve_box=preserve_box
        )
        report.update(valid=True, residue_count=len(manifest.export_residues))
        return manifest
    except ValueError as exc:
        report["error"] = str(exc)
        raise
    finally:
        write_record(path.with_suffix(".validation.json"), report)


def _write_pdb_subset(
    structure: PdbStructure,
    path: Path,
    indices: list[int],
    *,
    preserve_box: bool = False,
) -> StructureManifest:
    """Export a bounded structure with reversible IDs, TER, and remapped bonds.

    Cutting a covalent bond is rejected. A caller must explicitly model the
    chemistry of such a split rather than dropping connectivity records.
    """
    if not indices or len(set(indices)) != len(indices):
        raise ValueError("PDB export requires nonempty unique atom indices")
    wanted = set(indices)
    if not wanted <= set(range(len(structure.atoms))):
        raise ValueError("PDB export atom index outside topology")
    for a, b, _ in structure.bonds:
        if (a in wanted) != (b in wanted):
            raise ValueError(
                f"Cannot split covalent bond between atom indices {a} and {b}"
            )
    atoms = [structure.atoms[i] for i in sorted(indices)]
    residue_indices = list(dict.fromkeys(a.identity.residue_index for a in atoms))
    mapping: dict[int, tuple[str, int, str]] = {}
    chain = -1
    number = 9999
    previous_chain = None
    for index in residue_indices:
        residue = structure.residues[index]
        if residue.chain_index != previous_chain or number == 9999:
            chain += 1
            number = 0
        if chain >= len(_CHAINS):
            raise PdbExportCapacityError(
                f"PDB export {path}: no unique chain/residue identifiers for {len(residue_indices)} residues"
            )
        number += 1
        mapping[index] = (_CHAINS[chain], number, "")
        previous_chain = residue.chain_index
    count = len(atoms) + chain + 1
    if count > 99999:
        raise PdbExportCapacityError(
            f"PDB export {path}: {len(atoms)} atoms + {chain + 1} TER records exceed 99,999 serials"
        )
    lines = [structure.cryst1] if preserve_box and structure.cryst1 else []
    serial = 1
    atom_map = {}
    last_chain = None
    for atom in atoms:
        identity = atom.identity
        residue = structure.residues[identity.residue_index]
        chain_id, resnum, insertion = mapping[identity.residue_index]
        if last_chain is not None and chain_id != last_chain:
            lines.append(f"TER   {serial:5d}")
            serial += 1
        last_chain = chain_id
        atom_map[identity.index] = serial
        if len(identity.name) > 4 or len(residue.name) > 3 or len(identity.element) > 2:
            raise ValueError(
                f"PDB export {path}: atom/residue/element name exceeds field width"
            )
        xyz = [f"{v:8.3f}" for v in atom.xyz]
        if any(len(v) != 8 for v in xyz):
            raise ValueError(f"PDB export {path}: coordinate field overflow")
        scalars = [f"{v:6.2f}" for v in (atom.occupancy, atom.temperature_factor)]
        if any(len(v) != 6 for v in scalars):
            raise ValueError(f"PDB export {path}: occupancy/temperature field overflow")
        name = (
            identity.name.ljust(4)
            if len(identity.element) == 2 or len(identity.name) == 4
            else f" {identity.name:<3}"
        )
        charge = identity.formal_charge
        if charge is not None and abs(charge) > 9:
            raise ValueError("Formal charge cannot be represented in PDB")
        charge_text = f"{abs(charge)}{'+' if charge > 0 else '-'}" if charge else "  "
        lines.append(
            f"{atom.record:<6}{serial:5d} {name} {residue.name:>3} {chain_id}{resnum:4d}{insertion or ' '}   "
            + "".join(xyz)
            + "".join(scalars)
            + f"          {identity.element:>2}{charge_text}"
        )
        serial += 1
    lines.append(f"TER   {serial:5d}")
    for a, b, order in structure.bonds:
        if a in wanted and b in wanted:
            if not 1 <= order <= 3:
                raise ValueError("Unsupported PDB bond multiplicity")
            lines.append(f"CONECT{atom_map[a]:5d}" + f"{atom_map[b]:5d}" * order)
    lines.append("END")
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp")
    try:
        temporary.write_text("\n".join(lines) + "\n", encoding="ascii")
        read_pdb(temporary)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)
    manifest = structure.manifest()
    manifest.atoms = [a.identity for a in atoms]
    manifest.residues = [structure.residues[i] for i in residue_indices]
    manifest.cross_links = [
        link for link in structure.cross_links if set(link.atom_indices) <= wanted
    ]
    manifest.inventory = ComponentInventory(
        atoms=len(atoms),
        residues=len(residue_indices),
        residue_names=dict(Counter(r.name for r in manifest.residues)),
        water_residue_indices=[
            r.index for r in manifest.residues if r.name in WATER_NAMES
        ],
    )
    manifest.export_atoms = atom_map
    manifest.export_residues = mapping
    write_record(path.with_suffix(".identity.json"), manifest)
    return manifest

"""Recorded covalent cross-links and boundary validation for receptor preparation."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Literal
from pydantic import Field

from .protein_states import residue_key, topology_residue_key
from .structure_contract import ContractRecord, PdbStructure, ResidueIdentity


def write_protein_links(
    path: Path, record: "ProteinLinkRecord"
) -> list[dict[str, Any]]:
    """Restore validated protein links using the current file's unique serials."""
    from .structure_contract import read_pdb

    structure = read_pdb(path)
    validation = validate_protein_links(structure, record)
    atoms = {
        (residue_key(structure.residues[a.identity.residue_index]), a.identity.name): a
        for a in structure.atoms
    }
    existing = {frozenset((a, b)) for a, b, _ in structure.bonds}
    added = []
    for link in record.links:
        first, second = atoms[link.first.key()], atoms[link.second.key()]
        if frozenset((first.identity.index, second.identity.index)) not in existing:
            added.append(f"CONECT{first.serial:5d}{second.serial:5d}\n")
    if added:
        lines = [
            line
            for line in path.read_text().splitlines(keepends=True)
            if line[:6].strip() != "END"
        ]
        path.write_text("".join(lines + added + ["END\n"]))
        read_pdb(path)
    return validation


class LinkAtom(ContractRecord):
    residue: ResidueIdentity
    atom_name: str

    def key(self) -> tuple[str, str]:
        return residue_key(self.residue), self.atom_name


class ProteinLink(ContractRecord):
    first: LinkAtom
    second: LinkAtom
    kind: Literal["disulfide", "covalent"]
    source: Literal["CONECT", "SSBOND", "topology", "geometry"]
    input_distance_angstrom: float


class ProteinLinkRecord(ContractRecord):
    schema_version: Literal[1] = 1
    source_sha256: str
    links: list[ProteinLink]
    detection_min_angstrom: float = 1.8
    detection_max_angstrom: float = 2.3
    validation_min_angstrom: float = 1.7
    validation_max_angstrom: float = 2.5
    residue_mappings: list[dict[str, str]] = Field(default_factory=list)

    def disulfide_residue_indices(self) -> set[int]:
        return {
            end.residue.index
            for link in self.links
            if link.kind == "disulfide"
            for end in (link.first, link.second)
        }

    def protected_residue_keys(self) -> set[str]:
        return {
            residue_key(end.residue)
            for link in self.links
            for end in (link.first, link.second)
        }


def detect_protein_links(structure: PdbStructure) -> ProteinLinkRecord:
    """Establish links once; geometry may fill absent disulfide records.

    Geometric detection uses SG pairs at 1.8–2.3 Å. More than one candidate for
    either sulfur is an error, including candidates conflicting with an explicit
    link. Output validation allows modest stretching to 2.5 Å without re-inferring
    a different sulfur chemistry. These are integrity gates, not energy restraints.
    """
    links: dict[tuple[int, int], ProteinLink] = {}
    for link in structure.cross_links:
        a, b = [structure.atoms[i] for i in link.atom_indices]
        ra, rb = [structure.residues[atom.identity.residue_index] for atom in (a, b)]
        # Ordinary sequential peptide bonds are not side-chain cross-links.
        if (
            (a.identity.name, b.identity.name) in {("C", "N"), ("N", "C")}
            and ra.chain_index == rb.chain_index
            and abs(ra.index - rb.index) == 1
        ):
            continue
        disulfide = (
            a.identity.name == b.identity.name == "SG"
            and ra.name in {"CYS", "CYX", "CYM"}
            and rb.name in {"CYS", "CYX", "CYM"}
        )
        pair = tuple(sorted(link.atom_indices))
        links[pair] = ProteinLink(
            first=LinkAtom(residue=ra, atom_name=a.identity.name),
            second=LinkAtom(residue=rb, atom_name=b.identity.name),
            kind="disulfide" if disulfide else "covalent",
            source=link.source,
            input_distance_angstrom=math.dist(a.xyz, b.xyz),
        )
    sulfurs = [
        a
        for a in structure.atoms
        if a.identity.name == "SG"
        and structure.residues[a.identity.residue_index].name in {"CYS", "CYX", "CYM"}
    ]
    candidates: dict[int, set[int]] = {a.identity.index: set() for a in sulfurs}
    for pair, link in links.items():
        if link.kind == "disulfide":
            candidates[pair[0]].add(pair[1])
            candidates[pair[1]].add(pair[0])
    for i, first in enumerate(sulfurs):
        for second in sulfurs[i + 1 :]:
            if 1.8 <= math.dist(first.xyz, second.xyz) <= 2.3:
                candidates[first.identity.index].add(second.identity.index)
                candidates[second.identity.index].add(first.identity.index)
    ambiguous = [i for i, partners in candidates.items() if len(partners) > 1]
    if ambiguous:
        keys = [
            residue_key(structure.residues[structure.atoms[i].identity.residue_index])
            for i in ambiguous
        ]
        raise ValueError(f"Ambiguous disulfide pairing at {', '.join(keys)}")
    for first, partners in candidates.items():
        for second in partners:
            pair = tuple(sorted((first, second)))
            if pair in links:
                continue
            a, b = [structure.atoms[i] for i in pair]
            links[pair] = ProteinLink(
                first=LinkAtom(
                    residue=structure.residues[a.identity.residue_index],
                    atom_name=a.identity.name,
                ),
                second=LinkAtom(
                    residue=structure.residues[b.identity.residue_index],
                    atom_name=b.identity.name,
                ),
                kind="disulfide",
                source="geometry",
                input_distance_angstrom=math.dist(a.xyz, b.xyz),
            )
    record = ProteinLinkRecord(
        source_sha256=structure.source_sha256, links=[links[k] for k in sorted(links)]
    )
    validate_protein_links(structure, record)
    return record


def validate_protein_links(
    structure: PdbStructure, record: ProteinLinkRecord
) -> list[dict[str, Any]]:
    """Compare an output to recorded partners, including geometry and thiol hydrogen loss."""
    atoms = {
        (residue_key(structure.residues[a.identity.residue_index]), a.identity.name): a
        for a in structure.atoms
    }
    report: list[dict[str, Any]] = []
    expected_sulfur_pairs = {
        frozenset((link.first.key(), link.second.key()))
        for link in record.links
        if link.kind == "disulfide"
    }
    for observed in structure.cross_links:
        first, second = [structure.atoms[i] for i in observed.atom_indices]
        if first.identity.name == second.identity.name == "SG":
            pair = frozenset(
                (residue_key(structure.residues[a.identity.residue_index]), "SG")
                for a in (first, second)
            )
            if pair not in expected_sulfur_pairs:
                raise ValueError("Output introduced a different disulfide partner")
    for link in record.links:
        first, second = atoms.get(link.first.key()), atoms.get(link.second.key())
        label = f"{link.first.key()} -- {link.second.key()}"
        if first is None or second is None:
            raise ValueError(f"Recorded covalent link lost an endpoint: {label}")
        distance = math.dist(first.xyz, second.xyz)
        if link.kind == "disulfide":
            if any(
                structure.residues[a.identity.residue_index].name not in {"CYS", "CYX"}
                for a in (first, second)
            ):
                raise ValueError(f"Disulfide endpoint residue state changed: {label}")
            if any(
                (residue_key(end.residue), "HG") in atoms
                for end in (link.first, link.second)
            ):
                raise ValueError(f"Disulfide endpoint has a thiol hydrogen: {label}")
            if (
                not record.validation_min_angstrom
                <= distance
                <= record.validation_max_angstrom
            ):
                raise ValueError(
                    f"Disulfide integrity failed for {label}: SG–SG distance {distance:.3f} Å"
                )
        elif distance <= 0 or abs(distance - link.input_distance_angstrom) > 0.25:
            raise ValueError(
                f"Covalent link geometry changed for {label}: {distance:.3f} Å"
            )
        report.append(
            {
                "first": link.first.key(),
                "second": link.second.key(),
                "kind": link.kind,
                "distance_angstrom": distance,
                "source": link.source,
            }
        )
    return report


def apply_protein_links(topology: Any, record: ProteinLinkRecord) -> None:
    """Reapply known bonds before hydrogen/template assignment, without distance detection."""
    atoms: dict[tuple[str, str], Any] = {}
    for atom in topology.atoms():
        key = (topology_residue_key(atom.residue), atom.name)
        if key in atoms:
            raise ValueError(f"Ambiguous topology atom identity: {key}")
        atoms[key] = atom
    bonds = {frozenset((a.index, b.index)) for a, b in topology.bonds()}
    expected_sulfur_pairs = {
        frozenset((link.first.key(), link.second.key()))
        for link in record.links
        if link.kind == "disulfide"
    }
    for first, second in topology.bonds():
        if first.name == second.name == "SG" and first.residue != second.residue:
            pair = frozenset(
                (topology_residue_key(a.residue), a.name) for a in (first, second)
            )
            if pair not in expected_sulfur_pairs:
                raise ValueError(
                    "Topology introduced a different disulfide partner before hydrogen repair"
                )
    for link in record.links:
        first, second = atoms.get(link.first.key()), atoms.get(link.second.key())
        if first is None or second is None:
            raise ValueError(
                f"Cannot rebuild recorded link {link.first.key()} -- {link.second.key()}"
            )
        pair = frozenset((first.index, second.index))
        if pair not in bonds:
            topology.addBond(first, second)
            bonds.add(pair)

"""Lossless topology companion for GRAND trajectories, independent of PDB IDs."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Literal

from pydantic import Field, model_validator
from ..protein_states import ProteinStateRecord
from ..protein_links import ProteinLinkRecord

from ..structure_contract import (
    AtomIdentity,
    ContractRecord,
    CrossLink,
    PdbAtom,
    PdbStructure,
    ResidueIdentity,
    StructureManifest,
    WATER_NAMES,
    write_pdb_subset,
    write_record,
)


class TopologyBond(ContractRecord):
    atoms: tuple[int, int]
    order: int | None = None
    type: Literal["Single", "Double", "Triple", "Aromatic", "Amide"] | None = None


class TrajectoryTopology(ContractRecord):
    """Complete atom order, residue identity, bonds and reference periodic cell.

    The reference cell is not a substitute for per-frame trajectory box vectors.
    Chain/residue labels may repeat; indices are the authoritative identity.
    """

    schema_version: Literal[1, 2] = 1
    format: Literal["grand_topology"] = "grand_topology"
    chains: list[str]
    residues: list[ResidueIdentity]
    atoms: list[AtomIdentity]
    bonds: list[TopologyBond]
    reference_box_vectors_nm: list[list[float]] | None = None
    atom_order_sha256: str = ""
    source_identity_path: str | None = None
    protein_states: ProteinStateRecord | None = None
    protein_links: ProteinLinkRecord | None = None
    ligand_template_sha256: str | None = None
    ligand_atom_mapping: dict[int, int] = Field(default_factory=dict)
    resolved_ligand_file: str | None = None
    resolved_ligand_sha256: str | None = None
    ligand_binding_file: str | None = None
    ligand_binding_sha256: str | None = None

    @model_validator(mode="after")
    def validate_indices(self) -> "TrajectoryTopology":
        if [r.index for r in self.residues] != list(range(len(self.residues))):
            raise ValueError("Residue indices must be contiguous in trajectory order")
        if [a.index for a in self.atoms] != list(range(len(self.atoms))):
            raise ValueError("Atom indices must be contiguous in trajectory order")
        if any(r.chain_index >= len(self.chains) for r in self.residues):
            raise ValueError("Residue refers to an absent chain")
        if any(a.residue_index >= len(self.residues) for a in self.atoms):
            raise ValueError("Atom refers to an absent residue")
        for sequence in (
            [r.chain_index for r in self.residues],
            [a.residue_index for a in self.atoms],
        ):
            if sequence != sorted(sequence):
                raise ValueError(
                    "Topology atoms/residues must be contiguous within parents"
                )
        pairs = set()
        for bond in self.bonds:
            a, b = bond.atoms
            if a == b or not (0 <= a < len(self.atoms) and 0 <= b < len(self.atoms)):
                raise ValueError("Invalid topology bond endpoints")
            pair = tuple(sorted(bond.atoms))
            if pair in pairs:
                raise ValueError("Duplicate topology bond")
            pairs.add(pair)
        if self.reference_box_vectors_nm is not None:
            import numpy as np

            box = np.asarray(self.reference_box_vectors_nm)
            if (
                box.shape != (3, 3)
                or not np.isfinite(box).all()
                or np.linalg.det(box) <= 0
            ):
                raise ValueError("Invalid reference periodic box")
        checksum = hashlib.sha256(
            json.dumps([a.model_dump() for a in self.atoms], sort_keys=True).encode()
        ).hexdigest()
        if self.atom_order_sha256 and self.atom_order_sha256 != checksum:
            raise ValueError("Topology atom-order checksum mismatch")
        self.atom_order_sha256 = checksum
        references = (
            self.resolved_ligand_file,
            self.resolved_ligand_sha256,
            self.ligand_binding_file,
            self.ligand_binding_sha256,
        )
        if self.schema_version == 1 and any(value is not None for value in references):
            raise ValueError("Resolved ligand references require topology schema 2")
        if self.schema_version == 2:
            if (
                not all(references)
                or not self.ligand_template_sha256
                or not self.ligand_atom_mapping
            ):
                raise ValueError(
                    "Topology schema 2 requires resolved ligand, binding evidence and atom mapping"
                )
            for name in (self.resolved_ligand_file, self.ligand_binding_file):
                if Path(name).is_absolute() or ".." in Path(name).parts or "\\" in name:
                    raise ValueError(
                        "Topology ligand artifact path must stay inside the archive"
                    )
            keys = set(self.ligand_atom_mapping)
            if not keys <= set(range(len(self.atoms))) or set(
                self.ligand_atom_mapping.values()
            ) != set(range(len(keys))):
                raise ValueError(
                    "Resolved ligand atom mapping must be a complete bijection"
                )
            residues = {self.atoms[i].residue_index for i in keys}
            if len(residues) != 1 or keys != {
                a.index for a in self.atoms if a.residue_index in residues
            }:
                raise ValueError(
                    "Resolved ligand mapping must cover exactly one complete residue"
                )
        return self

    @classmethod
    def from_openmm(
        cls, topology: Any, *, source_identity_path: str | None = None
    ) -> "TrajectoryTopology":
        from openmm import unit

        box = topology.getPeriodicBoxVectors()
        return cls(
            chains=[c.id for c in topology.chains()],
            residues=[
                ResidueIdentity(
                    index=r.index,
                    chain_index=r.chain.index,
                    chain_id=r.chain.id,
                    number=r.id,
                    insertion_code=r.insertionCode,
                    name=r.name,
                )
                for r in topology.residues()
            ],
            atoms=[
                AtomIdentity(
                    index=a.index,
                    residue_index=a.residue.index,
                    name=a.name,
                    element=a.element.symbol if a.element else "",
                    source_id=a.id,
                    formal_charge=getattr(a, "formalCharge", None),
                )
                for a in topology.atoms()
            ],
            bonds=[
                TopologyBond(
                    atoms=(a.index, b.index),
                    order=bond.order,
                    type=str(bond.type) if bond.type is not None else None,
                )
                for bond in topology.bonds()
                for a, b in [bond]
            ],
            reference_box_vectors_nm=(
                [
                    [float(v) for v in vector]
                    for vector in box.value_in_unit(unit.nanometer)
                ]
                if box is not None
                else None
            ),
            source_identity_path=source_identity_path,
        )

    def to_openmm(self) -> Any:
        from openmm import Vec3, app, unit

        topology = app.Topology()
        chains = [topology.addChain(name) for name in self.chains]
        residues = [
            topology.addResidue(
                r.name,
                chains[r.chain_index],
                id=r.number,
                insertionCode=r.insertion_code,
            )
            for r in self.residues
        ]
        atoms = [
            topology.addAtom(
                a.name,
                app.Element.getBySymbol(a.element) if a.element else None,
                residues[a.residue_index],
                id=a.source_id,
                formalCharge=a.formal_charge,
            )
            for a in self.atoms
        ]
        for bond in self.bonds:
            topology.addBond(
                atoms[bond.atoms[0]],
                atoms[bond.atoms[1]],
                type=getattr(app, bond.type) if bond.type else None,
                order=bond.order,
            )
        if self.reference_box_vectors_nm is not None:
            topology.setPeriodicBoxVectors(
                tuple(Vec3(*v) for v in self.reference_box_vectors_nm) * unit.nanometer
            )
        return topology

    def to_mdtraj(self) -> Any:
        import mdtraj as md

        topology = md.Topology()
        chains = [topology.add_chain(chain_id=name) for name in self.chains]
        residues = [
            topology.add_residue(
                r.name,
                chains[r.chain_index],
                resSeq=int(r.number) if r.number.lstrip("-").isdigit() else r.index + 1,
                segment_id=r.insertion_code,
            )
            for r in self.residues
        ]
        atoms = [
            topology.add_atom(
                a.name,
                (
                    md.element.get_by_symbol(a.element)
                    if a.element
                    else md.element.virtual
                ),
                residues[a.residue_index],
                serial=a.index + 1,
                formal_charge=a.formal_charge,
            )
            for a in self.atoms
        ]
        for bond in self.bonds:
            topology.add_bond(
                atoms[bond.atoms[0]],
                atoms[bond.atoms[1]],
                type=getattr(md.core.topology, bond.type) if bond.type else None,
                order=bond.order,
            )
        return topology


def write_topology(
    topology: Any,
    path: Path,
    *,
    source_identity_path: str | None = None,
    protein_states: ProteinStateRecord | None = None,
    protein_links: ProteinLinkRecord | None = None,
    ligand_template_sha256: str | None = None,
    ligand_atom_mapping: dict[int, int] | None = None,
    resolved_ligand_path: Path | None = None,
    ligand_binding_path: Path | None = None,
) -> TrajectoryTopology:
    """Persist topology before any fixed-width PDB writer can alias identifiers."""
    record = TrajectoryTopology.from_openmm(
        topology, source_identity_path=source_identity_path
    )
    record.protein_states = protein_states
    record.protein_links = protein_links
    record.ligand_template_sha256 = ligand_template_sha256
    record.ligand_atom_mapping = ligand_atom_mapping or {}
    if (resolved_ligand_path is None) != (ligand_binding_path is None):
        raise ValueError("Resolved ligand and binding report must be supplied together")
    if resolved_ligand_path is not None:
        from ..structure_contract import sha256_file

        record.schema_version = 2
        record.resolved_ligand_file = str(
            resolved_ligand_path.resolve().relative_to(path.parent.resolve())
        )
        record.resolved_ligand_sha256 = sha256_file(resolved_ligand_path)
        record.ligand_binding_file = str(
            ligand_binding_path.resolve().relative_to(path.parent.resolve())
        )
        record.ligand_binding_sha256 = sha256_file(ligand_binding_path)
    record = TrajectoryTopology.model_validate(record.model_dump())
    write_record(path, record)
    write_record(
        path.with_suffix(".validation.json"),
        {
            "schema_version": 1,
            "format": "grand_topology",
            "valid": True,
            "atom_count": len(record.atoms),
            "residue_count": len(record.residues),
            "bond_count": len(record.bonds),
            "atom_order_sha256": record.atom_order_sha256,
            "legacy_pdb_role": "view_only",
        },
    )
    return record


def read_topology(path: Path) -> TrajectoryTopology:
    record = TrajectoryTopology.model_validate_json(path.read_text(encoding="utf-8"))
    if record.schema_version == 2:
        from ..structure_contract import sha256_file
        from ..ligand_chemistry import load_authoritative_ligand

        for name, checksum in (
            (record.resolved_ligand_file, record.resolved_ligand_sha256),
            (record.ligand_binding_file, record.ligand_binding_sha256),
        ):
            target = (path.parent / name).resolve()
            if not target.is_relative_to(path.parent.resolve()):
                raise ValueError("Resolved ligand artifact escapes topology directory")
            if not target.is_file() or sha256_file(target) != checksum:
                raise ValueError(
                    f"Resolved ligand artifact missing or checksum mismatch: {name}"
                )
        report = json.loads((path.parent / record.ligand_binding_file).read_text())
        if (
            report.get("schema_version") != 1
            or report.get("status") != "completed"
            or report.get("resolved_ligand_sha256") != record.resolved_ligand_sha256
            or report.get("template_sha256") != record.ligand_template_sha256
        ):
            raise ValueError("Resolved ligand binding evidence does not match topology")
        ligand = load_authoritative_ligand(path.parent / record.resolved_ligand_file)
        mapping = record.ligand_atom_mapping
        if ligand.GetNumAtoms() != len(mapping):
            raise ValueError(
                "Resolved ligand inventory does not match topology mapping"
            )
        if any(
            record.atoms[i].element != ligand.GetAtomWithIdx(t).GetSymbol()
            for i, t in mapping.items()
        ):
            raise ValueError("Resolved ligand mapping contradicts topology elements")
        observed = {
            frozenset(mapping[i] for i in b.atoms)
            for b in record.bonds
            if set(b.atoms) <= set(mapping)
        }
        expected = {
            frozenset((b.GetBeginAtomIdx(), b.GetEndAtomIdx()))
            for b in ligand.GetBonds()
        }
        if observed != expected:
            raise ValueError("Resolved ligand graph does not match topology mapping")
    return record


def write_trajectory_subset(
    record: TrajectoryTopology,
    coordinates_nm: Any,
    path: Path,
    indices: list[int],
    *,
    ligand_resname: str,
) -> StructureManifest:
    """Export selected coordinates directly from stable topology, never through a PDB parse."""
    import numpy as np

    coordinates = np.asarray(coordinates_nm)
    if (
        coordinates.shape != (len(record.atoms), 3)
        or not np.isfinite(coordinates).all()
    ):
        raise ValueError("Trajectory coordinates do not match the topology companion")
    structure = PdbStructure(
        atoms=[
            PdbAtom(
                identity=a,
                serial=a.index + 1,
                record=(
                    "HETATM"
                    if record.residues[a.residue_index].name
                    in WATER_NAMES | {ligand_resname}
                    else "ATOM"
                ),
                xyz=tuple(float(v) for v in coordinates[a.index] * 10),
            )
            for a in record.atoms
        ],
        residues=record.residues,
        bonds=[(*b.atoms, b.order or 1) for b in record.bonds],
        cross_links=[
            CrossLink(atom_indices=b.atoms, kind="covalent", source="topology")
            for b in record.bonds
            if record.atoms[b.atoms[0]].residue_index
            != record.atoms[b.atoms[1]].residue_index
        ],
        source_sha256=record.atom_order_sha256,
        raw_atom_count=len(record.atoms),
        ter_count=0,
    )
    return write_pdb_subset(structure, path, indices)

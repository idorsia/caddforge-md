"""Lossless atom ordering and explicit connectivity for simulation artifacts."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any


def topology_record(topology: Any) -> dict:
    """Record the actual engine topology, without inferring missing bonds."""
    atoms = list(topology.atoms())
    record = {
        "version": 1,
        "atoms": [
            {
                "index": a.index,
                "name": a.name,
                "element": a.element.symbol if a.element else None,
                "residue_index": a.residue.index,
                "residue_name": a.residue.name,
                "residue_id": a.residue.id,
                "insertion_code": getattr(a.residue, "insertionCode", ""),
                "chain_index": a.residue.chain.index,
                "chain_id": a.residue.chain.id,
            }
            for a in atoms
        ],
        "bonds": [
            {"atoms": [b[0].index, b[1].index], "order": getattr(b, "order", None)}
            for b in topology.bonds()
        ],
        "bond_orders": "Only explicitly recorded orders are known; null means unknown",
    }
    record["identity_sha256"] = hashlib.sha256(
        json.dumps(record, sort_keys=True).encode()
    ).hexdigest()
    return record


def load_topology(path: Path) -> Any:
    """Load native topology files or our explicit atom/connectivity record."""
    import mdtraj as md

    if path.suffix.lower() != ".json":
        return md.load_topology(str(path))
    record = json.loads(path.read_text())
    if record.get("version") != 1 or not record.get("atoms"):
        raise ValueError("Unsupported or empty trajectory topology record")
    claimed = record.get("identity_sha256")
    if claimed:
        content = {key: value for key, value in record.items() if key != "identity_sha256"}
        if hashlib.sha256(json.dumps(content, sort_keys=True).encode()).hexdigest() != claimed:
            raise ValueError("Topology identity checksum does not match its contents")
    topology = md.Topology()
    chains, residues = {}, {}
    for index, a in enumerate(record["atoms"]):
        if a["index"] != index:
            raise ValueError("Topology atom order is not contiguous")
        chain = chains.setdefault(a["chain_index"], None)
        if chain is None:
            chains[a["chain_index"]] = chain = topology.add_chain(a["chain_id"])
        key = a["residue_index"]
        if key not in residues:
            try:
                res_seq = int(a["residue_id"])
            except ValueError:
                res_seq = key + 1
            residues[key] = topology.add_residue(
                a["residue_name"], chain, resSeq=res_seq
            )
        element = md.element.get_by_symbol(a["element"]) if a["element"] else None
        topology.add_atom(a["name"], element, residues[key])
    atoms = list(topology.atoms)
    for bond in record["bonds"]:
        i, j = bond["atoms"]
        if i == j or min(i, j) < 0 or max(i, j) >= len(atoms):
            raise ValueError("Topology contains an invalid bond index")
        topology.add_bond(atoms[i], atoms[j], order=bond.get("order"))
    return topology


def atom_identity(topology: Any) -> list[tuple]:
    """Compare exact ordered identities when accepting a common reference."""
    return [
        (
            a.name,
            a.element.symbol if a.element else None,
            a.residue.index,
            a.residue.name,
            a.residue.resSeq,
            a.residue.chain.index,
        )
        for a in topology.atoms
    ]

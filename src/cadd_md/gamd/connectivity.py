"""Join Amber connectivity to the PDB atom labels used by GaMD selections."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from cadd_md.trajectory_metadata import load_topology
from caddforge.core.filesystem import file_sha256

COMPANION = "bonded_topology.json"


def analysis_topology(path: Path, companion: Path | None = None) -> Any:
    """Keep MDTraj's PDB labels and serials, replacing all inferred bonds."""
    import mdtraj as md

    pdb = md.load_topology(str(path))
    with path.open() as handle:
        rows = [line for line in handle if line.startswith(("ATOM  ", "HETATM"))]
    if companion is None:
        if any(not row[6:11].strip().isdigit() for row in rows):
            raise ValueError("Extended PDB serials require prepared Amber connectivity")
        return pdb

    amber = load_topology(companion)
    if len(rows) != amber.n_atoms or pdb.n_atoms != amber.n_atoms:
        raise ValueError("PDB and prepared Amber atom counts differ")
    # PDB parsing can standardize atom and residue names. Compare the raw
    # OpenMM writer fields against Amber before retaining parsed identities.
    result = md.Topology()
    chains, residues = {}, {}
    for row, atom, source in zip(rows, pdb.atoms, amber.atoms):
        symbol = (
            source.element.symbol
            if source.element and source.element != md.element.virtual_site
            else "EP"
        )
        if (
            row[12:16].strip() != source.name[:4].strip()
            or row[17:20].strip() != source.residue.name[:3].strip()
            or row[76:78].strip().upper() != symbol.upper()
            or atom.residue.index != source.residue.index
            or atom.index != source.index
        ):
            raise ValueError(
                f"PDB and prepared Amber atom correspondence differs at {atom.index}"
            )
        residue = atom.residue
        chain = residue.chain
        if chain.index not in chains:
            chains[chain.index] = result.add_chain(chain.chain_id)
        if residue.index not in residues:
            residues[residue.index] = result.add_residue(
                residue.name,
                chains[chain.index],
                resSeq=residue.resSeq,
                segment_id=residue.segment_id,
            )
        result.add_atom(
            atom.name, atom.element, residues[residue.index], serial=atom.serial
        )
    for left, right in amber.bonds:
        result.add_bond(result.atom(left.index), result.atom(right.index))
    return result


def replica_topology(directory: Path, record: dict[str, Any]) -> Any:
    """Require the exact companion file for records declaring connectivity."""
    path = directory / record["topology"]
    if "bonded_topology" not in record and "bonded_topology_sha256" not in record:
        return analysis_topology(path)
    companion = directory / COMPANION
    if record.get("bonded_topology") != COMPANION or file_sha256(
        companion
    ) != record.get("bonded_topology_sha256"):
        raise ValueError("Production bonded topology checksum mismatch")
    return analysis_topology(path, companion)


def alignment_atoms(topology: Any, selection: str, ligand_indices: list[int]) -> Any:
    """Prevent protein-like ligand residue names from changing the default fit."""
    import numpy as np

    selected = topology.select(selection)
    if selection == "protein and backbone":
        selected = np.setdiff1d(selected, ligand_indices)
    return selected

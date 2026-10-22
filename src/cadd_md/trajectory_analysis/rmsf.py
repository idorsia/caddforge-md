"""Residue coordinates for atom-level RMSF plots; no scientific recalculation."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class ResidueLocation:
    """Exact topology residue number and chain identity for one selected atom."""

    number: int
    chain_index: int


def residue_rmsf_series(
    series: dict[str, Any], residues: Mapping[int, ResidueLocation]
) -> list[dict[str, Any]]:
    """Use residue numbers without averaging atoms or joining different chains.

    The input points use source atom indices. Restart segment IDs, point order,
    units, source grouping and the full-data CSV remain unchanged.
    """
    chains: dict[int, list[list[float | int]]] = {}
    for atom_index, value, segment in series["points"]:
        residue = residues[atom_index]
        chains.setdefault(residue.chain_index, []).append(
            [residue.number, value, segment]
        )
    if not chains:
        return [{**series, "x_label": "Residue number"}]
    multiple = len(chains) > 1
    return [
        {
            **series,
            "label": f"{series['label']} · Chain {chain + 1}"
            if multiple
            else series["label"],
            "x_label": "Residue number",
            "points": points,
        }
        for chain, points in chains.items()
    ]

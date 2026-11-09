"""Explicit repair output contracts and verification before publication."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from caddforge.core.filesystem import file_sha256

from cadd_md.protein_links import ProteinLinkRecord, validate_protein_links
from cadd_md.protein_states import (
    ProteinStateRecord,
    protein_structure,
    validate_state_output,
)

DIAGNOSTICS = ("normalization", "atom_aliases")
CHEMISTRY = ("protein_states", "protein_links")
NO_PROTEIN = "No recognized protein residues were found; protein preparation requires a protein-state/link record pair."


def artifact_manifest(output: Path, *, protein_detected: bool) -> dict[str, str]:
    """Declare final filenames relative to the repaired structure's directory."""
    return {
        "output_pdb": output.name,
        **{key: output.with_suffix(f".{key}.json").name
           for key in (*DIAGNOSTICS, *(CHEMISTRY if protein_detected else ()))},
    }


def validate_artifacts(output: Path, metadata: dict[str, Any]) -> dict[str, Path]:
    """Verify declared, owned artifacts and their chemistry without rewriting them."""
    detected = metadata.get("protein_detected")
    if not isinstance(detected, bool):
        raise ValueError("Repair did not report protein recognition and its artifact contract; use matching updated MD workers")
    expected = artifact_manifest(output, protein_detected=detected)
    if metadata.get("artifacts") != expected:
        raise ValueError("Repair artifact declaration is incomplete or does not match the output filenames")
    paths = {key: output.parent / name for key, name in expected.items()}
    for key, path in paths.items():
        if not path.is_file():
            raise ValueError(f"Repair is missing required artifact '{key}': {path.name}")
        if key != "output_pdb" and not isinstance(json.loads(path.read_text()), dict):
            raise ValueError(f"Repair artifact '{key}' must contain a JSON object")
    structure = protein_structure(output)
    if (structure is not None) != detected:
        raise ValueError("Repaired structure does not match the reported protein recognition")
    if detected:
        states = ProteinStateRecord.model_validate_json(paths["protein_states"].read_text())
        links = ProteinLinkRecord.model_validate_json(paths["protein_links"].read_text())
        if not states.heavy_atoms:
            raise ValueError("Repair protein-state record has no heavy-atom identity inventory")
        if states.source_sha256 != links.source_sha256:
            raise ValueError("Repair protein-state/link records refer to different structures")
        if states.output_sha256 != file_sha256(output):
            raise ValueError("Repair protein-state record does not match the repaired PDB checksum")
        validate_state_output(output, states)
        validate_protein_links(structure, links)
    return paths

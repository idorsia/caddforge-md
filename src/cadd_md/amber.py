"""Shared, validated Amber small-molecule parameterization operations."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any, Callable

from .charge_normalization import normalize_generated_mol2
from .structure_contract import write_record


def leap_path(path: Path) -> str:
    """Quote a LEaP filename without interpreting embedded script syntax."""
    value = str(path)
    if any(character in value for character in ('"', "\n", "\r", "\\")):
        raise ValueError("Amber preparation path contains unsupported LEaP characters")
    return f'"{value}"'


def parameterize_gaff2(
    molecule: Any,
    *,
    sdf_path: Path,
    mol2_path: Path,
    frcmod_path: Path,
    residue_name: str,
    run: Callable[[list[str], str], Any],
    ac_path: Path,
    parmchk_forcefield: str | None = None,
    charge_reports: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Assign GAFF2/AM1-BCC and prove the resulting graph, pose, and charge.

    The caller owns command execution and retention of command diagnostics.
    Each component must use its own working directory to avoid Amber scratch
    filename collisions. An omitted parmchk_forcefield preserves the existing
    caller's Amber default; new GAFF2 protocols should explicitly select gaff2.
    """
    from rdkit import Chem

    if not (
        1 <= len(residue_name) <= 3
        and residue_name.isascii()
        and residue_name.isalnum()
    ):
        raise ValueError(
            "Amber small-molecule residue name must be 1–3 ASCII alphanumerics"
        )
    raw_path = mol2_path.with_suffix(".raw.mol2")
    report_path = mol2_path.with_suffix(".charge_validation.json")
    if any(path.exists() for path in (raw_path, mol2_path, report_path)):
        raise FileExistsError(
            "Generated parameterization requires unused output paths; "
            "use a new preparation directory to preserve previous evidence"
        )
    writer = Chem.SDWriter(str(sdf_path))
    try:
        writer.write(molecule)
    finally:
        writer.close()
    charge = sum(atom.GetFormalCharge() for atom in molecule.GetAtoms())
    report_entry = {"report_path": str(report_path), "status": "pending"}
    if charge_reports is not None:
        charge_reports.append(report_entry)
    try:
        run(
            [
                "antechamber",
                "-i",
                str(sdf_path),
                "-fi",
                "sdf",
                "-o",
                str(raw_path),
                "-fo",
                "mol2",
                "-at",
                "gaff2",
                "-c",
                "bcc",
                "-nc",
                str(charge),
                "-rn",
                residue_name,
                "-s",
                "2",
            ],
            "antechamber",
        )
        evidence = normalize_generated_mol2(
            raw_path, mol2_path, molecule, residue_name, ac_path=ac_path
        )
    except Exception as exc:
        if not report_path.is_file():
            write_record(
                report_path,
                {
                    "status": "rejected",
                    "stage": "antechamber",
                    "reason": f"{type(exc).__name__}: {exc}",
                    "raw_path": str(raw_path),
                },
            )
        raise
    finally:
        if report_path.is_file():
            report_entry.update(json.loads(report_path.read_text()))
    if report_entry["status"] == "normalized":
        logging.getLogger(__name__).warning(
            "Normalized generated charges by %s e; maximum atom correction %s e; report: %s",
            report_entry["correction"],
            report_entry["maximum_atom_correction_applied"],
            report_path,
        )
    run(
        ["parmchk2", "-i", str(mol2_path), "-f", "mol2", "-o", str(frcmod_path)]
        + (["-s", parmchk_forcefield] if parmchk_forcefield is not None else []),
        "parmchk2",
    )
    return evidence

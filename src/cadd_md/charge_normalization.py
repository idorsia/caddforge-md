"""Bounded normalization of automatically generated organic partial charges."""

from __future__ import annotations

import math
import re
import tempfile
from decimal import ROUND_HALF_EVEN, Decimal, localcontext
from pathlib import Path
from typing import Any

from .ligand_chemistry import inspect_parameterized_mol2, validate_parameterized_mol2
from .structure_contract import sha256_file, write_record

TOTAL_LIMIT = Decimal("0.005")
ATOM_LIMIT = Decimal("0.0001")
FINAL_TOLERANCE = Decimal("1e-8")
AMBER_CHARGE_SCALE = 18.2223


def _amber_charge_rounding_bound(charge: float) -> float:
    """Bound one generated Amber CHARGE token's E16.8 round-trip error in e."""
    if charge == 0:
        return 0.0
    scaled = charge * AMBER_CHARGE_SCALE
    exponent = int(f"{scaled:.8E}".split("E")[1])
    # Eight decimal places in scientific notation, plus floating-point scaling.
    return 0.5 * 10.0 ** (exponent - 8) / AMBER_CHARGE_SCALE + 8 * math.ulp(charge)


def validate_generated_amber_charges(atoms: Any, evidence: dict[str, Any]) -> None:
    """Reject changed charges while allowing generated Amber E16.8 serialization."""
    atoms = list(atoms)
    expected = evidence["charges_by_name"]
    if len(atoms) != len(expected) or {a.name for a in atoms} != set(expected):
        raise ValueError("Amber generated-component charge atom mapping differs")
    if not all(math.isfinite(value) for value in expected.values()):
        raise ValueError("Generated component reference charges must be finite")
    if abs(math.fsum(expected.values()) - evidence["formal_charge"]) > float(
        FINAL_TOLERANCE
    ):
        raise ValueError(
            "Generated component reference charges fail normalization accuracy"
        )
    tolerances = {
        name: _amber_charge_rounding_bound(charge) for name, charge in expected.items()
    }
    if any(
        not math.isfinite(a.charge)
        or abs(a.charge - expected[a.name]) > tolerances[a.name]
        for a in atoms
    ):
        raise ValueError("Amber changed generated-component atom charges")
    total_tolerance = float(FINAL_TOLERANCE) + math.fsum(tolerances.values())
    if (
        abs(math.fsum(a.charge for a in atoms) - evidence["formal_charge"])
        > total_tolerance
    ):
        raise ValueError(
            "Amber generated-component charge sum fails normalization accuracy"
        )


def normalize_generated_mol2(
    raw_path: Path,
    output_path: Path,
    molecule: Any,
    residue_name: str,
    *,
    ac_path: Path | None = None,
) -> dict[str, Any]:
    """Validate, normalize and atomically publish generated parameters.

    Raw output is never modified. Rejections retain a separate diagnostic record.
    These engineering bounds do not establish the origin of a residual.
    """
    report_path = output_path.with_suffix(".charge_validation.json")
    report: dict[str, Any] = {
        "policy_version": 1,
        "units": "e",
        "status": "rejected",
        "raw_path": str(raw_path),
        "output_path": str(output_path),
        "maximum_total_correction": float(TOTAL_LIMIT),
        "maximum_atom_correction": float(ATOM_LIMIT),
        "final_tolerance": float(FINAL_TOLERANCE),
    }
    temporary: Path | None = None
    try:
        if raw_path.resolve() == output_path.resolve() or output_path.exists():
            raise ValueError(
                "Generated MOL2 output must be a new path distinct from raw output"
            )
        report["raw_sha256"] = sha256_file(raw_path)
        report["graph_validation"] = {"status": "rejected"}
        evidence = inspect_parameterized_mol2(
            raw_path, molecule, ac_path=ac_path, graph_report=report["graph_validation"]
        )
        if evidence["residue_name"] != residue_name:
            raise ValueError(
                "Parameterized ligand residue label does not match lig_resname"
            )
        # Keep the original whitespace, coordinates, atom types and all other tokens.
        lines = raw_path.read_bytes().decode().splitlines(keepends=True)
        records = []
        section = ""
        for index, line in enumerate(lines):
            if line.startswith("@<TRIPOS>"):
                section = line[9:].strip()
            elif section == "ATOM" and line.strip() and not line.startswith("#"):
                tokens = list(re.finditer(r"\S+", line))
                records.append((index, tokens[8], Decimal(tokens[8].group())))
        with localcontext() as context:
            context.prec = 50
            context.rounding = ROUND_HALF_EVEN
            charges = [record[2] for record in records]
            target = Decimal(evidence["formal_charge"])
            total = sum(charges, Decimal(0))
            delta = target - total
            offset = delta / len(charges)
            rounding_bound = sum(
                (Decimal(5).scaleb(q.as_tuple().exponent - 1) for q in charges),
                Decimal(0),
            )
            report.update(
                formal_charge=int(target),
                atom_count=len(charges),
                raw_sum=float(total),
                correction=float(delta),
                per_atom_offset=float(offset),
                rounding_bound=float(rounding_bound),
                residual_classification=(
                    "within_mol2_rounding_bound"
                    if abs(delta) <= rounding_bound
                    else "bounded_generation_residual"
                ),
            )
            if abs(delta) > TOTAL_LIMIT or abs(offset) > ATOM_LIMIT:
                report["residual_classification"] = "outside_normalization_bounds"
                report["exceeded_limits"] = [
                    name
                    for name, value, limit in (
                        ("total", delta, TOTAL_LIMIT),
                        ("per_atom", offset, ATOM_LIMIT),
                    )
                    if abs(value) > limit
                ]
                raise ValueError(
                    f"Generated MOL2 charge residual {delta} e exceeds normalization bounds "
                    f"(total {TOTAL_LIMIT} e; per atom {ATOM_LIMIT} e). "
                    "Review parameterization and authoritative chemistry."
                )
            corrected = abs(delta) > FINAL_TOLERANCE
            final_charges = charges
            if corrected:
                final_charges = [
                    (q + offset).quantize(Decimal("1e-12")) for q in charges
                ]
                for (index, token, _), value in zip(records, final_charges):
                    lines[index] = (
                        lines[index][: token.start()]
                        + f"{value:.12f}"
                        + lines[index][token.end() :]
                    )
            final_sum = sum(final_charges, Decimal(0))
            maximum = max(abs(a - b) for a, b in zip(charges, final_charges))
            if abs(final_sum - target) > FINAL_TOLERANCE or maximum > ATOM_LIMIT:
                raise ValueError(
                    "Serialized charges fail normalization accuracy or correction bounds"
                )
        with tempfile.NamedTemporaryFile(
            dir=output_path.parent, suffix=".mol2", delete=False
        ) as stream:
            temporary = Path(stream.name)
            stream.write("".join(lines).encode())
        evidence = validate_parameterized_mol2(temporary, molecule, ac_path=ac_path)
        if abs(evidence["partial_charge_sum"] - int(target)) > float(FINAL_TOLERANCE):
            raise ValueError("Read-back MOL2 charge sum fails normalization accuracy")
        temporary.replace(output_path)
        temporary = None
        report.update(
            status="normalized" if corrected else "unchanged",
            final_sum=float(final_sum),
            maximum_atom_correction_applied=float(maximum),
            output_sha256=sha256_file(output_path),
        )
        if corrected:
            report["warning"] = (
                "Generated partial charges were normalized within policy bounds"
            )
        evidence["charge_normalization"] = report
        evidence["charge_validation_path"] = str(report_path)
        return evidence
    except Exception as exc:
        report["reason"] = f"{type(exc).__name__}: {exc}"
        if report.get("graph_validation", {}).get("status") == "rejected":
            report["graph_validation"].setdefault("reason", report["reason"])
        raise
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
        write_record(report_path, report)

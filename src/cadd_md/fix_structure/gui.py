"""Committed repair diagnostics and the standard Fix Structure workbench descriptor."""

from __future__ import annotations

import csv
import json
from collections.abc import Iterator
from pathlib import Path
from typing import TYPE_CHECKING, Any

from caddforge.core import Job, Result
from caddforge.core.filesystem import atomic_write_json
from caddforge.gui import GuiFieldGroup, GuiResultView, GuiToolSpec

from cadd_md.forcefield_assets import retain_assets

if TYPE_CHECKING:
    from .workflow import FixStructureConfig


def publish_diagnostics(root: Path, result: Result) -> Path:
    directory = root / "results" / "repair-views"
    directory.mkdir(parents=True, exist_ok=True)
    index = []
    skipped = [
        key
        for key in ("protein_states", "protein_links", "normalization", "atom_aliases")
        if result.paths.get(key)
        and Path(result.paths[key]).stat().st_size > 16 * 1024 * 1024
    ]
    for key in (
        "overview",
        "protein_states",
        "protein_links",
        "normalization",
        "atom_aliases",
    ):
        path = result.paths.get(key)
        if key == "overview":
            data = result.extra.get("repair_metadata", {})
        elif path and Path(path).stat().st_size <= 16 * 1024 * 1024:
            data = json.loads(Path(path).read_text())
        else:
            continue

        def rows(name: str, value: Any) -> Iterator[dict[str, str]]:
            if isinstance(value, (dict, list)):
                encoded = json.dumps(value, sort_keys=True) if len(value) <= 8 else None
                if encoded is None or len(encoded) > 4000:
                    children = (
                        value.items() if isinstance(value, dict) else enumerate(value)
                    )
                    for key, item in children:
                        yield from rows(f"{name}/{key}" if name else str(key), item)
                    return
            else:
                encoded = json.dumps(value)
            if len(encoded) > 4000:
                encoded = encoded[:4000] + "… [preview shortened; full record in Files]"
            yield {"category": name, "record": encoded}

        table = directory / f"{key}.csv"
        with table.open("w", newline="") as stream:
            writer = csv.DictWriter(stream, ["category", "entry", "record"])
            writer.writeheader()
            writer.writerows(
                {**row, "entry": ordinal + 1}
                for ordinal, row in enumerate(rows("", data))
            )
        payload = {
            "version": 1,
            "kind": "table",
            "table_path": table.name,
            "columns": [
                {
                    "key": name,
                    "label": name.title(),
                    "type": "number" if name == "entry" else "string",
                }
                for name in ("category", "entry", "record")
            ],
            "warnings": [
                "Protein/cap and supported membrane hydrogens are repaired. Ligands/cofactors are untouched. This does not rebuild missing loops or prepare ligands."
            ]
            + [
                f"{key}: exceeds the diagnostic preview budget; full record is available in Files"
                for key in skipped
            ],
            "metrics": {"repair_status": result.status.value},
            "structures": [],
        }
        if key == "overview":
            for name, label in (
                ("input_structure", "Supplied structure"),
                ("output_pdb", "Prepared structure"),
            ):
                if result.paths.get(name):
                    payload["structures"].append(
                        {
                            "path": str(result.paths[name]),
                            "format": "pdb",
                            "label": label,
                        }
                    )
        target = directory / f"{key}.json"
        atomic_write_json(target, payload)
        index.append(
            {
                "view_id": key,
                "group_id": "diagnostics",
                "label": key.replace("_", " ").title(),
                "manifest": target.name,
            }
        )
    path = directory / "index.csv"
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, ["view_id", "group_id", "label", "manifest"])
        writer.writeheader()
        writer.writerows(index)
    return path


def analysis_view(job: Job, result: Result | None) -> dict[str, Any]:
    if result and result.paths.get("gui_analysis_manifest"):
        return {
            "kind": "metrics",
            "view_index": str(result.paths["gui_analysis_manifest"]),
        }
    return {
        "kind": "metrics",
        "warnings": [
            "This legacy repair has no stored interactive diagnostics. Its original files remain available."
        ],
    }


def review(config: FixStructureConfig) -> dict[str, Any]:
    return {
        "rows": {
            "Protein protonation": config.protonation_policy,
            "pH for unspecified variants": config.ph,
            "Terminal treatment": config.termini_policy,
            "Force fields": config.forcefields,
            "System validation": config.validate_openmm_system,
        },
        "warnings": [
            "Terminal treatment is independent of side-chain protonation. Capping adds approximate coordinates that should be minimized before production MD."
        ],
    }


def tool_spec() -> GuiToolSpec:
    return GuiToolSpec(
        "md/fix-structure",
        "Fix Structure",
        "Repair protein hydrogens with explicit chemistry decisions and validation.",
        "Structure preparation",
        "activity",
        groups=(
            GuiFieldGroup("Structure", ("input_pdb",), step="inputs"),
            GuiFieldGroup(
                "Protein chemistry",
                ("protonation_policy", "ph", "residue_states", "termini_policy"),
            ),
            GuiFieldGroup(
                "Force fields",
                ("forcefields",),
                description="Select bundled OpenMM XML names in Host v1. Standalone jobs can also retain custom XML includes.",
            ),
            GuiFieldGroup(
                "Normalization and validation",
                (
                    "strict_all",
                    "membrane_lipid_resnames",
                    "validate_openmm_system",
                    "sanitize_mixed_residues",
                    "fix_nonstandard_residues",
                    "preserve_conect",
                ),
                advanced=True,
            ),
        ),
        results=(
            GuiResultView("metrics"),
            GuiResultView("table"),
            GuiResultView("structure"),
        ),
        analysis_adapter=analysis_view,
        review_adapter=review,
        job_preparer=retain_assets,
        terminal_diagnostics=True,
    )

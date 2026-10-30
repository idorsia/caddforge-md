"""Worker-side bounded workbench views; scientific estimates remain in analysis.py."""

from __future__ import annotations

import csv
import hashlib
import math
import os
from pathlib import Path

from caddforge.core.filesystem import atomic_write_json


def _columns(keys: list[str], numeric: set[str] = frozenset()) -> list[dict]:
    return [
        {
            "key": k,
            "label": k.replace("_", " "),
            "type": "number" if k in numeric else "string",
            **({"unit": "kJ/mol"} if k.endswith("_kj_mol") else {}),
        }
        for k in keys
    ]


def publish_views(
    out: Path,
    report: dict | None,
    entries: list[dict],
    *,
    warnings: list[str] | None = None,
) -> Path:
    """Publish small selectable manifests and indexes without embedding full arrays."""
    directory = out / "gui-results"
    directory.mkdir(parents=True, exist_ok=True)
    index: list[dict[str, str]] = []

    def relative(path):
        return os.path.relpath(path, directory)

    def view(section, identity, label, payload):
        name = hashlib.sha256(f"{section}:{identity}".encode()).hexdigest() + ".json"
        atomic_write_json(directory / name, {"version": 1, **payload})
        index.append(
            {"view_id": section, "group_id": identity, "label": label, "manifest": name}
        )

    rows = []
    diagnostics = {
        int(d["replica_index"]): d for d in (report or {}).get("boost_diagnostics", [])
    }
    for entry in entries:
        row = {key: entry.get(key, "") for key in ("replica_index", "job_id", "status")}
        d = diagnostics.get(int(entry["replica_index"]), {})
        row.update(
            {
                key: d.get(key, "")
                for key in ("frames", "mean_kj_mol", "sd_kj_mol", "anharmonicity")
            }
        )
        row["calibration_flags"] = ", ".join(d.get("calibration_flags", []))
        rows.append(row)
    table = directory / "replicas.csv"
    keys = [
        "replica_index",
        "job_id",
        "status",
        "frames",
        "mean_kj_mol",
        "sd_kj_mol",
        "anharmonicity",
        "calibration_flags",
    ]
    with table.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, keys)
        writer.writeheader()
        writer.writerows(rows)
    scope = [
        "GaMD structural traces describe biased sampling. Reweighted profiles are marginal CV free energies, not binding affinity or kinetics."
    ]
    if report:
        scope += [
            report.get("scientific_scope", ""),
            "Free-energy estimates are conditional on common supported bins; screening does not establish convergence.",
        ]
    view(
        "overview",
        "summary",
        "Replica outcomes",
        {
            "kind": "table",
            "table_path": "replicas.csv",
            "columns": _columns(
                keys, set(keys) - {"job_id", "status", "calibration_flags"}
            ),
            "metrics": {
                "analysis_status": (report or {}).get(
                    "analysis_status", "not available"
                ),
                "replicas": len(entries),
            },
            "warnings": [*scope, *(warnings or [])],
        },
    )
    if report:
        analysis = (
            out / "analysis"
        )  # Caller supplies the report's actual directory below.
        report_path = Path(report.get("_report_path", analysis / "analysis.json"))
        analysis = report_path.parent
        cvs = {cv["name"]: cv for cv in report["analysis_config"].get("cvs", [])}
        for replica in report["replicas"]:
            path = analysis / f"replica_{replica}-coordinates.csv"
            for column, label, unit in [
                ("boost_kj_mol", "Combined boost", "kJ/mol"),
                *[(n, n, cv["units"]) for n, cv in cvs.items()],
            ]:
                points, _ = csv_preview(path, "time_ps", column, x_scale=0.001)
                payload = {
                    "kind": "metrics",
                    "series": [
                        {
                            "label": label,
                            "x_label": "Simulation time",
                            "x_unit": "ns",
                            "y_label": label,
                            "y_unit": unit,
                            "points": points,
                            "csv": relative(path),
                        }
                    ],
                    "warnings": scope,
                }
                figure = (
                    analysis / f"replica_{replica}-boost.png"
                    if column == "boost_kj_mol"
                    else analysis / "cv_diagnostics" / f"{column}.png"
                )
                if figure.is_file():
                    payload["images"] = [
                        {
                            "path": relative(figure),
                            "label": label + " · recorded distribution",
                        }
                    ]
                view(
                    "diagnostics",
                    f"{replica}-{column}",
                    f"Replica {replica} · {label}",
                    payload,
                )
            calibration = diagnostics.get(int(replica), {}).get("calibration")
            if calibration is not None:
                payload = {
                    "kind": "metrics",
                    "warnings": calibration["warnings"],
                    "images": [
                        {**figure, "path": relative(Path(figure["path"]))}
                        for figure in calibration.get("figures", [])
                    ],
                    "series": [],
                }
                if calibration.get("screen_csv"):
                    screen = Path(calibration["screen_csv"])
                    with screen.open() as handle:
                        keys = next(csv.reader(handle))
                    payload.update(
                        kind="table", table_path=relative(screen),
                        columns=_columns(keys, set(keys) - {"component", "status"}),
                    )
                    history = Path(calibration["history_csv"])
                    for column in calibration["columns"]:
                        points, _ = csv_preview(history, "time_before_calibration_end_ns", column)
                        component = column.split("_")[0].title()
                        statistic = "mean" if "_mean_" in column else "standard deviation"
                        label = f"{component} energy {statistic}"
                        payload["series"].append({
                            "label": label, "x_label": "Time relative to last calibration record",
                            "x_unit": "ns", "y_label": label, "y_unit": "kJ/mol",
                            "points": points, "csv": relative(history),
                        })
                view("diagnostics", f"{replica}-calibration", f"Replica {replica} · Calibration", payload)
        for name, profile in report.get("profiles", {}).items():
            config = next(
                p for p in report["analysis_config"]["profiles"] if p["name"] == name
            )
            for table_index, raw in enumerate(profile["tables"]):
                path = Path(raw)
                label = path.stem
                with path.open() as handle:
                    keys = next(csv.reader(handle))
                payload = {
                    "kind": "table",
                    "table_path": relative(path),
                    "columns": _columns(keys, set(keys) - {"supported"}),
                    "warnings": [*scope, *profile["flags"]],
                    "metrics": {
                        k: profile[k]
                        for k in (
                            "supported_bins",
                            "replica_js_divergence",
                            "reference_bin",
                        )
                    },
                }
                fractions = profile["retained_frame_fraction"]
                if table_index < len(fractions):
                    payload["metrics"]["selected_replica_retained_fraction"] = (
                        fractions[table_index]
                    )
                elif fractions:
                    payload["metrics"].update(
                        minimum_replica_retained_fraction=min(fractions),
                        maximum_replica_retained_fraction=max(fractions),
                    )
                for column in payload["columns"]:
                    if column["key"] in cvs:
                        column["unit"] = cvs[column["key"]]["units"]
                if len(config["cvs"]) == 1:
                    cv = config["cvs"][0]
                    points, intervals = csv_preview(
                        path, cv, "free_energy_kj_mol", supported=True
                    )
                    payload["series"] = [
                        {
                            "label": name,
                            "x_label": cv,
                            "x_unit": cvs[cv]["units"],
                            "y_label": "Free energy",
                            "y_unit": "kJ/mol",
                            "points": points,
                            "confidence_interval": intervals,
                            "csv": relative(path),
                        }
                    ]
                figure = analysis / f"{name}.png"
                if figure.is_file():
                    payload["images"] = [
                        {
                            "path": relative(figure),
                            "label": name + " · combined profile and uncertainty",
                        }
                    ]
                view("profiles", label, label, payload)
    target = directory / "index.csv"
    with target.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, ["view_id", "group_id", "label", "manifest"])
        writer.writeheader()
        writer.writerows(index)
    return target


def csv_preview(
    path: Path,
    x: str,
    y: str,
    *,
    x_scale: float = 1,
    supported: bool = False,
    limit: int = 4000,
) -> tuple[list, list]:
    """Uniformly sample recorded values, retaining support gaps and exact intervals."""

    def coordinates(row):
        if supported and row.get("supported", "").lower() != "true":
            return None
        try:
            xv, yv = float(row[x]) * x_scale, float(row[y])
            return (xv, yv) if math.isfinite(xv) and math.isfinite(yv) else None
        except (ValueError, KeyError, TypeError):
            return None

    with path.open() as handle:
        count = sum(1 for row in csv.DictReader(handle) if coordinates(row) is not None)
    selected = {
        round(i * (count - 1) / max(1, min(limit, count) - 1))
        for i in range(min(limit, count))
    }
    points, intervals = [], []
    segment, previous_supported, ordinal = 0, False, 0
    with path.open() as handle:
        for row in csv.DictReader(handle):
            coordinate = coordinates(row)
            valid = coordinate is not None
            if valid and not previous_supported:
                segment += 1
            previous_supported = valid
            if not valid:
                continue
            chosen = ordinal in selected
            ordinal += 1
            if not chosen:
                continue
            xv, yv = coordinate
            points.append([xv, yv, segment - 1])
            if supported:
                try:
                    low, high = (
                        float(row["ci_lower_kj_mol"]),
                        float(row["ci_upper_kj_mol"]),
                    )
                    intervals.append(
                        [low, high]
                        if math.isfinite(low) and math.isfinite(high)
                        else None
                    )
                except (ValueError, KeyError):
                    intervals.append(None)
    return points, intervals

"""GaMD calibration screening and worker-produced diagnostic artifacts."""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Any

import numpy as np

SCREEN_WINDOWS = 5
MEAN_RANGE_FRACTION = 0.5
SIGMA_RANGE_FRACTION = 0.1


def calibration_screen(windows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Describe the existing range screen for the supplied recent windows."""
    if not windows:
        return []
    rows = []
    for name in ("Total", "Dihedral"):
        sigmas = np.array([w["statistics"].get("sigmaV_" + name, 0) for w in windows])
        means = np.array([w["statistics"].get("Vavg_" + name, 0) for w in windows])
        reference = float(np.mean(sigmas))
        mean_range, sigma_range = float(np.ptp(means)), float(np.ptp(sigmas))
        mean_limit, sigma_limit = MEAN_RANGE_FRACTION * reference, SIGMA_RANGE_FRACTION * reference
        status = (
            "insufficient_windows" if len(windows) < SCREEN_WINDOWS
            else "inactive" if not np.any(sigmas > 0)
            else "flagged" if sigma_range > sigma_limit or mean_range > mean_limit
            else "passed"
        )
        rows.append({
            "component": name,
            "window_count": len(windows),
            "mean_sigma_kj_mol": reference,
            "mean_range_kj_mol": mean_range,
            "mean_limit_kj_mol": mean_limit,
            "sigma_range_kj_mol": sigma_range,
            "sigma_limit_kj_mol": sigma_limit,
            "status": status,
        })
    return rows


def calibration_quality(windows: list[dict[str, Any]]) -> list[str]:
    """Engineering screening of recent energy statistics, not proof of convergence."""
    if len(windows) < SCREEN_WINDOWS:
        return ["few_calibration_windows"]
    return [
        "unstable_calibration_" + row["component"].lower()
        for row in calibration_screen(windows) if row["status"] == "flagged"
    ]


def publish_calibration_diagnostics(simulation: dict[str, Any], directory: Path) -> dict[str, Any]:
    """Export recorded history and range thresholds without rerunning dynamics."""
    windows = simulation.get("calibration_windows", [])
    warnings = [
        "Calibration screening uses the last five recorded windows. Range checks do not "
        "distinguish drift from fluctuations or establish convergence. Full history may "
        "include preparation and conventional statistics before boost adaptation."
    ]
    if not windows or not simulation.get("timestep_fs"):
        return {"warnings": [*warnings, "Calibration history or timestep is unavailable in this source record."]}
    steps = np.array([w["step"] for w in windows])
    times = (steps - steps[-1]) * float(simulation["timestep_fs"]) / 1e6
    columns = {
        f"{name.lower()}_{stat}_kj_mol": np.array([
            w["statistics"].get(f"{key}_{name}", np.nan) for w in windows
        ], dtype=float)
        for name in ("Total", "Dihedral")
        for stat, key in (("mean", "Vavg"), ("sd", "sigmaV"))
        if any(f"{key}_{name}" in w["statistics"] for w in windows)
    }
    directory.mkdir(parents=True, exist_ok=True)
    stem = f"replica_{simulation['replica_index']}-calibration"
    history = directory / f"{stem}.csv"
    with history.open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["step", "time_before_calibration_end_ns", *columns])
        writer.writerows(zip(steps, times, *columns.values()))
    screened = windows[-SCREEN_WINDOWS:]
    screen = directory / f"{stem}-screen.csv"
    rows = calibration_screen(screened)
    # Missing components are not measured zeros in diagnostic tables or plots.
    for row in rows:
        name = row["component"]
        if any(f"{key}_{name}" not in w["statistics"] for w in screened for key in ("Vavg", "sigmaV")):
            row.update({key: "" for key in row if key.endswith("_kj_mol")})
            row["status"] = "not_recorded"
    with screen.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    if len(windows) < SCREEN_WINDOWS:
        warnings.append("Fewer than five calibration windows were recorded; screening is unavailable.")
    if any(np.any(~np.isfinite(values)) for values in columns.values()):
        warnings.append("Some recorded calibration values are unavailable; gaps are retained in plots.")
    from matplotlib.figure import Figure

    figures = []
    for suffix, label, start in (
        ("history", "Full recorded calibration history", 0),
        ("recent", "Final 20 recorded calibration windows", max(0, len(windows) - 20)),
    ):
        fig = Figure(figsize=(11, 7))
        axes = fig.subplots(2, 2, sharex=True)
        for i, name in enumerate(("Total", "Dihedral")):
            for j, (stat, title) in enumerate((("mean", "Mean energy"), ("sd", "Energy standard deviation"))):
                ax = axes[i, j]
                values = columns.get(f"{name.lower()}_{stat}_kj_mol")
                if values is None:
                    ax.text(0.5, 0.5, "Not recorded for this boost type", ha="center", transform=ax.transAxes)
                else:
                    ax.plot(times[start:], values[start:], ".-", linewidth=1)
                if len(windows) >= SCREEN_WINDOWS:
                    ax.axvspan(times[-SCREEN_WINDOWS], times[-1], color="orange", alpha=0.2)
                ax.set(title=f"{name}: {title}", ylabel="kJ/mol")
                ax.ticklabel_format(axis="y", style="plain", useOffset=False)
                ax.grid(alpha=0.25)
                if i == 1:
                    ax.set_xlabel("Time relative to last calibration record (ns)")
        fig.suptitle(f"Replica {simulation['replica_index']} · {label}\nOrange: final five screened records (when available)")
        fig.tight_layout()
        target = directory / f"{stem}-{suffix}.png"
        fig.savefig(target, dpi=150)
        figures.append({"path": str(target), "label": label})
    return {
        "history_csv": str(history), "screen_csv": str(screen),
        "columns": list(columns), "figures": figures, "warnings": warnings,
    }

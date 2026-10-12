"""Structured failure views derived from existing Inducia pose manifests."""

from __future__ import annotations

import csv
import json
from collections import Counter
from pathlib import Path
from typing import Any

from caddforge.core.job import Job
from caddforge.core.result import Result

from ..structure_contract import write_record


def child_diagnostic_paths(
    job: Job | None, result: Result | None = None
) -> dict[str, str]:
    """Expose existing child evidence without guessing a cause from log contents."""
    candidates: dict[str, Path] = {}
    if job is not None and job.run_directory is not None:
        root = Path(job.run_directory).resolve()
        candidates.update(
            metadata=root / "metadata.json",
            stdout_log=root / "stdout.log",
            stderr_log=root / "stderr.log",
            result_record=root / "results/result_record.json",
        )
    if result is not None:
        for key, value in result.paths.items():
            if any(
                part in key
                for part in (
                    "log",
                    "manifest",
                    "summary",
                    "result_record",
                    "results_json",
                )
            ):
                candidates[key] = Path(value)
    return {
        key: str(path.resolve()) for key, path in candidates.items() if path.is_file()
    }


def exception_message(error: Exception | str, job: Job | None) -> str:
    """Retain the exception and explicitly identify missing canonical evidence."""
    message = str(error)
    if job is not None and "result_record" not in child_diagnostic_paths(job):
        message += f" Child job {job.id} has no canonical result_record.json; see available metadata and logs."
    return message


def child_error(result: Result) -> str:
    """Use structured producer causes, including PheSA's per-candidate failures."""
    error = result.extra.get("error") or result.metrics.get("error")
    if error:
        return str(error)
    failures = result.extra.get("failures")
    if isinstance(failures, list):
        errors = [
            str(item["error"])
            for item in failures
            if isinstance(item, dict) and item.get("error")
        ]
        if errors:
            return "; ".join(errors)
    return f"Child result status is {result.status.value}; no underlying cause was recorded."


def manifest_failures(path: Path, stage: str) -> list[dict[str, Any]]:
    """Keep individual causes, identifiers and evidence from the existing CSV rows."""
    with path.open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    failures = []
    for row in rows:
        message = row.get("failure_message") or ""
        if not message:
            continue
        failure_stage = row.get("failure_stage") or stage
        if stage == "template":
            child_key = "phesa_job_id"
        elif failure_stage.startswith("openbpmd"):
            child_key = "openbpmd_job_id"
        elif failure_stage.startswith("grand"):
            child_key = "grand_job_id"
        else:
            child_key = "gnina_job_id"
        failures.append(
            {
                "pose_id": row.get("pose_id"),
                "source_pose_id": row.get("source_pose_id") or None,
                "pp_weight": row.get("pp_weight") or None,
                "child_job_id": row.get(child_key) or None,
                "stage": failure_stage,
                "error": message,
                "failure_kind": row.get("failure_kind") or "rejection",
                "diagnostic_paths": json.loads(row.get("diagnostic_paths") or "{}"),
                "manifest_path": str(path.resolve()),
            }
        )
    return failures


def write_manifest_failures(path: Path, stage: str) -> Path:
    target = path.with_suffix(".failures.json")
    write_record(
        target, {"schema_version": 1, "failures": manifest_failures(path, stage)}
    )
    return target


def bounded_causes(failures: list[dict[str, Any]], maximum: int = 3) -> str:
    """Bound parent log volume while keeping every individual cause in the manifest."""
    causes = Counter(str(failure["error"]) for failure in failures)
    items = []
    for cause, count in causes.most_common(maximum):
        compact = " ".join(cause.split())
        if len(compact) > 300:
            compact = compact[:297] + "..."
        items.append(f"{count} × {compact}")
    if len(causes) > maximum:
        items.append(
            f"{len(causes) - maximum} additional distinct causes in the manifest"
        )
    return "; ".join(items)


class ManifestFailureError(RuntimeError):
    """Aggregate errors retain the same complete failure view as canonical results."""

    def __init__(self, message: str, *, manifest_path: Path, stage: str):
        self.manifest_path = manifest_path
        self.failure_summaries = manifest_failures(manifest_path, stage)
        details = bounded_causes(self.failure_summaries)
        super().__init__(f"{message} {details} Provenance manifest: {manifest_path}")

"""GaMD policy for core's reusable reviewed resume capability."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

from caddforge.core.execution import load_result_for_job
from caddforge.core.job import Job, JobStatus
from caddforge.core.job_resume import ResumeTask, ToolResumeSpec


def _record(path: Path) -> dict:
    if not path.exists():
        return {}
    if path.stat().st_size > 16 * 1024 * 1024:
        raise ValueError("Recovery journal exceeds the inspection budget")
    return json.loads(path.read_text())


def prepare_resume_config(job, config):
    config.resume = True
    config.coordinate_storage = job.metadata.get("coordinate_storage", "full_precision")
    return config


def inspect_resume(job, config) -> list[ResumeTask]:
    from .workflow import _fingerprint_config

    if config.mode != "simulate":
        return [
            ResumeTask(
                job.id,
                "Analysis",
                "blocked",
                blockers=("Analysis jobs use Retry as new job",),
            )
        ]
    if job.metadata.get("config_fingerprint") != _fingerprint_config(config):
        return [
            ResumeTask(
                job.id,
                "Workflow",
                "blocked",
                blockers=(
                    "Recorded scientific configuration differs from the original fingerprint",
                ),
            )
        ]
    tasks = []
    for identifier, raw in job.metadata.get("child_run_directories", {}).items():
        root = Path(raw).resolve()
        if not root.is_relative_to(Path(job.run_directory).resolve()):
            raise ValueError("Recovery child escapes its workflow")
        child = Job.from_metadata_dict(_record(root / "metadata.json"))
        if child.id != identifier or child.metadata.get("parent_job_id") != job.id:
            raise ValueError("Cannot verify recovery child ownership")
        role = child.metadata.get("role", "replica")
        label = (
            "Volume pilot"
            if role == "pilot"
            else f"Replica {child.metadata.get('replica_index', '?')}"
        )
        result = load_result_for_job(child)
        if result and result.status == JobStatus.COMPLETED:
            tasks.append(
                ResumeTask(
                    identifier,
                    label,
                    "reuse",
                    warnings=(
                        "Committed outputs remain subject to worker integrity checks",
                    ),
                )
            )
            continue
        prep = root / "results/gamd/preparation/preparation_summary.json"
        prepared = _record(prep)
        if prepared and prepared.get("status") != "completed":
            tasks.append(
                ResumeTask(
                    identifier,
                    label,
                    "blocked",
                    blockers=(
                        f"{label}: chemical preparation was interrupted; start a new workflow",
                    ),
                )
            )
            continue
        journal_path = (
            root
            / "results/gamd/simulation"
            / ("pilot_progress.json" if role == "pilot" else "committed.json")
        )
        journal = _record(journal_path)
        if journal:
            checkpoint = journal.get("checkpoint")
            path = journal_path.parent / str(checkpoint)
            missing = (
                not checkpoint
                or path.is_symlink()
                or path.parent.resolve() != journal_path.parent.resolve()
                or not path.is_file()
            )
            advancement = (
                f"{journal.get('elapsed_ns', 0):g} ns"
                if role == "pilot"
                else f"Step {journal.get('step', 0)}"
            )
            tasks.append(
                ResumeTask(
                    identifier,
                    label,
                    "recover archive"
                    if journal.get("production_complete")
                    else "continue checkpoint",
                    checkpoint=str(path),
                    advancement=advancement,
                    evidence=hashlib.sha256(journal_path.read_bytes()).hexdigest(),
                    warnings=(
                        "Worker verifies checkpoint checksum, engine/platform compatibility and committed scientific artifacts before loading",
                    ),
                    blockers=(f"{label}: the latest committed checkpoint is missing",)
                    if missing
                    else (),
                )
            )
        else:
            tasks.append(
                ResumeTask(
                    identifier,
                    label,
                    "repeat warm-up" if prepared else "start unstarted task",
                    warnings=(
                        "No committed dynamics checkpoint; existing warm-up replay policy applies",
                    )
                    if prepared
                    else (),
                )
            )
    if not tasks:
        tasks.append(
            ResumeTask(
                job.id,
                "Workflow",
                "blocked",
                blockers=(
                    "No declared execution graph is available; reconcile the workflow",
                ),
            )
        )
    tasks.append(
        ResumeTask(job.id, "Final analysis and publication", "rerun finalizer")
    )
    return tasks


RESUME_SPEC = ToolResumeSpec(
    inspect_resume, prepare_resume_config, execution_graph=True
)

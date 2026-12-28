"""Repair worker infrastructure; scientific repair stays in repair.py."""

from __future__ import annotations

import logging
import shutil
from datetime import datetime, timezone
from pathlib import Path
from typing import TYPE_CHECKING

from caddforge.core import Job, JobStatus, Result
from caddforge.core.artifact_sync import publish_closed_tree
from caddforge.core.filesystem import atomic_write_json, copy_verified, file_sha256
from caddforge.core.job_registry import record_job
from caddforge.core.log_sync import LogSync
from caddforge.core.reporting import job_reporting, report_stage
from caddforge.core.runtime_context import (
    RuntimeContext,
    context_from_job,
    invoke_with_optional_context,
)

from cadd_md.forcefield_assets import stage_forcefields

from .artifacts import CHEMISTRY, NO_PROTEIN, validate_artifacts

if TYPE_CHECKING:
    from .workflow import FixStructureWorkflow

logger = logging.getLogger(__name__)


def run_repair(
    workflow: FixStructureWorkflow, job: Job, context: RuntimeContext | None = None
) -> Result:
    context = context or context_from_job(job)
    root = Path(job.run_directory).resolve()
    work = invoke_with_optional_context(
        workflow._resolve_work_root, root, context=context
    )
    work.mkdir(parents=True, exist_ok=True)
    output_work, output = workflow._resolve_output_dirs(work, root, root / "results")
    output_work.mkdir(parents=True, exist_ok=True)
    original = workflow.config
    if not context.managed_execution:
        job.status = JobStatus.RUNNING
        job.started_at = datetime.now(timezone.utc)
        job.save_metadata(root / "metadata.json")
        record_job(job, original.registry_path)
    result = Result(job.id, job.tool_name, JobStatus.FAILED)
    publication_complete = False
    contract_failed = False
    verified_paths: dict[str, Path] = {}
    verified_hashes: dict[str, str] = {}
    with job_reporting(job, context, original) as reporter:
        reporter.attach_logger("cadd_md.fix_structure")
        stdout, stderr = work / "stdout.log", work / "stderr.log"
        with LogSync(
            sources=[stdout, stderr],
            destinations=[root / "stdout.log", root / "stderr.log"],
            interval_seconds=original.log_sync_interval_seconds,
        ) as logs:
            try:
                report_stage(
                    "input_staging",
                    summary="Retaining exact inputs and force-field assets",
                )
                source = original.input_pdb
                if work != root:
                    source = work / "inputs" / source.name
                    copy_verified(original.input_pdb, source)
                if "host_review" in job.metadata:
                    from cadd_md.forcefield_assets import installed_forcefields

                    forcefields = installed_forcefields(original.forcefields)
                else:
                    forcefields = stage_forcefields(original.forcefields, work / "forcefields")
                workflow.config = original.model_copy(
                    update={"input_pdb": source, "forcefields": forcefields}
                )
                filename = workflow._output_filename()
                report_stage(
                    "repair",
                    summary="Repairing with the reviewed protonation and terminal policies",
                )
                with workflow._temporary_cwd(work):
                    metadata = workflow._execute_repair(
                        output_work / filename, stdout, stderr, work
                    )
                result.extra["repair_metadata"] = metadata
                try:
                    verified_paths = validate_artifacts(output_work / filename, metadata)
                    verified_hashes = {key: file_sha256(path) for key, path in verified_paths.items()}
                except Exception:
                    contract_failed = True
                    raise
                result.status = JobStatus.COMPLETED
                result.metrics = {"repaired_structure_count": 1}
                result.extra = {
                    "repair_metadata": metadata,
                    "forcefields": original.forcefields,
                    "membrane_lipid_resnames": original.membrane_lipid_resnames,
                    "validate_openmm_system": original.validate_openmm_system,
                    "sanitize_mixed_residues": original.sanitize_mixed_residues,
                    "fix_nonstandard_residues": original.fix_nonstandard_residues,
                }
                if not metadata["protein_detected"]:
                    result.extra["unavailable_outputs"] = {key: NO_PROTEIN for key in CHEMISTRY}
                summary = workflow._build_summary(job.id, output / filename, metadata)
            except (Exception, SystemExit) as error:
                logger.exception("Structure repair failed")
                result.status = JobStatus.FAILED
                result.metrics = {"error": str(error)}
                summary = {
                    "job_id": job.id,
                    "tool_name": job.tool_name,
                    "status": "FAILED",
                    "error": str(error),
                }
            finally:
                workflow.config = original
            report_stage(
                "publication",
                summary="Verifying repaired structure and chemistry diagnostics",
            )
            try:
                report = publish_closed_tree(output_work, output)
                if not report.complete:
                    raise OSError(
                        "Repair artifacts remain unsynchronized: "
                        + "; ".join(str(p.destination) for p in report.pending)
                    )
                publication_complete = True
                result.paths.update(
                    output_dir=output,
                    stdout_log=root / "stdout.log",
                    stderr_log=root / "stderr.log",
                )
                if result.status == JobStatus.COMPLETED:
                    published = validate_artifacts(output / filename, metadata)
                    for key, path in published.items():
                        if file_sha256(path) != verified_hashes[key]:
                            raise OSError(f"Published repair artifact '{key}' differs from its verified source")
                    result.paths.update(published)
                for key in (
                    "protein_states",
                    "protein_links",
                    "normalization",
                    "atom_aliases",
                ):
                    path = output / Path(workflow._output_filename()).with_suffix(
                        f".{key}.json"
                    )
                    if result.status != JobStatus.COMPLETED and path.is_file():
                        result.paths[key] = path
                source_copy = root / "results" / "input_structure.pdb"
                copy_verified(original.input_pdb, source_copy)
                result.paths["input_structure"] = source_copy
                result.extra["artifact_sha256"] = {
                    key: file_sha256(path)
                    for key, path in result.paths.items()
                    if key
                    in {
                        "input_structure",
                        "output_pdb",
                        "protein_states",
                        "protein_links",
                        "normalization",
                        "atom_aliases",
                    }
                }
                summary_path = root / "results" / "repair-summary.json"
                atomic_write_json(summary_path, summary)
                result.paths["results_json"] = summary_path
                from .gui import publish_diagnostics

                result.paths["gui_analysis_manifest"] = publish_diagnostics(
                    root, result
                )
            except Exception as error:
                publication_complete = False
                result.status = JobStatus.FAILED
                result.extra["publication_error"] = str(error)
                previous_error = result.metrics.get("error")
                result.metrics["error"] = (f"{previous_error}; publication failed: {error}"
                                           if previous_error else str(error))
                context.retain_scratch(
                    "Repair artifacts or diagnostics remain unsynchronized"
                )
                atomic_write_json(
                    work / "repair-recovery.json",
                    {
                        "job_id": job.id,
                        "work_root": str(work),
                        "result": result.to_dict(),
                    },
                )
                result.paths["retained_work_root"] = work
            if contract_failed:
                publication_complete = False
                result.paths["retained_work_root"] = work
                context.retain_scratch("Repair artifact contract failed; retained output permits diagnosis")
                atomic_write_json(work / "repair-recovery.json", {
                    "job_id": job.id, "work_root": str(work), "result": result.to_dict(),
                })
            summary["status"] = result.status.value
            if result.status == JobStatus.FAILED:
                summary["error"] = result.metrics.get("error", "Repair failed")
            reporter.finish(result.status.value.lower())
        if not logs.report.complete:
            publication_complete = False
            result.status = JobStatus.FAILED
            result.metrics["error"] = (
                "Repair logs remain unsynchronized; retained scratch permits recovery"
            )
            context.retain_scratch("Repair logs remain unsynchronized")
            result.paths["retained_work_root"] = work
            atomic_write_json(
                work / "repair-recovery.json",
                {"job_id": job.id, "work_root": str(work), "result": result.to_dict()},
            )
            reporter.finish("failed")
    # Direct Python callers retain the established canonical result and summary.
    if not context.managed_execution:
        result.save(root / "results" / "result_record.json")
        atomic_write_json(root / "results" / "results.json", summary)
        job.status = result.status
        job.finished_at = datetime.now(timezone.utc)
        job.save_metadata(root / "metadata.json")
        record_job(job, original.registry_path)
    if publication_complete and work != root:
        shutil.rmtree(work)
    return result

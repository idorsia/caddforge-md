"""CADDForge lifecycle and artifact integration for local minimization."""

from __future__ import annotations

import logging
import traceback
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from uuid import uuid4

from caddforge.core.reporting import reported_workflow, report_stage
from caddforge.core.execution import default_run_directory, persist_config
from caddforge.core.job import Job, JobStatus
from caddforge.core.job_registry import record_job, update_status
from caddforge.core.log_sync import LogSync
from caddforge.core.result import Result
from caddforge.core.runtime_context import RuntimeContext, context_from_job
from caddforge.core.workflow import Workflow
from cadd_md.structure_contract import write_record
from cadd_md.trajectory_common import TrajectoryWorkflowMixin
from .config import MinimizeConfig

logger = logging.getLogger(__name__)


class MinimizeWorkflow(TrajectoryWorkflowMixin, Workflow):
    """One complex per job; orchestration and scatter remain in core."""

    section = "md"
    tool_name = "minimize"

    def __init__(self, config: MinimizeConfig, **_compat: Any):
        self.config = config

    def prepare_job(self) -> Job:
        """Create a standard, reproducible job and registry entry."""
        job_id = uuid4().hex
        run_dir = Path(
            self.config.run_directory or default_run_directory("runs", job_id)
        ).resolve()
        if (run_dir / "results" / "minimize").exists():
            raise ValueError(
                "Minimization outputs already exist in run_directory; choose a fresh directory"
            )
        run_dir.mkdir(parents=True, exist_ok=True)
        job = Job(
            id=job_id,
            tool_name=self.tool_name,
            run_directory=run_dir,
            metadata={
                "section": self.section,
                "mode": self.config.mode,
                "job_name": self.config.job_name,
            },
        )
        persist_config(self.config, run_dir)
        job.save_metadata(run_dir / "metadata.json")
        record_job(job, registry_path=self.config.registry_path)
        return job

    @reported_workflow(__name__)
    def run(self, job: Job, context: RuntimeContext | None = None) -> Result:
        """Execute scientific stages and publish canonical results, including failures."""
        from .preparation import prepare_complex
        from .regions import select_regions
        from .engine import minimize_complex
        from .outputs import export_structures

        context = context or context_from_job(job)
        run_dir = context.run_dir.resolve()
        results_dir = run_dir / "results"
        results_dir.mkdir(parents=True, exist_ok=True)
        work_root = self._resolve_work_root(run_dir, context)
        output_dir = results_dir / "minimize"
        work_output = output_dir if work_root == run_dir else work_root / "minimize"
        work_output.mkdir(parents=True, exist_ok=True)
        stdout, stderr = context.stdout_path, context.stderr_path
        stdout.parent.mkdir(parents=True, exist_ok=True)
        stderr.parent.mkdir(parents=True, exist_ok=True)
        stdout.touch(exist_ok=True)
        stderr.touch(exist_ok=True)
        job.status = JobStatus.RUNNING
        job.started_at = datetime.now(timezone.utc)
        update_status(
            job.id,
            JobStatus.RUNNING,
            started_at=job.started_at,
            registry_path=self.config.registry_path,
        )
        paths: dict[str, Path] = {}
        metrics: dict[str, float | int | str] = {}
        extra: dict[str, Any] = {}
        status = JobStatus.FAILED
        try:
            self._append_stdout_message(
                stdout, "Preparing nonperiodic Amber/OBC2 complex"
            )
            sync_sources = [
                work_output / "preparation" / "preparation_summary.json",
                work_output / "minimization" / "iterations.jsonl",
            ]
            sync_targets = [
                run_dir / "preparation_progress.json",
                run_dir / "minimization_progress.jsonl",
            ]
            with LogSync(
                sources=sync_sources,
                destinations=sync_targets,
                interval_seconds=10,
                atomic=True,
            ):
                report_stage("prepare_system", summary="Prepare system")
                prepared = prepare_complex(self.config, work_output / "preparation")
                regions = select_regions(prepared, self.config)
                write_record(work_output / "regions.json", regions.record(prepared))
                self._append_stdout_message(
                    stdout,
                    f"Minimizing {len(regions.mobile_indices)} mobile atoms in mode {self.config.mode}",
                )
                report_stage("minimize_energy", summary="Minimize energy")
                outcome = minimize_complex(
                    prepared, regions, self.config, work_output / "minimization"
                )
                paths.update(
                    export_structures(
                        prepared, outcome.positions_nm, work_output / "structures"
                    )
                )
            report = outcome.diagnostics
            metrics = self._metrics(report)
            extra = {
                "quality_flags": report["quality_flags"],
                "strict_quality_failed": outcome.strict_quality_failed,
                "convergence": report["convergence"],
                "mode": self.config.mode,
                "physical_model": prepared.summary["physical_model"],
            }
            status = (
                JobStatus.FAILED
                if outcome.strict_quality_failed
                else JobStatus.COMPLETED
            )
            if outcome.strict_quality_failed:
                metrics["error"] = (
                    "Strict quality policy rejected the result; finite structures and diagnostics retained"
                )
            self._append_stdout_message(
                stdout,
                f"Finished: {report['convergence']['status']}; {len(report['quality_flags'])} quality flags",
            )
        except Exception as error:
            logger.exception("Minimization failed for job %s", job.id)
            metrics["error"] = f"{type(error).__name__}: {error}"
            with stderr.open("a") as handle:
                handle.write(traceback.format_exc())
        # Reuse established copyback behavior, and retain scratch if persistence
        # fails. Never publish successful paths pointing to missing copies.
        if work_output != output_dir:
            if any(work_output.rglob("*")):
                copied = self._copy_partial_output(work_output, output_dir)
            else:
                output_dir.mkdir(parents=True, exist_ok=True)
                copied = True
            if copied:
                paths = {
                    key: output_dir / path.relative_to(work_output)
                    for key, path in paths.items()
                }
            else:
                status = JobStatus.FAILED
                metrics["error"] = (
                    "Output copyback failed; recover artifacts from retained_scratch"
                )
                extra["retained_scratch"] = str(work_output)
                paths = {key: path for key, path in paths.items() if path.is_file()}
                output_dir = work_output
        paths.update(self._available_artifacts(output_dir))
        paths.update(stdout_log=stdout, stderr_log=stderr, output_dir=output_dir)
        record_path = results_dir / "result_record.json"
        paths["result_record"] = record_path
        result = Result(
            job_id=job.id,
            tool_name=self.tool_name,
            status=status,
            metrics=metrics,
            paths=paths,
            extra=extra,
        )
        result.save(record_path)
        job.status = status
        job.finished_at = datetime.now(timezone.utc)
        update_status(
            job.id,
            status,
            finished_at=job.finished_at,
            registry_path=self.config.registry_path,
        )
        job.save_metadata(run_dir / "metadata.json")
        return result

    @staticmethod
    def _available_artifacts(directory: Path) -> dict[str, Path]:
        candidates = {
            "diagnostics": "minimization/diagnostics.json",
            "iteration_trace": "minimization/iterations.jsonl",
            "regions": "regions.json",
            "atom_mapping": "preparation/atom_mapping.json",
            "preparation_summary": "preparation/preparation_summary.json",
            "terminal_oxt_repair": "preparation/inputs/terminal_oxt_repair.json",
            "physical_system": "preparation/physical_system.xml",
            "prepared_positions": "preparation/prepared_positions_nm.npy",
            "minimized_positions": "minimization/minimized_positions_nm.npy",
            "amber_topology": "preparation/physical.prmtop",
            "amber_coordinates": "preparation/physical.inpcrd",
        }
        return {
            key: directory / name
            for key, name in candidates.items()
            if (directory / name).is_file()
        }

    @staticmethod
    def _metrics(report: dict[str, Any]) -> dict[str, float | int | str]:
        metrics: dict[str, float | int | str] = {
            "convergence_status": report["convergence"]["status"],
            "iterations": report["convergence"]["iterations"],
            "quality_flag_count": len(report["quality_flags"]),
            "quality_passed": int(not report["quality_flags"]),
        }
        for phase in ("initial", "final"):
            for label, value in report[phase]["energy_kj_mol"].items():
                metrics[f"{phase}_{label}_energy_kj_mol"] = value
            metrics[f"{phase}_maximum_force_kj_mol_nm"] = report[phase][
                "physical_forces"
            ]["all"]["max_kj_mol_nm"]
        for name, values in report["displacement"].items():
            for field in ("heavy_atom_rmsd_angstrom", "maximum_displacement_angstrom"):
                if values[field] is not None:
                    metrics[f"{name}_{field}"] = values[field]
        return metrics

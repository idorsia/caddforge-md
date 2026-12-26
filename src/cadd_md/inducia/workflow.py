"""End-to-end Inducia workflow orchestration and result publication."""

from __future__ import annotations

import csv
import hashlib
import json
import math
import shutil
from datetime import datetime
from pathlib import Path
from typing import Any
from uuid import uuid4

from caddforge.core.reporting import reported_workflow, report_stage
from caddforge.core.job import Job, JobStatus
from caddforge.core.job_registry import record_job, update_status
from caddforge.core.result import Result
from caddforge.core.runtime_context import RuntimeContext, context_from_job
from caddforge.core.workflow import Workflow

from .config import PHESA_PP_WEIGHTS, InduciaConfig
from .docking import GninaPoseGenerator
from .failures import manifest_failures
from .downstream import DownstreamFanoutError, InduciaDownstreamRunner
from .models import (
    DownstreamFanoutResult,
    GninaGenerationResult,
    TemplatePreparationResult,
    TemplatePoseStatus,
)
from .progress import InduciaProgressReporter
from .ranking import (
    FinalPublicationResult,
    FinalRankingError,
    publish_final_results,
)
from .template import TemplatePosePreparer


class InduciaWorkflow(Workflow):
    """Run and publish the complete Inducia protocol."""

    tool_name = "inducia"
    section = "md"

    def __init__(self, config: InduciaConfig, **_compat: object) -> None:
        self.config = config
        self._progress_reporter: InduciaProgressReporter | None = None

    def _default_run_directory(self, job_id: str) -> Path:
        if self.config.run_directory is not None:
            return Path(self.config.run_directory)
        from caddforge.core.execution import default_run_directory

        return default_run_directory("runs", job_id)

    def prepare_job(self) -> Job:
        """Create and register the standard parent job record."""
        job_id = uuid4().hex
        run_dir = self._default_run_directory(job_id)
        run_dir.mkdir(parents=True, exist_ok=True)
        job = Job(
            id=job_id,
            tool_name=self.tool_name,
            run_directory=run_dir,
            metadata={"section": self.section, "mode": self.config.mode},
        )
        if self.config.job_name:
            job.metadata["job_name"] = self.config.job_name
        (run_dir / "config.json").write_text(
            json.dumps(self.config.model_dump(mode="json"), indent=2),
            encoding="utf-8",
        )
        job.save_metadata(run_dir / "metadata.json")
        record_job(job, registry_path=self.config.registry_path)
        return job

    def prepare_template_poses(
        self,
        work_dir: Path,
        *,
        parent_job: Job | None = None,
    ) -> TemplatePreparationResult:
        """Run template alignment, clustering, and clash detection."""
        if self.config.mode != "template":
            raise ValueError("prepare_template_poses is available only in template mode.")
        return TemplatePosePreparer(
            self.config,
            progress_reporter=self._progress_reporter,
        ).prepare(
            work_dir,
            parent_job=parent_job,
        )

    def generate_template_gnina_poses(
        self,
        preparation: TemplatePreparationResult,
        work_dir: Path,
        *,
        parent_job: Job | None = None,
    ) -> GninaGenerationResult:
        """Minimize retained template poses and normalize their structure artifacts."""
        return GninaPoseGenerator(
            self.config,
            progress_reporter=self._progress_reporter,
        ).generate_template(
            preparation,
            work_dir,
            parent_job=parent_job,
        )

    def generate_auto_gnina_poses(
        self,
        work_dir: Path,
        *,
        parent_job: Job | None = None,
    ) -> GninaGenerationResult:
        """Dock the query flexibly and normalize every successful output mode."""
        return GninaPoseGenerator(
            self.config,
            progress_reporter=self._progress_reporter,
        ).generate_auto(
            work_dir,
            parent_job=parent_job,
        )

    def run_downstream_poses(
        self,
        gnina_result: GninaGenerationResult,
        work_dir: Path,
        *,
        parent_job: Job | None = None,
    ) -> DownstreamFanoutResult:
        """Run mandatory GRAND and CNNscore-shortlisted OpenBPMD fan-out."""
        return InduciaDownstreamRunner(
            self.config,
            progress_reporter=self._progress_reporter,
        ).run(
            gnina_result,
            work_dir,
            parent_job=parent_job,
        )

    @reported_workflow(__name__)
    def run(self, job: Job, context: RuntimeContext | None = None) -> Result:
        """Execute all stages and persist a canonical parent result."""
        run_dir = Path(job.run_directory or self._default_run_directory(job.id)).resolve()
        run_dir.mkdir(parents=True, exist_ok=True)
        results_dir = run_dir / "results"
        results_dir.mkdir(parents=True, exist_ok=True)
        stage_root = run_dir / "stages"
        stage_root.mkdir(parents=True, exist_ok=True)
        context = context or context_from_job(job)
        output_dir = results_dir / self.config.output_dir_name
        scratch_root = (
            context.scratch_subdir(f"caddforge_inducia_{job.id}")
            if context.allocated_runtime
            else results_dir
        )
        work_output_dir = scratch_root / self.config.output_dir_name
        work_output_dir.mkdir(parents=True, exist_ok=True)
        stdout_path = run_dir / "stdout.log"
        stderr_path = run_dir / "stderr.log"
        progress_source_root = (
            context.scratch_subdir(f"caddforge_inducia_{job.id}_logs")
            if context.allocated_runtime
            else run_dir
        )
        reporter = InduciaProgressReporter(
            source_root=progress_source_root,
            run_dir=run_dir,
            interval_seconds=self.config.progress.interval_seconds,
        ).start()
        self._progress_reporter = reporter
        result_record_path = results_dir / "result_record.json"
        summary_path = results_dir / "inducia_summary.json"

        template_result: TemplatePreparationResult | None = None
        gnina_result: GninaGenerationResult | None = None
        downstream_result: DownstreamFanoutResult | None = None
        publication: FinalPublicationResult | None = None
        protocol_error: Exception | None = None
        output_retained = work_output_dir == output_dir
        recovery_errors: list[dict[str, str]] = []

        started_at = datetime.now().astimezone()
        job.started_at = started_at
        job.status = JobStatus.RUNNING
        job.run_directory = run_dir
        job.save_metadata(run_dir / "metadata.json")
        update_status(
            job.id,
            JobStatus.RUNNING,
            started_at=started_at,
            registry_path=self.config.registry_path,
        )
        reporter.event(
            "workflow_started",
            f"Inducia started in {self.config.mode} mode on the {self.config.backend} backend.",
            phase="inducia",
            job_id=job.id,
            mode=self.config.mode,
            backend=self.config.backend,
            max_local_workers=self.config.max_local_workers,
            allocated_runtime=context.allocated_runtime,
        )

        try:
            if self.config.mode == "template":
                report_stage("align_template", summary="Align template")
                template_result = self.prepare_template_poses(
                    stage_root / "template",
                    parent_job=job,
                )
                reporter.event(
                    "template_prepared",
                    "Template preparation retained "
                    f"{len(template_result.representatives)} pose(s).",
                    phase="template",
                    retained=len(template_result.representatives),
                    total=len(template_result.records),
                )
                report_stage("dock_query", summary="Dock query")
                gnina_result = self.generate_template_gnina_poses(
                    template_result,
                    stage_root / "gnina",
                    parent_job=job,
                )
            else:
                report_stage("dock_query", summary="Dock query")
                gnina_result = self.generate_auto_gnina_poses(
                    stage_root / "gnina",
                    parent_job=job,
                )
            reporter.event(
                "gnina_completed",
                f"GNINA retained {len(gnina_result.poses)} pose(s).",
                phase="gnina",
                retained=len(gnina_result.poses),
                failed=len(gnina_result.failures),
            )

            try:
                report_stage("evaluate_poses", summary="Evaluate poses")
                downstream_result = self.run_downstream_poses(
                    gnina_result,
                    stage_root / "downstream",
                    parent_job=job,
                )
            except DownstreamFanoutError as exc:
                downstream_result = exc.result
                protocol_error = exc

            try:
                publication = publish_final_results(
                    config=self.config,
                    output_dir=work_output_dir,
                    template_result=template_result,
                    gnina_result=gnina_result,
                    downstream_result=downstream_result,
                )
            except FinalRankingError as exc:
                publication = exc.publication
                protocol_error = protocol_error or exc

            if work_output_dir != output_dir:
                self._copy_output_tree_verified(work_output_dir, output_dir)
                output_retained = True
                publication = _relocate_publication(
                    publication,
                    source_root=work_output_dir,
                    destination_root=output_dir,
                )
            self._validate_publication(publication, require_best=protocol_error is None)
            if protocol_error is not None:
                raise protocol_error

            result_obj = self._build_result(
                job=job,
                status=JobStatus.COMPLETED,
                publication=publication,
                template_result=template_result,
                gnina_result=gnina_result,
                downstream_result=downstream_result,
                results_dir=results_dir,
                stage_root=stage_root,
                summary_path=summary_path,
                result_record_path=result_record_path,
                stdout_path=stdout_path,
                stderr_path=stderr_path,
            )
        except Exception as exc:
            primary_error = protocol_error or exc
            if primary_error is not exc:
                recovery_errors.append({
                    "operation": "publication", "type": type(exc).__name__, "error": str(exc),
                })
            reporter.exception(
                "workflow_failed",
                f"Inducia failed: {primary_error}",
                phase="inducia",
                error=primary_error,
            )
            if not output_retained and work_output_dir.exists():
                try:
                    self._copy_partial_output(work_output_dir, output_dir)
                    self._verify_output_tree(work_output_dir, output_dir)
                    output_retained = True
                except Exception as recovery_error:
                    recovery_errors.append({
                        "operation": "copy_partial_output",
                        "type": type(recovery_error).__name__, "error": str(recovery_error),
                    })
            if publication is not None and work_output_dir != output_dir:
                try:
                    publication = _relocate_publication(
                        publication,
                        source_root=work_output_dir,
                        destination_root=output_dir,
                    )
                except Exception as recovery_error:
                    recovery_errors.append({
                        "operation": "relocate_publication",
                        "type": type(recovery_error).__name__, "error": str(recovery_error),
                    })
            result_obj = self._build_result(
                job=job,
                status=JobStatus.FAILED,
                publication=publication,
                template_result=template_result,
                gnina_result=gnina_result,
                downstream_result=downstream_result,
                results_dir=results_dir,
                stage_root=stage_root,
                summary_path=summary_path,
                result_record_path=result_record_path,
                stdout_path=stdout_path,
                stderr_path=stderr_path,
                error=str(primary_error),
            )
        if recovery_errors:
            result_obj.extra["recovery_errors"] = recovery_errors
        if not output_retained and scratch_root.exists():
            result_obj.paths["retained_scratch_dir"] = scratch_root
        reporter.event(
            "workflow_completed",
            f"Inducia finished with status {result_obj.status.value}.",
            phase="inducia",
            status=result_obj.status.value,
            metrics=result_obj.metrics,
        )
        sync_status = reporter.close()
        result_obj.extra["progress_log_sync"] = sync_status
        result_obj.paths["progress_events"] = reporter.destination_events
        _write_json_atomic(summary_path, result_obj.to_dict())
        result_obj.save(result_record_path)
        job.status = result_obj.status
        job.finished_at = datetime.now().astimezone()
        job.save_metadata(run_dir / "metadata.json")
        update_status(
            job.id,
            result_obj.status,
            finished_at=job.finished_at,
            registry_path=self.config.registry_path,
        )
        if output_retained and scratch_root != results_dir and scratch_root.exists():
            shutil.rmtree(scratch_root, ignore_errors=True)
        if progress_source_root != run_dir and progress_source_root.exists():
            shutil.rmtree(progress_source_root, ignore_errors=True)
        self._progress_reporter = None
        return result_obj

    def _build_result(
        self,
        *,
        job: Job,
        status: JobStatus,
        publication: FinalPublicationResult | None,
        template_result: TemplatePreparationResult | None,
        gnina_result: GninaGenerationResult | None,
        downstream_result: DownstreamFanoutResult | None,
        results_dir: Path,
        stage_root: Path,
        summary_path: Path,
        result_record_path: Path,
        stdout_path: Path,
        stderr_path: Path,
        error: str | None = None,
    ) -> Result:
        metrics = _result_metrics(
            template_result=template_result,
            gnina_result=gnina_result,
            downstream_result=downstream_result,
            publication=publication,
        )
        paths: dict[str, Path] = {
            "summary_json": summary_path,
            "result_record": result_record_path,
            "stdout_log": stdout_path,
            "stderr_log": stderr_path,
            "stages_dir": stage_root,
            "progress_events": results_dir / "inducia_progress.jsonl",
        }
        output_dir = results_dir / self.config.output_dir_name
        if output_dir.is_dir():
            paths["output_dir"] = output_dir
        if publication is not None:
            for key, path in (
                ("ranking_table", publication.ranking_table_path),
                ("pose_manifest", publication.pose_manifest_path),
                ("best_complex", publication.best_complex_path),
                ("best_protein", publication.best_protein_path),
                ("best_ligand", publication.best_ligand_path),
                ("best_pocket_manifest", publication.best_pocket_manifest_path),
                ("best_pocket_complex", publication.best_complex_path if publication.best_pocket_manifest_path is not None else None),
            ):
                if (
                    path is not None
                    and path.resolve().is_relative_to(output_dir.resolve())
                    and path.is_file()
                ):
                    paths[key] = path
        for key, candidate in (
            ("template_pose_manifest", template_result.manifest_path if template_result else stage_root / "template" / self.config.pose_manifest_filename),
            ("gnina_pose_manifest", gnina_result.manifest_path if gnina_result else stage_root / "gnina/gnina_pose_manifest.csv"),
            (
                "downstream_pose_manifest",
                downstream_result.manifest_path if downstream_result else None,
            ),
        ):
            if candidate is not None and candidate.is_file():
                paths[key] = candidate

        failure_summaries = []
        for key, stage in (
            ("template_pose_manifest", "template"),
            ("gnina_pose_manifest", "gnina"),
            ("downstream_pose_manifest", "downstream"),
        ):
            if key in paths:
                failure_summaries.extend(manifest_failures(paths[key], stage))
                report = paths[key].with_suffix(".failures.json")
                if report.is_file():
                    paths[f"{stage}_failures"] = report
        if publication is not None:
            existing = {
                (item["pose_id"], item["stage"], item["error"])
                for item in failure_summaries
            }
            failure_summaries.extend(
                {
                    "pose_id": record.pose_id,
                    "stage": record.failure_stage,
                    "error": record.failure_message,
                }
                for record in publication.records
                if record.final_status == "failed"
                and (record.pose_id, record.failure_stage, record.failure_message) not in existing
            )
        extra: dict[str, Any] = {
            "mode": self.config.mode,
            "phesa_pp_weights": list(PHESA_PP_WEIGHTS),
            "child_jobs": job.metadata.get("child_jobs", {}),
            "failure_summaries": failure_summaries,
            "config": self.config.model_dump(mode="json"),
        }
        if error is not None:
            extra["error"] = error
            metrics["error"] = error
        result_obj = Result(
            job_id=job.id,
            tool_name=self.tool_name,
            status=status,
            metrics=metrics,
            paths=paths,
            extra=extra,
        )
        _write_json_atomic(summary_path, result_obj.to_dict())
        return result_obj

    @staticmethod
    def _copy_output_tree_verified(source: Path, destination: Path) -> None:
        """Copy file contents without metadata and verify every file by SHA256."""
        if not source.is_dir():
            raise FileNotFoundError(source)
        if source.resolve() == destination.resolve():
            return
        if destination.exists():
            shutil.rmtree(destination)
        InduciaWorkflow._copy_tree_contents_without_metadata(source, destination)
        InduciaWorkflow._verify_output_tree(source, destination)

    @staticmethod
    def _verify_output_tree(source: Path, destination: Path) -> None:
        """Verify retention even after best-effort recovery copied partial output."""
        if not source.is_dir():
            raise FileNotFoundError(source)
        missing_or_changed: list[str] = []
        for source_file in sorted(path for path in source.rglob("*") if path.is_file()):
            relative = source_file.relative_to(source)
            copied = destination / relative
            if not copied.is_file() or _sha256(source_file) != _sha256(copied):
                missing_or_changed.append(str(relative))
        if missing_or_changed:
            joined = ", ".join(missing_or_changed)
            raise RuntimeError(f"Inducia copy-back verification failed for: {joined}")

    @staticmethod
    def _copy_partial_output(source: Path, destination: Path) -> None:
        """Best-effort copy of partial publication artifacts after failure."""
        InduciaWorkflow._copy_tree_contents_without_metadata(source, destination)

    @staticmethod
    def _copy_tree_contents_without_metadata(source: Path, destination: Path) -> None:
        """Recursively copy directories and file bytes without chmod or copystat."""
        if not source.is_dir():
            raise FileNotFoundError(source)
        if source.resolve() == destination.resolve():
            return
        destination.mkdir(parents=True, exist_ok=True)
        for source_path in sorted(source.rglob("*")):
            relative = source_path.relative_to(source)
            copied = destination / relative
            if source_path.is_dir():
                copied.mkdir(parents=True, exist_ok=True)
            elif source_path.is_file():
                copied.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(source_path, copied)

    @staticmethod
    def _validate_publication(
        publication: FinalPublicationResult,
        *,
        require_best: bool,
    ) -> None:
        required = [publication.pose_manifest_path, publication.ranking_table_path]
        if require_best:
            required.extend(
                path
                for path in (
                    publication.best_complex_path,
                    publication.best_protein_path,
                    publication.best_ligand_path,
                )
                if path is not None
            )
            if len(required) != 5:
                raise RuntimeError("Successful Inducia publication has incomplete best-pose paths.")
            if publication.best_pocket_manifest_path is not None:
                required.append(publication.best_pocket_manifest_path)
        missing = [str(path) for path in required if not path.is_file()]
        if missing:
            raise RuntimeError(
                "Inducia publication is missing declared artifact(s): " + ", ".join(missing)
            )
        with publication.pose_manifest_path.open(
            "r", encoding="utf-8", newline=""
        ) as handle:
            reader = csv.DictReader(handle)
            structure_columns = ("final_complex", "final_protein", "final_ligand")
            missing_columns = [
                column for column in structure_columns if column not in (reader.fieldnames or ())
            ]
            if missing_columns:
                raise RuntimeError(
                    "Inducia pose manifest is missing final artifact column(s): "
                    + ", ".join(missing_columns)
                )
            missing_structures = [
                raw_path
                for row in reader
                for column in structure_columns
                if (raw_path := str(row.get(column, "")).strip())
                and not Path(raw_path).is_file()
            ]
        if missing_structures:
            raise RuntimeError(
                "Inducia pose manifest declares missing structure artifact(s): "
                + ", ".join(missing_structures)
            )


def _result_metrics(
    *,
    template_result: TemplatePreparationResult | None,
    gnina_result: GninaGenerationResult | None,
    downstream_result: DownstreamFanoutResult | None,
    publication: FinalPublicationResult | None,
) -> dict[str, float | int | str]:
    if template_result is not None:
        generated = sum(
            record.status is not TemplatePoseStatus.PHESA_FAILED
            for record in template_result.records
        )
        clustered = len(
            {
                record.cluster_id
                for record in template_result.records
                if record.cluster_id is not None
            }
        )
    else:
        generated = len(gnina_result.poses) if gnina_result is not None else 0
        clustered = 0
    gnina_poses = gnina_result.poses if gnina_result is not None else ()
    downstream_records = downstream_result.records if downstream_result is not None else ()
    final_records = publication.records if publication is not None else ()
    finite_cnn_scores = [
        float(pose.cnn_score)
        for pose in gnina_poses
        if _is_finite(pose.cnn_score)
    ]
    scored = [record for record in final_records if record.final_status == "scored"]
    best = next((record for record in scored if record.final_rank == 1), None)
    best_comp_score = (
        float(best.downstream.comp_score)
        if best is not None and best.downstream is not None
        else None
    )
    return {
        "poses_generated": generated,
        "poses_clustered": clustered,
        "poses_minimized_or_docked": len(gnina_poses),
        "poses_hydrated": sum(record.grand_status == "completed" for record in downstream_records),
        "poses_selected_for_openbpmd": sum(
            record.selected_for_openbpmd for record in downstream_records
        ),
        "poses_scored": len(scored),
        "poses_failed": sum(record.final_status == "failed" for record in final_records),
        "best_gnina_cnnscore": max(finite_cnn_scores) if finite_cnn_scores else "NA",
        "best_comp_score": best_comp_score if best_comp_score is not None else "NA",
        "best_pose_id": best.pose_id if best is not None else "NA",
    }


def _relocate_publication(
    publication: FinalPublicationResult,
    *,
    source_root: Path,
    destination_root: Path,
) -> FinalPublicationResult:
    source_root = source_root.resolve()
    destination_root = destination_root.resolve()

    def relocate(path: Path | None) -> Path | None:
        if path is None:
            return None
        path = path.resolve()
        if path.is_relative_to(destination_root):
            return path
        if path.is_relative_to(source_root):
            return destination_root / path.relative_to(source_root)
        raise ValueError(f"Publication path is outside source and destination roots: {path}")

    pose_manifest_path = relocate(publication.pose_manifest_path)
    ranking_table_path = relocate(publication.ranking_table_path)
    assert pose_manifest_path is not None
    assert ranking_table_path is not None

    return FinalPublicationResult(
        records=publication.records,
        pose_manifest_path=pose_manifest_path,
        ranking_table_path=ranking_table_path,
        best_complex_path=relocate(publication.best_complex_path),
        best_protein_path=relocate(publication.best_protein_path),
        best_ligand_path=relocate(publication.best_ligand_path),
        best_pocket_manifest_path=relocate(publication.best_pocket_manifest_path),
    )


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _is_finite(value: object) -> bool:
    try:
        return math.isfinite(float(value))
    except (TypeError, ValueError):
        return False


def _write_json_atomic(path: Path, payload: dict[str, Any]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{uuid4().hex}.tmp")
    try:
        temporary.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)
    return path


__all__ = ["InduciaWorkflow"]

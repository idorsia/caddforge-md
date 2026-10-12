"""Template-mode PheSA alignment, clustering, and clash orchestration."""

from __future__ import annotations

import csv
import math
from dataclasses import replace
from pathlib import Path
from typing import Any

from cadd_descriptors.phesa.workflow import PhesaConfig, PhesaWorkflow
from caddforge.core.job import Job, JobStatus
from caddforge.core.result import Result

from .clashes import annotate_pose_clashes
from cadd_md.protein_links import detect_protein_links
from cadd_md.protein_states import protein_structure
from cadd_md.structure_contract import write_record
from .clustering import cluster_template_poses
from .config import PHESA_PP_WEIGHTS, InduciaConfig
from .models import (
    TemplatePoseRecord,
    TemplatePoseStatus,
    TemplatePreparationResult,
    template_pose_id,
    write_template_pose_manifest,
)
from .failures import ManifestFailureError
from .progress import InduciaProgressReporter
from .runner import (
    ChildPhaseOutcome,
    ChildPhaseRunner,
    ChildPhaseTask,
    child_runtime_config,
    record_child_jobs,
)


class TemplatePreparationError(ManifestFailureError):
    """Raised when template preparation cannot retain any usable pose."""

    def __init__(self, message: str, *, manifest_path: Path):
        super().__init__(message, manifest_path=manifest_path, stage="template")


class TemplatePosePreparer:
    """Run the complete Milestone 2 template-pose preparation phase."""

    def __init__(
        self,
        config: InduciaConfig,
        *,
        phase_runner: ChildPhaseRunner | None = None,
        progress_reporter: InduciaProgressReporter | None = None,
    ):
        if config.mode != "template":
            raise ValueError("TemplatePosePreparer requires mode='template'.")
        if config.template_ligand_sdf_path is None:  # defensive after config validation
            raise ValueError(
                "template_ligand_sdf_path is required for template preparation."
            )
        self.config = config
        self._parent_job: Job | None = None
        self.phase_runner = phase_runner or ChildPhaseRunner(
            backend=config.backend,
            max_local_workers=config.max_local_workers,
            registry_path=config.registry_path,
            poll_interval_seconds=config.progress.interval_seconds,
            progress_reporter=progress_reporter,
        )

    def prepare(
        self,
        work_dir: Path,
        *,
        parent_job: Job | None = None,
    ) -> TemplatePreparationResult:
        """Align all fixed weights, cluster poses, detect clashes, and write provenance."""
        stage_dir = Path(work_dir).resolve()
        stage_dir.mkdir(parents=True, exist_ok=True)
        phesa_root = stage_dir / "phesa"
        alignment_manifest = stage_dir / "phesa_alignment_manifest.csv"
        pose_manifest = stage_dir / self.config.pose_manifest_filename

        self._parent_job = parent_job
        try:
            alignment_records = self._run_all_phesa_alignments(phesa_root)
        finally:
            self._parent_job = None
        record_child_jobs(
            parent_job,
            phase="phesa",
            job_ids=[record.phesa_job_id for record in alignment_records],
            registry_path=self.config.registry_path,
        )
        write_template_pose_manifest(alignment_records, alignment_manifest)
        successful_alignments = [
            record
            for record in alignment_records
            if record.status is TemplatePoseStatus.ALIGNED
        ]
        if not successful_alignments:
            write_template_pose_manifest(alignment_records, pose_manifest)
            raise TemplatePreparationError(
                "All 21 fixed-weight PheSA alignments failed; template mode has no poses to cluster.",
                manifest_path=pose_manifest,
            )

        clustering_result = cluster_template_poses(
            alignment_records,
            rmsd_cutoff_angstrom=self.config.clustering.rmsd_cutoff_angstrom,
        )
        updates: dict[str, TemplatePoseRecord] = {}
        receptor = protein_structure(self.config.receptor_pdb_path)
        if receptor is None:
            raise ValueError("Receptor has no protein atoms")
        links = detect_protein_links(receptor)
        links_path = stage_dir / "protein_links.json"
        write_record(links_path, links)
        for representative in clustering_result.representatives:
            try:
                updates[representative.pose_id] = annotate_pose_clashes(
                    representative,
                    self.config.receptor_pdb_path,
                    allowed_vdw_overlap_angstrom=(
                        self.config.clash_detection.allowed_vdw_overlap_angstrom
                    ),
                    links=links,
                )
            except Exception as exc:  # per-pose tolerance is a protocol requirement
                updates[representative.pose_id] = replace(
                    representative,
                    status=TemplatePoseStatus.CLASH_FAILED,
                    failure_stage="clash_detection",
                    failure_message=str(exc),
                )

        final_records = tuple(
            updates.get(record.pose_id, record) for record in clustering_result.records
        )
        retained = tuple(
            record
            for record in final_records
            if record.status is TemplatePoseStatus.RETAINED
        )
        write_template_pose_manifest(final_records, pose_manifest)
        if not retained:
            raise TemplatePreparationError(
                "Every cluster representative failed clash detection or gnina residue formatting.",
                manifest_path=pose_manifest,
            )
        return TemplatePreparationResult(
            records=final_records,
            representatives=retained,
            alignment_manifest_path=alignment_manifest,
            manifest_path=pose_manifest,
            protein_links_path=links_path,
        )

    def _run_all_phesa_alignments(
        self, phesa_root: Path
    ) -> tuple[TemplatePoseRecord, ...]:
        """Run every fixed PheSA weight without stopping after individual failures."""
        phesa_root.mkdir(parents=True, exist_ok=True)
        tasks: list[ChildPhaseTask] = []
        failures: dict[str, TemplatePoseRecord] = {}
        for pp_weight in PHESA_PP_WEIGHTS:
            pose_id = template_pose_id(pp_weight)
            try:
                config = self._phesa_config(pp_weight, phesa_root)
                tasks.append(
                    ChildPhaseTask(
                        pose_id=pose_id,
                        workflow=PhesaWorkflow(config),
                        config=config,
                        phase="phesa",
                        parent_job=self._parent_job,
                    )
                )
            except Exception as exc:
                failures[pose_id] = _failed_phesa_record(
                    pose_id,
                    pp_weight,
                    error=str(exc),
                )

        outcomes = {
            outcome.pose_id: outcome for outcome in self.phase_runner.run_phase(tasks)
        }
        records: list[TemplatePoseRecord] = []
        for pp_weight in PHESA_PP_WEIGHTS:
            pose_id = template_pose_id(pp_weight)
            if pose_id in failures:
                records.append(failures[pose_id])
                continue
            records.append(
                _record_from_phesa_outcome(
                    pose_id=pose_id,
                    pp_weight=pp_weight,
                    outcome=outcomes[pose_id],
                )
            )
        return tuple(records)

    def _run_phesa_alignment(
        self,
        pp_weight: float,
        phesa_root: Path,
    ) -> TemplatePoseRecord:
        """Run one alignment through the public PheSA config/workflow interface."""
        pose_id = template_pose_id(pp_weight)
        try:
            config = self._phesa_config(pp_weight, phesa_root)
            outcome = self.phase_runner.run_phase(
                [
                    ChildPhaseTask(
                        pose_id=pose_id,
                        workflow=PhesaWorkflow(config),
                        config=config,
                    )
                ]
            )[0]
            return _record_from_phesa_outcome(
                pose_id=pose_id,
                pp_weight=pp_weight,
                outcome=outcome,
            )
        except Exception as exc:
            return _failed_phesa_record(
                pose_id,
                pp_weight,
                error=str(exc),
            )

    def _phesa_config(self, pp_weight: float, phesa_root: Path) -> PhesaConfig:
        pose_id = template_pose_id(pp_weight)
        return PhesaConfig(
            **child_runtime_config(
                self.config,
                run_directory=(phesa_root / pose_id).resolve(),
                job_suffix=f"phesa-{pose_id}",
            ),
            reference_sdf=self.config.template_ligand_sdf_path,
            candidate_sdf_files=[self.config.query_ligand_sdf_path],
            max_confs=self.config.phesa.max_confs,
            pp_weight=pp_weight,
        )


def _record_from_phesa_outcome(
    *,
    pose_id: str,
    pp_weight: float,
    outcome: ChildPhaseOutcome,
) -> TemplatePoseRecord:
    if outcome.status is not JobStatus.COMPLETED or outcome.result is None:
        return _failed_phesa_record(
            pose_id,
            pp_weight,
            job_id=outcome.job_id,
            error=outcome.error or "PheSA child failed.",
            diagnostic_paths=outcome.diagnostic_paths,
            failure_kind=outcome.failure_kind,
        )
    try:
        return replace(
            _record_from_phesa_result(
                pose_id=pose_id,
                pp_weight=pp_weight,
                phesa_job_id=outcome.job_id or outcome.result.job_id,
                result=outcome.result,
            ),
            diagnostic_paths=outcome.diagnostic_paths,
        )
    except Exception as exc:
        return _failed_phesa_record(
            pose_id,
            pp_weight,
            job_id=outcome.job_id,
            error=str(exc),
            diagnostic_paths=outcome.diagnostic_paths,
            failure_kind="result_validation",
        )


def _failed_phesa_record(
    pose_id: str,
    pp_weight: float,
    *,
    job_id: str | None = None,
    error: str,
    diagnostic_paths: dict[str, str] | None = None,
    failure_kind: str | None = None,
) -> TemplatePoseRecord:
    return TemplatePoseRecord(
        pose_id=pose_id,
        pp_weight=pp_weight,
        status=TemplatePoseStatus.PHESA_FAILED,
        phesa_job_id=job_id,
        failure_stage="phesa",
        failure_message=error,
        diagnostic_paths=diagnostic_paths or {},
        failure_kind=failure_kind,
    )


def _record_from_phesa_result(
    *,
    pose_id: str,
    pp_weight: float,
    phesa_job_id: str,
    result: Result,
) -> TemplatePoseRecord:
    manifest_path = result.paths.get("aligned_manifest_csv")
    if manifest_path is None:
        raise ValueError("PheSA result did not expose aligned_manifest_csv.")
    manifest = Path(manifest_path)
    if not manifest.is_file():
        raise ValueError(f"PheSA aligned manifest not found: {manifest}")
    with manifest.open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    if len(rows) != 1:
        raise ValueError(
            f"PheSA alignment for one query must produce exactly one manifest row; got {len(rows)}."
        )
    row = rows[0]
    aligned_path_text = str(row.get("aligned_candidate_sdf") or "").strip()
    if not aligned_path_text:
        raise ValueError("PheSA manifest row has no aligned_candidate_sdf.")
    aligned_path = Path(aligned_path_text)
    if not aligned_path.is_absolute():
        aligned_path = (manifest.parent / aligned_path).resolve()
    if not aligned_path.is_file():
        raise ValueError(f"PheSA aligned candidate not found: {aligned_path}")
    total_similarity = _required_finite_float(row, "total_similarity")
    return TemplatePoseRecord(
        pose_id=pose_id,
        pp_weight=pp_weight,
        status=TemplatePoseStatus.ALIGNED,
        phesa_job_id=phesa_job_id,
        aligned_ligand_sdf=aligned_path,
        total_similarity=total_similarity,
        pharmacophore_similarity=_optional_finite_float(
            row, "pharmacophore_similarity"
        ),
        shape_similarity=_optional_finite_float(row, "shape_similarity"),
        volume_contribution=_optional_finite_float(row, "volume_contribution"),
    )


def _required_finite_float(row: dict[str, Any], field_name: str) -> float:
    value = _optional_finite_float(row, field_name)
    if value is None:
        raise ValueError(f"PheSA manifest field {field_name} is missing or not finite.")
    return value


def _optional_finite_float(row: dict[str, Any], field_name: str) -> float | None:
    raw_value = row.get(field_name)
    if raw_value is None or str(raw_value).strip() == "":
        return None
    value = float(raw_value)
    return value if math.isfinite(value) else None


__all__ = ["TemplatePosePreparer", "TemplatePreparationError"]

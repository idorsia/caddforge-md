"""GNINA pose generation and artifact normalization for Inducia."""

from __future__ import annotations

import csv
import math
from dataclasses import replace
from pathlib import Path
from typing import Any, Literal

from cadd_docking.gnina import (
    GninaConfig,
    GninaWorkflow,
    build_rigid_complexes,
    write_manifest as write_complex_manifest,
)
from caddforge.core.job import Job, JobStatus
from caddforge.core.result import Result
from cadd_md.protein_links import (
    ProteinLinkRecord,
    detect_protein_links,
    validate_protein_links,
    write_protein_links,
)
from cadd_md.protein_states import protein_structure, residue_key, plan_protein_states
from cadd_md.protein_handoff import canonicalize_protein_states
from cadd_md.structure_contract import write_record

from .config import InduciaConfig
from .clashes import (
    ResidueIdentifier,
    auto_flexible_residues,
    protected_flexible_residues,
)
from .models import (
    GninaGenerationResult,
    GninaPoseFailure,
    GninaPoseRecord,
    TemplatePoseRecord,
    TemplatePreparationResult,
    write_gnina_pose_manifest,
)
from .progress import InduciaProgressReporter
from .failures import ManifestFailureError, child_diagnostic_paths
from .runner import (
    ChildPhaseOutcome,
    ChildPhaseRunner,
    ChildPhaseTask,
    child_runtime_config,
    record_child_jobs,
)


class GninaGenerationError(ManifestFailureError):
    """Raised when GNINA pose generation retains no usable pose."""

    def __init__(self, message: str, *, manifest_path: Path):
        super().__init__(message, manifest_path=manifest_path, stage="gnina")


class GninaPoseGenerator:
    """Run and normalize template or auto GNINA child workflows."""

    def __init__(
        self,
        config: InduciaConfig,
        *,
        phase_runner: ChildPhaseRunner | None = None,
        progress_reporter: InduciaProgressReporter | None = None,
    ):
        self.config = config
        self.phase_runner = phase_runner or ChildPhaseRunner(
            backend=config.backend,
            max_local_workers=config.max_local_workers,
            registry_path=config.registry_path,
            poll_interval_seconds=config.progress.interval_seconds,
            progress_reporter=progress_reporter,
        )

    def generate_template(
        self,
        preparation: TemplatePreparationResult,
        work_dir: Path,
        *,
        parent_job: Job | None = None,
    ) -> GninaGenerationResult:
        """Minimize every retained template representative independently."""
        if self.config.mode != "template":
            raise ValueError("generate_template requires mode='template'.")
        if self.config.template_ligand_sdf_path is None:  # validated invariant
            raise ValueError("template_ligand_sdf_path is required in template mode.")

        stage_dir = Path(work_dir).resolve()
        stage_dir.mkdir(parents=True, exist_ok=True)
        manifest_path = stage_dir / "gnina_pose_manifest.csv"
        poses: list[GninaPoseRecord] = []
        failures: list[GninaPoseFailure] = []
        self._prepare_links(stage_dir, preparation.protein_links_path)

        tasks: list[ChildPhaseTask] = []
        sources_by_pose_id: dict[str, tuple[TemplatePoseRecord, Path]] = {}
        for source in preparation.representatives:
            try:
                candidates = []
                by_key = {residue_key(r): r for r in self._receptor.residues}
                for key in source.flexible_residues:
                    if key not in by_key:
                        raise ValueError(
                            f"Flexible residue {key} is absent from the receptor"
                        )
                    r = by_key[key]
                    candidates.append(
                        ResidueIdentifier(
                            r.chain_id, int(r.number), r.insertion_code, r.name
                        )
                    )
                permitted, exclusions = protected_flexible_residues(
                    tuple(candidates), self._links
                )
                source = replace(
                    source,
                    flexible_residues=permitted,
                    flexibility_exclusions=source.flexibility_exclusions
                    + tuple(f"{k}: {v}" for k, v in exclusions.items()),
                )
                aligned_ligand = _required_source_ligand(source)
                child_config = GninaConfig(
                    **self._common_config(
                        run_directory=stage_dir / "children" / source.pose_id,
                        ligand_path=aligned_ligand,
                        job_suffix=f"gnina-{source.pose_id}",
                    ),
                    autobox_ligand_path=self.config.template_ligand_sdf_path,
                    flexres=list(source.flexible_residues),
                    minimize=True,
                    num_modes=1,
                )
                tasks.append(
                    ChildPhaseTask(
                        pose_id=source.pose_id,
                        workflow=GninaWorkflow(child_config),
                        config=child_config,
                        phase="gnina",
                        parent_job=parent_job,
                    )
                )
                sources_by_pose_id[source.pose_id] = (source, aligned_ligand)
            except Exception as exc:
                failures.append(
                    GninaPoseFailure(
                        pose_id=source.pose_id,
                        mode="template",
                        source_pose_id=source.pose_id,
                        failure_message=str(exc),
                    )
                )

        outcomes = self.phase_runner.run_phase(tasks)
        record_child_jobs(
            parent_job,
            phase="gnina",
            job_ids=[outcome.job_id for outcome in outcomes],
            registry_path=self.config.registry_path,
        )
        for outcome in outcomes:
            source, aligned_ligand = sources_by_pose_id[outcome.pose_id]
            if outcome.status is not JobStatus.COMPLETED or outcome.result is None:
                failures.append(
                    GninaPoseFailure(
                        pose_id=source.pose_id,
                        mode="template",
                        source_pose_id=source.pose_id,
                        gnina_job_id=outcome.job_id,
                        failure_message=outcome.error or "GNINA child failed.",
                        pp_weight=source.pp_weight,
                        diagnostic_paths=outcome.diagnostic_paths,
                        failure_kind=outcome.failure_kind,
                    )
                )
                continue
            try:
                rows = self._complex_rows(
                    result=outcome.result,
                    job_id=outcome.job_id or outcome.result.job_id,
                    ligand_template_path=aligned_ligand,
                    output_dir=stage_dir / "rigid_complexes" / source.pose_id,
                    output_stem=source.pose_id,
                    expected_modes=1,
                    use_rigid_builder=not source.flexible_residues,
                )
                poses.append(
                    replace(
                        _record_from_complex_row(
                            row=rows[0],
                            mode="template",
                            pose_id=source.pose_id,
                            gnina_job_id=outcome.job_id or outcome.result.job_id,
                            source=source,
                        ),
                        protein_links_path=self._links_path,
                        flexibility_exclusions=source.flexibility_exclusions,
                    )
                )
            except Exception as exc:  # per-pose failure isolation is intentional
                failures.append(
                    GninaPoseFailure(
                        pose_id=source.pose_id,
                        mode="template",
                        source_pose_id=source.pose_id,
                        gnina_job_id=outcome.job_id,
                        failure_message=str(exc),
                        pp_weight=source.pp_weight,
                        diagnostic_paths=outcome.diagnostic_paths,
                        failure_kind="result_validation",
                    )
                )

        write_gnina_pose_manifest(poses, failures, manifest_path)
        if not poses:
            raise GninaGenerationError(
                "Every template GNINA minimization failed.",
                manifest_path=manifest_path,
            )
        return GninaGenerationResult(
            poses=tuple(poses),
            failures=tuple(failures),
            manifest_path=manifest_path,
        )

    def generate_auto(
        self,
        work_dir: Path,
        *,
        parent_job: Job | None = None,
    ) -> GninaGenerationResult:
        """Run one full flexible docking and retain every successful output mode."""
        if self.config.mode != "auto":
            raise ValueError("generate_auto requires mode='auto'.")

        stage_dir = Path(work_dir).resolve()
        stage_dir.mkdir(parents=True, exist_ok=True)
        manifest_path = stage_dir / "gnina_pose_manifest.csv"
        self._prepare_links(stage_dir)
        flexible, selection = auto_flexible_residues(
            self.config.receptor_pdb_path,
            self.config.query_ligand_sdf_path,
            self._links,
            radius_angstrom=self.config.gnina.auto_flex_radius_angstrom,
            maximum=self.config.gnina.auto_max_flexible_residues,
        )
        write_record(stage_dir / "flexibility_selection.json", selection)
        child_kwargs = self._common_config(
            run_directory=stage_dir / "child",
            ligand_path=self.config.query_ligand_sdf_path,
            job_suffix="gnina-auto",
        )
        child_kwargs.update(self._auto_box_config())
        child_config = GninaConfig(
            **child_kwargs,
            flexres=list(flexible),
            num_modes=self.config.gnina.num_modes,
        )

        outcome = None
        self._all_poses_rejected = False
        try:
            outcome = self.phase_runner.run_phase(
                [
                    ChildPhaseTask(
                        pose_id="auto",
                        workflow=GninaWorkflow(child_config),
                        config=child_config,
                        phase="gnina",
                        parent_job=parent_job,
                    )
                ]
            )[0]
            record_child_jobs(
                parent_job,
                phase="gnina",
                job_ids=[outcome.job_id],
                registry_path=self.config.registry_path,
            )
            if outcome.status is not JobStatus.COMPLETED or outcome.result is None:
                raise _AutoGninaError(outcome)
            job_id = outcome.job_id or outcome.result.job_id
            rows = self._complex_rows(
                result=outcome.result,
                job_id=job_id,
                ligand_template_path=self.config.query_ligand_sdf_path,
                output_dir=stage_dir / "unused_rigid_complexes",
                output_stem="auto",
                expected_modes=None,
                use_rigid_builder=not flexible,
            )
            poses = tuple(
                replace(
                    _record_from_complex_row(
                        row=row,
                        mode="auto",
                        pose_id=f"auto-p{int(row['pose_rank']):04d}",
                        gnina_job_id=job_id,
                    ),
                    flexible_residues=flexible,
                    protein_links_path=self._links_path,
                    flexibility_exclusions=tuple(
                        f"{k}: {v}" for k, v in selection["exclusions"].items()
                    ),
                )
                for index, row in enumerate(rows, start=1)
            )
            failures = tuple(self._link_failures)
        except Exception as exc:
            job_id = outcome.job_id if outcome is not None else None
            failure = GninaPoseFailure(
                pose_id="auto",
                mode="auto",
                gnina_job_id=job_id,
                failure_message=str(exc),
                diagnostic_paths=(
                    outcome.diagnostic_paths if outcome is not None else {}
                ),
                failure_kind=(outcome.failure_kind if outcome is not None else None)
                or "result_validation",
            )
            retained_failures = (
                self._link_failures
                if self._all_poses_rejected and self._link_failures
                else [*self._link_failures, failure]
            )
            write_gnina_pose_manifest([], retained_failures, manifest_path)
            raise GninaGenerationError(
                "Auto GNINA docking retained no usable pose.",
                manifest_path=manifest_path,
            ) from exc

        write_gnina_pose_manifest(poses, failures, manifest_path)
        return GninaGenerationResult(
            poses=poses,
            failures=failures,
            manifest_path=manifest_path,
        )

    def _prepare_links(self, stage_dir: Path, source: Path | None = None) -> None:
        self._link_failures: list[GninaPoseFailure] = []
        self._receptor = protein_structure(self.config.receptor_pdb_path)
        if self._receptor is None:
            raise ValueError("Receptor has no protein atoms")
        self._links = (
            ProteinLinkRecord.model_validate_json(source.read_text())
            if source is not None
            else detect_protein_links(self._receptor)
        )
        if (
            source is not None
            and self._links.source_sha256 != self._receptor.source_sha256
        ):
            raise ValueError("Receptor changed since template cross-link detection")
        validate_protein_links(self._receptor, self._links)
        self._states = plan_protein_states(
            self._receptor,
            states=self.config.residue_states,
            disulfide_residues=self._links.disulfide_residue_indices(),
        )
        write_record(stage_dir / "protein_states.json", self._states)
        self._links_path = stage_dir / "protein_links.json"
        write_record(self._links_path, self._links)

    def _common_config(
        self,
        *,
        run_directory: Path,
        ligand_path: Path,
        job_suffix: str,
    ) -> dict[str, Any]:
        settings = self.config.gnina
        return {
            **child_runtime_config(
                self.config,
                run_directory=run_directory,
                job_suffix=job_suffix,
            ),
            "gnina_executable": settings.gnina_executable,
            "receptor_path": self.config.receptor_pdb_path,
            "ligand_path": ligand_path,
            "scoring": settings.scoring,
            "cnn_scoring": settings.cnn_scoring,
            "cnn": settings.cnn,
            "cnn_model": settings.cnn_model,
            "exhaustiveness": settings.exhaustiveness,
            "min_rmsd_filter": settings.min_rmsd_filter,
            "cpu": settings.cpu,
            "seed": settings.seed,
            "add_hydrogens": settings.add_hydrogens,
            "device": settings.device,
            "no_gpu": settings.no_gpu,
            "pose_sort_order": settings.pose_sort_order,
            "autobox_add": settings.autobox_add,
            "autobox_extend": settings.autobox_extend,
            "extra_gnina_args": list(settings.extra_gnina_args),
            "output_format": "sdf",
            "write_flex_receptor_output": True,
            "write_flexible_complexes": True,
            "flexible_complex_ligand_resname": self.config.ligand_resname,
        }

    def _auto_box_config(self) -> dict[str, Any]:
        if self.config.autobox_ligand_path is not None:
            return {"autobox_ligand_path": self.config.autobox_ligand_path}
        if self.config.box_center is None or self.config.box_size is None:
            raise ValueError(
                "Auto mode has no validated search-space definition."
            )
        center_x, center_y, center_z = self.config.box_center
        size_x, size_y, size_z = self.config.box_size
        return {
            "center_x": center_x,
            "center_y": center_y,
            "center_z": center_z,
            "size_x": size_x,
            "size_y": size_y,
            "size_z": size_z,
        }

    def _complex_rows(
        self,
        *,
        result: Result,
        job_id: str,
        ligand_template_path: Path,
        output_dir: Path,
        output_stem: str,
        expected_modes: int | None,
        use_rigid_builder: bool,
    ) -> list[dict[str, str]]:
        if use_rigid_builder:
            scores_path = _required_result_path(result, "best_scores_csv")
            score_rows = _read_csv(scores_path)
            if len(score_rows) != 1:
                raise ValueError(
                    "GNINA best_scores_csv must contain exactly one ligand row; "
                    f"got {len(score_rows)}."
                )
            pose_path = _manifest_path(score_rows[0], "pose_file", scores_path)
            raw_rows = build_rigid_complexes(
                receptor_path=self.config.receptor_pdb_path,
                ligand_template_path=ligand_template_path,
                pose_path=pose_path,
                output_dir=output_dir,
                output_stem=output_stem,
                ligand_name=output_stem,
                ligand_resname=self.config.ligand_resname,
            )
            rigid_manifest = output_dir / "rigid_complexes_manifest.csv"
            write_complex_manifest(rigid_manifest, raw_rows)
            rows = _read_csv(rigid_manifest)
        else:
            complex_manifest = _required_result_path(
                result,
                "flexible_complexes_manifest_csv",
            )
            rows = _read_csv(complex_manifest)

        source_manifest = rigid_manifest if use_rigid_builder else complex_manifest
        diagnostics = {
            **child_diagnostic_paths(None, result),
            "complex_manifest": str(source_manifest),
        }
        completed = [
            row for row in rows if row.get("status", "").strip() == "completed"
        ]
        rejected_rows = [
            row for row in rows if row.get("status", "").strip() != "completed"
        ]
        for index, row in enumerate(rejected_rows, start=1):
            message = (
                row.get("message")
                or row.get("error")
                or "GNINA producer rejected this pose without a reason"
            )
            rank = row.get("pose_rank", "").strip()
            if expected_modes is None:
                self._link_failures.append(
                    GninaPoseFailure(
                        pose_id=(
                            f"auto-p{int(rank):04d}"
                            if rank.isdigit()
                            else f"auto-rejected-{index:04d}"
                        ),
                        mode="auto",
                        gnina_job_id=job_id,
                        failure_message=message,
                        diagnostic_paths=diagnostics,
                        failure_kind="producer_rejection",
                    )
                )
        if not completed:
            self._all_poses_rejected = True
            messages = [
                row.get("message") or row.get("error") or "unspecified rejection"
                for row in rejected_rows
            ]
            raise ValueError(
                "GNINA complex manifest has no completed poses. " + "; ".join(messages)
            )
        if expected_modes is not None and len(completed) != expected_modes:
            raise ValueError(
                f"GNINA complex manifest must contain {expected_modes} completed pose(s); "
                f"got {len(completed)}."
            )
        completed.sort(key=lambda row: _required_positive_int(row, "pose_rank"))
        survivors = []
        accepted = []
        rejected = []
        for row in completed:
            try:
                _normalize_complex_paths(row, source_path=source_manifest)
                measurements = {}
                for field in ("complex_file", "protein_file"):
                    measurements[field] = write_protein_links(
                        Path(row[field]), self._links
                    )
                    state_path = Path(row[field]).with_suffix(".protein_states.json")
                    canonicalize_protein_states(
                        Path(row[field]),
                        self._states.model_copy(deep=True),
                        report_path=state_path,
                    )
                    if field == "complex_file":
                        row["protein_states_path"] = str(state_path)
                survivors.append(row)
                accepted.append({"pose_rank": row["pose_rank"], "links": measurements})
            except ValueError as exc:
                rejected.append({"pose_rank": row["pose_rank"], "message": str(exc)})
                self._link_failures.append(
                    GninaPoseFailure(
                        pose_id=f"auto-p{int(row['pose_rank']):04d}",
                        mode="auto",
                        gnina_job_id=job_id,
                        failure_message=str(exc),
                        diagnostic_paths=diagnostics,
                        failure_kind="chemistry_validation",
                    )
                )
        report_dir = output_dir
        report_dir.mkdir(parents=True, exist_ok=True)
        write_record(
            report_dir / "cross_link_validation.json",
            {
                "accepted_ranks": [r["pose_rank"] for r in survivors],
                "accepted": accepted,
                "rejected": rejected,
                "protein_links_path": str(self._links_path),
            },
        )
        if not survivors:
            self._all_poses_rejected = True
            raise ValueError(
                "GNINA cross-link validation rejected all poses: "
                + "; ".join(r["message"] for r in rejected)
            )
        return survivors


class _AutoGninaError(RuntimeError):
    """Retain an auto GNINA child outcome while unwinding normalization."""

    def __init__(self, outcome: ChildPhaseOutcome):
        super().__init__(outcome.error or "Auto GNINA child failed.")
        self.outcome = outcome


def _required_source_ligand(source: TemplatePoseRecord) -> Path:
    path = source.aligned_ligand_sdf
    if path is None or not path.is_file():
        raise ValueError(
            f"Template pose {source.pose_id} has no readable aligned_ligand_sdf."
        )
    return path.resolve()


def _required_result_path(result: Result, key: str) -> Path:
    value = result.paths.get(key)
    if value is None:
        raise ValueError(f"GNINA result did not expose documented path '{key}'.")
    path = Path(value)
    if not path.is_file():
        raise ValueError(f"GNINA result path '{key}' is not a readable file: {path}")
    return path.resolve()


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def _manifest_path(row: dict[str, str], field_name: str, manifest_path: Path) -> Path:
    raw_value = row.get(field_name, "").strip()
    if not raw_value:
        raise ValueError(f"GNINA manifest field '{field_name}' is empty.")
    path = Path(raw_value)
    if not path.is_absolute():
        path = manifest_path.parent / path
    if not path.is_file():
        raise ValueError(f"GNINA manifest field '{field_name}' is not readable: {path}")
    return path.resolve()


def _normalize_complex_paths(row: dict[str, str], *, source_path: Path) -> None:
    _required_positive_int(row, "pose_rank")
    for field_name in ("complex_file", "protein_file", "ligand_pose_file"):
        row[field_name] = str(_manifest_path(row, field_name, source_path))


def _record_from_complex_row(
    *,
    row: dict[str, str],
    mode: Literal["template", "auto"],
    pose_id: str,
    gnina_job_id: str,
    source: TemplatePoseRecord | None = None,
) -> GninaPoseRecord:
    return GninaPoseRecord(
        pose_id=pose_id,
        mode=mode,
        source_pose_id=source.pose_id if source else None,
        source_pose_index=source.source_pose_index if source else 1,
        pp_weight=source.pp_weight if source else None,
        total_similarity=source.total_similarity if source else None,
        pharmacophore_similarity=(source.pharmacophore_similarity if source else None),
        shape_similarity=source.shape_similarity if source else None,
        volume_contribution=source.volume_contribution if source else None,
        cluster_id=source.cluster_id if source else None,
        cluster_size=source.cluster_size if source else None,
        clashing_residues=source.clashing_residues if source else (),
        flexible_residues=source.flexible_residues if source else (),
        gnina_job_id=gnina_job_id,
        gnina_pose_rank=_required_positive_int(row, "pose_rank"),
        minimized_affinity=_optional_finite_float(row, "minimizedAffinity"),
        cnn_score=_optional_finite_float(row, "CNNscore"),
        cnn_affinity=_optional_finite_float(row, "CNNaffinity"),
        cnn_vs=_optional_finite_float(row, "CNN_VS"),
        cnn_affinity_variance=_optional_finite_float(row, "CNNaffinity_variance"),
        complex_pdb=Path(row["complex_file"]),
        protein_pdb=Path(row["protein_file"]),
        ligand_sdf=Path(row["ligand_pose_file"]),
        protein_states_path=(
            Path(row["protein_states_path"]) if row.get("protein_states_path") else None
        ),
    )


def _required_positive_int(row: dict[str, str], field_name: str) -> int:
    raw_value = row.get(field_name, "").strip()
    try:
        value = int(raw_value)
    except ValueError as exc:
        raise ValueError(
            f"GNINA manifest field '{field_name}' is not an integer."
        ) from exc
    if value < 1:
        raise ValueError(f"GNINA manifest field '{field_name}' must be positive.")
    return value


def _optional_finite_float(row: dict[str, str], field_name: str) -> float | None:
    raw_value = row.get(field_name, "").strip()
    if not raw_value:
        return None
    try:
        value = float(raw_value)
    except ValueError as exc:
        raise ValueError(
            f"GNINA manifest field '{field_name}' is not numeric."
        ) from exc
    return value if math.isfinite(value) else None


__all__ = ["GninaGenerationError", "GninaPoseGenerator"]

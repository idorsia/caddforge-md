"""Mandatory GRAND and CNNscore-shortlisted OpenBPMD fan-out for Inducia."""

from __future__ import annotations

import math
from dataclasses import replace
from pathlib import Path

from caddforge.core.job import Job, JobStatus
from caddforge.core.result import Result

from cadd_md.grand.workflow import GrandConfig, GrandWorkflow
from cadd_md.openbpmd.workflow import OpenBPMDConfig, OpenBPMDWorkflow

from .config import InduciaConfig
from .models import (
    DownstreamFanoutResult,
    DownstreamPoseRecord,
    GninaGenerationResult,
    GninaPoseRecord,
    write_downstream_manifest,
)
from .progress import InduciaProgressReporter
from .failures import ManifestFailureError
from .runner import (
    ChildPhaseOutcome,
    ChildPhaseRunner,
    ChildPhaseTask,
    child_runtime_config,
    record_child_jobs,
)


class DownstreamFanoutError(ManifestFailureError):
    """Raised when downstream fan-out leaves no pose eligible for ranking."""

    def __init__(self, message: str, *, result: DownstreamFanoutResult):
        super().__init__(message, manifest_path=result.manifest_path, stage="downstream")
        self.result = result
        self.manifest_path = result.manifest_path


class InduciaDownstreamRunner:
    """Hydrate every GNINA pose, shortlist by CNNscore, and run OpenBPMD."""

    def __init__(
        self,
        config: InduciaConfig,
        *,
        phase_runner: ChildPhaseRunner | None = None,
        progress_reporter: InduciaProgressReporter | None = None,
    ) -> None:
        self.config = config
        self.phase_runner = phase_runner or ChildPhaseRunner(
            backend=config.backend,
            max_local_workers=config.max_local_workers,
            registry_path=config.registry_path,
            poll_interval_seconds=config.progress.interval_seconds,
            progress_reporter=progress_reporter,
        )

    def run(
        self,
        gnina_result: GninaGenerationResult,
        work_dir: Path,
        *,
        parent_job: Job | None = None,
    ) -> DownstreamFanoutResult:
        """Run mandatory GRAND followed by selected OpenBPMD children."""
        stage_dir = Path(work_dir).resolve()
        stage_dir.mkdir(parents=True, exist_ok=True)
        manifest_path = stage_dir / "downstream_pose_manifest.csv"
        if not gnina_result.poses:
            empty_result = DownstreamFanoutResult(
                records=(), manifest_path=manifest_path
            )
            write_downstream_manifest([], manifest_path)
            raise DownstreamFanoutError(
                "No GNINA survivor was available for mandatory GRAND sampling.",
                result=empty_result,
            )

        records = {
            pose.pose_id: DownstreamPoseRecord(pose=pose) for pose in gnina_result.poses
        }
        grand_tasks: list[ChildPhaseTask] = []
        for pose in gnina_result.poses:
            try:
                grand_config = self._grand_config(pose, stage_dir)
                grand_tasks.append(
                    ChildPhaseTask(
                        pose_id=pose.pose_id,
                        workflow=GrandWorkflow(grand_config),
                        config=grand_config,
                        phase="grand",
                        parent_job=parent_job,
                    )
                )
            except Exception as exc:
                records[pose.pose_id] = replace(
                    records[pose.pose_id],
                    grand_status="failed",
                    selection_status="failed",
                    failure_stage="grand_configuration",
                    failure_message=str(exc),
                )

        grand_outcomes = self.phase_runner.run_phase(grand_tasks)
        record_child_jobs(
            parent_job,
            phase="grand",
            job_ids=[outcome.job_id for outcome in grand_outcomes],
            registry_path=self.config.registry_path,
        )
        for outcome in grand_outcomes:
            current = records[outcome.pose_id]
            records[outcome.pose_id] = self._apply_grand_outcome(current, outcome)

        self._persist(records, manifest_path)
        hydrated = [
            record for record in records.values() if record.grand_status == "completed"
        ]
        if not hydrated:
            self._raise_no_survivors(
                records,
                manifest_path,
                "Every mandatory GRAND child failed; no hydrated pose survived.",
            )

        records = self._apply_cnnscore_shortlist(records)
        self._persist(records, manifest_path)
        selected = sorted(
            (
                record
                for record in records.values()
                if record.selection_status == "selected"
            ),
            key=lambda record: (record.cnnscore_rank or 0, record.pose.pose_id),
        )
        if not selected:
            self._raise_no_survivors(
                records,
                manifest_path,
                "No hydrated pose had a finite GNINA CNNscore for OpenBPMD selection.",
            )

        openbpmd_tasks: list[ChildPhaseTask] = []
        for record in selected:
            try:
                openbpmd_config = self._openbpmd_config(record, stage_dir)
                openbpmd_tasks.append(
                    ChildPhaseTask(
                        pose_id=record.pose.pose_id,
                        workflow=OpenBPMDWorkflow(openbpmd_config),
                        config=openbpmd_config,
                        phase="openbpmd",
                        parent_job=parent_job,
                    )
                )
            except Exception as exc:
                records[record.pose.pose_id] = replace(
                    record,
                    openbpmd_status="failed",
                    failure_stage="openbpmd_configuration",
                    failure_message=str(exc),
                )

        openbpmd_outcomes = self.phase_runner.run_phase(openbpmd_tasks)
        record_child_jobs(
            parent_job,
            phase="openbpmd",
            job_ids=[outcome.job_id for outcome in openbpmd_outcomes],
            registry_path=self.config.registry_path,
        )
        for outcome in openbpmd_outcomes:
            current = records[outcome.pose_id]
            records[outcome.pose_id] = self._apply_openbpmd_outcome(current, outcome)

        result = self._persist(records, manifest_path)
        if not result.scored:
            raise DownstreamFanoutError(
                "Every selected OpenBPMD child failed or returned an invalid CompScore.",
                result=result,
            )
        return result

    def _grand_config(self, pose: GninaPoseRecord, stage_dir: Path) -> GrandConfig:
        _validate_pose_id(pose.pose_id)
        settings = self.config.grand
        return GrandConfig(
            **child_runtime_config(
                self.config,
                run_directory=stage_dir / "grand" / pose.pose_id,
                job_suffix=f"grand-{pose.pose_id}",
            ),
            complex_pdb_path=pose.complex_pdb,
            protein_states_path=pose.protein_states_path,
            protein_links_path=pose.protein_links_path,
            ligand_template_sdf=pose.ligand_sdf,
            ligand_resname=self.config.ligand_resname,
            sphere_radius_angstrom=settings.sphere_radius_angstrom,
            n_ghost_waters=settings.n_ghost_waters,
            nonbonded_cutoff_nm=settings.nonbonded_cutoff_nm,
            temperature_kelvin=settings.temperature_kelvin,
            initialization_passes=settings.initialization_passes,
            max_production_passes=settings.max_production_passes,
            ph=settings.ph,
            padding_nm=settings.padding_nm,
            ionic_strength_molar=settings.ionic_strength_molar,
            align_selection=settings.align_selection,
            frame_analysis_interval=settings.frame_analysis_interval,
            log_sync_interval_seconds=self.config.progress.interval_seconds,
        )

    def _openbpmd_config(
        self,
        record: DownstreamPoseRecord,
        stage_dir: Path,
    ) -> OpenBPMDConfig:
        hydrated_complex = record.hydrated_complex_pdb
        if hydrated_complex is None:
            raise ValueError(
                f"Pose {record.pose.pose_id} has no hydrated complex for OpenBPMD."
            )
        settings = self.config.openbpmd
        return OpenBPMDConfig(
            **child_runtime_config(
                self.config,
                run_directory=stage_dir / "openbpmd" / record.pose.pose_id,
                job_suffix=f"openbpmd-{record.pose.pose_id}",
            ),
            complex_pdb_path=hydrated_complex,
            ligand_path=record.hydrated_ligand_sdf,
            input_system_kind="pocket_hydrated",
            structure_manifest_path=record.hydrated_pocket_manifest,
            hydrogen_policy="preserve",
            solvent_padding_angstrom=settings.solvent_padding_angstrom,
            ionic_strength_molar=self.config.grand.ionic_strength_molar,
            protein_states_path=record.hydrated_protein_states_path,
            protein_links_path=record.hydrated_protein_links_path,
            ligand_net_charge=settings.ligand_net_charge,
            lig_resname=self.config.ligand_resname,
            openbpmd_script_path=settings.openbpmd_script_path,
            nreps=settings.nreps,
            hill_height=settings.hill_height,
            deposit_interval_ps=settings.deposit_interval_ps,
            log_sync_interval_seconds=self.config.progress.interval_seconds,
        )

    @staticmethod
    def _apply_grand_outcome(
        record: DownstreamPoseRecord,
        outcome: ChildPhaseOutcome,
    ) -> DownstreamPoseRecord:
        if outcome.status is not JobStatus.COMPLETED or outcome.result is None:
            return replace(
                record,
                grand_job_id=outcome.job_id,
                grand_status="failed",
                selection_status="failed",
                failure_stage="grand",
                failure_message=outcome.error or "GRAND child failed.",
                diagnostic_paths=outcome.diagnostic_paths,
                failure_kind=outcome.failure_kind,
            )
        try:
            complex_pdb = _required_result_file(
                outcome.result,
                "representative_pocket_complex",
            )
            protein_pdb = _required_result_file(
                outcome.result,
                "representative_protein",
            )
            ligand_sdf = _required_result_file(
                outcome.result,
                "representative_ligand",
            )
            states_path = links_path = None
            pocket_manifest = _required_result_file(outcome.result, "pocket_manifest")
            if record.pose.protein_states_path is not None:
                states_path = _required_result_file(outcome.result, "protein_states")
                links_path = _required_result_file(outcome.result, "protein_links")
        except Exception as exc:
            return replace(
                record,
                grand_job_id=outcome.job_id,
                grand_status="failed",
                selection_status="failed",
                failure_stage="grand_artifacts",
                failure_message=str(exc),
                diagnostic_paths=outcome.diagnostic_paths,
                failure_kind="result_validation",
            )
        return replace(
            record,
            grand_job_id=outcome.job_id,
            grand_status="completed",
            hydrated_complex_pdb=complex_pdb,
            hydrated_pocket_manifest=pocket_manifest,
            hydrated_protein_pdb=protein_pdb,
            hydrated_ligand_sdf=ligand_sdf,
            hydrated_protein_states_path=states_path,
            hydrated_protein_links_path=links_path,
        )

    def _apply_cnnscore_shortlist(
        self,
        records: dict[str, DownstreamPoseRecord],
    ) -> dict[str, DownstreamPoseRecord]:
        valid: list[tuple[float, DownstreamPoseRecord]] = []
        updated = dict(records)
        for record in records.values():
            if record.grand_status != "completed":
                continue
            cnn_score = _finite_float(record.pose.cnn_score)
            if cnn_score is None:
                updated[record.pose.pose_id] = replace(
                    record,
                    selection_status="failed",
                    failure_stage="cnnscore_validation",
                    failure_message=(
                        "GNINA CNNscore is missing, non-numeric, NaN, or infinite."
                    ),
                )
                continue
            valid.append((cnn_score, record))

        ordered = sorted(valid, key=lambda item: (-item[0], item[1].pose.pose_id))
        limit = self.config.openbpmd.max_input_complexes
        selected_count = len(ordered) if limit is None else min(limit, len(ordered))
        for index, (_cnn_score, record) in enumerate(ordered, start=1):
            selected = index <= selected_count
            updated[record.pose.pose_id] = replace(
                record,
                cnnscore_rank=index,
                selected_for_openbpmd=selected,
                selection_status="selected" if selected else "not_selected",
            )
        return updated

    @staticmethod
    def _apply_openbpmd_outcome(
        record: DownstreamPoseRecord,
        outcome: ChildPhaseOutcome,
    ) -> DownstreamPoseRecord:
        if outcome.status is not JobStatus.COMPLETED or outcome.result is None:
            return replace(
                record,
                openbpmd_job_id=outcome.job_id,
                openbpmd_status="failed",
                failure_stage="openbpmd",
                failure_message=outcome.error or "OpenBPMD child failed.",
                diagnostic_paths=outcome.diagnostic_paths,
                failure_kind=outcome.failure_kind,
            )
        try:
            comp_score = _required_finite_metric(outcome.result, "comp_score")
        except Exception as exc:
            return replace(
                record,
                openbpmd_job_id=outcome.job_id,
                openbpmd_status="failed",
                failure_stage="openbpmd_scoring",
                failure_message=str(exc),
                diagnostic_paths=outcome.diagnostic_paths,
                failure_kind="result_validation",
            )
        return replace(
            record,
            openbpmd_job_id=outcome.job_id,
            openbpmd_status="completed",
            comp_score=comp_score,
            pose_score=_optional_finite_metric(outcome.result, "pose_score"),
            contact_score=_optional_finite_metric(outcome.result, "contact_score"),
        )

    @staticmethod
    def _persist(
        records: dict[str, DownstreamPoseRecord],
        manifest_path: Path,
    ) -> DownstreamFanoutResult:
        write_downstream_manifest(records.values(), manifest_path)
        ordered = tuple(records[pose_id] for pose_id in sorted(records))
        return DownstreamFanoutResult(records=ordered, manifest_path=manifest_path)

    @classmethod
    def _raise_no_survivors(
        cls,
        records: dict[str, DownstreamPoseRecord],
        manifest_path: Path,
        message: str,
    ) -> None:
        raise DownstreamFanoutError(
            message,
            result=cls._persist(records, manifest_path),
        )


def _required_result_file(result: Result, key: str) -> Path:
    value = result.paths.get(key)
    if value is None:
        raise ValueError(f"Child result did not expose documented path '{key}'.")
    path = Path(value)
    if not path.is_file():
        raise ValueError(f"Child result path '{key}' is not a readable file: {path}")
    return path.resolve()


def _required_finite_metric(result: Result, key: str) -> float:
    value = _optional_finite_metric(result, key)
    if value is None:
        raise ValueError(
            f"OpenBPMD metric '{key}' is missing, non-numeric, NaN, or infinite."
        )
    return value


def _optional_finite_metric(result: Result, key: str) -> float | None:
    return _finite_float(result.metrics.get(key))


def _finite_float(raw_value: object) -> float | None:
    if raw_value is None:
        return None
    try:
        value = float(raw_value)
    except (TypeError, ValueError):
        return None
    return value if math.isfinite(value) else None


def _validate_pose_id(pose_id: str) -> None:
    if (
        not pose_id
        or Path(pose_id).name != pose_id
        or "/" in pose_id
        or "\\" in pose_id
    ):
        raise ValueError(f"Pose ID is not safe for a child directory name: {pose_id!r}")


__all__ = ["DownstreamFanoutError", "InduciaDownstreamRunner"]

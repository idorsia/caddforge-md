"""Independent GaMD reanalysis, sharing the existing worker and scientific engine."""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Literal
from uuid import uuid4

from caddforge.config import BaseConfig
from caddforge.core import Job, JobStatus, Result
from caddforge.core.execution import default_run_directory, persist_config
from caddforge.core.job_registry import record_job
from caddforge.core.reporting import report_stage
from pydantic import ConfigDict, Field, StrictInt, model_validator

from .config import AnalysisConfig, Positive
from .workflow import GaMDWorkflow


class GaMDAnalysisConfig(BaseConfig):
    """Reweight exact saved observations without running dynamics or copying an ensemble."""

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)
    source_result_path: Path
    replica_indices: list[int] | None = Field(
        default=None,
        description="Null requires the complete successful ensemble; explicitly select completed replica indices for partial ensembles.",
    )
    source_job_ids: list[str] = Field(default_factory=list)
    analysis: AnalysisConfig = Field(default_factory=AnalysisConfig)
    seed: StrictInt = Field(default=1, ge=0, le=2**63 - 1)
    result_sync_interval_seconds: Positive = 5
    input_retry_attempts: int = Field(default=3, ge=1, le=20)
    input_retry_delay_seconds: Positive = 1

    @property
    def mode(self) -> Literal["analyze"]:
        return "analyze"

    @property
    def resume(self) -> bool:
        return False

    @model_validator(mode="after")
    def validate_selection(self):
        if self.replica_indices is not None and (
            not self.replica_indices
            or len(set(self.replica_indices)) != len(self.replica_indices)
            or min(self.replica_indices) < 0
        ):
            raise ValueError(
                "Select at least one distinct nonnegative completed replica index"
            )
        self.source_result_path = self.source_result_path.expanduser().resolve()
        return self

    @classmethod
    def example_dict(cls):
        from .config import GaMDConfig

        example = super().example_dict()
        example["source_result_path"] = "results/result_record.json"
        example["analysis"] = GaMDConfig.example_dict()["analysis"]
        return example


class GaMDAnalysisWorkflow(GaMDWorkflow):
    """Reuse scratch, logging, verified publication and lifecycle from GaMD."""

    tool_name = "gamd-analysis"

    def prepare_job(self) -> Job:
        identifier = uuid4().hex
        root = Path(
            self.config.run_directory or default_run_directory("runs", identifier)
        ).resolve()
        root.mkdir(parents=True, exist_ok=True)
        job = Job(
            identifier,
            self.tool_name,
            backend=self.config.backend,
            run_directory=root,
            metadata={
                "section": "md",
                "source_job_ids": self.config.source_job_ids,
                "master_seed": self.config.seed,
                "job_name": self.config.job_name,
                "role": "analysis",
            },
        )
        persist_config(self.config, root)
        job.save_metadata(root / "metadata.json")
        record_job(job, registry_path=self.config.registry_path)
        return job

    def submit(self, **kwargs):
        from caddforge.core.execution import submit_workflow

        from cadd_md.tool import GaMDAnalysisTool

        return submit_workflow(
            self,
            self.config,
            backend_name=self.config.backend,
            input_ports=GaMDAnalysisTool.input_ports,
            **kwargs,
        )

    def _execute(self, job, context, runtime) -> Result:
        from .analysis import analyze_gamd
        from .gui import source_entries
        from .gui_results import publish_views

        entries = source_entries(self.config.source_result_path)
        requested = self.config.replica_indices
        chosen = (
            entries
            if requested is None
            else [e for e in entries if int(e["replica_index"]) in requested]
        )
        if not chosen or (requested is not None and len(chosen) != len(requested)):
            raise ValueError("The selected replica identities do not match the source")
        if any(e["status"].upper() != "COMPLETED" for e in chosen):
            raise ValueError(
                "Selected ensemble contains unfinished replicas; select completed replicas explicitly"
            )
        source = runtime.work / "selected-replicas.csv"
        keys = sorted(set().union(*(e.keys() for e in chosen)))
        with source.open("w", newline="") as handle:
            writer = csv.DictWriter(handle, keys)
            writer.writeheader()
            writer.writerows(chosen)
        source_ids = set(job.metadata["source_job_ids"]) | {
            e["job_id"] for e in chosen if e.get("job_id")
        }
        job.metadata["source_job_ids"] = sorted(source_ids)
        staged = runtime.stage_analysis(source)
        report_stage(
            "analysis",
            summary="Reweighting selected saved GaMD observations; no dynamics",
        )
        analysis_dir = runtime.work / "analysis"
        report = analyze_gamd(
            staged, self.config.analysis, analysis_dir, seed=self.config.seed
        )
        warnings = (
            [f"Explicit subset: {len(chosen)} of {len(entries)} source replicas."]
            if len(chosen) != len(entries)
            else []
        )
        views = publish_views(
            runtime.work,
            {**report, "_report_path": str(analysis_dir / "analysis.json")},
            chosen,
            warnings=warnings,
        )
        return Result(
            job.id,
            self.tool_name,
            JobStatus.COMPLETED,
            {
                "analysis_status": report["analysis_status"],
                "replicas_analyzed": len(chosen),
            },
            {
                "analysis": analysis_dir / "analysis.json",
                "gui_analysis_manifest": views,
                "selected_replicas": source,
            },
            {
                "source_job_ids": job.metadata["source_job_ids"],
                "selected_replica_indices": [int(e["replica_index"]) for e in chosen],
            },
        )

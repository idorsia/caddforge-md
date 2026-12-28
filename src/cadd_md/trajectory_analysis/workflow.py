"""Independent analysis execution using shared reporting and verified publication."""

from __future__ import annotations

import json
from pathlib import Path
from uuid import uuid4

from caddforge.core.artifact_sync import publish_closed_tree
from caddforge.core.execution import default_run_directory
from caddforge.core.filesystem import atomic_write_json, copy_verified
from caddforge.core.job import Job, JobStatus
from caddforge.core.job_registry import record_job
from caddforge.core.lifecycle import execute_job
from caddforge.core.reporting import current_reporter, reported_workflow
from caddforge.core.result import Result
from caddforge.core.runtime_context import RuntimeContext, context_from_job
from caddforge.core.workflow import Workflow

from .analysis import analyze_source
from .config import TrajectoryAnalysisConfig


class TrajectoryAnalysisWorkflow(Workflow):
    tool_name = "trajectory-analysis"
    section = "md"
    observer_factory = None

    def additional_results(self, records, output, destination):
        """Publish optional derived metrics and files within the same lifecycle."""
        return {}, {}

    def __init__(self, config: TrajectoryAnalysisConfig) -> None:
        self.config = config

    def prepare_job(self) -> Job:
        identifier = uuid4().hex
        root = Path(
            self.config.run_directory or default_run_directory("runs", identifier)
        ).resolve()
        root.mkdir(parents=True, exist_ok=True)
        source_ids = sorted(
            set(
                self.config.source_job_ids
                + [s.source_job_id for s in self.config.sources if s.source_job_id]
            )
        )
        job = Job(
            id=identifier,
            tool_name=self.tool_name,
            run_directory=root,
            metadata={"section": self.section, "source_job_ids": source_ids},
        )
        if self.config.job_name:
            job.metadata["job_name"] = self.config.job_name
        atomic_write_json(root / "config.json", self.config.model_dump(mode="json"))
        job.save_metadata(root / "metadata.json")
        record_job(job, registry_path=self.config.registry_path)
        return job

    def run(self, job: Job, context: RuntimeContext | None = None) -> Result:
        """Use the same lifecycle for direct Python and backend-managed execution."""
        context = context or context_from_job(job)
        if not context.managed_execution:
            return execute_job(
                job, self._run, context, registry_path=self.config.registry_path
            )
        return self._run(job, context)

    @reported_workflow(__name__.rsplit(".", 1)[0])
    def _run(self, job: Job, context: RuntimeContext | None = None) -> Result:
        context = context or context_from_job(job)
        root = Path(job.run_directory).resolve()
        work = (
            context.scratch_subdir(f"trajectory-analysis-{job.id}")
            if context.allocated_runtime
            else root / "analysis-work"
        )
        destination = root / "results/analysis"
        output = work / "analysis" if context.allocated_runtime else destination
        output.mkdir(parents=True, exist_ok=True)
        context.retain_scratch("Trajectory analysis has not been published")
        records = []
        staged_config = self.config
        try:
            if self.config.reference_path is not None:
                reference = work / ("reference" + self.config.reference_path.suffix)
                copy_verified(self.config.reference_path, reference)
                staged_config = self.config.model_copy(
                    update={"reference_path": reference}
                )
            for source in self.config.sources:
                # Canonical suffix selects the declared reader even if the original file was misnamed.
                inputs = work / "inputs" / source.id
                inputs.mkdir(parents=True, exist_ok=True)
                staged = source.model_copy()
                for key in ("topology_path", "trajectory_path", "state_data_path"):
                    path = getattr(source, key)
                    if path is not None:
                        suffix = (
                            f".{source.trajectory_format}"
                            if key == "trajectory_path"
                            else path.suffix
                        )
                        if (
                            not context.allocated_runtime
                            and path.suffix.lower() == suffix.lower()
                        ):
                            continue
                        target = inputs / (key + suffix)
                        copy_verified(path, target)
                        setattr(staged, key, target)
                record = analyze_source(
                    staged_config,
                    staged,
                    output / source.id,
                    observer_factory=self.observer_factory,
                    duration_ns=getattr(self.config, "duration_ns", None),
                    budget=self.config.preview_max_bytes // len(self.config.sources),
                    max_plot_points=min(
                        2000, max(2, 20000 // (len(self.config.sources) * 6))
                    ),
                    max_preview_frames=self.config.preview_max_frames
                    // len(self.config.sources),
                )
                provenance_path = output / source.id / "provenance.json"
                provenance = json.loads(provenance_path.read_text())
                provenance.update(
                    topology_path=str(source.topology_path),
                    trajectory_path=str(source.trajectory_path),
                )
                atomic_write_json(provenance_path, provenance)
                records.append(record)
            metrics, paths = self.additional_results(records, output, destination)
            write_analysis_manifest(
                output, records, self.config.sources, job.metadata["source_job_ids"]
            )
            reporter = current_reporter()
            if reporter:
                reporter.stage(
                    "publication",
                    summary="Verifying analysis, provenance and playback artifacts",
                )
            if not publish_closed_tree(output, destination).complete:
                raise OSError("Analysis publication incomplete; scratch retained")
            result = Result(
                job.id,
                self.tool_name,
                JobStatus.COMPLETED,
                metrics={
                    **metrics,
                    "sources": len(records),
                    "analyzed_frames": sum(r["frames"] for r in records),
                },
                paths={
                    **paths,
                    "analysis_manifest": destination / "analysis-manifest.json",
                    "analysis_dir": destination,
                },
                extra={"source_job_ids": job.metadata["source_job_ids"]},
            )
            context.request_scratch_cleanup()
            return result
        except BaseException:
            context.retain_scratch(
                "Analysis failed or publication incomplete; source simulations are unchanged"
            )
            raise


def write_analysis_manifest(output, records, sources, source_job_ids):
    """Publish a bounded GUI view for imported and freshly generated trajectories."""
    manifest = {
        "version": 1,
        "source_job_ids": source_job_ids,
        "series": [s for r in records for s in r["series"]],
        "trajectories": [r["trajectory"] for r in records],
        "images": [image for r in records for image in r["images"]],
        "sampling_semantics": {s.id: s.sampling_semantics for s in sources},
        "sources": [
            {"id": r["id"], "frames": r["frames"], "segments": r["segments"]}
            for r in records
        ],
    }
    atomic_write_json(output / "analysis-manifest.json", manifest)
    if (output / "analysis-manifest.json").stat().st_size > 8 * 1024 * 1024:
        raise ValueError(
            "Analysis preview manifest exceeds 8 MiB; split sources or restart segments into separate analyses"
        )

"""One standalone simulation and filtering job per docked complex."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from uuid import uuid4

from caddforge.core.artifact_sync import publish_closed_tree
from caddforge.core.execution import default_run_directory, persist_config
from caddforge.core.filesystem import atomic_write_json, copy_verified
from caddforge.core.job import Job, JobStatus
from caddforge.core.job_registry import record_job
from caddforge.core.lifecycle import execute_job
from caddforge.core.reporting import current_reporter, reported_workflow
from caddforge.core.result import Result
from caddforge.core.runtime_context import context_from_job
from caddforge.core.workflow import Workflow

from ..plain_md.seed_gen import generate_replica_seeds
from ..trajectory_analysis.analysis import analyze_source
from ..trajectory_analysis.config import FrameTimeSegment, TrajectorySource
from ..trajectory_analysis.workflow import write_analysis_manifest
from .analysis import PoseAnalysisConfig, PoseMeasurements, write_pose_summary
from .config import PoseOptions, PoseStabilityConfig
from .dynamics import simulate


def analyze_replica(config, directory, public, selection, refs, job_id):
    count = config.production_steps // config.report_interval + 1
    source = TrajectorySource(
        id=directory.name,
        source_job_id=job_id,
        topology_path=directory / "topology.json",
        trajectory_path=directory / "traj.xtc",
        state_data_path=directory / "state-data.csv",
        sampling_semantics="unbiased",
        frame_time_segments=[
            FrameTimeSegment(
                first_frame=0,
                stop_frame=count,
                first_time_ps=0,
                interval_ps=config.report_interval * 0.002,
            )
        ],
    )
    options = PoseAnalysisConfig(
        sources=[source],
        ligand_selection=selection,
        **{key: getattr(config, key) for key in PoseOptions.model_fields},
    )

    def observer(*args):
        obj = PoseMeasurements(*args)
        obj.extra_references = {k: refs[k] for k in ("docked", "minimized")}
        obj.windows = {
            t: ([], [])
            for t in sorted(set(config.analysis_times_ns))
            if t < config.simulation_time_ns
        }
        return obj

    record = analyze_source(
        options,
        source,
        directory,
        observer_factory=observer,
        budget=options.preview_max_bytes // config.repeats,
        max_preview_frames=options.preview_max_frames // config.repeats,
        max_plot_points=min(2000, 20000 // (7 * config.repeats)),
    )
    if record["frames"] != count or len(record["poses"]) != 1:
        raise ValueError("Incomplete or discontinuous production trajectory")
    provenance_path = directory / "provenance.json"
    provenance = json.loads(provenance_path.read_text())
    for key in ("topology_path", "trajectory_path", "state_data_path"):
        path = public / getattr(source, key).name
        setattr(source, key, path)
        provenance[key] = str(path)
    provenance["pose_reference"] = (
        "equilibrated" if config.equilibration else "minimized"
    )
    atomic_write_json(provenance_path, provenance)
    return record, source


class PoseStabilityWorkflow(Workflow):
    section = "md"
    tool_name = "pose-stability"

    def __init__(self, config: PoseStabilityConfig):
        self.config = config

    def prepare_job(self):
        identifier = uuid4().hex
        root = Path(
            self.config.run_directory or default_run_directory("runs", identifier)
        ).resolve()
        if (root / "results/pose-stability").exists():
            raise ValueError("Choose a fresh pose-stability run directory")
        root.mkdir(parents=True, exist_ok=True)
        job = Job(
            id=identifier,
            tool_name=self.tool_name,
            run_directory=root,
            metadata={"section": self.section, "job_name": self.config.job_name},
        )
        persist_config(self.config, root)
        job.save_metadata(root / "metadata.json")
        record_job(job, registry_path=self.config.registry_path)
        return job

    def run(self, job, context=None):
        context = context or context_from_job(job)
        if not context.managed_execution:
            return execute_job(
                job, self._run, context, registry_path=self.config.registry_path
            )
        return self._run(job, context)

    @reported_workflow(__name__.rsplit(".", 1)[0])
    def _run(self, job, context=None):
        context = context or context_from_job(job)
        destination = Path(job.run_directory).resolve() / "results/pose-stability"
        context.retain_scratch("Pose stability publication pending")
        config = self.config
        output = destination
        if context.allocated_runtime:
            work = context.scratch_subdir(f"pose-stability-{job.id}")
            output = work / "output"
            staged = {}
            for key in (
                "complex_pdb_path",
                "ligand_path",
                "ligand_atom_map_path",
                "protein_states_path",
                "protein_links_path",
            ):
                path = getattr(config, key)
                if path:
                    staged[key] = work / "inputs" / key / path.name
                    copy_verified(path, staged[key])
            config = config.model_copy(update=staged)
        output.mkdir(parents=True, exist_ok=True)
        records, sources, stages = [], [], {}
        seeds = generate_replica_seeds(config.seed, config.repeats)
        if config.repeats == 1 and config.seed is not None:
            seeds = [config.seed]
        for index, seed in enumerate(seeds, 1):
            name = f"replica_{index}"
            directory = output / name
            directory.mkdir()
            selection, refs, stages[name] = simulate(config, directory, seed)
            record, source = analyze_replica(
                config, directory, destination / name, selection, refs, job.id
            )
            records.append(record)
            sources.append(source)
        write_analysis_manifest(output, records, sources, [])
        atomic_write_json(
            output / "simulation-manifest.json",
            {
                "version": 1,
                "job_id": job.id,
                "sources": [s.model_dump(mode="json") for s in sources],
            },
        )
        metrics, paths = write_pose_summary(
            config,
            records,
            output,
            destination,
            compare_replicas=config.repeats > 1,
            screening={
                "stages": stages,
                "seeds": seeds,
                "production_reference": "equilibrated"
                if config.equilibration
                else "minimized",
                "equilibration_reference": "docked",
                "early_rejection": "observe_only",
            },
        )
        if metrics["decision"] == "keep":
            copy_verified(config.complex_pdb_path, output / "retained-complex.pdb")
            copy_verified(
                output / "replica_1/resolved_ligand.sdf", output / "retained-ligand.sdf"
            )
            paths["retained_complex"] = destination / "retained-complex.pdb"
            paths["retained_ligand"] = destination / "retained-ligand.sdf"
        windows = [
            row for record in records for row in [*record["windows"], *record["poses"]]
        ]
        with (output / "windows.csv").open("w", newline="") as handle:
            writer = csv.DictWriter(
                handle,
                fieldnames=[k for k in windows[0] if k != "hbond_occupancy"],
                extrasaction="ignore",
            )
            writer.writeheader()
            writer.writerows(windows)
        reporter = current_reporter()
        if reporter:
            reporter.stage(
                "publication", summary="Publishing simulation and stability results"
            )
        if not publish_closed_tree(output, destination).complete:
            raise OSError("Pose stability publication incomplete")
        paths.update(
            analysis_dir=destination,
            analysis_manifest=destination / "analysis-manifest.json",
            simulation_manifest=destination / "simulation-manifest.json",
            windows=destination / "windows.csv",
        )
        if config.repeats == 1:
            paths.update(
                trajectory=sources[0].trajectory_path,
                topology=sources[0].topology_path,
                equilibration=destination / "replica_1/equilibration.csv",
            )
        context.request_scratch_cleanup()
        return Result(
            job.id, self.tool_name, JobStatus.COMPLETED, metrics=metrics, paths=paths
        )

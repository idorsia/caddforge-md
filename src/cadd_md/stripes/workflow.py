"""Publish closed STRIPES result sets using the standard MD job lifecycle."""

from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import ClassVar
from uuid import uuid4

from caddforge.core.artifact_sync import publish_closed_tree
from caddforge.core.execution import default_run_directory
from caddforge.core.filesystem import atomic_write_json, copy_verified, file_sha256
from caddforge.core.job import Job, JobStatus
from caddforge.core.job_registry import record_job
from caddforge.core.lifecycle import execute_job
from caddforge.core.reporting import current_reporter, reported_workflow
from caddforge.core.result import Result
from caddforge.core.runtime_context import context_from_job
from caddforge.core.workflow import Workflow

from .config import StripesConfig, StripesSimilarityConfig


def _software_version(name):
    try:
        return version(name)
    except PackageNotFoundError:
        return "unversioned"


class _Workflow(Workflow):
    section = "md"

    def __init__(self, config):
        self.config = config

    def prepare_job(self):
        identifier = uuid4().hex
        root = Path(
            self.config.run_directory or default_run_directory("runs", identifier)
        ).resolve()
        root.mkdir(parents=True, exist_ok=True)
        job = Job(
            id=identifier,
            tool_name=self.tool_name,
            run_directory=root,
            metadata={"section": self.section},
        )
        if self.config.job_name:
            job.metadata["job_name"] = self.config.job_name
        atomic_write_json(root / "config.json", self.config.model_dump(mode="json"))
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

    def _stage(self, work, allocated):
        updates = {}
        inputs = []
        for key in self.input_fields:
            value = getattr(self.config, key)
            if value is None:
                continue
            paths = value if isinstance(value, list) else [value]
            staged = []
            for i, path in enumerate(paths):
                source = path.resolve(strict=True)
                target = source
                if allocated:
                    target = work / "inputs" / key / str(i) / source.name
                    target.parent.mkdir(parents=True, exist_ok=True)
                    copy_verified(source, target)
                inputs.append(
                    {"field": key, "path": str(source), "sha256": file_sha256(target)}
                )
                staged.append(target)
            updates[key] = staged if isinstance(value, list) else staged[0]
        return self.config.model_copy(update=updates), inputs

    @reported_workflow(__name__.rsplit(".", 1)[0])
    def _run(self, job, context):
        root = Path(job.run_directory)
        work = (
            context.scratch_subdir(f"{self.tool_name}-{job.id}")
            if context.allocated_runtime
            else root / f"{self.tool_name}-work-{job.id}"
        )
        context.retain_scratch("STRIPES results have not been verified")
        out = work / "output"
        out.mkdir(parents=True, exist_ok=False)
        dest = root / "results" / self.tool_name
        reporter = current_reporter()
        if reporter:
            reporter.stage("staging", summary="Checking STRIPES input files")
        cfg, inputs = self._stage(work, context.allocated_runtime)
        metrics, details = self.analyze(cfg, out)
        manifest = dict(
            version=1,
            tool=self.tool_name,
            config=self.config.model_dump(mode="json"),
            inputs=inputs,
            software={
                k: _software_version(k)
                for k in (
                    "caddforge-md",
                    "numpy",
                    "scipy",
                    "mdtraj",
                    "rdkit",
                    "pandas",
                    "MDAnalysis",
                )
            },
            outputs={
                name: file_sha256(out / name)
                for name in self.files.values()
                if name != self.files["manifest"]
            },
            **details,
        )
        atomic_write_json(out / self.files["manifest"], manifest)
        if reporter:
            reporter.stage("publication", summary="Verifying STRIPES artifacts")
        if context.allocated_runtime:
            if not publish_closed_tree(out, dest).complete:
                raise OSError("Incomplete STRIPES publication, scratch retained")
        else:
            dest.parent.mkdir(parents=True, exist_ok=True)
            out.rename(dest)
            work.rmdir()
        context.request_scratch_cleanup()
        return Result(
            job.id,
            self.tool_name,
            JobStatus.COMPLETED,
            metrics=metrics,
            paths={k: dest / name for k, name in self.files.items()},
        )


class StripesWorkflow(_Workflow):
    """Extract one ligand's interaction histories."""

    tool_name = "stripes"
    input_fields = (
        "topology_path",
        "trajectory_path",
        "ligand_template_sdf",
        "ligand_atom_map_path",
    )
    files: ClassVar[dict[str, str]] = {
        "frames": "frames.csv",
        "stripes": "stripes.csv",
        "interactions": "interactions.csv.gz",
        "atoms": "atoms.csv",
        "occupancies": "occupancies.csv",
        "persistence": "persistence.csv",
        "residue_map": "residue_map.csv",
        "timeline": "interaction_timeline.png",
        "heatmap": "residue_occupancy.png",
        "manifest": "stripes_manifest.json",
    }

    @staticmethod
    def analyze(cfg: StripesConfig, out):
        from .extraction import extract

        return extract(cfg, out)


class StripesSimilarityWorkflow(_Workflow):
    """Compare atom histories with optionally paired reference controls."""

    tool_name = "stripes-similarity"
    input_fields = ("input_paths", "reference_paths")
    files: ClassVar[dict[str, str]] = {
        "similarities": "similarities.csv",
        "controls": "controls.csv",
        "summary": "summary.json",
        "diagnostics": "diagnostics.csv",
        "distributions": "similarity_distributions.png",
        "manifest": "similarity_manifest.json",
    }

    @staticmethod
    def analyze(cfg: StripesSimilarityConfig, out):
        from .comparison import compare

        return compare(cfg, out)

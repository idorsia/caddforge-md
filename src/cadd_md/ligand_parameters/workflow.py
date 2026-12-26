"""``md/ligand-parameters``: GAFF2/AM1-BCC parameters for one ligand.

The published ``ligand_parameters.json`` is consumed by ``md/minimize``
(``ligand_parameters_path``) for every pose of the same ligand, so the semiempirical
charge calculation runs once per ligand instead of once per pose. Work runs on the
worker scratch directory when one is allocated; outputs are copied back with the
shared trajectory-tool copyback.
"""

from __future__ import annotations

import logging
import traceback
from pathlib import Path
from typing import Any
from uuid import uuid4

from caddforge.core.execution import default_run_directory, persist_config
from caddforge.core.job import Job, JobStatus
from caddforge.core.job_registry import record_job
from caddforge.core.artifact_sync import publish_closed_tree
from caddforge.core.filesystem import copy_verified
from caddforge.core.result import Result
from caddforge.core.runtime_context import RuntimeContext, context_from_job
from caddforge.core.workflow import Workflow

from cadd_md.structure_contract import sha256_file, write_record
from cadd_md.trajectory_common import TrajectoryWorkflowMixin

from .config import LigandParametersConfig
from .core import FILES, FRCMOD_NAME, MANIFEST_NAME, MOL2_NAME, generate_ligand_parameters

logger = logging.getLogger(__name__)
OUTPUT_NAME = "ligand_parameters"


class LigandParametersWorkflow(TrajectoryWorkflowMixin, Workflow):
    """One ligand per job; scatter and orchestration remain in core."""

    section = "md"
    tool_name = "ligand-parameters"

    def __init__(self, config: LigandParametersConfig, **_compat: Any):
        self.config = config

    def prepare_job(self) -> Job:
        """Create a standard job and registry entry."""
        job_id = uuid4().hex
        run_dir = Path(self.config.run_directory or default_run_directory("runs", job_id)).resolve()
        if (run_dir / "results" / OUTPUT_NAME).exists():
            raise ValueError("Ligand-parameter outputs already exist in run_directory; choose a fresh directory")
        run_dir.mkdir(parents=True, exist_ok=True)
        job = Job(
            id=job_id,
            tool_name=self.tool_name,
            run_directory=run_dir,
            metadata={"section": self.section, "job_name": self.config.job_name},
        )
        persist_config(self.config, run_dir)
        job.save_metadata(run_dir / "metadata.json")
        record_job(job, registry_path=self.config.registry_path)
        return job

    def run(self, job: Job, context: RuntimeContext | None = None) -> Result:
        """Parameterize the ligand and publish the manifest, including failure evidence."""
        from cadd_md.ligand_chemistry import load_authoritative_ligand
        from cadd_md.minimize.preparation import CommandRunner

        context = context or context_from_job(job)
        run_dir = context.run_dir.resolve()
        results_dir = run_dir / "results"
        results_dir.mkdir(parents=True, exist_ok=True)
        work_root = self._resolve_work_root(run_dir, context)
        output_dir = results_dir / OUTPUT_NAME
        work_output = output_dir if work_root == run_dir else work_root / OUTPUT_NAME
        work_output.mkdir(parents=True, exist_ok=True)
        if context.allocated_runtime:
            context.retain_scratch("Ligand parameter publication pending")
        metrics: dict[str, float | int | str] = {}
        extra: dict[str, Any] = {}
        status = JobStatus.FAILED
        summary_path = work_output / "commands_summary.json"
        summary: dict[str, Any] = {"schema_version": 1, "commands": []}
        try:
            molecule = load_authoritative_ligand(self.config.ligand_path)
            charge = sum(atom.GetFormalCharge() for atom in molecule.GetAtoms())
            if self.config.ligand_net_charge is not None and self.config.ligand_net_charge != charge:
                raise ValueError("ligand_net_charge contradicts the authoritative ligand chemistry")
            manifest = generate_ligand_parameters(
                molecule,
                work_output,
                residue_name=self.config.lig_resname,
                run=CommandRunner(work_output / "commands", summary, summary_path),
                source={
                    "path": str(self.config.ligand_path),
                    "sha256": sha256_file(self.config.ligand_path),
                },
            )
            metrics = {
                "atom_count": manifest["atom_count"],
                "net_charge": manifest["net_charge"],
                "ligand_graph_sha256": manifest["ligand_graph_sha256"],
            }
            status = JobStatus.COMPLETED
        except Exception as error:
            logger.exception("Ligand parameterization failed for job %s", job.id)
            metrics["error"] = f"{type(error).__name__}: {error}"
            write_record(work_output / "failure.json", {"error": metrics["error"], "traceback": traceback.format_exc()})
        if work_output != output_dir:
            try:
                if output_dir.exists():
                    raise FileExistsError(f"Refusing to overwrite {output_dir}")
                commit = work_root / MANIFEST_NAME
                if status == JobStatus.COMPLETED:
                    (work_output / MANIFEST_NAME).rename(commit)
                if not publish_closed_tree(work_output, output_dir).complete:
                    raise OSError("Incomplete parameter data publication")
                if status == JobStatus.COMPLETED:
                    for key, name in FILES.items():
                        if sha256_file(output_dir / name) != manifest[key]["sha256"]:
                            raise OSError(f"Published checksum mismatch for {name}")
                    copy_verified(commit, output_dir / MANIFEST_NAME)
            except OSError as error:
                logger.exception("Could not publish ligand parameters")
                status = JobStatus.FAILED
                metrics["error"] = f"Parameter publication failed: {error}"
                extra["retained_scratch"] = str(work_root)
                context.retain_scratch(metrics["error"])
                write_record(work_root / "recovery.json", {"destination": str(output_dir), "reason": str(error)})
                output_dir = work_output
        paths: dict[str, Path] = {"output_dir": output_dir}
        if status == JobStatus.COMPLETED:
            for key, name in (("ligand_parameters", MANIFEST_NAME), ("mol2", MOL2_NAME), ("frcmod", FRCMOD_NAME)):
                if (output_dir / name).is_file():
                    paths[key] = output_dir / name
            if "ligand_parameters" not in paths:
                status = JobStatus.FAILED
                metrics["error"] = "Ligand-parameter manifest was not published"
        record_path = results_dir / "result_record.json"
        paths["result_record"] = record_path
        result = Result(job.id, self.tool_name, status, metrics=metrics, paths=paths, extra=extra)
        result.save(record_path)
        if context.allocated_runtime and "retained_scratch" not in extra:
            context.request_scratch_cleanup()
        return result

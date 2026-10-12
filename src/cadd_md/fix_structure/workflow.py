"""Workflow and config for OpenMM-compatible hydrogen repair."""

from __future__ import annotations

import contextlib
import json
import logging
import shutil
from datetime import datetime
from pathlib import Path
from typing import Any, Literal
from uuid import uuid4

from pydantic import Field, model_validator

from caddforge.config import BaseConfig
from caddforge.core.compression import logical_suffix
from caddforge.core.job import Job, JobStatus
from caddforge.core.job_registry import record_job, update_status
from caddforge.core.result import Result
from caddforge.core.runtime_context import (
    RuntimeContext,
    context_from_job,
    invoke_with_optional_context,
)
from caddforge.core.workflow import Workflow

from cadd_md.fix_structure.repair import fix_structure
from cadd_md.trajectory_common import TrajectoryWorkflowMixin, write_json

logger = logging.getLogger(__name__)


class FixStructureConfig(BaseConfig):
    """Validated configuration for OpenMM hydrogen repair workflows."""

    input_pdb: Path = Field(
        description="Input protein or protein-ligand complex in PDB format."
    )
    forcefields: list[str] = Field(
        description="OpenMM force-field XML names/files. At least one force field is required.",
    )
    ph: float = Field(
        default=7.0,
        description="pH used by OpenMM when it must choose unspecified variants.",
    )
    protonation_policy: Literal["preserve", "assign"] = "preserve"
    residue_states: dict[str, str] = Field(
        default_factory=dict,
        description="Explicit Amber states keyed by chain:number[:insertion]; use _ for a blank chain.",
    )
    termini_policy: Literal["charged", "preserve", "cap"] = Field(
        default="charged",
        description="Terminal chemistry: charged free termini, preserve input state, or cap neutral/incomplete termini. Overrides protonation_policy only at terminal groups.",
    )
    cap_neutral_termini: bool = Field(
        default=False,
        description="Deprecated alias: true selects termini_policy=cap; conflicting explicit policies are rejected.",
    )
    strict_all: bool = Field(
        default=False,
        description="Fail if non-protein residues are unmatched by the supplied force fields.",
    )
    membrane_lipid_resnames: list[str] = Field(
        default_factory=lambda: ["POPC", "POPE"],
        description="Residue names to treat as supported membrane lipids during repair and validation.",
    )
    validate_openmm_system: Literal["auto", "always", "never"] = Field(
        default="auto",
        description="Validate OpenMM System creation after repair. 'auto' validates when configured membrane lipids are present.",
    )
    sanitize_mixed_residues: Literal["auto", "always", "never"] = Field(
        default="auto",
        description="Rewrite mixed Maestro-style PDB residue ids before OpenMM parsing.",
    )
    fix_nonstandard_residues: Literal["auto", "always", "never"] = Field(
        default="auto",
        description=(
            "Map common non-standard/modified amino acids to standard parents. "
            "Terminal treatment is independently controlled by termini_policy."
        ),
    )
    preserve_conect: bool = Field(
        default=True,
        description="Copy input CONECT records for ligands/cofactors/other untouched residues into the output PDB.",
    )
    quiet: bool = Field(
        default=False,
        description="Suppress progress/warning messages from the repair routine.",
    )
    output_dir_name: str = Field(
        default="output", description="Directory under results/ for repaired outputs."
    )
    output_filename: str | None = Field(
        default=None,
        description="Output PDB filename. If omitted, use <input_stem>_fixed.pdb.",
    )

    @model_validator(mode="before")
    @classmethod
    def _coerce_lists(cls, data: Any) -> Any:
        if not isinstance(data, dict):
            return data
        data = dict(data)
        forcefields = data.get("forcefields")
        if isinstance(forcefields, (str, Path)):
            data["forcefields"] = [str(forcefields)]
        lipid_resnames = data.get("membrane_lipid_resnames")
        if lipid_resnames is None:
            data["membrane_lipid_resnames"] = ["POPC", "POPE"]
        elif isinstance(lipid_resnames, (str, Path)):
            data["membrane_lipid_resnames"] = [str(lipid_resnames)]
        return data

    @model_validator(mode="after")
    def _validate_inputs(self) -> "FixStructureConfig":
        if self.cap_neutral_termini:
            if (
                "termini_policy" in self.model_fields_set
                and self.termini_policy != "cap"
            ):
                raise ValueError(
                    "cap_neutral_termini=true conflicts with termini_policy"
                )
            self.termini_policy = "cap"
        if not self.input_pdb.exists():
            raise ValueError(f"input_pdb not found: {self.input_pdb}")
        if logical_suffix(self.input_pdb) != ".pdb":
            raise ValueError("input_pdb must be a .pdb file.")
        if not self.forcefields:
            raise ValueError(
                "forcefields must contain at least one OpenMM force-field XML name/file."
            )
        # Jobs change cwd to their work directory. Resolve user XML files at
        # submission while leaving OpenMM's bundled force-field names intact.
        self.forcefields = [
            (
                str(Path(forcefield).expanduser().resolve())
                if Path(forcefield).expanduser().is_file()
                else str(forcefield)
            )
            for forcefield in self.forcefields
            if str(forcefield).strip()
        ]
        if not self.forcefields:
            raise ValueError(
                "forcefields must contain at least one non-empty OpenMM force-field XML name/file."
            )
        self.membrane_lipid_resnames = [
            str(resname).strip().upper()
            for resname in self.membrane_lipid_resnames
            if str(resname).strip()
        ]
        if not self.membrane_lipid_resnames:
            raise ValueError(
                "membrane_lipid_resnames must contain at least one non-empty residue name."
            )
        if not self.output_dir_name.strip():
            raise ValueError("output_dir_name must not be empty.")
        if Path(self.output_dir_name).name != self.output_dir_name:
            raise ValueError("output_dir_name must be a directory name, not a path.")
        if self.output_filename is not None:
            if not self.output_filename.strip():
                raise ValueError("output_filename must not be empty when provided.")
            if Path(self.output_filename).name != self.output_filename:
                raise ValueError("output_filename must be a filename, not a path.")
            if Path(self.output_filename).suffix.lower() != ".pdb":
                raise ValueError("output_filename must end with .pdb.")
        self.input_pdb = self.input_pdb.resolve()
        return self

    @classmethod
    def example_dict(cls) -> dict[str, Any]:
        example = super().example_dict()
        example.update(
            {
                "backend": "local",
                "input_pdb": "complex.pdb",
                "forcefields": ["amber14-all.xml", "amber14/tip3p.xml"],
                "ph": 7.0,
                "protonation_policy": "preserve",
                "residue_states": {},
                "termini_policy": "charged",
                "cap_neutral_termini": False,
                "strict_all": False,
                "membrane_lipid_resnames": ["POPC", "POPE"],
                "validate_openmm_system": "auto",
                "sanitize_mixed_residues": "auto",
                "fix_nonstandard_residues": "auto",
                "preserve_conect": True,
                "quiet": False,
                "output_dir_name": "output",
                "output_filename": None,
            }
        )
        return example


class FixStructureWorkflow(TrajectoryWorkflowMixin, Workflow):
    """Workflow orchestration for OpenMM-compatible hydrogen repair."""

    tool_name = "fix-structure"
    section = "md"

    def __init__(self, config: FixStructureConfig, **_compat):
        self.config = config

    def prepare_job(self) -> Job:
        job_id = uuid4().hex
        run_dir = self._default_run_directory(job_id)
        run_dir.mkdir(parents=True, exist_ok=True)
        job = Job(
            id=job_id,
            tool_name=self.tool_name,
            run_directory=run_dir,
            metadata={"section": self.section},
        )
        if self.config.job_name:
            job.metadata["job_name"] = self.config.job_name
        self._write_config(run_dir)
        job.save_metadata(run_dir / "metadata.json")
        record_job(job, registry_path=self.config.registry_path)
        return job

    def run(self, job: Job, context: RuntimeContext | None = None) -> Result:
        run_dir = (job.run_directory or self._default_run_directory(job.id)).resolve()
        context = context or context_from_job(job)
        run_dir.mkdir(parents=True, exist_ok=True)
        results_dir = run_dir / "results"
        results_dir.mkdir(parents=True, exist_ok=True)
        work_root = invoke_with_optional_context(
            self._resolve_work_root, run_dir, context=context
        )
        work_root.mkdir(parents=True, exist_ok=True)
        output_work_dir, output_dir = self._resolve_output_dirs(
            work_root, run_dir, results_dir
        )
        output_work_dir.mkdir(parents=True, exist_ok=True)
        stdout_path = run_dir / "stdout.log"
        stderr_path = run_dir / "stderr.log"

        started_at = datetime.now().astimezone()
        job.started_at = started_at
        update_status(
            job.id,
            JobStatus.RUNNING,
            started_at=started_at,
            registry_path=self.config.registry_path,
        )

        try:
            if work_root != run_dir:
                self._append_stdout_message(
                    stdout_path,
                    f"[fix-structure] Using scratch work root: {work_root}",
                )
            output_pdb = output_work_dir / self._output_filename()
            with self._temporary_cwd(work_root):
                repair_metadata = self._execute_repair(
                    output_pdb, stdout_path, stderr_path, work_root
                )

            if output_work_dir != output_dir:
                if output_dir.exists():
                    shutil.rmtree(output_dir, ignore_errors=True)
                self._copytree_with_metadata_fallback(output_work_dir, output_dir)

            final_output_pdb = output_dir / self._output_filename()
            summary = self._build_summary(job.id, final_output_pdb, repair_metadata)
            results_json = results_dir / "results.json"
            write_json(results_json, summary)
            result_obj = Result(
                job_id=job.id,
                tool_name=self.tool_name,
                status=JobStatus.COMPLETED,
                metrics={"repaired_structure_count": 1},
                paths={
                    "results_json": results_json,
                    "output_dir": output_dir,
                    "output_pdb": final_output_pdb,
                    "stdout_log": stdout_path,
                    "stderr_log": stderr_path,
                },
                extra={
                    "forcefields": self.config.forcefields,
                    "membrane_lipid_resnames": self.config.membrane_lipid_resnames,
                    "validate_openmm_system": self.config.validate_openmm_system,
                    "sanitize_mixed_residues": self.config.sanitize_mixed_residues,
                    "fix_nonstandard_residues": self.config.fix_nonstandard_residues,
                    "repair_metadata": repair_metadata,
                },
            )
        except (Exception, SystemExit) as exc:
            logger.exception(
                "Fix Structure workflow failed for job %s", job.id
            )
            partial_output_copied = self._copy_partial_output(
                output_work_dir, output_dir
            )
            results_json = results_dir / "results.json"
            write_json(
                results_json,
                {
                    "job_id": job.id,
                    "tool_name": self.tool_name,
                    "status": JobStatus.FAILED.value,
                    "error": str(exc),
                    "partial_output_copied": partial_output_copied,
                },
            )
            failed_paths = {
                "results_json": results_json,
                "stdout_log": stdout_path,
                "stderr_log": stderr_path,
            }
            if partial_output_copied:
                failed_paths["output_dir"] = output_dir
            result_obj = Result(
                job_id=job.id,
                tool_name=self.tool_name,
                status=JobStatus.FAILED,
                metrics={"error": str(exc)},
                paths=failed_paths,
                extra={},
            )
        finally:
            # Retain small chemistry diagnostics even if the bulk output copy failed.
            diagnostics_dir = results_dir / "chemistry_diagnostics"
            for key in (
                "protein_states",
                "protein_links",
                "normalization",
                "atom_aliases",
            ):
                diagnostic = output_work_dir / Path(
                    self._output_filename()
                ).with_suffix(f".{key}.json")
                if diagnostic.is_file():
                    diagnostics_dir.mkdir(parents=True, exist_ok=True)
                    target = diagnostics_dir / diagnostic.name
                    try:
                        target.write_bytes(diagnostic.read_bytes())
                        result_obj.paths[key] = target
                    except OSError:
                        logger.exception(
                            "Cannot preserve chemistry diagnostic %s", diagnostic
                        )
                        # Keep scratch available when the durable diagnostic write fails.
                        result_obj.paths["retained_work_root"] = work_root
            retain_scratch = "retained_work_root" in result_obj.paths
            if work_root != run_dir and work_root.exists() and not retain_scratch:
                shutil.rmtree(work_root, ignore_errors=True)

        result_obj.save(results_dir / "result_record.json")
        job.status = result_obj.status
        job.finished_at = datetime.now().astimezone()
        job.save_metadata(run_dir / "metadata.json")
        update_status(
            job.id,
            result_obj.status,
            finished_at=job.finished_at,
            registry_path=self.config.registry_path,
        )
        return result_obj

    def _execute_repair(
        self,
        output_pdb: Path,
        stdout_path: Path,
        stderr_path: Path,
        temporary_dir: Path,
    ) -> dict[str, Any]:
        output_pdb.parent.mkdir(parents=True, exist_ok=True)
        with stdout_path.open("a", encoding="utf-8") as stdout_handle:
            with stderr_path.open("a", encoding="utf-8") as stderr_handle:
                with (
                    contextlib.redirect_stdout(stdout_handle),
                    contextlib.redirect_stderr(stderr_handle),
                ):
                    metadata = fix_structure(
                        input_pdb=self.config.input_pdb,
                        output_pdb=output_pdb,
                        forcefields=self.config.forcefields,
                        ph=self.config.ph,
                        protonation_policy=self.config.protonation_policy,
                        residue_states=self.config.residue_states,
                        termini_policy=self.config.termini_policy,
                        cap_neutral_termini=self.config.cap_neutral_termini,
                        strict_all=self.config.strict_all,
                        preserve_conect=self.config.preserve_conect,
                        quiet=self.config.quiet,
                        temporary_dir=temporary_dir,
                        membrane_lipid_resnames=self.config.membrane_lipid_resnames,
                        validate_openmm_system=self.config.validate_openmm_system,
                        sanitize_mixed_residues=self.config.sanitize_mixed_residues,
                        fix_nonstandard_residues=self.config.fix_nonstandard_residues,
                    )
        return metadata or {}

    def _output_filename(self) -> str:
        if self.config.output_filename:
            return self.config.output_filename
        return f"{self.config.input_pdb.stem}_fixed.pdb"

    def _build_summary(
        self,
        job_id: str,
        output_pdb: Path,
        repair_metadata: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        return {
            "job_id": job_id,
            "tool_name": self.tool_name,
            "status": JobStatus.COMPLETED.value,
            "input_pdb": str(self.config.input_pdb),
            "output_pdb": str(output_pdb),
            "forcefields": self.config.forcefields,
            "ph": self.config.ph,
            "protonation_policy": self.config.protonation_policy,
            "residue_states": self.config.residue_states,
            "termini_policy": self.config.termini_policy,
            "cap_neutral_termini": self.config.cap_neutral_termini,
            "strict_all": self.config.strict_all,
            "membrane_lipid_resnames": self.config.membrane_lipid_resnames,
            "validate_openmm_system": self.config.validate_openmm_system,
            "sanitize_mixed_residues": self.config.sanitize_mixed_residues,
            "fix_nonstandard_residues": self.config.fix_nonstandard_residues,
            "preserve_conect": self.config.preserve_conect,
            "repair_metadata": repair_metadata or {},
        }

    def _write_config(self, run_dir: Path) -> None:
        (run_dir / "config.json").write_text(
            json.dumps(self.config.model_dump(), indent=2, default=str),
            encoding="utf-8",
        )

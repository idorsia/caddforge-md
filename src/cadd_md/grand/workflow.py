"""Workflow and config for the grand GCMC water-sampling + selection tool.

This module hosts ``GrandConfig`` (the validated configuration model) and
``GrandWorkflow`` (the workflow that orchestrates the GCMC water-sampling stage
followed by representative-structure selection under a single job).

NOTE: The definitions below are minimal scaffolding placeholders created by the
package-skeleton task so that the package imports cleanly. Later tasks populate
``GrandConfig`` with its validated fields (task 5.x) and ``GrandWorkflow`` with
its two-stage orchestration logic (task 10.x). They intentionally carry no real
behavior yet.
"""

from __future__ import annotations

import inspect
import logging
import shutil
from datetime import datetime
from pathlib import Path
from typing import Any
from uuid import uuid4

from pydantic import Field, model_validator

from caddforge.core.reporting import reported_workflow, report_stage
from caddforge.config import BaseConfig
from caddforge.core.compression import logical_suffix
from caddforge.core.job import Job, JobStatus
from caddforge.core.job_registry import record_job, update_status
from caddforge.core.log_sync import LogSync
from caddforge.core.result import Result
from caddforge.core.runtime_context import (
    RuntimeContext,
    context_from_job,
    invoke_with_optional_context,
)
from caddforge.core.workflow import Workflow

from cadd_md.structure_contract import sha256_file
from cadd_md.trajectory_common import TrajectoryWorkflowMixin, write_json

from .gcmc_stage import GcmcSamplingError, GcmcStageResult, run_gcmc_stage
from .selection_stage import SelectionStageResult, run_selection_stage


logger = logging.getLogger(__name__)

# Fields whose values must be plain filenames (no path separators).
_OUTPUT_FILENAME_FIELDS = (
    "trajectory_filename",
    "ghost_water_filename",
    "checkpoint_filename",
    "hydrated_complex_filename",
    "gcmc_summary_filename",
    "representative_complex_filename",
    "representative_pocket_complex_filename",
    "representative_protein_filename",
    "representative_ligand_filename",
    "selection_summary_filename",
)


class GrandConfig(BaseConfig):
    """Validated configuration for the grand GCMC + representative-selection tool.

    ``GrandConfig`` extends :class:`~caddforge.config.BaseConfig` so the shared
    ``backend``, ``run_directory``, ``registry_path``, ``job_name`` and Slurm
    environment fields are inherited rather than redefined. It declares the input
    structures, the GCMC water-sampling parameters, the representative-selection
    parameters, the log-sync interval, and the output directory / filename fields
    for both stages.

    Field-level range and existence validation, ligand-selection derivation, and
    input-path normalization are added by the ``_validate_inputs`` model validator
    in a later task; this definition only declares the fields, their types, and
    their documented defaults.

    Attributes:
        complex_pdb_path: Path to the input protein-ligand complex PDB file.
        ligand_template_sdf: Path to a chemistry template SDF; coordinates are ignored.
            The bound ligand coordinates come from complex_pdb_path.
        ligand_resname: Residue name identifying the ligand in the input complex.
        sphere_radius_angstrom: Radius (angstrom) of the ligand-centred GCMC
            sampling region.
        n_ghost_waters: Number of ghost waters added for GCMC insertion/deletion.
        nonbonded_cutoff_nm: Nonbonded interaction cutoff in nanometres.
        temperature_kelvin: Simulation temperature in kelvin.
        initialization_passes: Number of GCMC equilibration passes before
            production sampling.
        max_production_passes: Maximum number of GCMC production passes.
        ph: Recorded pH metadata; incoming protein states are preserved.
        padding_nm: Solvent box padding in nanometres.
        ionic_strength_molar: Ionic strength (molar) used when solvating.
        ligand_selection: Atom selection identifying the ligand for selection
            output. Derived from ``ligand_resname`` (``"resname <ligand_resname>"``)
            during validation when left unset.
        align_selection: Optional atom selection used to align frames; blank values
            are normalized to ``None`` during validation.
        frame_analysis_interval: Analyse every Nth trajectory frame during
            representative selection.
        log_sync_interval_seconds: Interval (seconds) between periodic log-sync
            copies from scratch to the job directory.
        output_dir_name: Directory under ``results/`` that holds stage outputs.
        trajectory_filename: Filename of the produced GCMC trajectory.
        ghost_water_filename: Filename of the per-frame ghost-water state file.
        checkpoint_filename: Filename of the final-state GCMC checkpoint.
        hydrated_complex_filename: Filename of the hydrated-complex structure.
        gcmc_summary_filename: Filename of the GCMC stage summary JSON.
        representative_complex_filename: Filename of the representative complex PDB.
        representative_protein_filename: Filename of the representative protein PDB.
        representative_ligand_filename: Filename of the representative ligand SDF.
        selection_summary_filename: Filename of the selection stage summary JSON.
    """

    # --- Inputs (required) ---
    complex_pdb_path: Path = Field(description="Path to the input protein-ligand complex PDB file.")
    ligand_atom_map_path: Path | None = Field(default=None, description="Optional checksum-bound JSON mapping of complex ligand atom serials to original template atom indices.")
    protein_states_path: Path | None = None
    protein_links_path: Path | None = None
    residue_states: dict[str, str] = Field(default_factory=dict)
    ligand_template_sdf: Path = Field(
        description="One 2D or 3D ligand chemistry template SDF. Coordinates are ignored; the complex supplies the bound pose."
    )
    ligand_resname: str = Field(description="Residue name identifying the ligand in the input complex.")

    # --- GCMC water-sampling parameters ---
    sphere_radius_angstrom: float = Field(
        default=10.0, description="Radius (angstrom) of the ligand-centred GCMC sampling region."
    )
    n_ghost_waters: int = Field(default=150, description="Number of ghost waters added for GCMC insertion/deletion.")
    nonbonded_cutoff_nm: float = Field(default=0.9, description="Nonbonded interaction cutoff in nanometres.")
    temperature_kelvin: float = Field(default=300.0, description="Simulation temperature in kelvin.")
    initialization_passes: int = Field(
        default=7500, description="Number of GCMC equilibration passes before production sampling."
    )
    max_production_passes: int = Field(default=100000, description="Maximum number of GCMC production passes.")
    ph: float = Field(default=7.4, description="Recorded pH metadata; incoming protein states are preserved.")
    padding_nm: float = Field(default=1.2, description="Solvent box padding in nanometres.")
    ionic_strength_molar: float = Field(default=0.15, description="Ionic strength (molar) used when solvating.")

    # --- Representative-selection parameters ---
    ligand_selection: str | None = Field(
        default=None,
        description="Atom selection for the ligand. Derived from ligand_resname ('resname <ligand_resname>') when unset.",
    )
    align_selection: str | None = Field(
        default=None, description="Optional atom selection used to align frames; blank is normalized to None."
    )
    frame_analysis_interval: int = Field(
        default=1, description="Analyse every Nth trajectory frame during representative selection."
    )

    # --- Log syncing ---
    log_sync_interval_seconds: int = Field(
        default=30, description="Interval (seconds) between periodic log-sync copies from scratch to the job directory."
    )

    # --- Output directory and filenames ---
    output_dir_name: str = Field(default="output", description="Directory under results/ that holds stage outputs.")
    trajectory_filename: str = Field(default="gcmc_trajectory.dcd", description="Filename of the produced GCMC trajectory.")
    ghost_water_filename: str = Field(
        default="ghost_water_state.txt", description="Filename of the per-frame ghost-water state file."
    )
    checkpoint_filename: str = Field(
        default="gcmc_checkpoint.chk", description="Filename of the final-state GCMC checkpoint."
    )
    hydrated_complex_filename: str = Field(
        default="hydrated_complex.pdb", description="Filename of the hydrated-complex structure."
    )
    gcmc_summary_filename: str = Field(default="gcmc_summary.json", description="Filename of the GCMC stage summary JSON.")
    representative_complex_filename: str = Field(
        default="representative_complex.pdb", description="Filename of the representative complex PDB."
    )
    representative_pocket_complex_filename: str = Field(
        default="representative_pocket_complex.pdb", description="Protein, ligand, and active waters inside the sampled pocket sphere."
    )
    representative_protein_filename: str = Field(
        default="representative_protein.pdb", description="Filename of the representative protein PDB."
    )
    representative_ligand_filename: str = Field(
        default="representative_ligand.sdf", description="Filename of the representative ligand SDF."
    )
    selection_summary_filename: str = Field(
        default="selection_summary.json", description="Filename of the selection stage summary JSON."
    )

    @model_validator(mode="after")
    def _validate_inputs(self) -> "GrandConfig":
        """Validate paths, ranges, names, and normalize derived/optional fields.

        Performs existence and suffix checks on the input files, validates the
        ligand residue name format, enforces the numeric ranges of the GCMC and
        selection parameters, validates the log-sync interval and backend, rejects
        path separators in the output directory and filename fields, derives the
        ligand selection when unset, normalizes a blank alignment selection to
        ``None``, and resolves the input paths to absolute paths.

        Returns:
            GrandConfig: The validated configuration instance.

        Raises:
            ValueError: If any field violates its documented constraint. The
                message names the offending field (and, for existence checks, the
                offending path).
        """
        # --- Input existence checks (Requirement 2.3) ---
        if not self.complex_pdb_path.exists():
            raise ValueError(f"complex_pdb_path not found: {self.complex_pdb_path}")
        if not self.ligand_template_sdf.exists():
            raise ValueError(f"ligand_template_sdf not found: {self.ligand_template_sdf}")
        if (self.protein_states_path is None) != (self.protein_links_path is None):
            raise ValueError("protein_states_path and protein_links_path must be supplied together")
        if self.protein_states_path is not None and self.residue_states:
            raise ValueError("Use protein chemistry records or residue_states, not both")
        for field in ("protein_states_path", "protein_links_path", "ligand_atom_map_path"):
            path = getattr(self, field)
            if path is not None:
                if not path.is_file():
                    raise ValueError(f"{field} not found: {path}")
                setattr(self, field, path.resolve())

        if self.ligand_atom_map_path is not None:
            from cadd_md.ligand_binding import validate_map_inputs

            if self.complex_pdb_path is None:
                raise ValueError("Explicit ligand atom maps require a supplied complex")
            validate_map_inputs(self.ligand_atom_map_path, self.complex_pdb_path, self.ligand_template_sdf)

        # --- Suffix checks (Requirements 2.4, 2.5) ---
        if logical_suffix(self.complex_pdb_path) != ".pdb":
            raise ValueError("complex_pdb_path must be a PDB file (expected a '.pdb' suffix).")
        if logical_suffix(self.ligand_template_sdf) not in {".sdf", ".sd"}:
            raise ValueError("ligand_template_sdf must be an SDF file (expected a '.sdf' or '.sd' suffix).")

        # --- Ligand residue name format (Requirement 2.2) ---
        resname = self.ligand_resname
        if not (1 <= len(resname) <= 4):
            raise ValueError("ligand_resname must be 1 to 4 characters long.")
        if any(ch.isspace() for ch in resname):
            raise ValueError("ligand_resname must not contain whitespace.")
        if "/" in resname or "\\" in resname:
            raise ValueError("ligand_resname must not contain a path separator ('/' or '\\').")

        # --- Numeric-range checks (Requirements 2.7, 2.8) ---
        for field_name in ("sphere_radius_angstrom", "nonbonded_cutoff_nm", "temperature_kelvin", "padding_nm"):
            if getattr(self, field_name) <= 0:
                raise ValueError(f"{field_name} must be greater than 0.")
        if self.ionic_strength_molar < 0:
            raise ValueError("ionic_strength_molar must be greater than or equal to 0.")
        for field_name in (
            "n_ghost_waters",
            "initialization_passes",
            "max_production_passes",
            "frame_analysis_interval",
        ):
            if getattr(self, field_name) < 1:
                raise ValueError(f"{field_name} must be greater than or equal to 1.")

        # --- Log-sync interval range (Requirement 8.3) ---
        if not (1 <= self.log_sync_interval_seconds <= 3600):
            raise ValueError(
                "log_sync_interval_seconds must be within the range 1 to 3600 seconds inclusive."
            )

        # --- Backend value (Requirement 2.11) ---
        if self.backend not in {"local", "slurm"}:
            raise ValueError("backend must be one of the accepted values: 'local' or 'slurm'.")

        # --- Output directory and filename separators (Requirement 2.12) ---
        self._validate_output_names()

        # --- Derive ligand selection when unset/blank (Requirement 2.8) ---
        if self.ligand_selection is None or not self.ligand_selection.strip():
            self.ligand_selection = f"resname {resname}"
        else:
            self.ligand_selection = self.ligand_selection.strip()

        # --- Normalize optional alignment selection ---
        if self.align_selection is not None:
            self.align_selection = self.align_selection.strip() or None

        # --- Normalize input paths to absolute paths (Requirement 2.9) ---
        self.complex_pdb_path = self.complex_pdb_path.resolve()
        self.ligand_template_sdf = self.ligand_template_sdf.resolve()
        return self

    def _validate_output_names(self) -> None:
        """Reject empty or path-containing output directory/filename fields.

        Mirrors ``ClusterRepresentativeConfig._validate_output_names`` (``Path(value).name
        != value``) but additionally rejects a backslash separator so the check holds
        on POSIX platforms where ``\\`` is not treated as a path separator.

        Raises:
            ValueError: If ``output_dir_name`` or any output-filename field is empty
                or contains a ``/`` or ``\\`` path separator.
        """
        if not self.output_dir_name.strip():
            raise ValueError("output_dir_name must not be empty.")
        if "/" in self.output_dir_name or "\\" in self.output_dir_name:
            raise ValueError("output_dir_name must not contain a path separator ('/' or '\\').")
        for field_name in _OUTPUT_FILENAME_FIELDS:
            value = getattr(self, field_name)
            if not value.strip():
                raise ValueError(f"{field_name} must not be empty.")
            if "/" in value or "\\" in value or Path(value).name != value:
                raise ValueError(f"{field_name} must be a filename, not a path.")

    @classmethod
    def example_dict(cls) -> dict[str, Any]:
        """Return an example configuration containing every configurable field.

        Overrides :meth:`BaseConfig.example_dict` so that the example produced by
        ``caddforge show-config md grand`` carries a concrete value for every
        configurable field (including the required inputs, which the base
        implementation would otherwise render as ``"<REQUIRED>"``). The example
        uses placeholder input paths, mirroring the convention of the other tools
        (for example ``ClusterRepresentativeConfig``); when those placeholder input
        files exist, the produced mapping re-loads as a valid ``GrandConfig``
        without raising a validation error (Requirement 1.5).

        Returns:
            dict[str, Any]: Example config mapping with an entry per configurable
            field.
        """
        example = super().example_dict()
        example.update(
            {
                "backend": "local",
                # --- Inputs (placeholder paths; must exist to re-load) ---
                "complex_pdb_path": "complex.pdb",
                "ligand_template_sdf": "ligand_template.sdf",
                "ligand_atom_map_path": None,
                "ligand_resname": "LIG",
                # --- GCMC water-sampling parameters ---
                "sphere_radius_angstrom": 10.0,
                "n_ghost_waters": 150,
                "nonbonded_cutoff_nm": 0.9,
                "temperature_kelvin": 300.0,
                "initialization_passes": 7500,
                "max_production_passes": 100000,
                "ph": 7.4,
                "padding_nm": 1.2,
                "ionic_strength_molar": 0.15,
                # --- Representative-selection parameters ---
                "ligand_selection": None,
                "align_selection": None,
                "frame_analysis_interval": 1,
                # --- Log syncing ---
                "log_sync_interval_seconds": 30,
                # --- Output directory and filenames ---
                "output_dir_name": "output",
                "trajectory_filename": "gcmc_trajectory.dcd",
                "ghost_water_filename": "ghost_water_state.txt",
                "checkpoint_filename": "gcmc_checkpoint.chk",
                "hydrated_complex_filename": "hydrated_complex.pdb",
                "gcmc_summary_filename": "gcmc_summary.json",
                "representative_complex_filename": "representative_complex.pdb",
                "representative_pocket_complex_filename": "representative_pocket_complex.pdb",
                "representative_protein_filename": "representative_protein.pdb",
                "representative_ligand_filename": "representative_ligand.sdf",
                "selection_summary_filename": "selection_summary.json",
            }
        )
        return example


class GrandWorkflow(TrajectoryWorkflowMixin, Workflow):
    """Orchestrates GCMC water sampling then representative selection under one Job.

    ``GrandWorkflow`` conforms to the core :class:`~caddforge.core.workflow.Workflow`
    interface and reuses :class:`~cadd_md.trajectory_common.TrajectoryWorkflowMixin`
    for run-directory / scratch / output-directory resolution, mirroring the
    established ``ClusterRepresentativeWorkflow``.

    Only :meth:`__init__` and :meth:`prepare_job` carry real behavior at this point.
    The two-stage :meth:`run` orchestration (GCMC sampling followed by representative
    selection) is implemented by a later task.
    """

    tool_name = "grand"
    section = "md"

    def __init__(self, config: GrandConfig, **_compat):
        """Store the validated configuration for later job preparation and execution.

        Args:
            config: The validated :class:`GrandConfig` describing what to run.
            **_compat: Ignored keyword arguments accepted for forward/backward
                compatibility with the shared workflow-construction call sites.
        """
        self.config = config

    def prepare_job(self) -> Job:
        """Create the standard Job_Directory and register the job before any stage runs.

        Mirrors ``ClusterRepresentativeWorkflow.prepare_job``: it derives the run
        directory through the mixin, creates ``runs/<date>/<job-id>/``, writes
        ``config.json`` and ``metadata.json``, and records the job in the registry
        before either stage begins (Requirement 11.1).

        If creation of the Job_Directory or any of its required files fails, the
        error propagates so the workflow aborts before running either stage,
        leaving no partial stage output; the raised error names the offending
        directory or file (Requirement 11.2).

        Returns:
            Job: The prepared, registered job describing this run.
        """
        logger.info("Preparing %s job", self.tool_name)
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

    @reported_workflow(__name__)
    def run(self, job: Job, context: RuntimeContext | None = None) -> Result:
        """Execute the two-stage GCMC + selection workflow under a single Job.

        This method is the run *skeleton* mirroring ``ClusterRepresentativeWorkflow.run``:
        it resolves the run/results directories and the (possibly node-local scratch)
        work root through :class:`~cadd_md.trajectory_common.TrajectoryWorkflowMixin`,
        resolves the paired ``(output_work_dir, output_dir)``, marks the job RUNNING in
        both the registry and its metadata, and guarantees scratch cleanup in a
        ``finally`` block. Whether the run executes in node-local scratch and where that
        scratch lives is discovered solely through the :class:`RuntimeContext`
        ``allocated_runtime`` flag and ``scratch_subdir(...)`` consumed by
        ``_resolve_work_root`` — never by reading ``SLURM_*`` variables here
        (Requirements 6.5, 7.1, 7.2, 7.8, 10.2).

        The two-stage body (LogSync-wrapped GCMC then selection) is implemented here
        (grand task 10.3): both stages run inside a :class:`~caddforge.core.log_sync.LogSync`
        context that copies the scratch stdout/stderr logs to the job directory on the
        configured interval, and the representative-selection stage runs only after the
        GCMC stage yields a readable trajectory with at least one frame (Requirement 5.1,
        8.1, 11.3, 11.4, 11.5). The success-path copy-back completeness check and the
        standardized Result building (success and failure paths) are implemented by later
        tasks (grand tasks 10.4, 10.5); the surrounding resolution / RUNNING-mark /
        scratch-cleanup skeleton established here is real so those tasks can fill in the tail.

        Args:
            job: The prepared, registered job describing this run.
            context: Optional runtime context. When omitted it is derived from the job
                via :func:`context_from_job`, so allocated-runtime detection and scratch
                location come only through the context abstraction.

        Returns:
            Result: The standardized result of the run (built by later tasks).
        """
        run_dir = (job.run_directory or self._default_run_directory(job.id)).resolve()
        context = context or context_from_job(job)
        run_dir.mkdir(parents=True, exist_ok=True)
        results_dir = run_dir / "results"
        results_dir.mkdir(parents=True, exist_ok=True)
        work_root = invoke_with_optional_context(self._resolve_work_root, run_dir, context=context)
        work_root.mkdir(parents=True, exist_ok=True)
        output_work_dir, output_dir = self._resolve_output_dirs(work_root, run_dir, results_dir)
        output_work_dir.mkdir(parents=True, exist_ok=True)
        stdout_path = run_dir / "stdout.log"
        stderr_path = run_dir / "stderr.log"
        # Guarantee the job-directory log files exist even when a stage writes no
        # output to them and no backend redirection is in effect, so the standard
        # job layout always contains stdout.log and stderr.log (Requirement 11.3).
        # Stage logs are written under the (possibly node-local scratch) work root
        # and periodically copied back to the job directory by ``LogSync``. When the
        # run executes in place (work_root == run_dir) these coincide with the
        # job-directory logs and ``LogSync`` becomes a no-op (Requirement 8.1).
        scratch_stdout_path = work_root / "stdout.log"
        scratch_stderr_path = work_root / "stderr.log"
        scratch_progress_path = work_root / "progress.json"
        progress_path = results_dir / "progress.json"
        scratch_stdout_path.touch(exist_ok=True)
        scratch_stderr_path.touch(exist_ok=True)

        started_at = datetime.now().astimezone()
        job.started_at = started_at
        update_status(job.id, JobStatus.RUNNING, started_at=started_at, registry_path=self.config.registry_path)

        preserve_work_root = False
        try:
            if work_root != run_dir:
                self._append_stdout_message(
                    scratch_stdout_path,
                    f"[grand] Using scratch work root: {work_root}",
                )

            # Run both stages under a resilient periodic log-sync context. The
            # sources are the scratch stdout/stderr the stages write to; the
            # destinations are the persistent job-directory logs. When
            # work_root == run_dir the paired paths are identical and ``LogSync``
            # is a no-op (Requirement 8.1).
            with LogSync(
                sources=[scratch_stdout_path, scratch_stderr_path],
                destinations=[stdout_path, stderr_path],
                interval_seconds=self.config.log_sync_interval_seconds,
            ), LogSync(
                sources=[scratch_progress_path],
                destinations=[progress_path],
                interval_seconds=self.config.log_sync_interval_seconds,
                atomic=True,
            ):
                # --- Stage 1: GCMC water sampling (Requirement 5.1, 11.3, 11.4) ---
                logger.info("Starting GCMC water-sampling stage for job %s.", job.id)
                report_stage("sample_water", summary="Sample water")
                if "progress_path" in inspect.signature(run_gcmc_stage).parameters:
                    gcmc_result = run_gcmc_stage(
                        self.config,
                        output_work_dir,
                        scratch_stdout_path,
                        progress_path=scratch_progress_path,
                    )
                else:  # compatibility with lightweight workflow test doubles
                    gcmc_result = run_gcmc_stage(
                        self.config,
                        output_work_dir,
                        scratch_stdout_path,
                    )
                logger.info(
                    "GCMC water-sampling stage completed for job %s: %d trajectory frame(s).",
                    job.id,
                    gcmc_result.n_frames,
                )

                # The selection stage is only entered after GCMC yields a
                # readable trajectory with at least one frame (Requirement 5.1).
                # A no-frame trajectory is a FAILED-run condition; raise a clear
                # error carrying the reason. Task 10.5 wraps this body in an
                # except block that maps the failure to a standardized FAILED
                # Result with partial copy-back.
                if gcmc_result.n_frames < 1:
                    raise GcmcSamplingError(
                        "GCMC water-sampling stage did not yield a readable trajectory "
                        f"with at least one frame (n_frames={gcmc_result.n_frames}); "
                        "the representative-selection stage cannot run."
                    )

                # --- Stage 2: representative selection (Requirement 5.1, 11.3, 11.4) ---
                logger.info("Starting representative-selection stage for job %s.", job.id)
                self._append_stdout_message(
                    scratch_stdout_path,
                    "\nStarting representative-selection stage...",
                )
                report_stage("select_representative", summary="Select representative")
                selection_result: SelectionStageResult = run_selection_stage(
                    self.config,
                    topology_path=gcmc_result.topology_path,
                    trajectory_path=gcmc_result.trajectory_path,
                    ghost_water_path=gcmc_result.ghost_water_path,
                    output_dir=output_work_dir,
                    **({"archive_path": gcmc_result.archive_path} if gcmc_result.archive_path is not None else {}),
                )
                logger.info(
                    "Representative-selection stage completed for job %s (representative frame %d).",
                    job.id,
                    selection_result.representative_frame_index,
                )
                # Write selection results to stdout.log.
                self._append_stdout_message(
                    scratch_stdout_path,
                    "\nSelection complete",
                )
                self._append_stdout_message(
                    scratch_stdout_path,
                    f"  selected trajectory frame: {selection_result.representative_frame_index}",
                )
                self._append_stdout_message(
                    scratch_stdout_path,
                    f"  representative complex: {selection_result.representative_complex}",
                )
                if selection_result.representative_protein is not None:
                    self._append_stdout_message(
                        scratch_stdout_path,
                        f"  representative protein: {selection_result.representative_protein}",
                    )
                if selection_result.representative_ligand is not None:
                    self._append_stdout_message(
                        scratch_stdout_path,
                        f"  representative ligand: {selection_result.representative_ligand}",
                    )
                if selection_result.ligand_export_error is not None:
                    self._append_stdout_message(
                        scratch_stdout_path,
                        f"  ligand export error: {selection_result.ligand_export_error}",
                    )

            logger.info("Grand job %s finished; both stages completed.", job.id)

            # ``gcmc_result`` and ``selection_result`` now hold the concrete stage
            # outputs for the success tail below.

            # --- Success-path copy-back + completeness check (Requirements 7.3, 7.5) ---
            # Under an allocated runtime the stages executed inside a node-local scratch
            # work root (output_work_dir != output_dir); copy the complete produced output
            # tree back to the job-directory results output dir, preserving relative
            # structure (Requirement 7.3). When running locally (output_work_dir ==
            # output_dir) no copy-back is needed and the completeness check below trivially
            # passes over the in-place tree.
            if output_work_dir != output_dir:
                if output_dir.exists():
                    shutil.rmtree(output_dir, ignore_errors=True)
                self._copytree_with_metadata_fallback(output_work_dir, output_dir)

            # Verify every produced file's content before deleting scratch outputs.
            missing_files = self._copy_mismatches(output_work_dir, output_dir)
            if missing_files:
                preserve_work_root = output_work_dir != output_dir
                missing_display = ", ".join(str(rel) for rel in missing_files)
                copy_back_error = (
                    "Copy-back did not reproduce every produced output file at its "
                    f"corresponding relative path under {output_dir}. "
                    f"Missing or changed {len(missing_files)} file(s): {missing_display}."
                )
                logger.error("Grand job %s copy-back incomplete: %s", job.id, copy_back_error)
                results_json = results_dir / "results.json"
                write_json(
                    results_json,
                    {
                        "job_id": job.id,
                        "tool_name": self.tool_name,
                        "status": JobStatus.FAILED.value,
                        "error": copy_back_error,
                        "missing_files": [str(rel) for rel in missing_files],
                    },
                )
                result_obj = Result(
                    job_id=job.id,
                    tool_name=self.tool_name,
                    status=JobStatus.FAILED,
                    metrics={"error": copy_back_error},
                    paths={
                        "results_json": results_json,
                        "output_dir": output_dir,
                        "stdout_log": stdout_path,
                        "stderr_log": stderr_path,
                        "progress_snapshot": progress_path,
                        **({"retained_work_output": output_work_dir} if preserve_work_root else {}),
                        **{
                            key: output_work_dir / filename
                            for key, filename in (
                                ("resolved_ligand", "resolved_ligand.sdf"),
                                ("ligand_binding", "ligand_binding.json"),
                            )
                            if (output_work_dir / filename).is_file()
                        },
                    },
                    extra={"missing_files": [str(rel) for rel in missing_files]},
                )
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

            # Copy-back verified complete (or ran in place locally). Build the
            # standardized COMPLETED Result from the concrete stage outputs
            # (Requirements 5.2, 5.3, 5.4, 5.5, 5.6, 11.6). Every produced path is
            # reported at its job-directory (output_dir) location rather than the
            # (possibly scratch) work-dir location by relocating it relative to
            # output_work_dir.
            def _job_dir_path(produced_path: Path) -> Path:
                """Map a produced (scratch) output path to its job-dir location."""
                return output_dir / Path(produced_path).relative_to(output_work_dir)

            trajectory_path = _job_dir_path(gcmc_result.trajectory_path)
            checkpoint_path = _job_dir_path(gcmc_result.checkpoint_path)
            representative_complex_path = (_job_dir_path(selection_result.representative_complex)
                                           if selection_result.representative_complex is not None else None)

            results_json = results_dir / "results.json"
            # Output-port keys (representative_complex, representative_protein,
            # representative_ligand, output_dir) map from GrandTool output ports
            # (task 11.1) and must be present on the COMPLETED path whenever produced
            # (Requirements 5.2, 5.3).
            paths: dict[str, Path] = {
                "results_json": results_json,
                "output_dir": output_dir,
                "trajectory": trajectory_path,
                "checkpoint": checkpoint_path,
                "stdout_log": stdout_path,
                "stderr_log": stderr_path,
                "progress_snapshot": progress_path,
            }
            if representative_complex_path is not None:
                paths["representative_complex"] = representative_complex_path
            for key, produced in (
                ("representative_pocket_complex", selection_result.representative_pocket_complex),
                ("pocket_manifest", selection_result.pocket_manifest_path),
                ("raw_periodic_trajectory", gcmc_result.raw_trajectory_path),
                ("periodic_archive", gcmc_result.archive_path),
                ("ghost_water_states", gcmc_result.ghost_water_path),
            ):
                if produced is not None:
                    paths[key] = _job_dir_path(produced)
            if gcmc_result.postprocessing_error is None:
                paths["aligned_trajectory"] = trajectory_path
            if selection_result.representative_protein is not None:
                paths["representative_protein"] = _job_dir_path(selection_result.representative_protein)
            if selection_result.representative_ligand is not None:
                paths["representative_ligand"] = _job_dir_path(selection_result.representative_ligand)
            paths["trajectory_topology"] = _job_dir_path(gcmc_result.topology_path)
            for field in ("protein_states_path", "protein_links_path"):
                produced = getattr(selection_result, field)
                if produced is not None:
                    paths[field.removesuffix("_path")] = _job_dir_path(produced)
            for key, filename in (
                ("resolved_ligand", "resolved_ligand.sdf"),
                ("ligand_binding", "ligand_binding.json"),
            ):
                if (output_work_dir / filename).is_file():
                    paths[key] = output_dir / filename
            for validation_path in output_work_dir.glob("*.validation.json"):
                paths[f"validation_{validation_path.stem}"] = _job_dir_path(validation_path)
            identity_path = output_work_dir / "input_structure.identity.json"
            if identity_path.is_file():
                paths["input_structure_identity"] = _job_dir_path(identity_path)

            # Core metrics plus the frame count / selected frame index (Requirement 5.4).
            metrics: dict[str, float | int | str] = {
                "n_frames_sampled": int(gcmc_result.n_frames),
                "representative_frame_index": int(selection_result.representative_frame_index),
            }
            # Stage summaries recorded for provenance (Requirement 5.4).
            extra: dict[str, Any] = {
                "sampling_succeeded": bool(gcmc_result.sampling_succeeded),
                "postprocessing_error": gcmc_result.postprocessing_error,
                "selection_succeeded": bool(selection_result.selection_succeeded),
                "ligand_export_error": selection_result.ligand_export_error,
            }

            # Human-readable summary written alongside the standardized record
            # (Requirements 5.5, 11.6).
            summary = {
                "job_id": job.id,
                "tool_name": self.tool_name,
                "status": JobStatus.COMPLETED.value,
                "metrics": metrics,
                "paths": {key: str(value) for key, value in paths.items()},
                **extra,
            }
            write_json(results_json, summary)

            result_obj = Result(
                job_id=job.id,
                tool_name=self.tool_name,
                status=JobStatus.COMPLETED,
                metrics=metrics,
                paths=paths,
                extra=extra,
            )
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
            logger.info("Grand job %s completed successfully.", job.id)
            return result_obj
        except Exception as exc:
            # A stage failure (for example GcmcPreparationError before sampling begins,
            # or GcmcSamplingError when no readable trajectory with >=1 frame was
            # produced) is mapped to a standardized FAILED Result rather than being
            # re-raised, so callers always receive a Result (Requirements 3.6, 3.7, 5.7).
            logger.exception("Grand workflow failed for job %s", job.id)
            failure_reason = str(exc)
            # Under an allocated runtime some partial outputs may already exist in the
            # scratch work dir; attempt a best-effort partial copy-back and record
            # whether it succeeded (Requirement 7.4).
            partial_output_copied = self._copy_partial_output(output_work_dir, output_dir)
            preserve_work_root = not partial_output_copied and output_work_dir.exists()

            results_json = results_dir / "results.json"
            write_json(
                results_json,
                {
                    "job_id": job.id,
                    "tool_name": self.tool_name,
                    "status": JobStatus.FAILED.value,
                    "error": failure_reason,
                    "partial_output_copied": partial_output_copied,
                },
            )
            failed_paths: dict[str, Path] = {
                "results_json": results_json,
                "stdout_log": stdout_path,
                "stderr_log": stderr_path,
                "progress_snapshot": progress_path,
            }
            if partial_output_copied:
                failed_paths["output_dir"] = output_dir
                for validation_path in output_dir.glob("*.validation.json"):
                    failed_paths[f"validation_{validation_path.stem}"] = validation_path
            elif preserve_work_root:
                failed_paths["retained_work_output"] = output_work_dir
                for validation_path in output_work_dir.glob("*.validation.json"):
                    failed_paths[f"validation_{validation_path.stem}"] = validation_path
                logger.error("Partial output could not be copied; preserving %s", work_root)
            retained_output = output_dir if partial_output_copied else output_work_dir
            for key, filename in (
                ("resolved_ligand", "resolved_ligand.sdf"),
                ("ligand_binding", "ligand_binding.json"),
                ("raw_periodic_trajectory", "gcmc_raw_trajectory.dcd"),
                ("periodic_archive", "periodic_archive.json"),
                ("trajectory_topology", "gcmc_topology.json"),
                ("ghost_water_states", self.config.ghost_water_filename),
            ):
                candidate = retained_output / filename
                if candidate.is_file():
                    failed_paths[key] = candidate
            result_obj = Result(
                job_id=job.id,
                tool_name=self.tool_name,
                status=JobStatus.FAILED,
                metrics={"error": failure_reason},
                paths=failed_paths,
                extra={"partial_output_copied": partial_output_copied},
            )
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
            logger.info("Grand job %s finished with FAILED status: %s", job.id, failure_reason)
            return result_obj
        finally:
            # Remove the scratch work root after the copy-back attempt (Requirement 7.6).
            # A removal failure is logged as a warning and never changes the Result
            # status (Requirement 7.7).
            if not preserve_work_root and work_root != run_dir and work_root.exists():
                try:
                    shutil.rmtree(work_root)
                except OSError as exc:
                    logger.warning("Failed to remove scratch work root %s: %s", work_root, exc)

    @staticmethod
    def _copy_mismatches(source: Path, target: Path) -> list[Path]:
        """Verify content before deleting the only scratch copy of an artifact."""
        if source.resolve() == target.resolve():
            return []
        return [
            path.relative_to(source)
            for path in sorted(source.rglob("*"))
            if path.is_file() and (
                not (target / path.relative_to(source)).is_file()
                or sha256_file(path) != sha256_file(target / path.relative_to(source))
            )
        ]

    def _copy_partial_output(self, source_dir: Path, target_dir: Path) -> bool:
        if not super()._copy_partial_output(source_dir, target_dir):
            return False
        try:
            return not self._copy_mismatches(source_dir, target_dir)
        except OSError:
            logger.exception("Could not verify partial GRAND output copy")
            return False

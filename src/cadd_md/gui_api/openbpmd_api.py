"""OpenBPMD GUI API routes."""

from __future__ import annotations

import csv
import json
from pathlib import Path
import shutil
from typing import Any

from fastapi import APIRouter, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse

from caddforge.core.job_registry import get_job
from caddforge.core.runtime_helpers import normalize_registry_path
from caddforge_gui.plugin_runtime import (
    decode_path_token,
    encode_path_token,
    ensure_job_within_run_dir,
    job_upload_dir,
    list_tool_jobs,
    make_staging_dir,
    move_to_directory,
    submit_gui_workflow,
    store_upload,
)

from cadd_md.gui_backend_shared import (
    detect_available_backends,
    parse_list,
    parse_optional_float,
    parse_optional_int,
    parse_optional_path,
)
from cadd_md.openbpmd.workflow import OpenBPMDConfig, OpenBPMDWorkflow

router = APIRouter()


def _iter_openbpmd_jobs() -> list[dict[str, Any]]:
    return list_tool_jobs("openbpmd", section="md")


def _analysis_summary_from_csv(path: Path) -> dict[str, Any] | None:
    if not path.exists():
        return None
    try:
        with path.open("r", encoding="utf-8") as handle:
            reader = csv.DictReader(handle)
            rows = list(reader)
    except Exception:
        return None
    if not rows:
        return None
    return rows[0]


@router.get("/openbpmd/config")
def openbpmd_config() -> dict[str, Any]:
    """Return example config for OpenBPMD."""
    return {"config": OpenBPMDConfig.example_dict()}


@router.get("/openbpmd/backends")
def openbpmd_backends() -> dict[str, Any]:
    """Return available compute backends for OpenBPMD jobs."""
    return detect_available_backends()


@router.get("/openbpmd/jobs")
def openbpmd_jobs() -> dict[str, Any]:
    """List OpenBPMD jobs from the registry."""
    return {"items": _iter_openbpmd_jobs()}


@router.get("/openbpmd/analysis/{job_id}")
def openbpmd_analysis(job_id: str) -> dict[str, Any]:
    """Return analysis summary and artifacts for an OpenBPMD job."""
    job = get_job(job_id)
    if not job or not job.run_directory:
        raise HTTPException(status_code=404, detail="Job not found or missing run directory.")

    run_dir = Path(job.run_directory).resolve()
    if not run_dir.exists():
        raise HTTPException(status_code=404, detail="Run directory does not exist.")

    results_dir = run_dir / "results"
    results_json_path = results_dir / "results.json"
    if not results_json_path.exists():
        raise HTTPException(status_code=404, detail="results.json not found.")

    try:
        payload = json.loads(results_json_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise HTTPException(status_code=500, detail="results.json is invalid JSON.") from exc

    analysis_dir = results_dir / "analysis"
    analysis_csv = analysis_dir / "results.csv"
    timeseries_csv = analysis_dir / "multi_rep_timeseries.csv"
    run_summary = _analysis_summary_from_csv(analysis_csv)

    artifacts: list[dict[str, Any]] = []
    base_artifacts = [results_json_path, results_dir / "preparation/preparation_summary.json", results_dir / "output/runtime_summary.json", analysis_csv, timeseries_csv, run_dir / "stdout.log", run_dir / "stderr.log"]
    analysis_artifacts = sorted([p for p in analysis_dir.glob("*") if p.is_file()]) if analysis_dir.exists() else []
    seen: set[Path] = set()
    for path in [*base_artifacts, *analysis_artifacts]:
        if path in seen:
            continue
        seen.add(path)
        if path.exists() and path.is_file():
            token = encode_path_token(path)
            artifacts.append(
                {
                    "name": path.name,
                    "path": str(path),
                    "url": f"/api/v1/ext/md/openbpmd/analysis/{job_id}/files/{token}",
                }
            )

    return {
        "job_id": job_id,
        "job_name": (job.metadata or {}).get("job_name") if job.metadata else None,
        "run_directory": str(run_dir),
        "summary": payload,
        "analysis_summary": run_summary,
        "artifacts": artifacts,
    }


@router.get("/openbpmd/analysis/{job_id}/files/{token}")
def openbpmd_analysis_file(job_id: str, token: str):
    """Serve one OpenBPMD analysis artifact file from the run directory."""
    job = get_job(job_id)
    if not job or not job.run_directory:
        raise HTTPException(status_code=404, detail="Job not found.")

    try:
        target = ensure_job_within_run_dir(job, decode_path_token(token))
    except ValueError:
        raise HTTPException(status_code=400, detail="Invalid file path.")
    if not target.exists():
        raise HTTPException(status_code=404, detail="File not found.")

    return FileResponse(target)


@router.post("/openbpmd/run-upload")
async def openbpmd_run_upload(
    complex_file: UploadFile | None = File(None),
    protein_file: UploadFile | None = File(None),
    ligand_file: UploadFile | None = File(None),
    structure_manifest_file: UploadFile | None = File(None),
    openbpmd_script_file: UploadFile | None = File(None),
    slurm_env_pack_file: UploadFile | None = File(None),
    slurm_wheelhouse_file: UploadFile | None = File(None),
    slurm_requirements_file: UploadFile | None = File(None),
    backend: str = Form("local"),
    job_name: str | None = Form(None),
    lig_resname: str = Form("MOL"),
    ligand_net_charge: str = Form(""),
    input_system_kind: str = Form("dry"),
    hydrogen_policy: str = Form("preserve"),
    solvent_padding_angstrom: str = Form("10.0"),
    ionic_strength_molar: str = Form("0.0"),
    structure_manifest_path: str | None = Form(None),
    nreps: str = Form("10"),
    hill_height: str = Form("0.05"),
    deposit_interval_ps: str = Form("1.0"),
    output_dir_name: str = Form("output"),
    analysis_dir_name: str = Form("analysis"),
    openbpmd_script_path: str | None = Form(None),
    slurm_partition: str | None = Form(None),
    slurm_time: str | None = Form(None),
    slurm_account: str | None = Form(None),
    slurm_nodes: str = Form("1"),
    slurm_ntasks: str = Form("1"),
    slurm_cpus_per_task: str = Form("1"),
    complex_path: str | None = Form(None),
    protein_path: str | None = Form(None),
    ligand_path: str | None = Form(None),
    slurm_env_pack_path: str | None = Form(None),
    slurm_wheelhouse_path: str | None = Form(None),
    slurm_requirements_path: str | None = Form(None),
    sbatch_options: str | None = Form(None),
    slurm_setup_commands: str | None = Form(None),
) -> dict[str, Any]:
    """Submit an OpenBPMD job from uploaded files via GUI."""
    availability = detect_available_backends()
    if backend not in availability["available"]:
        reason = availability["details"].get(backend, {}).get("reason")
        if reason:
            raise HTTPException(status_code=400, detail=f"Backend '{backend}' unavailable: {reason}")
        raise HTTPException(status_code=400, detail=f"Backend '{backend}' unavailable.")

    complex_path_value = parse_optional_path(complex_path)
    protein_path_value = parse_optional_path(protein_path)
    ligand_path_value = parse_optional_path(ligand_path)
    manifest_path_value = parse_optional_path(structure_manifest_path)
    script_path_value = parse_optional_path(openbpmd_script_path)
    slurm_env_pack_path_value = parse_optional_path(slurm_env_pack_path)
    slurm_wheelhouse_path_value = parse_optional_path(slurm_wheelhouse_path)
    slurm_requirements_path_value = parse_optional_path(slurm_requirements_path)

    if complex_file is not None and complex_path_value is not None:
        raise HTTPException(status_code=400, detail="Provide only one complex source: file or path.")
    if protein_file is not None and protein_path_value is not None:
        raise HTTPException(status_code=400, detail="Provide only one protein source: file or path.")
    if ligand_file is not None and ligand_path_value is not None:
        raise HTTPException(status_code=400, detail="Provide only one ligand source: file or path.")
    if openbpmd_script_file is not None and script_path_value is not None:
        raise HTTPException(status_code=400, detail="Provide only one OpenBPMD script source: file or path.")

    complex_provided = complex_file is not None or complex_path_value is not None
    protein_provided = protein_file is not None or protein_path_value is not None
    ligand_provided = ligand_file is not None or ligand_path_value is not None

    if structure_manifest_file is not None and manifest_path_value is not None:
        raise HTTPException(status_code=400, detail="Provide only one hydration manifest source: file or path.")

    if complex_provided and protein_provided:
        raise HTTPException(
            status_code=400,
            detail="Provide one complex or one protein, together with authoritative ligand chemistry.",
        )
    if not ligand_provided or not (complex_provided or protein_provided):
        raise HTTPException(
            status_code=400,
            detail="Authoritative ligand chemistry is required with either complex or protein input.",
        )

    if slurm_env_pack_file is not None and slurm_env_pack_path_value is not None:
        raise HTTPException(status_code=400, detail="Provide only one env-pack source.")
    if slurm_wheelhouse_file is not None and slurm_wheelhouse_path_value is not None:
        raise HTTPException(status_code=400, detail="Provide only one wheelhouse source.")
    if slurm_requirements_file is not None and slurm_requirements_path_value is not None:
        raise HTTPException(status_code=400, detail="Provide only one requirements source.")

    staging_dir = make_staging_dir(runs_root=Path("runs"))

    async def _store(upload: UploadFile | None, default_name: str) -> Path | None:
        return await store_upload(upload, staging_dir, default_name=default_name)

    uploaded_complex_path = await _store(complex_file, "complex.pdb")
    uploaded_protein_path = await _store(protein_file, "protein.pdb")
    uploaded_ligand_path = await _store(ligand_file, "ligand.sdf")
    uploaded_manifest_path = await _store(structure_manifest_file, "pocket.hydration.json")
    uploaded_script_path = await _store(openbpmd_script_file, "openbpmd.py")
    slurm_env_pack_uploaded = await _store(slurm_env_pack_file, "slurm_env_pack.bin")
    slurm_wheelhouse_uploaded = await _store(slurm_wheelhouse_file, "slurm_wheelhouse.bin")
    slurm_requirements_uploaded = await _store(slurm_requirements_file, "slurm_requirements.txt")

    try:
        config = OpenBPMDConfig(
            complex_pdb_path=uploaded_complex_path or complex_path_value,
            protein_pdb_path=uploaded_protein_path or protein_path_value,
            ligand_path=uploaded_ligand_path or ligand_path_value,
            ligand_net_charge=parse_optional_int(ligand_net_charge),
            input_system_kind=input_system_kind,
            hydrogen_policy=hydrogen_policy,
            solvent_padding_angstrom=float(solvent_padding_angstrom),
            ionic_strength_molar=float(ionic_strength_molar),
            structure_manifest_path=uploaded_manifest_path or manifest_path_value,
            lig_resname=lig_resname.strip() or "MOL",
            openbpmd_script_path=uploaded_script_path or script_path_value,
            nreps=parse_optional_int(nreps) or 10,
            hill_height=parse_optional_float(hill_height) or 0.05,
            deposit_interval_ps=parse_optional_float(deposit_interval_ps) or 1.0,
            output_dir_name=output_dir_name.strip() or "output",
            analysis_dir_name=analysis_dir_name.strip() or "analysis",
            backend=backend,
            job_name=(job_name.strip() or None) if job_name is not None else None,
            slurm_partition=(slurm_partition or None),
            slurm_time=(slurm_time or None),
            slurm_account=(slurm_account or None),
            slurm_nodes=int(slurm_nodes),
            slurm_ntasks=int(slurm_ntasks),
            slurm_cpus_per_task=int(slurm_cpus_per_task),
            slurm_env_pack_path=slurm_env_pack_uploaded or slurm_env_pack_path_value,
            slurm_wheelhouse_path=slurm_wheelhouse_uploaded or slurm_wheelhouse_path_value,
            slurm_requirements_path=slurm_requirements_uploaded or slurm_requirements_path_value,
            sbatch_options=parse_list(sbatch_options),
            slurm_setup_commands=parse_list(slurm_setup_commands),
        )
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    normalize_registry_path(config)
    workflow = OpenBPMDWorkflow(config)
    job = workflow.prepare_job()
    if job.run_directory is None:
        raise HTTPException(status_code=500, detail="Job run directory was not created.")

    job_dir = Path(job.run_directory)
    job_dir.mkdir(parents=True, exist_ok=True)
    upload_dir = job_upload_dir(job)

    if uploaded_complex_path is not None:
        config.complex_pdb_path = move_to_directory(uploaded_complex_path, upload_dir)
    if uploaded_protein_path is not None:
        config.protein_pdb_path = move_to_directory(uploaded_protein_path, upload_dir)
    if uploaded_ligand_path is not None:
        config.ligand_path = move_to_directory(uploaded_ligand_path, upload_dir)
    if uploaded_manifest_path is not None:
        config.structure_manifest_path = move_to_directory(uploaded_manifest_path, upload_dir)
    if uploaded_script_path is not None:
        config.openbpmd_script_path = move_to_directory(uploaded_script_path, upload_dir)
    if slurm_env_pack_uploaded is not None:
        config.slurm_env_pack_path = move_to_directory(slurm_env_pack_uploaded, upload_dir)
    if slurm_wheelhouse_uploaded is not None:
        config.slurm_wheelhouse_path = move_to_directory(slurm_wheelhouse_uploaded, upload_dir)
    if slurm_requirements_uploaded is not None:
        config.slurm_requirements_path = move_to_directory(slurm_requirements_uploaded, upload_dir)

    config.run_directory = job_dir.resolve()
    workflow.config = config

    workflow._write_config(job_dir)  # noqa: SLF001
    job.save_metadata(job_dir / "metadata.json")

    if staging_dir.exists():
        shutil.rmtree(staging_dir, ignore_errors=True)

    return submit_gui_workflow(config, workflow, job, backend_name=backend, local_async=True)

from __future__ import annotations

import csv
import shutil
import sys
from pathlib import Path

from caddforge.core.job import JobStatus

from cadd_md.openbpmd import workflow as openbpmd_workflow_mod
from cadd_md.openbpmd.workflow import OpenBPMDConfig, OpenBPMDWorkflow
from cadd_md.tool import OpenBPMDTool


def _write(path: Path, text: str = "x") -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    if text == "ATOM\n":
        # A generated atom record: preparation now validates real PDB fields.
        text = "ATOM      1  N   ALA A   1       0.000   0.000   0.000  1.00  0.00           N\n"
    path.write_text(text, encoding="utf-8")
    return path


def _config(**kwargs) -> OpenBPMDConfig:
    kwargs.setdefault("nreps", 1)
    """Supply explicit chemistry for orchestration tests with mocked preparation."""
    if kwargs.get("complex_pdb_path") is not None and kwargs.get("ligand_path") is None:
        from test_openbpmd_ligand_contract import generated_ligand

        ligand = Path(kwargs["complex_pdb_path"]).parent / "metadata_ligand.sdf"
        generated_ligand(ligand, "C")
        kwargs["ligand_path"] = ligand
    return OpenBPMDConfig(**kwargs)


def test_tool_metadata_points_to_openbpmd_classes(tmp_path: Path) -> None:
    script = _write(tmp_path / "openbpmd.py", "print('x')")
    complex_pdb = _write(tmp_path / "complex.pdb", "ATOM\n")
    cfg = _config(complex_pdb_path=complex_pdb, openbpmd_script_path=script)
    assert OpenBPMDTool.section == "md"
    assert OpenBPMDTool.name == "openbpmd"
    assert OpenBPMDTool.config_cls is OpenBPMDConfig
    assert OpenBPMDTool.workflow_cls is OpenBPMDWorkflow
    assert cfg.lig_resname == "MOL"
    assert cfg.hill_height == 0.05
    assert cfg.deposit_interval_ps == 1.0


def test_config_requires_either_complex_or_protein_plus_ligand(tmp_path: Path) -> None:
    script = _write(tmp_path / "openbpmd.py", "print('x')")
    complex_pdb = _write(tmp_path / "complex.pdb", "ATOM\n")
    protein = _write(tmp_path / "protein.pdb", "ATOM\n")
    ligand = _write(tmp_path / "ligand.sdf", "x\n")

    _config(complex_pdb_path=complex_pdb, openbpmd_script_path=script)
    _config(protein_pdb_path=protein, ligand_path=ligand, openbpmd_script_path=script)

    try:
        _config(
            complex_pdb_path=complex_pdb,
            protein_pdb_path=protein,
            ligand_path=ligand,
            openbpmd_script_path=script,
        )
    except Exception as exc:
        assert "either complex_pdb_path OR protein_pdb_path+ligand_path" in str(exc)
    else:
        raise AssertionError("Expected validation error for mixed input modes")


def test_config_normalizes_input_paths_to_absolute(tmp_path: Path, monkeypatch) -> None:
    cwd = tmp_path / "submit_cwd"
    cwd.mkdir(parents=True)
    script = _write(cwd / "openbpmd.py", "print('x')")
    complex_pdb = _write(cwd / "complex.pdb", "ATOM\n")
    monkeypatch.chdir(cwd)
    cfg = _config(complex_pdb_path=Path("complex.pdb"), openbpmd_script_path=Path("openbpmd.py"))
    assert cfg.complex_pdb_path == complex_pdb.resolve()
    assert cfg.openbpmd_script_path == script.resolve()


def test_run_completes_with_mocked_steps(tmp_path: Path, monkeypatch) -> None:
    script = _write(tmp_path / "openbpmd.py", "print('x')")
    complex_pdb = _write(tmp_path / "complex.pdb", "ATOM\n")
    run_dir = tmp_path / "runs" / "job"
    registry = tmp_path / "runs" / "registry.sqlite"
    cfg = _config(
        complex_pdb_path=complex_pdb,
        openbpmd_script_path=script,
        run_directory=run_dir,
        registry_path=registry,
    )
    wf = OpenBPMDWorkflow(cfg)

    def fake_preprocess(prep_dir: Path, work_dir: Path, stdout_path: Path, stderr_path: Path):
        rst7 = _write(prep_dir / "solvated.rst7", "rst7")
        prm7 = _write(prep_dir / "solvated.prm7", "prm7")
        return rst7, prm7

    def fake_run(_structure_path, _topology_path, output_dir: Path, *_args, **_kwargs):
        rep = output_dir / "rep_0"
        rep.mkdir(parents=True, exist_ok=True)
        _write(
            rep / "bpm_results.csv",
            "CompScore,PoseScore,ContactScore\n-1.0,1.0,0.8\n-1.2,1.1,0.7\n",
        )

    monkeypatch.setattr(wf, "_preprocess_system", fake_preprocess)
    monkeypatch.setattr(wf, "_run_openbpmd", fake_run)

    job = wf.prepare_job()
    result = wf.run(job)
    from caddforge.core.reporting import read_progress
    from caddforge.cli import main
    from contextlib import redirect_stdout
    from io import StringIO
    assert read_progress(job)["schema_version"] == 2
    monkeypatch.setattr(main, "get_job", lambda identifier: job)
    output = StringIO()
    with redirect_stdout(output):
        main.logs(job.id, follow=False)
    assert "stage=" in output.getvalue()

    assert result.status == JobStatus.COMPLETED
    assert (run_dir / "results" / "analysis" / "results.csv").exists()
    assert (run_dir / "results" / "analysis" / "multi_rep_timeseries.csv").exists()
    assert (run_dir / "results" / "analysis" / "multi_rep_CompScore.png").exists()
    assert (run_dir / "results" / "analysis" / "multi_rep_PoseScore.png").exists()
    assert (run_dir / "results" / "analysis" / "multi_rep_ContactScore.png").exists()


def test_resolve_work_root_local_backend_uses_run_dir(tmp_path: Path) -> None:
    script = _write(tmp_path / "openbpmd.py", "print('x')")
    complex_pdb = _write(tmp_path / "complex.pdb", "ATOM\n")
    cfg = _config(complex_pdb_path=complex_pdb, openbpmd_script_path=script, backend="local")
    wf = OpenBPMDWorkflow(cfg, backend_name="local")
    run_dir = tmp_path / "runs" / "job"
    assert wf._resolve_work_root(run_dir) == run_dir


def test_resolve_work_root_slurm_prefers_slurm_tmpdir(tmp_path: Path, monkeypatch) -> None:
    script = _write(tmp_path / "openbpmd.py", "print('x')")
    complex_pdb = _write(tmp_path / "complex.pdb", "ATOM\n")
    slurm_tmp = tmp_path / "slurm_tmp"
    slurm_tmp.mkdir(parents=True)
    cfg = _config(complex_pdb_path=complex_pdb, openbpmd_script_path=script, backend="slurm")
    wf = OpenBPMDWorkflow(cfg, backend_name="slurm")
    monkeypatch.setenv("SLURM_TMPDIR", str(slurm_tmp))
    monkeypatch.setenv("SLURM_JOB_ID", "123")
    run_dir = tmp_path / "runs" / "job"
    resolved = wf._resolve_work_root(run_dir)
    assert resolved.parent == slurm_tmp
    assert resolved.name.startswith("caddforge_openbpmd_")


def test_resolve_work_root_slurm_infers_from_env_pack_python(tmp_path: Path, monkeypatch) -> None:
    script = _write(tmp_path / "openbpmd.py", "print('x')")
    complex_pdb = _write(tmp_path / "complex.pdb", "ATOM\n")
    cfg = _config(complex_pdb_path=complex_pdb, openbpmd_script_path=script, backend="slurm")
    wf = OpenBPMDWorkflow(cfg, backend_name="slurm")
    monkeypatch.setenv("SLURM_JOB_ID", "123")
    monkeypatch.delenv("SLURM_TMPDIR", raising=False)
    monkeypatch.delenv("TMPDIR", raising=False)
    scratch_base = tmp_path / "scratch" / "slurm_x"
    fake_python = scratch_base / "caddforge_env" / "bin" / "python"
    _write(fake_python, "#!/bin/sh\n")
    monkeypatch.setattr(openbpmd_workflow_mod.sys, "executable", str(fake_python))
    resolved = wf._resolve_work_root(tmp_path / "runs" / "job")
    assert str(resolved).startswith(str(scratch_base / "caddforge_openbpmd_"))


def test_run_slurm_mode_copies_back_results_and_cleans_scratch(tmp_path: Path, monkeypatch) -> None:
    script = _write(tmp_path / "openbpmd.py", "print('x')")
    complex_pdb = _write(tmp_path / "complex.pdb", "ATOM\n")
    run_dir = tmp_path / "runs" / "job_slurm"
    registry = tmp_path / "runs" / "registry.sqlite"
    cfg = _config(
        complex_pdb_path=complex_pdb,
        openbpmd_script_path=script,
        run_directory=run_dir,
        registry_path=registry,
        backend="slurm",
    )
    wf = OpenBPMDWorkflow(cfg, backend_name="slurm")
    scratch = tmp_path / "scratch_area"
    monkeypatch.setenv("SLURM_JOB_ID", "123")

    monkeypatch.setattr(wf, "_resolve_work_root", lambda _run_dir: scratch)

    def fake_preprocess(prep_dir: Path, work_dir: Path, *_args):
        assert work_dir == scratch
        return _write(prep_dir / "solvated.rst7", "rst7"), _write(prep_dir / "solvated.prm7", "prm7")

    def fake_run(_structure_path, _topology_path, output_dir: Path, *_args, **_kwargs):
        rep = output_dir / "rep_0"
        rep.mkdir(parents=True, exist_ok=True)
        _write(rep / "bpm_results.csv", "CompScore,PoseScore,ContactScore\n-1.0,1.0,0.8\n")

    monkeypatch.setattr(wf, "_preprocess_system", fake_preprocess)
    monkeypatch.setattr(wf, "_run_openbpmd", fake_run)

    job = wf.prepare_job()
    result = wf.run(job)
    assert result.status == JobStatus.COMPLETED
    assert (run_dir / "results" / cfg.output_dir_name / "rep_0" / "bpm_results.csv").exists()
    assert not scratch.exists()


def test_run_local_mode_writes_only_results_output_dir(tmp_path: Path, monkeypatch) -> None:
    script = _write(tmp_path / "openbpmd.py", "print('x')")
    complex_pdb = _write(tmp_path / "complex.pdb", "ATOM\n")
    run_dir = tmp_path / "runs" / "job_local"
    registry = tmp_path / "runs" / "registry.sqlite"
    cfg = _config(
        complex_pdb_path=complex_pdb,
        openbpmd_script_path=script,
        run_directory=run_dir,
        registry_path=registry,
        backend="local",
    )
    wf = OpenBPMDWorkflow(cfg, backend_name="local")

    def fake_preprocess(prep_dir: Path, work_dir: Path, *_args):
        assert work_dir == run_dir.resolve()
        return _write(prep_dir / "solvated.rst7", "rst7"), _write(prep_dir / "solvated.prm7", "prm7")

    def fake_run(_structure_path, _topology_path, output_dir: Path, *_args, **_kwargs):
        assert output_dir == run_dir.resolve() / "results" / cfg.output_dir_name
        rep = output_dir / "rep_0"
        rep.mkdir(parents=True, exist_ok=True)
        _write(rep / "bpm_results.csv", "CompScore,PoseScore,ContactScore\n-1.0,1.0,0.8\n")

    monkeypatch.setattr(wf, "_preprocess_system", fake_preprocess)
    monkeypatch.setattr(wf, "_run_openbpmd", fake_run)

    job = wf.prepare_job()
    result = wf.run(job)

    assert result.status == JobStatus.COMPLETED
    assert (run_dir / "results" / cfg.output_dir_name / "rep_0" / "bpm_results.csv").exists()
    assert not (run_dir / cfg.output_dir_name).exists()


def test_preprocess_separate_inputs_uses_direct_sdf_to_mol2(tmp_path: Path, monkeypatch) -> None:
    import pytest
    from test_openbpmd_real_preparation import generated_input
    from cadd_md.ligand_chemistry import validate_ligand

    _, ligand, _ = generated_input(tmp_path)
    cfg = _config(protein_pdb_path=tmp_path / "protein.pdb", ligand_path=ligand, lig_resname="LIG")
    wf = OpenBPMDWorkflow(cfg)
    calls = []

    def fake_run(command, _cwd, _stdout, _stderr):
        calls.append(command)
        if command[0] == "pdb4amber":
            assert "--reduce" not in command
            shutil.copyfile(command[command.index("-i") + 1], command[command.index("-o") + 1])
        else:
            assert command[0] == "antechamber"
            assert command[command.index("-fi") + 1] == "sdf"
            assert command[command.index("-nc") + 1] == "1"
            _, evidence = validate_ligand(Path(command[command.index("-i") + 1]), asserted_charge=None, complex_structure=None, ligand_resname="LIG", report_path=tmp_path / "parameterization_evidence.json")
            assert evidence.formal_charge == 1
            raise RuntimeError("checked parameterization boundary")

    monkeypatch.setattr(wf, "_run_command", fake_run)
    with pytest.raises(RuntimeError, match="checked parameterization boundary"):
        wf._preprocess_system(tmp_path / "prep", tmp_path, tmp_path / "stdout", tmp_path / "stderr")
    assert [c[0] for c in calls] == ["pdb4amber", "antechamber"]


def test_preprocess_complex_splits_before_running_pdb4amber(tmp_path: Path, monkeypatch) -> None:
    import pytest
    from test_openbpmd_real_preparation import generated_input
    from cadd_md.structure_contract import read_pdb

    complex_pdb, ligand, manifest = generated_input(tmp_path, hydrated=True)
    cfg = _config(complex_pdb_path=complex_pdb, ligand_path=ligand, lig_resname="LIG",
                  input_system_kind="pocket_hydrated", structure_manifest_path=manifest)
    wf = OpenBPMDWorkflow(cfg)
    calls = []

    def fake_run(command, _cwd, _stdout, _stderr):
        calls.append(command[0])
        assert command[0] == "pdb4amber"
        pdb_input = Path(command[command.index("-i") + 1])
        assert pdb_input.name == "protein_input.pdb"
        structure = read_pdb(pdb_input)
        assert not {r.name for r in structure.residues} & {"WAT", "HOH", "LIG"}
        assert "TER" in pdb_input.read_text()
        assert len(read_pdb(pdb_input.parent / "retained_waters.pdb").residues) == 2
        raise RuntimeError("checked protein-only boundary")

    monkeypatch.setattr(wf, "_run_command", fake_run)
    with pytest.raises(RuntimeError, match="checked protein-only boundary"):
        wf._preprocess_system(tmp_path / "prep", tmp_path, tmp_path / "stdout", tmp_path / "stderr")
    assert calls == ["pdb4amber"]


def test_run_averaged_analysis_raises_when_no_replicas(tmp_path: Path) -> None:
    script = _write(tmp_path / "openbpmd.py", "print('x')")
    complex_pdb = _write(tmp_path / "complex.pdb", "ATOM\n")
    cfg = _config(complex_pdb_path=complex_pdb, openbpmd_script_path=script)
    wf = OpenBPMDWorkflow(cfg)
    output_dir = tmp_path / "output"
    analysis_dir = tmp_path / "analysis"
    output_dir.mkdir()
    analysis_dir.mkdir()
    try:
        wf._run_averaged_analysis(output_dir, analysis_dir)
    except RuntimeError as exc:
        assert "No replica directories found" in str(exc)
    else:
        raise AssertionError("Expected RuntimeError for missing replicas")


def test_split_complex_pdb_requires_ligand_resname(tmp_path: Path) -> None:
    complex_pdb = _write(
        tmp_path / "complex.pdb",
        "ATOM      1  N   ALA A   1      10.000  10.000  10.000  1.00  0.00           N\n",
    )
    protein_out = tmp_path / "protein.pdb"
    ligand_out = tmp_path / "ligand.pdb"
    try:
        OpenBPMDWorkflow._split_complex_pdb(complex_pdb, "UNK", protein_out, ligand_out)
    except RuntimeError as exc:
        assert "No ligand ATOM/HETATM records" in str(exc)
    else:
        raise AssertionError("Expected RuntimeError when ligand residue is missing")


def test_split_complex_pdb_accepts_atom_record_for_ligand(tmp_path: Path) -> None:
    complex_pdb = _write(
        tmp_path / "complex.pdb",
        (
            "ATOM      1  N   ALA A   1      10.000  10.000  10.000  1.00  0.00           N\n"
            "ATOM      2  C1  LIG L   1      20.000  20.000  20.000  1.00  0.00           C\n"
            "HETATM    3  O   HOH W   2      30.000  30.000  30.000  1.00  0.00           O\n"
        ),
    )
    protein_out = tmp_path / "protein.pdb"
    ligand_out = tmp_path / "ligand.pdb"

    OpenBPMDWorkflow._split_complex_pdb(
        complex_pdb,
        "LIG",
        protein_out,
        ligand_out,
    )

    protein_text = protein_out.read_text(encoding="utf-8")
    ligand_text = ligand_out.read_text(encoding="utf-8")
    assert " LIG " not in protein_text
    assert " HOH " in protein_text
    assert " LIG " in ligand_text
    assert ligand_text.startswith("HETATM")


def test_resolve_python_executable_auto_local_vs_slurm(tmp_path: Path, monkeypatch) -> None:
    script = _write(tmp_path / "openbpmd.py", "print('x')")
    complex_pdb = _write(tmp_path / "complex.pdb", "ATOM\n")

    local_cfg = _config(complex_pdb_path=complex_pdb, openbpmd_script_path=script, backend="local")
    local_wf = OpenBPMDWorkflow(local_cfg, backend_name="local")
    assert local_wf._resolve_python_executable() == "python"

    slurm_cfg = _config(complex_pdb_path=complex_pdb, openbpmd_script_path=script, backend="slurm")
    slurm_wf = OpenBPMDWorkflow(slurm_cfg, backend_name="slurm")
    monkeypatch.setenv("SLURM_JOB_ID", "123")
    assert slurm_wf._resolve_python_executable() == sys.executable

    local_wf_env = OpenBPMDWorkflow(local_cfg, backend_name="local")
    assert local_wf_env._resolve_python_executable() == sys.executable


def test_run_openbpmd_passes_hill_height_and_deposit_interval(tmp_path: Path, monkeypatch) -> None:
    script = _write(tmp_path / "openbpmd.py", "print('x')")
    complex_pdb = _write(tmp_path / "complex.pdb", "ATOM\n")
    cfg = _config(
        complex_pdb_path=complex_pdb,
        openbpmd_script_path=script,
        hill_height=0.08,
        deposit_interval_ps=2.0,
    )
    wf = OpenBPMDWorkflow(cfg)
    structure = _write(tmp_path / "solvated.rst7", "rst7")
    topology = _write(tmp_path / "solvated.prm7", "prm7")
    output = tmp_path / "output"
    output.mkdir()
    captured: list[list[str]] = []

    def fake_run(command: list[str], _cwd: Path, _stdout: Path, _stderr: Path) -> None:
        captured.append(command)

    monkeypatch.setattr(wf, "_run_command", fake_run)
    wf._run_openbpmd(structure, topology, output, tmp_path, tmp_path / "stdout.log", tmp_path / "stderr.log")

    command = captured[0]
    assert command[command.index("-hill_height") + 1] == "0.08"
    assert command[command.index("--deposit_interval_ps") + 1] == "2.0"


def test_replica_progress_reads_latest_simulation_report(tmp_path: Path) -> None:
    script = _write(tmp_path / "openbpmd.py", "print('x')")
    complex_pdb = _write(tmp_path / "complex.pdb", "ATOM\n")
    workflow = OpenBPMDWorkflow(
        _config(
            complex_pdb_path=complex_pdb,
            openbpmd_script_path=script,
            nreps=3,
        )
    )
    output_dir = tmp_path / "output"
    completed = output_dir / "rep_0"
    completed.mkdir(parents=True)
    _write(completed / "bpm_results.csv", "CompScore\n1.0\n")
    running = output_dir / "rep_1"
    running.mkdir()
    with (running / "sim_log.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=["Progress (%)", "Remaining Time", "Speed (ns/day)"],
        )
        writer.writeheader()
        writer.writerow(
            {
                "Progress (%)": "40%",
                "Remaining Time": "0:15",
                "Speed (ns/day)": "25.5",
            }
        )

    payload = workflow._replica_progress(output_dir)

    assert payload["stage"] == "production"
    assert payload["replicas_completed"] == 1
    assert payload["current_replica"] == 1
    assert payload["current_replica_progress_percent"] == 40.0
    assert payload["remaining_time"] == "0:15"
    assert payload["speed"] == "25.5"


def test_resolve_openbpmd_script_path_falls_back_to_runtime_vendor(tmp_path: Path) -> None:
    script = _write(tmp_path / "openbpmd.py", "print('x')")
    complex_pdb = _write(tmp_path / "complex.pdb", "ATOM\n")
    cfg = _config(complex_pdb_path=complex_pdb, openbpmd_script_path=script)
    wf = OpenBPMDWorkflow(cfg)
    script.unlink()
    resolved = wf._resolve_openbpmd_script_path()
    assert resolved.name == "openbpmd.py"
    assert "vendor" in resolved.parts


def test_openbpmd_script_path_none_uses_vendored_script(tmp_path: Path) -> None:
    complex_pdb = _write(tmp_path / "complex.pdb", "ATOM\n")
    cfg = _config(complex_pdb_path=complex_pdb, openbpmd_script_path=None)
    wf = OpenBPMDWorkflow(cfg)
    resolved = wf._resolve_openbpmd_script_path()
    assert resolved.name == "openbpmd.py"
    assert "vendor" in resolved.parts


def test_copytree_does_not_attempt_metadata_operations(tmp_path: Path, monkeypatch) -> None:
    script = _write(tmp_path / "openbpmd.py", "print('x')")
    complex_pdb = _write(tmp_path / "complex.pdb", "ATOM\n")
    cfg = _config(complex_pdb_path=complex_pdb, openbpmd_script_path=script)
    wf = OpenBPMDWorkflow(cfg)

    src = tmp_path / "src"
    dst = tmp_path / "dst"
    _write(src / "a.txt", "hello")
    calls: list[dict[str, object]] = []

    def fake_copytree(*args, **kwargs):
        calls.append({"args": args, "kwargs": kwargs})
        raise shutil.Error([(str(src / "a.txt"), str(dst / "a.txt"), "[Errno 1] Operation not permitted")])

    monkeypatch.setattr(shutil, "copytree", fake_copytree)
    wf._copytree_with_metadata_fallback(src, dst)
    assert (dst / "a.txt").read_text(encoding="utf-8") == "hello"
    assert not calls


def test_live_progress_reads_actual_openmm_commented_header_and_ignores_partial_row(tmp_path):
    path = tmp_path / "sim_log.csv"
    path.write_text('#"Progress (%)","Step","Speed (ns/day)","Remaining Time"\n40.0,10000,25.5,0:15\n50.0,12')
    row = OpenBPMDWorkflow._last_simulation_row(path)
    assert row["Progress (%)"] == "40.0"
    assert row["Remaining Time"] == "0:15"
    with path.open("a") as handle:
        handle.write('500,26,0:10\n')
    assert OpenBPMDWorkflow._last_simulation_row(path)["Progress (%)"] == "50.0"

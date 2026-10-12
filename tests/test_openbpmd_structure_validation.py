"""Amber boundaries tested using generated records and fake external commands."""

import json
from pathlib import Path

import pytest

from cadd_md.openbpmd.workflow import OpenBPMDConfig, OpenBPMDWorkflow
from caddforge.core.job import JobStatus

ATOM = (
    "ATOM      1  N   ALA A   1       0.000   0.000   0.000  1.00  0.00           N\n"
)
LIGAND = (
    "HETATM    2  C1  MOL B   1       1.000   0.000   0.000  1.00  0.00           C\n"
)


def setup_workflow(tmp_path: Path, text: str) -> OpenBPMDWorkflow:
    from test_openbpmd_ligand_contract import generated_ligand

    source = tmp_path / "generated.pdb"
    source.write_text(text)
    ligand = tmp_path / "ligand.sdf"
    generated_ligand(ligand, "C")
    return OpenBPMDWorkflow(
        OpenBPMDConfig(
            complex_pdb_path=source,
            ligand_path=ligand,
            run_directory=tmp_path / "run",
            registry_path=tmp_path / "registry.sqlite",
        )
    )


def test_invalid_input_fails_before_any_external_tool_and_retains_scratch_report(
    tmp_path, monkeypatch
):
    workflow = setup_workflow(tmp_path, ATOM + ATOM + LIGAND)
    scratch = tmp_path / "scratch"
    monkeypatch.setattr(workflow, "_resolve_work_root", lambda *a, **k: scratch)
    calls = []
    monkeypatch.setattr(workflow, "_run_command", lambda *args: calls.append(args))
    result = workflow.run(workflow.prepare_job())
    assert result.status is JobStatus.FAILED
    assert not calls
    assert not scratch.exists()
    report = Path(result.paths["structure_validation"]) / "input.json"
    assert report.is_file()
    assert json.loads(report.read_text())["valid"] is False
    assert "connectivity would alias" in result.metrics["error"]


def test_ambiguous_pdb4amber_output_fails_before_antechamber_or_tleap(
    tmp_path, monkeypatch
):
    workflow = generated_workflow(tmp_path)
    prep = tmp_path / "prep"
    prep.mkdir()
    calls = []

    def run(command, *args):
        calls.append(command[0])
        assert command[0] == "pdb4amber"
        Path(command[command.index("-o") + 1]).write_text(
            ATOM + ATOM + "CONECT    1    1\n"
        )

    monkeypatch.setattr(workflow, "_run_command", run)
    with pytest.raises(ValueError, match="Duplicate atom"):
        workflow._preprocess_system(
            prep, tmp_path, tmp_path / "stdout", tmp_path / "stderr"
        )
    assert calls == ["pdb4amber"]
    report = json.loads(
        (prep / "structure_validation/pdb4amber_output.json").read_text()
    )
    assert report["valid"] is False

    assert report["atom_count"] == 2


def generated_workflow(tmp_path, state="ASH", **options):
    from test_openbpmd_real_preparation import generated_input

    complex_file, ligand_file, _ = generated_input(tmp_path, state)
    return OpenBPMDWorkflow(
        OpenBPMDConfig(
            complex_pdb_path=complex_file,
            ligand_path=ligand_file,
            lig_resname="LIG",
            run_directory=tmp_path / "run",
            registry_path=tmp_path / "registry.sqlite",
            **options,
        )
    )


def test_openbpmd_restores_recorded_disulfide_after_external_renumbering(
    tmp_path, monkeypatch
):
    from cadd_md.structure_contract import read_pdb

    workflow = generated_workflow(tmp_path, "CYX")
    prep = tmp_path / "prep"

    def run(command, *args):
        if command[0] == "pdb4amber":
            source = Path(command[command.index("-i") + 1])
            lines = []
            addresses = {}
            for line in source.read_text().splitlines():
                if line.startswith(("ATOM", "HETATM")):
                    number = addresses.setdefault(line[21:27], len(addresses) + 11)
                    line = (
                        line[:6]
                        + f"{int(line[6:11])+100:5d}"
                        + line[11:21]
                        + "Z"
                        + f"{number:4d}"
                        + line[26:]
                    )
                    lines.append(line)
                elif line.startswith("TER"):
                    lines.append("TER")
            Path(command[command.index("-o") + 1]).write_text(
                "\n".join(lines) + "\nEND\n"
            )
        else:
            assert command[0] == "antechamber"
            protein = read_pdb(prep / "protein.pdb")
            assert sum(r.name == "CYX" for r in protein.residues) == 2
            assert all(r.chain_id == "Z" for r in protein.residues)
            assert protein.cross_links
            raise RuntimeError("checked restored links")

    monkeypatch.setattr(workflow, "_run_command", run)
    with pytest.raises(RuntimeError, match="checked restored links"):
        workflow._preprocess_system(
            prep, tmp_path, tmp_path / "stdout", tmp_path / "stderr"
        )
    report = json.loads(
        (prep / "structure_validation/protein_output.links.json").read_text()
    )
    assert int(report["links"][0]["first"]["residue"]["number"]) > 10
    assert len(report["residue_mappings"]) == 2


def test_exit_zero_reduce_failure_retains_diagnostics_after_scratch_cleanup(
    tmp_path, monkeypatch
):
    workflow = generated_workflow(tmp_path, hydrogen_policy="reduce")
    scratch = tmp_path / "scratch"
    monkeypatch.setattr(workflow, "_resolve_work_root", lambda *a, **k: scratch)
    calls = []

    def run(command, cwd, stdout, stderr):
        calls.append(command[0])
        assert command[0] == "pdb4amber" and "--reduce" in command
        (cwd / "reduce_info.log").write_text("generated internal failure details")
        stderr.write_text("REDUCE returned non-zero exit status")

    monkeypatch.setattr(workflow, "_run_command", run)
    result = workflow.run(workflow.prepare_job())
    assert result.status is JobStatus.FAILED
    assert calls == ["pdb4amber"]
    assert not scratch.exists()
    prep = Path(result.paths["preparation_dir"])
    assert (
        prep / "commands/pdb4amber/reduce_info.log"
    ).read_text() == "generated internal failure details"
    assert (
        json.loads(Path(result.paths["preparation_summary"]).read_text())["status"]
        == "failed"
    )
    canonical = json.loads((tmp_path / "run/results/result_record.json").read_text())
    assert Path(canonical["paths"]["preparation_summary"]).is_file()
    assert "reduce" in result.metrics["error"].lower()


def test_diagnostic_copy_failure_does_not_delete_only_evidence(tmp_path, monkeypatch):
    workflow = setup_workflow(tmp_path, ATOM + ATOM)
    scratch = tmp_path / "scratch"
    monkeypatch.setattr(workflow, "_resolve_work_root", lambda *a, **k: scratch)
    monkeypatch.setattr(
        workflow, "_copytree_with_metadata_fallback",
        lambda *a, **k: (_ for _ in ()).throw(OSError("generated copy failure")),
    )
    result = workflow.run(workflow.prepare_job())
    assert result.status is JobStatus.FAILED
    assert scratch.is_dir()
    assert (Path(result.paths["structure_validation"]) / "input.json").is_file()


def test_incomplete_preparation_copy_preserves_source_and_failed_result(tmp_path, monkeypatch):
    workflow = setup_workflow(tmp_path, ATOM + ATOM)
    scratch = tmp_path / "scratch"
    monkeypatch.setattr(workflow, "_resolve_work_root", lambda *a, **k: scratch)
    real_copy = workflow._copytree_with_metadata_fallback

    def incomplete_copy(source, destination, *args, **kwargs):
        result = real_copy(source, destination, *args, **kwargs)
        if Path(destination).name == "preparation":
            (Path(destination) / "preparation_summary.json").unlink()
        return result

    monkeypatch.setattr(workflow, "_copytree_with_metadata_fallback", incomplete_copy)
    result = workflow.run(workflow.prepare_job())
    assert result.status is JobStatus.FAILED
    assert "Incomplete preparation copy" in result.metrics["error"]
    assert scratch.is_dir()
    assert Path(result.paths["preparation_summary"]).is_file()

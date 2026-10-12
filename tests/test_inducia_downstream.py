"""Synthetic tests for mandatory GRAND and shortlisted OpenBPMD fan-out."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import pytest
from rdkit import Chem
from rdkit.Chem import AllChem

from caddforge.core.job import JobStatus
from caddforge.core.result import Result

from cadd_md.grand.workflow import GrandConfig
from cadd_md.inducia import (
    DownstreamFanoutError,
    GninaGenerationResult,
    GninaPoseRecord,
    InduciaConfig,
    InduciaDownstreamRunner,
)
from cadd_md.inducia.runner import ChildPhaseOutcome, ChildPhaseTask
from cadd_md.openbpmd.workflow import OpenBPMDConfig


def _write_sdf(path: Path) -> Path:
    molecule = Chem.AddHs(Chem.MolFromSmiles("CCO"))
    assert AllChem.EmbedMolecule(molecule, randomSeed=91) == 0
    writer = Chem.SDWriter(str(path))
    try:
        writer.write(molecule)
    finally:
        writer.close()
    return path


def _config(
    tmp_path: Path,
    *,
    max_input_complexes: int | None,
    backend: str = "local",
) -> InduciaConfig:
    receptor = tmp_path / "receptor.pdb"
    receptor.write_text("HEADER SYNTHETIC\nEND\n", encoding="utf-8")
    query = _write_sdf(tmp_path / "query.sdf")
    template = _write_sdf(tmp_path / "template.sdf")
    return InduciaConfig(
        mode="template",
        receptor_pdb_path=receptor,
        query_ligand_sdf_path=query,
        template_ligand_sdf_path=template,
        backend=backend,
        registry_path=tmp_path / "registry.sqlite",
        job_name="parent-name",
        max_local_workers=2,
        slurm_partition="gpu",
        slurm_time="04:00:00",
        slurm_cpus_per_task=4,
        progress={"interval_seconds": 17},
        grand={"sphere_radius_angstrom": 11.5, "n_ghost_waters": 123},
        openbpmd={
            "max_input_complexes": max_input_complexes,
            "ligand_net_charge": -1,
            "nreps": 4,
            "hill_height": 0.08,
            "deposit_interval_ps": 2.0,
        },
    )


def _gnina_result(
    tmp_path: Path,
    scores: dict[str, float | None],
) -> GninaGenerationResult:
    poses: list[GninaPoseRecord] = []
    for index, (pose_id, score) in enumerate(scores.items(), start=1):
        complex_pdb = tmp_path / f"{pose_id}_complex.pdb"
        protein_pdb = tmp_path / f"{pose_id}_protein.pdb"
        ligand_sdf = tmp_path / f"{pose_id}_ligand.sdf"
        complex_pdb.write_text("END\n", encoding="utf-8")
        protein_pdb.write_text("END\n", encoding="utf-8")
        _write_sdf(ligand_sdf)
        poses.append(
            GninaPoseRecord(
                pose_id=pose_id,
                mode="template",
                gnina_pose_rank=index,
                gnina_job_id=f"gnina-{index}",
                complex_pdb=complex_pdb,
                protein_pdb=protein_pdb,
                ligand_sdf=ligand_sdf,
                cnn_score=score,
            )
        )
    manifest = tmp_path / "gnina_manifest.csv"
    manifest.write_text("pose_id\n", encoding="utf-8")
    return GninaGenerationResult(
        poses=tuple(poses), failures=(), manifest_path=manifest
    )


def _grand_result(tmp_path: Path, pose_id: str) -> Result:
    output = tmp_path / "grand-results" / pose_id
    output.mkdir(parents=True, exist_ok=True)
    complex_pdb = output / "representative_pocket_complex.pdb"
    pocket_manifest = output / "pocket.hydration.json"
    pocket_manifest.write_text("{}")
    protein_pdb = output / "representative_protein.pdb"
    ligand_sdf = output / "representative_ligand.sdf"
    complex_pdb.write_text("END\n", encoding="utf-8")
    protein_pdb.write_text("END\n", encoding="utf-8")
    _write_sdf(ligand_sdf)
    return Result(
        job_id=f"grand-{pose_id}",
        tool_name="grand",
        status=JobStatus.COMPLETED,
        paths={
            "representative_pocket_complex": complex_pdb,
            "pocket_manifest": pocket_manifest,
            "representative_protein": protein_pdb,
            "representative_ligand": ligand_sdf,
        },
    )


def _openbpmd_result(pose_id: str, comp_score: Any = 1.0) -> Result:
    return Result(
        job_id=f"openbpmd-{pose_id}",
        tool_name="openbpmd",
        status=JobStatus.COMPLETED,
        metrics={
            "comp_score": comp_score,
            "pose_score": 0.7,
            "contact_score": 0.3,
        },
    )


def test_legacy_grand_result_cannot_fall_back_to_bulk_complex(tmp_path):
    generated = _gnina_result(tmp_path, {"pose-a": 0.9})
    grand = _grand_result(tmp_path, "pose-a")
    grand.paths["representative_complex"] = grand.paths.pop("representative_pocket_complex")
    runner = _FakePhaseRunner([{"pose-a": grand}])
    with pytest.raises(DownstreamFanoutError) as error:
        InduciaDownstreamRunner(_config(tmp_path, max_input_complexes=None), phase_runner=runner).run(generated, tmp_path / "downstream")
    assert len(runner.calls) == 1
    assert "representative_pocket_complex" in str(error.value.result.records[0].failure_message)


class _FakePhaseRunner:
    def __init__(self, phase_results: list[dict[str, Result | str]]):
        self.phase_results = phase_results
        self.calls: list[tuple[ChildPhaseTask, ...]] = []
        self.events: list[str] = []

    def run_phase(
        self,
        tasks: list[ChildPhaseTask],
    ) -> tuple[ChildPhaseOutcome, ...]:
        phase_index = len(self.calls)
        self.calls.append(tuple(tasks))
        phase_name = "grand" if phase_index == 0 else "openbpmd"
        self.events.append(phase_name)
        results = self.phase_results[phase_index]
        outcomes: list[ChildPhaseOutcome] = []
        for task in reversed(tasks):
            value = results[task.pose_id]
            job_id = f"{phase_name}-{task.pose_id}"
            if isinstance(value, str):
                outcomes.append(
                    ChildPhaseOutcome(
                        pose_id=task.pose_id,
                        job_id=job_id,
                        status=JobStatus.FAILED,
                        error=value,
                    )
                )
            else:
                outcomes.append(
                    ChildPhaseOutcome(
                        pose_id=task.pose_id,
                        job_id=job_id,
                        status=value.status,
                        result=value,
                    )
                )
        return tuple(outcomes)


def test_grand_precedes_openbpmd_and_shortlist_uses_descending_cnnscore(
    tmp_path: Path,
) -> None:
    scores = {
        "pose-b": 0.9,
        "pose-a": 0.9,
        "pose-c": 0.8,
        "pose-invalid": None,
    }
    grand_results = {pose_id: _grand_result(tmp_path, pose_id) for pose_id in scores}
    openbpmd_results = {
        "pose-a": _openbpmd_result("pose-a", 1.1),
        "pose-b": "synthetic OpenBPMD failure",
    }
    phase_runner = _FakePhaseRunner([grand_results, openbpmd_results])

    result = InduciaDownstreamRunner(
        _config(tmp_path, max_input_complexes=2),
        phase_runner=phase_runner,
    ).run(_gnina_result(tmp_path, scores), tmp_path / "downstream")

    assert phase_runner.events == ["grand", "openbpmd"]
    assert [task.pose_id for task in phase_runner.calls[0]] == list(scores)
    assert [task.pose_id for task in phase_runner.calls[1]] == ["pose-a", "pose-b"]
    by_id = {record.pose.pose_id: record for record in result.records}
    assert by_id["pose-a"].cnnscore_rank == 1
    assert by_id["pose-b"].cnnscore_rank == 2
    assert by_id["pose-c"].cnnscore_rank == 3
    assert by_id["pose-c"].selection_status == "not_selected"
    assert by_id["pose-c"].failure_stage is None
    assert by_id["pose-invalid"].selection_status == "failed"
    assert by_id["pose-invalid"].failure_stage == "cnnscore_validation"
    assert by_id["pose-a"].openbpmd_status == "completed"
    assert by_id["pose-b"].openbpmd_status == "failed"
    assert result.scored == (by_id["pose-a"],)


def test_protein_chemistry_records_follow_both_child_boundaries(tmp_path):
    from dataclasses import replace

    generated = _gnina_result(tmp_path, {"pose-a": 0.9})
    incoming = {}
    outgoing = {}
    for key in ("protein_states", "protein_links"):
        incoming[key] = tmp_path / f"docked_{key}.json"
        outgoing[key] = tmp_path / f"hydrated_{key}.json"
        incoming[key].write_text("{}")
        outgoing[key].write_text("{}")
    pose = replace(
        generated.poses[0],
        protein_states_path=incoming["protein_states"],
        protein_links_path=incoming["protein_links"],
    )
    generated = replace(generated, poses=(pose,))
    grand = _grand_result(tmp_path, "pose-a")
    grand.paths.update(outgoing)
    phase_runner = _FakePhaseRunner(
        [{"pose-a": grand}, {"pose-a": _openbpmd_result("pose-a")}]
    )
    result = InduciaDownstreamRunner(
        _config(tmp_path, max_input_complexes=None), phase_runner=phase_runner
    ).run(generated, tmp_path / "downstream")
    assert (
        phase_runner.calls[0][0].config.protein_states_path
        == incoming["protein_states"]
    )
    assert (
        phase_runner.calls[1][0].config.protein_states_path
        == outgoing["protein_states"]
    )
    assert (
        phase_runner.calls[1][0].config.protein_links_path == outgoing["protein_links"]
    )
    assert result.records[0].hydrated_protein_states_path == outgoing["protein_states"]


@pytest.mark.parametrize("limit", [None, 10])
def test_none_or_oversized_limit_selects_every_valid_survivor(
    tmp_path: Path,
    limit: int | None,
) -> None:
    scores = {"pose-c": 0.7, "pose-a": 0.9, "pose-b": 0.8}
    grand_results = {pose_id: _grand_result(tmp_path, pose_id) for pose_id in scores}
    openbpmd_results = {
        pose_id: _openbpmd_result(pose_id, index + 0.5)
        for index, pose_id in enumerate(scores)
    }
    phase_runner = _FakePhaseRunner([grand_results, openbpmd_results])

    result = InduciaDownstreamRunner(
        _config(tmp_path, max_input_complexes=limit),
        phase_runner=phase_runner,
    ).run(_gnina_result(tmp_path, scores), tmp_path / "downstream")

    assert [task.pose_id for task in phase_runner.calls[1]] == [
        "pose-a",
        "pose-b",
        "pose-c",
    ]
    assert all(record.selected_for_openbpmd for record in result.records)


def test_child_configs_forward_scientific_backend_and_parent_provenance(
    tmp_path: Path,
) -> None:
    scores = {"pose-a": 0.9}
    phase_runner = _FakePhaseRunner(
        [
            {"pose-a": _grand_result(tmp_path, "pose-a")},
            {"pose-a": _openbpmd_result("pose-a")},
        ]
    )
    config = _config(tmp_path, max_input_complexes=None, backend="slurm")
    gnina_result = _gnina_result(tmp_path, scores)

    InduciaDownstreamRunner(config, phase_runner=phase_runner).run(
        gnina_result,
        tmp_path / "downstream",
    )

    grand_config = phase_runner.calls[0][0].config
    openbpmd_config = phase_runner.calls[1][0].config
    assert isinstance(grand_config, GrandConfig)
    assert grand_config.complex_pdb_path == gnina_result.poses[0].complex_pdb.resolve()
    assert (
        grand_config.ligand_template_sdf == gnina_result.poses[0].ligand_sdf.resolve()
    )
    assert grand_config.ligand_template_sdf != config.query_ligand_sdf_path
    assert grand_config.sphere_radius_angstrom == 11.5
    assert grand_config.n_ghost_waters == 123
    assert grand_config.backend == "slurm"
    assert grand_config.registry_path == config.registry_path
    assert grand_config.slurm_partition == "gpu"
    assert grand_config.slurm_time == "04:00:00"
    assert grand_config.slurm_cpus_per_task == 4
    assert grand_config.job_name == "parent-name-grand-pose-a"
    assert grand_config.log_sync_interval_seconds == 17
    assert isinstance(openbpmd_config, OpenBPMDConfig)
    assert (
        openbpmd_config.complex_pdb_path
        == Path(
            grand_results_path(tmp_path, "pose-a", "representative_pocket_complex.pdb")
        ).resolve()
    )
    assert openbpmd_config.input_system_kind == "pocket_hydrated"
    assert openbpmd_config.structure_manifest_path.is_file()
    assert openbpmd_config.ligand_path.is_file()
    assert openbpmd_config.hydrogen_policy == "preserve"
    assert openbpmd_config.solvent_padding_angstrom == config.openbpmd.solvent_padding_angstrom
    assert openbpmd_config.ionic_strength_molar == config.grand.ionic_strength_molar
    assert openbpmd_config.ligand_net_charge == -1
    assert openbpmd_config.nreps == 4
    assert openbpmd_config.hill_height == 0.08
    assert openbpmd_config.deposit_interval_ps == 2.0
    assert openbpmd_config.log_sync_interval_seconds == 17
    assert openbpmd_config.backend == "slurm"
    assert openbpmd_config.job_name == "parent-name-openbpmd-pose-a"


def grand_results_path(tmp_path: Path, pose_id: str, filename: str) -> Path:
    return tmp_path / "grand-results" / pose_id / filename


def test_grand_failure_keeps_siblings_and_preserves_failure_provenance(
    tmp_path: Path,
) -> None:
    scores = {"pose-a": 0.9, "pose-b": 0.8}
    phase_runner = _FakePhaseRunner(
        [
            {
                "pose-a": _grand_result(tmp_path, "pose-a"),
                "pose-b": "synthetic GRAND failure",
            },
            {"pose-a": _openbpmd_result("pose-a")},
        ]
    )

    result = InduciaDownstreamRunner(
        _config(tmp_path, max_input_complexes=None),
        phase_runner=phase_runner,
    ).run(_gnina_result(tmp_path, scores), tmp_path / "downstream")

    by_id = {record.pose.pose_id: record for record in result.records}
    assert by_id["pose-b"].grand_status == "failed"
    assert by_id["pose-b"].grand_job_id == "grand-pose-b"
    assert by_id["pose-b"].failure_stage == "grand"
    assert by_id["pose-b"].failure_message == "synthetic GRAND failure"
    assert by_id["pose-a"].openbpmd_status == "completed"


@pytest.mark.parametrize(
    "invalid_score",
    [None, "not-a-number", math.nan, math.inf, -math.inf],
)
def test_invalid_cnnscore_prevents_openbpmd_submission_and_fails_clearly(
    tmp_path: Path,
    invalid_score: object,
) -> None:
    scores = {"pose-invalid": invalid_score}  # type: ignore[dict-item]
    phase_runner = _FakePhaseRunner(
        [{"pose-invalid": _grand_result(tmp_path, "pose-invalid")}]
    )

    with pytest.raises(DownstreamFanoutError, match="finite GNINA CNNscore") as error:
        InduciaDownstreamRunner(
            _config(tmp_path, max_input_complexes=None),
            phase_runner=phase_runner,
        ).run(_gnina_result(tmp_path, scores), tmp_path / "downstream")

    assert len(phase_runner.calls) == 1
    record = error.value.result.records[0]
    assert record.grand_status == "completed"
    assert record.selection_status == "failed"
    assert record.failure_stage == "cnnscore_validation"
    assert record.grand_job_id == "grand-pose-invalid"
    assert error.value.manifest_path.is_file()


def test_all_grand_failures_stop_before_openbpmd_with_partial_manifest(
    tmp_path: Path,
) -> None:
    scores = {"pose-a": 0.9, "pose-b": 0.8}
    phase_runner = _FakePhaseRunner([{pose_id: "GRAND failed" for pose_id in scores}])

    with pytest.raises(DownstreamFanoutError, match="Every mandatory GRAND") as error:
        InduciaDownstreamRunner(
            _config(tmp_path, max_input_complexes=None),
            phase_runner=phase_runner,
        ).run(_gnina_result(tmp_path, scores), tmp_path / "downstream")

    assert len(phase_runner.calls) == 1
    assert error.value.manifest_path.is_file()
    assert all(record.grand_status == "failed" for record in error.value.result.records)


def test_invalid_compscore_fails_only_that_pose(tmp_path: Path) -> None:
    scores = {"pose-a": 0.9, "pose-b": 0.8}
    grand_results = {pose_id: _grand_result(tmp_path, pose_id) for pose_id in scores}
    phase_runner = _FakePhaseRunner(
        [
            grand_results,
            {
                "pose-a": _openbpmd_result("pose-a", math.nan),
                "pose-b": _openbpmd_result("pose-b", 1.5),
            },
        ]
    )

    result = InduciaDownstreamRunner(
        _config(tmp_path, max_input_complexes=None),
        phase_runner=phase_runner,
    ).run(_gnina_result(tmp_path, scores), tmp_path / "downstream")

    by_id = {record.pose.pose_id: record for record in result.records}
    assert by_id["pose-a"].openbpmd_status == "failed"
    assert by_id["pose-a"].failure_stage == "openbpmd_scoring"
    assert by_id["pose-b"].openbpmd_status == "completed"
    assert result.scored == (by_id["pose-b"],)


def test_no_finite_compscore_fails_with_complete_child_provenance(
    tmp_path: Path,
) -> None:
    scores = {"pose-a": 0.9, "pose-b": 0.8}
    grand_results = {pose_id: _grand_result(tmp_path, pose_id) for pose_id in scores}
    phase_runner = _FakePhaseRunner(
        [
            grand_results,
            {
                "pose-a": _openbpmd_result("pose-a", "not-a-number"),
                "pose-b": _openbpmd_result("pose-b", math.inf),
            },
        ]
    )

    with pytest.raises(DownstreamFanoutError, match="Every selected OpenBPMD") as error:
        InduciaDownstreamRunner(
            _config(tmp_path, max_input_complexes=None),
            phase_runner=phase_runner,
        ).run(_gnina_result(tmp_path, scores), tmp_path / "downstream")

    assert error.value.manifest_path.is_file()
    assert all(
        record.failure_stage == "openbpmd_scoring"
        for record in error.value.result.records
    )
    assert {record.openbpmd_job_id for record in error.value.result.records} == {
        "openbpmd-pose-a",
        "openbpmd-pose-b",
    }


def test_missing_documented_grand_artifact_fails_only_that_pose(tmp_path: Path) -> None:
    scores = {"pose-a": 0.9, "pose-b": 0.8}
    incomplete = _grand_result(tmp_path, "pose-a")
    incomplete.paths.pop("representative_ligand")
    phase_runner = _FakePhaseRunner(
        [
            {
                "pose-a": incomplete,
                "pose-b": _grand_result(tmp_path, "pose-b"),
            },
            {"pose-b": _openbpmd_result("pose-b")},
        ]
    )

    result = InduciaDownstreamRunner(
        _config(tmp_path, max_input_complexes=None),
        phase_runner=phase_runner,
    ).run(_gnina_result(tmp_path, scores), tmp_path / "downstream")

    by_id = {record.pose.pose_id: record for record in result.records}
    assert by_id["pose-a"].failure_stage == "grand_artifacts"
    assert "representative_ligand" in str(by_id["pose-a"].failure_message)
    assert by_id["pose-a"].grand_job_id == "grand-pose-a"
    assert by_id["pose-b"].openbpmd_status == "completed"

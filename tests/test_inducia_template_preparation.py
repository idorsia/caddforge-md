"""Tests for fixed-weight PheSA template-pose preparation orchestration."""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Any

import pytest
from rdkit import Chem
from rdkit.Chem import AllChem
from rdkit.Geometry import Point3D

from caddforge.core.job import Job, JobStatus
from caddforge.core.result import Result

from cadd_md.inducia import (
    PHESA_PP_WEIGHTS,
    InduciaConfig,
    InduciaWorkflow,
    TemplatePosePreparer,
    TemplatePoseRecord,
    TemplatePoseStatus,
    TemplatePreparationError,
    template_pose_id,
)
from cadd_md.inducia import template as template_module
from cadd_md.inducia.runner import ChildPhaseOutcome, ChildPhaseTask


def _write_sdf(
    path: Path,
    *,
    offset: float = 0.0,
    add_hydrogens: bool = True,
) -> Path:
    molecule = Chem.MolFromSmiles("CCO")
    assert molecule is not None
    if add_hydrogens:
        molecule = Chem.AddHs(molecule)
        assert AllChem.EmbedMolecule(molecule, randomSeed=42) == 0
        conformer = molecule.GetConformer()
        for atom_index in range(molecule.GetNumAtoms()):
            point = conformer.GetAtomPosition(atom_index)
            conformer.SetAtomPosition(
                atom_index,
                Point3D(point.x + offset, point.y, point.z),
            )
    else:
        conformer = Chem.Conformer(molecule.GetNumAtoms())
        conformer.Set3D(True)
        for atom_index in range(molecule.GetNumAtoms()):
            conformer.SetAtomPosition(
                atom_index, Point3D(offset + atom_index * 1.4, 0.0, 0.0)
            )
        molecule.AddConformer(conformer)
    writer = Chem.SDWriter(str(path))
    try:
        writer.write(molecule)
    finally:
        writer.close()
    return path


def _pdb_atom(x: float, *, chain: str = "A", residue_number: int = 42) -> str:
    return (
        f"ATOM  {residue_number:>5} {'CA':<4} {'SER':>3} {chain:1}{residue_number:>4}    "
        f"{x:>8.3f}{0.0:>8.3f}{0.0:>8.3f}{1.0:>6.2f}{0.0:>6.2f}          {'C':>2}\n"
    )


def _config(tmp_path: Path) -> InduciaConfig:
    receptor = tmp_path / "receptor.pdb"
    receptor.write_text(_pdb_atom(0.0) + "END\n", encoding="utf-8")
    return InduciaConfig(
        mode="template",
        receptor_pdb_path=receptor,
        query_ligand_sdf_path=_write_sdf(tmp_path / "query.sdf"),
        template_ligand_sdf_path=_write_sdf(tmp_path / "template.sdf"),
        run_directory=tmp_path / "run",
        registry_path=tmp_path / "registry.sqlite",
    )


def _aligned_record(
    tmp_path: Path, weight: float, *, offset: float = 0.0
) -> TemplatePoseRecord:
    pose_id = template_pose_id(weight)
    return TemplatePoseRecord(
        pose_id=pose_id,
        pp_weight=weight,
        status=TemplatePoseStatus.ALIGNED,
        phesa_job_id=f"job-{pose_id}",
        aligned_ligand_sdf=_write_sdf(
            tmp_path / f"{pose_id}.sdf",
            offset=offset,
            add_hydrogens=False,
        ),
        total_similarity=1.0 - weight / 10,
        pharmacophore_similarity=weight,
        shape_similarity=1.0 - weight,
    )


def test_all_fixed_weights_are_scheduled_and_partial_failures_survive(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config = _config(tmp_path)
    preparer = TemplatePosePreparer(config)
    scheduled: list[float] = []

    def fake_alignment(weight: float, phesa_root: Path) -> TemplatePoseRecord:
        del phesa_root
        scheduled.append(weight)
        if weight in {0.1, 0.2}:
            return TemplatePoseRecord(
                pose_id=template_pose_id(weight),
                pp_weight=weight,
                status=TemplatePoseStatus.PHESA_FAILED,
                failure_stage="phesa",
                failure_message="synthetic failure",
            )
        return _aligned_record(tmp_path, weight)

    monkeypatch.setattr(
        preparer,
        "_run_all_phesa_alignments",
        lambda phesa_root: tuple(
            fake_alignment(weight, phesa_root) for weight in PHESA_PP_WEIGHTS
        ),
    )

    result = preparer.prepare(tmp_path / "template_stage")

    assert tuple(scheduled) == PHESA_PP_WEIGHTS
    assert len(result.records) == 21
    assert (
        sum(
            record.status is TemplatePoseStatus.PHESA_FAILED
            for record in result.records
        )
        == 2
    )
    assert len(result.representatives) == 1
    assert result.representatives[0].clashing_residues == ("A:42",)
    assert result.representatives[0].flexible_residues == ("A:42",)
    assert result.alignment_manifest_path.is_file()
    assert result.manifest_path.is_file()
    with result.manifest_path.open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    retained_row = next(row for row in rows if row["status"] == "retained")
    assert retained_row["pp_weight"] == "0"
    assert retained_row["total_similarity"] == "1"
    assert retained_row["cluster_id"] == "cluster-0001"
    assert retained_row["cluster_representative"] == "True"
    assert retained_row["clashing_residues"] == "A:42"
    assert retained_row["flexible_residues"] == "A:42"


def test_zero_successes_fail_clearly_after_writing_provenance(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    preparer = TemplatePosePreparer(_config(tmp_path))

    def failed_alignment(weight: float, phesa_root: Path) -> TemplatePoseRecord:
        del phesa_root
        return TemplatePoseRecord(
            pose_id=template_pose_id(weight),
            pp_weight=weight,
            status=TemplatePoseStatus.PHESA_FAILED,
            failure_stage="phesa",
            failure_message="synthetic failure",
        )

    monkeypatch.setattr(
        preparer,
        "_run_all_phesa_alignments",
        lambda phesa_root: tuple(
            failed_alignment(weight, phesa_root) for weight in PHESA_PP_WEIGHTS
        ),
    )

    with pytest.raises(
        TemplatePreparationError, match="All 21 fixed-weight PheSA alignments failed"
    ) as exc_info:
        preparer.prepare(tmp_path / "template_stage")

    assert exc_info.value.manifest_path.is_file()
    with exc_info.value.manifest_path.open(encoding="utf-8", newline="") as handle:
        assert len(list(csv.DictReader(handle))) == 21


def test_one_alignment_uses_public_phesa_config_and_workflow(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config = _config(tmp_path)
    captured_configs: list[Any] = []

    class FakePhesaWorkflow:
        def __init__(self, phesa_config):
            self.config = phesa_config
            captured_configs.append(phesa_config)

        def prepare_job(self) -> Job:
            return Job(
                id="phesa-child-job",
                tool_name="phesa",
                run_directory=Path(self.config.run_directory),
            )

        def run(self, job: Job) -> Result:
            results_dir = Path(job.run_directory) / "results"
            results_dir.mkdir(parents=True, exist_ok=True)
            aligned = _write_sdf(results_dir / "aligned.sdf", add_hydrogens=False)
            manifest = results_dir / "manifest.csv"
            with manifest.open("w", encoding="utf-8", newline="") as handle:
                writer = csv.DictWriter(
                    handle,
                    fieldnames=[
                        "aligned_candidate_sdf",
                        "total_similarity",
                        "pharmacophore_similarity",
                        "shape_similarity",
                        "volume_contribution",
                    ],
                )
                writer.writeheader()
                writer.writerow(
                    {
                        "aligned_candidate_sdf": aligned,
                        "total_similarity": 0.9,
                        "pharmacophore_similarity": 0.8,
                        "shape_similarity": 0.7,
                        "volume_contribution": 0.6,
                    }
                )
            return Result(
                job_id=job.id,
                tool_name="phesa",
                status=JobStatus.COMPLETED,
                paths={"aligned_manifest_csv": manifest},
            )

    monkeypatch.setattr(template_module, "PhesaWorkflow", FakePhesaWorkflow)
    record = TemplatePosePreparer(config)._run_phesa_alignment(0.35, tmp_path / "phesa")

    assert record.status is TemplatePoseStatus.ALIGNED
    assert record.phesa_job_id == "phesa-child-job"
    assert record.total_similarity == pytest.approx(0.9)
    assert len(captured_configs) == 1
    assert captured_configs[0].reference_sdf == config.template_ligand_sdf_path
    assert captured_configs[0].candidate_sdf_files == [config.query_ligand_sdf_path]
    assert captured_configs[0].pp_weight == pytest.approx(0.35)
    assert captured_configs[0].max_confs == config.phesa.max_confs
    assert captured_configs[0].backend == config.backend
    assert captured_configs[0].job_name.endswith("-phesa-template-w035")


def test_clash_failure_is_isolated_to_one_cluster_representative(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config = _config(tmp_path)
    config.receptor_pdb_path.write_text(
        _pdb_atom(0.0, chain="")
        + _pdb_atom(10.0, chain="A", residue_number=9)
        + "END\n",
        encoding="utf-8",
    )
    preparer = TemplatePosePreparer(config)

    def alignment(weight: float, phesa_root: Path) -> TemplatePoseRecord:
        del phesa_root
        if weight == 0.0:
            return _aligned_record(tmp_path, weight, offset=0.0)
        if weight == 0.05:
            return _aligned_record(tmp_path, weight, offset=10.0)
        return TemplatePoseRecord(
            pose_id=template_pose_id(weight),
            pp_weight=weight,
            status=TemplatePoseStatus.PHESA_FAILED,
            failure_stage="phesa",
            failure_message="synthetic failure",
        )

    monkeypatch.setattr(
        preparer,
        "_run_all_phesa_alignments",
        lambda phesa_root: tuple(
            alignment(weight, phesa_root) for weight in PHESA_PP_WEIGHTS
        ),
    )

    result = preparer.prepare(tmp_path / "template_stage")

    assert [record.pose_id for record in result.representatives] == ["template-w005"]
    failed = next(
        record for record in result.records if record.pose_id == "template-w000"
    )
    assert failed.status is TemplatePoseStatus.CLASH_FAILED
    assert failed.failure_stage == "clash_detection"
    assert "blank chain ID" in str(failed.failure_message)
    assert result.representatives[0].flexible_residues == ("A:9",)


def test_workflow_exposes_template_preparation_and_rejects_auto_mode(
    tmp_path: Path,
) -> None:
    template_workflow = InduciaWorkflow(_config(tmp_path))
    assert callable(template_workflow.prepare_template_poses)

    auto_dir = tmp_path / "auto"
    auto_dir.mkdir()
    receptor = auto_dir / "receptor.pdb"
    receptor.write_text(_pdb_atom(20.0) + "END\n", encoding="utf-8")
    auto_config = InduciaConfig(
        mode="auto",
        receptor_pdb_path=receptor,
        query_ligand_sdf_path=_write_sdf(auto_dir / "query.sdf"),
        box_center=(0.0, 0.0, 0.0),
        box_size=(20.0, 20.0, 20.0),
    )

    with pytest.raises(ValueError, match="only in template mode"):
        InduciaWorkflow(auto_config).prepare_template_poses(tmp_path / "stage")


def test_all_phesa_children_use_one_backend_aware_phase(tmp_path: Path) -> None:
    config = _config(tmp_path)
    config.backend = "slurm"

    class CapturingRunner:
        def __init__(self) -> None:
            self.calls: list[tuple[ChildPhaseTask, ...]] = []

        def run_phase(
            self,
            tasks: list[ChildPhaseTask],
        ) -> tuple[ChildPhaseOutcome, ...]:
            self.calls.append(tuple(tasks))
            return tuple(
                ChildPhaseOutcome(
                    pose_id=task.pose_id,
                    job_id=f"job-{task.pose_id}",
                    status=JobStatus.FAILED,
                    error="synthetic",
                )
                for task in tasks
            )

    runner = CapturingRunner()
    records = TemplatePosePreparer(
        config,
        phase_runner=runner,  # type: ignore[arg-type]
    )._run_all_phesa_alignments(tmp_path / "phesa")

    assert len(runner.calls) == 1
    tasks = runner.calls[0]
    assert len(tasks) == 21
    assert tuple(task.config.pp_weight for task in tasks) == PHESA_PP_WEIGHTS
    assert all(task.config.backend == "slurm" for task in tasks)
    assert all(task.config.registry_path == config.registry_path for task in tasks)
    assert all(record.status is TemplatePoseStatus.PHESA_FAILED for record in records)

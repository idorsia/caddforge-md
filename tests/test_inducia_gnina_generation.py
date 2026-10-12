"""Synthetic Milestone 3 tests for Inducia GNINA pose generation."""

from __future__ import annotations

import csv
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest
from rdkit import Chem
from rdkit.Chem import AllChem

from cadd_docking.gnina import write_manifest as write_complex_manifest
from caddforge.core.job import Job, JobStatus
from caddforge.core.result import Result

import cadd_md.inducia.docking as docking_module
from cadd_md.inducia import (
    GninaGenerationError,
    GninaPoseGenerator,
    InduciaConfig,
    TemplatePoseRecord,
    TemplatePoseStatus,
    TemplatePreparationResult,
)
from cadd_md.inducia.runner import ChildPhaseOutcome, ChildPhaseTask


def _write_sdf(path: Path, *, name: str = "synthetic") -> Path:
    molecule = Chem.AddHs(Chem.MolFromSmiles("CCO"))
    assert AllChem.EmbedMolecule(molecule, randomSeed=73) == 0
    molecule.SetProp("_Name", name)
    writer = Chem.SDWriter(str(path))
    try:
        writer.write(molecule)
    finally:
        writer.close()
    return path


def _inputs(tmp_path: Path) -> tuple[Path, Path, Path, Path]:
    receptor = tmp_path / "receptor.pdb"
    receptor.write_text(_receptor_atom() + "END\n", encoding="utf-8")
    return (
        receptor,
        _write_sdf(tmp_path / "query.sdf", name="query"),
        _write_sdf(tmp_path / "template.sdf", name="template"),
        _write_sdf(tmp_path / "autobox.sdf", name="autobox"),
    )


def _receptor_atom(
    serial: int = 1,
    residue: int = 42,
    name: str = "CB",
    resname: str = "SER",
    x: float = 0.0,
) -> str:
    element = "S" if name == "SG" else "C"
    return (
        f"ATOM  {serial:5d} {name:>4} {resname:>3} A{residue:4d}    "
        f"{x:8.3f}{0.:8.3f}{0.:8.3f}{1.:6.2f}{0.:6.2f}          {element:>2}  \n"
    )


def _template_config(tmp_path: Path) -> InduciaConfig:
    receptor, query, template, _autobox = _inputs(tmp_path)
    return InduciaConfig(
        mode="template",
        receptor_pdb_path=receptor,
        query_ligand_sdf_path=query,
        template_ligand_sdf_path=template,
        registry_path=tmp_path / "registry.sqlite",
        job_name="synthetic-inducia",
    )


def _auto_config(tmp_path: Path, *, autobox: bool = False) -> InduciaConfig:
    receptor, query, _template, autobox_ligand = _inputs(tmp_path)
    box: dict[str, Any]
    if autobox:
        box = {"autobox_ligand_path": autobox_ligand}
    else:
        box = {
            "box_center": (1.0, 2.0, 3.0),
            "box_size": (20.0, 21.0, 22.0),
        }
    return InduciaConfig(
        mode="auto",
        receptor_pdb_path=receptor,
        query_ligand_sdf_path=query,
        registry_path=tmp_path / "registry.sqlite",
        job_name="synthetic-inducia",
        gnina={
            "auto_flex_radius_angstrom": 4.25,
            "auto_max_flexible_residues": 7,
            "num_modes": 3,
        },
        **box,
    )


def _preparation(
    tmp_path: Path, *, include_rigid: bool = True
) -> TemplatePreparationResult:
    aligned = _write_sdf(tmp_path / "aligned.sdf", name="aligned")
    flexible = TemplatePoseRecord(
        pose_id="template-w025",
        pp_weight=0.25,
        status=TemplatePoseStatus.RETAINED,
        aligned_ligand_sdf=aligned,
        total_similarity=0.91,
        cluster_id="cluster-0001",
        cluster_size=2,
        is_cluster_representative=True,
        clashing_residues=("A:42",),
        flexible_residues=("A:42",),
    )
    representatives = [flexible]
    if include_rigid:
        representatives.append(
            replace(
                flexible,
                pose_id="template-w075",
                pp_weight=0.75,
                cluster_id="cluster-0002",
                cluster_size=1,
                clashing_residues=(),
                flexible_residues=(),
            )
        )
    manifest = tmp_path / "template_manifest.csv"
    manifest.write_text("pose_id\n", encoding="utf-8")
    return TemplatePreparationResult(
        records=tuple(representatives),
        representatives=tuple(representatives),
        alignment_manifest_path=manifest,
        manifest_path=manifest,
    )


class _FakeGninaWorkflow:
    configs: list[Any] = []
    omit_flexible_manifest = False
    fail_on_flexres: set[tuple[str, ...]] = set()
    damage_links = False

    def __init__(self, config: Any):
        self.config = config
        self.configs.append(config)
        self.index = len(self.configs)

    def prepare_job(self) -> Job:
        run_dir = Path(self.config.run_directory)
        run_dir.mkdir(parents=True, exist_ok=True)
        return Job(
            id=f"gnina-{self.index:04d}",
            tool_name="gnina",
            run_directory=run_dir,
        )

    def run(self, job: Job) -> Result:
        if tuple(self.config.flexres) in self.fail_on_flexres:
            return Result(
                job_id=job.id,
                tool_name="gnina",
                status=JobStatus.FAILED,
                extra={"error": "synthetic child failure"},
            )
        results_dir = Path(job.run_directory) / "results"
        results_dir.mkdir(parents=True, exist_ok=True)
        if self.config.flexres or self.config.flexdist_ligand_path is not None:
            rows = [
                _complex_row(results_dir, rank)
                for rank in range(1, int(self.config.num_modes or 1) + 1)
            ]
            for row in rows:
                for field in ("complex_file", "protein_file"):
                    content = Path(self.config.receptor_path).read_text()
                    if self.damage_links is True or (
                        self.damage_links and int(row["pose_rank"]) == self.damage_links
                    ):
                        content = content.replace("   2.030", "   3.700")
                    Path(row[field]).write_text(content)
            manifest = results_dir / "flexible_complexes_manifest.csv"
            write_complex_manifest(manifest, rows)
            paths = (
                {}
                if self.omit_flexible_manifest
                else {"flexible_complexes_manifest_csv": manifest}
            )
        else:
            pose_file = _write_sdf(results_dir / "poses.sdf", name="rigid-pose")
            scores = results_dir / "best_scores.csv"
            with scores.open("w", encoding="utf-8", newline="") as handle:
                writer = csv.DictWriter(
                    handle,
                    fieldnames=["ligand", "pose_file", "best_score"],
                )
                writer.writeheader()
                writer.writerow(
                    {"ligand": "query", "pose_file": pose_file, "best_score": -7.0}
                )
            paths = {"best_scores_csv": scores}
        return Result(
            job_id=job.id,
            tool_name="gnina",
            status=JobStatus.COMPLETED,
            paths=paths,
        )


def _complex_row(directory: Path, rank: int) -> dict[str, Any]:
    directory.mkdir(parents=True, exist_ok=True)
    complex_pdb = directory / f"pose_{rank}_complex.pdb"
    protein_pdb = directory / f"pose_{rank}_protein.pdb"
    ligand_sdf = directory / f"pose_{rank}_ligand.sdf"
    complex_pdb.write_text(_receptor_atom() + "END\n", encoding="utf-8")
    protein_pdb.write_text(_receptor_atom() + "END\n", encoding="utf-8")
    _write_sdf(ligand_sdf, name=f"pose-{rank}")
    return {
        "ligand": "query",
        "pose_rank": rank,
        "pose_file": "unused.sdf",
        "flex_pose_file": "unused.pdbqt",
        "complex_file": complex_pdb,
        "protein_file": protein_pdb,
        "ligand_pose_file": ligand_sdf,
        "minimizedAffinity": -7.0 - rank / 10,
        "CNNscore": 0.9 - rank / 10,
        "CNNaffinity": 6.0 + rank / 10,
        "CNN_VS": 0.5,
        "CNNaffinity_variance": 0.1,
        "status": "completed",
        "message": "",
    }


@pytest.fixture(autouse=True)
def _reset_fake_workflow(monkeypatch: pytest.MonkeyPatch) -> None:
    _FakeGninaWorkflow.configs = []
    _FakeGninaWorkflow.omit_flexible_manifest = False
    _FakeGninaWorkflow.fail_on_flexres = set()
    _FakeGninaWorkflow.damage_links = False
    monkeypatch.setattr(docking_module, "GninaWorkflow", _FakeGninaWorkflow)


def _two_bridges(path: Path, *, free: bool = True) -> None:
    xs = [0.0, 2.03, 10.0, 12.03] + ([30.0] if free else [])
    path.write_text(
        "".join(_receptor_atom(i + 1, i + 1, "SG", "CYS", x) for i, x in enumerate(xs))
        + "END\n"
    )


def test_auto_protects_two_bridges_before_applying_maximum(tmp_path):
    import json

    config = _auto_config(tmp_path)
    _two_bridges(config.receptor_pdb_path)
    config.gnina.auto_flex_radius_angstrom = 35
    config.gnina.auto_max_flexible_residues = 1
    result = GninaPoseGenerator(config).generate_auto(tmp_path / "gnina")
    assert _FakeGninaWorkflow.configs[0].flexres == ["A:5"]
    assert all(p.flexible_residues == ("A:5",) for p in result.poses)
    selection = json.loads((tmp_path / "gnina/flexibility_selection.json").read_text())
    assert set(selection["exclusions"]) == {"A:1", "A:2", "A:3", "A:4"}
    assert "CONECT" in result.poses[0].complex_pdb.read_text()


def test_all_protected_template_residues_use_rigid_assembly(tmp_path, monkeypatch):
    config = _template_config(tmp_path)
    _two_bridges(config.receptor_pdb_path, free=False)
    preparation = _preparation(tmp_path, include_rigid=False)
    source = replace(
        preparation.representatives[0], flexible_residues=("A:1", "A:2", "A:3", "A:4")
    )
    preparation = replace(preparation, representatives=(source,))
    calls = []

    def build(**kwargs):
        calls.append(kwargs)
        row = _complex_row(kwargs["output_dir"], 1)
        for field in ("complex_file", "protein_file"):
            Path(row[field]).write_text(config.receptor_pdb_path.read_text())
        return [row]

    monkeypatch.setattr(docking_module, "build_rigid_complexes", build)
    result = GninaPoseGenerator(config).generate_template(
        preparation, tmp_path / "gnina"
    )
    assert len(calls) == 1
    assert _FakeGninaWorkflow.configs[0].flexres == []
    assert result.poses[0].flexible_residues == ()
    assert len(result.poses[0].flexibility_exclusions) == 4


def test_no_permitted_auto_residues_use_rigid_assembly(tmp_path, monkeypatch):
    config = _auto_config(tmp_path)
    _two_bridges(config.receptor_pdb_path, free=False)
    config.gnina.auto_flex_radius_angstrom = 35
    calls = []

    def build(**kwargs):
        calls.append(kwargs)
        rows = [_complex_row(kwargs["output_dir"], i) for i in range(1, 4)]
        for row in rows:
            for field in ("complex_file", "protein_file"):
                Path(row[field]).write_text(config.receptor_pdb_path.read_text())
        return rows

    monkeypatch.setattr(docking_module, "build_rigid_complexes", build)
    result = GninaPoseGenerator(config).generate_auto(tmp_path / "gnina")
    assert len(calls) == 1
    assert len(result.poses) == 3
    assert _FakeGninaWorkflow.configs[0].flexres == []
    assert _FakeGninaWorkflow.configs[0].flexdist is None


def test_damaged_gnina_disulfide_rejects_pose_before_downstream(tmp_path):
    import json

    config = _auto_config(tmp_path)
    _two_bridges(config.receptor_pdb_path)
    config.gnina.auto_flex_radius_angstrom = 35
    _FakeGninaWorkflow.damage_links = True
    with pytest.raises(GninaGenerationError):
        GninaPoseGenerator(config).generate_auto(tmp_path / "gnina")
    report = json.loads(
        (
            tmp_path / "gnina/unused_rigid_complexes/cross_link_validation.json"
        ).read_text()
    )
    assert report["accepted_ranks"] == []
    assert len(report["rejected"]) == 3
    assert "3.700" in report["rejected"][0]["message"]
    assert "A:1" in report["rejected"][0]["message"]


def test_one_damaged_pose_retains_valid_siblings_and_rejection_record(tmp_path):
    config = _auto_config(tmp_path)
    _two_bridges(config.receptor_pdb_path)
    config.gnina.auto_flex_radius_angstrom = 35
    _FakeGninaWorkflow.damage_links = 2
    result = GninaPoseGenerator(config).generate_auto(tmp_path / "gnina")
    assert [p.pose_id for p in result.poses] == [
        "auto-p0001",
        "auto-p0003",
    ]
    assert len(result.failures) == 1
    assert result.failures[0].pose_id == "auto-p0002"
    assert "3.700" in result.failures[0].failure_message


def test_template_minimization_uses_pose_flexres_and_rigid_contract(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    rigid_calls: list[dict[str, Any]] = []

    def fake_build_rigid_complexes(**kwargs: Any) -> list[dict[str, Any]]:
        rigid_calls.append(kwargs)
        return [_complex_row(Path(kwargs["output_dir"]), 1)]

    monkeypatch.setattr(
        docking_module,
        "build_rigid_complexes",
        fake_build_rigid_complexes,
    )
    config = _template_config(tmp_path)
    result = GninaPoseGenerator(config).generate_template(
        _preparation(tmp_path),
        tmp_path / "gnina",
    )

    assert len(result.poses) == 2
    assert not result.failures
    assert len(_FakeGninaWorkflow.configs) == 2
    flexible_config, rigid_config = _FakeGninaWorkflow.configs
    for child_config in (flexible_config, rigid_config):
        assert child_config.minimize is True
        assert child_config.num_modes == 1
        assert child_config.autobox_ligand_path == config.template_ligand_sdf_path
        assert child_config.pose_sort_order == "CNNscore"
    assert flexible_config.flexres == ["A:42"]
    assert rigid_config.flexres == []
    assert len(rigid_calls) == 1
    assert result.poses[0].source_pose_id == "template-w025"
    assert result.poses[0].cnn_score == pytest.approx(0.8)
    for pose in result.poses:
        assert pose.complex_pdb.is_file()
        assert pose.protein_pdb.is_file()
        assert pose.ligand_sdf.is_file()


def test_auto_manual_box_retains_every_flexible_mode(tmp_path: Path) -> None:
    config = _auto_config(tmp_path)
    result = GninaPoseGenerator(config).generate_auto(tmp_path / "gnina")

    child_config = _FakeGninaWorkflow.configs[0]
    assert child_config.flexdist_ligand_path is None
    assert child_config.flexdist is None
    assert child_config.flex_max is None
    assert child_config.flexres == ["A:42"]
    assert child_config.num_modes == 3
    assert child_config.autobox_ligand_path is None
    assert (child_config.center_x, child_config.center_y, child_config.center_z) == (
        1.0,
        2.0,
        3.0,
    )
    assert (child_config.size_x, child_config.size_y, child_config.size_z) == (
        20.0,
        21.0,
        22.0,
    )
    assert [pose.pose_id for pose in result.poses] == [
        "auto-p0001",
        "auto-p0002",
        "auto-p0003",
    ]
    assert [pose.gnina_pose_rank for pose in result.poses] == [1, 2, 3]


def test_template_child_failure_preserves_job_provenance_and_successful_sibling(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _FakeGninaWorkflow.fail_on_flexres = {("A:42",)}
    monkeypatch.setattr(
        docking_module,
        "build_rigid_complexes",
        lambda **kwargs: [_complex_row(Path(kwargs["output_dir"]), 1)],
    )

    result = GninaPoseGenerator(_template_config(tmp_path)).generate_template(
        _preparation(tmp_path),
        tmp_path / "gnina",
    )

    assert [pose.pose_id for pose in result.poses] == ["template-w075"]
    assert len(result.failures) == 1
    assert result.failures[0].pose_id == "template-w025"
    assert result.failures[0].gnina_job_id == "gnina-0001"
    assert "synthetic child failure" in result.failures[0].failure_message


def test_auto_autobox_is_forwarded_as_only_box_strategy(tmp_path: Path) -> None:
    config = _auto_config(tmp_path, autobox=True)
    GninaPoseGenerator(config).generate_auto(tmp_path / "gnina")

    child_config = _FakeGninaWorkflow.configs[0]
    assert child_config.autobox_ligand_path == config.autobox_ligand_path
    assert child_config.center_x is None
    assert child_config.size_x is None


def test_missing_documented_complex_manifest_fails_without_directory_guessing(
    tmp_path: Path,
) -> None:
    _FakeGninaWorkflow.omit_flexible_manifest = True
    config = _auto_config(tmp_path)

    with pytest.raises(GninaGenerationError, match="retained no usable pose") as error:
        GninaPoseGenerator(config).generate_auto(tmp_path / "gnina")

    manifest = error.value.manifest_path
    assert manifest.is_file()
    with manifest.open(encoding="utf-8", newline="") as handle:
        row = next(csv.DictReader(handle))
    assert row["status"] == "failed"
    assert "flexible_complexes_manifest_csv" in row["failure_message"]


def test_template_gnina_children_are_submitted_as_one_backend_phase(
    tmp_path: Path,
) -> None:
    config = _template_config(tmp_path)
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
    with pytest.raises(GninaGenerationError, match="Every template"):
        GninaPoseGenerator(
            config,
            phase_runner=runner,  # type: ignore[arg-type]
        ).generate_template(_preparation(tmp_path), tmp_path / "gnina")

    assert len(runner.calls) == 1
    tasks = runner.calls[0]
    assert [task.pose_id for task in tasks] == ["template-w025", "template-w075"]
    assert all(task.config.backend == "slurm" for task in tasks)
    assert all(task.config.registry_path == config.registry_path for task in tasks)
    assert [task.config.job_name for task in tasks] == [
        "synthetic-inducia-gnina-template-w025",
        "synthetic-inducia-gnina-template-w075",
    ]


@pytest.mark.parametrize("all_rejected", [False, True])
def test_producer_rejected_rows_keep_causes_and_child_paths_with_survivors(
    tmp_path, monkeypatch, all_rejected
):
    import json

    original = _FakeGninaWorkflow.run

    def run(self, job):
        result = original(self, job)
        path = Path(result.paths["flexible_complexes_manifest_csv"])
        with path.open(newline="") as stream:
            rows = list(csv.DictReader(stream))
        for row in rows:
            if all_rejected or row["pose_rank"] == "2":
                row["status"] = "failed"
                row["message"] = "generated receptor reconstruction rejection"
        write_complex_manifest(path, rows)
        return result

    monkeypatch.setattr(_FakeGninaWorkflow, "run", run)
    generator = GninaPoseGenerator(_auto_config(tmp_path))
    if all_rejected:
        with pytest.raises(
            GninaGenerationError, match="generated receptor reconstruction rejection"
        ) as caught:
            generator.generate_auto(tmp_path / "stage")
        assert len(caught.value.failure_summaries) == 3
        manifest = caught.value.manifest_path
    else:
        result = generator.generate_auto(tmp_path / "stage")
        assert [pose.gnina_pose_rank for pose in result.poses] == [1, 3]
        assert [failure.pose_id for failure in result.failures] == ["auto-p0002"]
        manifest = result.manifest_path
    failures = json.loads(manifest.with_suffix(".failures.json").read_text())[
        "failures"
    ]
    assert all(f["child_job_id"] for f in failures)
    assert all(
        Path(f["diagnostic_paths"]["complex_manifest"]).is_file() for f in failures
    )
    assert all(f["failure_kind"] == "producer_rejection" for f in failures)


def test_all_rejected_gnina_parent_exposes_failures_before_publication(
    tmp_path, monkeypatch
):
    from cadd_md.inducia import InduciaWorkflow

    original = _FakeGninaWorkflow.run

    def run(self, job):
        result = original(self, job)
        path = Path(result.paths["flexible_complexes_manifest_csv"])
        with path.open(newline="") as stream:
            rows = list(csv.DictReader(stream))
        for row in rows:
            row.update(status="failed", message="generated all-pose rejection")
        write_complex_manifest(path, rows)
        return result

    monkeypatch.setattr(_FakeGninaWorkflow, "run", run)
    config = _auto_config(tmp_path)
    config.run_directory = tmp_path / "parent"
    workflow = InduciaWorkflow(config)
    result = workflow.run(workflow.prepare_job())
    assert result.status is JobStatus.FAILED
    assert "3 × generated all-pose rejection" in result.metrics["error"]
    assert len(result.extra["failure_summaries"]) == 3
    assert Path(result.paths["gnina_pose_manifest"]).is_file()
    assert Path(result.paths["gnina_failures"]).is_file()
    assert "ranking_table" not in result.paths

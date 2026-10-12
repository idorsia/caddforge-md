"""Pipeline integration tests for the Inducia plugin artifact contract."""

from __future__ import annotations

import csv
from pathlib import Path
from uuid import uuid4

from rdkit import Chem
from rdkit.Chem import AllChem

from caddforge.core import ArtifactKind, ArtifactRef
from caddforge.core.job import Job, JobStatus
from caddforge.core.result import Result
from caddforge.core.workflow import Workflow
from caddforge.pipeline.executor import PipelineExecutor
from caddforge.pipeline.spec import PipelineSpec, PipelineStageSpec

from cadd_md.inducia import InduciaConfig
from cadd_md.tool import InduciaTool


def _write_sdf(path: Path, names: tuple[str, ...]) -> Path:
    writer = Chem.SDWriter(str(path))
    try:
        for index, name in enumerate(names):
            molecule = Chem.AddHs(Chem.MolFromSmiles("CCO"))
            molecule.SetProp("_Name", name)
            assert AllChem.EmbedMolecule(molecule, randomSeed=211 + index) == 0
            writer.write(molecule)
    finally:
        writer.close()
    return path


def _executor(tmp_path: Path) -> PipelineExecutor:
    return PipelineExecutor(
        PipelineSpec.model_validate(
            {
                "name": "inducia-contract",
                "defaults": {
                    "backend": "local",
                    "run_directory": tmp_path / "pipeline-runs",
                    "registry_path": tmp_path / "registry.sqlite",
                },
                "stages": [],
            }
        ),
        spec_path=tmp_path / "pipeline.yaml",
    )


def test_pipeline_binds_upstream_inputs_and_consumes_ranked_outputs(tmp_path: Path) -> None:
    receptor = tmp_path / "receptor.pdb"
    query = tmp_path / "query.sdf"
    template = tmp_path / "template.sdf"
    for path in (receptor, query, template):
        path.write_text("synthetic\n", encoding="utf-8")

    executor = _executor(tmp_path)
    executor.artifacts.update(
        {
            "prepare.receptor": ArtifactRef(
                id="prepare.receptor",
                kind=ArtifactKind.PROTEIN_STRUCTURE,
                producer_stage_id="prepare",
                path=receptor,
            ),
            "prepare.query": ArtifactRef(
                id="prepare.query",
                kind=ArtifactKind.MOLECULE_COLLECTION,
                producer_stage_id="prepare",
                path=query,
            ),
            "prepare.template": ArtifactRef(
                id="prepare.template",
                kind=ArtifactKind.FILE,
                producer_stage_id="prepare",
                path=template,
            ),
        }
    )
    stage = PipelineStageSpec.model_validate(
        {
            "id": "inducia",
            "tool": "md/inducia",
            "inputs": {
                "receptor": "prepare.receptor",
                "query_ligand": "prepare.query",
                "template_ligand": "prepare.template",
            },
        }
    )

    raw_config = executor._bind_tool_inputs(
        {"mode": "template"},
        stage,
        InduciaTool(),
        InduciaConfig,
    )

    assert raw_config["receptor_pdb_path"] == receptor
    assert raw_config["query_ligand_sdf_path"] == query
    assert raw_config["template_ligand_sdf_path"] == template

    output_dir = tmp_path / "published"
    output_dir.mkdir()
    ranked_paths: dict[str, list[Path]] = {
        "final_complex": [],
        "final_protein": [],
        "final_ligand": [],
    }
    for pose_id in ("pose-best", "pose-second"):
        for column, suffix in (
            ("final_complex", "complex.pdb"),
            ("final_protein", "protein.pdb"),
            ("final_ligand", "ligand.sdf"),
        ):
            path = output_dir / f"{pose_id}-{suffix}"
            path.write_text(f"{pose_id}\n", encoding="utf-8")
            ranked_paths[column].append(path)
    pose_manifest = output_dir / "pose_manifest.csv"
    with pose_manifest.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=["pose_id", "final_rank", *ranked_paths],
        )
        writer.writeheader()
        for index, pose_id in enumerate(("pose-best", "pose-second")):
            writer.writerow(
                {
                    "pose_id": pose_id,
                    "final_rank": index + 1,
                    **{column: paths[index] for column, paths in ranked_paths.items()},
                }
            )
    ranking_table = output_dir / "ranking_table.csv"
    ranking_table.write_text("pose_id,comp_score\npose-best,0.5\npose-second,1.0\n")
    best_complex = output_dir / "best_complex.pdb"
    best_protein = output_dir / "best_protein.pdb"
    best_ligand = output_dir / "best_ligand.sdf"
    best_pocket_manifest = output_dir / "best_pocket.hydration.json"
    best_pocket_manifest.write_text("{}")
    for source, destination in zip(
        (
            ranked_paths["final_complex"][0],
            ranked_paths["final_protein"][0],
            ranked_paths["final_ligand"][0],
        ),
        (best_complex, best_protein, best_ligand),
        strict=True,
    ):
        destination.write_bytes(source.read_bytes())
    result = Result(
        job_id="inducia-job",
        tool_name="inducia",
        status=JobStatus.COMPLETED,
        paths={
            "best_complex": best_complex,
            "best_pocket_complex": best_complex,
            "best_pocket_manifest": best_pocket_manifest,
            "best_protein": best_protein,
            "best_ligand": best_ligand,
            "ranking_table": ranking_table,
            "pose_manifest": pose_manifest,
            "output_dir": output_dir,
        },
    )

    artifacts = executor._artifacts_from_result(stage, result, InduciaTool())

    assert set(artifacts) == {
        "complex",
        "pocket_complex",
        "pocket_manifest",
        "protein",
        "ligand",
        "ranking_table",
        "pose_manifest",
        "complexes",
        "proteins",
        "ligands",
        "output_dir",
    }
    assert artifacts["complex"].primary_path() == best_complex
    assert artifacts["protein"].primary_path() == best_protein
    assert artifacts["ligand"].primary_path() == best_ligand
    for alias, column in (
        ("complexes", "final_complex"),
        ("proteins", "final_protein"),
        ("ligands", "final_ligand"),
    ):
        assert artifacts[alias].paths == ranked_paths[column]
        assert artifacts[alias].metadata == {
            "result_path_key": "pose_manifest",
            "path_collection": True,
            "manifest": str(pose_manifest),
            "path_column": column,
        }
        assert all(path.is_file() for path in artifacts[alias].paths)


class _ScatterInduciaWorkflow(Workflow):
    """Lightweight workflow body used to exercise real Inducia SDF scatter."""

    tool_name = "inducia"

    def __init__(self, config: InduciaConfig):
        self.config = config

    def prepare_job(self) -> Job:
        return Job(
            id=uuid4().hex,
            tool_name=self.tool_name,
            run_directory=self.config.run_directory,
        )

    def run(self, job: Job) -> Result:
        molecules = [
            molecule
            for molecule in Chem.SDMolSupplier(
                str(self.config.query_ligand_sdf_path), removeHs=False
            )
            if molecule is not None
        ]
        assert len(molecules) == 1
        ligand = molecules[0].GetProp("_Name")
        results_dir = Path(job.run_directory) / "results"
        results_dir.mkdir(parents=True, exist_ok=True)
        ranking_table = results_dir / "ranking_table.csv"
        with ranking_table.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(
                handle,
                fieldnames=["ligand", "query_shard", "final_rank", "comp_score"],
            )
            writer.writeheader()
            writer.writerow(
                {
                    "ligand": ligand,
                    "query_shard": self.config.query_ligand_sdf_path,
                    "final_rank": 1,
                    "comp_score": 1.0,
                }
            )
        return Result(
            job_id=job.id,
            tool_name=self.tool_name,
            status=JobStatus.COMPLETED,
            paths={"ranking_table": ranking_table},
        )


def test_query_sdf_scatter_creates_one_inducia_job_per_ligand_with_provenance(
    monkeypatch,
    tmp_path: Path,
) -> None:
    receptor = tmp_path / "receptor.pdb"
    receptor.write_text("END\n", encoding="utf-8")
    query = _write_sdf(tmp_path / "queries.sdf", ("ligand-a", "ligand-b", "ligand-c"))
    template = _write_sdf(tmp_path / "template.sdf", ("known-binder",))
    plugin = InduciaTool()

    def fake_get_tool(section: str, name: str):
        assert (section, name) == ("md", "inducia")
        return type(
            "ToolSpec",
            (),
            {
                "section": plugin.section,
                "name": plugin.name,
                "config_cls": plugin.config_cls,
                "workflow_cls": _ScatterInduciaWorkflow,
                "plugin": plugin,
            },
        )()

    monkeypatch.setattr("caddforge.pipeline.executor.get_tool", fake_get_tool)
    executor = _executor(tmp_path)
    stage = PipelineStageSpec.model_validate(
        {
            "id": "inducia",
            "tool": "md/inducia",
            "config": {
                "mode": "template",
                "receptor_pdb_path": receptor,
                "query_ligand_sdf_path": query,
                "template_ligand_sdf_path": template,
            },
            "scatter": {"by": "query_ligand_sdf_path", "chunk_size": 1},
            "outputs": {"ranking_table": "ranking_table"},
        }
    )

    executor._run_tool(stage)

    jobs = executor.stage_jobs["inducia"]
    assert len(jobs) == 3
    assert [job.metadata["shard_index"] for job in jobs] == [0, 1, 2]
    assert all(job.status is JobStatus.COMPLETED for job in jobs)
    ranking = executor.artifacts["inducia.ranking_table"]
    rows = list(csv.DictReader(ranking.primary_path().open(encoding="utf-8", newline="")))
    assert [row["ligand"] for row in rows] == ["ligand-a", "ligand-b", "ligand-c"]
    assert all(Path(row["query_shard"]).is_file() for row in rows)
    assert ranking.metadata["scatter_field"] == "query_ligand_sdf_path"
    assert ranking.metadata["shards"] == 3
    assert ranking.metadata["reducer"] == "csv"

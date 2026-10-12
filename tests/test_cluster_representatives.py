"""Generated trajectory coverage for multiple cluster medoids and published artifacts."""

import csv
import json
from pathlib import Path

import mdtraj as md
import numpy as np
import pytest
from pydantic import ValidationError

from caddforge.core.job import JobStatus
from cadd_md.cluster_representative.workflow import ClusterRepresentativeConfig, ClusterRepresentativeWorkflow
from cadd_md.trajectory_common import FrameSlice


def _config(tmp_path, **updates):
    topology = md.Topology()
    chain = topology.add_chain()
    residue = topology.add_residue("ALA", chain)
    topology.add_atom("CA", md.element.carbon, residue)
    ligand = topology.add_residue("LIG", chain)
    topology.add_atom("C1", md.element.carbon, ligand)
    # Slice selects original frames 1,3,5,7,9,11: populations 3,2,1.
    x = np.array([30, 0, 30, .05, 30, .15, 30, 5, 30, 5.125, 30, 10])
    xyz = np.zeros((len(x), 2, 3), dtype=np.float32)
    xyz[:, :, 0] = x[:, None]
    trajectory = md.Trajectory(xyz, topology, time=np.arange(len(x)) * 500.0 + 2000.0)
    pdb = tmp_path / "input.pdb"
    xtc = tmp_path / "input.xtc"
    trajectory[0].save_pdb(str(pdb))
    trajectory.save_xtc(str(xtc))
    kwargs = dict(
        topology_path=pdb, trajectory_path=xtc,
        frame_slice=FrameSlice(start=1, step=2), cluster_selection="all",
        distance_threshold_nm=.3, n_representatives=3,
        run_directory=tmp_path / "run", registry_path=tmp_path / "registry.sqlite",
        output_complex_filename="complex.pdb", output_protein_filename="protein.pdb",
        output_ligand_sdf_filename="ligand.sdf",
    )
    kwargs.update(updates)
    return ClusterRepresentativeConfig(**kwargs)


@pytest.mark.parametrize("count", [0, -1, 1.5, True, False])
def test_invalid_counts(tmp_path, count):
    with pytest.raises(ValidationError):
        _config(tmp_path, n_representatives=count)


@pytest.mark.parametrize("scratch", [False, True])
@pytest.mark.parametrize("optional", [False, True])
def test_outputs_times_and_publication(tmp_path, monkeypatch, scratch, optional):
    from rdkit import Chem

    options = {}
    if optional:
        template = tmp_path / "template.sdf"
        writer = Chem.SDWriter(str(template))
        writer.write(Chem.MolFromSmiles("C"))
        writer.close()
        options.update(ligand_resname="LIG", ligand_template_sdf=template)
    config = _config(tmp_path, **options)
    workflow = ClusterRepresentativeWorkflow(config)
    scratch_dir = tmp_path / "scratch"
    if scratch:
        monkeypatch.setattr(workflow, "_resolve_work_root", lambda _: scratch_dir)
    result = workflow.run(workflow.prepare_job())
    assert result.status == JobStatus.COMPLETED, result.metrics
    assert result.metrics["n_representatives_requested"] == 3
    assert result.metrics["n_representatives_written"] == 3
    with result.paths["representatives_csv"].open() as handle:
        rows = list(csv.DictReader(handle))
    assert [int(row["cluster_size"]) for row in rows] == [3, 2, 1]
    assert [float(row["cluster_fraction"]) for row in rows] == pytest.approx([.5, 1/3, 1/6])
    assert [int(row["representative_original_frame_index"]) for row in rows] == [3, 7, 11]
    assert [float(row["representative_time_ns"]) for row in rows] == [3.5, 5.5, 7.5]
    for rank, row in enumerate(rows, 1):
        path = Path(row["complex_structure"])
        assert path.name == f"complex_rank_{rank:03d}.pdb"
        assert path.is_file()
        assert str(scratch_dir) not in str(path)
        frame = md.load_pdb(str(path))
        assert frame.xyz[0, 0, 0] == pytest.approx([.05, 5, 10][rank - 1], abs=.001)
        for key in ("protein_structure", "ligand_sdf"):
            assert bool(row[key]) == optional
            if optional:
                assert Path(row[key]).is_file()
        if optional:
            molecule = next(iter(Chem.SDMolSupplier(row["ligand_sdf"])))
            assert molecule.GetConformer().GetAtomPosition(0).x == pytest.approx([.5, 50, 100][rank - 1])
    assert result.paths["complex_structure"] == Path(rows[0]["complex_structure"])
    for key in ("results_json", "clustering_summary"):
        summary = json.loads(result.paths[key].read_text())
        assert summary["n_representatives_written"] == 3
        assert [record["complex_structure"] for record in summary["representatives"]] == [row["complex_structure"] for row in rows]
    canonical = json.loads((config.run_directory / "results/result_record.json").read_text())
    assert len(canonical["extra"]["representatives"]) == 3
    if scratch:
        assert not scratch_dir.exists()


@pytest.mark.parametrize("count,expected", [(1, 1), (2, 2), (10, 3)])
def test_count_and_filename_compatibility(tmp_path, count, expected):
    config = _config(tmp_path, n_representatives=count)
    workflow = ClusterRepresentativeWorkflow(config)
    result = workflow.run(workflow.prepare_job())
    assert result.status == JobStatus.COMPLETED
    assert result.metrics["n_representatives_written"] == expected
    assert result.paths["complex_structure"].name == ("complex.pdb" if count == 1 else "complex_rank_001.pdb")


def test_single_frame_and_time_window(tmp_path):
    config = _config(tmp_path, frame_slice=None, last_ns=.1, n_representatives=5)
    result = ClusterRepresentativeWorkflow(config).run(ClusterRepresentativeWorkflow(config).prepare_job())
    assert result.status == JobStatus.COMPLETED
    assert result.metrics["n_representatives_written"] == 1
    assert result.metrics["representative_original_frame_index"] == 11
    assert result.metrics["representative_time_ns"] == 7.5


def test_export_failure_retains_partial_outputs(tmp_path, monkeypatch):
    config = _config(tmp_path)
    workflow = ClusterRepresentativeWorkflow(config)
    save = md.Trajectory.save_pdb

    def fail_second(self, filename, *args, **kwargs):
        if "rank_002" in str(filename):
            raise RuntimeError("synthetic export failure")
        return save(self, filename, *args, **kwargs)

    monkeypatch.setattr(md.Trajectory, "save_pdb", fail_second)
    result = workflow.run(workflow.prepare_job())
    assert result.status == JobStatus.FAILED
    assert "synthetic export failure" in result.metrics["error"]
    assert (config.run_directory / "results/output/complex_rank_001.pdb").is_file()


def test_pipeline_collections_bind_and_scatter_generated_medoids(tmp_path):
    from caddforge.config import BaseConfig
    from caddforge.core import ArtifactKind, InputPort
    from caddforge.pipeline.executor import PipelineExecutor
    from caddforge.pipeline.spec import PipelineSpec, PipelineStageSpec
    from cadd_md.tool import ClusterRepresentativeTool

    config = _config(tmp_path)
    workflow = ClusterRepresentativeWorkflow(config)
    result = workflow.run(workflow.prepare_job())
    executor = PipelineExecutor(
        PipelineSpec.model_validate({
            "name": "medoids", "stages": [],
            "defaults": {
                "run_directory": tmp_path / "pipeline-runs",
                "registry_path": tmp_path / "pipeline-registry.sqlite",
            },
        }),
        spec_path=tmp_path / "pipeline.yaml",
    )
    stage = PipelineStageSpec.model_validate({"id": "cluster", "tool": "md/cluster-representative"})
    artifacts = executor._artifacts_from_result(stage, result, ClusterRepresentativeTool())
    assert artifacts["representatives"].kind == ArtifactKind.TABULAR_SCORES
    assert artifacts["complex"].path == result.paths["complex_structure"]
    assert len(artifacts["complexes"].paths) == 3
    assert artifacts["proteins"].paths == []
    assert artifacts["ligands"].paths == []
    executor.artifacts.update({artifact.id: artifact for artifact in artifacts.values()})

    class ConsumerConfig(BaseConfig):
        structure: Path

    class Consumer:
        input_ports = (InputPort("structure", ArtifactKind.COMPLEX_STRUCTURE, "structure"),)

    downstream = PipelineStageSpec.model_validate({
        "id": "consume", "tool": "test/consumer",
        "inputs": {"structure": "cluster.complexes"},
        "scatter": {"by": "structure", "chunk_size": 1},
    })
    bound = executor._bind_tool_inputs({}, downstream, Consumer(), ConsumerConfig)
    shards = executor._scatter_values(
        bound["structure"], target_dir=tmp_path / "shards", config_cls=ConsumerConfig,
        config_field="structure", chunks=None, chunk_size=1, strategy="auto",
    )
    assert shards == artifacts["complexes"].paths
    assert all(path.is_file() for path in shards)


@pytest.mark.parametrize("name", ["summary.json", "nested/representatives.csv", "clustering_summary.csv"])
def test_csv_filename_validation(tmp_path, name):
    options = {"representatives_csv_filename": name}
    if name == "clustering_summary.csv":
        options["clustering_summary_filename"] = name
    with pytest.raises(ValidationError):
        _config(tmp_path, **options)

"""Synthetic repair publication failures and the actual OpenBPMD GUI handoff."""

import json
from types import SimpleNamespace

import pytest

from caddforge.core import JobStatus
from caddforge.core.runtime_context import context_from_job
from caddforge.pipeline.executor import PipelineExecutor
from cadd_md.fix_structure.artifacts import artifact_manifest, validate_artifacts
from cadd_md.fix_structure.workflow import FixStructureConfig, FixStructureWorkflow
from cadd_md.tool import FixStructureTool, OpenBPMDTool
from test_fix_structure_workflow import _pdb_atom, _synthetic_repair_artifacts, _terminal_input


def setup_workflow(tmp_path, monkeypatch, *, scratch=False, damage=None):
    source = _terminal_input(tmp_path)
    cfg = FixStructureConfig(input_pdb=source, forcefields=["amber14-all.xml"],
        run_directory=tmp_path / "repair", registry_path=tmp_path / "registry.sqlite")
    workflow = FixStructureWorkflow(cfg)
    work = tmp_path / "scratch" if scratch else cfg.run_directory
    monkeypatch.setattr(workflow, "_resolve_work_root", lambda *a, **kw: work)
    def execute(output, stdout, stderr, *args):
        stdout.touch()
        stderr.touch()
        metadata = _synthetic_repair_artifacts(source, output)
        if damage:
            damage(output, metadata)
        return metadata
    monkeypatch.setattr(workflow, "_execute_repair", execute)
    job = workflow.prepare_job()
    context = context_from_job(job, allocated_runtime=scratch, scratch_dir=tmp_path / "runtime")
    return workflow, job, context, work


@pytest.mark.parametrize("scratch", [False, True])
@pytest.mark.parametrize("key", ["protein_states", "protein_links", "normalization", "atom_aliases", "output_pdb"])
def test_missing_required_artifact_fails_producer_and_retains_evidence(tmp_path, monkeypatch, scratch, key):
    def damage(output, metadata):
        (output.parent / metadata["artifacts"][key]).unlink()
    wf, job, context, work = setup_workflow(tmp_path, monkeypatch, scratch=scratch, damage=damage)
    result = wf.run(job, context)
    assert result.status == JobStatus.FAILED
    assert key in result.metrics["error"]
    assert result.paths["retained_work_root"] == work
    assert (work / "repair-recovery.json").is_file()
    assert json.loads((job.run_directory / "results/result_record.json").read_text())["status"] == "FAILED"


@pytest.mark.parametrize("damage", ["json", "checksum", "pair", "manifest", "recognition"])
def test_inconsistent_records_fail_before_success(tmp_path, monkeypatch, damage):
    def corrupt(output, metadata):
        path = output.with_suffix(".protein_states.json")
        if damage == "json":
            path.write_text("not JSON")
        elif damage == "checksum":
            output.write_text(output.read_text() + "REMARK changed\n")
        elif damage == "pair":
            payload = json.loads(path.read_text())
            payload["source_sha256"] = "different"
            path.write_text(json.dumps(payload))
        elif damage == "recognition":
            metadata["protein_detected"] = False
            metadata["artifacts"] = artifact_manifest(output, protein_detected=False)
        else:
            metadata["artifacts"].pop("protein_states")
    wf, job, context, work = setup_workflow(tmp_path, monkeypatch, damage=corrupt)
    result = wf.run(job, context)
    assert result.status == JobStatus.FAILED
    assert (work / "repair-recovery.json").exists()


def test_validation_does_not_rewrite_verified_records(tmp_path):
    source = _terminal_input(tmp_path)
    output = tmp_path / "repaired.pdb"
    metadata = _synthetic_repair_artifacts(source, output)
    before = {name: (tmp_path / name).read_bytes() for name in metadata["artifacts"].values()}
    validate_artifacts(output, metadata)
    assert before == {name: (tmp_path / name).read_bytes() for name in before}


def test_post_publication_damage_preserves_scratch(tmp_path, monkeypatch):
    import cadd_md.fix_structure.runtime as runtime
    wf, job, context, work = setup_workflow(tmp_path, monkeypatch, scratch=True)
    original = runtime.publish_closed_tree
    def publish(source, destination):
        report = original(source, destination)
        (destination / wf._output_filename()).write_text("REMARK damaged copy\n")
        return report
    monkeypatch.setattr(runtime, "publish_closed_tree", publish)
    result = wf.run(job, context)
    assert result.status == JobStatus.FAILED
    assert work.exists() and (work / "repair-recovery.json").exists()


def compiled_openbpmd(tmp_path, source):
    from cadd_md.gui_extension import MDGuiExtension
    from caddforge_gui.preparations import compile_workflow
    descriptor = next(s for s in MDGuiExtension.tools if s.tool_id == "md/openbpmd")
    ligand = tmp_path / "ligand.sdf"
    ligand.write_text("synthetic chemistry fixture")
    main = OpenBPMDTool.config_cls(protein_pdb_path=source, ligand_path=ligand)
    prep = FixStructureConfig(input_pdb=source, forcefields=["amber14-all.xml"])
    spec = next(s for s in descriptor.preparations if s.target_input == "protein")
    provider = SimpleNamespace(plugin=FixStructureTool())
    host = SimpleNamespace(config=SimpleNamespace(registry_path=tmp_path / "registry.sqlite"),
        resolve=lambda *args: (descriptor, None, SimpleNamespace(plugin=OpenBPMDTool())))
    return compile_workflow(host, "md", "openbpmd", main, [(spec, prep, provider)])[0]


@pytest.mark.parametrize("policy", ["charged", "cap"])
@pytest.mark.parametrize("scratch", [False, True])
def test_real_repair_binds_complete_pair_through_gui_compiled_openbpmd(tmp_path, monkeypatch, policy, scratch):
    pytest.importorskip("openmm")
    source = _terminal_input(tmp_path, hxt=True)
    cfg = compiled_openbpmd(tmp_path, source)
    repair = FixStructureConfig(input_pdb=source, forcefields=["amber14-all.xml"],
        termini_policy=policy, protonation_policy="assign" if policy == "cap" else "preserve",
        quiet=True, run_directory=tmp_path / "repair", registry_path=tmp_path / "registry.sqlite")
    wf = FixStructureWorkflow(repair)
    if scratch:
        monkeypatch.setattr(wf, "_resolve_work_root", lambda *a, **kw: tmp_path / "scratch")
    job = wf.prepare_job()
    result = wf.run(job, context_from_job(job, allocated_runtime=scratch, scratch_dir=tmp_path / "runtime"))
    assert result.status == JobStatus.COMPLETED, result.to_dict()
    prepare, calculate = cfg.pipeline.stages
    assert prepare.outputs["protein_states"]["required"]
    assert prepare.outputs["protein_links"]["required"]
    executor = object.__new__(PipelineExecutor)
    artifacts = executor._artifacts_from_result(prepare, result, FixStructureTool())
    executor.artifacts = {f"prepare.{key}": value for key, value in artifacts.items()}
    bound = executor._bind_tool_inputs(calculate.config, calculate, OpenBPMDTool(), OpenBPMDTool.config_cls)
    typed = OpenBPMDTool.config_cls.model_validate(bound)
    assert typed.protein_pdb_path == result.paths["output_pdb"]
    assert typed.protein_states_path == result.paths["protein_states"]
    assert typed.protein_links_path == result.paths["protein_links"]
    assert all(path.is_file() for path in (typed.protein_pdb_path, typed.protein_states_path, typed.protein_links_path))


@pytest.mark.parametrize("real", [False, True])
def test_nonprotein_standalone_is_explicit_and_cannot_satisfy_openbpmd_preparation(tmp_path, monkeypatch, real):
    source = tmp_path / "ligand_only.pdb"
    source.write_text(_pdb_atom(1, "C1", "LIG", "A", 1, 0, 0, 0, "C") + "\nEND\n")
    cfg = compiled_openbpmd(tmp_path, source)
    wf = FixStructureWorkflow(FixStructureConfig(input_pdb=source, forcefields=["amber14-all.xml"],
        run_directory=tmp_path / "repair", registry_path=tmp_path / "registry.sqlite"))
    def execute(output, *args):
        output.write_bytes(source.read_bytes())
        for key in ("normalization", "atom_aliases"):
            output.with_suffix(f".{key}.json").write_text("{}")
        # Old files in a reused directory must never become declared artifacts.
        output.with_suffix(".protein_states.json").write_text("stale unrelated data")
        output.with_suffix(".protein_links.json").write_text("stale unrelated data")
        return {"protein_detected": False, "artifacts": artifact_manifest(output, protein_detected=False)}
    if real:
        pytest.importorskip("openmm")
    else:
        monkeypatch.setattr(wf, "_execute_repair", execute)
    result = wf.run(wf.prepare_job())
    assert result.status == JobStatus.COMPLETED
    assert "protein_states" not in result.paths and "protein_links" not in result.paths
    executor = object.__new__(PipelineExecutor)
    with pytest.raises(ValueError, match="No recognized protein residues"):
        executor._artifacts_from_result(cfg.pipeline.stages[0], result, FixStructureTool())


@pytest.mark.parametrize("missing_record", [False, True])
def test_gui_compiled_pipeline_runs_real_repair_before_stubbed_openbpmd(tmp_path, monkeypatch, missing_record):
    pytest.importorskip("openmm")
    import caddforge.pipeline.workflow as pipeline
    import caddforge.pipeline.executor as executor_module
    from caddforge.core import Result
    from caddforge.core.execution import load_result_for_job, submit_workflow
    from caddforge.core.tool import ToolSpec
    from cadd_md.openbpmd.workflow import OpenBPMDWorkflow
    source = _terminal_input(tmp_path, hxt=True)
    cfg = compiled_openbpmd(tmp_path, source)
    cfg.run_directory = tmp_path / "chain"
    plugins = {"fix-structure": FixStructureTool(), "openbpmd": OpenBPMDTool()}
    def resolve(section, name):
        plugin = plugins[name]
        return ToolSpec(section, name, plugin.config_cls, plugin.workflow_cls, plugin)
    monkeypatch.setattr(pipeline, "get_tool", resolve)
    monkeypatch.setattr(executor_module, "get_tool", resolve)
    def inline(workflow, config, **kwargs):
        kwargs["local_async"] = False
        return submit_workflow(workflow, config, **kwargs)
    monkeypatch.setattr(pipeline, "submit_workflow", inline)
    calculations = []
    def calculate(self, job, context=None):
        config = self.config
        assert config.protein_states_path.is_file() and config.protein_links_path.is_file()
        states = json.loads(config.protein_states_path.read_text())
        from caddforge.core.filesystem import file_sha256
        assert states["output_sha256"] == file_sha256(config.protein_pdb_path)
        calculations.append(job.id)
        paths = {}
        for port in OpenBPMDTool.output_ports:
            if port.required:
                path = job.run_directory / "results" / port.name
                path.parent.mkdir(parents=True, exist_ok=True)
                if port.kind.value == "directory":
                    path.mkdir(exist_ok=True)
                else:
                    path.write_text("{}")
                paths[port.result_path_key] = path
        return Result(job.id, job.tool_name, JobStatus.COMPLETED,
                      metrics={"synthetic_calculation": 1}, paths=paths)
    monkeypatch.setattr(OpenBPMDWorkflow, "run", calculate)
    if missing_record:
        original = FixStructureWorkflow._execute_repair
        def incomplete(self, output, *args):
            metadata = original(self, output, *args)
            output.with_suffix(".protein_states.json").unlink()
            return metadata
        monkeypatch.setattr(FixStructureWorkflow, "_execute_repair", incomplete)
    parent = pipeline.PipelineWorkflow(cfg).submit(local_async=False)
    result = load_result_for_job(parent)
    assert result.status == (JobStatus.FAILED if missing_record else JobStatus.COMPLETED), result.to_dict()
    assert len(calculations) == (0 if missing_record else 1)
    if missing_record:
        journal = json.loads((parent.run_directory / "pipeline-stages.json").read_text())
        assert "calculate" not in journal

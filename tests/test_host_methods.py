"""Exercise installed Workbench and Host views of MD setup."""

import io
import json
from zipfile import ZipFile

import pytest

pytest.importorskip("caddforge.host.conformance")
from caddforge.host.conformance import check_descriptor
from test_host_structures import client, execute, sample, upload
from test_inducia_config import _write_sdf


@pytest.mark.parametrize("name", ["extract-frames", "cluster-representative"])
def test_trajectory_methods(client, name, tmp_path):
    tool = check_descriptor(client, "md/" + name)
    top, trajectory = sample(tmp_path, "dcd")
    inputs = dict(topology=upload(client, top), trajectory=upload(client, trajectory))
    bad = client.request(
        "validate",
        tool=tool["id"],
        descriptor=tool["descriptor_fingerprint"],
        inputs={"trajectory": inputs["trajectory"]},
        settings={"last_ns": 0.002},
    )
    assert "error" in bad
    settings = dict(last_ns=0.002, extract_selection="all")
    if name == "cluster-representative":
        settings.update(cluster_selection="all")
    files = execute(client, tool, inputs, settings)
    selection = json.loads(files["selection"])
    assert selection["source_atoms"] == [0, 1, 2]
    if name == "extract-frames":
        assert selection["source_frames"] == [0, 1, 2]
        assert selection["time_ps"] == pytest.approx([2.5, 3, 3.5])
        assert files["output_trajectory"]
    else:
        row = selection["representatives"][0]
        with ZipFile(io.BytesIO(files["representative_files"])) as bundle:
            assert bundle.read(row["member"]) == files["complex_structure"]
        assert row["time_ns"] == pytest.approx((2.5 + 0.5 * row["source_frame"]) / 1000)


@pytest.mark.parametrize("name", ["inducia", "minimize", "grand"])
def test_conditional_setup(client, name, tmp_path):
    tool = check_descriptor(client, "md/" + name)
    top, _ = sample(tmp_path, "xtc")
    receptor = upload(client, top)
    ligand = upload(client, _write_sdf(tmp_path / "mol.sdf"))
    if name == "inducia":
        inputs = dict(receptor=receptor, query_ligand=ligand, template_ligand=ligand)
        settings = dict(mode="template")
        bad = dict(inputs, autobox_ligand=ligand)
    elif name == "minimize":
        inputs = dict(protein=receptor, ligand=ligand)
        settings = {}
        bad = dict(inputs, complex=receptor)
    else:
        inputs = dict(complex=receptor, ligand_template=ligand)
        settings = dict(ligand_resname="LIG")
        bad = dict(complex=receptor)

    def validate(inputs, settings):
        return client.request(
            "validate",
            tool=tool["id"],
            descriptor=tool["descriptor_fingerprint"],
            inputs=inputs,
            settings=settings,
        )

    if (
        name == "grand"
        and "producer-review.v1"
        in client.call("hello", protocol=[1, 0])["capabilities"]
    ):
        assert "error" in validate(inputs, settings)  # no LIG in this receptor
        from test_ligand_binding import case

        template, _, _ = case(tmp_path)
        inputs = dict(
            complex=upload(client, tmp_path / "complex.pdb"),
            ligand_template=upload(client, template),
        )
    assert validate(inputs, settings)["result"]["valid"]
    assert "error" in validate(bad, settings)
    if name == "inducia":
        assert "error" in validate(
            inputs, dict(settings, gnina={"gnina_executable": "other"})
        )
        assert validate(
            dict(receptor=receptor, query_ligand=ligand, autobox_ligand=ligand),
            dict(mode="auto"),
        )["result"]["valid"]


def test_workbench(tmp_path):
    pytest.importorskip("caddforge_gui")
    from caddforge.gui import discover_gui_extensions
    from caddforge.plugins import get_tool
    from caddforge_gui.workbench import GuiConfig, Workbench

    from cadd_md.method_gui import method_specs

    wb = Workbench(
        GuiConfig(runs_root=tmp_path, registry_path=tmp_path / "jobs.db"),
        discover_gui_extensions(),
    )
    assert len(method_specs()) == 6
    for spec in method_specs():
        name = spec.tool_id.split("/")[1]
        fields = get_tool("md", name).config_cls.model_fields
        for field, definition in fields.items():
            if field.endswith(("_filename", "_dir_name")):
                assert spec.fixed_fields[field] == definition.default
        descriptor = wb.descriptor("md", name)
        assert descriptor["groups"] and descriptor["results"]
        assert all(
            set(group["fields"]) <= fields.keys() for group in descriptor["groups"]
        )


def test_selected_steps_and_ligand_order(tmp_path):
    from mdtraj.formats import XTCTrajectoryFile
    from rdkit import Chem

    from cadd_md.extract_frames.workflow import (
        ExtractFramesConfig,
        ExtractFramesWorkflow,
    )

    top, trajectory = sample(tmp_path, "xtc")
    top.write_text(top.read_text().replace("ALA C", "LIG C"))
    template = tmp_path / "template.sdf"

    def write(symbol):
        with Chem.SDWriter(str(template)) as writer:
            writer.write(Chem.MolFromSmiles(symbol))

    write("O")
    workflow = ExtractFramesWorkflow(
        ExtractFramesConfig(
            topology_path=top,
            trajectory_path=trajectory,
            ligand_resname="LIG",
            ligand_template_sdf=template,
            extract_selection="protein",
            frame_slice={"start": 0, "step": 2},
        )
    )
    workflow._portable = True
    with pytest.raises(ValueError, match="elemental"):
        workflow._process_frames(tmp_path)
    write("C")
    workflow._process_frames(tmp_path)
    selection = json.loads((tmp_path / "selection.json").read_text())
    assert selection["source_atoms"] == [0, 1]
    assert selection["ligand_source_atoms"] == [2]
    assert selection["ligand_source_frame"] == 0
    assert selection["steps"] == [100, 140]
    with XTCTrajectoryFile(str(tmp_path / "frames.xtc"), "r") as reader:
        _, times, steps, _ = reader.read()
        assert steps.tolist() == [100, 140]
        assert times.tolist() == [12.5, 13.5]


def test_multiple_models(tmp_path):
    from cadd_md.method_profiles import inspect_method

    top, _ = sample(tmp_path, "xtc")
    top.write_text(("MODEL        1\n" + top.read_text() + "ENDMDL\n") * 2)
    with pytest.raises(ValueError, match="single"):
        inspect_method("complex", top, 0, {})


def test_center_same_directory_retains_partial(tmp_path):
    from cadd_md.center_and_align.workflow import CenterAndAlignWorkflow

    record = tmp_path / "partial"
    record.write_bytes(b"retained")
    assert CenterAndAlignWorkflow._copy_partial_output(None, tmp_path, tmp_path)
    assert record.read_bytes() == b"retained"


def test_xtc_time_collapse(tmp_path):
    from types import SimpleNamespace

    from cadd_md.frame_clock import write_selected_xtc

    trajectory = SimpleNamespace(time=[1000000.002, 1000000.004])
    with pytest.raises(ValueError, match="precision"):
        write_selected_xtc(
            tmp_path / "collapsed.xtc", trajectory, [500000001, 500000002]
        )


def test_inducia_disjoint_search(client, tmp_path):
    from rdkit import Chem

    if (
        "producer-review.v1"
        not in client.call("hello", protocol=[1, 0])["capabilities"]
    ):
        pytest.skip("Requires producer review")
    tool = check_descriptor(client, "md/inducia")
    pdb, _ = sample(tmp_path, "xtc")
    sdf = _write_sdf(tmp_path / "query.sdf")
    mol = Chem.SDMolSupplier(str(sdf), removeHs=False)[0]
    conformer = mol.GetConformer()
    for index, point in enumerate(conformer.GetPositions()):
        conformer.SetAtomPosition(index, point + 900)
    far = tmp_path / "far.sdf"
    with Chem.SDWriter(str(far)) as writer:
        writer.write(mol)
    base = dict(receptor=upload(client, pdb), query_ligand=upload(client, sdf))
    for inputs, settings in [
        (base, dict(mode="auto", box_center=[900] * 3, box_size=[10] * 3)),
        (dict(base, template_ligand=upload(client, far)), dict(mode="template")),
    ]:
        response = client.request(
            "validate",
            tool=tool["id"],
            descriptor=tool["descriptor_fingerprint"],
            inputs=inputs,
            settings=settings,
        )
        assert response["error"] == "incompatible_preparation"

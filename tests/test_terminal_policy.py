"""Terminal policy integration tests; custom FF fixtures are not production parameters."""

from pathlib import Path
import copy
import json
import xml.etree.ElementTree as ET

import pytest

from cadd_md.fix_structure import repair
from cadd_md.fix_structure.workflow import FixStructureConfig
from cadd_md.fix_structure.termini import analyze_termini, resolve_policy
from test_fix_structure_workflow import _terminal_input, _pdb_atom

app = pytest.importorskip("openmm.app")
from openmm import Vec3, unit


def run(source, output, **kwargs):
    return repair.fix_structure(
        input_pdb=source,
        output_pdb=output,
        forcefields=kwargs.pop("forcefields", ["amber14-all.xml"]),
        quiet=True,
        **kwargs,
    )


@pytest.fixture
def acid(tmp_path):
    source = _terminal_input(tmp_path)
    charged = tmp_path / "charged.pdb"
    run(source, charged)
    pdb = app.PDBFile(str(charged))
    residue = list(pdb.topology.residues())[-1]
    atoms = {a.name: a for a in residue.atoms()}
    pos = list(pdb.positions.value_in_unit(unit.nanometer))
    delta = pos[atoms["OXT"].index] - pos[atoms["C"].index]
    delta *= 0.10 / (sum(v * v for v in delta) ** 0.5)
    pos.append(pos[atoms["OXT"].index] + delta)
    h = pdb.topology.addAtom("HXT", app.element.hydrogen, residue)
    pdb.topology.addBond(atoms["OXT"], h)
    neutral = tmp_path / "acid.pdb"
    with neutral.open("w") as handle:
        app.PDBFile.writeFile(pdb.topology, pos * unit.nanometer, handle, keepIds=True)
    return neutral


@pytest.fixture(params=["template", "patch"])
def acid_ff(tmp_path, request):
    # Derive a mechanically complete fixture using existing atom/bond types.
    # Charges are deliberately synthetic: this tests compatibility, not FF quality.
    root = ET.parse(
        Path(app.__file__).parent / "data/amber14/protein.ff14SB.xml"
    ).getroot()
    residue = copy.deepcopy(root.find("./Residues/Residue[@name='CALA']"))
    residue.set("name", "TEST_NEUTRAL_CALA")
    for atom in residue.findall("Atom"):
        if atom.get("name") == "OXT":
            atom.set("type", "protein-OH")
            atom.set("charge", str(float(atom.get("charge")) + 0.6))
    ET.SubElement(residue, "Atom", name="HXT", type="protein-HO", charge="0.4")
    ET.SubElement(residue, "Bond", atomName1="OXT", atomName2="HXT")
    ff = ET.Element("ForceField")
    if request.param == "template":
        ET.SubElement(ff, "Residues").append(residue)
    else:
        patch = ET.SubElement(
            ET.SubElement(ff, "Patches"), "Patch", name="TEST_NEUTRAL_ACID"
        )
        ET.SubElement(patch, "ChangeAtom", **residue.find("Atom[@name='OXT']").attrib)
        ET.SubElement(patch, "AddAtom", name="HXT", type="protein-HO", charge="0.4")
        ET.SubElement(patch, "AddBond", atomName1="OXT", atomName2="HXT")
        ET.SubElement(patch, "ApplyToResidue", name="CALA")
    path = tmp_path / "neutral_test.xml"
    ET.ElementTree(ff).write(path)
    return path


@pytest.mark.parametrize("policy", ["charged", "cap"])
def test_terminal_changes_override_sidechain_preserve(tmp_path, policy):
    source = _terminal_input(tmp_path, hxt=True)
    output = tmp_path / "out.pdb"
    result = run(source, output, termini_policy=policy)
    pdb = app.PDBFile(str(output))
    assert not app.ForceField("amber14-all.xml").getUnmatchedResidues(pdb.topology)
    assert ("NME" in [r.name for r in pdb.topology.residues()]) == (policy == "cap")
    assert result["terminal_treatment"]["validation"] == "passed"


def test_preserve_acid_with_custom_forcefield_and_missing_sidechain_h(
    acid, acid_ff, tmp_path
):
    lines = acid.read_text().splitlines()
    acid.write_text("\n".join(l for l in lines if l[12:16].strip() != "HB1") + "\n")
    output = tmp_path / "out.pdb"
    result = run(
        acid,
        output,
        termini_policy="preserve",
        ph=14,
        forcefields=["amber14-all.xml", str(acid_ff)],
    )
    pdb = app.PDBFile(str(output))
    ff = app.ForceField("amber14-all.xml", str(acid_ff))
    assert not repair.get_unmatched(ff, pdb.topology)
    ff.createSystem(pdb.topology, nonbondedMethod=app.NoCutoff)
    terminal = list(pdb.topology.residues())[-1]
    assert {"HB1", "HXT"} <= {a.name for a in terminal.atoms()}
    assert any({a.name, b.name} == {"OXT", "HXT"} for a, b in pdb.topology.bonds())
    assert result["terminal_treatment"]["decisions"][0]["state"] == "neutral"


def test_preserve_acid_with_amber_fails_without_conversion(acid, tmp_path):
    original = acid.read_bytes()
    output = tmp_path / "out.pdb"
    with pytest.raises((ValueError, RuntimeError), match="force.field|force field"):
        run(acid, output, termini_policy="preserve")
    assert acid.read_bytes() == original
    report = json.loads(output.with_suffix(".normalization.json").read_text())
    assert report["normalization"]["terminal_treatment"]["validation"] == "failed"
    assert (
        report["normalization"]["terminal_treatment"]["decisions"][0]["state"]
        == "neutral"
    )


def test_preserve_incomplete_terminus_explains_problem(tmp_path):
    source = _terminal_input(tmp_path, hxt=True)
    with pytest.raises(ValueError, match="incomplete C-terminus at A:2"):
        run(source, tmp_path / "out.pdb", termini_policy="preserve")


def test_modified_residue_normalization_does_not_control_termini(tmp_path):
    source = _terminal_input(tmp_path, hxt=True)
    output = tmp_path / "out.pdb"
    run(source, output, fix_nonstandard_residues="never")
    assert "HXT" not in output.read_text()
    assert "OXT" in output.read_text()


@pytest.mark.parametrize(
    "legacy,policy,expected",
    [
        (False, None, "charged"),
        (True, None, "cap"),
        (True, "cap", "cap"),
        (False, "preserve", "preserve"),
    ],
)
def test_policy_config_roundtrip(tmp_path, legacy, policy, expected):
    source = _terminal_input(tmp_path)
    kw = {} if policy is None else {"termini_policy": policy}
    cfg = FixStructureConfig(
        input_pdb=source,
        forcefields=["amber14-all.xml"],
        cap_neutral_termini=legacy,
        **kw,
    )
    assert cfg.termini_policy == expected
    assert (
        FixStructureConfig.model_validate_json(cfg.model_dump_json()).termini_policy
        == expected
    )
    assert resolve_policy(policy, legacy) == expected


def test_conflicting_legacy_cap_is_rejected(tmp_path):
    with pytest.raises(ValueError, match="conflicts"):
        FixStructureConfig(
            input_pdb=_terminal_input(tmp_path),
            forcefields=["amber14-all.xml"],
            termini_policy="preserve",
            cap_neutral_termini=True,
        )


def test_cap_leaves_charged_terminus_unchanged(tmp_path):
    source = _terminal_input(tmp_path)
    charged = tmp_path / "charged.pdb"
    run(source, charged)
    output = tmp_path / "out.pdb"
    report = run(charged, output, termini_policy="cap")
    assert report["terminal_treatment"]["caps"] == []
    assert "NME" not in output.read_text()


def remove_ala_h(source, target, names):
    pdb = app.PDBFile(str(source))
    model = app.Modeller(pdb.topology, pdb.positions)
    model.delete(
        [
            a
            for a in model.topology.atoms()
            if a.residue.name == "ALA" and a.name in names
        ]
    )
    with target.open("w") as handle:
        app.PDBFile.writeFile(model.topology, model.positions, handle, keepIds=True)


@pytest.fixture
def n_terminal(tmp_path):
    source = _terminal_input(tmp_path)
    capped = tmp_path / "capped.pdb"
    run(source, capped, termini_policy="cap")
    pdb = app.PDBFile(str(capped))
    model = app.Modeller(pdb.topology, pdb.positions)
    model.delete([r for r in model.topology.residues() if r.name == "ACE"])
    source = tmp_path / "uncapped_n.pdb"
    with source.open("w") as handle:
        app.PDBFile.writeFile(model.topology, model.positions, handle, keepIds=True)
    charged = tmp_path / "charged_n.pdb"
    run(source, charged)
    return charged


def test_charged_n_ignores_ph_and_preserves_sidechain_policy(n_terminal, tmp_path):
    output = tmp_path / "out.pdb"
    run(n_terminal, output, ph=14.0, protonation_policy="assign")
    pdb = app.PDBFile(str(output))
    terms = analyze_termini(pdb.topology, pdb.positions, "preserve")
    assert terms[0]["state"] == "charged"
    assert len(terms[0]["hydrogens"]) == 3


@pytest.mark.parametrize("custom_h_names", [False, True])
def test_neutral_n_preserve_and_cap(n_terminal, tmp_path, custom_h_names):
    # Neutral NALA test template: remove one N proton and adjust total charge.
    root = ET.parse(
        Path(app.__file__).parent / "data/amber14/protein.ff14SB.xml"
    ).getroot()
    residue = copy.deepcopy(root.find("./Residues/Residue[@name='NALA']"))
    residue.set("name", "TEST_NEUTRAL_NALA")
    h = residue.find("Atom[@name='H3']")
    delta = float(h.get("charge")) - 1.0
    residue.remove(h)
    n = residue.find("Atom[@name='N']")
    n.set("charge", str(float(n.get("charge")) + delta))
    for bond in list(residue.findall("Bond")):
        if "H3" in bond.attrib.values():
            residue.remove(bond)
    ff = ET.Element("ForceField")
    ET.SubElement(ff, "Residues").append(residue)
    ff_path = tmp_path / "neutral_n_test.xml"
    ET.ElementTree(ff).write(ff_path)
    # Remove a terminal proton to establish neutral NH2, plus an unrelated H to repair.
    neutral = tmp_path / "neutral_n.pdb"
    remove_ala_h(n_terminal, neutral, {"H3", "HB1"})
    if custom_h_names:
        lines = []
        for line in neutral.read_text().splitlines():
            if line.startswith("ATOM") and line[17:20] == "ALA":
                renamed = {"H": "HN1", "H1": "HN1", "H2": "HN2"}.get(
                    line[12:16].strip()
                )
                if renamed:
                    line = repair.set_pdb_atom_name(line, renamed)
            lines.append(line)
        neutral.write_text("\n".join(lines) + "\n")
    output = tmp_path / "preserved.pdb"
    run(
        neutral,
        output,
        termini_policy="preserve",
        forcefields=["amber14-all.xml", str(ff_path)],
    )
    pdb = app.PDBFile(str(output))
    assert (
        analyze_termini(pdb.topology, pdb.positions, "preserve")[0]["state"]
        == "neutral"
    )
    app.ForceField("amber14-all.xml", str(ff_path)).createSystem(
        pdb.topology, nonbondedMethod=app.NoCutoff
    )
    capped = tmp_path / "recapped.pdb"
    run(neutral, capped, termini_policy="cap")
    assert "ACE" in capped.read_text()
    with pytest.raises((ValueError, RuntimeError), match="force.field|force field"):
        run(neutral, tmp_path / "unsupported.pdb", termini_policy="preserve")


def test_ambiguous_n_fails_in_preserve(n_terminal, tmp_path):
    # One H on a non-proline free N is insufficient evidence of its state.
    remove_ala_h(n_terminal, n_terminal, {"H2", "H3"})
    with pytest.raises(ValueError, match="Ambiguous or incomplete N-terminus"):
        run(n_terminal, tmp_path / "out.pdb", termini_policy="preserve")


def test_proline_n_hydrogen_counts():
    from cadd_md.fix_structure.termini import terminal_hydrogen_variants

    top = app.Topology()
    res = top.addResidue("PRO", top.addChain("A"), "1")
    positions = []
    for name, xyz in [
        ("N", (0, 0, 0)),
        ("CA", (0.145, 0, 0)),
        ("CD", (0, 0.145, 0)),
        ("H2", (-0.10, 0, 0)),
    ]:
        top.addAtom(
            name,
            (
                app.element.hydrogen
                if name.startswith("H")
                else (app.element.nitrogen if name == "N" else app.element.carbon)
            ),
            res,
        )
        positions.append(Vec3(*xyz))
    # Analyze N directly (C group is intentionally absent in this small fixture).
    neutral = analyze_termini(
        top, positions * unit.nanometer, "preserve", strict=False
    )[0]
    assert neutral["state"] == "neutral"
    charged = analyze_termini(top, positions * unit.nanometer, "charged", strict=False)[
        0
    ]
    variants = terminal_hydrogen_variants(
        app.Modeller(top, positions * unit.nanometer), [None], 14, [charged]
    )
    assert sorted(h for h, parent in variants[0] if parent == "N") == ["H2", "H3"]


def test_explicit_external_terminal_bond_is_not_treated():
    top = app.Topology()
    chain = top.addChain("A")
    res = top.addResidue("ALA", chain, "1")
    n = top.addAtom("N", app.element.nitrogen, res)
    c = top.addAtom("C", app.element.carbon, res)
    partner = top.addResidue("LIG", chain, "2")
    a = top.addAtom("C1", app.element.carbon, partner)
    top.addBond(c, a)
    decisions = analyze_termini(
        top,
        [Vec3(0, 0, 0), Vec3(0.2, 0, 0), Vec3(0.3, 0, 0)] * unit.nanometer,
        "charged",
        strict=False,
    )
    assert [d["terminus"] for d in decisions] == ["N"]


def test_shared_state_planner_still_rejects_acid(acid):
    from cadd_md.protein_states import plan_protein_states, protein_structure

    with pytest.raises(ValueError, match="Unsupported protonated C-terminus"):
        plan_protein_states(protein_structure(acid))


def test_cli_terminal_policy():
    parser = repair.build_arg_parser()
    args = parser.parse_args(
        [
            "in.pdb",
            "out.pdb",
            "--forcefield",
            "amber14-all.xml",
            "--termini-policy",
            "preserve",
        ]
    )
    assert args.termini_policy == "preserve"


@pytest.mark.parametrize(
    "sequence,state", [("PAA", {}), ("HAA", {"A:1": "HIE"}), ("AAA", {})]
)
def test_real_peptide_terminal_charge_and_sidechain_state(tmp_path, sequence, state):
    from test_protein_chemistry import generated_peptide

    source = tmp_path / "peptide.pdb"
    generated_peptide(source, sequence, "ALA")
    output = tmp_path / "out.pdb"
    run(source, output, residue_states=state, ph=14)
    pdb = app.PDBFile(str(output))
    terms = analyze_termini(pdb.topology, pdb.positions, "preserve")
    assert all(d["state"] == "charged" for d in terms)
    assert len(terms[0]["hydrogens"]) == (2 if sequence.startswith("P") else 3)
    app.ForceField("amber14-all.xml").createSystem(
        pdb.topology, nonbondedMethod=app.NoCutoff
    )
    if state:
        first = list(pdb.topology.residues())[0]
        assert "HE2" in {a.name for a in first.atoms()}
        assert "HD1" not in {a.name for a in first.atoms()}


def test_repeated_chain_ids_with_distinct_residues(tmp_path):
    from test_fix_structure_workflow import _ace_ala_lines

    # Independent segments retain their own caps and charged C-termini.
    first = _ace_ala_lines()
    second = []
    for line in first:
        line = repair.set_pdb_serial(line, int(line[6:11]) + 20)
        line = line[:22] + f"{int(line[22:26])+10:4d}" + line[26:]
        xyz = repair.pdb_line_xyz(line)
        second.append(repair.set_pdb_xyz(line, xyz[0] + 20, xyz[1], xyz[2]))
    source = tmp_path / "segments.pdb"
    source.write_text("\n".join(first + ["TER"] + second + ["TER", "END"]) + "\n")
    output = tmp_path / "out.pdb"
    report = run(source, output)
    decisions = report["terminal_treatment"]["decisions"]
    assert {d["residue"] for d in decisions} == {"A:2", "A:12"}


def test_cap_does_not_authorize_modified_residue_substitution(tmp_path):
    from test_fix_structure_workflow import _ace_ala_lines

    source = tmp_path / "modified.pdb"
    # A curated modified-residue name suffices to exercise the pre-repair gate.
    source.write_text(
        "\n".join(line.replace("ALA", "SEP") for line in _ace_ala_lines()) + "\nEND\n"
    )
    with pytest.raises(ValueError, match="residue substitution"):
        run(source, tmp_path / "out.pdb", termini_policy="cap")


def test_workflow_preserve_failure_retains_policy_diagnostics(acid, tmp_path):
    from cadd_md.fix_structure.workflow import FixStructureWorkflow
    from caddforge.core.job import JobStatus

    config = FixStructureConfig(
        input_pdb=acid,
        forcefields=["amber14-all.xml"],
        termini_policy="preserve",
        quiet=True,
        run_directory=tmp_path / "run",
        registry_path=tmp_path / "registry.sqlite",
    )
    workflow = FixStructureWorkflow(config)
    result = workflow.run(workflow.prepare_job())
    assert result.status == JobStatus.FAILED
    report = json.loads(result.paths["normalization"].read_text())
    assert (
        report["normalization"]["terminal_treatment"]["effective_policy"] == "preserve"
    )
    assert report["normalization"]["terminal_treatment"]["validation"] == "failed"


def test_example_pipeline_contract():
    import yaml
    from caddforge.pipeline.spec import PipelineSpec
    from cadd_md.tool import FixStructureTool, MinimizeTool

    spec = PipelineSpec.model_validate(
        yaml.safe_load(Path("examples/fix_structure/pipeline.yaml").read_text())
    )
    assert spec.stages[0].config["termini_policy"] == "charged"
    assert any(p.result_path_key == "output_pdb" for p in FixStructureTool.output_ports)
    assert any(
        p.name == "protein" and p.config_field == "protein_pdb_path"
        for p in MinimizeTool.input_ports
    )


def test_neutral_template_or_patch_with_untouched_ligand(acid, acid_ff, tmp_path):
    ligand = _pdb_atom(900, "C1", "LIG", "B", 1, 30, 30, 30, "C").replace(
        "ATOM  ", "HETATM", 1
    )
    acid.write_text(acid.read_text().replace("END\n", ligand + "\nEND\n"))
    output = tmp_path / "complex.pdb"
    run(
        acid,
        output,
        termini_policy="preserve",
        forcefields=["amber14-all.xml", str(acid_ff)],
    )
    pdb = app.PDBFile(str(output))
    ff = app.ForceField("amber14-all.xml", str(acid_ff))
    assert [r.name for r in repair.get_unmatched(ff, pdb.topology)] == ["LIG"]
    atom = next(a for a in pdb.topology.atoms() if a.residue.name == "LIG")
    assert tuple(pdb.positions.value_in_unit(unit.angstrom)[atom.index]) == (30, 30, 30)


def test_workflow_preserves_neutral_with_relative_custom_xml(
    acid, acid_ff, tmp_path, monkeypatch
):
    from cadd_md.fix_structure.workflow import FixStructureWorkflow
    from caddforge.core.job import JobStatus

    monkeypatch.chdir(tmp_path)
    config = FixStructureConfig(
        input_pdb=acid,
        forcefields=["amber14-all.xml", acid_ff.name],
        termini_policy="preserve",
        quiet=True,
        run_directory=tmp_path / "run",
        registry_path=tmp_path / "registry.sqlite",
    )
    assert config.forcefields == ["amber14-all.xml", str(acid_ff.resolve())]
    workflow = FixStructureWorkflow(config)
    result = workflow.run(workflow.prepare_job())
    assert result.status == JobStatus.COMPLETED
    assert (
        result.extra["repair_metadata"]["terminal_treatment"]["validation"] == "passed"
    )
    assert "HXT" in result.paths["output_pdb"].read_text()

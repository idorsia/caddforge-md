"""Protein-state and cross-link regression fixtures are generated in this file."""

from pathlib import Path

import pytest

from cadd_md.protein_links import detect_protein_links, validate_protein_links
from cadd_md.protein_states import plan_protein_states, protein_structure


def atom(serial, name, resname, residue, x=0.0, y=0.0, z=0.0, chain="A"):
    element = name[0]
    return (
        f"ATOM  {serial:5d} {name:>4} {resname:>3} {chain}{residue:4d}    "
        f"{x:8.3f}{y:8.3f}{z:8.3f}{1.:6.2f}{0.:6.2f}          {element:>2}  \n"
    )


def structure(tmp_path, lines):
    path = tmp_path / "generated.pdb"
    path.write_text("".join(lines))
    return protein_structure(path)


@pytest.mark.parametrize(
    "name,hydrogens,state",
    [
        ("ASH", ["HD2"], "ASH"),
        ("GLH", ["HE2"], "GLH"),
        ("HIS", ["HD1"], "HID"),
        ("HIS", ["HE2"], "HIE"),
        ("HIS", ["HD1", "HE2"], "HIP"),
        ("LYN", ["HZ1"], "LYN"),
        ("LYS", ["HZ1", "HZ2"], "LYS"),
        ("CYM", [], "CYM"),
        ("CYS", [], "CYS"),
    ],
)
def test_preserve_states_and_partial_hydrogens(tmp_path, name, hydrogens, state):
    pdb = structure(
        tmp_path,
        [atom(1, "CA", name, 1)]
        + [atom(i + 2, h, name, 1) for i, h in enumerate(hydrogens)],
    )
    record = plan_protein_states(pdb, ph=1.0)
    assert record.residues[0].state == state


@pytest.mark.parametrize(
    "name,hydrogen", [("ASP", "HD2"), ("GLU", "HE2"), ("HID", "HE2"), ("CYM", "HG")]
)
def test_contradictory_state_fails(tmp_path, name, hydrogen):
    pdb = structure(tmp_path, [atom(1, "CA", name, 1), atom(2, hydrogen, name, 1)])
    with pytest.raises(ValueError, match="A:1"):
        plan_protein_states(pdb)


def test_histidine_requires_explicit_assignment(tmp_path):
    pdb = structure(tmp_path, [atom(1, "CA", "HIS", 4)])
    with pytest.raises(ValueError, match="Unresolved histidine.*A:4"):
        plan_protein_states(pdb, ph=2)
    record = plan_protein_states(pdb, policy="assign", ph=2)
    assert record.residues[0].source == "automatic"
    assert record.residues[0].state is None
    record = plan_protein_states(pdb, states={"A:4": "HIE"})
    assert record.residues[0].state == "HIE"


def test_two_disulfides_and_free_cysteine(tmp_path):
    pdb = structure(
        tmp_path,
        [
            atom(i + 1, "SG", "CYS", i + 1, x=x)
            for i, x in enumerate([0, 2.03, 10, 12.03, 30])
        ],
    )
    record = detect_protein_links(pdb)
    assert record.protected_residue_keys() == {"A:1", "A:2", "A:3", "A:4"}
    assert len(record.links) == 2
    assert all(link.source == "geometry" for link in record.links)
    states = plan_protein_states(
        pdb, disulfide_residues=record.disulfide_residue_indices()
    )
    assert [item.state for item in states.residues] == ["CYX"] * 4 + ["CYS"]
    stretched = structure(
        tmp_path,
        [
            atom(i + 1, "SG", "CYS", i + 1, x=x)
            for i, x in enumerate([0, 2.4, 10, 12.03, 30])
        ],
    )
    assert validate_protein_links(stretched, record)[0]["distance_angstrom"] == 2.4
    damaged = structure(
        tmp_path,
        [
            atom(i + 1, "SG", "CYS", i + 1, x=x)
            for i, x in enumerate([0, 3.7, 10, 12.03, 30])
        ],
    )
    with pytest.raises(ValueError, match="3.700"):
        validate_protein_links(damaged, record)


def test_ambiguous_disulfide_fails(tmp_path):
    pdb = structure(
        tmp_path,
        [
            atom(1, "SG", "CYS", 1),
            atom(2, "SG", "CYS", 2, x=2.03),
            atom(3, "SG", "CYS", 3, x=-2.03),
        ],
    )
    with pytest.raises(ValueError, match="Ambiguous disulfide.*A:1"):
        detect_protein_links(pdb)


def generated_peptide(path: Path, sequence: str, central_name: str) -> None:
    Chem = pytest.importorskip("rdkit.Chem")
    from rdkit.Chem import AllChem

    molecule = Chem.AddHs(Chem.MolFromSequence(sequence))
    assert AllChem.EmbedMolecule(molecule, randomSeed=123) == 0
    molecule = Chem.RemoveHs(molecule)
    for atom_ in molecule.GetAtoms():
        info = atom_.GetPDBResidueInfo()
        if info.GetResidueNumber() == 2:
            info.SetResidueName(central_name)
    Chem.MolToPDBFile(molecule, str(path))


def test_blank_chain_state_map_survives_openmm_writer(tmp_path):
    pytest.importorskip("openmm")
    from cadd_md.fix_structure.repair import fix_structure

    source = tmp_path / "blank_chain.pdb"
    generated_peptide(source, "AHA", "HIS")
    source.write_text(
        "".join(
            (
                line[:21] + " " + line[22:]
                if line[:6].strip() in {"ATOM", "HETATM"}
                else line
            )
            for line in source.read_text().splitlines(keepends=True)
        )
    )
    output = tmp_path / "repaired.pdb"
    summary = fix_structure(
        input_pdb=source,
        output_pdb=output,
        forcefields=["amber14-all.xml", "amber14/tip3p.xml"],
        residue_states={"_:2": "HIE"},
        quiet=True,
    )
    record = summary["protein_states"]
    assert record["residues"][0]["state"] == "HIE"
    assert record["residues"][0]["input_residue"]["chain_id"] == ""
    assert record["residue_mappings"][-1]["_:2"] == "_:2"
    assert protein_structure(output).residues[1].name == "HIE"


@pytest.mark.parametrize(
    "sequence,state,hydrogens",
    [
        ("ADA", "ASH", {"HD2"}),
        ("ADA", "ASP", set()),
        ("AEA", "GLH", {"HE2"}),
        ("AEA", "GLU", set()),
        ("AHA", "HID", {"HD1"}),
        ("AHA", "HIE", {"HE2"}),
        ("AHA", "HIP", {"HD1", "HE2"}),
        ("AKA", "LYN", {"HZ2", "HZ3"}),
        ("AKA", "LYS", {"HZ1", "HZ2", "HZ3"}),
        ("ACA", "CYM", set()),
        ("ACA", "CYS", {"HG"}),
    ],
)
def test_real_openmm_state_roundtrip(tmp_path, sequence, state, hydrogens):
    pytest.importorskip("openmm")
    from cadd_md.fix_structure.repair import fix_structure

    source = tmp_path / "generated_peptide.pdb"
    generated_peptide(source, sequence, state)
    output = tmp_path / "repaired.pdb"
    summary = fix_structure(
        input_pdb=source,
        output_pdb=output,
        forcefields=["amber14-all.xml", "amber14/tip3p.xml"],
        ph=1,
        quiet=True,
    )
    decision = summary["protein_states"]["residues"][0]
    assert decision["state"] == state
    assert (
        set(decision["output_hydrogens"])
        & {"HD1", "HD2", "HE2", "HZ1", "HZ2", "HZ3", "HG"}
        >= hydrogens
    )
    reread = protein_structure(output)
    assert reread.residues[1].name == state
    # Trigger the unmatched-residue cleanup with a non-diagnostic H removed.
    partial = tmp_path / "partial.pdb"
    lines = output.read_text().splitlines(keepends=True)
    removed = {
        int(line[6:11])
        for line in lines
        if line[:6].strip() in {"ATOM", "HETATM"}
        and line[22:26].strip() == "2"
        and line[12:16].strip() == "HA"
    }
    retained = []
    for line in lines:
        if line[:6].strip() in {"ATOM", "HETATM"} and int(line[6:11]) in removed:
            continue
        if line.startswith("CONECT"):
            ids = [int(line[i : i + 5]) for i in range(6, len(line.rstrip()), 5)]
            if ids[0] in removed:
                continue
            ids = [i for i in ids if i not in removed]
            if len(ids) < 2:
                continue
            line = "CONECT" + "".join(f"{i:5d}" for i in ids) + "\n"
        retained.append(line)
    partial.write_text("".join(retained))
    repaired = tmp_path / "repaired_again.pdb"
    again = fix_structure(
        input_pdb=partial,
        output_pdb=repaired,
        forcefields=["amber14-all.xml", "amber14/tip3p.xml"],
        ph=13,
        quiet=True,
    )
    assert again["protein_states"]["residues"][0]["state"] == state


def test_real_automatic_assignment_is_recorded(tmp_path):
    pytest.importorskip("openmm")
    from cadd_md.fix_structure.repair import fix_structure

    source = tmp_path / "acid.pdb"
    generated_peptide(source, "ADA", "ASP")
    summary = fix_structure(
        input_pdb=source,
        output_pdb=tmp_path / "auto.pdb",
        forcefields=["amber14-all.xml", "amber14/tip3p.xml"],
        protonation_policy="assign",
        ph=1,
        quiet=True,
    )
    decision = summary["protein_states"]["residues"][0]
    assert decision["source"] == "automatic"
    assert decision["state"] == "ASH"
    # OpenMM can return None for an automatic acid choice. The recorded outcome
    # is resolved from the final hydrogen inventory, not that label alone.
    assert "A:2" in summary["protein_states"]["selected_variants"]


@pytest.mark.parametrize(
    "name,hydrogen,oxygen1,oxygen2",
    [("ASH", "HD1", "OD1", "OD2"), ("GLH", "HE1", "OE1", "OE2")],
)
def test_acid_aliases_preserve_protonated_oxygen_coordinates(
    tmp_path, name, hydrogen, oxygen1, oxygen2
):
    from cadd_md.protein_states import canonicalize_state_aliases

    source = tmp_path / "alias.pdb"
    source.write_text(
        atom(1, oxygen1, name, 1, x=1)
        + atom(2, oxygen2, name, 1, x=4)
        + atom(3, hydrogen, name, 1, x=1.95)
    )
    output = tmp_path / "canonical.pdb"
    changes = canonicalize_state_aliases(source, output)
    parsed = protein_structure(output)
    coords = {a.identity.name: a.xyz[0] for a in parsed.atoms}
    assert coords[oxygen2] == 1
    assert coords[hydrogen[:-1] + "2"] == 1.95
    assert len(changes) == 3
    assert plan_protein_states(parsed).residues[0].state == name


def test_ambiguous_preserved_terminus_fails_before_hydrogen_cleanup(tmp_path):
    from cadd_md.fix_structure.repair import fix_structure

    pytest.importorskip("openmm")
    source = tmp_path / "terminal.pdb"
    generated_peptide(source, "AAA", "ALA")
    lines = source.read_text().splitlines(keepends=True)
    # Synthetic HXT is intentionally unsupported by the standard terminal template.
    offset = next(i for i, line in enumerate(lines) if line.startswith("CONECT"))
    lines.insert(offset, atom(900, "HXT", "ALA", 3, x=1))
    source.write_text("".join(lines))
    with pytest.raises(ValueError, match="Ambiguous or incomplete"):
        fix_structure(
            input_pdb=source,
            output_pdb=tmp_path / "out.pdb",
            forcefields=["amber14-all.xml"],
            quiet=True,
            termini_policy="preserve",
        )
    assert (tmp_path / "out.normalization.json").is_file()


def generated_disulfide(path: Path) -> None:
    from rdkit import Chem

    first = path.parent / "first.pdb"
    second = path.parent / "second.pdb"
    generated_peptide(first, "ACA", "CYS")
    generated_peptide(second, "ACA", "CYS")
    a = Chem.MolFromPDBFile(str(first), removeHs=False)
    b = Chem.MolFromPDBFile(str(second), removeHs=False)
    for at in b.GetAtoms():
        at.GetPDBResidueInfo().SetChainId("B")
        point = b.GetConformer().GetAtomPosition(at.GetIdx())
        point.x += 2.03
        b.GetConformer().SetAtomPosition(at.GetIdx(), point)
    combined = Chem.CombineMols(a, b)
    Chem.MolToPDBFile(combined, str(path))


def test_real_disulfide_roundtrip_and_recorded_stretch(tmp_path):
    pytest.importorskip("openmm")
    from cadd_md.fix_structure.repair import fix_structure

    source = tmp_path / "disulfide.pdb"
    generated_disulfide(source)
    output = tmp_path / "bonded.pdb"
    summary = fix_structure(
        input_pdb=source,
        output_pdb=output,
        forcefields=["amber14-all.xml", "amber14/tip3p.xml"],
        quiet=True,
    )
    assert [r["state"] for r in summary["protein_states"]["residues"]] == ["CYX", "CYX"]
    assert summary["protein_links"]["links"][0]["source"] == "geometry"
    # Preserve serialized CONECT while stretching beyond the detector's cutoff.
    lines = []
    for line in output.read_text().splitlines(keepends=True):
        if line[:6].strip() in {"ATOM", "HETATM"} and line[21] == "B":
            line = line[:30] + f"{float(line[30:38]) + .37:8.3f}" + line[38:]
        lines.append(line)
    stretched = tmp_path / "stretched.pdb"
    stretched.write_text("".join(lines))
    again = fix_structure(
        input_pdb=stretched,
        output_pdb=tmp_path / "repaired_stretched.pdb",
        forcefields=["amber14-all.xml", "amber14/tip3p.xml"],
        quiet=True,
    )
    assert [r["state"] for r in again["protein_states"]["residues"]] == ["CYX", "CYX"]
    assert again["protein_links"]["links"][0]["source"] == "CONECT"
    assert again["protein_links_validation"][0]["distance_angstrom"] == pytest.approx(
        2.4
    )

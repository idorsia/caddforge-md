"""Generated chemistry fixtures for docking, GRAND, and Amber identity boundaries."""

import json

import pytest

from cadd_md.protein_handoff import (
    add_preserved_protein_hydrogens,
    canonicalize_protein_states,
    export_residue_mapping,
    remap_protein_records,
    unchanged_residue_mapping,
    normalize_pdb4amber_ter_serials,
)
from cadd_md.protein_links import detect_protein_links, write_protein_links
from cadd_md.protein_states import plan_protein_states, protein_structure
from cadd_md.structure_contract import read_pdb, write_pdb_subset
from test_protein_chemistry import atom, generated_peptide, generated_disulfide


@pytest.mark.parametrize(
    "sequence,state",
    [
        ("ADA", "ASH"),
        ("AEA", "GLH"),
        ("AHA", "HIP"),
        ("AKA", "LYN"),
        ("ACA", "CYM"),
        ("ACA", "CYS"),
    ],
)
def test_real_grand_hydrogen_and_representative_boundary_preserves_states(
    tmp_path, sequence, state
):
    pytest.importorskip("openmm")
    import numpy as np
    from openmm import app, unit
    from cadd_md.grand.topology import (
        write_topology,
        read_topology,
        write_trajectory_subset,
    )
    from cadd_md.grand.selection_stage import _validate_protein_export

    source = tmp_path / "generated.pdb"
    generated_peptide(source, sequence, state)
    lines = []
    for line in source.read_text().splitlines(keepends=True):
        if line[:6].strip() in {"ATOM", "HETATM"}:
            line = line[:21] + "Z" + f"{int(line[22:26]) + 900:4d}" + "I" + line[27:]
        lines.append(line)
    source.write_text("".join(lines))
    original = read_pdb(source)
    links = detect_protein_links(original)
    states = plan_protein_states(original)
    normalized = tmp_path / "normalized.pdb"
    mapping = write_pdb_subset(original, normalized, list(range(len(original.atoms))))
    states, links = remap_protein_records(
        states,
        links,
        export_residue_mapping(original.residues, read_pdb(normalized), mapping),
    )
    pdb = app.PDBFile(str(normalized))
    modeller = app.Modeller(pdb.topology, pdb.positions)
    forcefield = app.ForceField("amber14-all.xml", "amber14/tip3p.xml")
    add_preserved_protein_hydrogens(modeller, forcefield, states, links)
    topology_path = tmp_path / "topology.json"
    write_topology(
        modeller.topology, topology_path, protein_states=states, protein_links=links
    )
    topology = read_topology(topology_path)
    output = tmp_path / "representative.pdb"
    manifest = write_trajectory_subset(
        topology,
        np.asarray(modeller.positions.value_in_unit(unit.nanometer)),
        output,
        list(range(len(topology.atoms))),
        ligand_resname="LIG",
    )
    _validate_protein_export(topology, output, manifest)
    report = json.loads(output.with_suffix(".protein_states.json").read_text())
    assert report["residues"][0]["state"] == state
    assert len(report["residue_mappings"]) == 2
    assert "Z:902:I" in report["residue_mappings"][0]
    assert protein_structure(output).residues[1].name == state
    reread = app.PDBFile(str(output))
    assert forcefield.createSystem(reread.topology).getNumParticles() == len(
        topology.atoms
    )


def test_docking_state_contradictions_and_heavy_atom_loss_fail(tmp_path):
    source = tmp_path / "source.pdb"
    source.write_text(atom(1, "CA", "ASH", 9) + atom(2, "HD2", "ASH", 9, x=1))
    states = plan_protein_states(read_pdb(source))
    output = tmp_path / "changed.pdb"
    output.write_text(atom(1, "CA", "ASP", 9))
    # Parent labels may be restored from a pinned record when H is incomplete.
    canonicalize_protein_states(output, states, report_path=tmp_path / "valid.json")
    assert read_pdb(output).residues[0].name == "ASH"
    output.write_text(atom(1, "CB", "ASH", 9))
    with pytest.raises(ValueError, match="heavy-atom identity.*A:9"):
        canonicalize_protein_states(
            output, states, report_path=tmp_path / "invalid.json"
        )
    source.write_text(atom(1, "CA", "HID", 9) + atom(2, "HD1", "HID", 9))
    states = plan_protein_states(read_pdb(source))
    output.write_text(atom(1, "CA", "HIE", 9) + atom(2, "HE2", "HIE", 9))
    with pytest.raises(ValueError, match="changed state at A:9"):
        canonicalize_protein_states(
            output, states, report_path=tmp_path / "invalid.json"
        )


def test_grand_reapplies_recorded_stretched_disulfide_before_real_hydrogen_repair(
    tmp_path,
):
    pytest.importorskip("openmm")
    from openmm import app, unit, Vec3

    source = tmp_path / "generated_disulfide.pdb"
    generated_disulfide(source)
    original = read_pdb(source)
    links = detect_protein_links(original)
    states = plan_protein_states(
        original, disulfide_residues=links.disulfide_residue_indices()
    )
    parsed = app.PDBFile(str(source))
    topology = app.Topology()
    atoms = {}
    for chain in parsed.topology.chains():
        new_chain = topology.addChain(chain.id)
        for residue in chain.residues():
            new_residue = topology.addResidue(residue.name, new_chain, residue.id)
            for at in residue.atoms():
                atoms[at.index] = topology.addAtom(at.name, at.element, new_residue)
    for first, second in parsed.topology.bonds():
        if first.name != "SG" or second.name != "SG":
            topology.addBond(atoms[first.index], atoms[second.index])
    xyz = list(parsed.positions.value_in_unit(unit.nanometer))
    for at in topology.atoms():
        if at.residue.chain.id == "B":
            xyz[at.index] = xyz[at.index] + Vec3(0.037, 0, 0)
    modeller = app.Modeller(topology, xyz * unit.nanometer)
    add_preserved_protein_hydrogens(
        modeller, app.ForceField("amber14-all.xml", "amber14/tip3p.xml"), states, links
    )
    assert [r.state for r in states.residues] == ["CYX", "CYX"]
    assert sum(a.name == b.name == "SG" for a, b in modeller.topology.bonds()) == 1
    assert not any(a.name == "HG" for a in modeller.topology.atoms())


def test_amber_renumbering_rebinds_link_endpoints_without_geometry_detection(tmp_path):
    source = tmp_path / "source.pdb"
    source.write_text(
        atom(1, "SG", "CYS", 50, x=0, chain="Z")
        + atom(2, "SG", "CYS", 60, x=2.03, chain="Z")
    )
    original = read_pdb(source)
    links = detect_protein_links(original)
    states = plan_protein_states(
        original, disulfide_residues=links.disulfide_residue_indices()
    )
    output = tmp_path / "renumbered.pdb"
    output.write_text(atom(100, "SG", "CYS", 1) + atom(200, "SG", "CYS", 2, x=2.03))
    states, links = remap_protein_records(
        states, links, unchanged_residue_mapping(original, read_pdb(output))
    )
    canonicalize_protein_states(output, states, report_path=tmp_path / "states.json")
    write_protein_links(output, links)
    assert "CONECT  100  200" in output.read_text()
    assert [r.name for r in read_pdb(output).residues] == ["CYX", "CYX"]
    output.write_text(atom(100, "SG", "CYS", 1) + atom(200, "SG", "CYS", 2, x=3.7))
    with pytest.raises(ValueError, match="changed or ambiguously mapped"):
        unchanged_residue_mapping(original, read_pdb(output))


def test_pdb4amber_ter_adapter_preserves_links_and_rejects_atom_aliases(tmp_path):
    output = tmp_path / "amber.pdb"
    output.write_text(
        atom(1, "SG", "CYS", 1)
        + "TER       1\n"
        + atom(2, "SG", "CYS", 2, x=2.03, chain="B")
        + "TER       2\nCONECT    1    2\n"
    )
    with pytest.raises(ValueError, match="Duplicate atom/TER"):
        read_pdb(output)
    normalize_pdb4amber_ter_serials(output, tmp_path / "adapted")
    restored = read_pdb(output)
    assert len(restored.cross_links) == 1
    assert restored.ter_count == 2
    assert (tmp_path / "adapted/pdb4amber_raw.pdb").is_file()
    output.write_text(
        atom(1, "SG", "CYS", 1)
        + atom(1, "SG", "CYS", 2, x=2.03)
        + "TER       1\nCONECT    1    1\n"
    )
    with pytest.raises(ValueError, match="Duplicate atom"):
        normalize_pdb4amber_ter_serials(output, tmp_path / "rejected")
    assert (
        json.loads(
            (tmp_path / "rejected/pdb4amber_ter_adapter.validation.json").read_text()
        )["valid"]
        is False
    )


@pytest.mark.external
@pytest.mark.parametrize(
    "sequence,state,charge",
    [
        ("ADA", "ASH", 0),
        ("AEA", "GLH", 0),
        ("AHA", "HIP", 1),
        ("AKA", "LYN", 0),
        ("ACA", "CYM", -1),
        (None, "CYX", 0),
    ],
)
def test_real_amber_preserving_adapter_templates_and_disulfide(
    tmp_path, sequence, state, charge
):
    """Public Amber templates and generated peptides; no external coordinates."""
    import subprocess
    import sys
    from pathlib import Path

    pytest.importorskip("openmm")
    from openmm import app, unit
    from cadd_md.fix_structure.repair import fix_structure

    binary_dir = Path(sys.executable).parent
    pdb4amber = binary_dir / "pdb4amber"
    tleap = binary_dir / "tleap"
    if not pdb4amber.is_file() or not tleap.is_file():
        pytest.skip("AmberTools binaries are not installed beside this Python")
    source = tmp_path / "generated.pdb"
    if sequence is None:
        generated_disulfide(source)
    else:
        generated_peptide(source, sequence, state)
    repaired = tmp_path / "repaired.pdb"
    fix_structure(
        input_pdb=source,
        output_pdb=repaired,
        forcefields=["amber14-all.xml", "amber14/tip3p.xml"],
        quiet=True,
    )
    original = read_pdb(repaired)
    links = detect_protein_links(original)
    states = plan_protein_states(
        original, disulfide_residues=links.disulfide_residue_indices()
    )
    output = tmp_path / "amber.pdb"
    result = subprocess.run(
        [str(pdb4amber), "-i", str(repaired), "-o", str(output)],
        cwd=tmp_path,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr
    normalize_pdb4amber_ter_serials(output, tmp_path / "diagnostics")
    states, links = remap_protein_records(
        states, links, unchanged_residue_mapping(original, read_pdb(output))
    )
    canonicalize_protein_states(output, states, report_path=tmp_path / "states.json")
    write_protein_links(output, links)
    leap = tmp_path / "leap.in"
    leap.write_text(
        "\n".join(
            [
                "source leaprc.protein.ff14SB",
                f"PROT = loadpdb {output}",
                "check PROT",
                f"saveamberparm PROT {tmp_path / 'protein.prmtop'} {tmp_path / 'protein.rst7'}",
                "quit",
            ]
        )
    )
    result = subprocess.run(
        [str(tleap), "-f", str(leap)], cwd=tmp_path, capture_output=True, text=True
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert (tmp_path / "protein.prmtop").is_file(), result.stdout + result.stderr
    amber = app.AmberPrmtopFile(str(tmp_path / "protein.prmtop"))
    system = amber.createSystem(nonbondedMethod=app.NoCutoff)
    force = next(
        f for f in system.getForces() if f.__class__.__name__ == "NonbondedForce"
    )
    total_charge = sum(
        force.getParticleParameters(i)[0].value_in_unit(unit.elementary_charge)
        for i in range(force.getNumParticles())
    )
    assert total_charge == pytest.approx(charge, abs=1e-5)
    sulfur_bonds = [
        (a, b) for a, b in amber.topology.bonds() if a.name == b.name == "SG"
    ]
    assert len(sulfur_bonds) == (1 if state == "CYX" else 0)
    # OpenMM normalizes Amber residue labels on import; inspect the parameter
    # file's actual labels independently to test serialization.
    parmed = pytest.importorskip("parmed")
    parameters = parmed.load_file(str(tmp_path / "protein.prmtop"))
    assert [r.name for r in parameters.residues].count(state) >= 1

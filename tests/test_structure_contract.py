"""Generated coordinate records only: no experimental structures or run inputs."""

from pathlib import Path

import pytest

from cadd_md.structure_contract import read_pdb, write_pdb_subset


def atom(
    serial: int,
    *,
    chain: str = "A",
    residue: int = 1,
    name: str = "CA",
    resname: str = "ALA",
    alt: str = "",
    insertion: str = "",
    occupancy: float = 1,
    x: float = 0,
) -> str:
    element = "S" if name == "SG" else "C"
    return (
        f"ATOM  {serial:5d} {name:>4}{alt or ' '}{resname:>3} {chain}{residue:4d}{insertion or ' '}   "
        f"{x:8.3f}{0.:8.3f}{0.:8.3f}{occupancy:6.2f}{0.:6.2f}          {element:>2}  \n"
    )


def source(tmp_path: Path, text: str) -> Path:
    path = tmp_path / "generated.pdb"
    path.write_text(text)
    return path


@pytest.mark.parametrize("size", [99999, 100000, 200002])
def test_atom_serial_boundary_and_multiple_wraps(tmp_path, size):
    # Ten distinct sites per residue keep residue IDs valid independently.
    lines = [
        atom(
            (i % 99999) + 1,
            chain="A" if i // 10 < 9999 else "B",
            residue=(i // 10) % 9999 + 1,
            name=f"C{i % 10}",
        )
        for i in range(size)
    ]
    path = source(tmp_path, "".join(lines))
    if size == 99999:
        assert len(read_pdb(path).atoms) == size
    else:
        with pytest.raises(ValueError, match="Duplicate atom/TER serial"):
            read_pdb(path)


def test_residue_count_above_9999_is_valid_across_unique_chains(tmp_path):
    path = source(
        tmp_path,
        "".join(
            atom(i + 1, chain="A" if i < 9999 else "B", residue=i % 9999 + 1)
            for i in range(10001)
        ),
    )
    structure = read_pdb(path)
    assert len(structure.residues) == 10001
    out = tmp_path / "export.pdb"
    mapping = write_pdb_subset(structure, out, list(range(10001)))
    assert len(set(mapping.export_residues.values())) == 10001
    assert len(read_pdb(out).residues) == 10001


@pytest.mark.parametrize(
    "text,match",
    [
        (atom(1) + atom(1, name="SG") + "CONECT    1    1\n", "Duplicate atom"),
        (atom(1) + "CONECT    1 9999\n", "endpoint"),
        (atom(1) + "TER       2\n" + atom(3), "Repeated residue identity"),
        (atom(1) + atom(2), "Duplicate/empty atom"),
        (atom(1).replace("    1", "A0001", 1), "decimal PDB"),
        (atom(1) + "TER       1\n", "Duplicate atom/TER serial"),
        ("MODEL        1\n" + atom(1) + "ENDMDL\nMODEL        2\n", "one MODEL"),
        (atom(1).replace("   0.000", "     nan", 1), "Non-finite"),
    ],
)
def test_rejects_ambiguous_or_invalid_records(tmp_path, text, match):
    import json

    report = tmp_path / "validation.json"
    with pytest.raises(ValueError, match=match):
        read_pdb(source(tmp_path, text), report_path=report)
    payload = json.loads(report.read_text())
    assert payload["valid"] is False
    assert payload["atom_count"] > 0


def test_insertion_codes_and_repeated_chain_labels_with_distinct_residues(tmp_path):
    structure = read_pdb(
        source(
            tmp_path,
            atom(1) + atom(2, insertion="B") + "TER       3\n" + atom(4, residue=2),
        )
    )
    assert [r.chain_index for r in structure.residues] == [0, 0, 1]
    assert [r.insertion_code for r in structure.residues] == ["", "B", ""]


def test_self_bond_with_unique_serial_is_rejected(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="self-bond"):
        read_pdb(source(tmp_path, atom(1) + "CONECT    1    1\n"))


def test_alternates_are_selected_per_residue_and_bonds_remapped(tmp_path):
    structure = read_pdb(
        source(
            tmp_path,
            atom(1, name="SG", alt="A", occupancy=0.4)
            + atom(2, name="SG", alt="B", occupancy=0.6)
            + atom(3, name="CB", alt="A", occupancy=0.4)
            + atom(4, name="CB", alt="B", occupancy=0.6)
            + atom(5, residue=2, name="SG")
            + "CONECT    1    5\nCONECT    2    5\n",
        )
    )
    assert [a.serial for a in structure.atoms] == [2, 4, 5]
    assert structure.bonds == [(0, 2, 1)]
    assert len(structure.cross_links) == 1


def test_export_retains_crosslinks_through_renumbering(tmp_path):
    structure = read_pdb(
        source(
            tmp_path,
            atom(22, name="SG", resname="CYX", residue=2)
            + atom(6698, name="SG", resname="CYX", residue=412, x=2.03)
            + atom(7000, residue=500, resname="MOL")
            + "CONECT   22 6698\n",
        )
    )
    out = tmp_path / "protein.pdb"
    manifest = write_pdb_subset(structure, out, [0, 1])
    restored = read_pdb(out)
    assert [a.serial for a in restored.atoms] == [1, 2]
    assert restored.bonds == [(0, 1, 1)]
    assert manifest.export_atoms == {0: 1, 1: 2}
    assert manifest.residues[1].number == "412"
    assert out.with_suffix(".identity.json").is_file()
    with pytest.raises(ValueError, match="Cannot split covalent"):
        write_pdb_subset(structure, out, [0])


def test_export_counts_ter_serials_and_checks_coordinate_width(tmp_path):
    path = source(
        tmp_path,
        "".join(
            atom(i + 1, residue=i // 10 + 1, name=f"C{i % 10}") for i in range(99990)
        ),
    )
    structure = read_pdb(path)
    # Reuse atom sites in a generated topology to push the total including TER over the limit.
    base = structure.atoms[-1]
    for i in range(99990, 99999):
        structure.atoms.append(
            base.model_copy(
                update={
                    "identity": base.identity.model_copy(
                        update={"index": i, "name": f"N{i % 10}"}
                    )
                }
            )
        )
    with pytest.raises(ValueError, match="TER records exceed"):
        write_pdb_subset(structure, tmp_path / "too_large.pdb", list(range(99999)))
    structure.atoms[0].xyz = (10000.0, 0.0, 0.0)
    with pytest.raises(ValueError, match="coordinate field overflow"):
        write_pdb_subset(structure, tmp_path / "coordinate_overflow.pdb", [0])


def test_ssbond_is_preserved_without_serial_records(tmp_path):
    record = list(" " * 80)
    record[:6] = "SSBOND"
    for chain_col, number_col, number in [(15, 17, 1), (29, 31, 2)]:
        record[chain_col] = "A"
        record[number_col : number_col + 4] = f"{number:4d}"
    structure = read_pdb(
        source(
            tmp_path,
            atom(1, name="SG", residue=1)
            + atom(2, name="SG", residue=2)
            + "".join(record)
            + "\n",
        )
    )
    assert structure.bonds == [(0, 1, 1)]
    assert structure.cross_links[0].source == "SSBOND"

from __future__ import annotations

import json
from pathlib import Path

try:
    import tomllib
except ModuleNotFoundError:
    import tomli as tomllib

import pytest

from caddforge.core.job import JobStatus

import cadd_md.fix_structure.workflow as repair_workflow_mod
from cadd_md.fix_structure import repair as repair_mod
from cadd_md.fix_structure.workflow import FixStructureConfig, FixStructureWorkflow
from cadd_md.tool import FixStructureTool


def _write(path: Path, text: str = "x") -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return path



def _synthetic_repair_artifacts(source: Path, output: Path) -> dict:
    """Build a complete recorded handoff from generated protein coordinates."""
    from cadd_md.fix_structure.artifacts import artifact_manifest
    from cadd_md.protein_states import protein_structure, plan_protein_states, validate_state_output
    from cadd_md.protein_links import detect_protein_links
    from cadd_md.structure_contract import write_record
    _write(output, source.read_text())
    structure = protein_structure(output)
    states = plan_protein_states(structure)
    validate_state_output(output, states, report_path=output.with_suffix(".protein_states.json"))
    write_record(output.with_suffix(".protein_links.json"), detect_protein_links(structure))
    for key in ("normalization", "atom_aliases"):
        _write(output.with_suffix(f".{key}.json"), '{}')
    return {"protein_detected": True, "artifacts": artifact_manifest(output, protein_detected=True)}

def _pdb_atom(
    serial: int,
    name: str,
    resname: str,
    chain: str,
    resseq: int,
    x: float,
    y: float,
    z: float,
    element: str | None = None,
) -> str:
    """Format a fixed-column PDB ATOM record for normalization tests."""
    element = element or name.strip()[0]
    name_field = name if len(name) >= 4 else (" " + name).ljust(4)
    return (
        "ATOM  "
        + f"{serial:>5}"
        + " "
        + name_field[:4]
        + " "
        + f"{resname:>3}"
        + " "
        + f"{chain:1}"
        + f"{resseq:>4}"
        + " "
        + "   "
        + f"{x:8.3f}{y:8.3f}{z:8.3f}"
        + f"{1.00:6.2f}{0.00:6.2f}"
        + "          "
        + f"{element:>2}"
    )


def _assert_openmm_add_hydrogens(pdb_path: Path) -> None:
    openmm_app = pytest.importorskip("openmm.app")
    pdb = openmm_app.PDBFile(str(pdb_path))
    modeller = openmm_app.Modeller(pdb.topology, pdb.positions)
    modeller.addHydrogens(openmm_app.ForceField("amber14-all.xml"))


class _FakeElement:
    def __init__(self, symbol: str):
        self.symbol = symbol


class _FakeAtom:
    def __init__(self, name: str, index: int, residue: "_FakeResidue", symbol: str):
        self.name = name
        self.index = index
        self.residue = residue
        self.element = _FakeElement(symbol)


class _FakeResidue:
    def __init__(self, name: str, residue_id: str, chain: "_FakeChain", index: int):
        self.name = name
        self.id = residue_id
        self.chain = chain
        self.index = index
        self._atoms: list[_FakeAtom] = []

    def atoms(self):
        return iter(self._atoms)


class _FakeChain:
    def __init__(self):
        self.id = "A"
        self.index = 0
        self._residues: list[_FakeResidue] = []

    def residues(self):
        return iter(self._residues)


class _FakeTopology:
    def __init__(self, atoms: list[_FakeAtom], bonds: list[tuple[_FakeAtom, _FakeAtom]], chain: _FakeChain):
        self._atoms = atoms
        self._bonds = bonds
        self._chain = chain

    def atoms(self):
        return iter(self._atoms)

    def bonds(self):
        return iter(self._bonds)

    def chains(self):
        return iter([self._chain])

    def residues(self):
        return iter(self._chain._residues)


class _FakePositions:
    def __init__(self, positions):
        self._positions = positions

    def value_in_unit(self, _unit):
        return self._positions


class _FakeUnit:
    nanometer = "nanometer"


def test_tool_metadata_points_to_fix_structure_classes(tmp_path: Path) -> None:
    input_pdb = _write(tmp_path / "complex.pdb", "ATOM\n")
    cfg = FixStructureConfig(input_pdb=input_pdb, forcefields=["amber14-all.xml"])

    assert FixStructureTool.section == "md"
    assert FixStructureTool.name == "fix-structure"
    assert FixStructureTool.config_cls is FixStructureConfig
    assert FixStructureTool.workflow_cls is FixStructureWorkflow
    assert {port.name: port.config_field for port in FixStructureTool.input_ports} == {
        "structure": "input_pdb"
    }
    assert {port.name: port.result_path_key for port in FixStructureTool.output_ports} == {
        "repaired_structure": "output_pdb",
        "protein_states": "protein_states",
        "protein_links": "protein_links",
        "normalization": "normalization",
        "atom_aliases": "atom_aliases",
        "output_dir": "output_dir",
    }
    assert cfg.forcefields == ["amber14-all.xml"]
    assert cfg.preserve_conect is True
    assert cfg.membrane_lipid_resnames == ["POPC", "POPE"]
    assert cfg.validate_openmm_system == "auto"
    assert cfg.sanitize_mixed_residues == "auto"
    assert cfg.fix_nonstandard_residues == "auto"


def test_membrane_lipid_classification_defaults_to_popc_and_pope() -> None:
    assert repair_mod.residue_name_is_untouched("LIG") is True
    assert repair_mod.residue_name_is_untouched("POPC") is False
    assert repair_mod.residue_name_is_untouched("POPE") is False
    assert repair_mod.residue_name_is_untouched("POP") is False
    assert repair_mod.residue_name_is_untouched("POPA") is True
    assert repair_mod.residue_name_is_untouched("POPA", ["POPA"]) is False


def test_membrane_lipid_detection_handles_four_character_pdb_resnames(tmp_path: Path) -> None:
    line = "HETATM 7829  C11 POPC   19      26.737  10.595  18.205  1.00  0.00           C  "
    pdb_path = _write(tmp_path / "popc.pdb", line + "\nEND\n")

    assert line[17:20].strip() == "POP"
    assert repair_mod.pdb_line_resname(line, ["POPC", "POPE"]) == "POPC"
    assert repair_mod.count_pdb_lipid_residues(pdb_path, ["POPC", "POPE"]) == {"POPC": 1}


def test_sanitize_mixed_residue_pdb_separates_maestro_interleaved_records(tmp_path: Path) -> None:
    input_pdb = _write(
        tmp_path / "mixed.pdb",
        "\n".join(
            [
                "HETATM 5417  C11 POPC    1      21.376  27.211  17.624  1.00  0.00           C  ",
                "HETATM 5418  C14 POPC    1      21.829  25.827  19.638  1.00  0.00           C  ",
                "HETATM 5469 CL   CL      1       4.856  17.648 -46.428  1.00  0.00          Cl1-",
                "HETATM 5470  O   T3P     1       5.391   6.183  41.338  1.00  0.00           O  ",
                "HETATM 5471  H21 POPC    1      20.943  28.113  18.030  1.00  0.00           H  ",
                "HETATM 5553  H1  T3P     1       5.211   7.061  41.673  1.00  0.00           H  ",
                "END",
            ]
        )
        + "\n",
    )
    output_pdb = tmp_path / "sanitized.pdb"

    metadata = repair_mod.sanitize_mixed_residue_pdb(
        input_pdb,
        output_pdb,
        membrane_lipid_resnames=["POPC", "POPE"],
        mode="auto",
    )

    assert metadata["sanitized"] is True
    assert metadata["mixed_residue_key_count"] == 1
    assert metadata["reassigned_residue_count"] == 2
    assert metadata["reordered_atom_record_count"] > 0
    records = list(repair_mod.iter_pdb_atom_records(output_pdb, ["POPC", "POPE"]))
    assert [record["atom_name"] for record in records] == ["C11", "C14", "H21", "CL", "O", "H1"]
    assert list(repair_mod.iter_pdb_residue_names(output_pdb, ["POPC", "POPE"])) == ["POPC", "CL", "T3P"]
    by_atom = {record["atom_name"]: record for record in records}
    assert by_atom["C11"]["resseq"] == "1"
    assert by_atom["H21"]["resseq"] == "1"
    assert by_atom["CL"]["resseq"] != "1"
    assert by_atom["O"]["resseq"] != "1"
    assert by_atom["CL"]["resseq"] != by_atom["O"]["resseq"]
    assert by_atom["H1"]["resseq"] == by_atom["O"]["resseq"]


def test_sanitize_mixed_residue_pdb_leaves_clean_input_unchanged_in_auto(tmp_path: Path) -> None:
    input_pdb = _write(
        tmp_path / "clean.pdb",
        "\n".join(
            [
                "HETATM 5417  C11 POPC    1      21.376  27.211  17.624  1.00  0.00           C  ",
                "HETATM 5471  H21 POPC    1      20.943  28.113  18.030  1.00  0.00           H  ",
                "HETATM 5470  O   T3P     2       5.391   6.183  41.338  1.00  0.00           O  ",
                "HETATM 5553  H1  T3P     2       5.211   7.061  41.673  1.00  0.00           H  ",
                "END",
            ]
        )
        + "\n",
    )
    output_pdb = tmp_path / "sanitized.pdb"

    metadata = repair_mod.sanitize_mixed_residue_pdb(
        input_pdb,
        output_pdb,
        membrane_lipid_resnames=["POPC", "POPE"],
        mode="auto",
    )

    assert metadata["sanitized"] is False
    assert not output_pdb.exists()


def test_normalize_membrane_lipid_names_from_sanitized_pdb(tmp_path: Path) -> None:
    input_pdb = _write(
        tmp_path / "popc.pdb",
        "\n".join(
            [
                "HETATM 5417  C11 POPC    1      21.376  27.211  17.624  1.00  0.00           C  ",
                "HETATM 5470  O   T3P     2       5.391   6.183  41.338  1.00  0.00           O  ",
                "END",
            ]
        )
        + "\n",
    )
    chain = _FakeChain()
    lipid = _FakeResidue("POP", "1", chain, 0)
    water = _FakeResidue("T3P", "2", chain, 1)
    chain._residues.extend([lipid, water])
    atoms = [_FakeAtom("C11", 0, lipid, "C"), _FakeAtom("O", 1, water, "O")]
    lipid._atoms.append(atoms[0])
    water._atoms.append(atoms[1])
    topology = _FakeTopology(atoms, [], chain)

    counts = repair_mod.normalize_membrane_lipid_names_from_pdb(topology, input_pdb, ["POPC", "POPE"])

    assert counts == {"POPC": 1}
    assert lipid.name == "POPC"
    assert water.name == "T3P"


def test_membrane_lipid_and_untouched_residue_validation_roles() -> None:
    chain = _FakeChain()
    pop = _FakeResidue("POP", "19", chain, 0)
    unk = _FakeResidue("UNK", "1", chain, 1)
    water = _FakeResidue("HOH", "2", chain, 2)

    assert repair_mod.is_membrane_lipid_residue(pop, ["POPC", "POPE"]) is True
    assert repair_mod.residue_requires_openmm_validation(pop, ["POPC", "POPE"]) is True
    assert repair_mod.residue_requires_openmm_validation(water, ["POPC", "POPE"]) is True
    assert repair_mod.residue_requires_openmm_validation(unk, ["POPC", "POPE"]) is False


def test_validate_openmm_system_auto_triggers_only_for_configured_lipids() -> None:
    assert repair_mod.should_validate_openmm_system("auto", {}) is False
    assert repair_mod.should_validate_openmm_system("auto", {"POPC": 2}) is True
    assert repair_mod.should_validate_openmm_system("always", {}) is True
    assert repair_mod.should_validate_openmm_system("never", {"POPE": 1}) is False


def test_detect_neutral_uncapped_termini_treats_terminal_carbonyl_only_as_incomplete_cterminus(
    monkeypatch,
) -> None:
    monkeypatch.setattr(
        repair_mod,
        "require_openmm",
        lambda: (object, _FakeUnit(), object, object, object, object, object),
    )
    chain = _FakeChain()
    residue = _FakeResidue("GLY", "10", chain, 0)
    chain._residues.append(residue)
    atoms = [
        _FakeAtom("N", 0, residue, "N"),
        _FakeAtom("CA", 1, residue, "C"),
        _FakeAtom("C", 2, residue, "C"),
        _FakeAtom("O", 3, residue, "O"),
    ]
    residue._atoms.extend(atoms)
    topology = _FakeTopology(
        atoms,
        bonds=[(atoms[0], atoms[1]), (atoms[1], atoms[2]), (atoms[2], atoms[3])],
        chain=chain,
    )
    positions = _FakePositions([(0.0, 0.0, 0.0)] * len(atoms))

    terms = repair_mod.detect_neutral_uncapped_termini(topology, positions)

    assert len(terms) == 1
    assert terms[0].terminus == "C"
    assert "terminal carbonyl only" in terms[0].reason


def test_detect_neutral_uncapped_termini_does_not_cap_internal_carbonyl_only_residue(
    monkeypatch,
) -> None:
    monkeypatch.setattr(
        repair_mod,
        "require_openmm",
        lambda: (object, _FakeUnit(), object, object, object, object, object),
    )
    chain = _FakeChain()
    gly = _FakeResidue("GLY", "10", chain, 0)
    ala = _FakeResidue("ALA", "11", chain, 1)
    chain._residues.extend([gly, ala])
    atoms = [
        _FakeAtom("N", 0, gly, "N"),
        _FakeAtom("CA", 1, gly, "C"),
        _FakeAtom("C", 2, gly, "C"),
        _FakeAtom("O", 3, gly, "O"),
        _FakeAtom("N", 4, ala, "N"),
        _FakeAtom("CA", 5, ala, "C"),
        _FakeAtom("C", 6, ala, "C"),
        _FakeAtom("O", 7, ala, "O"),
        _FakeAtom("OXT", 8, ala, "O"),
    ]
    gly._atoms.extend(atoms[:4])
    ala._atoms.extend(atoms[4:])
    topology = _FakeTopology(
        atoms,
        bonds=[
            (atoms[0], atoms[1]),
            (atoms[1], atoms[2]),
            (atoms[2], atoms[3]),
            (atoms[2], atoms[4]),
            (atoms[4], atoms[5]),
            (atoms[5], atoms[6]),
            (atoms[6], atoms[7]),
            (atoms[6], atoms[8]),
        ],
        chain=chain,
    )
    positions = _FakePositions([(0.0, 0.0, 0.0)] * len(atoms))

    terms = repair_mod.detect_neutral_uncapped_termini(topology, positions)

    assert terms == []


def test_config_validation_and_defaults(tmp_path: Path, monkeypatch) -> None:
    input_pdb = _write(tmp_path / "complex.pdb", "ATOM\n")
    cfg = FixStructureConfig(input_pdb=input_pdb, forcefields="amber14-all.xml")
    wf = FixStructureWorkflow(cfg)

    assert cfg.input_pdb == input_pdb.resolve()
    assert cfg.forcefields == ["amber14-all.xml"]
    assert cfg.membrane_lipid_resnames == ["POPC", "POPE"]
    assert cfg.validate_openmm_system == "auto"
    assert cfg.sanitize_mixed_residues == "auto"
    assert wf._output_filename() == "complex_fixed.pdb"

    lipid_cfg = FixStructureConfig(
        input_pdb=input_pdb,
        forcefields=["amber14-all.xml"],
        membrane_lipid_resnames="pope",
        validate_openmm_system="always",
    )
    assert lipid_cfg.membrane_lipid_resnames == ["POPE"]
    assert lipid_cfg.validate_openmm_system == "always"

    try:
        FixStructureConfig(input_pdb=input_pdb, forcefields=[])
    except Exception as exc:
        assert "forcefields" in str(exc)
    else:
        raise AssertionError("Expected empty forcefields to fail")

    try:
        FixStructureConfig(input_pdb=input_pdb, forcefields=["amber14-all.xml"], output_filename="nested/out.pdb")
    except Exception as exc:
        assert "output_filename must be a filename" in str(exc)
    else:
        raise AssertionError("Expected path-like output_filename to fail")

    try:
        FixStructureConfig(input_pdb=input_pdb, forcefields=["amber14-all.xml"], output_filename="out.txt")
    except Exception as exc:
        assert "output_filename must end with .pdb" in str(exc)
    else:
        raise AssertionError("Expected non-PDB output_filename to fail")

    try:
        FixStructureConfig(input_pdb=input_pdb, forcefields=["amber14-all.xml"], membrane_lipid_resnames=[])
    except Exception as exc:
        assert "membrane_lipid_resnames" in str(exc)
    else:
        raise AssertionError("Expected empty membrane_lipid_resnames to fail")

    other_dir = tmp_path / "submit"
    other_dir.mkdir()
    _write(other_dir / "relative.pdb", "ATOM\n")
    monkeypatch.chdir(other_dir)
    relative_cfg = FixStructureConfig(input_pdb=Path("relative.pdb"), forcefields=["amber14-all.xml"])
    assert relative_cfg.input_pdb == (other_dir / "relative.pdb").resolve()


def test_run_local_mode_writes_results(tmp_path: Path, monkeypatch) -> None:
    input_pdb = _terminal_input(tmp_path)
    run_dir = tmp_path / "runs" / "repair_local"
    cfg = FixStructureConfig(
        input_pdb=input_pdb,
        forcefields=["amber14-all.xml", "amber14/tip3p.xml"],
        output_filename="repaired.pdb",
        run_directory=run_dir,
        registry_path=tmp_path / "registry.sqlite",
    )
    wf = FixStructureWorkflow(cfg)

    def fake_repair(**kwargs):
        assert Path.cwd() == run_dir.resolve()
        assert kwargs["input_pdb"] == input_pdb.resolve()
        assert kwargs["forcefields"] == ["amber14-all.xml", "amber14/tip3p.xml"]
        assert kwargs["temporary_dir"] == run_dir.resolve()
        assert kwargs["membrane_lipid_resnames"] == ["POPC", "POPE"]
        assert kwargs["validate_openmm_system"] == "auto"
        assert kwargs["sanitize_mixed_residues"] == "auto"
        assert kwargs["fix_nonstandard_residues"] == "auto"
        assert kwargs["protonation_policy"] == "preserve"
        assert kwargs["residue_states"] == {}
        artifacts = _synthetic_repair_artifacts(input_pdb, kwargs["output_pdb"])
        return {
            **artifacts,
            "detected_membrane_lipids": {},
            "pdb_sanitization": {"sanitized": False},
            "openmm_system_validation": {"enabled": False, "reason": "no_membrane_lipids_detected"},
        }

    monkeypatch.setattr(repair_workflow_mod, "fix_structure", fake_repair)
    job = wf.prepare_job()
    result = wf.run(job)

    assert result.status == JobStatus.COMPLETED
    assert job.tool_name == result.tool_name == "fix-structure"
    assert result.paths["output_pdb"] == run_dir / "results" / "output" / "repaired.pdb"
    assert (run_dir / "results" / "output" / "repaired.pdb").read_text(encoding="utf-8") == input_pdb.read_text()
    summary = json.loads((run_dir / "results" / "results.json").read_text(encoding="utf-8"))
    assert summary["tool_name"] == "fix-structure"
    assert summary["membrane_lipid_resnames"] == ["POPC", "POPE"]
    assert summary["validate_openmm_system"] == "auto"
    assert summary["sanitize_mixed_residues"] == "auto"
    assert summary["fix_nonstandard_residues"] == "auto"
    assert summary["repair_metadata"]["openmm_system_validation"]["enabled"] is False
    assert summary["repair_metadata"]["pdb_sanitization"]["sanitized"] is False
    assert result.extra["repair_metadata"]["detected_membrane_lipids"] == {}
    assert json.loads(result.paths["protein_states"].read_text())["policy"] == "preserve"
    assert not (run_dir / "output").exists()


def test_run_slurm_mode_runs_in_scratch_copies_back_results_and_cleans_scratch(
    tmp_path: Path,
    monkeypatch,
) -> None:
    input_pdb = _terminal_input(tmp_path)
    run_dir = tmp_path / "runs" / "repair_slurm"
    scratch = tmp_path / "scratch_area"
    cfg = FixStructureConfig(
        input_pdb=input_pdb,
        forcefields=["amber14-all.xml"],
        output_filename="repaired.pdb",
        run_directory=run_dir,
        registry_path=tmp_path / "registry.sqlite",
        backend="slurm",
    )
    wf = FixStructureWorkflow(cfg)
    monkeypatch.setenv("SLURM_JOB_ID", "123")
    monkeypatch.setattr(wf, "_resolve_work_root", lambda _run_dir: scratch)

    def fake_repair(**kwargs) -> dict:
        assert Path.cwd() == scratch
        assert kwargs["temporary_dir"] == scratch
        assert kwargs["output_pdb"] == scratch / cfg.output_dir_name / "repaired.pdb"
        return _synthetic_repair_artifacts(input_pdb, kwargs["output_pdb"])

    monkeypatch.setattr(repair_workflow_mod, "fix_structure", fake_repair)
    previous_cwd = Path.cwd()
    job = wf.prepare_job()
    result = wf.run(job)

    assert result.status == JobStatus.COMPLETED
    assert job.tool_name == result.tool_name == "fix-structure"
    assert Path.cwd() == previous_cwd
    assert (run_dir / "results" / cfg.output_dir_name / "repaired.pdb").exists()
    assert not scratch.exists()


def test_run_failure_writes_failed_result_and_cleans_scratch(tmp_path: Path, monkeypatch) -> None:
    input_pdb = _write(tmp_path / "complex.pdb", "ATOM\n")
    run_dir = tmp_path / "runs" / "repair_failure"
    scratch = tmp_path / "scratch_failure"
    cfg = FixStructureConfig(
        input_pdb=input_pdb,
        forcefields=["amber14-all.xml"],
        output_filename="repaired.pdb",
        run_directory=run_dir,
        registry_path=tmp_path / "registry.sqlite",
        backend="slurm",
    )
    wf = FixStructureWorkflow(cfg)
    monkeypatch.setenv("SLURM_JOB_ID", "123")
    monkeypatch.setattr(wf, "_resolve_work_root", lambda _run_dir: scratch)

    def fake_repair(**kwargs) -> None:
        _write(kwargs["output_pdb"].parent / "partial.txt", "partial\n")
        _write(kwargs["output_pdb"].with_suffix(".normalization.json"), '{"protonation_policy": "preserve"}')
        raise RuntimeError("repair failed")

    monkeypatch.setattr(repair_workflow_mod, "fix_structure", fake_repair)
    job = wf.prepare_job()
    result = wf.run(job)

    assert result.status == JobStatus.FAILED
    assert "repair failed" in result.metrics["error"]
    assert (run_dir / "results" / cfg.output_dir_name / "partial.txt").exists()
    assert (run_dir / "results" / "results.json").exists()
    assert (run_dir / "results" / "result_record.json").exists()
    assert not scratch.exists()
    assert json.loads(result.paths["normalization"].read_text())["protonation_policy"] == "preserve"


def test_normalize_nonstandard_residues_maps_common_modified_amino_acids(tmp_path: Path) -> None:
    input_pdb = _write(
        tmp_path / "mod.pdb",
        "\n".join(
            [
                # MSE selenomethionine -> MET, SE renamed to SD (sulfur).
                _pdb_atom(1, "N", "MSE", "A", 1, 0.0, 0.0, 0.0),
                _pdb_atom(2, "CA", "MSE", "A", 1, 1.5, 0.0, 0.0),
                _pdb_atom(3, "C", "MSE", "A", 1, 2.0, 1.4, 0.0),
                _pdb_atom(4, "O", "MSE", "A", 1, 1.3, 2.4, 0.0),
                _pdb_atom(5, "CB", "MSE", "A", 1, 2.0, -1.0, 1.0),
                _pdb_atom(6, "CG", "MSE", "A", 1, 3.5, -1.0, 1.0),
                _pdb_atom(7, "SE", "MSE", "A", 1, 4.2, -2.5, 1.5, "SE"),
                _pdb_atom(8, "CE", "MSE", "A", 1, 5.9, -2.2, 1.5),
                _pdb_atom(9, "HB2", "MSE", "A", 1, 1.7, -2.0, 0.7, "H"),
                # CSO S-hydroxycysteine -> CYS, drop the extra OD.
                _pdb_atom(10, "N", "CSO", "A", 2, 3.4, 1.5, 0.0),
                _pdb_atom(11, "CA", "CSO", "A", 2, 4.1, 2.7, 0.0),
                _pdb_atom(12, "C", "CSO", "A", 2, 5.6, 2.5, 0.0),
                _pdb_atom(13, "O", "CSO", "A", 2, 6.1, 1.4, 0.0),
                _pdb_atom(14, "CB", "CSO", "A", 2, 3.8, 3.6, 1.2),
                _pdb_atom(15, "SG", "CSO", "A", 2, 4.4, 5.0, 1.2, "S"),
                _pdb_atom(16, "OD", "CSO", "A", 2, 5.0, 6.0, 1.2, "O"),
            ]
        )
        + "\nEND\n",
    )
    output_pdb = tmp_path / "mod_out.pdb"

    metadata = repair_mod.normalize_nonstandard_residues_pdb(input_pdb, output_pdb, mode="auto")

    assert metadata["normalized"] is True
    subs = {(entry["from"], entry["to"]) for entry in metadata["substituted_residues"]}
    assert subs == {("MSE", "MET"), ("CSO", "CYS")}
    records = list(repair_mod.iter_pdb_atom_records(output_pdb))
    by_res: dict[str, set[str]] = {}
    resnames_by_res: dict[str, str] = {}
    for record in records:
        by_res.setdefault(record["resseq"], set()).add(record["atom_name"])
        resnames_by_res[record["resseq"]] = record["resname"]
    # Residues were renamed to their standard parents.
    assert resnames_by_res["1"] == "MET"
    assert resnames_by_res["2"] == "CYS"
    # MSE selenium became the MET sulfur SD; original hydrogens were dropped.
    assert "SD" in by_res["1"] and "SE" not in by_res["1"]
    assert "HB2" not in by_res["1"]
    sd_line = next(line for line in output_pdb.read_text().splitlines() if " SD  MET" in line)
    assert repair_mod.pdb_line_element(sd_line) == "S"
    # CSO modification oxygen OD was dropped; the standard CYS SG remains.
    assert "SG" in by_res["2"] and "OD" not in by_res["2"]


def test_normalize_nonstandard_residues_deprotonates_hxt_cterminus(tmp_path: Path) -> None:
    input_pdb = _write(
        tmp_path / "hxt.pdb",
        "\n".join(
            [
                _pdb_atom(1, "N", "ALA", "A", 1, 0.0, 0.0, 0.0),
                _pdb_atom(2, "CA", "ALA", "A", 1, 1.5, 0.0, 0.0),
                _pdb_atom(3, "C", "ALA", "A", 1, 2.0, 1.4, 0.0),
                _pdb_atom(4, "O", "ALA", "A", 1, 1.3, 2.4, 0.0),
                _pdb_atom(5, "CB", "ALA", "A", 1, 2.0, -1.0, 1.0),
                _pdb_atom(6, "OXT", "ALA", "A", 1, 3.3, 1.4, 0.0),
                _pdb_atom(7, "HXT", "ALA", "A", 1, 3.8, 2.2, 0.0, "H"),
            ]
        )
        + "\nEND\n",
    )
    output_pdb = tmp_path / "hxt_out.pdb"

    metadata = repair_mod.normalize_nonstandard_residues_pdb(input_pdb, output_pdb, mode="auto")

    assert metadata["normalized"] is True
    assert metadata["deprotonated_termini"][0]["removed_protons"] == ["HXT"]
    # The proton is removed but the carboxylate oxygen OXT is kept; no OXT rebuild
    # is needed because OXT already exists.
    assert metadata["reconstructed_oxt"] == []
    names = {record["atom_name"] for record in repair_mod.iter_pdb_atom_records(output_pdb)}
    assert "HXT" not in names
    assert "OXT" in names


def test_normalize_nonstandard_residues_reconstructs_missing_oxt(tmp_path: Path) -> None:
    atoms = [
        _pdb_atom(1, "N", "ILE", "A", 3, 6.3, 3.6, 0.0),
        _pdb_atom(2, "CA", "ILE", "A", 3, 7.7, 3.6, 0.0),
        _pdb_atom(3, "C", "ILE", "A", 3, 8.3, 5.0, 0.0),
        _pdb_atom(4, "O", "ILE", "A", 3, 7.6, 6.0, 0.0),
        _pdb_atom(5, "CB", "ILE", "A", 3, 8.2, 2.8, 1.2),
    ]
    input_pdb = _write(tmp_path / "nooxt.pdb", "\n".join(atoms) + "\nEND\n")

    # With reconstruction disabled, the missing OXT is left as-is.
    off_pdb = tmp_path / "off.pdb"
    off_meta = repair_mod.normalize_nonstandard_residues_pdb(
        input_pdb, off_pdb, mode="auto", reconstruct_terminal_oxt=False
    )
    assert off_meta["normalized"] is False
    assert off_meta["reconstructed_oxt"] == []

    # With reconstruction enabled, a chemically reasonable OXT is added.
    on_pdb = tmp_path / "on.pdb"
    on_meta = repair_mod.normalize_nonstandard_residues_pdb(
        input_pdb, on_pdb, mode="auto", reconstruct_terminal_oxt=True
    )
    assert on_meta["normalized"] is True
    assert len(on_meta["reconstructed_oxt"]) == 1
    oxt_records = [r for r in repair_mod.iter_pdb_atom_records(on_pdb) if r["atom_name"] == "OXT"]
    assert len(oxt_records) == 1
    oxt_line = next(line for line in on_pdb.read_text().splitlines() if " OXT" in line)
    oxt_xyz = repair_mod.pdb_line_xyz(oxt_line)
    c_xyz = (8.3, 5.0, 0.0)
    distance = sum((a - b) ** 2 for a, b in zip(oxt_xyz, c_xyz)) ** 0.5
    # OXT sits at a reasonable C-O bond length from the carboxyl carbon.
    assert 1.0 < distance < 1.5


def test_normalize_nonstandard_residues_leaves_clean_structure_unchanged(tmp_path: Path) -> None:
    input_pdb = _write(
        tmp_path / "clean.pdb",
        "\n".join(
            [
                _pdb_atom(1, "N", "ALA", "A", 1, 0.0, 0.0, 0.0),
                _pdb_atom(2, "CA", "ALA", "A", 1, 1.5, 0.0, 0.0),
                _pdb_atom(3, "C", "ALA", "A", 1, 2.0, 1.4, 0.0),
                _pdb_atom(4, "O", "ALA", "A", 1, 1.3, 2.4, 0.0),
                _pdb_atom(5, "CB", "ALA", "A", 1, 2.0, -1.0, 1.0),
                _pdb_atom(6, "OXT", "ALA", "A", 1, 3.3, 1.4, 0.0),
            ]
        )
        + "\nEND\n",
    )
    output_pdb = tmp_path / "clean_out.pdb"

    auto_meta = repair_mod.normalize_nonstandard_residues_pdb(input_pdb, output_pdb, mode="auto")
    assert auto_meta["normalized"] is False
    assert not output_pdb.exists()

    never_meta = repair_mod.normalize_nonstandard_residues_pdb(input_pdb, output_pdb, mode="never")
    assert never_meta["normalized"] is False
    assert not output_pdb.exists()


def test_normalize_nonstandard_residues_preserves_existing_nme_cap(tmp_path: Path) -> None:
    input_pdb = _write(
        tmp_path / "capped.pdb",
        "\n".join(
            [
                _pdb_atom(1, "CH3", "ACE", "A", 1, -2.0, 0.0, 0.0),
                _pdb_atom(2, "C", "ACE", "A", 1, -0.7, 0.0, 0.0),
                _pdb_atom(3, "O", "ACE", "A", 1, -0.1, 1.1, 0.0),
                _pdb_atom(4, "N", "ALA", "A", 2, 0.0, 0.0, 0.0, "N"),
                _pdb_atom(5, "CA", "ALA", "A", 2, 1.4, 0.0, 0.0),
                _pdb_atom(6, "C", "ALA", "A", 2, 2.0, 1.4, 0.0),
                _pdb_atom(7, "O", "ALA", "A", 2, 1.3, 2.4, 0.0, "O"),
                _pdb_atom(8, "CB", "ALA", "A", 2, 2.0, -1.0, 1.0),
                _pdb_atom(9, "N", "NME", "A", 3, 3.3, 1.4, 0.0, "N"),
                _pdb_atom(10, "CH3", "NME", "A", 3, 4.2, 2.0, 0.0),
                "TER",
                "END",
            ]
        )
        + "\n",
    )
    output_pdb = tmp_path / "capped_out.pdb"

    auto_output_pdb = tmp_path / "capped_auto_out.pdb"
    auto_metadata = repair_mod.normalize_nonstandard_residues_pdb(input_pdb, auto_output_pdb, mode="auto")
    assert auto_metadata["normalized"] is False
    assert auto_metadata["skipped_terminal_repairs"][0]["reason"] == "capped_by_nme"
    assert not auto_output_pdb.exists()

    metadata = repair_mod.normalize_nonstandard_residues_pdb(input_pdb, output_pdb, mode="always")

    assert metadata["normalized"] is True
    assert metadata["reconstructed_oxt"] == []
    assert metadata["skipped_terminal_repairs"] == [
        {
            "chain": "A",
            "resseq": "2",
            "icode": "",
            "resname": "ALA",
            "reason": "capped_by_nme",
        }
    ]
    assert "OXT" not in {record["atom_name"] for record in repair_mod.iter_pdb_atom_records(output_pdb)}
    _assert_openmm_add_hydrogens(output_pdb)


@pytest.mark.parametrize("chain_id", ["A", ""])
def test_normalize_nonstandard_residues_respects_ter_with_reused_chain_ids(
    tmp_path: Path,
    chain_id: str,
) -> None:
    first = [
        _pdb_atom(1, "CH3", "ACE", chain_id, 1, -2.0, 0.0, 0.0),
        _pdb_atom(2, "C", "ACE", chain_id, 1, -0.7, 0.0, 0.0),
        _pdb_atom(3, "O", "ACE", chain_id, 1, -0.1, 1.1, 0.0, "O"),
        _pdb_atom(4, "N", "ALA", chain_id, 2, 0.0, 0.0, 0.0, "N"),
        _pdb_atom(5, "CA", "ALA", chain_id, 2, 1.4, 0.0, 0.0),
        _pdb_atom(6, "C", "ALA", chain_id, 2, 2.0, 1.4, 0.0),
        _pdb_atom(7, "O", "ALA", chain_id, 2, 1.3, 2.4, 0.0, "O"),
        _pdb_atom(8, "CB", "ALA", chain_id, 2, 2.0, -1.0, 1.0),
    ]
    second = [
        _pdb_atom(9, "CH3", "ACE", chain_id, 1, 8.0, 0.0, 0.0),
        _pdb_atom(10, "C", "ACE", chain_id, 1, 9.3, 0.0, 0.0),
        _pdb_atom(11, "O", "ACE", chain_id, 1, 9.9, 1.1, 0.0, "O"),
        _pdb_atom(12, "N", "ALA", chain_id, 2, 10.0, 0.0, 0.0, "N"),
        _pdb_atom(13, "CA", "ALA", chain_id, 2, 11.4, 0.0, 0.0),
        _pdb_atom(14, "C", "ALA", chain_id, 2, 12.0, 1.4, 0.0),
        _pdb_atom(15, "O", "ALA", chain_id, 2, 11.3, 2.4, 0.0, "O"),
        _pdb_atom(16, "CB", "ALA", chain_id, 2, 12.0, -1.0, 1.0),
    ]
    input_pdb = _write(tmp_path / "segments.pdb", "\n".join(first + ["TER"] + second + ["TER", "END"]) + "\n")
    output_pdb = tmp_path / "segments_out.pdb"

    metadata = repair_mod.normalize_nonstandard_residues_pdb(input_pdb, output_pdb)

    assert len(metadata["reconstructed_oxt"]) == 2
    oxt_lines = [line for line in output_pdb.read_text().splitlines() if repair_mod.pdb_line_atom_name(line) == "OXT"]
    assert [repair_mod.pdb_line_serial(line) for line in oxt_lines] == [17, 18]
    atom_serials = [
        repair_mod.pdb_line_serial(line)
        for line in output_pdb.read_text().splitlines()
        if repair_mod.is_pdb_atom_line(line)
    ]
    assert len(atom_serials) == len(set(atom_serials))
    _assert_openmm_add_hydrogens(output_pdb)


def test_normalize_nonstandard_residues_handles_every_model(tmp_path: Path) -> None:
    def model_atoms(offset: float) -> list[str]:
        return [
            _pdb_atom(1, "N", "ALA", "A", 1, offset, 0.0, 0.0, "N"),
            _pdb_atom(2, "CA", "ALA", "A", 1, offset + 1.4, 0.0, 0.0),
            _pdb_atom(3, "C", "ALA", "A", 1, offset + 2.0, 1.4, 0.0),
            _pdb_atom(4, "O", "ALA", "A", 1, offset + 1.3, 2.4, 0.0, "O"),
            _pdb_atom(5, "CB", "ALA", "A", 1, offset + 2.0, -1.0, 1.0),
        ]

    input_pdb = _write(
        tmp_path / "models.pdb",
        "\n".join(
            ["MODEL        1"]
            + model_atoms(0.0)
            + ["ENDMDL", "MODEL        2"]
            + model_atoms(10.0)
            + ["ENDMDL", "END"]
        )
        + "\n",
    )
    output_pdb = tmp_path / "models_out.pdb"

    metadata = repair_mod.normalize_nonstandard_residues_pdb(input_pdb, output_pdb)

    assert len(metadata["reconstructed_oxt"]) == 2
    assert sum(1 for line in output_pdb.read_text().splitlines() if repair_mod.pdb_line_atom_name(line) == "OXT") == 2


def test_normalize_nonstandard_residues_skips_explicitly_bonded_terminus(tmp_path: Path) -> None:
    input_pdb = _write(
        tmp_path / "covalent.pdb",
        "\n".join(
            [
                _pdb_atom(1, "N", "ALA", "A", 1, 0.0, 0.0, 0.0, "N"),
                _pdb_atom(2, "CA", "ALA", "A", 1, 1.4, 0.0, 0.0),
                _pdb_atom(3, "C", "ALA", "A", 1, 2.0, 1.4, 0.0),
                _pdb_atom(4, "O", "ALA", "A", 1, 1.3, 2.4, 0.0, "O"),
                _pdb_atom(5, "CB", "ALA", "A", 1, 2.0, -1.0, 1.0),
                _pdb_atom(6, "N1", "LIG", "A", 2, 3.3, 1.4, 0.0, "N"),
                "CONECT    3    6",
                "END",
            ]
        )
        + "\n",
    )
    output_pdb = tmp_path / "covalent_out.pdb"

    metadata = repair_mod.normalize_nonstandard_residues_pdb(input_pdb, output_pdb)

    assert metadata["normalized"] is False
    assert metadata["reconstructed_oxt"] == []
    assert metadata["skipped_terminal_repairs"][0]["reason"] == "external_c_bond"
    assert not output_pdb.exists()


def test_missing_ile_oxt_normalization_is_openmm_template_compatible(tmp_path: Path) -> None:
    input_pdb = _write(
        tmp_path / "ile.pdb",
        "\n".join(
            [
                _pdb_atom(1, "CH3", "ACE", "A", 1, -2.0, 0.0, 0.0),
                _pdb_atom(2, "C", "ACE", "A", 1, -0.7, 0.0, 0.0),
                _pdb_atom(3, "O", "ACE", "A", 1, -0.1, 1.1, 0.0, "O"),
                _pdb_atom(4, "N", "ILE", "A", 2, 0.0, 0.0, 0.0, "N"),
                _pdb_atom(5, "CA", "ILE", "A", 2, 1.4, 0.0, 0.0),
                _pdb_atom(6, "C", "ILE", "A", 2, 2.0, 1.4, 0.0),
                _pdb_atom(7, "O", "ILE", "A", 2, 1.3, 2.4, 0.0, "O"),
                _pdb_atom(8, "CB", "ILE", "A", 2, 2.0, -1.0, 1.0),
                _pdb_atom(9, "CG1", "ILE", "A", 2, 3.4, -1.0, 1.0),
                _pdb_atom(10, "CG2", "ILE", "A", 2, 1.3, -2.3, 1.0),
                _pdb_atom(11, "CD1", "ILE", "A", 2, 4.0, -2.4, 1.0),
                "TER",
                "END",
            ]
        )
        + "\n",
    )
    output_pdb = tmp_path / "ile_out.pdb"

    metadata = repair_mod.normalize_nonstandard_residues_pdb(input_pdb, output_pdb)

    assert len(metadata["reconstructed_oxt"]) == 1
    _assert_openmm_add_hydrogens(output_pdb)


def test_hxt_deprotonation_is_openmm_template_compatible(tmp_path: Path) -> None:
    input_pdb = _write(
        tmp_path / "hxt_openmm.pdb",
        "\n".join(
            [
                _pdb_atom(1, "CH3", "ACE", "A", 1, -2.0, 0.0, 0.0),
                _pdb_atom(2, "C", "ACE", "A", 1, -0.7, 0.0, 0.0),
                _pdb_atom(3, "O", "ACE", "A", 1, -0.1, 1.1, 0.0, "O"),
                _pdb_atom(4, "N", "ALA", "A", 2, 0.0, 0.0, 0.0, "N"),
                _pdb_atom(5, "CA", "ALA", "A", 2, 1.4, 0.0, 0.0),
                _pdb_atom(6, "C", "ALA", "A", 2, 2.0, 1.4, 0.0),
                _pdb_atom(7, "O", "ALA", "A", 2, 1.3, 2.4, 0.0, "O"),
                _pdb_atom(8, "CB", "ALA", "A", 2, 2.0, -1.0, 1.0),
                _pdb_atom(9, "OXT", "ALA", "A", 2, 3.3, 1.4, 0.0, "O"),
                _pdb_atom(10, "HXT", "ALA", "A", 2, 3.8, 2.2, 0.0, "H"),
                "TER",
                "END",
            ]
        )
        + "\n",
    )
    output_pdb = tmp_path / "hxt_openmm_out.pdb"

    metadata = repair_mod.normalize_nonstandard_residues_pdb(input_pdb, output_pdb)

    assert metadata["deprotonated_termini"][0]["removed_protons"] == ["HXT"]
    _assert_openmm_add_hydrogens(output_pdb)


def test_mse_substitution_is_openmm_template_compatible(tmp_path: Path) -> None:
    input_pdb = _write(
        tmp_path / "mse_openmm.pdb",
        "\n".join(
            [
                _pdb_atom(1, "CH3", "ACE", "A", 1, -2.0, 0.0, 0.0),
                _pdb_atom(2, "C", "ACE", "A", 1, -0.7, 0.0, 0.0),
                _pdb_atom(3, "O", "ACE", "A", 1, -0.1, 1.1, 0.0, "O"),
                _pdb_atom(4, "N", "MSE", "A", 2, 0.0, 0.0, 0.0, "N"),
                _pdb_atom(5, "CA", "MSE", "A", 2, 1.4, 0.0, 0.0),
                _pdb_atom(6, "C", "MSE", "A", 2, 2.0, 1.4, 0.0),
                _pdb_atom(7, "O", "MSE", "A", 2, 1.3, 2.4, 0.0, "O"),
                _pdb_atom(8, "CB", "MSE", "A", 2, 2.0, -1.0, 1.0),
                _pdb_atom(9, "CG", "MSE", "A", 2, 3.4, -1.0, 1.0),
                _pdb_atom(10, "SE", "MSE", "A", 2, 4.2, -2.5, 1.5, "SE"),
                _pdb_atom(11, "CE", "MSE", "A", 2, 5.9, -2.2, 1.5),
                "TER",
                "END",
            ]
        )
        + "\n",
    )
    output_pdb = tmp_path / "mse_openmm_out.pdb"

    metadata = repair_mod.normalize_nonstandard_residues_pdb(input_pdb, output_pdb)

    assert metadata["substituted_residues"][0]["to"] == "MET"
    _assert_openmm_add_hydrogens(output_pdb)


# Synthetic ACE-ALA reproducer: no project structures or external services.
def _ace_ala_lines() -> list[str]:
    return [
        _pdb_atom(1, "CH3", "ACE", "A", 1, -2.0, 0.0, 0.0),
        _pdb_atom(2, "C", "ACE", "A", 1, -0.7, 0.0, 0.0),
        _pdb_atom(3, "O", "ACE", "A", 1, -0.1, 1.1, 0.0),
        _pdb_atom(4, "N", "ALA", "A", 2, 0.0, 0.0, 0.0),
        _pdb_atom(5, "CA", "ALA", "A", 2, 1.4, 0.0, 0.0),
        _pdb_atom(6, "C", "ALA", "A", 2, 2.0, 1.4, 0.0),
        _pdb_atom(7, "O", "ALA", "A", 2, 1.3, 2.4, 0.0),
        _pdb_atom(8, "CB", "ALA", "A", 2, 2.0, -1.0, 1.0),
    ]


def _terminal_input(tmp_path: Path, *, hxt: bool = False) -> Path:
    lines = _ace_ala_lines()
    if hxt:
        lines.append(_pdb_atom(9, "HXT", "ALA", "A", 2, 2.9, 1.5, 0.0, "H"))
    lines += ["TER"]
    if hxt:
        lines += ["CONECT    6    9", "CONECT    9    6"]
    return _write(tmp_path / "input.pdb", "\n".join(lines + ["END"]) + "\n")


def _run_terminal_repair(source: Path, output: Path, **kwargs: object) -> dict[str, object]:
    pytest.importorskip("openmm.app")
    return repair_mod.fix_structure(
        input_pdb=source, output_pdb=output, forcefields=["amber14-all.xml"],
        ph=7.4, quiet=True, protonation_policy="assign", **kwargs,
    )


def _assert_repair_contract(source: Path, output: Path) -> None:
    from cadd_md.protein_states import ProteinStateRecord, protein_structure, validate_state_output
    from cadd_md.protein_links import ProteinLinkRecord, validate_protein_links
    from cadd_md.structure_contract import PdbStructure, sha256_file

    app = pytest.importorskip("openmm.app")
    original = protein_structure(source)
    repaired = protein_structure(output)
    assert original is not None and repaired is not None

    def heavy_coordinates(structure: PdbStructure) -> dict[tuple[str, str, str, str], tuple[str, tuple[float, float, float]]]:
        residues = {r.index: r for r in structure.residues}
        result = {}
        for atom in structure.atoms:
            if atom.identity.element in {"H", "D"}:
                continue
            residue = residues[atom.identity.residue_index]
            name = atom.identity.name
            if residue.name == "NME" and name == "CH3":
                name = "C"
            result[(residue.chain_id, residue.number, residue.insertion_code, name)] = (
                atom.identity.element, atom.xyz,
            )
        return result

    expected, actual = heavy_coordinates(original), heavy_coordinates(repaired)
    assert all(actual[key] == value for key, value in expected.items())
    state_path = output.with_suffix(".protein_states.json")
    states = ProteinStateRecord.model_validate_json(state_path.read_text())
    assert states.output_sha256 == sha256_file(output)
    validate_state_output(output, states, report_path=state_path)
    links = ProteinLinkRecord.model_validate_json(output.with_suffix(".protein_links.json").read_text())
    validate_protein_links(repaired, links)
    pdb = app.PDBFile(str(output))
    ff = app.ForceField("amber14-all.xml")
    assert not ff.getUnmatchedResidues(pdb.topology)
    system = ff.createSystem(pdb.topology, nonbondedMethod=app.NoCutoff)
    assert system.getNumParticles() == pdb.topology.getNumAtoms()


@pytest.mark.parametrize("cap", [False, True])
@pytest.mark.parametrize("hxt", [False, True])
@pytest.mark.parametrize("preserve_conect", [False, True])
def test_terminal_repair_full_contract(tmp_path: Path, cap: bool, hxt: bool, preserve_conect: bool) -> None:
    source = _terminal_input(tmp_path, hxt=hxt)
    before = source.read_bytes()
    output = tmp_path / "repaired.pdb"
    _run_terminal_repair(source, output, cap_neutral_termini=cap, preserve_conect=preserve_conect)
    assert source.read_bytes() == before
    _assert_repair_contract(source, output)
    structure = repair_mod.protein_structure(output)
    nme = [r for r in structure.residues if r.name == "NME"]
    assert len(nme) == int(cap)
    assert any(a.identity.name == "OXT" for a in structure.atoms) is (not cap)
    if cap:
        assert {a.identity.name for a in structure.atoms if a.identity.residue_index == nme[0].index} == set(repair_mod.NME_ATOMS)


@pytest.mark.parametrize("cap", [False, True])
@pytest.mark.parametrize("amber_names", [False, True])
@pytest.mark.parametrize("hydrogens", [False, True])
def test_existing_nme_full_contract(tmp_path: Path, cap: bool, amber_names: bool, hydrogens: bool) -> None:
    # Obtain physically valid cap hydrogen geometry from the capped fixture.
    source = _terminal_input(tmp_path)
    capped = tmp_path / "capped.pdb"
    _run_terminal_repair(source, capped, cap_neutral_termini=True)
    lines = []
    for line in capped.read_text().splitlines(keepends=True):
        # Standard ACE/ALA/NME bonds are inferred on read. Omit connectivity
        # when removing fixture hydrogens so the supplied PDB stays valid.
        if not hydrogens and line.startswith("CONECT"):
            continue
        if repair_mod.is_pdb_atom_line(line) and line[17:20].strip() == "NME":
            if not hydrogens and repair_mod.pdb_line_is_hydrogen(line):
                continue
            if amber_names:
                name = {"C": "CH3", "H1": "HH31", "H2": "HH32", "H3": "HH33"}.get(repair_mod.pdb_line_atom_name(line))
                if name:
                    line = line[:12] + f"{name:<4}" + line[16:]
        lines.append(line)
    supplied = _write(tmp_path / "supplied.pdb", "".join(lines))
    before = supplied.read_bytes()
    output = tmp_path / "repaired.pdb"
    # Alias handling is independent of optional chemical normalization/policy.
    repair_mod.fix_structure(
        input_pdb=supplied, output_pdb=output, forcefields=["amber14-all.xml"],
        cap_neutral_termini=cap, fix_nonstandard_residues="never", quiet=True,
    )
    assert supplied.read_bytes() == before
    _assert_repair_contract(supplied, output)
    aliases = json.loads(output.with_suffix(".atom_aliases.json").read_text())["aliases"]
    nme_aliases = [a for a in aliases if a.get("stage") == "NME input canonicalization"]
    assert len(nme_aliases) == (4 if hydrogens else 1) * int(amber_names)


def test_direct_hydrogen_repair_canonicalizes_nme(tmp_path: Path) -> None:
    pytest.importorskip("openmm.app")
    source = _write(tmp_path / "input.pdb", "\n".join(_ace_ala_lines() + [
        _pdb_atom(9, "N", "NME", "A", 3, 3.3, 1.4, 0.0),
        _pdb_atom(10, "CH3", "NME", "A", 3, 4.2, 2.0, 0.0), "TER", "END",
    ]) + "\n")
    before = source.read_bytes()
    output = tmp_path / "repaired.pdb"
    summary = repair_mod.repair_hydrogens(source, output, ["amber14-all.xml"], 7.4, False, True)
    assert source.read_bytes() == before
    assert summary["nme_atom_aliases"][0]["input_atom"] == "CH3"
    _assert_repair_contract(source, output)


@pytest.mark.parametrize("old,new,element", [("CH3", "C", "C"), ("HH31", "H1", "H")])
def test_nme_aliases_are_idempotent_and_reject_collisions(tmp_path: Path, old: str, new: str, element: str) -> None:
    ace = _ace_ala_lines()[0]
    nme = _pdb_atom(9, old, "NME", "A", 3, 4.2, 2.0, 0.0, element)
    source = _write(tmp_path / "source.pdb", ace + "\n" + nme + "\n")
    output = tmp_path / "canonical.pdb"
    changes = repair_mod.canonicalize_nme_atom_names(source, output)
    assert changes[0]["output_atom"] == new
    assert output.read_text().splitlines()[0] == ace
    before = output.read_bytes()
    assert repair_mod.canonicalize_nme_atom_names(output, output) == []
    assert output.read_bytes() == before
    source.write_text(nme + "\n" + _pdb_atom(10, new, "NME", "A", 3, 5.0, 2.0, 0.0, element) + "\n")
    with pytest.raises(ValueError, match="Ambiguous NME"):
        repair_mod.canonicalize_nme_atom_names(source, output)
    source.write_text(repair_mod.set_pdb_element(nme, "O") + "\n")
    with pytest.raises(ValueError, match="Unexpected element"):
        repair_mod.canonicalize_nme_atom_names(source, output)


def test_normalization_prunes_only_deleted_connectivity_and_reserves_ter(tmp_path: Path) -> None:
    source = _terminal_input(tmp_path, hxt=True)
    source.write_text(source.read_text().replace("TER\n", "TER      10\n").replace(
        "CONECT    6    9", "CONECT    6    7    9    7\nCONECT    7    6"
    ))
    output = tmp_path / "normalized.pdb"
    repair_mod.normalize_nonstandard_residues_pdb(source, output)
    assert repair_mod.parse_conect_lines(output) == [(6, [7, 7]), (7, [6])]
    assert "TER      10\n" in output.read_text()
    oxt = next(line for line in output.read_text().splitlines() if repair_mod.pdb_line_atom_name(line) == "OXT")
    assert repair_mod.pdb_line_serial(oxt) == 11
    assert repair_mod.protein_structure(output) is not None


@pytest.mark.parametrize("bad", ["CONECT    9  999", "CONECT    6xxxxx"])
def test_normalization_does_not_hide_invalid_connectivity(tmp_path: Path, bad: str) -> None:
    source = _terminal_input(tmp_path, hxt=True)
    source.write_text(source.read_text().replace("END\n", bad + "\nEND\n"))
    with pytest.raises(ValueError, match="CONECT"):
        repair_mod.normalize_nonstandard_residues_pdb(source, tmp_path / "out.pdb")


def test_normalization_cleans_substitution_bonds(tmp_path: Path) -> None:
    # SEP -> SER deletes phosphate atoms and existing hydrogens as one operation.
    lines = [line.replace("ALA", "SEP") for line in _ace_ala_lines()]
    lines += [
        _pdb_atom(9, "OG", "SEP", "A", 2, 2.5, -1.0, 1.0, "O"),
        _pdb_atom(10, "P", "SEP", "A", 2, 3.0, -1.0, 1.0, "P"),
        _pdb_atom(11, "H", "SEP", "A", 2, 0.0, 0.0, 1.0, "H"),
        "TER", "CONECT    9    8   10", "CONECT   10    9",
        "CONECT    4   11", "CONECT   11    4", "END",
    ]
    source = _write(tmp_path / "sep.pdb", "\n".join(lines) + "\n")
    output = tmp_path / "ser.pdb"
    repair_mod.normalize_nonstandard_residues_pdb(source, output)
    assert repair_mod.parse_conect_lines(output) == [(9, [8])]
    assert repair_mod.protein_structure(output) is not None


@pytest.mark.parametrize("shared", [False, True])
def test_deleted_conect_respects_model_scope(tmp_path: Path, shared: bool) -> None:
    # Serial 9 is deleted in model 1 but is a retained atom in model 2.
    lines = []
    for model, name, element in [(1, "HXT", "H"), (2, "OXT", "O")]:
        lines += [f"MODEL     {model:4d}"] + _ace_ala_lines() + [
            _pdb_atom(9, name, "ALA", "A", 2, 2.9, 1.5, 0.0, element), "TER",
        ]
        if not shared:
            lines.append("CONECT    6    9")
        lines.append("ENDMDL")
    if shared:
        lines.append("CONECT    6    9")
    source = _write(tmp_path / "models.pdb", "\n".join(lines + ["END"]) + "\n")
    output = tmp_path / "normalized.pdb"
    if shared:
        with pytest.raises(ValueError, match="Ambiguous shared CONECT"):
            repair_mod.normalize_nonstandard_residues_pdb(source, output)
    else:
        repair_mod.normalize_nonstandard_residues_pdb(source, output)
        first, second = output.read_text().split("ENDMDL")[:2]
        assert "CONECT" not in first
        assert "CONECT    6    9" in second


def test_terminal_preserve_rejects_incomplete_terminus(tmp_path: Path) -> None:
    pytest.importorskip("openmm.app")
    source = _terminal_input(tmp_path, hxt=True)
    with pytest.raises(ValueError, match="incomplete C-terminus"):
        repair_mod.fix_structure(
            input_pdb=source,
            output_pdb=tmp_path / "out.pdb",
            forcefields=["amber14-all.xml"],
            quiet=True,
            termini_policy="preserve",
        )


def test_real_capped_workflow_publishes_sidecars(tmp_path: Path) -> None:
    pytest.importorskip("openmm.app")
    source = _terminal_input(tmp_path, hxt=True)
    config = FixStructureConfig(
        input_pdb=source, forcefields=["amber14-all.xml"], cap_neutral_termini=True,
        protonation_policy="assign", run_directory=tmp_path / "run",
        registry_path=tmp_path / "registry.sqlite", quiet=True,
    )
    workflow = FixStructureWorkflow(config)
    job = workflow.prepare_job()
    result = workflow.run(job)
    assert result.status == JobStatus.COMPLETED
    assert job.tool_name == result.tool_name == "fix-structure"
    assert result.paths["protein_states"].is_file()
    assert result.paths["protein_links"].is_file()
    _assert_repair_contract(source, result.paths["output_pdb"])


@pytest.mark.parametrize("cap", [False, True])
def test_terminal_cleanup_preserves_untouched_ligand(tmp_path: Path, cap: bool) -> None:
    source = _terminal_input(tmp_path, hxt=True)
    first = _pdb_atom(20, "C1", "LIG", "B", 1, 20.0, 0.0, 0.0, "C").replace("ATOM  ", "HETATM", 1)
    second = _pdb_atom(21, "N1", "LIG", "B", 1, 21.4, 0.0, 0.0, "N").replace("ATOM  ", "HETATM", 1)
    second = repair_mod.set_pdb_formal_charge_field(second, "1+")
    source.write_text(source.read_text().replace("END\n", "\n".join([
        first, second, "TER", "CONECT   20   21", "CONECT   21   20", "END", "",
    ])))
    output = tmp_path / "repaired.pdb"
    _run_terminal_repair(source, output, cap_neutral_termini=cap)
    ligand = [line for line in output.read_text().splitlines()
              if repair_mod.is_pdb_atom_line(line) and line[17:20] == "LIG"]
    assert len(ligand) == 2
    assert [line[30:54] for line in ligand] == [first[30:54], second[30:54]]
    assert ligand[1][78:80] == "1+"
    a, b = [repair_mod.pdb_line_serial(line) for line in ligand]
    bonds = repair_mod.parse_conect_records(output)
    assert b in bonds[a]
    assert a in bonds[b]


@pytest.mark.parametrize("change", ["rename", "move", "remove", "duplicate"])
def test_nme_canonicalization_does_not_relax_handoff(tmp_path: Path, change: str) -> None:
    from cadd_md.protein_handoff import unchanged_residue_mapping

    source = _write(tmp_path / "source.pdb", "\n".join([
        _pdb_atom(1, "N", "NME", "A", 3, 3.3, 1.4, 0.0),
        _pdb_atom(2, "CH3", "NME", "A", 3, 4.2, 2.0, 0.0), "TER", "END",
    ]) + "\n")
    canonical = tmp_path / "canonical.pdb"
    repair_mod.canonicalize_nme_atom_names(source, canonical)
    original = repair_mod.protein_structure(canonical)
    lines = canonical.read_text().splitlines(keepends=True)
    if change == "rename":
        lines[1] = repair_mod.set_pdb_atom_name(lines[1], "CA")
    elif change == "move":
        lines[1] = repair_mod.set_pdb_xyz(lines[1], 4.3, 2.0, 0.0)
    elif change == "remove":
        del lines[1]
    else:
        lines = lines[:3] + [
            _pdb_atom(3, "N", "NME", "B", 3, 3.3, 1.4, 0.0) + "\n",
            _pdb_atom(4, "C", "NME", "B", 3, 4.2, 2.0, 0.0) + "\n",
            "TER\nEND\n",
        ]
    target = _write(tmp_path / "target.pdb", "".join(lines))
    with pytest.raises(ValueError, match="changed or ambiguously mapped"):
        unchanged_residue_mapping(original, repair_mod.protein_structure(target))


def test_fix_structure_registration_and_cli(monkeypatch) -> None:
    from typer.testing import CliRunner
    from caddforge.cli.main import app

    payload = tomllib.loads((Path(__file__).parents[1] / "pyproject.toml").read_text())
    entries = payload["project"]["entry-points"]["caddforge.tools"]
    assert entries["md-fix-structure"] == "cadd_md.tool:FixStructureTool"
    assert "md-openmm-hydrogen-repair" not in entries
    monkeypatch.setenv("CADD_FORGE_DEV_PLUGINS", "cadd_md.tool:FixStructureTool")
    runner = CliRunner()
    listed = runner.invoke(app, ["list-tools"])
    assert listed.exit_code == 0, listed.output
    assert "  - fix-structure" in listed.output
    assert "  - openmm-hydrogen-repair" not in listed.output
    shown = runner.invoke(app, ["show-config", "md", "fix-structure"])
    assert shown.exit_code == 0, shown.output
    assert "input_pdb:" in shown.output
    assert "forcefields:" in shown.output
    old = runner.invoke(app, ["show-config", "md", "openmm-hydrogen-repair"])
    assert old.exit_code != 0

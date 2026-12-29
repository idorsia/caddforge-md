"""Small analytic trajectories and geometric counterexamples for CADDForge v1."""

import csv
import gzip
import json
from types import SimpleNamespace

import mdtraj as md
import numpy as np
import pytest
from rdkit import Chem

from cadd_md.stripes import InteractionSettings, StripesConfig, StripesWorkflow
from cadd_md.stripes.chemistry import Chemistry, Features
from cadd_md.stripes.extraction import extract, token
from cadd_md.stripes.geometry import Detector
from cadd_md.trajectory_metadata import topology_record


def tokens(lig, pro, xyz):
    detector = Detector(SimpleNamespace(lig=lig, pro=pro), InteractionSettings())
    return {e.token for e in detector.events(np.asarray(xyz, dtype=float))}


@pytest.mark.parametrize(
    "distance,level", [(2.8, 1), (3.1, 2), (3.49, 3), (3.51, None)]
)
def test_hbond_strength_and_direction(distance, level):
    donor = Features(donors={0: [1]})
    acceptor = Features(acceptors={2})
    coords = [[0, 0, 0], [1, 0, 0], [distance, 0, 0]]
    for a, b, role in ((donor, acceptor, "d"), (acceptor, donor, "a")):
        assert tokens(a, b, coords) == ({f"H({role}{level})"} if level else set())
        assert not tokens(a, b, [[0, 0, 0], [0, 1, 0], [distance, 0, 0]])


def test_composites_salt_and_halogen():
    a = Features(charge={0: 1}, hydrophobic={0})
    b = Features(charge={1: -1}, hydrophobic={1})
    coords = [[0, 0, 0], [4.5, 0, 0]]
    assert token(tokens(a, b, coords)) == "[BS(+)]"
    assert token(tokens(b, a, coords)) == "[BS(-)]"
    assert token(tokens(a, b, [[0, 0, 0], [4.51, 0, 0]])) == "-"
    x = Features(halogen={0: 1})
    acc = Features(acceptors={2})
    assert tokens(x, acc, [[0, 0, 0], [-1, 0, 0], [3, 0, 0]]) == {"X"}
    assert not tokens(x, acc, [[0, 0, 0], [-1, 0, 0], [0, 3, 0]])


def test_aromatic_geometries():
    a = Features(rings=[(0, 1, 2, 3)])
    b = Features(rings=[(4, 5, 6, 7)])
    plane = np.array([[1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0]])
    for other, expected in [
        (plane + [0, 0, 4], "P(f)"),
        (plane + [2, 0, 4], "P(o)"),
        (plane[:, [0, 2, 1]] + [0, 0, 4], "P(t)"),
    ]:
        assert tokens(a, b, np.vstack((plane, other))) == {expected}
    c = Features(charge={4: 1})
    for coord, expected in [
        ([0, 0, 3], "C(p)"),
        ([2, 0, 2], "C(t)"),
        ([3, 0, 0], "C(e)"),
    ]:
        xyz = np.vstack((plane, coord))
        assert tokens(a, c, xyz) == tokens(c, a, xyz) == {expected}


def source(tmp_path, ext="xtc", *, periodic=None, transform=False):
    """Serine OH accepts a hydrogen bond from methanol in frames 0, 1, 3."""
    top = md.Topology()
    res = top.add_residue("SER", top.add_chain("A"), resSeq=34)
    atoms = [
        top.add_atom(name, md.element.get_by_symbol(name[0]), res)
        for name in ("CB", "OG", "HG")
    ]
    top.add_bond(atoms[0], atoms[1])
    top.add_bond(atoms[1], atoms[2])
    ligand = top.add_residue("LIG", top.add_chain("L"), resSeq=1)
    molecule = Chem.AddHs(Chem.MolFromSmiles("CO"))
    with Chem.SDWriter(str(tmp_path / "ligand.sdf")) as w:
        w.write(Chem.RemoveHs(molecule))
    lig = [
        top.add_atom(str(a.GetIdx()), md.element.get_by_symbol(a.GetSymbol()), ligand)
        for a in molecule.GetAtoms()
    ]
    for bond in molecule.GetBonds():
        top.add_bond(lig[bond.GetBeginAtomIdx()], lig[bond.GetEndAtomIdx()])
    xyz = np.array(
        [
            [
                [4, 0, 0],
                [2.7, 0, 0],
                [2.7, 1, 0],
                [-1.4, 0, 0],
                [0, 0, 0],
                [-2, 1, 0],
                [-2, -0.5, 1],
                [-2, -0.5, -1],
                [1, 0, 0],
            ]
        ]
        * 4,
        dtype=float,
    )
    xyz[2, 3:, 0] -= 5
    if transform:
        xyz = xyz[:, :, [1, 2, 0]] + [5, 4, 3]
    traj = md.Trajectory(xyz / 10, top, time=[0, 10, 20, 30])
    if periodic:
        traj.unitcell_lengths = np.full((4, 3), 3.0)
        traj.unitcell_angles = np.array([periodic] * 4, dtype=float)
        traj.xyz[:, 3:] += traj.unitcell_vectors[:, 1, None, :]
    path = tmp_path / f"traj.{ext}"
    traj.save(str(path))
    topology = tmp_path / "topology.json"
    topology.write_text(json.dumps(topology_record(top.to_openmm())))
    return StripesConfig(
        topology_path=topology,
        trajectory_path=path,
        ligand_template_sdf=tmp_path / "ligand.sdf",
        mol_id="m",
        chunk_frames=1,
        run_directory=tmp_path / "run",
        registry_path=tmp_path / "registry.sqlite",
    )


def rows(path):
    with path.open() as f:
        return list(csv.DictReader(f))


EXPECTED = "-.-.-.-;H(d1).H(d1).-.H(d1)" + ";-.-.-.-" * 4


def test_workflow_and_occupancy(tmp_path):
    cfg = source(tmp_path)
    before = cfg.trajectory_path.read_bytes()
    w = StripesWorkflow(cfg)
    result = w.run(w.prepare_job())
    assert result.metrics["frames"] == 4
    assert rows(result.paths["stripes"]) == [{"mol_id": "m", "STRIPES": EXPECTED}]
    assert len(rows(result.paths["atoms"])) == 6
    assert rows(result.paths["residue_map"])[0]["occupancy"] == "0.75"
    stats = rows(result.paths["persistence"])[0]
    assert [
        float(stats[k])
        for k in ("runs", "max_frames", "mean_frames", "max_span_ps", "mean_span_ps")
    ] == [2, 2, 1.5, 10, 5]
    with gzip.open(result.paths["interactions"], "rt") as f:
        assert len(list(csv.DictReader(f))) == 3
    assert cfg.trajectory_path.read_bytes() == before


@pytest.mark.parametrize(
    "ext,box,rotate",
    [
        ("xtc", (90, 90, 90), False),
        ("xtc", (84, 95, 102), False),
        ("dcd", None, False),
        ("trr", None, True),
    ],
)
def test_images_formats_and_transform(tmp_path, ext, box, rotate):
    cfg = source(tmp_path, ext, periodic=box, transform=rotate)
    cfg.chunk_frames = 3
    _, manifest = extract(cfg, tmp_path)
    assert rows(tmp_path / "stripes.csv")[0]["STRIPES"] == EXPECTED
    assert manifest["segments"][0]["physical_time"] == (ext != "dcd")
    if ext == "dcd":
        assert rows(tmp_path / "persistence.csv")[0]["mean_span_ps"] == ""


def test_engine_times_and_restart_across_stride(tmp_path):
    cfg = source(tmp_path, "dcd")
    cfg = StripesConfig.model_validate(
        dict(
            cfg.model_dump(),
            stride=3,
            frame_time_segments=[
                {
                    "first_frame": 0,
                    "stop_frame": 2,
                    "first_time_ps": 12,
                    "interval_ps": 1,
                },
                {
                    "first_frame": 2,
                    "stop_frame": 4,
                    "first_time_ps": 80,
                    "interval_ps": 2,
                },
            ],
        )
    )
    extract(cfg, tmp_path)
    assert [r["mol_id"] for r in rows(tmp_path / "stripes.csv")] == [
        "m",
        "m__segment_1",
    ]
    assert [float(r["time_ps"]) for r in rows(tmp_path / "frames.csv")] == [12, 82]
    assert all(r["max_frames"] == "1" for r in rows(tmp_path / "persistence.csv"))


def test_atom_map_and_missing_hydrogens(tmp_path):
    from cadd_md.trajectory_metadata import load_topology

    cfg = source(tmp_path)
    top = load_topology(cfg.topology_path)
    cfg.ligand_atom_map_path = tmp_path / "map.json"
    cfg.ligand_atom_map_path.write_text('{"0":3,"1":4}')
    assert Chemistry(cfg, top).mapping[4] == 1
    cfg.ligand_atom_map_path.write_text('{"0":4,"1":3}')
    with pytest.raises(ValueError, match="No matching"):
        Chemistry(cfg, top)
    with pytest.raises(ValueError, match="hydrogens"):
        Chemistry(cfg, top.subset(top.select("not element H")))


def test_no_frames(tmp_path):
    cfg = source(tmp_path)
    cfg.start_frame = 22
    with pytest.raises(ValueError, match="No frames"):
        extract(cfg, tmp_path)


def test_ionizable_groups_use_bound_charge():
    from rdkit import RDConfig
    from rdkit.Chem import ChemicalFeatures

    from cadd_md.stripes.chemistry import _ligand_features

    factory = ChemicalFeatures.BuildFeatureFactory(
        RDConfig.RDDataDir + "/BaseFeatures.fdef"
    )

    def features(smiles):
        mol = Chem.AddHs(Chem.MolFromSmiles(smiles))
        return _ligand_features(
            mol,
            factory.GetFeaturesForMol(mol),
            {i: i for i in range(mol.GetNumAtoms())},
        )

    carboxylate = features("CC(=O)[O-]")
    assert carboxylate.charge == {2: -1, 3: -1}
    assert carboxylate.acceptors == {2, 3}
    assert features("CN").charge == {}
    assert features("C[NH3+]").charge == {1: 1}
    assert features("C[N+](=O)[O-]").charge == {}


def test_psf(tmp_path):
    from cadd_md.trajectory_analysis.analysis import write_psf
    from cadd_md.trajectory_metadata import load_topology

    cfg = source(tmp_path)
    psf = tmp_path / "top.psf"
    write_psf(load_topology(cfg.topology_path), psf)
    cfg.topology_path = psf
    extract(cfg, tmp_path)
    assert rows(tmp_path / "stripes.csv")[0]["STRIPES"] == EXPECTED


def test_profiles_bind_into_pipeline(tmp_path):
    from pathlib import Path

    import yaml
    from caddforge.core import ArtifactKind, ArtifactRef
    from caddforge.pipeline.executor import PipelineExecutor
    from caddforge.pipeline.spec import PipelineSpec

    from cadd_md.stripes import StripesSimilarityConfig, StripesSimilarityWorkflow
    from cadd_md.stripes.tools import StripesSimilarityTool

    cfg = source(tmp_path)
    pipe = Path(__file__).parents[1] / "examples/stripes/pipeline.yaml"
    spec = PipelineSpec.model_validate(yaml.safe_load(pipe.read_text()))
    spec.defaults.run_directory = tmp_path / "pipeline"
    spec.defaults.registry_path = cfg.registry_path
    executor = PipelineExecutor(spec, spec_path=pipe)
    w = StripesWorkflow(cfg)
    profile = w.run(w.prepare_job()).paths["stripes"]
    executor.artifacts["extract.profiles"] = ArtifactRef(
        id="extract.profiles",
        kind=ArtifactKind.FILE,
        producer_stage_id="extract",
        path=profile,
    )
    raw = executor._bind_tool_inputs(
        {"mode": "reference", "reference_paths": [profile]},
        spec.stages[1],
        StripesSimilarityTool(),
        StripesSimilarityConfig,
    )
    assert raw["input_paths"] == [profile]
    comparison = StripesSimilarityWorkflow(
        StripesSimilarityConfig(
            **raw,
            run_directory=tmp_path / "comparison",
            registry_path=cfg.registry_path,
        )
    )
    scores = rows(comparison.run(comparison.prepare_job()).paths["similarities"])
    assert len(scores) == 1
    assert (
        float(scores[0]["weighted_jaccard"])
        == float(scores[0]["original_jaccard"])
        == 1.0
    )


def test_cli_examples(tmp_path, monkeypatch):
    from importlib.metadata import EntryPoint
    from pathlib import Path

    import caddforge.plugins
    import yaml
    from caddforge.cli.main import app
    from typer.testing import CliRunner

    from cadd_md.stripes import StripesSimilarityConfig

    try:
        import tomllib
    except ModuleNotFoundError:
        import tomli as tomllib
    root = Path(__file__).parents[1]
    entries = tomllib.loads((root / "pyproject.toml").read_text())["project"][
        "entry-points"
    ]["caddforge.tools"]
    monkeypatch.delenv("CADD_FORGE_DEV_PLUGINS", raising=False)
    monkeypatch.setattr(
        caddforge.plugins,
        "_iter_tool_entry_points",
        lambda: [
            EntryPoint(name=k, value=v, group="caddforge.tools")
            for k, v in entries.items()
            if k.startswith("md-stripes")
        ],
    )
    for tool, cls, example in [
        ("stripes", StripesConfig, "extract"),
        ("stripes-similarity", StripesSimilarityConfig, "compare"),
    ]:
        r = CliRunner().invoke(app, ["show-config", "md", tool])
        assert r.exit_code == 0, r.output
        config = cls.model_validate(yaml.safe_load(r.output))
        cls.model_validate(
            yaml.safe_load((root / f"examples/stripes/{example}.yaml").read_text())
        )
        if tool == "stripes":
            assert not config.frame_time_segments


def test_amber_bonded_topology(tmp_path):
    """Minimal Amber topology sections used by the saved-trajectory reader."""
    cfg = source(tmp_path)
    path = tmp_path / "ligand.prmtop"
    with path.open("w") as f:
        f.write("%VERSION VERSION_STAMP = V0001.000\n")
        for key, values in {
            "POINTERS": [9] + [0] * 10 + [2] + [0] * 19,
            "RESIDUE_POINTER": [1, 4],
            "RESIDUE_LABEL": ["SER", "LIG"],
            "ATOM_NAME": ["CB", "OG", "HG", "C", "O", "H1", "H2", "H3", "H4"],
            "ATOMIC_NUMBER": [6, 8, 1, 6, 8, 1, 1, 1, 1],
            "BONDS_INC_HYDROGEN": [3, 6, 1, 9, 15, 1, 9, 18, 1, 9, 21, 1, 12, 24, 1],
            "BONDS_WITHOUT_HYDROGEN": [0, 3, 1, 9, 12, 1],
        }.items():
            text = isinstance(values[0], str)
            f.write(f"%FLAG {key}\n%FORMAT(" + ("20a4" if text else "10I8") + ")\n")
            for start in range(0, len(values), 10):
                f.write(
                    "".join(
                        f"{v:<4}" if text else f"{v:8d}"
                        for v in values[start : start + 10]
                    )
                    + "\n"
                )
    cfg.topology_path = path
    extract(cfg, tmp_path)
    assert rows(tmp_path / "stripes.csv")[0]["STRIPES"] == EXPECTED

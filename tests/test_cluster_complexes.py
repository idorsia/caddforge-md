"""md/cluster-complexes: joint receptor-ligand clustering on synthetic complexes.

Receptors are built from idealized residue templates around a pocket at the
origin; ligands are RDKit-embedded benzoate. Geometry is synthetic and only
serves to exercise superposition, symmetry handling and clustering logic.
"""

from __future__ import annotations

import csv
import json
import math
from pathlib import Path

import gemmi
import numpy as np
import pytest
import yaml
from caddforge.core.job import JobStatus
from rdkit import Chem
from rdkit.Chem import AllChem

pytestmark = pytest.mark.filterwarnings("ignore::DeprecationWarning")

POCKET_RESIDUES = ("ALA", "ASP", "PHE", "LEU", "VAL", "SER", "TYR", "GLU", "GLY", "ALA", "ASP", "ILE")
DISTANT_RESIDUES = ("ALA", "GLY", "SER", "LEU", "VAL", "ALA")
#: Side-chain atoms as (name, steps inward, steps tangential, steps along z).
SIDE_CHAINS = {
    "ALA": [("CB", 1, 0, 0)],
    "SER": [("CB", 1, 0, 0), ("OG", 2, 0, 0)],
    "ASP": [("CB", 1, 0, 0), ("CG", 2, 0, 0), ("OD1", 2.8, 0.8, 0), ("OD2", 2.8, -0.8, 0)],
    "GLU": [("CB", 1, 0, 0), ("CG", 1.8, 0, 0.6), ("CD", 2.6, 0, 0), ("OE1", 3.3, 0.7, 0), ("OE2", 3.3, -0.7, 0)],
    "VAL": [("CB", 1, 0, 0), ("CG1", 1.8, 0.8, 0), ("CG2", 1.8, -0.8, 0)],
    "LEU": [("CB", 1, 0, 0), ("CG", 2, 0, 0), ("CD1", 2.8, 0.8, 0), ("CD2", 2.8, -0.8, 0)],
    "ILE": [("CB", 1, 0, 0), ("CG1", 1.8, 0.8, 0), ("CG2", 1.8, -0.8, 0), ("CD1", 2.6, 1.2, 0)],
    "PHE": [("CB", 1, 0, 0), ("CG", 2, 0, 0), ("CD1", 2.5, 0.9, 0), ("CD2", 2.5, -0.9, 0),
            ("CE1", 3.4, 0.9, 0), ("CE2", 3.4, -0.9, 0), ("CZ", 3.9, 0, 0)],
    "TYR": [("CB", 1, 0, 0), ("CG", 2, 0, 0), ("CD1", 2.5, 0.9, 0), ("CD2", 2.5, -0.9, 0),
            ("CE1", 3.4, 0.9, 0), ("CE2", 3.4, -0.9, 0), ("CZ", 3.9, 0, 0), ("OH", 4.7, 0, 0)],
    "GLY": [],
}


def residue_atoms(name: str, index: int, count: int, radius: float, step: float = 1.4) -> list[tuple[str, np.ndarray]]:
    angle = 2 * math.pi * index / count
    radial = np.array([math.cos(angle), math.sin(angle), 0.0])
    tangent = np.array([-math.sin(angle), math.cos(angle), 0.0])
    up = np.array([0.0, 0.0, 1.0])
    ca = radius * radial + (1.5 if index % 2 else -1.5) * up
    atoms = [("N", ca + 1.2 * tangent), ("CA", ca), ("C", ca - 1.2 * tangent), ("O", ca - 1.2 * tangent + 1.2 * up)]
    for atom, inward, side, height in SIDE_CHAINS[name]:
        atoms.append((atom, ca - inward * step * radial + side * step * tangent + height * step * up))
    return atoms


def receptor_atoms() -> list[tuple[str, int, str, list[tuple[str, np.ndarray]]]]:
    """(chain, number, name, atoms) for a pocket ring plus distant residues."""
    residues = []
    for index, name in enumerate(POCKET_RESIDUES):
        residues.append(("A", index + 1, name, residue_atoms(name, index, len(POCKET_RESIDUES), 8.0)))
    for index, name in enumerate(DISTANT_RESIDUES):
        residues.append(("A", 50 + index, name, residue_atoms(name, index, len(DISTANT_RESIDUES), 30.0)))
    return residues


def write_receptor(path: Path, residues, *, transform=None, offset: int = 0) -> Path:
    structure = gemmi.Structure()
    model = gemmi.Model("1")
    chain = gemmi.Chain("A")
    for _, number, name, atoms in residues:
        residue = gemmi.Residue()
        residue.name = name
        residue.seqid = gemmi.SeqId(number + offset, " ")
        residue.entity_type = gemmi.EntityType.Polymer
        for atom_name, position in atoms:
            if transform is not None:
                position = transform(position[None, :])[0]
            atom = gemmi.Atom()
            atom.name = atom_name
            atom.element = gemmi.Element(atom_name[0])
            atom.pos = gemmi.Position(*map(float, position))
            residue.add_atom(atom)
        chain.add_residue(residue)
    model.add_chain(chain)
    structure.add_model(model)
    structure.setup_entities()
    path.parent.mkdir(parents=True, exist_ok=True)
    structure.write_pdb(str(path))
    return path


def benzoate() -> Chem.Mol:
    molecule = Chem.AddHs(Chem.MolFromSmiles("[O-]C(=O)c1ccccc1"))
    AllChem.EmbedMolecule(molecule, randomSeed=11)
    conformer = molecule.GetConformer()
    positions = conformer.GetPositions()
    center = positions[[atom.GetIdx() for atom in molecule.GetAtoms() if atom.GetAtomicNum() > 1]].mean(axis=0)
    for index, position in enumerate(positions - center):
        conformer.SetAtomPosition(index, position.tolist())
    molecule.SetProp("_Name", "benzoate")
    return molecule


def with_coordinates(molecule: Chem.Mol, coordinates: np.ndarray) -> Chem.Mol:
    copy = Chem.Mol(molecule)
    conformer = copy.GetConformer()
    for index, position in enumerate(coordinates):
        conformer.SetAtomPosition(index, [float(value) for value in position])
    return copy


def rigid(angle_degrees: float, translation) -> callable:
    angle = math.radians(angle_degrees)
    rotation = np.array(
        [[math.cos(angle), -math.sin(angle), 0.0], [math.sin(angle), math.cos(angle), 0.0], [0.0, 0.0, 1.0]]
    ) @ np.array([[1.0, 0.0, 0.0], [0.0, math.cos(angle / 2), -math.sin(angle / 2)],
                  [0.0, math.sin(angle / 2), math.cos(angle / 2)]])
    shift = np.asarray(translation, dtype=float)
    return lambda coordinates: coordinates @ rotation.T + shift


class Campaign:
    """Writes complexes and a fold-style pose manifest with relative paths."""

    def __init__(self, root: Path):
        self.root = root
        self.ligand = benzoate()
        self.rows: list[dict[str, str]] = []

    def add(
        self,
        pose_id: str,
        *,
        transform=None,
        ligand_coordinates: np.ndarray | None = None,
        ligand: Chem.Mol | None = None,
        residues=None,
        offset: int = 0,
        **columns: str,
    ) -> None:
        molecule = ligand or self.ligand
        coordinates = molecule.GetConformer().GetPositions() if ligand_coordinates is None else ligand_coordinates
        if transform is not None:
            coordinates = transform(coordinates)
        directory = self.root / "poses" / pose_id
        directory.mkdir(parents=True, exist_ok=True)
        Chem.MolToMolFile(with_coordinates(molecule, coordinates), str(directory / "ligand.sdf"))
        write_receptor(directory / "receptor.pdb", residues or receptor_atoms(), transform=transform, offset=offset)
        row = {
            "pose_id": pose_id,
            "ligand_id": "benzoate",
            "microstate_id": "benzoate_m1",
            "source": "structure/predict",
            "engine": "openfold3",
            "seed": "1",
            "qc_class": "plausible",
            "pose_file": f"poses/{pose_id}/ligand.sdf",
            "source_record_index": "1",
            "receptor_file": f"poses/{pose_id}/receptor.pdb",
            "complex_file": "",
            "atom_map_file": f"poses/{pose_id}/ligand.sdf",
        }
        row.update(columns)
        self.rows.append(row)

    def manifest(self, name: str = "usable_pose_manifest.csv") -> Path:
        path = self.root / name
        columns = list(dict.fromkeys(key for row in self.rows for key in row))
        with path.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=columns)
            writer.writeheader()
            writer.writerows(self.rows)
        return path


@pytest.fixture
def campaign(tmp_path):
    return Campaign(tmp_path / "predict")


@pytest.fixture
def make_config(tmp_path):
    from cadd_md.cluster_complexes import ClusterComplexesConfig

    def make(manifests, **overrides):
        values = {
            "pose_manifest_paths": manifests if isinstance(manifests, list) else [manifests],
            "group_by": ["microstate_id"],
            "run_directory": tmp_path / "run",
            "registry_path": tmp_path / "registry.sqlite",
        }
        values.update(overrides)
        return ClusterComplexesConfig.model_validate(values)

    return make


def run(config):
    from cadd_md.cluster_complexes import ClusterComplexesWorkflow

    workflow = ClusterComplexesWorkflow(config)
    job = workflow.prepare_job()
    return job, workflow.run(job)


def rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def assignment(result) -> dict[str, str]:
    return {row["pose_id"]: row["cluster_id"] for row in rows(result.paths["membership"])}


def heavy_automorphism(molecule: Chem.Mol) -> tuple[int, ...]:
    """A non-identity heavy-atom automorphism of the ligand (ring and carboxylate flip)."""
    heavy = Chem.RemoveHs(molecule)
    for match in heavy.GetSubstructMatches(heavy, uniquify=False, useChirality=False):
        if list(match) != list(range(heavy.GetNumAtoms())):
            return match
    raise AssertionError("no automorphism")


# ---------------------------------------------------------------------- primitives
def test_fit_core_rejects_outliers_and_recovers_transform():
    from cadd_md.cluster_complexes.geometry import fit_core, rmsd

    generator = np.random.default_rng(3)
    target = generator.normal(size=(20, 3)) * 5
    mobile = rigid(40, [3, -2, 7])(target)  # same atoms in another frame
    mobile[:3] += 6.0  # three displaced atoms (a moving loop)
    fit = fit_core(mobile, target, outlier_cutoff=2.0, max_iterations=5, min_core_fraction=0.5)
    assert fit.core_atoms == 17
    assert rmsd(fit.apply(mobile[3:]), target[3:]) < 1e-6
    noisy = mobile + generator.normal(scale=0.1, size=mobile.shape)
    floor = fit_core(noisy, target, outlier_cutoff=1e-6, max_iterations=5, min_core_fraction=0.5)
    assert floor.core_atoms == 10


def test_symmetric_and_sidechain_rmsd_use_equivalent_atoms():
    from cadd_md.cluster_complexes.geometry import (
        side_chain_layout,
        side_chain_rmsd,
        symmetric_rmsd,
    )

    coordinates = np.array([[0.0, 0, 0], [1, 0, 0], [2, 0, 0]])
    automorphisms = np.array([[0, 1, 2], [2, 1, 0]])
    assert symmetric_rmsd(coordinates[[2, 1, 0]], coordinates, automorphisms) == pytest.approx(0.0)
    layout = side_chain_layout(["ASP", "LEU"], [["CB", "CG", "OD1", "OD2"], ["CB", "CG", "CD1", "CD2"]])
    target = np.arange(24, dtype=float).reshape(8, 3)
    mobile = target.copy()
    mobile[[2, 3]] = mobile[[3, 2]]  # OD1/OD2 swapped
    pooled, worst, atoms = side_chain_rmsd(mobile, target, layout)
    assert (pooled, worst, atoms) == (0.0, 0.0, 8)
    mobile[5] += 3.0  # LEU CG moved: no equivalent atom
    pooled, worst, _ = side_chain_rmsd(mobile, target, layout)
    assert worst == pytest.approx(math.sqrt(27 / 4)) and pooled == pytest.approx(math.sqrt(27 / 8))
    mobile[0] = np.nan  # missing atom: skipped, and ASP is no longer swappable
    assert side_chain_rmsd(mobile, target, layout)[2] == 7


def test_contact_fingerprint_matches_brute_force_distances(tmp_path):
    from cadd_md.cluster_complexes.config import ContactSettings
    from cadd_md.cluster_complexes.contacts import contact_fingerprint, tanimoto
    from cadd_md.cluster_complexes.inputs import parse_ligand, read_receptor

    receptor = read_receptor(write_receptor(tmp_path / "r.pdb", receptor_atoms()))
    ligand = parse_ligand(Chem.MolToMolBlock(benzoate()), "benzoate")
    identity = {key: key for key in receptor.residues}
    bits = contact_fingerprint(ligand, receptor, identity, ContactSettings())
    expected_contacts, expected_polar = set(), set()
    for key, residue in receptor.residues.items():
        label = f"{key[0]}:{key[1]}{key[2]}"
        for name, position in residue.atoms.items():
            distances = np.linalg.norm(ligand.coordinates - position, axis=1)
            if distances.min() <= 4.0:
                expected_contacts.add(label)
            polar = [index for index, element in enumerate(ligand.elements) if element in {"N", "O"}]
            if residue.elements[name] in {"N", "O"} and distances[polar].min() <= 3.5:
                expected_polar.add(label)
    assert expected_contacts and {label for label, kind in bits if kind == "contact"} == expected_contacts
    assert {label for label, kind in bits if kind == "polar"} == expected_polar
    assert all(kind != "ionic" for _, kind in bits)  # no Lys/Arg in the synthetic pocket
    assert tanimoto(bits, bits) == 1.0 and tanimoto(frozenset(), frozenset()) == 1.0
    assert tanimoto(bits, frozenset()) == 0.0


def test_combined_distance_and_disabled_criteria(make_config, campaign):
    from cadd_md.cluster_complexes.clustering import combined_distance

    campaign.add("p1")
    config = make_config(campaign.manifest())
    metrics = {"ligand_rmsd": 0.75, "pocket_ca_rmsd": 0.9, "sidechain_rmsd": float("nan"),
               "sidechain_max_residue_rmsd": 3.0, "interaction_similarity": 0.7}
    assert combined_distance(metrics, config) == pytest.approx(1.5)  # (1 - 0.7) / 0.2
    config.criteria.interaction_similarity = None
    assert combined_distance(metrics, config) == pytest.approx(0.9)
    config.criteria.sidechain_aggregate = "max_residue"
    assert combined_distance(metrics, config) == pytest.approx(2.0)
    with pytest.raises(ValueError, match="at least one"):
        make_config(campaign.manifest(), criteria={
            "ligand_rmsd_angstrom": None, "pocket_ca_rmsd_angstrom": None,
            "sidechain_rmsd_angstrom": None, "interaction_similarity": None,
        })


# ---------------------------------------------------------------------- clustering
def test_rigid_frames_and_symmetric_flips_join_one_cluster(make_config, campaign):
    flip = heavy_automorphism(campaign.ligand)
    coordinates = campaign.ligand.GetConformer().GetPositions()
    heavy = [atom.GetIdx() for atom in campaign.ligand.GetAtoms() if atom.GetAtomicNum() > 1]
    flipped = coordinates.copy()
    flipped[heavy] = coordinates[[heavy[index] for index in flip]]
    campaign.add("p1")
    campaign.add("p2", transform=rigid(70, [12, -5, 3]))
    campaign.add("p3", ligand_coordinates=flipped, transform=rigid(-30, [-4, 8, 1]))
    _, result = run(make_config(campaign.manifest()))
    assert result.status == JobStatus.COMPLETED, result.metrics
    assert len(set(assignment(result).values())) == 1
    for row in rows(result.paths["membership"]):
        assert float(row["ligand_rmsd_to_representative"]) < 1e-3
        assert float(row["pocket_ca_rmsd_to_representative"]) < 1e-3
    pockets = json.loads(result.paths["pockets"].read_text())["groups"][0]
    assert pockets["ligand_automorphisms"] >= 4
    assert all(int(entry["residue"].split(":")[1]) < 50 for entry in pockets["pocket"])


def test_different_side_chain_conformation_with_same_pose_separates(make_config, campaign):
    moved = []
    for chain, number, name, atoms in receptor_atoms():
        if name == "PHE":
            atoms = [(atom, position + (np.array([0, 0, 5.0]) if atom not in {"N", "CA", "C", "O", "CB"} else 0))
                     for atom, position in atoms]
        moved.append((chain, number, name, atoms))
    campaign.add("p1")
    campaign.add("p2", transform=rigid(20, [1, 2, 3]))
    campaign.add("p3", residues=moved)
    _, result = run(make_config(campaign.manifest()))
    clusters = assignment(result)
    assert clusters["p1"] == clusters["p2"] != clusters["p3"]
    representative = {row["cluster_id"]: row for row in rows(result.paths["representatives_manifest"])}
    assert len(representative) == 2


def test_max_residue_aggregate_is_more_sensitive_than_pooled(make_config, campaign):
    moved = []
    for chain, number, name, atoms in receptor_atoms():
        if name == "PHE":
            atoms = [(atom, position + (np.array([0, 0, 2.5]) if atom not in {"N", "CA", "C", "O", "CB"} else 0))
                     for atom, position in atoms]
        moved.append((chain, number, name, atoms))
    campaign.add("p1")
    campaign.add("p2", residues=moved)
    manifest = campaign.manifest()
    _, pooled = run(make_config(manifest, run_directory=campaign.root.parent / "pooled"))
    assert len(set(assignment(pooled).values())) == 1
    _, strict = run(make_config(
        manifest, run_directory=campaign.root.parent / "strict",
        criteria={"sidechain_aggregate": "max_residue", "interaction_similarity": None},
    ))
    assert len(set(assignment(strict).values())) == 2


def test_ligand_displacement_separates_and_medoid_is_central(make_config, campaign):
    coordinates = campaign.ligand.GetConformer().GetPositions()
    for index, shift in enumerate((0.0, 0.4, 0.8)):
        campaign.add(f"close{index}", ligand_coordinates=coordinates + [shift, 0, 0])
    campaign.add("far", ligand_coordinates=coordinates + [0, 0, 3.0])
    _, result = run(make_config(campaign.manifest(), criteria={"interaction_similarity": None}))
    clusters = assignment(result)
    assert clusters["close0"] == clusters["close1"] == clusters["close2"] != clusters["far"]
    summary = {row["cluster_id"]: row for row in rows(result.paths["clusters"])}
    big = summary[clusters["close0"]]
    assert big["representative_pose_id"] == "close1"
    assert json.loads(big["support"]) == {"engine": {"openfold3": 3}, "seed": {"1": 3}, "source": {"structure/predict": 3}}
    pairs = list(csv.DictReader(__import__("gzip").open(result.paths["pairwise_metrics"], "rt")))
    assert len(pairs) == 6


def test_sequence_alignment_maps_renumbered_receptors(make_config, campaign):
    campaign.add("p1")
    campaign.add("p2", offset=100, transform=rigid(45, [0, 3, 0]))
    manifest = campaign.manifest()
    _, numbered = run(make_config(manifest, run_directory=campaign.root.parent / "numbering"))
    assert numbered.status == JobStatus.FAILED
    excluded = {row["pose_id"]: row for row in rows(numbered.paths["membership"])}
    assert "pocket C-alpha" in excluded["p2"]["excluded_reason"]
    _, aligned = run(make_config(
        manifest, residue_mapping="sequence_alignment", run_directory=campaign.root.parent / "aligned"
    ))
    assert aligned.status == JobStatus.COMPLETED
    assert len(set(assignment(aligned).values())) == 1


def test_docking_style_multi_record_manifest_with_absolute_paths(make_config, campaign, tmp_path):
    campaign.add("p1")
    coordinates = campaign.ligand.GetConformer().GetPositions()
    docking = tmp_path / "gnina"
    docking.mkdir()
    receptor = write_receptor(docking / "pose_receptor.pdb", receptor_atoms())
    writer = Chem.SDWriter(str(docking / "poses.sdf"))
    for shift in (0.1, 4.0):
        writer.write(with_coordinates(campaign.ligand, coordinates + [shift, 0, 0]))
    writer.close()
    with (docking / "pose_manifest.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["pose_id", "ligand_id", "pose_rank", "pose_file",
                                                    "source_record_index", "receptor_file", "complex_file",
                                                    "CNNscore", "scene_error"])
        writer.writeheader()
        for rank in (1, 2):
            writer.writerow({"pose_id": f"gnina_{rank}", "ligand_id": "benzoate",
                             "pose_rank": rank, "pose_file": str(docking / "poses.sdf"),
                             "source_record_index": rank, "receptor_file": str(receptor), "complex_file": "",
                             "CNNscore": "0.5", "scene_error": ""})
    # Docking manifests carry ligand_id but no microstate_id; group on a shared column.
    from cadd_md.cluster_complexes import ClusterComplexesWorkflow

    with pytest.raises(ValueError, match="lacks required columns: microstate_id"):
        ClusterComplexesWorkflow(make_config([campaign.manifest(), docking / "pose_manifest.csv"])).prepare_job()
    _, result = run(make_config([campaign.manifest(), docking / "pose_manifest.csv"], group_by=["ligand_id"],
                                criteria={"interaction_similarity": None}))
    assert result.status == JobStatus.COMPLETED, result.metrics
    clusters = assignment(result)
    assert clusters["p1"] == clusters["gnina_1"] != clusters["gnina_2"]
    representatives = rows(result.paths["representatives_manifest"])
    root = result.paths["representatives_manifest"].parent
    checksums = json.loads(result.paths["manifest_checksums"].read_text())["files"]
    import hashlib

    for row in representatives:
        assert row["source_record_index"] == "1"
        for column in ("pose_file", "receptor_file"):
            assert not Path(row[column]).is_absolute()
            data = (root / row[column]).read_bytes()
            assert hashlib.sha256(data).hexdigest() == checksums[row[column]]
        assert Chem.MolFromMolFile(str(root / row["pose_file"]), removeHs=False) is not None
    # Two representatives from different files; the shared GNINA receptor is stored once.
    stored = {row["receptor_file"] for row in representatives}
    assert len(list((root / "structures").iterdir())) == len(stored)
    member = {row["pose_id"]: row for row in rows(result.paths["membership"])}
    assert Path(member["p1"]["atom_map_file"]).is_absolute()
    assert member["gnina_2"]["CNNscore"] == "0.5"


def test_input_rejections_are_reported_and_unprocessable_poses_fail(make_config, campaign):
    campaign.add("p1")
    campaign.add("p2")
    campaign.add("fatal", qc_class="fatal")
    campaign.add("broken")
    campaign.rows[-1]["receptor_file"] = "poses/missing/receptor.pdb"
    manifest = campaign.manifest()
    _, strict = run(make_config(manifest, run_directory=campaign.root.parent / "strict"))
    assert strict.status == JobStatus.FAILED
    assert strict.metrics["poses_unprocessable"] == 1 and strict.metrics["poses_input_rejected"] == 1
    assert "representatives_manifest" in strict.paths  # committed partial results
    membership = {row["pose_id"]: row for row in rows(strict.paths["membership"])}
    assert membership["fatal"]["exclusion_kind"] == "input_rejected"
    assert membership["broken"]["exclusion_kind"] == "unprocessable"
    assert "not found" in membership["broken"]["excluded_reason"]
    _, tolerant = run(make_config(manifest, allow_excluded_poses=True, run_directory=campaign.root.parent / "ok"))
    assert tolerant.status == JobStatus.COMPLETED
    assert tolerant.metrics["poses_clustered"] == 2


def test_minority_ligand_graph_is_excluded_even_when_it_sorts_first(make_config, campaign):
    other = Chem.AddHs(Chem.MolFromSmiles("Oc1ccccc1C"))
    AllChem.EmbedMolecule(other, randomSeed=3)
    campaign.add("a_odd", ligand=other)
    for name in ("p1", "p2", "p3"):
        campaign.add(name)
    _, result = run(make_config(campaign.manifest(), allow_excluded_poses=True))
    membership = {row["pose_id"]: row for row in rows(result.paths["membership"])}
    assert "majority graph" in membership["a_odd"]["excluded_reason"]
    assert all(membership[name]["cluster_id"] for name in ("p1", "p2", "p3"))
    assert result.metrics["poses_clustered"] == 3 and result.status == JobStatus.COMPLETED
    group = json.loads(result.paths["pockets"].read_text())["groups"][0]
    assert group["reference_pose_id"] == "p1" and group["distinct_ligand_graphs"] == 2
    _, strict = run(make_config(campaign.manifest(), run_directory=campaign.root.parent / "strict"))
    assert strict.status == JobStatus.FAILED


def test_ligand_graph_labels_hydrogen_counts_but_keeps_resonance_symmetry():
    from cadd_md.cluster_complexes.inputs import parse_ligand

    def ligand(smiles: str, *, explicit_h: bool = True):
        molecule = Chem.AddHs(Chem.MolFromSmiles(smiles))
        AllChem.EmbedMolecule(molecule, randomSeed=5)
        if not explicit_h:
            molecule = Chem.RemoveHs(molecule)
        return parse_ligand(Chem.MolToMolBlock(molecule), smiles)

    def automorphisms(pose):
        return len(pose.skeleton.GetSubstructMatches(pose.skeleton, uniquify=False, useChirality=False))

    # Isobutylene: =CH2 is not interchangeable with the two methyls.
    assert automorphisms(ligand("C=C(C)C")) == 2
    # Carboxylate, amidinium and nitro groups stay symmetric (resonance), acids do not.
    assert automorphisms(ligand("[O-]C(=O)c1ccccc1")) == 4
    assert automorphisms(ligand("NC(=[NH2+])c1ccccc1")) == 4
    assert automorphisms(ligand("[O-][N+](=O)c1ccccc1")) == 4
    assert automorphisms(ligand("OC(=O)c1ccccc1")) == 2
    # Explicit and implicit hydrogens give the same graph.
    assert ligand("OC(=O)c1ccccc1").graph_key() == ligand("OC(=O)c1ccccc1", explicit_h=False).graph_key()


def test_late_output_failure_commits_no_manifest(monkeypatch, make_config, campaign):
    import errno

    import cadd_md.cluster_complexes.workflow as module

    campaign.add("p1")
    campaign.add("p2")

    def full(*args, **kwargs):
        raise OSError(errno.ENOSPC, "No space left on device")

    monkeypatch.setattr(module.gzip, "open", full)
    config = make_config(campaign.manifest())
    _, result = run(config)
    assert result.status == JobStatus.FAILED and "No space left" in result.metrics["error"]
    published = config.run_directory / "results/cluster_complexes"
    for name in ("representatives.csv", "membership.csv", "clusters.csv", "manifest_checksums.json"):
        assert not (published / name).exists()
    assert "representatives_manifest" not in result.paths


def test_receptor_io_error_fails_the_group_not_the_pose(monkeypatch, make_config, campaign):
    from cadd_md.cluster_complexes import inputs

    campaign.add("p1")
    campaign.add("p2")

    def unavailable(path):
        raise OSError(5, "Input/output error", str(path))

    monkeypatch.setattr(inputs, "read_receptor", unavailable)
    _, result = run(make_config(campaign.manifest(), allow_excluded_poses=True))
    assert result.status == JobStatus.FAILED
    assert result.metrics["groups_failed"] == 1 and result.metrics["poses_unprocessable"] == 0
    assert "Input/output error" in result.extra["failed_groups"][0]["error"]


def test_groups_are_independent_and_ids_are_stable(make_config, campaign):
    campaign.add("a1")
    campaign.add("a2")
    campaign.add("b1", microstate_id="other_m1")
    campaign.add("c1", microstate_id="third_m1", receptor_file="poses/none.pdb")
    manifest = campaign.manifest()
    _, first = run(make_config(manifest, pocket={"mode": "residues", "residues": ["A:1", "A:2", "A:99"]},
                               run_directory=campaign.root.parent / "first"))
    assert first.status == JobStatus.FAILED
    assert first.metrics["groups_failed"] == 3  # A:99 is absent from every reference receptor
    _, second = run(make_config(manifest, allow_excluded_poses=True, run_directory=campaign.root.parent / "second"))
    _, third = run(make_config(manifest, allow_excluded_poses=True, run_directory=campaign.root.parent / "third"))
    assert second.metrics["groups_failed"] == 1  # c1 has no readable receptor
    assert second.status == JobStatus.FAILED
    assert assignment(second) == assignment(third)
    from cadd_md.cluster_complexes.workflow import group_identifier

    assert assignment(second)["a1"].startswith(group_identifier(("benzoate_m1",)))


def test_changed_manifest_after_review_fails(make_config, campaign):
    from cadd_md.cluster_complexes import ClusterComplexesWorkflow

    campaign.add("p1")
    manifest = campaign.manifest()
    workflow = ClusterComplexesWorkflow(make_config(manifest))
    job = workflow.prepare_job()
    with manifest.open("a") as handle:
        handle.write("\n")
    result = workflow.run(job)
    assert result.status == JobStatus.FAILED
    assert "changed after review" in result.metrics["error"]


def test_duplicate_pose_ids_and_missing_columns_fail_preflight(make_config, campaign):
    from cadd_md.cluster_complexes import ClusterComplexesWorkflow

    campaign.add("p1")
    campaign.add("p1")
    with pytest.raises(ValueError, match="Duplicate pose_id"):
        ClusterComplexesWorkflow(make_config(campaign.manifest())).prepare_job()
    with pytest.raises(ValueError, match="lacks required columns: missing_column"):
        ClusterComplexesWorkflow(make_config(campaign.manifest(), group_by=["missing_column"])).prepare_job()


def test_publication_permission_error_retains_scratch(monkeypatch, make_config, campaign):
    import cadd_md.cluster_complexes.workflow as module

    campaign.add("p1")

    def denied(source, destination):
        raise PermissionError(13, "Permission denied", str(destination))

    monkeypatch.setattr(module, "publish_closed_tree", denied)
    config = make_config(campaign.manifest())
    _, result = run(config)
    assert result.status == JobStatus.FAILED
    assert "PermissionError" in result.extra["publication_error"]
    assert Path(result.extra["retained_scratch"]).is_dir()
    assert not (config.run_directory / "results/cluster_complexes/representatives.csv").exists()
    assert "representatives_manifest" not in result.paths


# ---------------------------------------------------------------------- tool contract
def test_show_config_exposes_every_field(monkeypatch):
    from caddforge import plugins
    from caddforge.cli.main import app
    from typer.testing import CliRunner

    from cadd_md.cluster_complexes import ClusterComplexesConfig
    from cadd_md.cluster_complexes.config import CriteriaSettings, PocketSettings

    monkeypatch.setattr(plugins, "_iter_tool_entry_points", list)
    monkeypatch.setenv("CADD_FORGE_DEV_PLUGINS", "cadd_md.tool:ClusterComplexesTool")
    listing = CliRunner().invoke(app, ["list-tools"])
    assert listing.exit_code == 0 and "cluster-complexes" in listing.output
    shown = CliRunner().invoke(app, ["show-config", "md", "cluster-complexes"])
    assert shown.exit_code == 0, shown.output
    payload = yaml.safe_load(shown.output)
    assert set(payload) == set(ClusterComplexesConfig.model_fields)
    assert set(payload["criteria"]) == set(CriteriaSettings.model_fields)
    assert set(payload["pocket"]) == set(PocketSettings.model_fields)
    parsed = ClusterComplexesConfig.model_validate(payload)
    assert parsed.group_by == ["microstate_id"]


def test_entry_point_and_ports():
    try:
        import tomllib
    except ModuleNotFoundError:  # Python 3.10
        import tomli as tomllib

    from cadd_md.tool import ClusterComplexesTool

    project = tomllib.loads((Path(__file__).parents[1] / "pyproject.toml").read_text())
    entry = project["project"]["entry-points"]["caddforge.tools"]["md-cluster-complexes"]
    assert entry == "cadd_md.tool:ClusterComplexesTool"
    assert {port.config_field for port in ClusterComplexesTool.input_ports} == {"pose_manifest_paths"}
    keys = {port.result_path_key for port in ClusterComplexesTool.output_ports}
    assert keys == {"representatives_manifest", "membership", "clusters", "pockets", "pairwise_metrics",
                    "result_record", "output_dir"}


def test_cli_run_writes_canonical_result(monkeypatch, make_config, campaign, tmp_path):
    from caddforge import plugins
    from caddforge.cli.main import app
    from caddforge.core.execution import load_result_for_job
    from caddforge.core.job import Job
    from typer.testing import CliRunner

    monkeypatch.setattr(plugins, "_iter_tool_entry_points", list)
    monkeypatch.setenv("CADD_FORGE_DEV_PLUGINS", "cadd_md.tool:ClusterComplexesTool")
    campaign.add("p1")
    campaign.add("p2", transform=rigid(10, [1, 1, 1]))
    config = make_config(campaign.manifest())
    path = tmp_path / "cluster.yaml"
    path.write_text(yaml.safe_dump(config.model_dump(mode="json")))
    executed = CliRunner().invoke(app, ["run", "md", "cluster-complexes", "--config", str(path)])
    assert executed.exit_code == 0, (executed.output, executed.exception)
    record = json.loads((config.run_directory / "results/result_record.json").read_text())
    assert record["status"] == JobStatus.COMPLETED.value
    assert Path(record["paths"]["representatives_manifest"]).is_file()
    job = Job.from_metadata_dict(json.loads((config.run_directory / "metadata.json").read_text()))
    loaded = load_result_for_job(job)
    assert loaded is not None and loaded.metrics["clusters"] == 1


# ---------------------------------------------------------------------- review fixes
def test_record_index_is_required_and_never_assumed(make_config, campaign):
    campaign.add("p1")
    campaign.add("p2", source_record_index="")
    campaign.add("rejected", source_record_index="", qc_class="fatal")
    with pytest.raises(ValueError, match="empty source_record_index for pose 'p2'"):
        run(make_config(campaign.manifest()))
    campaign.rows = [row for row in campaign.rows if row["pose_id"] != "p2"]
    _, result = run(make_config(campaign.manifest()))
    assert result.status == JobStatus.COMPLETED, result.metrics  # rejected rows may lack the index
    for row in campaign.rows:
        del row["source_record_index"]
    with pytest.raises(ValueError, match="source_record_index"):
        run(make_config(campaign.manifest(), run_directory=campaign.root.parent / "missing"))


def test_shifted_numbering_is_detected_by_residue_identity(make_config, campaign):
    campaign.add("p1")
    campaign.add("p2", offset=2, transform=rigid(30, [2, 0, 1]))  # overlapping, shifted numbering
    manifest = campaign.manifest()
    _, numbered = run(make_config(manifest, run_directory=campaign.root.parent / "numbering"))
    assert numbered.status == JobStatus.FAILED
    excluded = {row["pose_id"]: row for row in rows(numbered.paths["membership"])}
    assert "sequence_alignment" in excluded["p2"]["excluded_reason"]
    _, aligned = run(make_config(
        manifest, residue_mapping="sequence_alignment", run_directory=campaign.root.parent / "aligned"
    ))
    assert aligned.status == JobStatus.COMPLETED, aligned.metrics
    membership = rows(aligned.paths["membership"])
    assert len({row["cluster_id"] for row in membership}) == 1
    assert all(float(row["pocket_residue_identity"]) == 1.0 for row in membership)


def test_representative_prefers_configured_quality_then_medoid(make_config, campaign):
    coordinates = campaign.ligand.GetConformer().GetPositions()
    for index, shift in enumerate((0.0, 0.4, 0.8)):
        campaign.add(f"close{index}", ligand_coordinates=coordinates + [shift, 0, 0],
                     qc_class="repairable" if index == 1 else "plausible")
    manifest = campaign.manifest()
    rule = {"prefer": [{"column": "qc_class", "values": ["plausible", "repairable"]}]}
    _, medoid = run(make_config(manifest, criteria={"interaction_similarity": None},
                                run_directory=campaign.root.parent / "medoid"))
    _, preferred = run(make_config(manifest, criteria={"interaction_similarity": None}, representative=rule,
                                   run_directory=campaign.root.parent / "preferred"))
    (by_medoid,) = rows(medoid.paths["clusters"])
    (by_quality,) = rows(preferred.paths["clusters"])
    assert by_medoid["representative_pose_id"] == by_medoid["medoid_pose_id"] == "close1"
    assert by_quality["medoid_pose_id"] == "close1"
    assert by_quality["representative_pose_id"] == "close0"  # plausible; tie on summed distance by pose_id
    member = {row["pose_id"]: row for row in rows(preferred.paths["membership"])}
    assert member["close0"]["is_representative"] == "1"
    assert float(member["close2"]["ligand_rmsd_to_representative"]) == pytest.approx(0.8, abs=1e-6)
    schema = json.loads((Path(preferred.paths["representatives_manifest"]).parent
                         / "cluster_manifest.schema.json").read_text())
    assert schema["representative"]["prefer"] == rule["prefer"]
    with pytest.raises(ValueError, match="absent from every pose manifest"):
        run(make_config(manifest, representative={"prefer": [{"column": "nope", "values": ["x"]}]},
                        run_directory=campaign.root.parent / "absent"))


def test_cluster_id_prefix_namespaces_clustering_stages(make_config, campaign):
    campaign.add("p1")
    manifest = campaign.manifest()
    _, plain = run(make_config(manifest, run_directory=campaign.root.parent / "plain"))
    _, staged = run(make_config(manifest, cluster_id_prefix="c2", run_directory=campaign.root.parent / "staged"))
    (plain_id,) = set(assignment(plain).values())
    (staged_id,) = set(assignment(staged).values())
    assert staged_id == f"c2_{plain_id}"
    (representative,) = rows(staged.paths["representatives_manifest"])
    assert representative["pose_file"] == f"ligands/{staged_id}.sdf"
    with pytest.raises(ValueError, match="cluster_id_prefix"):
        make_config(manifest, cluster_id_prefix="bad prefix")


def test_no_comparable_sidechains_does_not_imply_identical_poses(make_config, campaign):
    pocket = [
        (chain, number, "GLY", [(atom, xyz) for atom, xyz in atoms if atom == "CA"])
        for chain, number, _, atoms in receptor_atoms()
    ]
    for pose in ("p1", "p2"):
        campaign.add(pose, residues=pocket)
    _, result = run(make_config(campaign.manifest(), criteria={
        "ligand_rmsd_angstrom": None, "pocket_ca_rmsd_angstrom": None,
        "interaction_similarity": None, "sidechain_rmsd_angstrom": 1.0,
    }))
    assert len(set(assignment(result).values())) == 2

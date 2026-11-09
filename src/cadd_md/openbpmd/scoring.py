"""Native OpenBPMD definitions on verified continuous engine coordinates.

Coordinates are never fitted or re-imaged in the simulation context. In
particular, nearest-protein imaging of each saved frame would hide dissociation.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from cadd_md.protein_states import PROTEIN_NAMES
from cadd_md.structure_contract import sha256_file, write_record

POLICY = "openbpmd-continuous-native-1"


def selections(topology: Any, ligand_name: str) -> dict[str, list[int]]:
    """Resolve elemental selections from the original OpenMM topology."""
    atoms = list(topology.atoms())
    if any(a.element is None for a in atoms):
        raise ValueError("OpenBPMD requires authoritative atom elements")
    residues = [r for r in topology.residues() if r.name == ligand_name]
    if len(residues) != 1:
        raise ValueError("OpenBPMD requires exactly one ligand residue")
    protein = [a.index for a in atoms if a.residue.name in PROTEIN_NAMES
               and a.residue.name != ligand_name]
    heavy = lambda i: atoms[i].element.atomic_number != 1
    result = {
        "protein": protein,
        "protein_heavy": [i for i in protein if heavy(i)],
        "backbone": [i for i in protein if atoms[i].name in {"N", "CA", "C", "O"}],
        "ligand_heavy": [a.index for a in residues[0].atoms() if heavy(a.index)],
    }
    if any(not indices for indices in result.values()):
        raise ValueError("OpenBPMD has an empty scientific atom selection")
    return result


def validate_start(topology: Any, xyz: np.ndarray, box: np.ndarray,
                   groups: dict[str, list[int]]) -> None:
    """Reject split molecules/site images without imposing a protein size limit."""
    from MDAnalysis.lib.distances import calc_bonds, distance_array
    from MDAnalysis.lib.mdamath import triclinic_box

    if (xyz.shape != (topology.getNumAtoms(), 3) or not np.isfinite(xyz).all()
            or box.shape != (3, 3) or not np.isfinite(box).all()
            or np.linalg.det(box) <= 0):
        raise ValueError("Invalid OpenBPMD positions or periodic cell")
    dimensions = triclinic_box(*box)
    if not np.isfinite(dimensions).all() or np.any(dimensions[:3] <= 0):
        raise ValueError("Invalid OpenBPMD periodic cell")
    pairs = np.asarray([(a.index, b.index) for a, b in topology.bonds()], dtype=int)
    connected = set(pairs.ravel())
    if not set(groups["backbone"] + groups["ligand_heavy"]) <= connected:
        raise ValueError("OpenBPMD requires complete bonded solute connectivity")
    direct = calc_bonds(xyz[pairs[:, 0]], xyz[pairs[:, 1]])
    periodic = calc_bonds(xyz[pairs[:, 0]], xyz[pairs[:, 1]], box=dimensions)
    if not np.allclose(direct, periodic, atol=2e-4, rtol=0):
        raise ValueError("OpenBPMD start has a split bonded periodic image")
    p, l = xyz[groups["protein_heavy"]], xyz[groups["ligand_heavy"]]
    d = distance_array(p, l)
    mic = distance_array(p, l, box=dimensions)
    local = mic <= .35  # nm; local pairs, never the whole protein's centroid
    if not np.any(local):
        raise ValueError("OpenBPMD start has no native contacts within 3.5 angstrom")
    if not np.allclose(d[local], mic[local], atol=2e-4, rtol=0):
        raise ValueError("OpenBPMD ligand and binding site occupy different periodic images")
    fit = xyz[groups["backbone"]]
    if len(fit) < 3 or np.linalg.matrix_rank(fit - fit.mean(0), tol=1e-6) < 2:
        raise ValueError("OpenBPMD backbone fit requires independent geometry")


def joint_rmsd(xyz: np.ndarray, reference: np.ndarray) -> float:
    """Independent proper-rotation oracle for OpenMM's unweighted joint CV."""
    a, b = xyz - xyz.mean(0), reference - reference.mean(0)
    u, _, vt = np.linalg.svd(a.T @ b)
    rotation = u @ np.diag([1., 1., np.linalg.det(u @ vt)]) @ vt
    return float(np.sqrt(np.mean(np.sum((a @ rotation - b) ** 2, axis=1))))


def score(topology: Any, trajectory: str | Path, ligand_name: str,
          *, reference: np.ndarray, cv_indices: list[int],
          interval: int, steps: int, cv_interval: int = 500,
          timestep_ps: float = .004) -> tuple[np.ndarray, dict[str, Any]]:
    """Validate engine CV agreement, then compute the unchanged native scores."""
    import mdtraj as md
    from MDAnalysis.lib.distances import distance_array
    from MDAnalysis.lib.mdamath import triclinic_box

    path = Path(trajectory)
    groups = selections(topology, ligand_name)
    reference = np.asarray(reference)
    data = md.load_dcd(str(path), top=md.Topology.from_openmm(topology))
    expected = steps // interval
    if data.n_frames != expected or expected < 20 or not np.isfinite(data.xyz).all():
        raise ValueError("OpenBPMD trajectory has incomplete or insufficient frames")
    if data.unitcell_vectors is None:
        raise ValueError("OpenBPMD trajectory is missing its periodic cell")
    if (not np.isfinite(data.unitcell_vectors).all()
            or np.any(np.linalg.det(data.unitcell_vectors) <= 0)
            or not np.allclose(data.unitcell_vectors, data.unitcell_vectors[0], atol=2e-4, rtol=0)):
        raise ValueError("OpenBPMD NVT trajectory has an invalid or changing periodic cell")
    cvs = np.load(path.parent / "COLVAR.npy", allow_pickle=False).reshape(-1)
    frame_steps = np.arange(1, expected + 1) * interval
    if len(cvs) != 1 + (steps + cv_interval - 1) // cv_interval:
        raise ValueError("OpenBPMD COLVAR sampling does not match engine steps")
    if not np.isfinite(cvs).all():
        raise ValueError("OpenBPMD COLVAR contains non-finite values")
    observed = np.array([joint_rmsd(x[cv_indices], reference[cv_indices]) for x in data.xyz])
    common = frame_steps % cv_interval == 0
    if not common.any():
        raise ValueError("No matching saved-coordinate/COLVAR integration steps")
    target = cvs[frame_steps[common] // cv_interval]
    error = np.abs(observed[common] - target)
    # DCD stores float32 angstrom coordinates; the CUDA engine uses mixed precision.
    if not np.allclose(observed[common], target, atol=2e-4, rtol=2e-4):
        raise ValueError("Saved coordinates disagree with the engine joint RMSD CV")
    validate_start(topology, data.xyz[0], data.unitcell_vectors[0], groups)
    ligand, protein = groups["ligand_heavy"], groups["protein_heavy"]
    # Contacts use raw periodic coordinates before any fitting rotates the box.
    initial = distance_array(data.xyz[0, ligand] * 10, data.xyz[0, protein] * 10,
                             box=triclinic_box(*(data.unitcell_vectors[0] * 10)))
    native = initial <= 3.5
    if not native.any():
        raise ValueError("OpenBPMD reference has zero native contacts")
    q = []
    for x, box in zip(data.xyz, data.unitcell_vectors):
        d = distance_array(x[ligand] * 10, x[protein] * 10,
                           box=triclinic_box(*(box * 10)))
        q.append(np.mean(d[native] <= initial[native]))
    q = np.asarray(q)
    baseline = float(np.mean(q[1:int(expected / 10)]))
    contact = np.minimum(q[1:] / baseline if baseline else q[1:], 1)
    aligned = data[:]
    aligned.superpose(data, 0, atom_indices=groups["backbone"])
    delta = aligned.xyz[:, ligand] - aligned.xyz[0, ligand]
    pose = np.sqrt(np.mean(np.sum(delta ** 2, axis=2), axis=1))[1:] * 10
    scores = np.column_stack((pose - 5 * contact, pose, contact))
    if not np.isfinite(scores).all():
        raise ValueError("OpenBPMD scores are not finite")
    record = {"policy": POLICY, "scientific_validation": "verified",
              "selections": groups, "cv_indices": cv_indices,
              "native_contact_count": int(native.sum()), "contact_baseline": baseline,
              "frame_steps": frame_steps[1:].tolist(), "timestep_ps": timestep_ps,
              "score_units": {"PoseScore": "angstrom", "ContactScore": "dimensionless"},
              "cv_checked_steps": frame_steps[common].tolist(),
              "max_cv_error_nm": float(error.max())}
    return scores, record


def commit_replica(directory: Path, record: dict[str, Any]) -> None:
    """Publish a checksum-bound completion marker after scoring succeeds."""
    record["sha256"] = {name: sha256_file(directory / name)
                        for name in ("trj.dcd", "COLVAR.npy", "bpm_results.csv")}
    write_record(directory / "scoring_manifest.json", record)


def verify_replica(directory: Path) -> dict[str, Any]:
    """Never interpret the existence of a CSV alone as scientific completion."""
    record = json.loads((directory / "scoring_manifest.json").read_text())
    if record.get("policy") != POLICY or record.get("scientific_validation") != "verified":
        raise ValueError("Incompatible OpenBPMD scoring policy; start a new run")
    for name in ("trj.dcd", "COLVAR.npy", "bpm_results.csv"):
        if sha256_file(directory / name) != record["sha256"][name]:
            raise ValueError(f"OpenBPMD replica checksum mismatch: {name}")
    return record


def aggregate(rows: list[np.ndarray]) -> dict[str, float]:
    """Native final fifth and pooled population standard deviations."""
    if not rows or len({r.shape for r in rows}) != 1:
        raise ValueError("OpenBPMD replicas have mismatched score counts")
    if rows[0].ndim != 2 or rows[0].shape[1] != 3 or not len(rows[0]):
        raise ValueError("Invalid OpenBPMD score table")
    if not all(np.isfinite(r).all() for r in rows):
        raise ValueError("OpenBPMD scores are not finite")
    tail = np.concatenate([r[-max(1, round(len(r) / 5)):] for r in rows])
    return {key + suffix: float(value)
            for col, key in enumerate(("CompScore", "PoseScore", "ContactScore"))
            for suffix, value in (("", tail[:, col].mean()), ("SD", tail[:, col].std()))}

"""Joint receptor-ligand clustering of the poses of one group.

Per group (by default one ligand graph):

1. The group's reference is the first pose (by ``pose_id``) with the group's
   majority ligand graph (elements, hydrogen counts and connectivity); residues
   of every receptor are mapped to its receptor.
2. The pocket is the union of residues near any pose (or a declared list).
3. For each pair, the first complex is superposed on the second by an
   outlier-rejecting Kabsch fit on common pocket C-alpha atoms.
4. Ligand RMSD (symmetry-corrected, no refit), pocket C-alpha RMSD, side-chain
   RMSD (flip-equivalent atoms) and contact-fingerprint similarity are computed.
5. ``d = max(metric / threshold)`` over the enabled criteria; complete linkage at
   ``d <= 1`` guarantees every pair in a cluster satisfies every criterion, so
   distinct receptor conformations stay separate even with similar ligand poses.
6. Each cluster is represented by the member ranked first by the configured
   preference rules, then by summed ``d`` (the medoid), then by ``pose_id``.
"""

from __future__ import annotations

import logging
import math
from collections import Counter
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from .config import (
    ClusterComplexesConfig,
    ResidueKey,
    format_residue_key,
    parse_residue_key,
)
from .contacts import Fingerprint, contact_fingerprint, tanimoto
from .geometry import (
    SideChainLayout,
    fit_core,
    rmsd,
    side_chain_layout,
    side_chain_rmsd,
    symmetric_rmsd,
)
from .inputs import (
    BACKBONE_ATOMS,
    LigandPose,
    PoseInputError,
    PoseRow,
    Receptor,
    StructureCache,
    map_residues,
)

logger = logging.getLogger(__name__)

#: Finite stand-in for "cannot be compared" in the linkage input.
UNCOMPARABLE = 1.0e6
METRICS = ("ligand_rmsd", "pocket_ca_rmsd", "sidechain_rmsd", "sidechain_max_residue_rmsd", "interaction_similarity")


class GroupError(ValueError):
    """The group as a whole cannot be clustered."""


@dataclass(frozen=True)
class Exclusion:
    """A pose that was not clustered, with the reason."""

    pose_id: str
    kind: str  # input_rejected | unprocessable | group_failed
    reason: str


@dataclass
class _PoseState:
    pose: PoseRow
    ligand: np.ndarray
    ca: np.ndarray
    sidechains: np.ndarray
    fingerprint: Fingerprint


@dataclass
class Cluster:
    """One cluster of a group."""

    cluster_id: str
    representative: str
    members: list[str]
    max_member_distance: float
    support: dict[str, dict[str, int]]
    medoid: str = ""


@dataclass
class GroupResult:
    """Clustering outcome of one group."""

    group_id: str
    group_values: tuple[str, ...]
    poses: int
    reference_pose_id: str | None = None
    ligand_graphs: int = 0
    pocket: list[dict[str, Any]] = field(default_factory=list)
    pocket_notes: list[str] = field(default_factory=list)
    automorphisms: int = 0
    automorphisms_truncated: bool = False
    clusters: list[Cluster] = field(default_factory=list)
    assignment: dict[str, str] = field(default_factory=dict)
    to_representative: dict[str, dict[str, float]] = field(default_factory=dict)
    residue_identity: dict[str, float] = field(default_factory=dict)
    pairs: list[dict[str, Any]] = field(default_factory=list)
    exclusions: list[Exclusion] = field(default_factory=list)
    error: str | None = None


def cluster_group(
    group_id: str,
    group_values: tuple[str, ...],
    poses: list[PoseRow],
    cache: StructureCache,
    config: ClusterComplexesConfig,
) -> GroupResult:
    """Cluster the poses of one group; input rejections and exclusions are recorded."""
    result = GroupResult(group_id, group_values, len(poses))
    candidates = []
    for pose in sorted(poses, key=lambda item: item.pose_id):
        if pose.input_rejection:
            result.exclusions.append(Exclusion(pose.pose_id, "input_rejected", pose.input_rejection))
        else:
            candidates.append(pose)
    if not candidates:
        return result
    try:
        _cluster(result, candidates, cache, config)
    except GroupError as error:
        result.error = str(error)
    except Exception as error:
        logger.exception("Clustering failed for group %s", group_id)
        result.error = f"{type(error).__name__}: {error}"
    if result.error is not None:
        excluded = {exclusion.pose_id for exclusion in result.exclusions}
        result.exclusions.extend(
            Exclusion(pose.pose_id, "group_failed", result.error)
            for pose in candidates
            if pose.pose_id not in excluded
        )
        result.clusters, result.assignment, result.to_representative, result.pairs = [], {}, {}, []
        result.residue_identity = {}
    return result


def _cluster(
    result: GroupResult, candidates: list[PoseRow], cache: StructureCache, config: ClusterComplexesConfig
) -> None:
    loaded: list[tuple[PoseRow, LigandPose, Receptor]] = []
    for pose in candidates:
        try:
            loaded.append((pose, cache.ligand(pose), cache.receptor(pose.receptor_file)))
        except PoseInputError as error:
            result.exclusions.append(Exclusion(pose.pose_id, "unprocessable", str(error)))
    if not loaded:
        raise GroupError("No processable pose")
    # The reference is the first pose (by pose_id) carrying the group's majority
    # ligand graph, so a single mislabelled pose cannot exclude all the others.
    keys = [ligand.graph_key() for _, ligand, _ in loaded]
    counts = Counter(keys)
    majority = max(counts, key=lambda key: (counts[key], -keys.index(key)))
    result.ligand_graphs = len(counts)
    reference_pose, reference_ligand, reference_receptor = loaded[keys.index(majority)]
    result.reference_pose_id = reference_pose.pose_id
    reference_graph = reference_ligand.skeleton
    automorphisms = np.array(
        reference_graph.GetSubstructMatches(
            reference_graph,
            uniquify=False,
            useChirality=False,
            maxMatches=config.max_symmetry_matches,
        ),
        dtype=int,
    )
    result.automorphisms = len(automorphisms)
    result.automorphisms_truncated = len(automorphisms) >= config.max_symmetry_matches

    matched: list[tuple[PoseRow, LigandPose, Receptor, tuple[int, ...], dict[ResidueKey, ResidueKey]]] = []
    for pose, ligand, receptor in loaded:
        order = _graph_match(reference_graph, ligand.skeleton)
        if order is None:
            result.exclusions.append(
                Exclusion(
                    pose.pose_id,
                    "unprocessable",
                    f"Ligand graph (elements, hydrogen counts, connectivity) differs from the group's "
                    f"majority graph (reference pose {reference_pose.pose_id}; {len(counts)} distinct "
                    "graphs in the group; group by microstate when a ligand has several protonation "
                    "states or tautomers)",
                )
            )
            continue
        mapping = map_residues(reference_receptor, receptor, config.residue_mapping)
        matched.append((pose, ligand, receptor, order, mapping))

    pocket = _pocket(result, reference_receptor, matched, config)
    names = [reference_receptor.residues[key].name for key in pocket]
    layout = side_chain_layout(
        names,
        [
            [name for name in reference_receptor.residues[key].atoms if name not in BACKBONE_ATOMS]
            for key in pocket
        ],
    )
    result.pocket = [{"residue": format_residue_key(key), "name": name} for key, name in zip(pocket, names)]

    states: list[_PoseState] = []
    for pose, ligand, receptor, order, mapping in matched:
        ca = np.full((len(pocket), 3), np.nan)
        for index, key in enumerate(pocket):
            residue = receptor.residues.get(mapping.get(key)) if key in mapping else None
            if residue is not None and "CA" in residue.atoms:
                ca[index] = residue.atoms["CA"]
        sidechains = np.full((len(layout.atoms), 3), np.nan)
        for index, (residue_index, name) in enumerate(layout.atoms):
            key = pocket[residue_index]
            residue = receptor.residues.get(mapping[key]) if key in mapping else None
            if residue is not None and residue.name == names[residue_index] and name in residue.atoms:
                sidechains[index] = residue.atoms[name]
        available = int((~np.isnan(ca[:, 0])).sum())
        if available < 3:
            result.exclusions.append(
                Exclusion(
                    pose.pose_id,
                    "unprocessable",
                    f"Only {available} pocket C-alpha atoms map to the reference receptor",
                )
            )
            continue
        identity = pocket_residue_identity(pocket, names, receptor, mapping)
        if identity < config.min_pocket_residue_identity:
            result.exclusions.append(
                Exclusion(
                    pose.pose_id,
                    "unprocessable",
                    f"Only {identity:.0%} of mapped pocket residues have the reference residue name "
                    f"(minimum {config.min_pocket_residue_identity:.0%}); the receptor numbering differs "
                    "from the reference: use residue_mapping: sequence_alignment",
                )
            )
            continue
        result.residue_identity[pose.pose_id] = identity
        inverse = {value: key for key, value in mapping.items()}
        states.append(
            _PoseState(
                pose=pose,
                ligand=ligand.coordinates[list(order)],
                ca=ca,
                sidechains=sidechains,
                fingerprint=contact_fingerprint(ligand, receptor, inverse, config.contacts),
            )
        )
    if not states:
        raise GroupError("No pose could be superposed on the pocket")
    _link(result, states, automorphisms, layout, config)


def pocket_residue_identity(
    pocket: list[ResidueKey], names: list[str], receptor: Receptor, mapping: dict[ResidueKey, ResidueKey]
) -> float:
    """Fraction of mapped pocket residues whose name equals the reference residue name."""
    mapped = [
        (receptor.residues[mapping[key]].name, name)
        for key, name in zip(pocket, names)
        if key in mapping and mapping[key] in receptor.residues
    ]
    if not mapped:
        return 0.0
    return sum(1 for observed, expected in mapped if observed == expected) / len(mapped)


def _graph_match(reference: Any, graph: Any) -> tuple[int, ...] | None:
    """Atom order of ``graph`` matching the reference graph (isomorphism, not substructure)."""
    if reference.GetNumAtoms() != graph.GetNumAtoms() or reference.GetNumBonds() != graph.GetNumBonds():
        return None
    match = graph.GetSubstructMatch(reference, useChirality=False)
    return tuple(match) if match else None


def _pocket(
    result: GroupResult,
    reference: Receptor,
    matched: list[tuple[PoseRow, LigandPose, Receptor, tuple[int, ...], dict[ResidueKey, ResidueKey]]],
    config: ClusterComplexesConfig,
) -> list[ResidueKey]:
    settings = config.pocket
    if settings.mode == "residues":
        keys = [parse_residue_key(value) for value in settings.residues]
        missing = [format_residue_key(key) for key in keys if key not in reference.residues]
        if missing:
            raise GroupError(
                f"Pocket residues absent from reference receptor {reference.path}: {', '.join(missing)}"
            )
        selected = set(keys)
    else:
        selected = set()
        for _, ligand, receptor, _, mapping in matched:
            inverse = {value: key for key, value in mapping.items()}
            for neighbours in receptor.tree().query_ball_point(ligand.coordinates, settings.cutoff_angstrom):
                for atom in neighbours:
                    key = inverse.get(receptor.atom_residues[atom])
                    if key is not None:
                        selected.add(key)
    order = {key: index for index, key in enumerate(k for keys in reference.chains.values() for k in keys)}
    pocket = []
    for key in sorted(selected, key=order.__getitem__):
        if "CA" in reference.residues[key].atoms:
            pocket.append(key)
        else:
            result.pocket_notes.append(f"{format_residue_key(key)} has no C-alpha atom in the reference")
    if len(pocket) < settings.min_residues:
        raise GroupError(
            f"Pocket has {len(pocket)} residues with C-alpha atoms; at least {settings.min_residues} are required"
        )
    return pocket


def _pair_metrics(
    first: _PoseState,
    second: _PoseState,
    automorphisms: np.ndarray,
    layout: SideChainLayout,
    config: ClusterComplexesConfig,
) -> dict[str, Any]:
    common = ~np.isnan(first.ca[:, 0]) & ~np.isnan(second.ca[:, 0])
    count = int(common.sum())
    metrics: dict[str, Any] = {"common_ca": count, "core_ca": 0, "sidechain_atoms": 0}
    if count < 3:
        metrics.update({name: math.nan for name in METRICS}, distance=math.inf)
        return metrics
    settings = config.superposition
    fit = fit_core(
        first.ca[common],
        second.ca[common],
        outlier_cutoff=settings.outlier_cutoff_angstrom,
        max_iterations=settings.max_iterations,
        min_core_fraction=settings.min_core_fraction,
    )
    sidechain, sidechain_max, atoms = side_chain_rmsd(fit.apply(first.sidechains), second.sidechains, layout)
    metrics.update(
        core_ca=fit.core_atoms,
        sidechain_atoms=atoms,
        ligand_rmsd=symmetric_rmsd(fit.apply(first.ligand), second.ligand, automorphisms),
        pocket_ca_rmsd=rmsd(fit.apply(first.ca[common]), second.ca[common]),
        sidechain_rmsd=sidechain,
        sidechain_max_residue_rmsd=sidechain_max,
        interaction_similarity=tanimoto(first.fingerprint, second.fingerprint),
    )
    metrics["distance"] = combined_distance(metrics, config)
    return metrics


def combined_distance(metrics: dict[str, float], config: ClusterComplexesConfig) -> float:
    """``max(metric / threshold)`` over enabled criteria; no usable metric makes the pair incomparable."""
    criteria = config.criteria
    sidechain = "sidechain_rmsd" if criteria.sidechain_aggregate == "pooled" else "sidechain_max_residue_rmsd"
    terms = []
    for value, threshold in (
        (metrics["ligand_rmsd"], criteria.ligand_rmsd_angstrom),
        (metrics["pocket_ca_rmsd"], criteria.pocket_ca_rmsd_angstrom),
        (metrics[sidechain], criteria.sidechain_rmsd_angstrom),
    ):
        if threshold is not None and not math.isnan(value):
            terms.append(value / threshold)
    if criteria.interaction_similarity is not None:
        terms.append((1.0 - metrics["interaction_similarity"]) / (1.0 - criteria.interaction_similarity))
    return max(terms, default=math.inf)


def _link(
    result: GroupResult,
    states: list[_PoseState],
    automorphisms: np.ndarray,
    layout: SideChainLayout,
    config: ClusterComplexesConfig,
) -> None:
    count = len(states)
    distances = np.zeros((count, count))
    pair_metrics: dict[tuple[int, int], dict[str, Any]] = {}
    for i in range(count):
        for j in range(i + 1, count):
            metrics = _pair_metrics(states[i], states[j], automorphisms, layout, config)
            pair_metrics[(i, j)] = metrics
            distances[i, j] = distances[j, i] = min(metrics["distance"], UNCOMPARABLE)
            if config.write_pairwise_metrics:
                result.pairs.append(
                    {
                        "group_id": result.group_id,
                        "pose_id_a": states[i].pose.pose_id,
                        "pose_id_b": states[j].pose.pose_id,
                        **metrics,
                    }
                )
    if count == 1:
        labels = np.array([1])
    else:
        from scipy.cluster.hierarchy import fcluster, linkage
        from scipy.spatial.distance import squareform

        labels = fcluster(linkage(squareform(distances, checks=False), method="complete"), t=1.0, criterion="distance")
    groups: dict[int, list[int]] = {}
    for index, label in enumerate(labels):
        groups.setdefault(int(label), []).append(index)
    found = []
    for members in groups.values():
        sums = distances[np.ix_(members, members)].sum(axis=1)
        medoid = members[int(np.argmin(sums))]  # members are in pose_id order
        ranked = sorted(
            zip(members, sums),
            key=lambda item: (*_preference(states[item[0]].pose, config), item[1], states[item[0]].pose.pose_id),
        )
        found.append((ranked[0][0], medoid, members))
    found.sort(key=lambda item: (-len(item[2]), states[item[0]].pose.pose_id))
    for number, (representative, medoid, members) in enumerate(found, start=1):
        cluster_id = cluster_identifier(result.group_id, number, config.cluster_id_prefix)
        support: dict[str, dict[str, int]] = {}
        for column in config.support_columns:
            values = Counter(states[index].pose.row.get(column, "") for index in members)
            values.pop("", None)
            if values:
                support[column] = dict(sorted(values.items()))
        result.clusters.append(
            Cluster(
                cluster_id=cluster_id,
                representative=states[representative].pose.pose_id,
                members=[states[index].pose.pose_id for index in members],
                max_member_distance=float(distances[np.ix_(members, members)].max()),
                support=support,
                medoid=states[medoid].pose.pose_id,
            )
        )
        for index in members:
            pose_id = states[index].pose.pose_id
            result.assignment[pose_id] = cluster_id
            if index == representative:
                result.to_representative[pose_id] = {
                    "distance": 0.0,
                    "ligand_rmsd": 0.0,
                    "pocket_ca_rmsd": 0.0,
                    "sidechain_rmsd": 0.0,
                    "sidechain_max_residue_rmsd": 0.0,
                    "interaction_similarity": 1.0,
                }
            else:
                metrics = pair_metrics[(min(index, representative), max(index, representative))]
                result.to_representative[pose_id] = {
                    name: metrics[name] for name in ("distance", *METRICS)
                }


def _preference(pose: PoseRow, config: ClusterComplexesConfig) -> tuple[int, ...]:
    """Rank of a pose under the representative preference rules (lower is better)."""
    ranks = []
    for rule in config.representative.prefer:
        value = pose.row.get(rule.column, "")
        ranks.append(rule.values.index(value) if value in rule.values else len(rule.values))
    return tuple(ranks)


def cluster_identifier(group_id: str, number: int, prefix: str | None) -> str:
    """Cluster id, optionally namespaced by a run prefix."""
    base = f"{group_id}_c{number:04d}"
    return f"{prefix}_{base}" if prefix else base

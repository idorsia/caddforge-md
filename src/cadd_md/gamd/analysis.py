"""Frame-aligned CVs, cumulant reweighting and independent-replica uncertainty."""

from __future__ import annotations

from pathlib import Path
from typing import Any
import csv
import hashlib
import json
import logging
import textwrap

import numpy as np

from .connectivity import alignment_atoms, analysis_topology, replica_topology
from .config import AnalysisConfig, Profile
from .calibration import publish_calibration_diagnostics
from .preparation import atomic_json
from .trajectory import atom_identity as _atom_identity, production_chunks, simulation_entries

R_KJ_MOL_K = 0.00831446261815324
logger = logging.getLogger(__name__)


def validate_cv_contract(topology_path: Path, config: AnalysisConfig, *,
    topology: Any = None, ligand_indices: list[int] | None = None) -> None:
    """Reject invalid selections/references before expensive simulation stages."""
    if not config.cvs:
        return
    import mdtraj as md

    if topology is None:
        topology = analysis_topology(topology_path)
    molecules = [set(a.index for a in m) for m in topology.find_molecules()]
    for cv in config.cvs:
        groups = [topology.select(s) for s in cv.selections]
        if any(len(g) == 0 for g in groups):
            raise ValueError(f"Empty CV selection {cv.name}")
        if cv.kind == "distance" and any(
            not any(set(g).issubset(m) for m in molecules) for g in groups
        ):
            raise ValueError("Each distance centroid must belong to one bonded molecule")
        if cv.kind == "dihedral" and any(len(g) != 1 for g in groups):
            raise ValueError("Each dihedral selection must select exactly one atom")
        if cv.kind == "rmsd":
            fit = alignment_atoms(topology, cv.align_selection, ligand_indices or [])
            if len(fit) < 3:
                raise ValueError("RMSD alignment requires at least three atoms")
            reference = md.load(str(cv.reference_path or topology_path))
            if _atom_identity(reference.topology) != _atom_identity(topology):
                raise ValueError("RMSD reference atom inventory differs")
            positions = reference.xyz[0, fit]
            if np.linalg.matrix_rank(positions - positions.mean(axis=0), tol=1e-6) < 2:
                raise ValueError("RMSD reference alignment atoms are collinear")


def anharmonicity(values: np.ndarray) -> float:
    """Histogram entropy deficit relative to a Gaussian with the same variance."""
    variance = float(np.var(values))
    if variance <= 1e-20:
        return 0.0
    density, edges = np.histogram(
        values, bins=min(50, max(5, int(np.sqrt(len(values))))), density=True
    )
    occupied = density > 0
    entropy = -np.sum(density[occupied] * np.log(density[occupied]) * np.diff(edges)[occupied])
    return max(0.0, float(0.5 * np.log(2 * np.pi * np.e * variance) - entropy))


def autocorrelation_time(values: np.ndarray) -> float:
    """Initial-positive autocorrelation sum in saved-frame units."""
    x = np.asarray(values, dtype=float) - np.mean(values)
    if len(x) < 4 or np.dot(x, x) <= 1e-20:
        return 1.0
    spectrum = np.fft.rfft(x, n=2 * len(x))
    acf = np.fft.irfft(spectrum * spectrum.conjugate())[: len(x)]
    acf /= np.arange(len(x), 0, -1)
    acf /= acf[0]
    stop = next((i for i in range(1, len(acf)) if acf[i] <= 0), len(acf) // 2)
    return max(1.0, float(1 + 2 * np.sum(acf[1:stop])))


def histogram_statistics(
    coords: np.ndarray,
    bias: np.ndarray,
    edges: list[list[float]],
    beta: float,
    *,
    diagnostics: bool = True,
) -> dict[str, Any]:
    """Independent CE2 calculation from combined bias, with direct-weight diagnostics."""
    shape = tuple(len(e) - 1 for e in edges)
    size = int(np.prod(shape))
    indices = np.stack(
        [np.searchsorted(e, coords[:, i], side="right") - 1 for i, e in enumerate(edges)], axis=1
    )
    for i, e in enumerate(edges):
        indices[coords[:, i] == e[-1], i] = len(e) - 2
    valid = np.all((indices >= 0) & (indices < np.asarray(shape)), axis=1)
    ids = np.ravel_multi_index(indices[valid].T, shape)
    b = bias[valid]
    count = np.bincount(ids, minlength=size).astype(float)
    mean = np.divide(
        np.bincount(ids, weights=b, minlength=size), count, out=np.zeros(size), where=count > 0
    )
    # Center before squaring; avoid cancellation for large absolute biases.
    variance = np.divide(
        np.bincount(ids, weights=(b - mean[ids]) ** 2, minlength=size),
        count,
        out=np.zeros(size),
        where=count > 0,
    )
    with np.errstate(divide="ignore"):
        log_ce2 = np.log(count) + beta * mean + 0.5 * beta * beta * variance
    logw = beta * b
    maxima = np.full(size, -np.inf)
    np.maximum.at(maxima, ids, logw)
    weights = np.exp(logw - maxima[ids])
    sw = np.bincount(ids, weights=weights, minlength=size)
    sw2 = np.bincount(ids, weights=weights**2, minlength=size)
    ess = np.divide(sw * sw, sw2, out=np.zeros(size), where=sw2 > 0)
    alpha = np.array(
        [
            anharmonicity(b[ids == i]) if diagnostics and count[i] >= 2 else np.nan
            for i in range(size)
        ]
    )
    with np.errstate(divide="ignore"):
        direct = np.log(sw) + maxima
    return {
        "count": count,
        "mean": mean,
        "variance": variance,
        "log_ce2": log_ce2,
        "log_direct": direct,
        "weight_ess": ess,
        "anharmonicity": alpha,
        "outside_frames": int(len(bias) - sum(count)),
    }


def normalized_probability(logp: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Normalize each replica separately on the declared common supported domain."""
    result = np.zeros(len(logp))
    if not np.any(mask) or not np.isfinite(logp[mask]).any():
        return result
    if np.isnan(logp[mask]).any() or np.isposinf(logp[mask]).any():
        raise ValueError("Nonfinite reweighting cumulant; inspect boost statistics")
    values = np.exp(logp[mask] - np.max(logp[mask]))
    result[mask] = values / values.sum()
    return result


def free_energy(
    probability: np.ndarray, volumes: np.ndarray, beta: float, reference: int
) -> np.ndarray:
    """Marginal free energy in the specified CV measure, with a common reference bin."""
    with np.errstate(divide="ignore", invalid="ignore"):
        f = -np.log(probability / volumes) / beta
        return f - f[reference]


def profile_estimate(
    samples: list[dict[str, Any]],
    profile: Profile,
    config: AnalysisConfig,
    temperature: float,
    seed: int,
) -> dict[str, Any]:
    """Equal-replica mixture, with hierarchical correlated-block resampling."""
    beta = 1 / (R_KJ_MOL_K * temperature)
    stats = [histogram_statistics(s["coords"], s["bias"], profile.edges, beta) for s in samples]
    mask = np.logical_and.reduce([s["count"] >= config.min_bin_frames for s in stats])
    volumes = np.ones(tuple(len(e) - 1 for e in profile.edges))
    for axis, edges in enumerate(profile.edges):
        dims = [1] * len(profile.edges)
        dims[axis] = len(edges) - 1
        volumes *= np.diff(edges).reshape(dims)
    volumes = volumes.ravel()
    probs = [normalized_probability(s["log_ce2"], mask) for s in stats]
    combined = np.mean(probs, axis=0)
    reference = int(np.argmax(combined / volumes))
    flags: list[str] = []
    if not np.any(mask):
        flags.append("no_common_supported_bins")
    elif np.count_nonzero(mask) == 1:
        flags.append("single_supported_bin")
    if len(samples) < 3:
        flags.append("fewer_than_three_replicas")
    block_sizes = []
    cv_map = {cv.name: cv for cv in config.cvs}
    for sample in samples:
        series = [sample["bias"]]
        for i, name in enumerate(profile.cvs):
            values = sample["coords"][:, i]
            if cv_map[name].periodic:
                low, high = profile.edges[i][0], profile.edges[i][-1]
                angles = 2 * np.pi * (values - low) / (high - low)
                series.extend([np.sin(angles), np.cos(angles)])
            else:
                series.append(values)
        tau = max(autocorrelation_time(x) for x in series)
        block = int(np.ceil(max(config.minimum_block_ps / sample["report_interval_ps"], 5 * tau)))
        block_sizes.append(block)
    enough_blocks = all(
        len(s["bias"]) // b >= config.minimum_blocks for s, b in zip(samples, block_sizes)
    )
    if not enough_blocks:
        flags.append("insufficient_independent_blocks")
    nrep, size = len(samples), len(combined)
    ci = np.full((nrep + 1, 2, size), np.nan)
    if enough_blocks and np.any(mask):
        rng = np.random.default_rng(seed)
        draws = np.full((config.bootstrap_samples, nrep + 1, size), np.nan)

        def resample(index: int) -> np.ndarray:
            sample, block = samples[index], block_sizes[index]
            n = len(sample["bias"])
            starts = rng.integers(n, size=int(np.ceil(n / block)))
            indices = ((starts[:, None] + np.arange(block)) % n).ravel()[:n]
            stat = histogram_statistics(
                sample["coords"][indices],
                sample["bias"][indices],
                profile.edges,
                beta,
                diagnostics=False,
            )
            return normalized_probability(stat["log_ce2"], mask)

        from caddforge.core.progress import StageProgress

        progress = StageProgress(
            f"analysis/{profile.name}/bootstrap", config.bootstrap_samples,
            logger=logger, unit="draws",
        )
        for draw in range(config.bootstrap_samples):
            per_replica = [resample(i) for i in range(nrep)]
            for i, probability in enumerate(per_replica):
                draws[draw, i] = free_energy(probability, volumes, beta, reference)
            chosen = rng.integers(nrep, size=nrep)
            # Every selected replica occurrence gets its own block draw,
            # including repeated occurrences of the same sampled replica.
            mixture = np.mean([resample(i) for i in chosen], axis=0)
            draws[draw, -1] = free_energy(mixture, volumes, beta, reference)
            progress.update(draw + 1)
        for r in range(nrep + 1):
            for b in np.flatnonzero(mask):
                valid = draws[:, r, b][np.isfinite(draws[:, r, b])]
                if len(valid) >= 0.95 * config.bootstrap_samples:
                    ci[r, :, b] = np.quantile(valid, [0.025, 0.975])
        if not np.isfinite(ci[:, :, mask]).all():
            flags.append("bootstrap_support_failure")
    if any(np.any(s["anharmonicity"][mask] > config.anharmonicity_warning) for s in stats):
        flags.append("non_gaussian_conditional_boost")
    if np.any(mask):
        divergence = np.mean([np.sum(p[p > 0] * np.log(p[p > 0] / combined[p > 0])) for p in probs])
        if divergence > 0.1:
            flags.append("replica_disagreement")
    else:
        divergence = None
    return {
        "mask": mask,
        "probabilities": [*probs, combined],
        "free_energies": [free_energy(p, volumes, beta, reference) for p in [*probs, combined]],
        "ci": ci,
        "statistics": stats,
        "reference_bin": reference,
        "flags": flags,
        "block_frames": block_sizes,
        "replica_js_divergence": divergence,
    }


def load_replica(path: Path, config: AnalysisConfig) -> dict[str, Any]:
    """Load lossless sampled positions and prove every frame/bias join."""
    directory = path.parent
    simulation = json.loads(path.read_text())
    if (
        hashlib.sha256((directory / simulation["topology"]).read_bytes()).hexdigest()
        != simulation["topology_sha256"]
    ):
        raise ValueError("Production topology checksum mismatch")
    topology = replica_topology(directory, simulation)
    validate_cv_contract(
        directory / simulation["topology"], config, topology=topology,
        ligand_indices=simulation.get("ligand_indices", []),
    )
    rows, coordinates = [], {cv.name: [] for cv in config.cvs}
    definitions, reference_sha = {}, {}
    external = {}
    for table in config.external_tables:
        with table.open() as handle:
            for row in csv.DictReader(handle):
                key = (int(row["replica_index"]), int(row["step"]))
                if key in external:
                    raise ValueError("Duplicate external CV row")
                external[key] = row
    for chunk, xyz, data in production_chunks(directory, simulation, topology.n_atoms):
        chunk_steps = np.array([int(r["step"]) for r in data])
        values, definitions, reference_sha = _chunk_coordinates(
            xyz, topology, simulation, config, chunk_steps, directory, external
        )
        for name, value in values.items():
            coordinates[name].append(value)
        rows.extend(data)
    if not rows:
        raise ValueError("No production frames")
    steps = np.array([int(r["step"]) for r in rows])
    if (
        np.any(np.diff(steps) <= 0)
        or steps[0] <= simulation["production_start_step"]
        or any(
            r["phase"] != "production"
            or r["parameter_id"] != simulation["parameter_id"]
            or int(r["replica_index"]) != simulation["replica_index"]
            for r in rows
        )
    ):
        raise ValueError("Ambiguous steps, phases or parameter identities")
    expected = float(simulation["report_interval_ps"])
    times = np.array([float(r["time_ps"]) for r in rows])
    if not np.allclose(np.diff(times), expected, atol=1e-8):
        raise ValueError("Production sampling intervals are inconsistent")
    bias = np.array([float(r["boost_kj_mol"]) for r in rows])
    if not np.isfinite(bias).all() or np.any(bias < 0):
        raise ValueError("Invalid production boost")
    from .science import Boost, dual_bias

    frozen = simulation["parameters"]
    if (
        hashlib.sha256(json.dumps(frozen, sort_keys=True).encode()).hexdigest()
        != simulation["parameter_id"]
    ):
        raise ValueError("Frozen-parameter identity mismatch")
    pair = tuple(Boost(**frozen[name]) if frozen[name] else None for name in ("total", "dihedral"))
    for row in rows:
        reference = dual_bias(
            float(row["physical_energy_kj_mol"]), float(row["dihedral_energy_kj_mol"]), *pair
        )
        if any(
            not np.isclose(float(row[key]), value, atol=1e-7, rtol=1e-8)
            for key, value in reference.items()
        ):
            raise ValueError("Saved boost does not reproduce frozen-parameter equations")
    interval_steps = expected * 1000 / simulation["timestep_fs"]
    if (
        steps[0] != simulation["production_start_step"] + round(interval_steps)
        or steps[-1] != simulation["step"]
        or not np.all(np.diff(steps) == round(interval_steps))
        or not np.allclose(times, steps * simulation["timestep_fs"] / 1000, atol=1e-8)
    ):
        raise ValueError("Missing or shifted production samples")
    return {
        "simulation": simulation,
        "coordinates": {k: np.concatenate(v) for k, v in coordinates.items()},
        "definitions": definitions,
        "reference_sha": reference_sha,
        "bias": bias,
        "steps": steps,
        "time_ps": times,
        "components": np.array(
            [[float(r[k]) for k in ("boost_dihedral_kj_mol", "boost_total_kj_mol")] for r in rows]
        ),
        "report_interval_ps": expected,
    }


def _chunk_coordinates(
    xyz: np.ndarray,
    topology: Any,
    simulation: dict[str, Any],
    config: AnalysisConfig,
    steps: np.ndarray,
    directory: Path,
    external: dict[Any, Any],
) -> tuple[dict, dict, dict]:
    """Bound coordinate memory to one committed chunk, even for long trajectories."""
    import mdtraj as md

    lengths = np.diag(np.asarray(simulation["box_nm"]))
    trajectory = md.Trajectory(
        xyz,
        topology,
        time=steps * simulation["timestep_fs"] / 1000,
        unitcell_lengths=np.tile(lengths, (len(xyz), 1)),
        unitcell_angles=np.full((len(xyz), 3), 90.0),
    )
    coordinates, definitions = {}, {}
    reference_sha = {}
    for cv in config.cvs:
        groups = [topology.select(s) for s in cv.selections]
        if any(len(g) == 0 for g in groups):
            raise ValueError(f"Empty CV selection {cv.name}")
        definitions[cv.name] = [g.tolist() for g in groups]
        if cv.kind == "distance":
            # Reconstruct each bonded molecule first; a centroid of wrapped atoms
            # is not a meaningful molecular coordinate.
            whole = trajectory.make_molecules_whole(inplace=False)
            molecules = [set(a.index for a in m) for m in topology.find_molecules()]
            if any(not any(set(g).issubset(m) for m in molecules) for g in groups):
                raise ValueError(
                    "Each distance centroid must select atoms in one bonded molecule; select a protein chain explicitly"
                )
            delta = whole.xyz[:, groups[1]].mean(axis=1) - whole.xyz[:, groups[0]].mean(axis=1)
            delta -= lengths * np.round(delta / lengths)
            coordinates[cv.name] = np.linalg.norm(delta, axis=1)
        elif cv.kind == "dihedral":
            if any(len(g) != 1 for g in groups):
                raise ValueError("Each dihedral selection must select exactly one atom")
            coordinates[cv.name] = np.rad2deg(
                md.compute_dihedrals(trajectory, [[g[0] for g in groups]], periodic=True)[:, 0]
            )
        elif cv.kind == "rmsd":
            reference = md.load(str(cv.reference_path or (directory / simulation["topology"])))
            if _atom_identity(reference.topology) != _atom_identity(topology):
                raise ValueError("RMSD reference atom inventory differs")
            reference_sha[cv.name] = hashlib.sha256(
                Path(cv.reference_path or (directory / simulation["topology"])).read_bytes()
            ).hexdigest()
            aligned = trajectory.make_molecules_whole(inplace=False)
            fit = alignment_atoms(topology, cv.align_selection, simulation.get("ligand_indices", []))
            if len(fit) < 3:
                raise ValueError("RMSD alignment requires at least three atoms")
            definitions[cv.name + ".alignment"] = [fit.tolist()]
            anchor = aligned.xyz[:, fit].mean(axis=1)
            for molecule in topology.find_molecules():
                indices = [a.index for a in molecule]
                if set(indices) & set(fit):
                    continue
                center = aligned.xyz[:, indices].mean(axis=1)
                shift = lengths * np.round((center - anchor) / lengths)
                aligned.xyz[:, indices] -= shift[:, None, :]
            aligned.superpose(reference, atom_indices=fit)
            # Molecules were imaged before alignment. Per-atom wrapping after a
            # rotation would use the wrong periodic vectors and distort RMSD.
            difference = aligned.xyz[:, groups[0]] - reference.xyz[0, groups[0]]
            coordinates[cv.name] = np.sqrt(np.mean(np.sum(difference**2, axis=2), axis=1))
        else:
            try:
                coordinates[cv.name] = np.array(
                    [
                        float(external[(simulation["replica_index"], int(step))][cv.column])
                        for step in steps
                    ]
                )
            except KeyError as error:
                raise ValueError("External CV table has missing steps or columns") from error
        if not np.isfinite(coordinates[cv.name]).all():
            raise ValueError("CV contains nonfinite values")
    return coordinates, definitions, reference_sha


def analyze_gamd(
    source_result_path: Path, config: AnalysisConfig, output_dir: Path, *, seed: int = 1
) -> dict[str, Any]:
    """Reanalyze canonical results/manifests without running dynamics or AmberTools."""
    source_result_path, output_dir = Path(source_result_path), Path(output_dir)
    if output_dir.exists() and any(output_dir.iterdir()):
        raise FileExistsError("Use a new analysis output directory to preserve evidence")
    output_dir.mkdir(parents=True, exist_ok=True)
    paths = [Path(e["simulation_record"]) for e in simulation_entries(source_result_path)]
    logger.info("Analyzing %d replica production records", len(paths))
    config = config.model_copy(deep=True)
    first_record = json.loads(paths[0].read_text())
    for cv in config.cvs:
        if cv.kind == "rmsd" and cv.reference_path is None:
            cv.reference_path = paths[0].parent / first_record["topology"]
    replicas = [load_replica(path, config) for path in paths]
    indices = [r["simulation"]["replica_index"] for r in replicas]
    if len(indices) != len(set(indices)):
        raise ValueError("Duplicate replica identities")
    first = replicas[0]
    if any(
        r["simulation"]["model_hash"] != first["simulation"]["model_hash"]
        or r["simulation"]["temperature_kelvin"] != first["simulation"]["temperature_kelvin"]
        or not np.array_equal(r["simulation"]["box_nm"], first["simulation"]["box_nm"])
        or r["definitions"] != first["definitions"]
        for r in replicas[1:]
    ):
        raise ValueError(
            "Cannot combine incompatible physical models, boxes, temperatures or CV selections"
        )
    if any(r["reference_sha"] != first["reference_sha"] for r in replicas[1:]):
        raise ValueError("RMSD references differ; supply one explicit common reference")
    report: dict[str, Any] = {
        "schema_version": 1,
        "method": "equal-replica mixture of normalized CE2 probabilities",
        "domain": "conditional on retained common supported bins",
        "profiles": {},
        "replicas": [r["simulation"]["replica_index"] for r in replicas],
        "analysis_config": config.model_dump(mode="json"),
        "seed": seed,
        "model_hash": first["simulation"]["model_hash"],
        "temperature_kelvin": first["simulation"]["temperature_kelvin"],
        "box_nm": first["simulation"]["box_nm"],
        "resolved_cv_selections": first["definitions"],
        "reference_sha256": first["reference_sha"],
        "source_simulations": [str(p) for p in paths],
        "source_sha256": {
            str(p): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in [*paths, *config.external_tables]
        },
        "scientific_scope": "Marginal CV free energies; no binding affinity, geometric Jacobian correction or kinetics",
    }
    report["boost_diagnostics"] = []
    from matplotlib.figure import Figure

    for replica in replicas:
        index = replica["simulation"]["replica_index"]
        bias = replica["bias"]
        diagnostics = {
            "replica_index": index,
            "frames": len(bias),
            "mean_kj_mol": float(np.mean(bias)),
            "sd_kj_mol": float(np.std(bias)),
            "anharmonicity": anharmonicity(bias),
            "component_covariance": np.cov(replica["components"].T, ddof=0).tolist(),
            "calibration_flags": replica["simulation"].get("quality_flags", []),
            "calibration": publish_calibration_diagnostics(replica["simulation"], output_dir),
            "parameters": replica["simulation"]["parameters"],
        }
        report["boost_diagnostics"].append(diagnostics)
        with (output_dir / f"replica_{index}-coordinates.csv").open("w", newline="") as handle:
            writer = csv.writer(handle)
            names = list(replica["coordinates"])
            writer.writerow(["replica_index", "step", "time_ps", "boost_kj_mol", *names])
            writer.writerows(
                zip(
                    np.full(len(bias), index),
                    replica["steps"],
                    replica["time_ps"],
                    bias,
                    *(replica["coordinates"][n] for n in names),
                    strict=True,
                )
            )
        fig = Figure(figsize=(9, 4))
        axes = fig.subplots(1, 2)
        axes[0].plot(replica["time_ps"], bias, linewidth=0.5)
        axes[0].set(xlabel="Time (ps)", ylabel="Combined boost (kJ/mol)")
        axes[1].hist(bias, bins=min(50, max(5, int(np.sqrt(len(bias))))), density=True)
        axes[1].set(xlabel="Combined boost (kJ/mol)", ylabel="Density")
        fig.tight_layout()
        fig.savefig(output_dir / f"replica_{index}-boost.png", dpi=150)
    report["cv_diagnostics"] = _plot_cv_diagnostics(replicas, config, output_dir)
    for index, profile in enumerate(config.profiles):
        logger.info("Analysis profile %s: estimating reweighted probabilities", profile.name)
        samples = []
        for replica in replicas:
            coords = np.stack([replica["coordinates"][name] for name in profile.cvs], axis=1)
            for axis, name in enumerate(profile.cvs):
                cv = next(c for c in config.cvs if c.name == name)
                if cv.periodic:
                    low, high = profile.edges[axis][0], profile.edges[axis][-1]
                    if cv.kind == "dihedral" and not np.isclose(high - low, 360):
                        raise ValueError(
                            "Periodic dihedral profiles require a full 360 degree domain"
                        )
                    coords[:, axis] = (coords[:, axis] - low) % (high - low) + low
            samples.append(
                {
                    "coords": coords,
                    "bias": replica["bias"],
                    "report_interval_ps": replica["report_interval_ps"],
                }
            )
        estimate = profile_estimate(
            samples, profile, config, first["simulation"]["temperature_kelvin"], seed + index
        )
        centers = np.meshgrid(
            *[(np.asarray(e[:-1]) + np.asarray(e[1:])) / 2 for e in profile.edges], indexing="ij"
        )
        fields = [
            *profile.cvs,
            "probability",
            "free_energy_kj_mol",
            "ci_lower_kj_mol",
            "ci_upper_kj_mol",
            "supported",
        ]
        outputs = []
        for r in range(len(replicas) + 1):
            label = (
                f"replica_{replicas[r]['simulation']['replica_index']}"
                if r < len(replicas)
                else "combined"
            )
            path = output_dir / f"{profile.name}-{label}.csv"
            with path.open("w", newline="") as handle:
                writer = csv.writer(handle)
                writer.writerow(fields)
                for b in range(len(estimate["mask"])):
                    supported = bool(estimate["mask"][b])
                    values = [
                        estimate["probabilities"][r][b],
                        estimate["free_energies"][r][b],
                        *estimate["ci"][r, :, b],
                    ]
                    writer.writerow(
                        [
                            *(c.ravel()[b] for c in centers),
                            *(float(v) if supported and np.isfinite(v) else "" for v in values),
                            supported,
                        ]
                    )
            outputs.append(str(path))
        np.savez(
            output_dir / f"{profile.name}-diagnostics.npz",
            counts=np.array([s["count"] for s in estimate["statistics"]]),
            boost_means=np.array([s["mean"] for s in estimate["statistics"]]),
            boost_variances=np.array([s["variance"] for s in estimate["statistics"]]),
            anharmonicity=np.array([s["anharmonicity"] for s in estimate["statistics"]]),
            direct_log_weights=np.array([s["log_direct"] for s in estimate["statistics"]]),
            weight_ess=np.array([s["weight_ess"] for s in estimate["statistics"]]),
        )
        report["profiles"][profile.name] = {
            "tables": outputs,
            "flags": estimate["flags"],
            "block_frames": estimate["block_frames"],
            "reference_bin": estimate["reference_bin"],
            "replica_js_divergence": estimate["replica_js_divergence"],
            "supported_bins": int(estimate["mask"].sum()),
            "outside_frames": [s["outside_frames"] for s in estimate["statistics"]],
            "retained_frame_fraction": [
                float(s["count"][estimate["mask"]].sum() / len(r["bias"]))
                for s, r in zip(estimate["statistics"], replicas)
            ],
            "observed_ranges": [
                {
                    "replica_index": replica["simulation"]["replica_index"],
                    **{
                        name: [float(np.min(replica["coordinates"][name])),
                               float(np.max(replica["coordinates"][name]))]
                        for name in profile.cvs
                    },
                }
                for replica in replicas
            ],
        }
        if not estimate["mask"].any():
            logger.warning(
                "Profile %s has no common supported bins: check bin edges and sampling. "
                "Unweighted CV time traces and distributions are available in cv_diagnostics/.",
                profile.name,
            )
        _plot_profile(
            profile, estimate, output_dir,
            units={cv.name: str(cv.units) for cv in config.cvs},
            replica_indices=[r["simulation"]["replica_index"] for r in replicas],
        )
    report["analysis_status"] = (
        "diagnostics_only"
        if not config.profiles
        else (
            "insufficient_sampling"
            if any(p["flags"] for p in report["profiles"].values())
            else "screening_passed_requires_review"
        )
    )
    atomic_json(output_dir / "analysis.json", report)
    return report


def _plot_cv_diagnostics(
    replicas: list[dict[str, Any]], config: AnalysisConfig, directory: Path
) -> dict[str, str]:
    """Show raw CV sampling even when a reweighted profile has no support."""
    from matplotlib.figure import Figure

    outputs = {}
    for cv in config.cvs:
        target = directory / "cv_diagnostics" / f"{cv.name}.png"
        target.parent.mkdir(exist_ok=True)
        fig = Figure(figsize=(10, 4))
        trace, distribution = fig.subplots(1, 2)
        for replica in replicas:
            simulation = replica["simulation"]
            start_ps = simulation["production_start_step"] * simulation["timestep_fs"] / 1000
            times = (replica["time_ps"] - start_ps) / 1000
            values = replica["coordinates"][cv.name]
            label = f"Replica {simulation['replica_index']}"
            trace.plot(times, values, marker=".", markersize=2, linewidth=0.6, label=label)
            distribution.hist(
                values, bins=min(50, max(5, int(np.sqrt(len(values))))),
                density=True, histtype="step", label=label,
            )
        axis_label = f"{cv.name} ({cv.units})"
        trace.set(xlabel="Production time (ns)", ylabel=axis_label)
        distribution.set(xlabel=axis_label, ylabel="Unweighted sampled density")
        trace.legend()
        distribution.legend()
        fig.suptitle(f"{cv.name}: sampled values (unweighted diagnostics)")
        fig.tight_layout()
        fig.savefig(target, dpi=150)
        outputs[cv.name] = str(target)
    return outputs


def _plot_profile(
    profile: Profile, estimate: dict[str, Any], directory: Path, *,
    units: dict[str, str] | None = None, replica_indices: list[int] | None = None,
) -> None:
    """Export standalone figures with unsupported regions masked."""
    from matplotlib.figure import Figure

    fig = Figure(figsize=(7, 5))
    ax = fig.subplots()
    values = estimate["free_energies"][-1].copy()
    values[~estimate["mask"]] = np.nan
    if not np.any(estimate["mask"]):
        ax.text(
            0.5, 0.5,
            "No supported free-energy estimate\n\n"
            "No bins meet the frame-count requirement in every replica.\n"
            "Review sampling and bin edges.\n"
            "Unweighted time traces and distributions: cv_diagnostics/",
            ha="center", va="center", transform=ax.transAxes, fontsize=10,
        )
        ax.set_xlim(profile.edges[0][0], profile.edges[0][-1])
        ax.set_ylabel("Free energy (kJ/mol)" if len(profile.cvs) == 1 else profile.cvs[1])
        if len(profile.cvs) == 1:
            ax.set_yticks([])
        else:
            ax.set_ylim(profile.edges[1][0], profile.edges[1][-1])
    elif len(profile.cvs) == 1:
        centers = (np.array(profile.edges[0][:-1]) + np.array(profile.edges[0][1:])) / 2
        for i, free in enumerate(estimate["free_energies"][:-1]):
            ax.plot(
                centers, np.where(estimate["mask"], free, np.nan), alpha=0.4,
                marker="o", markersize=4,
                label=f"Replica {replica_indices[i] if replica_indices else i}",
            )
        ax.plot(centers, values, color="black", marker="o", markersize=5, label="Combined")
        ax.fill_between(
            centers, estimate["ci"][-1, 0], estimate["ci"][-1, 1], color="black", alpha=0.15
        )
        ax.set_ylabel("Free energy (kJ/mol)")
        ax.legend()
    else:
        mesh = ax.pcolormesh(
            profile.edges[0],
            profile.edges[1],
            values.reshape(tuple(len(e) - 1 for e in profile.edges)).T,
            shading="flat",
        )
        fig.colorbar(mesh, ax=ax, label="Free energy (kJ/mol)")
        ax.set_ylabel(profile.cvs[1])
    name = profile.cvs[0]
    ax.set_xlabel(f"{name} ({units[name]})" if units and name in units else name)
    ax.set_xlim(profile.edges[0][0], profile.edges[0][-1])
    if len(profile.cvs) == 2 and units:
        second = profile.cvs[1]
        ax.set_ylabel(f"{second} ({units[second]})")
    ax.set_title(profile.name)
    flags = ", ".join(estimate["flags"]) or "sampling review required"
    fig.text(0.02, 0.02, textwrap.fill(flags, width=90), fontsize=8)
    fig.tight_layout(rect=(0, 0.12, 1, 1))
    fig.savefig(directory / f"{profile.name}.png", dpi=160)

"""Post-docking pose stability on protein-aligned plain-MD frames."""

from __future__ import annotations

import csv
import itertools
from collections import Counter
from types import SimpleNamespace

import numpy as np
from caddforge.core.filesystem import atomic_write_json
from pydantic import Field, model_validator

from ..trajectory_analysis import TrajectoryAnalysisConfig, TrajectoryAnalysisWorkflow
from ..trajectory_analysis.analysis import _selection
from ..trajectory_common import protein_atom_indices
from .config import PoseOptions


class PoseAnalysisConfig(TrajectoryAnalysisConfig, PoseOptions):
    ligand_selection: str = Field(
        default="resname LIG",
        min_length=1,
        description="Select one whole ligand residue, including hydrogens.",
    )
    duration_ns: float | None = Field(
        default=None,
        gt=0,
        allow_inf_nan=False,
        description="Analyze up to this elapsed time from the first selected frame per segment.",
    )
    compare_replicas: bool = Field(
        default=False,
        description="Sources are independent repeats of the same starting pose.",
    )

    @model_validator(mode="after")
    def validate_pose(self):
        for source in self.sources:
            if source.sampling_semantics == "biased":
                raise ValueError("Pose stability requires unbiased trajectories")
            if source.trajectory_format == "dcd" and not source.frame_time_segments:
                raise ValueError("DCD requires frame_time_segments for physical slopes")
        if self.compare_replicas and len(self.sources) < 2:
            raise ValueError("Replica comparison requires multiple sources")
        return self


def _rmsd(delta):
    return float(np.sqrt(np.mean(np.sum(delta**2, axis=-1))))


def _fit(x, y, ligand):
    """Least-squares proper rotation from x to y, applied to ligand."""
    a, b = x.mean(0), y.mean(0)
    u, _, v = np.linalg.svd((x - a).T @ (y - b))
    if np.linalg.det(u @ v) < 0:
        u[:, -1] *= -1
    return (ligand - a) @ u @ v + b


def _slope(time, values):
    dt = np.asarray(time) - np.mean(time)
    return float(dt @ values / (dt @ dt)) if len(time) > 1 else None


def _fraction(n, d):
    return n / d if d else None


class PoseGeometry:
    """One validated topology shared by stage and trajectory measurements."""

    def __init__(
        self, config, top, ligand_selection, fit_selection="protein and backbone"
    ):
        self.cfg = config
        ligand = set(map(int, _selection(top, ligand_selection, "Ligand")))
        protein = set(
            map(int, protein_atom_indices(SimpleNamespace(topology=top), None))
        )
        residue = top.atom(min(ligand)).residue
        if (
            ligand & protein
            or residue.is_water
            or ligand != {a.index for a in residue.atoms}
        ):
            raise ValueError("Select one complete nonprotein, nonwater ligand residue")
        atoms = list(top.atoms)
        if any(atoms[i].element is None for i in ligand):
            raise ValueError("Ligand elements required")

        def heavy(indices):
            return np.array(
                [
                    i
                    for i in sorted(indices)
                    if atoms[i].element and atoms[i].element.atomic_number > 1
                ],
                dtype=int,
            )

        self.lig = heavy(ligand)
        self.pro = heavy(protein)
        self.ca = _selection(top, "protein and name CA", "Protein QC")
        self.backbone = _selection(top, "protein and backbone", "Backbone")
        fit = _selection(top, fit_selection, "Fit")
        if not set(fit) <= protein:
            raise ValueError("Pose fit must use only protein atoms")
        if len(self.lig) < 2:
            raise ValueError("Need at least two ligand heavy atoms")
        self.mass = [atoms[i].element.mass for i in sorted(ligand)]
        self.all_lig = sorted(ligand)
        self.res = np.array([atom.residue.index for atom in atoms])
        self.donors = []
        self.acceptors = {}
        for side, other in ((True, protein), (False, ligand)):
            self.acceptors[side] = np.array(
                [
                    i
                    for i in sorted(other)
                    if atoms[i].element and atoms[i].element.symbol in ("N", "O")
                ],
                dtype=int,
            )
        edges = set()
        for a, b in top.bonds:
            i, j = a.index, b.index
            if (i in ligand) != (j in ligand):
                raise ValueError("Covalently attached ligands are unsupported")
            if i in ligand and j in ligand:
                edges.add(tuple(sorted((i, j))))
            if a.element and a.element.symbol == "H":
                a, b = b, a
            if (
                (a.index in protein or a.index in ligand)
                and a.element
                and a.element.symbol in ("N", "O")
                and b.element
                and b.element.symbol == "H"
            ):
                self.donors.append((a.index, b.index, a.index in ligand))
        seen = {min(ligand)}
        while True:
            expanded = seen.union(*(pair for pair in edges if seen.intersection(pair)))
            if expanded == seen:
                break
            seen = expanded
        if seen != ligand:
            raise ValueError("Ligand requires complete bonded connectivity")
        self.hbond_available = all(
            any(atoms[i].element and atoms[i].element.symbol == "H" for i in group)
            for group in (ligand, protein)
        )
        self.perms = [np.arange(len(self.lig))]
        for p in config.symmetry_permutations:
            if sorted(p) != list(range(len(self.lig))):
                raise ValueError("Invalid symmetry permutation length or indices")
            mapping = dict(zip(self.lig, self.lig[p]))
            graph = {e for e in edges if set(e) <= mapping.keys()}
            if any(
                atoms[i].element != atoms[j].element for i, j in mapping.items()
            ) or any(
                tuple(sorted((mapping[i], mapping[j]))) not in graph for i, j in graph
            ):
                raise ValueError("Symmetry must preserve elements and connectivity")
            self.perms.append(np.array(p))
        self.fit = fit
        self.extra_references = {}
        self.identity = [(atoms[i].name, atoms[i].element.symbol) for i in self.lig]

    def interactions(self, x):
        from scipy.spatial import cKDTree

        distances = cKDTree(x[self.lig]).query(x[self.pro])[0]
        contacts = set(
            map(int, self.res[self.pro[distances <= self.cfg.contact_angstrom]])
        )
        sites = set(self.res[self.pro[distances <= self.cfg.site_radius_angstrom]])
        hb = set()
        if self.hbond_available:
            for donor, h, side in self.donors:
                if (
                    not side
                    and self.res[donor] not in sites
                    and self.cfg.site_radius_angstrom >= 4
                ):
                    continue
                accept = self.acceptors[side]
                v = x[accept] - x[h]
                lengths = np.linalg.norm(v, axis=1)
                u = x[donor] - x[h]
                for a in accept[
                    (lengths < 2.5)
                    & ((v @ u) < np.cos(np.deg2rad(120)) * lengths * np.linalg.norm(u))
                ]:
                    hb.add((donor, int(a)))
        fingerprint = {("contact", i) for i in contacts}
        fingerprint.update(
            (
                "donor" if d in self.all_lig else "acceptor",
                int(self.res[a if d in self.all_lig else d]),
            )
            for d, a in hb
        )
        return contacts, hb, fingerprint, list(sites)

    def set_reference(self, reference):
        self.ref = reference.xyz[0].astype(float) * 10
        anchors = self.ref[self.fit]
        if (
            not np.isfinite(self.ref).all()
            or np.linalg.matrix_rank(anchors - anchors.mean(0), tol=1e-5) < 2
        ):
            raise ValueError(
                "Reference requires finite coordinates and non-collinear fit atoms"
            )
        self.contacts, self.hb, self.fp, sites = self.interactions(self.ref)
        self.site = self.backbone[np.isin(self.res[self.backbone], sites)]
        self.site_valid = (
            len(self.site) >= 3
            and np.linalg.matrix_rank(
                self.ref[self.site] - self.ref[self.site].mean(0), tol=1e-5
            )
            >= 2
        )

    def measure(self, frame):
        """Shared geometry for aligned stage snapshots and production frames."""
        x = frame.xyz[0].astype(float) * 10
        ref = self.ref
        l, r = x[self.lig], ref[self.lig]
        contacts, hb, fp, _ = self.interactions(x)
        site = self.site
        local = None
        if (
            self.site_valid
            and np.linalg.matrix_rank(x[site] - x[site].mean(0), tol=1e-5) >= 2
        ):
            local = _rmsd(_fit(x[site], ref[site], l) - r)
        metrics = {
            "ligand_rmsd": _rmsd(l - r),
            "internal_rmsd": _rmsd(_fit(l, r, l) - r),
            "com_displacement": float(
                np.linalg.norm(
                    np.average(
                        x[self.all_lig] - ref[self.all_lig], axis=0, weights=self.mass
                    )
                )
            ),
            "site_rmsd": local,
            "symmetry_rmsd": min(_rmsd(l - r[p]) for p in self.perms),
            "contact_retention": _fraction(
                len(contacts & self.contacts), len(self.contacts)
            ),
            "fingerprint_similarity": _fraction(len(fp & self.fp), len(fp | self.fp)),
            "hbond_retention": _fraction(len(hb & self.hb), len(self.hb)),
            "hbond_count": len(hb) if self.hbond_available else None,
            "protein_ca_rmsd": _rmsd(x[self.ca] - ref[self.ca]),
            "pocket_backbone_rmsd": _rmsd(x[site] - ref[site]) if len(site) else None,
        }
        for name, other in self.extra_references.items():
            aligned = _fit(x[self.fit], other[self.fit], l)
            metrics[f"{name}_rmsd"] = _rmsd(aligned - other[self.lig])
        return metrics, hb


class PoseMeasurements(PoseGeometry):
    """Consume fitted coordinates once. Retain only scalar traces and occupancy counts."""

    def __init__(self, config, source, top, out, total):
        super().__init__(config, top, config.ligand_selection, config.fit_selection)
        self.source, self.out = source, out
        if source.trajectory_format == "dcd":
            mappings = source.frame_time_segments
            if (
                mappings[-1].stop_frame != total
                or mappings[0].first_frame
                or any(
                    a.stop_frame != b.first_frame
                    for a, b in itertools.pairwise(mappings)
                )
            ):
                raise ValueError("DCD time mapping must cover all frames without gaps")
        self.windows = {}
        self.segment = None
        self.summaries = []

    def __enter__(self):
        self.handle = (self.out / "pose-frames.csv").open("w", newline="")
        self.writer = None
        return self

    def __exit__(self, kind, *args):
        self.handle.close()
        if kind is None:
            self.finish()

    def observe(self, segment, index, time_ps, bounds, frame, reference):
        if segment != self.segment:
            if self.segment is not None:
                self.finish()
            self.segment = segment
            self.set_reference(reference)
            self.rows = []
            self.qc = []
            self.occupancy = Counter({bond: 0 for bond in self.hb})
            self.bounds = list(map(float, bounds))
        metrics, hb = self.measure(frame)
        time = float(time_ps) / 1000
        if time_ps >= bounds[1] - 20000:
            self.qc.append((time, metrics["protein_ca_rmsd"]))
        for end, (rows, qc) in self.windows.items():
            if time <= end + 1e-12:
                if time >= end - 20 - 1e-12:
                    qc.append((time, metrics["protein_ca_rmsd"]))
                if time >= end * (1 - self.cfg.window_fraction) - 1e-12:
                    rows.append((time, metrics))
        selected = (
            time_ps >= bounds[1] - (bounds[1] - bounds[0]) * self.cfg.window_fraction
        )
        row = dict(
            segment=segment,
            source_frame=index,
            time_ns=time,
            in_window=bool(selected),
            **metrics,
        )
        if self.writer is None:
            self.writer = csv.DictWriter(self.handle, fieldnames=row.keys())
            self.writer.writeheader()
        self.writer.writerow(row)
        if selected:
            self.rows.append((time, metrics))
            self.occupancy.update(hb)

    def finish(self):
        summary = self.summarize(
            self.rows, self.qc, (self.bounds[1] - self.bounds[0]) / 1000
        )
        summary["hbond_occupancy"] = (
            [
                {"donor": d, "acceptor": a, "fraction": count / len(self.rows)}
                for (d, a), count in sorted(self.occupancy.items())
            ]
            if self.hbond_available
            else None
        )
        self.summaries.append(summary)

    def summarize(self, samples, qc, duration):
        times, rows = zip(*samples)
        qt, q = zip(*qc)
        means = {
            k: float(np.mean([r[k] for r in rows]))
            if all(r[k] is not None for r in rows)
            else None
            for k in rows[0]
        }
        rmsd = [r["ligand_rmsd"] for r in rows]
        value = means["ligand_rmsd"]
        slope = _slope(qt, q)
        flags = []
        if len(rows) < 2 or slope is None:
            flags.append("insufficient_frames")
        if np.mean(q) > self.cfg.protein_limit_angstrom:
            flags.append("protein_rmsd")
        if (
            slope is not None
            and duration >= 20
            and slope >= self.cfg.protein_slope_limit
        ):
            flags.append("protein_drift")
        decision = (
            "review"
            if flags
            else "keep"
            if value < self.cfg.cutoff_angstrom
            else "reject"
        )
        if "docked_rmsd" in means:
            means["reference_disagreement"] = (value < self.cfg.cutoff_angstrom) != (
                means["docked_rmsd"] < self.cfg.cutoff_angstrom
            )
        return dict(
            source=self.source.id,
            segment=self.segment,
            elapsed_ns=duration,
            window_start_ns=times[0],
            window_end_ns=times[-1],
            window_frames=len(rows),
            decision=decision,
            qc_flags=",".join(flags),
            short_run=duration < 100,
            protein_slope_enforced=duration >= 20,
            band="highly_stable"
            if value < 1.82
            else "stable"
            if value < 2.5
            else "borderline"
            if value < 3
            else "unstable",
            **means,
            ligand_rmsd_std=float(np.std(rmsd)),
            ligand_slope=_slope(times, rmsd),
            qc_ca_mean=float(np.mean(q)),
            qc_ca_slope=slope,
            qc_frames=len(q),
        )

    def complete(self, result, max_points):
        result["poses"] = self.summaries
        result["ligand_identity"] = self.identity
        result["heavy_indices"] = self.lig.tolist()
        result["windows"] = [
            self.summarize(rows, qc, end) for end, (rows, qc) in self.windows.items()
        ]
        with (self.out / "pose-frames.csv").open() as f:
            stride = max(1, (result["frames"] + max_points - 1) // max_points)
            samples = [
                row for i, row in enumerate(csv.DictReader(f)) if i % stride == 0
            ]
        labels = {"ligand_rmsd": "Ligand in-complex RMSD"}
        labels.update(
            {
                f"{key}_rmsd": f"Ligand RMSD from {key} pose"
                for key in self.extra_references
            }
        )
        for key, label in labels.items():
            result["series"].append(
                {
                    "label": f"{self.source.id} · {label}",
                    "group": self.source.id,
                    "x_label": "Time",
                    "x_unit": "ns",
                    "y_label": label,
                    "y_unit": "Å",
                    "points": [
                        [float(r["time_ns"]), float(r[key]), int(r["segment"])]
                        for r in samples
                    ],
                    "csv": f"{self.source.id}/pose-frames.csv",
                }
            )


class PoseAnalysisWorkflow(TrajectoryAnalysisWorkflow):
    tool_name = "pose-stability-analysis"
    observer_factory = PoseMeasurements

    def additional_results(self, records, output, destination):
        return write_pose_summary(
            self.config,
            records,
            output,
            destination,
            compare_replicas=self.config.compare_replicas,
        )


def write_pose_summary(
    config, records, output, destination, *, compare_replicas, screening=None
):
    """Combine per-segment results. Only independent repeats permit a consensus."""
    rows = [row for record in records for row in record["poses"]]
    metrics = {
        label: sum(row["decision"] == label for row in rows)
        for label in ("keep", "reject", "review")
    }
    if compare_replicas:
        if any(
            len(r["poses"]) != 1
            or r["ligand_identity"] != records[0]["ligand_identity"]
            for r in records
        ):
            raise ValueError(
                "Compare only single-segment replicas with matching ligand atom identities"
            )
        n = metrics["keep"] + metrics["reject"]
        if n >= 2:
            metrics["replica_pair_agreement"] = 1 - 2 * metrics["keep"] * metrics[
                "reject"
            ] / (n * (n - 1))
            metrics["replica_rmsd_std"] = float(
                np.std([r["ligand_rmsd"] for r in rows if r["decision"] != "review"])
            )
    if screening is not None:
        metrics.update(screening_metrics(rows, metrics, screening))
    atomic_write_json(
        output / "pose-summary.json",
        {
            "version": 1,
            **(screening or {}),
            "metrics": metrics,
            "segments": rows,
            "cutoff_angstrom": config.cutoff_angstrom,
            "window_fraction": config.window_fraction,
            "ligand_heavy_indices": {r["id"]: r["heavy_indices"] for r in records},
        },
    )
    with (output / "pose-summary.csv").open("w", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[k for k in rows[0] if k != "hbond_occupancy"],
            extrasaction="ignore",
        )
        writer.writeheader()
        writer.writerows(rows)
    return metrics, {
        "pose_summary": destination / "pose-summary.json",
        "pose_table": destination / "pose-summary.csv",
    }


def screening_metrics(rows, counts, screening):
    # Never average decisions across different outcomes or discard an unsuccessful replica.
    decision = next(
        (key for key in ("keep", "reject") if counts[key] == len(rows)), "review"
    )
    stages = screening["stages"]
    metrics = {
        "decision": decision,
        "replicas": len(rows),
        "production_ns": rows[0]["elapsed_ns"],
        "reference_disagreements": sum(row["reference_disagreement"] for row in rows),
    }
    for name, label in (("minimized", "minimization"), ("release", "equilibration")):
        sample = [
            stage
            for history in stages.values()
            for stage in history
            if stage["stage"] == name
        ]
        if sample:
            metrics[label + "_would_reject"] = sum(
                stage["would_reject"] for stage in sample
            )
    if len(rows) == 1:
        for key in (
            "ligand_rmsd",
            "docked_rmsd",
            "minimized_rmsd",
            "contact_retention",
        ):
            if rows[0][key] is not None:
                metrics[key] = rows[0][key]
    return metrics

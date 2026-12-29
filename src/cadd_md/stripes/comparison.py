"""CSV adapters and streamed scoring. One token index is shared by both collections."""

import csv
from collections import defaultdict
from itertools import combinations, product
from pathlib import Path

import numpy as np
from caddforge.core.filesystem import atomic_write_json, file_sha256
from caddforge.core.reporting import current_reporter

from .similarity import UPSTREAM_COMMIT, UPSTREAM_LIMIT, Profile, score, upstream


class AmbiguousID(ValueError):
    """IDs cannot be used to associate profiles uniquely."""


def _rows(paths):
    # csv's default 128 KiB limit is too small for long trajectories.
    old = csv.field_size_limit()
    try:
        csv.field_size_limit(max(old, 2**31 - 1))
        for path in paths:
            with path.open(encoding="utf-8-sig", newline="") as f:
                for number, row in enumerate(csv.DictReader(f, strict=True), 2):
                    yield path, number, row
    finally:
        csv.field_size_limit(old)


def _load(cfg, diagnostics):
    index = {}
    queries, refs, paired = {}, {}, {}
    counts = defaultdict(int)

    def read(path, line, name, raw):
        if not name or not name.strip():
            raise ValueError("Missing profile ID")
        p = Profile.read(name, raw, index)
        if p.extended:
            diagnostics.writerow([path, line, name, "extended", p.frames * p.size])
            counts["extended"] += 1
        return p

    def insert(collection, p):
        if p.name in collection:
            raise AmbiguousID(f"Duplicate profile ID {p.name}")
        collection[p.name] = p

    for paths, collection in ((cfg.input_paths, queries), (cfg.reference_paths, refs)):
        for path, line, r in _rows(paths):
            key = r.get("mol_id") or r.get("folder_name")
            try:
                if cfg.mode == "paired":
                    ref = read(path, line, key, r.get("stripes"))
                    if key in refs and refs[key].history_digest != ref.history_digest:
                        raise AmbiguousID(f"Conflicting reference profiles for {key}")
                    query = read(path, line, r.get("ligand_idx"), r.get("gen stripes"))
                    refs[key] = ref
                    insert(queries, query)
                    paired[query.name] = key
                else:
                    query = read(path, line, key, r.get("STRIPES"))
                    insert(collection, query)
            except AmbiguousID as exc:
                raise ValueError(f"{path}:{line}: {exc}") from exc
            except ValueError as exc:
                counts["invalid"] += 1
                diagnostics.writerow([path, line, key, "invalid", str(exc)])
                continue
            if cfg.expected_frames and query.frames != cfg.expected_frames:
                counts["incomplete"] += 1
                diagnostics.writerow(
                    [path, line, query.name, "incomplete", query.frames]
                )
    return queries, refs, paired, dict(counts)


class Distribution:
    """Fixed-memory histogram for large comparison jobs."""

    def __init__(self):
        self.bins = np.linspace(0, 1, 41)
        self.counts = np.zeros(40, dtype=np.int64)

    def add(self, value):
        self.counts[min(39, max(0, int(value * 40)))] += 1


def _plot(data, path):
    from matplotlib.figure import Figure

    fig = Figure(figsize=(8, 3 * len(data)), layout="constrained")
    for i, (metric, groups) in enumerate(data.items(), 1):
        ax = fig.add_subplot(len(data), 1, i)
        for label, h in groups.items():
            if h.counts.sum():
                ax.stairs(h.counts / h.counts.sum(), h.bins, label=label)
        ax.set(xlabel=metric, ylabel="Fraction", xlim=(0, 1))
        if ax.lines or ax.patches:
            ax.legend()
    fig.savefig(path, dpi=130)


def _pairs(cfg, queries, refs, paired, groups):
    n = len(queries)
    if cfg.mode == "pairwise":
        count = n * (n - 1) // 2
        pairs = combinations(queries.values(), 2)
    elif cfg.mode == "reference":
        count = n * len(refs)
        pairs = product(queries.values(), refs.values())
    else:
        count = n
        if cfg.size_matched_control:
            count += sum(
                len(groups[refs[r].size]) - 1
                for q, r in paired.items()
                if not cfg.expected_frames or queries[q].frames == cfg.expected_frames
            )
        pairs = ((q, refs[paired[q.name]]) for q in queries.values())
    if not count:
        raise ValueError(
            "No valid STRIPES pairs. Check IDs, columns, profile syntax and collection sizes"
        )
    if count > 1_000_000 and not cfg.allow_large_comparison:
        raise ValueError(
            f"{count} comparisons including controls. Set allow_large_comparison: true to proceed"
        )
    return count, pairs


def compare(cfg, out: Path):
    with (out / "diagnostics.csv").open("w", newline="") as f:
        diag = csv.writer(f)
        diag.writerow(["path", "row", "id", "status", "detail"])
        queries, refs, paired, diagnostics = _load(cfg, diag)
    groups = defaultdict(list)
    for r in refs.values():
        groups[r.size].append(r)
    count, pairs = _pairs(cfg, queries, refs, paired, groups)
    reporter = current_reporter()
    if reporter:
        reporter.stage("comparison", total=count, unit="pairs")
    totals = {
        m: {"eligible": 0, "above": 0, "intended_sum": 0.0, "control_sum": 0.0}
        for m in cfg.metrics
    }
    plots = {m: defaultdict(Distribution) for m in cfg.metrics}
    done = rows = 0
    with (
        (out / "similarities.csv").open("w", newline="") as f,
        (out / "controls.csv").open("w", newline="") as g,
    ):
        matches, controls = csv.writer(f), csv.writer(g)
        matches.writerow(
            [
                "query_id",
                "reference_id",
                "query_atoms",
                "reference_atoms",
                "query_frames",
                "reference_frames",
                "extended",
                *cfg.metrics,
            ]
        )
        controls.writerow(
            [
                "query_id",
                "reference_id",
                "metric",
                "intended",
                "n_controls",
                "mean",
                "sd",
                "delta",
                "percentile",
                "above_mean",
                "status",
            ]
        )
        for q, r in pairs:
            rows += 1
            eligible = not cfg.expected_frames or q.frames == cfg.expected_frames
            pool = (
                [z for z in groups[r.size] if z.name != r.name]
                if cfg.size_matched_control and eligible
                else []
            )
            values = []
            for m in cfg.metrics:
                s = score(q, r, m)
                values.append(s)
                if not cfg.size_matched_control:
                    plots[m]["All pairs"].add(s)
                    continue
                prefix = [q.name, r.name, m, s, len(pool)]
                if not pool:
                    controls.writerow(
                        [
                            *prefix,
                            None,
                            None,
                            None,
                            None,
                            None,
                            "no_controls" if eligible else "incomplete",
                        ]
                    )
                    continue
                others = np.array([score(q, z, m) for z in pool])
                mean = float(others.mean())
                tie = np.isclose(others, s, rtol=0, atol=1e-12)
                percentile = (
                    100 * (np.sum((others < s) & ~tie) + 0.5 * tie.sum()) / len(pool)
                )
                above = s - mean > 1e-12
                controls.writerow(
                    [*prefix, mean, others.std(), s - mean, percentile, above, "ok"]
                )
                t = totals[m]
                t["eligible"] += 1
                t["above"] += int(above)
                t["intended_sum"] += s
                t["control_sum"] += mean
                plots[m]["Intended"].add(s)
                plots[m]["Size-matched mean"].add(mean)
            matches.writerow(
                [
                    q.name,
                    r.name,
                    q.size,
                    r.size,
                    q.frames,
                    r.frames,
                    q.extended or r.extended,
                    *values,
                ]
            )
            done += 1 + len(pool)
            if reporter:
                reporter.advance(done)
    summary = {}
    for m, t in totals.items():
        n = t["eligible"]
        summary[m] = {
            "eligible": n,
            "above_control": t["above"],
            "intended_mean": t["intended_sum"] / n if n else None,
            "control_mean": t["control_sum"] / n if n else None,
            "mean_delta": (t["intended_sum"] - t["control_sum"]) / n if n else None,
        }
    metrics = {
        "pairs": rows,
        "comparisons": done,
        "queries": len(queries),
        "references": len(refs),
        "invalid_rows": diagnostics.get("invalid", 0),
    }
    atomic_write_json(
        out / "summary.json", dict(**metrics, diagnostics=diagnostics, metrics=summary)
    )
    _plot(plots, out / "similarity_distributions.png")
    return metrics, {
        "algorithms": cfg.metrics,
        "upstream_commit": UPSTREAM_COMMIT,
        "source_sha256": file_sha256(Path(upstream.__file__)),
        "default_token_limit": UPSTREAM_LIMIT,
        "diagnostics": diagnostics,
        "control_policy": "Other unique reference IDs with the intended reference atom count",
    }

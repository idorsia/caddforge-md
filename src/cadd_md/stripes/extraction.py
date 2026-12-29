"""Stream interaction events, atom-major profiles and segment-local statistics."""

import csv
import gzip
import shutil
from bisect import bisect_right
from collections import Counter, defaultdict
from contextlib import ExitStack
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryFile

import mdtraj as md
import numpy as np
from caddforge.core.reporting import current_reporter

from ..trajectory_analysis.analysis import _prepare_frame
from ..trajectory_metadata import load_topology
from .chemistry import Chemistry
from .geometry import Detector


def token(labels):
    if not labels:
        return "-"
    if len(labels) == 1:
        return next(iter(labels))
    return "[" + "".join(sorted(labels)) + "]"


@dataclass
class Runs:
    count: int = 0
    runs: int = 0
    longest: int = 0
    length: int = 0
    last: int = -1
    start_ps: float | None = None
    max_ps: float = 0
    sum_ps: float = 0
    previous_ps: float | None = None

    def observe(self, ordinal, time):
        if self.last < 0 or self.last + 1 != ordinal:
            self.runs += 1
            self.length = 0
            self.start_ps = time
        elif time is not None and self.previous_ps is not None:
            self.sum_ps += time - self.previous_ps
            if self.start_ps is not None:
                self.max_ps = max(self.max_ps, time - self.start_ps)
        self.length += 1
        self.count += 1
        self.longest = max(self.longest, self.length)
        self.last = ordinal
        self.previous_ps = time


class Segment:
    """Transpose to atom-major order on disk. Only counts and a plot sample stay in RAM."""

    def __init__(self, name, atoms, stack: ExitStack, out):
        self.name = name
        self.streams = {
            i: stack.enter_context(TemporaryFile(mode="w+t", dir=out.parent))  # noqa: SIM115 - segment ExitStack owns each stream
            for i in atoms
        }
        self.n = 0
        self.runs = defaultdict(Runs)
        self.residues = Counter()
        self.timed = True

    def append(self, labels, contacts, time):
        self.timed &= time is not None
        for i, stream in self.streams.items():
            stream.write(("." if self.n else "") + token(labels[i]))
        for key in contacts:
            self.runs[key].observe(self.n, time)
        self.residues.update({(r, t) for _, r, t in contacts if r != "*"})
        self.n += 1

    def finish(self, profiles, writers):
        profiles.write(self.name + ",")
        for ordinal, stream in enumerate(self.streams.values()):
            if ordinal:
                profiles.write(";")
            stream.seek(0)
            shutil.copyfileobj(stream, profiles)
        profiles.write("\n")
        for (i, r, t), v in sorted(self.runs.items()):
            prefix = [self.name, i, r, t]
            writers["occupancies"].writerow(
                [*prefix, v.count, self.n, v.count / self.n]
            )
            writers["persistence"].writerow(
                [
                    *prefix,
                    v.runs,
                    v.longest,
                    v.count / v.runs,
                    v.max_ps if self.timed else None,
                    v.sum_ps / v.runs if self.timed else None,
                ]
            )
        for (r, t), n in sorted(self.residues.items()):
            writers["residue_map"].writerow([self.name, r, t, n, self.n, n / self.n])
        return {"mol_id": self.name, "frames": self.n, "physical_time": self.timed}


class Plots:
    def __init__(self):
        self.sample = []
        self.step = 1
        self.counts = Counter()
        self.frames = 0

    def append(self, labels, contacts):
        if self.frames % self.step == 0:
            codes = "HBSXPC"
            self.sample.append(
                [
                    0
                    if not ts
                    else 7
                    if len(ts) > 1
                    else 1 + codes.index(next(iter(ts))[0])
                    for ts in labels.values()
                ]
            )
            if len(self.sample) > 1500:
                self.sample = self.sample[::2]
                self.step *= 2
        self.counts.update({(r, t) for _, r, t in contacts if r != "*"})
        self.frames += 1

    def save(self, out):
        from matplotlib.colors import ListedColormap
        from matplotlib.figure import Figure

        fig = Figure(figsize=(10, 5), layout="constrained")
        ax = fig.subplots()
        colors = ListedColormap(
            [
                "#eeeeee",
                "#0072b2",
                "#e69f00",
                "#009e73",
                "#cc79a7",
                "#56b4e9",
                "#d55e00",
                "#242424",
            ]
        )
        im = ax.imshow(
            np.array(self.sample).T,
            cmap=colors,
            aspect="auto",
            interpolation="nearest",
            vmin=-0.5,
            vmax=7.5,
        )
        fig.colorbar(im, ax=ax, ticks=range(8)).set_ticklabels(
            [
                "None",
                "H bond",
                "Hydrophobic",
                "Salt",
                "Halogen",
                "π stack",
                "Cation–π",
                "Multiple",
            ]
        )
        ax.set(
            xlabel=f"Sample index (every {self.step} selected frames)",
            ylabel="STRIPES atom position (zero-based)",
        )
        fig.savefig(out / "interaction_timeline.png", dpi=130)
        fig = Figure(figsize=(9, 7), layout="constrained")
        ax = fig.subplots()
        if self.counts:
            totals = Counter()
            for (r, t), n in self.counts.items():
                totals[r] += n
            residues = sorted(totals, key=lambda r: (-totals[r], r))[:30]
            tokens = sorted({t for _, t in self.counts})
            values = np.array(
                [[self.counts[r, t] / self.frames for t in tokens] for r in residues]
            )
            im = ax.imshow(values, aspect="auto", cmap="viridis", vmin=0, vmax=1)
            fig.colorbar(im, ax=ax, label="Fraction of selected frames")
            ax.set_xticks(range(len(tokens)), tokens, rotation=45)
            ax.set_yticks(range(len(residues)), residues)
            ax.set_title("Residue occupancy across selected frames (up to 30 residues)")
        else:
            ax.text(0.5, 0.5, "No detected contacts", ha="center")
        fig.savefig(out / "residue_occupancy.png", dpi=130)


def _frames(cfg, chem, top):
    bounds = {s.first_frame for s in cfg.frame_time_segments} | set(
        cfg.segment_start_frames
    )
    starts = [s.first_frame for s in cfg.frame_time_segments]
    prev = None
    plan = {}
    index = -1
    segment = 0
    reporter = current_reporter()
    if reporter:
        reporter.stage("extraction", unit="frames", summary="Reading trajectory")
    for chunk in md.iterload(str(cfg.trajectory_path), top=top, chunk=cfg.chunk_frames):
        if chunk.n_atoms != top.n_atoms:
            raise ValueError("Topology and trajectory atom counts differ")
        for offset, raw in enumerate(chunk.time):
            index += 1
            time = None if cfg.trajectory_path.suffix.lower() == ".dcd" else float(raw)
            pos = bisect_right(starts, index) - 1
            if pos >= 0:
                s = cfg.frame_time_segments[pos]
                if index < s.stop_frame:
                    time = s.first_time_ps + (index - s.first_frame) * s.interval_ps
            if time is not None and not np.isfinite(time):
                raise ValueError("Nonfinite frame time")
            if index and (
                index in bounds
                or (time is not None and prev is not None and time <= prev)
            ):
                segment += 1
            prev = time
            if (
                index < cfg.start_frame
                or (cfg.stop_frame is not None and index >= cfg.stop_frame)
                or (index - cfg.start_frame) % cfg.stride
            ):
                continue
            frame = chunk[offset]
            if not np.isfinite(frame.xyz).all():
                raise ValueError("Nonfinite coordinates")
            frame = _prepare_frame(frame, chem.protein, cfg.reconstruct_pbc, plan)
            box = None
            if cfg.reconstruct_pbc and frame.unitcell_vectors is not None:
                box = np.r_[
                    frame.unitcell_lengths[0] * 10, frame.unitcell_angles[0]
                ].astype(np.float32)
            yield segment, index, time, frame.xyz[0].astype(float) * 10, box
        if reporter:
            reporter.advance(index + 1)
        if cfg.stop_frame is not None and index + 1 >= cfg.stop_frame and not bounds:
            break
    if any(i > index for i in bounds) or any(
        s.stop_frame > index + 1 for s in cfg.frame_time_segments
    ):
        raise ValueError("Time mapping or restart beyond trajectory")


_HEADERS = {
    "atoms": "position trajectory_index template_index name element features",
    "frames": "mol_id source_frame time_ps periodic",
    "occupancies": "mol_id atom residue token occupied_frames selected_frames occupancy",
    "persistence": "mol_id atom residue token runs max_frames mean_frames max_span_ps mean_span_ps",
    "residue_map": "mol_id residue token occupied_frames selected_frames occupancy",
    "interactions": "mol_id source_frame time_ps ligand_indices protein_indices residue token distance_A angle_deg hydrogen_index offset_A",
}


def extract(cfg, out: Path):
    # Keep explicit Amber variants (e.g. ASH and LYN) when assigning charges.
    top = (
        md.load_prmtop(str(cfg.topology_path), standard_names=False)
        if cfg.topology_path.suffix.lower() == ".prmtop"
        else load_topology(cfg.topology_path)
    )
    chem = Chemistry(cfg, top)
    detector = Detector(chem, cfg.thresholds)
    plots = Plots()
    segments = []
    current = history = None
    events = 0
    with ExitStack() as stack:
        writers = {}
        for name, header in _HEADERS.items():
            if name == "interactions":
                handle = stack.enter_context(
                    gzip.open(out / "interactions.csv.gz", "wt", newline="")
                )
            else:
                handle = stack.enter_context(
                    (out / (name + ".csv")).open("w", newline="")
                )
            writers[name] = csv.writer(handle)
            writers[name].writerow(header.split())
        profiles = stack.enter_context((out / "stripes.csv").open("w", newline=""))
        profiles.write("mol_id,STRIPES\n")
        for pos, i in enumerate(chem.ligand):
            a = chem.atoms[i]
            writers["atoms"].writerow(
                [
                    pos,
                    i,
                    chem.mapping[i],
                    a.name,
                    a.element.symbol,
                    " ".join(chem.lig.labels(i)),
                ]
            )
        streams = stack.enter_context(ExitStack())
        for segment, index, time, xyz, box in _frames(cfg, chem, top):
            if current != segment:
                if history is not None:
                    segments.append(history.finish(profiles, writers))
                streams.close()
                current = segment
                name = (
                    cfg.mol_id if segment == 0 else f"{cfg.mol_id}__segment_{segment}"
                )
                history = Segment(name, chem.ligand, streams, out)
            writers["frames"].writerow([name, index, time, box is not None])
            labels = {i: set() for i in chem.ligand}
            contacts = set()
            for event in detector.events(xyz, box):
                events += 1
                residue = chem.residue_id(event.protein[0])
                writers["interactions"].writerow(
                    [
                        name,
                        index,
                        time,
                        " ".join(map(str, event.ligand)),
                        " ".join(map(str, event.protein)),
                        residue,
                        event.token,
                        event.distance,
                        event.angle,
                        event.hydrogen,
                        event.offset,
                    ]
                )
                for i in event.ligand:
                    labels[i].add(event.token)
                    contacts.add((i, residue, event.token))
                    contacts.add((i, "*", event.token))
            history.append(labels, contacts, time)
            plots.append(labels, contacts)
        if history is None:
            raise ValueError("No frames selected")
        segments.append(history.finish(profiles, writers))
    plots.save(out)
    warnings = []
    if not all(s["physical_time"] for s in segments):
        warnings.append(
            "Missing physical time. Span statistics omitted for affected segments."
        )
    if not cfg.reconstruct_pbc:
        warnings.append("Periodic reconstruction and minimum-image distances disabled.")
    if not events:
        warnings.append("No interactions detected.")
    return {
        "segments": len(segments),
        "frames": plots.frames,
        "ligand_atoms": len(chem.ligand),
        "events": events,
    }, {
        "extractor": "CADDForge caddforge-v1",
        "segments": segments,
        "units": {"distance": "angstrom", "angle": "degree", "time": "ps"},
        "features": {"ligand": chem.lig.as_dict(), "protein": chem.pro.as_dict()},
        "warnings": warnings,
    }

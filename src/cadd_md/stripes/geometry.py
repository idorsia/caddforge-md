"""CADDForge v1 geometry. Distances in angstroms, angles in degrees."""

from dataclasses import dataclass

import numpy as np
from MDAnalysis.lib.distances import capped_distance, minimize_vectors


@dataclass(frozen=True)
class Event:
    ligand: tuple[int, ...]
    protein: tuple[int, ...]
    token: str
    distance: float
    angle: float | None = None
    hydrogen: int | None = None
    offset: float | None = None


def angle(a, b, acute=False):
    divisor = np.linalg.norm(a) * np.linalg.norm(b)
    if divisor < 1e-10:
        raise ValueError("Degenerate interaction geometry")
    cosine = np.dot(a, b) / divisor
    return float(
        np.degrees(np.arccos(np.clip(abs(cosine) if acute else cosine, -1, 1)))
    )


def plane(xyz, ring):
    points = xyz[list(ring)]
    center = points.mean(axis=0)
    _, s, v = np.linalg.svd(points - center, full_matrices=False)
    if s[1] < 1e-8:
        raise ValueError("Degenerate aromatic ring")
    return center, v[-1]


def _sites(f):
    return sorted(
        set(f.donors) | f.acceptors | f.hydrophobic | set(f.charge) | set(f.halogen)
    )


class Detector:
    def __init__(self, chem, settings):
        self.lig, self.pro = chem.lig, chem.pro
        self.lsites, self.psites = _sites(self.lig), _sites(self.pro)
        self.settings = settings

    def events(self, xyz, box=None):
        """Coordinates must have whole bonded groups, with a consistent periodic box."""
        cfg = self.settings
        lig, pro = self.lig, self.pro

        def delta(a, b):
            d = a - b
            return minimize_vectors(d[None, :], box)[0] if box is not None else d

        cutoff = max(
            cfg.hbond_distances[-1], cfg.hydrophobic, cfg.salt_bridge, cfg.halogen
        )
        if self.lsites and self.psites:
            pairs = capped_distance(
                xyz[self.lsites],
                xyz[self.psites],
                cutoff + 1e-4,
                box=box,
                return_distances=False,
            )
            for li, pi in sorted(map(tuple, pairs)):
                i, j = self.lsites[li], self.psites[pi]
                d = float(np.linalg.norm(delta(xyz[i], xyz[j])))
                if (
                    i in lig.hydrophobic
                    and j in pro.hydrophobic
                    and d <= cfg.hydrophobic
                ):
                    yield Event((i,), (j,), "B", d)
                if (
                    d <= cfg.salt_bridge
                    and lig.charge.get(i, 0) * pro.charge.get(j, 0) < 0
                ):
                    yield Event((i,), (j,), "S(+)" if lig.charge[i] > 0 else "S(-)", d)
                if i in lig.halogen and j in pro.acceptors and d <= cfg.halogen:
                    theta = angle(
                        delta(xyz[lig.halogen[i]], xyz[i]), delta(xyz[j], xyz[i])
                    )
                    if theta >= cfg.halogen_angle:
                        yield Event((i,), (j,), "X", d, theta)
                if d > cfg.hbond_distances[-1]:
                    continue
                for donor, acceptor, f, g, role in (
                    (i, j, lig, pro, "d"),
                    (j, i, pro, lig, "a"),
                ):
                    if acceptor not in g.acceptors:
                        continue
                    for h in f.donors.get(donor, ()):
                        theta = angle(
                            delta(xyz[donor], xyz[h]), delta(xyz[acceptor], xyz[h])
                        )
                        for strength, (dist, deg) in enumerate(
                            zip(cfg.hbond_distances, cfg.hbond_angles), 1
                        ):
                            if d <= dist and theta >= deg:
                                yield Event(
                                    (i,), (j,), f"H({role}{strength})", d, theta, h
                                )
                                break

        lp = {r: plane(xyz, r) for r in lig.rings}
        pp = (
            {r: plane(xyz, r) for r in pro.rings}
            if lp or 1 in lig.charge.values()
            else {}
        )
        for lr, (lc, ln) in lp.items():
            for pr, (pc, pn) in pp.items():
                vec = delta(pc, lc)
                d = float(np.linalg.norm(vec))
                if d > cfg.stacking:
                    continue
                theta = angle(ln, pn, acute=True)
                offset = float(max(np.linalg.norm(np.cross(vec, n)) for n in (ln, pn)))
                if theta <= cfg.stacking_angles[0]:
                    token = "P(f)" if offset <= cfg.lateral_offset else "P(o)"
                elif theta >= cfg.stacking_angles[1]:
                    token = "P(t)"
                else:
                    continue
                yield Event(lr, pr, token, d, theta, offset=offset)
        for rings, charges, ligand_ring in (
            (lp, pro.charge, True),
            (pp, lig.charge, False),
        ):
            for ring, (center, normal) in rings.items():
                for i, q in charges.items():
                    if q <= 0:
                        continue
                    vec = delta(xyz[i], center)
                    d = float(np.linalg.norm(vec))
                    if d <= cfg.cation_pi:
                        theta = angle(vec, normal, acute=True)
                        low, high = cfg.cation_angles
                        token = (
                            "C(p)"
                            if theta <= low
                            else "C(t)"
                            if theta < high
                            else "C(e)"
                        )
                        a, b = (ring, (i,)) if ligand_ring else ((i,), ring)
                        yield Event(a, b, token, d, theta)

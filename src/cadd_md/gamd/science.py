"""Independent GaMD equations and reproducible labelled random streams.

Energy quantities in this module are kJ/mol; distances are nm.
"""

from __future__ import annotations
from dataclasses import dataclass, asdict
import hashlib
import math
from typing import Any


def stream_seed(master: int, label: str) -> int:
    """Map a persisted master seed and stream label to an explicit nonzero seed."""
    return 1 + int.from_bytes(hashlib.sha256(f"{master}:{label}".encode()).digest()[:8], "big") % (
        2**31 - 2
    )


@dataclass(frozen=True)
class Boost:
    """Frozen lower-bound parameters, with shift-invariant singularity checks."""

    threshold: float
    k: float
    vmin: float
    vmax: float
    mean: float
    sigma: float

    @classmethod
    def calibrate(
        cls, vmin: float, vmax: float, mean: float, sigma: float, sigma0: float
    ) -> "Boost":
        if not all(math.isfinite(x) for x in (vmin, vmax, mean, sigma, sigma0)):
            raise ValueError("Nonfinite boost statistics")
        spread = vmax - vmin
        if spread <= 1e-10 or sigma <= 1e-10 or not vmin <= mean < vmax or sigma0 <= 0:
            raise ValueError("Insufficient potential-energy variation for GaMD calibration")
        k0 = min(1.0, sigma0 / sigma * spread / (vmax - mean))
        return cls(vmax, k0 / spread, vmin, vmax, mean, sigma)

    def evaluate(self, energy: float) -> tuple[float, float]:
        """Return bias and force multiplier; reject loss of monotonicity."""
        if not math.isfinite(energy):
            raise ValueError("Nonfinite potential energy")
        difference = max(0.0, self.threshold - energy)
        bias, scale = 0.5 * self.k * difference * difference, 1 - self.k * difference
        if not math.isfinite(bias) or not math.isfinite(scale) or scale < -1e-10:
            raise ValueError("GaMD force scaling is nonfinite or nonmonotonic")
        return bias, max(0.0, scale)


def dual_bias(
    energy: float, dihedral: float, total: Boost | None, torsion: Boost | None
) -> dict[str, float]:
    """Dependent dihedral-then-total boost, including chain-rule force weights."""
    if not math.isfinite(energy) or not math.isfinite(dihedral):
        raise ValueError("Nonfinite physical or dihedral energy")
    bd, sd = torsion.evaluate(dihedral) if torsion else (0.0, 1.0)
    bp, sp = total.evaluate(energy + bd) if total else (0.0, 1.0)
    return {
        "boost_dihedral_kj_mol": bd,
        "boost_total_kj_mol": bp,
        "boost_kj_mol": bd + bp,
        "force_scale_other": sp,
        "force_scale_dihedral": sp * sd,
    }


def parameters(integrator: Any, boost_type: str) -> tuple[Boost | None, Boost | None]:
    """Read upstream variables as immutable independent reference parameters."""

    def read(name: str) -> Boost:
        def g(key: str) -> float:
            return float(integrator.getGlobalVariableByName(f"{key}_{name}"))

        spread = g("Vmax") - g("Vmin")
        values = [g(key) for key in ("Vmax", "Vmin", "sigmaV", "Vavg", "k0", "threshold_energy")]
        if (
            not all(math.isfinite(v) for v in values)
            or spread <= 1e-10
            or g("sigmaV") <= 1e-10
            or not 0 < g("k0") <= 1
            or not g("Vmin") <= g("Vavg") <= g("Vmax")
            or not math.isclose(g("threshold_energy"), g("Vmax"), abs_tol=1e-8)
        ):
            raise ValueError("Insufficient calibration statistics")
        return Boost(
            g("threshold_energy"), g("k0") / spread, g("Vmin"), g("Vmax"), g("Vavg"), g("sigmaV")
        )

    return (
        read("Total") if boost_type != "lower-dihedral" else None,
        read("Dihedral") if boost_type != "lower-total" else None,
    )


def parameter_record(pair: tuple[Boost | None, Boost | None]) -> dict[str, Any]:
    """Serialize parameters without relying on mutable integrator variables."""
    return {
        name: asdict(value) if value else None for name, value in zip(("total", "dihedral"), pair)
    }

"""Target-local checks for CUDA and Amber resources outside Python packaging."""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path

PROFILES = {
    "openbpmd": ("protein.ff14SB", "water.tip3p", "gaff2"),
    "automatic": ("protein.ff14SB", "water.tip3p", "gaff2"),
    "gamd": ("protein.ff19SB", "water.opc", "gaff2"),
    "gaff": ("gaff2",),
}


def main() -> int:
    """Check fixed Amber data and command signatures without running a simulation."""
    if sys.argv[1:] == ["cuda"]:
        import openmm

        system = openmm.System()
        system.addParticle(1.0)
        integrator = openmm.VerletIntegrator(0.001)
        platform = openmm.Platform.getPlatformByName("CUDA")
        context = openmm.Context(system, integrator, platform)
        return int(context.getPlatform().getName() != "CUDA")
    if len(sys.argv) != 2 or sys.argv[1] not in PROFILES:
        return 2
    profile = sys.argv[1]
    command = shutil.which("parmchk2")
    if not command or not shutil.which("sqm"):
        return 1
    # AmberTools prints usage and returns 1 for -h in some releases.
    help_text = subprocess.run(
        [command, "-h"],
        check=False,
        capture_output=True,
        stdin=subprocess.DEVNULL,
        timeout=5,
    )
    if (
        help_text.returncode not in (0, 1)
        or b"Usage: parmchk2" not in help_text.stdout + help_text.stderr
    ):
        return 1
    prefix = Path(os.environ.get("AMBERHOME") or Path(command).resolve().parents[1])
    directory = prefix / "dat/leap/cmd"
    paths = [directory / ("leaprc." + name) for name in PROFILES[profile]]
    if profile == "openbpmd":
        paths.append(directory.parent / "parm/frcmod.ions234lm_126_tip3p")
    for path in paths:
        if (
            not path.is_file()
            or not path.stat().st_size
            or not os.access(path, os.R_OK)
        ):
            return 1
    return 0

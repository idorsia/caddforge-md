"""Small target-local checks for Amber resources outside Python packaging."""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path

PROFILES = {
    "automatic": ("protein.ff14SB", "water.tip3p", "gaff2"),
    "gamd": ("protein.ff19SB", "water.opc", "gaff2"),
    "gaff": ("gaff2",),
}


def main() -> int:
    """Check fixed Amber data and command signatures without running a simulation."""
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
    for name in PROFILES[profile]:
        path = directory / ("leaprc." + name)
        if (
            not path.is_file()
            or not path.stat().st_size
            or not os.access(path, os.R_OK)
        ):
            return 1
    return 0

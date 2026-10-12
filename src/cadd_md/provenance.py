"""Installed software and source evidence for versioned scientific artifacts."""

from __future__ import annotations

import hashlib
import json
import shutil
import sys
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Any, Iterable

_PACKAGES = (
    "caddforge-md",
    "caddforge-core",
    "caddforge",
    "openmm",
    "mdtraj",
    "MDAnalysis",
    "parmed",
    "rdkit",
    "openff-toolkit",
    "openmmforcefields",
    "grand",
)


def software_provenance(source_files: Iterable[Path] = ()) -> dict[str, Any]:
    """Use installed metadata; absent version evidence remains explicitly unknown."""
    packages: dict[str, str | None] = {}
    for package in _PACKAGES:
        try:
            packages[package] = version(package)
        except PackageNotFoundError:
            packages[package] = None
    ambertools = None
    for metadata_path in sorted(
        (Path(sys.prefix) / "conda-meta").glob("ambertools-*.json")
    ):
        try:
            metadata = json.loads(metadata_path.read_text())
            ambertools = {
                key: metadata.get(key) for key in ("name", "version", "build")
            }
        except (OSError, ValueError):
            continue
    return {
        "schema_version": 1,
        "python": sys.version.split()[0],
        "packages": packages,
        "ambertools": ambertools,
        "executables": {
            name: shutil.which(name)
            for name in ("pdb4amber", "antechamber", "parmchk2", "tleap")
        },
        "source_sha256": {
            Path(path).name: hashlib.sha256(Path(path).read_bytes()).hexdigest()
            for path in source_files
        },
    }

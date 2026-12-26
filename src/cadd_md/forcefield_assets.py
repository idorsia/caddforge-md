"""Retain custom OpenMM XML assets while leaving bundled force-field names native."""

from __future__ import annotations

import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Protocol

from caddforge.core import Job


def stage_forcefields(names: list[str], destination: Path) -> list[str]:
    """Retain local XML Include closures using the shared dependency copier."""
    from caddforge.core.xml_dependencies import stage_xml_dependencies

    return stage_xml_dependencies(
        names,
        destination,
        allow_external_include=lambda name: (
            not Path(name).is_absolute()
            and ("/" not in name or name.startswith(("amber", "charmm")))
        ),
    )


class ForcefieldConfig(Protocol):
    """Configuration fields needed to retain local force-field assets."""

    forcefields: list[str]


class RepairInputs(ForcefieldConfig, Protocol):
    input_pdb: Path


def retain_assets(config: ForcefieldConfig, job: Job) -> None:
    """Retain local force fields before dispatch; bundled XML names stay native."""
    config.forcefields = stage_forcefields(
        config.forcefields, Path(job.run_directory) / "uploads" / "forcefields"
    )


def input_fingerprint(config: RepairInputs) -> dict[str, str]:
    """Include custom XML dependency contents, not only their list-valued names."""
    from caddforge.core.filesystem import file_sha256

    seen: set[Path] = set()

    def visit(path: Path) -> None:
        path = path.resolve()
        if path in seen:
            return
        seen.add(path)
        if path.suffix.lower() == ".xml":
            for include in ET.parse(path).findall(".//Include"):
                name = include.get("file", "")
                candidate = Path(name)
                candidate = (
                    candidate if candidate.is_absolute() else path.parent / candidate
                )
                if candidate.is_file():
                    visit(candidate)

    visit(config.input_pdb)
    for name in config.forcefields:
        if Path(name).is_file():
            visit(Path(name))
    return {str(path): file_sha256(path) for path in sorted(seen)}


def installed_forcefields(names: object) -> list[str]:
    """Resolve Host XML selections exclusively through installed OpenMM metadata."""
    from importlib.metadata import distribution

    package = distribution("openmm")
    root = Path(package.locate_file("openmm/app/data")).resolve()
    allowed = {
        str(entry)[len("openmm/app/data/"):]
        for entry in package.files or ()
        if str(entry).startswith("openmm/app/data/") and str(entry).endswith(".xml")
    }
    if not isinstance(names, list) or not names:
        raise ValueError("Select bundled OpenMM XML files")
    files = []
    for name in names:
        if not isinstance(name, str) or name not in allowed:
            raise ValueError("Use bundled OpenMM XML names")
        path = (root / name).resolve(strict=True)
        if not path.is_relative_to(root):
            raise ValueError("Invalid OpenMM asset")
        files.append(str(path))
    return files

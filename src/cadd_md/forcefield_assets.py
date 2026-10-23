"""Retain custom OpenMM XML assets while leaving bundled force-field names native."""

from __future__ import annotations

import hashlib
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Protocol

from caddforge.core import Job
from caddforge.core.filesystem import copy_verified


def stage_forcefields(names: list[str], destination: Path) -> list[str]:
    """Stage declared local Includes, rewriting paths but no parameter values."""
    copied: dict[Path, Path] = {}
    visiting: set[Path] = set()

    def stage(source: Path) -> Path:
        source = source.resolve()
        if source in visiting:
            raise ValueError("Cyclic custom force-field XML Includes")
        if source in copied:
            return copied[source]
        visiting.add(source)
        target = (
            destination
            / hashlib.sha256(str(source).encode()).hexdigest()[:16]
            / source.name
        )
        target.parent.mkdir(parents=True, exist_ok=True)
        tree = ET.parse(source)
        changed = False
        for include in tree.findall(".//Include"):
            name = include.get("file")
            if not name:
                raise ValueError("Force-field Include is missing its file")
            candidate = Path(name)
            candidate = (
                candidate if candidate.is_absolute() else source.parent / candidate
            )
            if candidate.is_file():
                include.set("file", str(stage(candidate)))
                changed = True
            elif (
                Path(name).is_absolute()
                or "/" in name
                and not name.startswith(("amber", "charmm"))
            ):
                raise FileNotFoundError(f"Missing force-field Include: {candidate}")
        if changed:
            tree.write(target, encoding="utf-8", xml_declaration=True)
        else:
            copy_verified(source, target)
        copied[source] = target
        visiting.remove(source)
        return target

    return [str(stage(Path(name))) if Path(name).is_file() else name for name in names]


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

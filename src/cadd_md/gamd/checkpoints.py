"""Bounded native checkpoint retention without discarding scientific chunks."""

from __future__ import annotations

import logging
import os
import re
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .preparation import atomic_json

logger = logging.getLogger(__name__)
CHECKPOINTS_TO_KEEP = 3
_REPLICA = re.compile(r"chunk-\d+-(\d+)-[0-9a-f]{8}\.chk")
_PILOT = re.compile(r"pilot-(\d+\.\d+)\.chk")


@dataclass
class PruneReport:
    """Cleanup outcome; failures do not invalidate safely stored science."""

    removed: list[str] = field(default_factory=list)
    pending: list[dict[str, str]] = field(default_factory=list)

    @property
    def complete(self) -> bool:
        return not self.pending


def _retention(record: dict[str, Any]) -> dict[str, Any]:
    """Migrate legacy journals and separate expiring checkpoints from frame hashes."""
    names = []
    if "chunks" in record:
        for chunk in record["chunks"]:
            hashes = chunk["sha256"]
            checkpoints = [name for name in hashes if name.endswith(".chk")]
            name = chunk.get("checkpoint")
            if name is None:
                if len(checkpoints) != 1:
                    raise ValueError(
                        "Committed chunk must identify exactly one checkpoint"
                    )
                name = checkpoints[0]
                chunk["checkpoint"] = name
            if not _REPLICA.fullmatch(name):
                raise ValueError("Invalid GaMD checkpoint filename in commit journal")
            if name in hashes:
                names.append(name)
        retained = names[-CHECKPOINTS_TO_KEEP:]
        for chunk in record["chunks"]:
            for name in list(chunk["sha256"]):
                if name.endswith(".chk") and name not in retained:
                    del chunk["sha256"][name]
    else:
        # Pilot blocks have always been exactly 0.5 ns. Older journals only
        # named the latest checkpoint; reconstruct the preceding block names.
        names = [
            f"pilot-{(index + 1) * 0.5:.1f}.chk"
            for index in range(len(record["blocks"]))
        ]
        retained = names[-CHECKPOINTS_TO_KEEP:]
    if not retained or retained[-1] != record["checkpoint"]:
        raise ValueError("Latest GaMD checkpoint does not match the commit journal")
    return {"keep": CHECKPOINTS_TO_KEEP, "retained": retained}


def commit_checkpoint(
    path: Path,
    record: dict[str, Any],
    files: list[Path],
    publish: Callable[..., None] | None,
) -> None:
    """Commit the retention plan before publication or removal of old files."""
    record["checkpoint_retention"] = _retention(record)
    atomic_json(path, record)
    if publish is not None:
        publish(files=[*files, path])
    else:
        report = prune_checkpoints(path.parent, record)
        if not report.complete:
            logger.warning("Checkpoint cleanup incomplete: %s", report.pending)


def prune_checkpoints(directory: Path, record: dict[str, Any]) -> PruneReport:
    """Prune only superseded GaMD checkpoints after this exact journal is durable.

    Newer checkpoints may be written concurrently. Compare simulation steps
    (pilot duration for NPT), never mtimes, and preserve everything beyond the
    published frontier. This also removes uncommitted orphans from old attempts.
    Deletion failures are logged and retried on subsequent publications.
    """
    retention = record.get("checkpoint_retention")
    report = PruneReport()
    if retention is None:
        return (
            report  # Legacy journals migrate only after successful resume validation.
        )
    retained = set(retention["retained"])
    replica = "chunks" in record
    pattern = _REPLICA if replica else _PILOT
    frontier = record["step"] if replica else record["elapsed_ns"]
    try:
        with os.scandir(directory) as entries:
            paths = [directory / entry.name for entry in entries]
    except OSError as error:
        report.pending.append({"path": str(directory), "error": str(error)})
        return report
    for path in paths:
        match = pattern.fullmatch(path.name)
        if match is None or path.name in retained or float(match[1]) > frontier:
            continue
        try:
            path.unlink(missing_ok=True)
            report.removed.append(str(path))
        except OSError as error:
            report.pending.append({"path": str(path), "error": str(error)})
    return report

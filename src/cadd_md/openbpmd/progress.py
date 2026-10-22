"""Read-only counters for the existing vendored OpenBPMD protocol."""

from __future__ import annotations

import math
import os
import time
from pathlib import Path

from caddforge.core.engine_progress import EngineTelemetry

PATH_ENV = "CADDFORGE_OPENBPMD_TELEMETRY"
INVOCATION_ENV = "CADDFORGE_ENGINE_INVOCATION"
INTERVAL_ENV = "CADDFORGE_ENGINE_PROGRESS_INTERVAL"


class OpenBPMDTelemetry:
    """Observe protocol boundaries and completed metadynamics calls only."""

    def __init__(self) -> None:
        path = os.environ.get(PATH_ENV)
        try:
            interval = float(os.environ.get(INTERVAL_ENV, "5"))
            if not math.isfinite(interval) or interval <= 0:
                raise ValueError("Invalid reporting interval")
        except ValueError:
            path, interval = None, 5
        self.writer = EngineTelemetry(
            Path(path) if path else None, os.environ.get(INVOCATION_ENV, ""), interval
        )
        self.started = 0.0

    def stage(self, phase: str, replica: int | None = None) -> None:
        name = phase if replica is None else f"Replica {replica + 1} · {phase}"
        self.writer.emit(
            force=True,
            kind="stage",
            stage_id=f"{replica}/{phase}",
            stage=name,
            reason="Existing blocking equilibration call has no live counters"
            if phase == "equilibration"
            else "Duration is not measured for this phase",
        )

    def start(self, replica: int, total: int) -> None:
        self.started = time.monotonic()
        self.advance(replica, 0, total, force=True)

    def advance(
        self, replica: int, current: int, total: int, *, force: bool = False
    ) -> None:
        self.writer.emit(
            force=force or current == total,
            kind="sample",
            stage_id=f"{replica}/production",
            stage=f"Replica {replica + 1} · production",
            unit="steps",
            current=current,
            total=total,
            initial=0,
            elapsed_seconds=time.monotonic() - self.started,
            summary="Current replica dynamics only; other replicas and scoring are excluded",
        )

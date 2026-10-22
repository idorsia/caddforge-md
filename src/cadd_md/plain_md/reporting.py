"""Observers for existing OpenMM reporters; never change their schedules."""

from __future__ import annotations

import logging
from typing import Any, Callable

logger = logging.getLogger(__name__)


class Tee:
    """Retain native state-data headers/units while preserving stdout output."""

    def __init__(self, *streams: Any):
        self.streams = streams
        self.error: str | None = None

    def write(self, value: str) -> int:
        # Failure of telemetry must never repeat scientific integration.
        for stream in self.streams:
            try:
                stream.write(value)
            except Exception as exc:
                self.error = str(exc)
                logger.warning("State-data stream unavailable", exc_info=True)
        return len(value)

    def flush(self) -> None:
        for stream in self.streams:
            try:
                stream.flush()
            except Exception as exc:
                self.error = str(exc)
                logger.warning("State-data flush unavailable", exc_info=True)


class ReporterObserver:
    """Delegate each native callback once, then run an isolated observer."""

    def __init__(self, native: Any, callback: Callable):
        self.native, self.callback = native, callback

    def describeNextReport(self, simulation: Any) -> Any:
        return self.native.describeNextReport(simulation)

    def report(self, simulation: Any, state: Any) -> None:
        self.native.report(simulation, state)
        try:
            self.callback(simulation, state)
        except Exception:
            logger.warning(
                "Progress/checkpoint observation failed; simulation continues",
                exc_info=True,
            )

    def __getattr__(self, name: str) -> Any:
        return getattr(self.native, name)

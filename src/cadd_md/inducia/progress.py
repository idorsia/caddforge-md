"""Resilient, structured progress reporting for Inducia orchestration."""

from __future__ import annotations

import json
import threading
import traceback
from datetime import datetime
from pathlib import Path
from typing import Any

from caddforge.core.log_sync import LogSync


class InduciaProgressReporter:
    """Write parent progress locally and synchronize it to persistent storage."""

    def __init__(
        self,
        *,
        source_root: Path,
        run_dir: Path,
        interval_seconds: int,
    ) -> None:
        self.source_root = Path(source_root)
        self.run_dir = Path(run_dir)
        self.interval_seconds = interval_seconds
        self.source_stdout = self.source_root / "stdout.log"
        self.source_stderr = self.source_root / "stderr.log"
        self.source_events = self.source_root / "inducia_progress.jsonl"
        self.destination_stdout = self.run_dir / "stdout.log"
        self.destination_stderr = self.run_dir / "stderr.log"
        self.destination_events = self.run_dir / "results" / "inducia_progress.jsonl"
        self._lock = threading.Lock()
        self._sequence = 0
        self._started = False
        self._closed = False
        self._text_sync = LogSync(
            sources=[self.source_stdout, self.source_stderr],
            destinations=[self.destination_stdout, self.destination_stderr],
            interval_seconds=interval_seconds,
        )
        self._event_sync = LogSync(
            sources=[self.source_events],
            destinations=[self.destination_events],
            interval_seconds=interval_seconds,
            atomic=True,
        )

    def start(self) -> "InduciaProgressReporter":
        """Create local logs and start background synchronization."""
        if self._started:
            return self
        self.source_root.mkdir(parents=True, exist_ok=True)
        for path in (self.source_stdout, self.source_stderr, self.source_events):
            path.touch(exist_ok=True)
        self._text_sync.__enter__()
        self._event_sync.__enter__()
        self._started = True
        return self

    def close(self) -> str:
        """Stop synchronization and return its best-effort completion state."""
        if self._closed:
            return self.sync_status
        if self._started:
            self._event_sync.__exit__(None, None, None)
            self._text_sync.__exit__(None, None, None)
        self._closed = True
        return self.sync_status

    @property
    def sync_status(self) -> str:
        """Return a compact status for parent result metadata."""
        reports = (self._text_sync.report, self._event_sync.report)
        copied = sum(len(report.copied) for report in reports)
        pending = sum(len(report.pending) for report in reports)
        if pending == 0:
            return "complete"
        if copied:
            return "partially_synced"
        return "unavailable_at_shutdown"

    def event(
        self,
        event_type: str,
        message: str,
        *,
        phase: str | None = None,
        level: str = "INFO",
        **details: Any,
    ) -> None:
        """Append one human-readable and one structured event, best effort."""
        try:
            with self._lock:
                self._sequence += 1
                sequence = self._sequence
                timestamp = datetime.now().astimezone().isoformat(timespec="seconds")
                fields = [timestamp, level.upper(), f"event={sequence}"]
                if phase:
                    fields.append(f"phase={phase}")
                human = f"[{' '.join(fields)}] {message}\n"
                with self.source_stdout.open("a", encoding="utf-8") as handle:
                    handle.write(human)
                payload = {
                    "schema_version": 1,
                    "sequence": sequence,
                    "timestamp": timestamp,
                    "level": level.upper(),
                    "event": event_type,
                    "phase": phase,
                    "message": message,
                    **details,
                }
                with self.source_events.open("a", encoding="utf-8") as handle:
                    handle.write(json.dumps(payload, default=str, sort_keys=True) + "\n")
        except Exception:
            # Observability must never alter the scientific control flow.
            return

    def exception(
        self,
        event_type: str,
        message: str,
        *,
        phase: str | None = None,
        error: BaseException | None = None,
        **details: Any,
    ) -> None:
        """Record a concise failure event and a diagnostic traceback."""
        if error is not None:
            details.setdefault("error", str(error))
        self.event(
            event_type,
            message,
            phase=phase,
            level="ERROR",
            **details,
        )
        try:
            with self._lock, self.source_stderr.open("a", encoding="utf-8") as handle:
                timestamp = datetime.now().astimezone().isoformat(timespec="seconds")
                handle.write(f"[{timestamp}] {message}\n")
                if error is not None:
                    rendered = "".join(
                        traceback.format_exception(type(error), error, error.__traceback__)
                    )
                    handle.write(rendered)
                handle.write("\n")
        except Exception:
            return


def read_progress_snapshot(path: Path) -> dict[str, Any] | None:
    """Read one synchronized child snapshot, tolerating transient share errors."""
    try:
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError, TypeError):
        return None
    return payload if isinstance(payload, dict) else None


__all__ = ["InduciaProgressReporter", "read_progress_snapshot"]

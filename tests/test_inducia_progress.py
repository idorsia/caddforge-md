"""Tests for resilient Inducia parent progress reporting."""

from __future__ import annotations

import json
from pathlib import Path

from cadd_md.inducia.progress import InduciaProgressReporter, read_progress_snapshot


def test_reporter_publishes_human_and_structured_progress(tmp_path: Path) -> None:
    reporter = InduciaProgressReporter(
        source_root=tmp_path / "scratch",
        run_dir=tmp_path / "run",
        interval_seconds=30,
    ).start()

    reporter.event(
        "phase_started",
        "Starting test phase.",
        phase="test",
        total=2,
    )
    reporter.event(
        "phase_completed",
        "Finished test phase.",
        phase="test",
        completed=2,
    )
    status = reporter.close()

    assert status == "complete"
    stdout = reporter.destination_stdout.read_text(encoding="utf-8")
    assert "event=1 phase=test" in stdout
    assert "Starting test phase." in stdout
    assert "event=2 phase=test" in stdout
    records = [
        json.loads(line)
        for line in reporter.destination_events.read_text(encoding="utf-8").splitlines()
    ]
    assert [record["sequence"] for record in records] == [1, 2]
    assert [record["event"] for record in records] == [
        "phase_started",
        "phase_completed",
    ]
    assert records[0]["total"] == 2


def test_reporter_does_not_fail_when_destination_is_unavailable(tmp_path: Path) -> None:
    unavailable_run_dir = tmp_path / "network-share"
    unavailable_run_dir.write_text("not a directory", encoding="utf-8")
    reporter = InduciaProgressReporter(
        source_root=tmp_path / "scratch",
        run_dir=unavailable_run_dir,
        interval_seconds=30,
    ).start()

    reporter.event("heartbeat", "Scientific work is still running.")

    assert reporter.close() == "unavailable_at_shutdown"
    assert "Scientific work is still running." in reporter.source_stdout.read_text(
        encoding="utf-8"
    )


def test_progress_snapshot_reader_tolerates_missing_and_malformed_files(
    tmp_path: Path,
) -> None:
    path = tmp_path / "progress.json"
    assert read_progress_snapshot(path) is None
    path.write_text("not-json", encoding="utf-8")
    assert read_progress_snapshot(path) is None
    path.write_text('{"stage": "running"}', encoding="utf-8")
    assert read_progress_snapshot(path) == {"stage": "running"}

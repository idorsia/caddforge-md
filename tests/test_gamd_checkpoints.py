"""Checkpoint expiration preserves scientific data and the durable resume frontier."""

import hashlib
import json
from pathlib import Path

from cadd_md.gamd.checkpoints import commit_checkpoint, prune_checkpoints


def test_cleanup_reports_directory_access_errors(tmp_path, monkeypatch):
    import os

    def denied(path):
        raise PermissionError("cannot list checkpoint directory")

    monkeypatch.setattr(os, "scandir", denied)
    report = prune_checkpoints(tmp_path, {
        "checkpoint_retention": {"retained": ["pilot-1.5.chk"]},
        "elapsed_ns": 1.5,
    })
    assert not report.complete
    assert report.pending[0]["path"] == str(tmp_path)
    assert "cannot list" in report.pending[0]["error"]


def test_legacy_commit_retention_preserves_frames_and_ignores_future_checkpoints(
    tmp_path,
):
    chunks = []
    for step in range(1, 8):
        stem = f"chunk-{step - 1}-{step}-12345678"
        files = [tmp_path / (stem + suffix) for suffix in (".chk", ".npy", ".csv")]
        for path in files:
            path.write_text(f"immutable {path.name}")
        chunks.append(
            {
                "start": step - 1,
                "end": step,
                "positions": files[1].name,
                "bias": files[2].name,
                "sha256": {
                    p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in files
                },
            }
        )
    orphan = tmp_path / "chunk-1-2-abcdefab.chk"
    orphan.write_text("previous interrupted attempt")
    future = tmp_path / "chunk-7-8-12345678.chk"
    future.write_text("producer still writing this checkpoint")
    unrelated = tmp_path / "unrelated.chk"
    unrelated.write_text("not owned by GaMD")
    record = {
        "schema_version": 1,
        "chunks": chunks,
        "step": 7,
        "checkpoint": files[0].name,
    }
    commit_checkpoint(tmp_path / "committed.json", record, files, None)
    assert not orphan.exists()
    assert future.exists() and unrelated.exists()
    assert len(list(tmp_path.glob("*.chk"))) == 5  # Three committed, future, unrelated.
    persisted = json.loads((tmp_path / "committed.json").read_text())
    for chunk in persisted["chunks"]:
        assert (tmp_path / chunk["positions"]).exists()
        assert (tmp_path / chunk["bias"]).exists()
        for name, digest in chunk["sha256"].items():
            assert hashlib.sha256((tmp_path / name).read_bytes()).hexdigest() == digest
    assert sum(n.endswith(".chk") for c in chunks for n in c["sha256"]) == 3


def test_checkpoint_cleanup_failure_is_retried_without_losing_current_checkpoint(
    tmp_path, monkeypatch
):
    names = [f"pilot-{index * 0.5:.1f}.chk" for index in range(1, 6)]
    for name in names:
        (tmp_path / name).write_text("native checkpoint")
    original = Path.unlink
    denied = True

    def unlink(path, *args, **kwargs):
        if path.name == names[0] and denied:
            raise PermissionError("temporarily unable to delete")
        return original(path, *args, **kwargs)

    monkeypatch.setattr(Path, "unlink", unlink)
    record = {
        "blocks": [{}] * 5,
        "elapsed_ns": 2.5,
        "checkpoint": names[-1],
        "step": 100,
    }
    commit_checkpoint(tmp_path / "pilot_progress.json", record, [], None)
    assert (tmp_path / names[0]).exists()
    assert (tmp_path / names[-1]).exists()
    denied = False
    prune_checkpoints(tmp_path, record)
    assert {p.name for p in tmp_path.glob("*.chk")} == set(names[-3:])

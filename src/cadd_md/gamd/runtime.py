"""Scratch-local execution with the shared resilient synchronization helpers."""

from __future__ import annotations

import csv
import json
import logging
import os
import shutil
import threading
import time
from collections.abc import Callable, Iterator
from contextlib import ExitStack, redirect_stderr, redirect_stdout
from pathlib import Path
from typing import Any, TypeVar
from uuid import uuid4

from caddforge.core.artifact_sync import (
    ArtifactCopy,
    ArtifactSyncQueue,
    ArtifactSyncReport,
)
from caddforge.core.filesystem import copy_verified
from caddforge.core.log_sync import LogSync
from caddforge.core.runtime_context import RuntimeContext

from .checkpoints import CHECKPOINTS_TO_KEEP, prune_checkpoints
from .config import GaMDConfig
from .preparation import atomic_json

T = TypeVar("T")


class RuntimeFiles:
    """Keep simulation I/O local; publish closed artifacts without blocking MD."""

    journals = frozenset(
        {
            "committed.json",
            "pilot_progress.json",
            "simulation.json",
            "preparation_summary.json",
        }
    )

    def __init__(
        self, config: GaMDConfig, context: RuntimeContext, job_id: str
    ) -> None:
        self.config, self.context = config, context
        self.output = context.results_dir / "gamd"
        self.work = (
            context.scratch_subdir(f"gamd_{job_id}")
            if context.allocated_runtime
            else self.output
        )
        self.remote = self.work != self.output
        self._cleanup_lock = threading.RLock()
        self._cleanup_records: dict[Path, dict[str, Any]] = {}
        self._cleanup_pending: list[dict[str, str]] = []
        self._cleanup_errors: tuple[tuple[str, str], ...] = ()
        self.queue = ArtifactSyncQueue(
            interval_seconds=config.result_sync_interval_seconds,
            on_published=self._checkpoint_published,
            on_maintenance=self._maintain_checkpoints,
        )
        self._seen: dict[Path, tuple[int, int]] = {}
        self._data_targets: set[Path] = set()
        self._journal_targets: set[Path] = set()
        self._staged: dict[Path, Path] = {}
        self._public_aliases: dict[Path, Path] = {}
        self._stack = ExitStack()
        self._report: ArtifactSyncReport | None = None
        self.coordinate_retirement: list[dict[str, Any]] = []
        self.guard = context.scratch_dir / ".caddforge-retain"
        self.text_sync: LogSync
        self.progress_sync: LogSync

    def __enter__(self) -> RuntimeFiles:  # noqa: PYI034 - Python 3.10 without typing_extensions
        self.work.mkdir(parents=True, exist_ok=True)
        # Preserve scratch on every abnormal exit, including failures while
        # writing shared metadata. Clear only after verified final persistence.
        if self.remote:
            self.context.retain_scratch(
                "GaMD artifacts or framework metadata are not fully persisted"
            )
        logs = self.work if self.remote else self.context.run_dir
        stdout, stderr = logs / "stdout.log", logs / "stderr.log"
        stdout.touch(exist_ok=True)
        stderr.touch(exist_ok=True)
        self._stack.enter_context(
            redirect_stdout(self._stack.enter_context(stdout.open("a", buffering=1)))
        )
        self._stack.enter_context(
            redirect_stderr(self._stack.enter_context(stderr.open("a", buffering=1)))
        )
        self.text_sync = LogSync(
            sources=[stdout, stderr],
            destinations=[self.context.stdout_path, self.context.stderr_path],
            interval_seconds=self.config.log_sync_interval_seconds,
        )
        self.progress_sync = LogSync(
            sources=[
                self.work / "simulation/progress.json",
                self.work / "preparation/preparation_summary.json",
            ],
            destinations=[
                self.output / "progress.json",
                self.output / "preparation_progress.json",
            ],
            interval_seconds=self.config.log_sync_interval_seconds,
            atomic=True,
        )
        self._stack.enter_context(self.text_sync)
        self._stack.enter_context(self.progress_sync)
        logging.getLogger(__name__).info("GaMD runtime work directory: %s", self.work)
        return self

    def __exit__(self, *args: object) -> None:
        try:
            self._report = self.queue.finalize()
            # Producers have finished their final scan. Replacement files and
            # both authorities must be verified on the share before retirement.
            if self._report.complete:
                from caddforge.core.artifact_retirement import retirement_roots, retire_artifacts

                self.coordinate_retirement = []
                try:
                    roots = retirement_roots(self.context.run_dir)
                except OSError as error:
                    roots = []
                    self.coordinate_retirement.append({"state": "pending", "errors": [str(error)]})
                    logging.getLogger(__name__).warning("Optional coordinate cleanup discovery deferred: %s", error)
                for root in roots:
                    try:
                        report = retire_artifacts(root)
                        self.coordinate_retirement.append(report)
                        if report.get("errors"):
                            logging.getLogger(__name__).warning("Optional coordinate cleanup deferred: %s", report["errors"])
                        if self.remote and report.get("authorized"):
                            retire_artifacts(self.work / root.relative_to(self.output))
                    except (OSError, ValueError, RuntimeError) as error:
                        self.coordinate_retirement.append({"state": "pending", "errors": [str(error)]})
                        logging.getLogger(__name__).warning("Optional coordinate cleanup deferred: %s", error)
        finally:
            self._stack.close()

    def retry_read(self, operation: Callable[[], T]) -> T:
        """Bounded startup/stage-in retry; unavailable inputs cannot be simulated."""
        for attempt in range(self.config.input_retry_attempts):
            try:
                return operation()
            except OSError:
                if attempt + 1 == self.config.input_retry_attempts:
                    raise
                time.sleep(
                    min(self.config.input_retry_delay_seconds * 2**attempt, 30.0)
                )
        raise AssertionError("unreachable")

    def stage_file(self, source: Path) -> Path:
        """Copy an input once; future calculations need no reads from its share."""
        source = Path(source)
        if not self.remote:
            return source
        if source not in self._staged:
            target = self.work / ".inputs" / uuid4().hex / source.name
            target.parent.mkdir(parents=True, exist_ok=True)
            self.retry_read(lambda: copy_verified(source, target))
            self._staged[source] = target
        return self._staged[source]

    def stage_config(self, *, scientific_inputs: bool = True) -> GaMDConfig:
        """Stage scientific path inputs while preserving persisted configuration."""
        from caddforge.config import BaseConfig

        config = self.config.model_copy(deep=True)
        for name in type(config).model_fields:
            value = getattr(config, name)
            if scientific_inputs and (
                name not in BaseConfig.model_fields
                and name != "source_result_path"
                and isinstance(value, Path)
            ):
                setattr(config, name, self.stage_file(value))
        config.analysis.external_tables = [
            self.stage_file(p) for p in config.analysis.external_tables
        ]
        for cv in config.analysis.cvs:
            if cv.reference_path is not None:
                cv.reference_path = self.stage_file(cv.reference_path)
        return config

    def stage_analysis(self, source: Path) -> Path:
        """Stage the declared coordinate source, exact bias and topology for reanalysis."""
        if not self.remote:
            return source
        source = Path(source)
        staged = self.stage_file(source)
        if source.suffix == ".csv":
            with staged.open() as handle:
                rows = list(csv.DictReader(handle))
            if not rows:
                raise ValueError("Analysis input manifest is empty")
            for row in rows:
                row["simulation_record"] = str(
                    self.stage_analysis(Path(row["simulation_record"]))
                )
            target = staged.with_name("analysis-input.csv")
            with target.open("w", newline="") as handle:
                writer = csv.DictWriter(handle, list(rows[0]))
                writer.writeheader()
                writer.writerows(rows)
            return target
        payload = json.loads(staged.read_text())
        if "paths" in payload:
            paths = payload["paths"]
            return self.stage_analysis(
                Path(paths.get("replicas_manifest") or paths["simulation_record"])
            )
        filenames = {payload["topology"]}
        if "bonded_topology" in payload:
            from .connectivity import COMPANION

            if payload["bonded_topology"] != COMPANION:
                raise ValueError("Unexpected bonded topology filename")
            filenames.add(COMPANION)
        if payload.get("schema_version") == 2:
            filenames.update((payload["trajectory"], payload["bias"]))
        for chunk in payload["chunks"]:
            if "positions" in chunk:
                filenames.update((chunk["positions"], chunk["bias"]))
        for filename in filenames:
            self.retry_read(
                lambda name=filename: copy_verified(
                    source.parent / name, staged.parent / name
                )
            )
            self._public_aliases[staged.parent / filename] = source.parent / filename
        return staged

    def public_value(self, value: Any) -> Any:
        """Translate runtime paths in results/reports back to persistent inputs/outputs."""
        if isinstance(value, dict):
            return {
                self.public_value(k): self.public_value(v) for k, v in value.items()
            }
        if isinstance(value, list):
            return [self.public_value(v) for v in value]
        if isinstance(value, (Path, str)):
            aliases = {str(v): str(k) for k, v in self._staged.items()}
            aliases.update({str(k): str(v) for k, v in self._public_aliases.items()})
            original = aliases.get(str(value))
            if original is not None:
                return Path(original) if isinstance(value, Path) else original
            text = str(value)
            prefix = str(self.work) + "/"
            if text.startswith(prefix) and "/.inputs/" not in text:
                result = str(self.output) + "/" + text[len(prefix) :]
                return Path(result) if isinstance(value, Path) else result
        return value

    def _output_files(self) -> Iterator[Path]:
        """Prune private runtime directories before walking scientific outputs."""
        def fail(error: OSError) -> None:
            raise error

        for directory, children, filenames in os.walk(self.work, onerror=fail):
            # The sync worker owns and concurrently removes snapshot directories.
            # Filtering after rglob() yields entries is too late on Python 3.10.
            children[:] = [name for name in children if not name.startswith(".")]
            for name in filenames:
                if not name.startswith("."):
                    yield Path(directory) / name

    def publish(self, *, final: bool = False, files: list[Path] | None = None) -> None:
        """Queue immutable files then versioned manifest snapshots, using only local I/O."""
        if not self.remote:
            for name in ("committed.json", "pilot_progress.json"):
                path = self.work / "simulation" / name
                if path.exists():
                    with self._cleanup_lock:
                        self._cleanup_records[path.relative_to(self.work)] = json.loads(
                            path.read_text()
                        )
            self._maintain_checkpoints()
            self.queue.start()
            return
        files = [
            p
            for p in (self._output_files() if files is None or final else files)
            if p.is_file()
            and not any(part.startswith(".") for part in p.relative_to(self.work).parts)
            and not (
                p.parent == self.work
                and p.name in {"stdout.log", "stderr.log", "recovery.json"}
            )
            and p.name != "progress.json"
            and (
                final
                or p.name
                not in {
                    "trajectory.dcd",
                    "trajectory.xtc",
                    "bias.csv",
                    "simulation.json",
                    "production_system.xml",
                }
            )
            and not p.name.endswith(".pending")
        ]
        priority = {
            "preparation_summary.json": 1,
            "committed.json": 2,
            "pilot_progress.json": 2,
            "simulation.json": 3,
            "artifact_retirement.json": 4,
        }
        files.sort(key=lambda p: priority.get(p.name, 0))
        preparation = self.work / "preparation/preparation_summary.json"
        commit = self.work / "simulation/committed.json"
        dependencies: set[Path] = set(self._data_targets)
        for path in files:
            target = self.output / path.relative_to(self.work)
            try:
                stat = path.stat()
            except FileNotFoundError:
                if path.suffix == ".chk":
                    continue  # Verified publication may have pruned it during the scan.
                raise
            signature = (stat.st_size, stat.st_mtime_ns)
            if self._seen.get(path) != signature:
                immutable = path.suffix in {
                    ".npy",
                    ".chk",
                    ".dcd",
                    ".xtc",
                } or path.name.startswith("chunk-")
                required = list(dependencies) if path.name in self.journals else []
                if (
                    path.name
                    in {"committed.json", "pilot_progress.json", "simulation.json"}
                    and (self.output / preparation.relative_to(self.work))
                    in self._seen_targets()
                ):
                    required.append(self.output / preparation.relative_to(self.work))
                if (
                    path.name == "simulation.json"
                    and (self.output / commit.relative_to(self.work))
                    in self._seen_targets()
                ):
                    required.append(self.output / commit.relative_to(self.work))
                if immutable:
                    self.queue.enqueue_files([(path, target)], depends_on=required)
                else:
                    self.queue.enqueue_snapshot(
                        path,
                        target,
                        snapshot_directory=self.work / ".snapshots",
                        depends_on=required,
                        preserve_pending=path.name
                        in {"committed.json", "pilot_progress.json"},
                    )
                self._seen[path] = signature
                if path.name in self.journals:
                    self._journal_targets.add(target)
            if path.name not in self.journals:
                dependencies.add(target)
                self._data_targets.add(target)

    def _checkpoint_published(self, copy: ArtifactCopy) -> None:
        """Prune against the immutable, verified journal in the sync worker only."""
        if copy.destination.name not in {"committed.json", "pilot_progress.json"}:
            return
        with self._cleanup_lock:
            self._cleanup_records[copy.destination.relative_to(self.output)] = (
                json.loads(copy.source.read_text())
            )
        self._maintain_checkpoints()

    def _maintain_checkpoints(self) -> bool:
        """Retry retention against verified journals, even when the engine is quiet."""
        with self._cleanup_lock:
            pending = []
            for relative, record in self._cleanup_records.items():
                roots = (self.work, self.output) if self.remote else (self.work,)
                for root in roots:
                    directory = (root / relative).parent
                    try:
                        report = prune_checkpoints(directory, record)
                        pending.extend(report.pending)
                    except (OSError, ValueError, KeyError, TypeError) as error:
                        pending.append({"path": str(directory), "error": str(error)})
            errors = tuple(sorted((item["path"], item["error"]) for item in pending))
            if errors != self._cleanup_errors:
                log = logging.getLogger(__name__)
                if errors:
                    log.warning(
                        "Checkpoint cleanup incomplete; will retry: %s", pending
                    )
                elif self._cleanup_errors:
                    log.info("Checkpoint cleanup recovered; retention is complete")
            self._cleanup_errors, self._cleanup_pending = errors, pending
            return not pending

    def retention_report(self) -> dict[str, Any]:
        """Keep optional cleanup separate from scientific artifact persistence."""
        with self._cleanup_lock:
            return {
                "keep": CHECKPOINTS_TO_KEEP,
                "complete": not self._cleanup_pending,
                "pending": list(self._cleanup_pending),
                "verified": [
                    {
                        "journal": str(relative),
                        "step": record.get("step"),
                        "elapsed_ns": record.get("elapsed_ns"),
                        "retained": record.get("checkpoint_retention", {}).get(
                            "retained", []
                        ),
                    }
                    for relative, record in self._cleanup_records.items()
                ],
            }

    def _seen_targets(self) -> set[Path]:
        """Return the registered journal destinations without accessing the share."""
        return self._journal_targets

    def remap_reports(self) -> None:
        """Keep exported analysis table paths valid after scratch is removed."""
        for path in self._output_files():
            if path.match("analysis*.json") or path.name == "simulation-manifest.json":
                atomic_json(path, self.public_value(json.loads(path.read_text())))

    def sync_report(self) -> dict[str, Any]:
        """Describe unresolved publication without hiding its recoverable sources."""
        report = self._report or self.queue.report
        return {
            "complete": report.complete,
            "pending": [
                {
                    "source": str(p.source),
                    "destination": str(p.destination),
                    "error": p.error,
                    "depends_on": [str(d) for d in p.depends_on],
                }
                for p in report.pending
            ],
            "logs_complete": self.text_sync.report.complete,
            "progress_complete": self.progress_sync.report.complete,
            "checkpoint_retention": self.retention_report(),
            "coordinate_retirement": self.coordinate_retirement,
        }

    def release(self) -> None:
        """Allow backend cleanup only after final persistence is confirmed."""
        if self.remote:
            self.context.request_scratch_cleanup()
            shutil.rmtree(self.work / ".snapshots", ignore_errors=True)

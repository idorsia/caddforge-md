"""Property-based tests for the grand workflow's success-path copy-back.

Task 10.7 — Property 14: Copy-back reproduces every produced file.
Validates: Requirements 7.3, 7.5.

These tests exercise the *real* copy-back code path in ``GrandWorkflow.run``
end-to-end with the two heavy compute stages mocked (approach A from the task
brief). The GCMC and selection stages are monkeypatched at the
``cadd_md.grand.workflow`` module namespace so that no trajectory engine,
force-field library, mdtraj, or rdkit runtime is required; the mocked GCMC stage
populates a Hypothesis-generated nested file tree under the scratch output
directory, and both stages return valid stage-result dataclasses.

An allocated (scratch) runtime is driven exactly the way the
``cluster-representative`` slurm test drives it: the workflow's
``_resolve_work_root`` is monkeypatched to a scratch directory distinct from the
job directory, so the success-path copy-back and its completeness check actually
run (Requirements 7.3, 7.5).

Two properties are asserted:

* **Property 14 (success):** after a successful run, the set of files under the
  scratch output directory and the set of files under the job-directory output
  directory are equal as relative paths (a bijection), and their contents match.
* **Property 14 (failure):** if a produced file is dropped during copy-back, the
  workflow produces a FAILED Result recording the copy-back failure reason and
  naming the missing file.
"""

from __future__ import annotations

from pathlib import Path
from uuid import uuid4

from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from caddforge.core.job import JobStatus

from cadd_md.grand.gcmc_stage import GcmcStageResult
from cadd_md.grand.selection_stage import SelectionStageResult
from cadd_md.grand.workflow import GrandConfig, GrandWorkflow
from cadd_md.trajectory_common import TrajectoryWorkflowMixin


# --------------------------------------------------------------------------- #
# File-tree generation
# --------------------------------------------------------------------------- #

# Path segments use a lowercase-alnum alphabet only. This keeps generated names
# disjoint from the required stage-output filenames (which contain '.' and '_'),
# so generated files never collide with the named stage outputs.
_SEGMENT = st.text(alphabet="abcdefghijklmnopqrstuvwxyz0123456789", min_size=1, max_size=6)
# A relative path is a non-empty sequence of segments (last segment is the file).
_RELPATH = st.lists(_SEGMENT, min_size=1, max_size=4)
# A tree is a (possibly empty) collection of relative paths.
_TREE = st.lists(_RELPATH, min_size=0, max_size=8)


def _normalize_tree(raw_tree: list[list[str]]) -> list[tuple[str, ...]]:
    """Return a conflict-free list of relative path tuples.

    De-duplicates the generated paths and removes any path that is a proper
    prefix of another kept path, since such a path would need to be both a file
    and a directory (an impossible on-disk tree).
    """
    unique = {tuple(path) for path in raw_tree}
    kept: list[tuple[str, ...]] = []
    for path in sorted(unique):
        is_prefix_of_another = any(
            other != path and other[: len(path)] == path for other in unique
        )
        if not is_prefix_of_another:
            kept.append(path)
    return kept


def _relative_files(root: Path) -> dict[Path, str]:
    """Map every file under ``root`` to its relative path and text content."""
    return {
        path.relative_to(root): path.read_text(encoding="utf-8")
        for path in root.rglob("*")
        if path.is_file()
    }


# --------------------------------------------------------------------------- #
# Workflow construction with mocked stages driven under an allocated runtime
# --------------------------------------------------------------------------- #


def _build_workflow(tmp_path: Path, monkeypatch, tree: list[tuple[str, ...]]):
    """Construct a GrandWorkflow whose stages populate ``tree`` in scratch.

    Returns the prepared job, the workflow, the job-directory output directory,
    and the expected ``{relative_path: content}`` mapping of every file the mocked
    stages produce under the scratch output directory. The scratch work root is
    removed by the workflow's ``finally`` cleanup, so the expected mapping (rather
    than a post-run scan of scratch) is the ground truth for the bijection.
    """
    workspace = tmp_path / uuid4().hex
    workspace.mkdir(parents=True, exist_ok=True)
    complex_pdb = workspace / "complex.pdb"
    complex_pdb.write_text("ATOM\n", encoding="utf-8")
    ligand_sdf = workspace / "ligand.sdf"
    ligand_sdf.write_text("placeholder\n$$$$\n", encoding="utf-8")

    run_dir = workspace / "runs" / "grand"
    scratch = workspace / "scratch"

    cfg = GrandConfig(
        complex_pdb_path=complex_pdb,
        ligand_template_sdf=ligand_sdf,
        ligand_resname="LIG",
        run_directory=run_dir,
        registry_path=workspace / "registry.sqlite",
        backend="slurm",
    )
    wf = GrandWorkflow(cfg)

    # Ground-truth mapping of every file the mocked stages produce under the
    # scratch output directory (relative path -> content). Populated as the
    # stages write, so the assertion does not depend on scratch surviving cleanup.
    expected: dict[Path, str] = {}

    def _record(base_dir: Path, path: Path, text: str) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
        expected[path.relative_to(base_dir)] = text

    # Drive an allocated (scratch) runtime exactly like the cluster-representative
    # slurm test: point the work root at a scratch dir distinct from the job dir
    # so the success-path copy-back and completeness check actually execute.
    monkeypatch.setattr(wf, "_resolve_work_root", lambda _run_dir: scratch)

    def fake_gcmc(config: GrandConfig, output_dir: Path, stdout_path: Path) -> GcmcStageResult:
        # ``output_dir`` here is the scratch output directory (output_work_dir).
        output_dir.mkdir(parents=True, exist_ok=True)
        for index, segments in enumerate(tree):
            _record(output_dir, output_dir.joinpath(*segments), f"generated-file-{index}\n")
        # Guarantee the concrete stage-output files the success tail relocates.
        trajectory = output_dir / config.trajectory_filename
        ghost = output_dir / config.ghost_water_filename
        checkpoint = output_dir / config.checkpoint_filename
        hydrated = output_dir / config.hydrated_complex_filename
        topology = output_dir / "gcmc_topology.pdb"
        summary = output_dir / config.gcmc_summary_filename
        for path, text in (
            (trajectory, "CORD-trajectory\n"),
            (ghost, "0\n1\n"),
            (checkpoint, "checkpoint\n"),
            (hydrated, "ATOM\n"),
            (topology, "ATOM\n"),
            (summary, "{}\n"),
        ):
            _record(output_dir, path, text)
        return GcmcStageResult(
            trajectory_path=trajectory,
            ghost_water_path=ghost,
            checkpoint_path=checkpoint,
            hydrated_complex_path=hydrated,
            topology_path=topology,
            summary_path=summary,
            n_frames=2,
            sampling_succeeded=True,
            postprocessing_error=None,
        )

    def fake_selection(
        config: GrandConfig,
        *,
        topology_path: Path,
        trajectory_path: Path,
        ghost_water_path: Path,
        output_dir: Path,
    ) -> SelectionStageResult:
        output_dir.mkdir(parents=True, exist_ok=True)
        representative_complex = output_dir / config.representative_complex_filename
        representative_protein = output_dir / config.representative_protein_filename
        representative_ligand = output_dir / config.representative_ligand_filename
        summary = output_dir / config.selection_summary_filename
        for path, text in (
            (representative_complex, "ATOM\n"),
            (representative_protein, "ATOM\n"),
            (representative_ligand, "ligand\n$$$$\n"),
            (summary, "{}\n"),
        ):
            _record(output_dir, path, text)
        return SelectionStageResult(
            representative_complex=representative_complex,
            representative_protein=representative_protein,
            representative_ligand=representative_ligand,
            summary_path=summary,
            representative_frame_index=1,
            selection_succeeded=True,
            ligand_export_error=None,
        )

    monkeypatch.setattr("cadd_md.grand.workflow.run_gcmc_stage", fake_gcmc)
    monkeypatch.setattr("cadd_md.grand.workflow.run_selection_stage", fake_selection)

    job = wf.prepare_job()
    output_dir = run_dir / "results" / cfg.output_dir_name
    return job, wf, output_dir, expected


# --------------------------------------------------------------------------- #
# Property 14 (success): copy-back reproduces every produced file
# --------------------------------------------------------------------------- #


@settings(max_examples=100, deadline=None, suppress_health_check=[HealthCheck.function_scoped_fixture])
@given(raw_tree=_TREE)
def test_property14_copyback_reproduces_every_file(tmp_path, monkeypatch, raw_tree) -> None:
    """A successful run reproduces every produced file at its relative path.

    Validates: Requirements 7.3, 7.5.
    """
    tree = _normalize_tree(raw_tree)
    job, wf, output_dir, expected = _build_workflow(tmp_path, monkeypatch, tree)

    result = wf.run(job)

    assert result.status == JobStatus.COMPLETED

    copied = _relative_files(output_dir)

    # Relative-path bijection: exactly the same set of files, in both directions.
    assert set(copied) == set(expected)
    # And every file's content is reproduced faithfully.
    assert copied == expected
    # There is always at least the named stage output set, so the tree is non-empty.
    assert expected


# --------------------------------------------------------------------------- #
# Property 14 (failure): a dropped file yields a FAILED Result
# --------------------------------------------------------------------------- #


@settings(max_examples=100, deadline=None, suppress_health_check=[HealthCheck.function_scoped_fixture])
@given(raw_tree=_TREE)
def test_property14_missing_file_yields_failed_result(tmp_path, monkeypatch, raw_tree) -> None:
    """Dropping one produced file during copy-back yields a FAILED Result.

    Validates: Requirements 7.3, 7.5.
    """
    tree = _normalize_tree(raw_tree)
    job, wf, output_dir, expected = _build_workflow(tmp_path, monkeypatch, tree)

    # Wrap the real copy-back helper so it copies the whole tree and then drops a
    # single produced file, simulating an incomplete copy-back.
    def dropping_copytree(source_dir: Path, target_dir: Path) -> None:
        TrajectoryWorkflowMixin._copytree_with_metadata_fallback(wf, source_dir, target_dir)
        copied_files = sorted(
            path for path in target_dir.rglob("*") if path.is_file()
        )
        assert copied_files, "expected at least one produced file to drop"
        dropped = copied_files[0]
        dropped_rel = dropped.relative_to(target_dir)
        dropped.unlink()
        # Record the dropped relative path for the assertion below.
        monkeypatch.setattr(wf, "_dropped_rel", dropped_rel, raising=False)

    monkeypatch.setattr(wf, "_copytree_with_metadata_fallback", dropping_copytree)

    result = wf.run(job)

    assert result.status == JobStatus.FAILED
    error_text = str(result.metrics.get("error", ""))
    assert "copy-back" in error_text.lower()
    dropped_rel = getattr(wf, "_dropped_rel")
    assert str(dropped_rel) in error_text
    assert str(dropped_rel) in result.extra.get("missing_files", [])
    assert (result.paths["retained_work_output"] / dropped_rel).is_file()

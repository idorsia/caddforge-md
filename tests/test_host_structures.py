"""Reopen installed worker results independently through the frozen Host client."""

import base64
import csv
import hashlib
import io
import json
import os
import sys
import time

import numpy as np
import pytest

pytest.importorskip("caddforge.host.conformance")
from caddforge.host.conformance import Client, check_descriptor, check_review
from test_fix_structure_workflow import (
    _terminal_input,
    _assert_repair_contract,
    _pdb_atom,
)


@pytest.fixture
def client(tmp_path):
    return Client(
        sys.executable,
        dict(
            os.environ,
            CADDFORGE_HOST_ROOT=str(tmp_path / "host"),
            OPENMM_CPU_THREADS="1",
        ),
    )


def upload(client, path):
    data = path.read_bytes()
    return [
        client.call(
            "upload",
            suffix=path.suffix,
            data=base64.b64encode(data).decode(),
            sha256=hashlib.sha256(data).hexdigest(),
        )["handle"]
    ]


def execute(client, tool, inputs, settings):
    review = check_review(client, tool, inputs, settings)
    job = client.call(
        "submit",
        review=review["review"],
        fingerprint=review["fingerprint"],
        key="structure",
    )["job"]
    for _ in range(60):
        status = client.call("status", job=job)["status"]
        if status in {"COMPLETED", "FAILED"}:
            break
        time.sleep(0.25)
    reply = client.call("results", job=job)
    assert status == "COMPLETED", reply["rows"]
    assert reply["snapshot"] == review["snapshot"]
    files = {}
    for row in reply["rows"]:
        if row["kind"] == "artifact":
            asset = row["asset"]
            data = base64.b64decode(
                client.call("download", handle=asset["handle"])["data"]
            )
            assert hashlib.sha256(data).hexdigest() == asset["sha256"]
            files[row["name"]] = data
    return files


def test_repair(client, tmp_path):
    tool = check_descriptor(client, "md/fix-structure")
    source = _terminal_input(tmp_path, hxt=True)
    inputs = {"structure": upload(client, source)}
    assert "error" in client.request(
        "review",
        tool=tool["id"],
        descriptor=tool["descriptor_fingerprint"],
        inputs=inputs,
        settings={"forcefields": ["/tmp/custom.xml"]},
    )
    files = execute(
        client,
        tool,
        inputs,
        dict(
            forcefields=["amber14-all.xml"],
            termini_policy="cap",
            protonation_policy="assign",
        ),
    )
    repaired = tmp_path / "repaired.pdb"
    repaired.write_bytes(files["output_pdb"])
    for key in ("protein_states", "protein_links", "atom_aliases", "normalization"):
        path = repaired.with_suffix(f".{key}.json")
        path.write_bytes(files[key])
        assert isinstance(json.loads(files[key]), dict)
    _assert_repair_contract(source, repaired)


def sample(tmp_path, fmt):
    import MDAnalysis as mda

    pdb = tmp_path / "atoms.pdb"
    pdb.write_text(
        "".join(
            _pdb_atom(i, "CA", "ALA", chain, 1, i * 2.0, 0.0, 0.0, "C") + "\n"
            for i, chain in enumerate("ABC", 1)
        )
        + "END\n"
    )
    universe = mda.Universe(str(pdb))
    trajectory = tmp_path / ("source." + fmt)
    options = dict(dt=0.5, istart=1250, nsavc=250) if fmt == "dcd" else {}
    if fmt == "xtc":
        from mdtraj.formats import XTCTrajectoryFile

        with XTCTrajectoryFile(str(trajectory), "w") as writer:
            writer.write(
                np.array(
                    [
                        [[0.2, 0, i / 10], [0.4, 0, i / 10], [0.6, 0, i / 10]]
                        for i in range(3)
                    ],
                    dtype=np.float32,
                ),
                time=np.array([12.5, 12.75, 13.5], dtype=np.float32),
                step=np.array([100, 120, 140], dtype=np.int32),
                box=np.array([np.eye(3) * 2] * 3, dtype=np.float32),
            )
        return pdb, trajectory
    with mda.Writer(str(trajectory), 3, **options) as writer:
        for i, t in enumerate([12.5, 12.75, 13.5]):
            universe.atoms.positions = [[2, 0, i], [4, 0, i], [6, 0, i]]
            universe.dimensions = [20, 20, 20, 90, 90, 90]
            universe.trajectory.ts.time = t
            universe.trajectory.ts.data["step"] = 100 + i * 20
            writer.write(universe.atoms)
    return pdb, trajectory


@pytest.mark.parametrize("fmt", ["dcd", "xtc"])
def test_center(client, tmp_path, fmt):
    import MDAnalysis as mda
    from cadd_md.trajectory_common import load_selected_trajectory, FrameSelection

    tool = check_descriptor(client, "md/center-and-align")
    pdb, trajectory = sample(tmp_path, fmt)
    expected = [2.5, 3.0, 3.5] if fmt == "dcd" else [12.5, 12.75, 13.5]
    sliced = load_selected_trajectory(pdb, trajectory, FrameSelection(frame_index=1))
    assert sliced.original_times_ps == pytest.approx(expected[1:2], rel=2e-7)
    inputs = {"topology": upload(client, pdb), "trajectory": upload(client, trajectory)}
    files = execute(
        client, tool, inputs, dict(keep_selection="index 0 2", unwrap=False, wrap=False)
    )
    mapping = json.loads(files["atom_map"])
    assert [(a["chain"], a["source_index"]) for a in mapping["atoms"]] == [
        ("A", 0),
        ("C", 2),
    ]
    frames = list(csv.DictReader(io.StringIO(files["frames"].decode())))
    assert [float(r["time_ps"]) for r in frames] == pytest.approx(expected, rel=2e-7)
    assert [int(r["step"]) for r in frames] == (
        [1250, 1500, 1750] if fmt == "dcd" else [100, 120, 140]
    )
    top = tmp_path / "out.pdb"
    top.write_bytes(files["output_structure"])
    out = tmp_path / ("out." + fmt)
    out.write_bytes(files["output_trajectory"])
    result = mda.Universe(str(top), str(out))
    assert [ts.time for ts in result.trajectory] == pytest.approx(expected, rel=2e-7)
    np.testing.assert_allclose(
        result.atoms.positions, [[8, 10, 10], [12, 10, 10]], atol=0.001
    )
    assert "error" in client.request(
        "review",
        tool=tool["id"],
        descriptor=tool["descriptor_fingerprint"],
        inputs=dict(inputs, topology=upload(client, top)),
        settings={},
    )


def test_ambiguous_sources_fail_before_processing(tmp_path, monkeypatch):
    from cadd_md.portable import inspect
    from cadd_md.forcefield_assets import installed_forcefields
    from cadd_md.trajectory_common import FrameSelection, resolve_frame_indices

    pdb, trajectory = sample(tmp_path, "dcd")
    trajectory.write_bytes(trajectory.read_bytes()[:-10])
    with pytest.raises(ValueError, match="DCD frame count"):
        inspect("trajectory", trajectory, 0, {})
    _, xtc = sample(tmp_path, "xtc")
    xtc.write_bytes(xtc.read_bytes()[:-10])
    with pytest.raises((ValueError, OSError, EOFError)):
        inspect("trajectory", xtc, 0, {})
    with pytest.raises(ValueError, match="single PDB"):
        inspect("topology", tmp_path / "untrusted.xyz", 0, {})
    pdb.write_text(("MODEL 1\n" + pdb.read_text() + "ENDMDL\n") * 2)
    with pytest.raises(ValueError, match="one populated"):
        inspect("structure", pdb, 0, {})
    with pytest.raises(ValueError, match="physical clock"):
        resolve_frame_indices(FrameSelection(last_ns=0.001), [0.0, 0.0, 0.0], 3)
    monkeypatch.chdir(tmp_path)
    shadow = tmp_path / "amber14-all.xml"
    shadow.write_text("invalid")
    assert installed_forcefields([shadow.name]) != [str(shadow)]
    with pytest.raises(ValueError):
        installed_forcefields(["../data/amber14-all.xml"])


def test_unknown_clock(tmp_path):
    from mdtraj.formats import XTCTrajectoryFile
    from cadd_md.center_and_align.workflow import (
        CenterAndAlignConfig,
        CenterAndAlignWorkflow,
    )

    pdb, trajectory = sample(tmp_path, "xtc")
    with XTCTrajectoryFile(str(trajectory), "w") as writer:
        writer.write(
            np.ones((3, 3, 3), dtype=np.float32),
            time=np.zeros(3, dtype=np.float32),
            step=np.arange(3, dtype=np.int32),
        )
    wf = CenterAndAlignWorkflow(
        CenterAndAlignConfig(
            topology_path=pdb,
            trajectory_path=trajectory,
            unwrap=False,
            center=False,
            wrap=False,
        )
    )
    wf._publish_mapping = True
    wf._process_trajectory(tmp_path / "out.xtc", tmp_path / "out.pdb")
    assert (
        json.loads((tmp_path / "atom_map.json").read_text())["time_source"] == "unknown"
    )
    with (tmp_path / "frames.csv").open() as stream:
        assert [r["time_ps"] for r in csv.DictReader(stream)] == [""] * 3


def test_nonfinite_frame_rejected(tmp_path):
    import struct
    from cadd_md.center_and_align.workflow import (
        CenterAndAlignConfig,
        CenterAndAlignWorkflow,
    )

    pdb, trajectory = sample(tmp_path, "dcd")
    data = bytearray(trajectory.read_bytes())
    struct.pack_into("=f", data, len(data) - 16, float("nan"))
    trajectory.write_bytes(data)
    wf = CenterAndAlignWorkflow(
        CenterAndAlignConfig(
            topology_path=pdb,
            trajectory_path=trajectory,
            unwrap=False,
            center=False,
            wrap=False,
        )
    )
    with pytest.raises(ValueError, match="Nonfinite"):
        wf._process_trajectory(tmp_path / "out.dcd", tmp_path / "out.pdb")


def test_cross_format_clock(tmp_path):
    import MDAnalysis as mda
    from cadd_md.center_and_align.workflow import (
        CenterAndAlignConfig,
        CenterAndAlignWorkflow,
    )

    pdb, source = sample(tmp_path, "dcd")

    def convert(path, fmt):
        wf = CenterAndAlignWorkflow(
            CenterAndAlignConfig(
                topology_path=pdb,
                trajectory_path=path,
                unwrap=False,
                center=False,
                wrap=False,
            )
        )
        output = tmp_path / ("cross." + fmt)
        wf._process_trajectory(output, tmp_path / "cross.pdb")
        return output

    for fmt in ("xtc", "dcd"):
        source = convert(source, fmt)
        u = mda.Universe(str(pdb), str(source))
        np.testing.assert_allclose(
            [ts.time for ts in u.trajectory], [2.5, 3.0, 3.5], rtol=2e-7
        )
        np.testing.assert_allclose(u.dimensions[:3], [20] * 3, atol=0.001)
        np.testing.assert_allclose(u.atoms.positions[:, 0], [2, 4, 6], atol=0.001)
    _, irregular = sample(tmp_path, "xtc")
    with pytest.raises(ValueError, match="Irregular"):
        convert(irregular, "dcd")


@pytest.mark.parametrize("source_fmt", ["xtc", "dcd"])
@pytest.mark.parametrize("target_fmt", ["xtc", "dcd"])
def test_truncated_conversion(tmp_path, source_fmt, target_fmt):
    from cadd_md.center_and_align.workflow import (
        CenterAndAlignConfig,
        CenterAndAlignWorkflow,
    )

    pdb, path = sample(tmp_path, source_fmt)
    path.write_bytes(path.read_bytes()[:-10])
    workflow = CenterAndAlignWorkflow(
        CenterAndAlignConfig(
            topology_path=pdb,
            trajectory_path=path,
            unwrap=False,
            center=False,
            wrap=False,
        )
    )
    with pytest.raises((ValueError, OSError, EOFError)):
        workflow._process_trajectory(
            tmp_path / ("out." + target_fmt), tmp_path / "output.pdb"
        )


@pytest.mark.parametrize(
    "offsets",
    [
        [x / 16 for x in (0, 1, 4, 5, 7)],
        [x / 16 for x in (0, 1, 3, 5, 6, 9, 10)],
        [0.0, 0.0, 0.25],
        [0.0, 0.0625, 0.3125, 0.375],
        [0.0, 0.125, 0.125, 0.375],
    ],
)
def test_large_epoch_does_not_hide_irregular_intervals(offsets):
    from types import SimpleNamespace
    from cadd_md.frame_clock import converted_clock

    with pytest.raises(ValueError, match="Irregular"):
        converted_clock([SimpleNamespace(time=1_000_000 + t) for t in offsets])


@pytest.mark.parametrize("fmt,target", [("dcd", "dcd"), ("dcd", "xtc"), ("xtc", "dcd")])
def test_center_transformed_clock_and_order(tmp_path, fmt, target):
    import MDAnalysis as mda
    from cadd_md.center_and_align.workflow import (
        CenterAndAlignConfig,
        CenterAndAlignWorkflow,
    )

    pdb, source = sample(tmp_path, fmt)
    atoms = mda.Universe(str(pdb))
    options = dict(dt=5, istart=2500, nsavc=2500) if fmt == "dcd" else {}
    with mda.Writer(str(source), 3, **options) as writer:
        for i in range(3):
            atoms.atoms.positions = [[2, 0, i], [4, 0, i], [6, 0, i]]
            atoms.dimensions = [20 + 2 * i, 20, 20, 90, 90, 90]
            atoms.trajectory.ts.time = 5 + 5 * i
            writer.write(atoms.atoms)
    wf = CenterAndAlignWorkflow(
        CenterAndAlignConfig(
            topology_path=pdb,
            trajectory_path=source,
            unwrap=False,
            keep_selection="index 0 2",
        )
    )
    wf._publish_mapping = True
    out, top = tmp_path / ("transformed." + target), tmp_path / "transformed.pdb"
    wf._process_trajectory(out, top)
    result = mda.Universe(str(top), str(out))
    assert list(result.atoms.chainIDs) == ["A", "C"]
    assert len(result.trajectory) == 3
    for i, ts in enumerate(result.trajectory):
        assert ts.time == pytest.approx(5 + 5 * i, rel=2e-7)
        np.testing.assert_allclose(ts.dimensions[:3], [20 + 2 * i, 20, 20], atol=0.001)
        np.testing.assert_allclose(
            ts.positions, [[8 + i, 10, 10], [12 + i, 10, 10]], atol=0.0051
        )
    meta = json.loads((tmp_path / "atom_map.json").read_text())
    assert meta["time_source"] == ("XTC frame" if fmt == "xtc" else "CHARMM DCD header")
    with (tmp_path / "frames.csv").open() as f:
        frames = list(csv.DictReader(f))
    assert [float(r["time_ps"]) for r in frames] == pytest.approx([5, 10, 15], rel=2e-7)
    if fmt == "xtc":
        assert meta["clock_role"] == "output indexing"
        assert [int(r["step"]) for r in frames] == [0, 0, 0]


@pytest.mark.parametrize("spacing", [True, False])
def test_dcd_window_and_unknown_time(tmp_path, spacing):
    import struct
    import MDAnalysis as mda
    from cadd_md.extract_frames.workflow import (
        ExtractFramesConfig,
        ExtractFramesWorkflow,
    )
    from cadd_md.cluster_representative.workflow import (
        ClusterRepresentativeConfig,
        ClusterRepresentativeWorkflow,
    )

    pdb, source = sample(tmp_path, "dcd")
    data = bytearray(source.read_bytes())
    struct.pack_into("=ii", data, 12, 2500, 2500 if spacing else 0)
    source.write_bytes(data)
    for cls, config, operation, opts in [
        (ExtractFramesWorkflow, ExtractFramesConfig, "_process_frames", {}),
        (
            ClusterRepresentativeWorkflow,
            ClusterRepresentativeConfig,
            "_process_clustering",
            {"cluster_selection": "all"},
        ),
    ]:

        def run(**selection):
            workflow = cls(
                config(
                    topology_path=pdb,
                    trajectory_path=source,
                    extract_selection="all",
                    **opts,
                    **selection,
                )
            )
            return getattr(workflow, operation)(tmp_path)

        if not spacing:
            with pytest.raises(ValueError, match="physical clock"):
                run(last_ns=0.005)
        else:
            window = run(last_ns=0.005)
            if not opts:
                assert window["original_frame_indices"] == [1, 2]
                assert window["original_times_ps"] == pytest.approx([10, 15], rel=2e-7)
            else:
                assert window["frames_clustered"] == 2
                assert window["representative_original_frame_index"] == 1
                assert window["representative_time_ns"] == pytest.approx(0.01, rel=2e-7)
        subset = run(frame_slice={"start": 0, "step": 2})
        if not opts:
            assert subset["original_frame_indices"] == [0, 2]
            if not spacing:
                assert subset["original_times_ps"] == [None, None]
            else:
                out = mda.Universe(str(pdb), str(subset["output_trajectory"]))
                assert [ts.time for ts in out.trajectory] == pytest.approx(
                    [5, 15], rel=2e-7
                )
                np.testing.assert_allclose(
                    out.trajectory[1].positions[:, 2], [2] * 3, atol=1e-5
                )
        elif not spacing:
            assert subset["representative_time_ns"] is None


def test_long_dcd_preserves_window_and_rejects_xtc_collapse(tmp_path):
    import struct
    from cadd_md.center_and_align.workflow import (
        CenterAndAlignConfig,
        CenterAndAlignWorkflow,
    )
    from cadd_md.extract_frames.workflow import (
        ExtractFramesConfig,
        ExtractFramesWorkflow,
    )

    pdb, source = sample(tmp_path, "dcd")
    data = bytearray(source.read_bytes())
    struct.pack_into("=ii", data, 12, 100000000, 1)
    source.write_bytes(data)
    inputs = dict(topology_path=pdb, trajectory_path=source)
    config = ExtractFramesConfig(**inputs, last_ns=0.000002, extract_selection="all")
    result = ExtractFramesWorkflow(config)._process_frames(tmp_path)
    assert result["original_frame_indices"] == [1, 2]
    config.output_trajectory_filename = "bad.xtc"
    with pytest.raises(ValueError, match="XTC precision"):
        ExtractFramesWorkflow(config)._process_frames(tmp_path)
    center = CenterAndAlignWorkflow(CenterAndAlignConfig(**inputs))
    with pytest.raises(ValueError, match="XTC precision"):
        center._process_trajectory(tmp_path / "bad.xtc", tmp_path / "out.pdb")
    struct.pack_into("=i", data, 16, 0)
    source.write_bytes(data)
    with pytest.raises(ValueError, match="Unknown DCD"):
        center._process_trajectory(tmp_path / "bad.dcd", tmp_path / "out.pdb")


def test_fractional_xtc_epoch_is_regular_at_storage_precision():
    from types import SimpleNamespace
    from cadd_md.frame_clock import converted_clock

    clock = converted_clock(
        [SimpleNamespace(time=np.float32(2.666 + 1.5 * i)) for i in range(100001)]
    )
    assert clock["dt"] == pytest.approx(1.5)


@pytest.mark.parametrize("start,count", [(0, 10), (0.1, 7), (5, 100)])
def test_float32_endpoint_rounding_does_not_change_uniform_spacing(start, count):
    from types import SimpleNamespace
    from cadd_md.frame_clock import converted_clock

    times = np.float32(start + np.arange(count) * 0.1)
    clock = converted_clock([SimpleNamespace(time=t) for t in times])
    assert clock["dt"] == pytest.approx(0.1, rel=2e-7)
    assert clock["istart"] / clock["nsavc"] * clock["dt"] == pytest.approx(
        start, rel=2e-7
    )


@pytest.mark.parametrize("count,spacing", [(2, 0.0625), (2, 0.125), (3, 0.0625)])
def test_float32_adjacent_times_keep_observed_spacing(count, spacing):
    from types import SimpleNamespace
    from cadd_md.frame_clock import converted_clock

    times = np.float32(1_000_000 + np.arange(count) * spacing)
    clock = converted_clock([SimpleNamespace(time=t) for t in times])
    assert clock["dt"] == spacing
    assert clock["istart"] * spacing / clock["nsavc"] == times[0]

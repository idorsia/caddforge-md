"""Offline numerical and provenance regressions for the original and weighted scores."""

import csv
import hashlib
import json
import os
from pathlib import Path

import pytest
from caddforge.core.runtime_context import context_from_job

from cadd_md.stripes import (
    StripesSimilarityConfig,
    StripesSimilarityWorkflow,
    original_similarity,
    parse_stripes,
    weighted_similarity,
)
from cadd_md.stripes.comparison import compare
from cadd_md.stripes.similarity import upstream


def rows(path):
    with path.open() as handle:
        return list(csv.DictReader(handle))


def test_unchanged_upstream():
    path = Path(upstream.__file__)
    assert (
        hashlib.sha256(path.read_bytes()).hexdigest()
        == "19284e86b2f3855028917698e97f3ff612caaf6b10e32625ad18cb8d87918910"
    )
    assert "MIT License" in path.with_name("LICENSE").read_text()
    assert "8830cb6" in path.with_name("NOTICE").read_text()


@pytest.mark.parametrize("metric", [original_similarity, weighted_similarity])
def test_scorers(metric):
    assert metric("B;-", "-;B") == 1
    assert metric("H(a1);S(+)", "X;B") == 0
    assert metric("B;X", "B") == 0.25
    assert metric("B", "B;X") == 0.25
    assert metric("[BC(e)H(a2)]", "B") == 0
    assert metric("Novel(X).B", "B.Novel(X)") == 1
    assert metric("-.B", "B.-.B.-") == 1
    assert metric("X", "X." * 3000 + "X") == 1


def test_occupancy():
    a = "H(a1)." * 9 + "-"
    b = "-." * 9 + "H(a1)"
    assert original_similarity(a, b) == 1
    assert weighted_similarity(a, b) == pytest.approx(1 / 9)


@pytest.mark.parametrize(
    "bad",
    ["", ";", ";B", "B;", "B;;X", "B;B.X", "B..-", "B.", "[BX", "B X", "[]", None],
)
def test_bad_profile(bad):
    with pytest.raises(ValueError):
        parse_stripes(bad)


def test_modes_and_long_csv(tmp_path):
    profiles = tmp_path / "profiles.csv"
    profiles.write_text("mol_id,STRIPES\na,B\nb," + "B." * 70000 + "B\nc,;.\n")
    cfg = StripesSimilarityConfig(input_paths=[profiles])
    metrics, meta = compare(cfg, tmp_path)
    assert meta["diagnostics"] == {"invalid": 1, "extended": 1}
    assert metrics["pairs"] == 1
    result = rows(tmp_path / "similarities.csv")[0]
    assert result["extended"] == "True" and result["weighted_jaccard"] == "1.0"
    ref = tmp_path / "references.csv"
    ref.write_text("folder_name,STRIPES\nref1,X\nref2,B\n")
    cfg = StripesSimilarityConfig(
        input_paths=[profiles],
        mode="reference",
        reference_paths=[ref],
        metrics=["original_jaccard"],
    )
    metrics, _ = compare(cfg, tmp_path)
    assert metrics["pairs"] == 4
    assert "weighted_jaccard" not in rows(tmp_path / "similarities.csv")[0]


def test_paired_control_summary(tmp_path):
    pairs = tmp_path / "pairs.csv"
    pairs.write_text(
        "ligand_idx,mol_id,stripes,gen stripes\n1,a,B,B.B\n2,a,B,B\n3,b,X,B.B\n4,c,X;X,B.B;X.X\n5,d,B,B.B\n"
    )
    cfg = StripesSimilarityConfig(input_paths=[pairs], mode="paired", expected_frames=2)
    compare(cfg, tmp_path)
    a, b, c, d, e = rows(tmp_path / "controls.csv")[::2]
    assert a["n_controls"] == "2" and a["mean"] == "0.5" and a["percentile"] == "75.0"
    assert b["status"] == "incomplete"
    assert c["above_mean"] == "False"
    assert d["status"] == "no_controls" and d["mean"] == ""
    assert e["n_controls"] == "2"


def test_safeguards(tmp_path):
    f = tmp_path / "input.csv"
    cfg = StripesSimilarityConfig(input_paths=[f])
    f.write_text("mol_id,STRIPES\n1,B\n1,X\n")
    with pytest.raises(ValueError, match="Duplicate"):
        compare(cfg, tmp_path)
    f.write_text("mol_id,STRIPES\n" + "".join(f"{n},B\n" for n in range(1415)))
    with pytest.raises(ValueError, match="allow_large"):
        compare(cfg, tmp_path)


def test_staged_pim1(tmp_path):
    path = Path(__file__).parent / "data/stripes/pim1.csv"
    cfg = StripesSimilarityConfig(
        input_paths=[path],
        mode="paired",
        run_directory=tmp_path / "run",
        registry_path=tmp_path / "registry.sqlite",
    )
    workflow = StripesSimilarityWorkflow(cfg)
    job = workflow.prepare_job()
    context = context_from_job(
        job, allocated_runtime=True, scratch_dir=tmp_path / "scratch"
    )
    r = workflow.run(job, context)
    assert r.metrics["pairs"] == len(rows(path)) >= 2
    for a, b in zip(rows(path), rows(r.paths["similarities"]), strict=True):
        assert abs(float(a["stripes_sim"]) - float(b["original_jaccard"])) < 1e-12
    manifest = json.loads(r.paths["manifest"].read_text())
    assert not (tmp_path / "scratch/.caddforge-retain").exists()
    for key in workflow.files:
        p = r.paths[key]
        if key != "manifest":
            assert (
                hashlib.sha256(p.read_bytes()).hexdigest()
                == manifest["outputs"][p.name]
            )


@pytest.mark.slow
def test_full_pim1(tmp_path):
    if not os.getenv("STRIPES_PIM1_CSV"):
        pytest.skip("Set STRIPES_PIM1_CSV to the authors' MD/PIM1/results_sim.csv")
    path = Path(os.environ["STRIPES_PIM1_CSV"])
    assert (
        hashlib.sha256(path.read_bytes()).hexdigest()
        == "f10ffb540b5fd37e744bc29356f481b251a17b2c4fe05577dc32177b149e5186"
    )
    cfg = StripesSimilarityConfig(input_paths=[path], mode="paired", expected_frames=11)
    metrics, meta = compare(cfg, tmp_path)
    assert metrics["pairs"] == 316
    assert meta["diagnostics"] == {"incomplete": 6}
    for a, b in zip(rows(path), rows(tmp_path / "similarities.csv"), strict=True):
        assert abs(float(a["stripes_sim"]) - float(b["original_jaccard"])) < 1e-12
    summary = json.loads((tmp_path / "summary.json").read_text())["metrics"]
    for m, i, c, n in [
        ("original_jaccard", 0.68973813, 0.68856768, 147),
        ("weighted_jaccard", 0.66453978, 0.66589958, 143),
    ]:
        assert summary[m]["eligible"] == 283
        assert summary[m]["above_control"] == n
        assert summary[m]["intended_mean"] == pytest.approx(i, abs=1e-8)
        assert summary[m]["control_mean"] == pytest.approx(c, abs=1e-8)

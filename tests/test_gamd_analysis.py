"""Independent probability/reweighting checks and correlated-replica uncertainty."""

import numpy as np
import pytest
from pathlib import Path

from cadd_md.gamd import AnalysisConfig, CV, Profile
from cadd_md.gamd.analysis import (
    histogram_statistics,
    normalized_probability,
    profile_estimate,
    autocorrelation_time,
)


def test_ce2_includes_combined_boost_covariance():
    first = np.array([1.0, 2.0, 3.0, 4.0])
    second = 2 * first
    stat = histogram_statistics(np.full((4, 1), 0.5), first + second, [[0, 1, 2]], 1)
    assert stat["variance"][0] == pytest.approx(9 * np.var(first))
    expected = np.log(4) + np.mean(first + second) + 0.5 * np.var(first + second)
    assert stat["log_ce2"][0] == pytest.approx(expected)


def test_bias_offset_cancels_when_each_replica_is_normalized():
    coords = np.repeat([[0.5], [1.5]], [100, 200], axis=0)
    bias = np.zeros(300)
    a = histogram_statistics(coords, bias, [[0, 1, 2]], 1)
    b = histogram_statistics(coords, bias + 10000, [[0, 1, 2]], 1)
    assert normalized_probability(a["log_ce2"], np.ones(2, bool)) == pytest.approx(
        normalized_probability(b["log_ce2"], np.ones(2, bool))
    )


def test_direct_diagnostic_ess_is_stable_across_large_bin_weight_offsets():
    stat = histogram_statistics(
        np.repeat([[0.5], [1.5]], 100, axis=0), np.repeat([0.0, 10000.0], 100), [[0, 1, 2]], 1
    )
    assert stat["weight_ess"] == pytest.approx([100, 100])
    assert stat["log_direct"][1] - stat["log_direct"][0] == pytest.approx(10000)


def test_combines_probabilities_not_free_energies():
    profile = Profile(name="distance", cvs=["r"], edges=[[0, 1, 2]])
    config = AnalysisConfig(
        cvs=[CV(name="r", kind="distance", selections=["index 0", "index 1"])],
        profiles=[profile],
        min_bin_frames=2,
        bootstrap_samples=20,
    )
    samples = [
        {
            "coords": np.repeat([[0.5], [1.5]], counts, axis=0),
            "bias": np.zeros(sum(counts)),
            "report_interval_ps": 1.0,
        }
        for counts in ([20, 80], [60, 40])
    ]
    result = profile_estimate(samples, profile, config, 310, 42)
    assert result["probabilities"][-1] == pytest.approx([0.4, 0.6])
    assert "insufficient_independent_blocks" in result["flags"]
    assert np.isnan(result["ci"]).all()


def test_common_support_masks_unvisited_regions():
    profile = Profile(name="r", cvs=["r"], edges=[[0, 1, 2]])
    config = AnalysisConfig(
        cvs=[CV(name="r", kind="external", column="r", units="nm")],
        profiles=[profile],
        min_bin_frames=5,
        bootstrap_samples=20,
    )
    samples = [
        {"coords": np.full((10, 1), x), "bias": np.zeros(10), "report_interval_ps": 1}
        for x in (0.5, 1.5)
    ]
    result = profile_estimate(samples, profile, config, 310, 1)
    assert not result["mask"].any()
    assert "no_common_supported_bins" in result["flags"]


@pytest.mark.parametrize("supported", [False, True])
def test_sparse_profiles_have_visible_points_or_explicit_explanation(tmp_path, monkeypatch, supported):
    from matplotlib.figure import Figure
    from cadd_md.gamd.analysis import _plot_profile

    profile = Profile(name="backbone_rmsd", cvs=["rmsd"], edges=[[0, 1, 2]])
    config = AnalysisConfig(
        cvs=[CV(name="rmsd", kind="rmsd", selections=["all"])],
        profiles=[profile], min_bin_frames=5, bootstrap_samples=20,
    )
    samples = [{"coords": np.full((10, 1), x), "bias": np.zeros(10), "report_interval_ps": 1}
               for x in ((0.5, 0.5) if supported else (0.5, 1.5))]
    estimate = profile_estimate(samples, profile, config, 310, 1)
    captured = []
    save = Figure.savefig

    def record(figure, *args, **kwargs):
        captured.append(figure)
        return save(figure, *args, **kwargs)

    monkeypatch.setattr(Figure, "savefig", record)
    _plot_profile(profile, estimate, tmp_path, units={"rmsd": "nm"})
    axes = captured[0].axes[0]
    assert (tmp_path / "backbone_rmsd.png").is_file()
    if supported:
        assert "single_supported_bin" in estimate["flags"]
        assert axes.lines[-1].get_marker() == "o"
        assert np.isfinite(axes.lines[-1].get_ydata()).sum() == 1
    else:
        assert "no_common_supported_bins" in estimate["flags"]
        assert any("No supported free-energy estimate" in t.get_text() for t in axes.texts)
    assert "nm" in axes.get_xlabel()
    assert axes.get_xlim() == pytest.approx((0, 2))


def test_autocorrelation_detects_persistent_samples():
    rng = np.random.default_rng(1)
    independent = rng.normal(size=1000)
    persistent = np.repeat(rng.normal(size=50), 20)
    assert autocorrelation_time(persistent) > 5 * autocorrelation_time(independent)


def test_bootstrap_empty_bins_are_missing_support_not_nonfinite_errors():
    assert normalized_probability(np.array([0.0, -np.inf]), np.ones(2, bool)) == pytest.approx(
        [1, 0]
    )
    with pytest.raises(ValueError, match="Nonfinite"):
        normalized_probability(np.array([0.0, np.inf]), np.ones(2, bool))


def test_hierarchical_intervals_are_reproducible_when_sampling_is_sufficient():
    rng = np.random.default_rng(42)
    profile = Profile(name="x", cvs=["x"], edges=[[0, 1, 2]])
    config = AnalysisConfig(
        cvs=[CV(name="x", kind="external", column="x", units="nm")],
        profiles=[profile],
        min_bin_frames=20,
        minimum_block_ps=1,
        bootstrap_samples=40,
    )
    samples = [
        {
            "coords": rng.choice([0.5, 1.5], size=(1000, 1)),
            "bias": np.zeros(1000),
            "report_interval_ps": 1.0,
        }
        for _ in range(3)
    ]
    a = profile_estimate(samples, profile, config, 310, 42)
    b = profile_estimate(samples, profile, config, 310, 42)
    assert np.isfinite(a["ci"]).all()
    assert a["ci"] == pytest.approx(b["ci"])
    assert "insufficient_independent_blocks" not in a["flags"]


def test_calibration_plots_preserve_history_and_explain_actual_screen(tmp_path, monkeypatch):
    import csv
    from matplotlib.figure import Figure
    from cadd_md.gamd.calibration import calibration_quality, publish_calibration_diagnostics

    record = {
        "replica_index": 3, "timestep_fs": 2,
        "calibration_windows": [
            {"step": 50000 * (i + 1), "statistics": {
                "Vavg_Total": -1000.0, "sigmaV_Total": 10.0,
                "Vavg_Dihedral": float(i), "sigmaV_Dihedral": 2.0,
            }} for i in range(30)
        ],
    }
    figures = []
    save = Figure.savefig

    def capture(figure, *args, **kwargs):
        figures.append(figure)
        return save(figure, *args, **kwargs)

    monkeypatch.setattr(Figure, "savefig", capture)
    diagnostics = publish_calibration_diagnostics(record, tmp_path)
    with open(diagnostics["history_csv"]) as handle:
        history = list(csv.DictReader(handle))
    assert len(history) == 30
    assert float(history[0]["time_before_calibration_end_ns"]) == pytest.approx(-2.9)
    assert float(history[-1]["time_before_calibration_end_ns"]) == 0
    assert float(history[-1]["dihedral_mean_kj_mol"]) == 29
    with open(diagnostics["screen_csv"]) as handle:
        total, dihedral = list(csv.DictReader(handle))
    assert total["status"] == "passed"
    assert dihedral["status"] == "flagged"
    assert float(dihedral["mean_range_kj_mol"]) == 4
    assert float(dihedral["mean_limit_kj_mol"]) == 1
    assert float(dihedral["sigma_range_kj_mol"]) == 0
    assert float(dihedral["sigma_limit_kj_mol"]) == pytest.approx(0.2)
    assert calibration_quality(record["calibration_windows"][-5:]) == ["unstable_calibration_dihedral"]
    assert len(figures[0].axes[0].lines[0].get_xdata()) == 30
    recent = figures[1].axes[0]
    assert recent.lines[0].get_xdata() == pytest.approx(np.linspace(-1.9, 0, 20))
    assert recent.patches[0].get_x() == pytest.approx(-0.4)
    assert recent.patches[0].get_width() == pytest.approx(0.4)
    assert all(Path(f["path"]).is_file() for f in diagnostics["figures"])


def test_calibration_legacy_sources_and_short_single_boost_records(tmp_path):
    import csv
    from cadd_md.gamd.calibration import calibration_quality, publish_calibration_diagnostics

    unavailable = publish_calibration_diagnostics({"replica_index": 0}, tmp_path / "legacy")
    assert "history_csv" not in unavailable
    assert any("unavailable" in warning for warning in unavailable["warnings"])
    record = {"replica_index": 0, "timestep_fs": 2, "calibration_windows": [
        {"step": 100, "statistics": {"Vavg_Total": -1000, "sigmaV_Total": 10}}
    ]}
    diagnostics = publish_calibration_diagnostics(record, tmp_path / "short")
    with open(diagnostics["screen_csv"]) as handle:
        total, dihedral = list(csv.DictReader(handle))
    assert total["status"] == "insufficient_windows"
    assert dihedral["status"] == "not_recorded"
    assert dihedral["mean_range_kj_mol"] == ""
    assert calibration_quality(record["calibration_windows"]) == ["few_calibration_windows"]
    assert diagnostics["columns"] == ["total_mean_kj_mol", "total_sd_kj_mol"]

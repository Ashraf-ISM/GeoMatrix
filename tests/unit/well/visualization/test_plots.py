"""Tests for the standalone plots (single curve, histogram, crossplot, correlation,
missing data, QC report, multi-well comparison)."""

import numpy as np
import pytest

pytest.importorskip("matplotlib")

import matplotlib.pyplot as plt
from scipy import stats

from geomatrix.exceptions import CurveNotFoundError, WellDataError
from geomatrix.well import Well, WellCollection
from geomatrix.well.visualization import (
    correlation_matrix,
    plot_correlation_matrix,
    plot_crossplot,
    plot_curve,
    plot_histogram,
    plot_missing_data,
    plot_qc_report,
    plot_well_comparison,
)

nan = np.nan


def _by_gid(fig):
    return {ax.get_gid(): ax for ax in fig.axes if ax.get_gid()}


# ------------------------------------------------------------------ single curve


def test_plot_curve_vertical_draws_depth_downward(well):
    ax = plot_curve(well, "LIN")
    line = ax.lines[0]
    np.testing.assert_array_equal(line.get_ydata(), well.depth)
    np.testing.assert_allclose(line.get_xdata(), 2 * well.depth + 1)
    assert ax.get_ylim() == (well.base, well.top)
    assert ax.get_xlabel() == "LIN [UNIT]"
    assert ax.get_ylabel() == "Depth [m]"
    assert ax.get_gid() == "curve:LIN"


def test_plot_curve_horizontal_orientation(well):
    ax = plot_curve(well, "LIN", orientation="horizontal")
    line = ax.lines[0]
    np.testing.assert_array_equal(line.get_xdata(), well.depth)
    assert ax.get_xlim() == (well.top, well.base)
    assert ax.get_xlabel() == "Depth [m]"
    assert ax.get_ylabel() == "LIN [UNIT]"


def test_plot_curve_options(well):
    ax = plot_curve(
        well,
        "GR",
        depth_range=(1010.0, 1020.0),
        color="navy",
        limits=(0, 200),
        linewidth=2.0,
    )
    assert ax.get_ylim() == (1020.0, 1010.0)
    assert ax.get_xlim() == (0.0, 200.0)
    assert ax.lines[0].get_color() == "navy"
    assert ax.lines[0].get_linewidth() == 2.0


def test_plot_curve_missing_gap_breaks_line_and_is_hatched(well):
    ax = plot_curve(well, "GR")
    assert np.isnan(ax.lines[0].get_xdata()).sum() == 3
    assert len([p for p in ax.patches if p.get_hatch()]) == 1
    assert not [
        p for p in plot_curve(well, "GR", show_missing=False).patches if p.get_hatch()
    ]


def test_plot_curve_into_a_given_axes_does_not_create_a_figure(well):
    fig, axes = plt.subplots(1, 2)
    n_before = len(plt.get_fignums())
    out = plot_curve(well, "GR", ax=axes[0])
    plot_curve(well, "LIN", ax=axes[1])
    assert out is axes[0]
    assert len(plt.get_fignums()) == n_before
    assert fig.axes[0].lines
    assert fig.axes[1].lines


def test_plot_curve_log_auto_for_resistivity_and_validation():
    w = Well(
        "R", np.arange(5.0), {"RT": [1.0, 10.0, 100.0, 1000.0, 5.0], "A": [nan] * 5}
    )
    assert plot_curve(w, "RT").get_xscale() == "log"
    assert plot_curve(w, "RT", scale="linear").get_xscale() == "linear"
    ax = plot_curve(w, "A")
    assert any(t.get_text() == "no valid data" for t in ax.texts)
    with pytest.raises(ValueError, match="orientation"):
        plot_curve(w, "RT", orientation="diagonal")  # type: ignore[arg-type]
    with pytest.raises(CurveNotFoundError):
        plot_curve(w, "NOPE")
    with pytest.raises(ValueError, match="scale must be"):
        plot_curve(w, "RT", scale="cubic")


def test_plot_curve_single_sample_well():
    ax = plot_curve(Well("S", [100.0], {"GR": [50.0]}), "GR")
    assert ax.get_ylim() == (100.5, 99.5)
    assert len(ax.lines[0].get_xdata()) == 1


# --------------------------------------------------------------------- histogram


def test_histogram_counts_equal_the_valid_samples(well):
    fig = plot_histogram(well, ["GR", "RHOB"], bins=10)
    g = _by_gid(fig)
    gr_axes = g["hist:GR"]
    heights = [p.get_height() for p in gr_axes.patches]
    assert sum(heights) == 98  # 101 samples - 3 missing
    assert len(heights) == 10
    assert sum(p.get_height() for p in g["hist:RHOB"].patches) == 101
    assert gr_axes.get_xlabel() == "GR [GAPI]"
    assert gr_axes.get_ylabel() == "Count"


def test_histogram_density_integrates_to_one(well):
    fig = plot_histogram(well, ["RHOB"], bins=12, density=True)
    ax = _by_gid(fig)["hist:RHOB"]
    area = sum(p.get_height() * p.get_width() for p in ax.patches)
    assert area == pytest.approx(1.0)
    assert ax.get_ylabel() == "Density"


def test_histogram_depth_range_and_default_all_curves(well):
    fig = plot_histogram(well, depth_range=(1000.0, 1010.0), bins=5)
    g = _by_gid(fig)
    assert set(g) == {"hist:GR", "hist:RHOB", "hist:LIN"}
    assert sum(p.get_height() for p in g["hist:LIN"].patches) == 21


def test_histogram_log_bins_for_resistivity_and_empty_curves():
    rt = np.geomspace(1, 1000, 200)
    w = Well("H", np.arange(200.0), {"RT": rt, "E": np.full(200, nan)})
    fig = plot_histogram(w, ["RT", "E"], bins=6)
    rt_ax = _by_gid(fig)["hist:RT"]
    assert rt_ax.get_xscale() == "log"
    edges = np.array(
        [p.get_x() for p in rt_ax.patches]
        + [rt_ax.patches[-1].get_x() + rt_ax.patches[-1].get_width()]
    )
    ratios = edges[1:] / edges[:-1]
    np.testing.assert_allclose(ratios, ratios[0], rtol=1e-6)  # equal in log space
    assert any(t.get_text() == "no valid data" for t in _by_gid(fig)["hist:E"].texts)


def test_histogram_layout_and_validation(well):
    fig = plot_histogram(well, ncols=2)
    visible = [ax for ax in fig.axes if ax.get_visible()]
    assert len(visible) == 3
    assert len(fig.axes) == 4
    with pytest.raises(ValueError, match="ncols"):
        plot_histogram(well, ncols=0)
    with pytest.raises(ValueError, match="no curves"):
        plot_histogram(Well("E", [1.0, 2.0], {}))
    with pytest.raises(CurveNotFoundError):
        plot_histogram(well, ["NOPE"])


# ---------------------------------------------------------------------- crossplot


def test_crossplot_draws_exactly_the_valid_pairs(well):
    ax = plot_crossplot(well, "GR", "LIN")
    pts = ax.collections[0].get_offsets()
    assert len(pts) == 98  # the 3 samples where GR is missing are left out
    np.testing.assert_allclose(
        pts[:, 1],
        2.0
        * (1000.0 + 0.5 * np.arange(101)[~np.isnan(well.get_curve("GR").to_numpy())])
        + 1,
    )
    assert ax.get_xlabel() == "GR [GAPI]"
    assert ax.get_ylabel() == "LIN [UNIT]"


def test_crossplot_colour_by_depth_and_by_curve_adds_a_colourbar(well):
    ax = plot_crossplot(well, "GR", "LIN", color_by="depth")
    assert len(ax.figure.axes) == 2
    assert ax.figure.axes[1].get_ylabel() == "Depth [m]"
    ax2 = plot_crossplot(well, "GR", "LIN", color_by="RHOB")
    assert ax2.figure.axes[1].get_ylabel() == "RHOB [G/CC]"
    ax3 = plot_crossplot(well, "GR", "LIN", color_by="RHOB", colorbar=False)
    assert len(ax3.figure.axes) == 1


def test_crossplot_only_uses_samples_where_the_colour_curve_is_valid():
    w = Well(
        "C",
        np.arange(6.0),
        {
            "X": np.arange(6.0),
            "Y": np.arange(6.0) * 2,
            "Z": [1.0, nan, 3.0, 4.0, nan, 6.0],
        },
    )
    ax = plot_crossplot(w, "X", "Y", color_by="Z")
    assert len(ax.collections[0].get_offsets()) == 4


def test_crossplot_decimation_is_deterministic_and_reported():
    n = 5000
    w = Well(
        "D",
        np.arange(float(n)),
        {"X": np.arange(float(n)), "Y": np.arange(float(n)) ** 0.5},
    )
    a = plot_crossplot(w, "X", "Y", max_points=100)
    b = plot_crossplot(w, "X", "Y", max_points=100)
    pa, pb = a.collections[0].get_offsets(), b.collections[0].get_offsets()
    assert len(pa) == 100
    np.testing.assert_array_equal(pa, pb)  # no randomness
    assert pa[0, 0] == 0.0
    assert pa[-1, 0] == n - 1
    assert "100 of 5,000" in a.get_title()
    with pytest.raises(ValueError, match="max_points"):
        plot_crossplot(w, "X", "Y", max_points=0)


def test_crossplot_trendline_reports_r_squared():
    x = np.linspace(0, 10, 50)
    w = Well("T", np.arange(50.0), {"X": x, "Y": 3.0 * x + 2.0})
    ax = plot_crossplot(w, "X", "Y", trendline=True)
    fit = ax.lines[0]
    np.testing.assert_allclose(fit.get_ydata(), 3.0 * fit.get_xdata() + 2.0, atol=1e-9)
    label = ax.get_legend().get_texts()[0].get_text()
    assert "R² = 1.00" in label
    assert "n = 50" in label
    noisy = np.random.default_rng(0).normal(size=50)
    w2 = Well("T", np.arange(50.0), {"X": x, "Y": noisy})
    assert (
        "R² = "
        in plot_crossplot(w2, "X", "Y", trendline=True)
        .get_legend()
        .get_texts()[0]
        .get_text()
    )


def test_crossplot_log_axes_exclude_nonpositive_values():
    w = Well(
        "L",
        np.arange(5.0),
        {"RT": [0.1, 1.0, 10.0, -5.0, 100.0], "Y": np.arange(5.0) + 1},
    )
    ax = plot_crossplot(w, "RT", "Y", xscale="log")
    assert ax.get_xscale() == "log"
    assert len(ax.collections[0].get_offsets()) == 4
    fit = plot_crossplot(w, "RT", "Y", xscale="log", trendline=True).lines[0]
    assert (fit.get_xdata() > 0).all()


def test_crossplot_without_overlap_says_so_and_validates():
    w = Well("N", np.arange(3.0), {"A": [1.0, nan, nan], "B": [nan, 2.0, nan]})
    ax = plot_crossplot(w, "A", "B")
    assert any("no samples" in t.get_text() for t in ax.texts)
    with pytest.raises(CurveNotFoundError):
        plot_crossplot(w, "A", "NOPE")
    with pytest.raises(CurveNotFoundError):
        plot_crossplot(w, "A", "B", color_by="NOPE")


# -------------------------------------------------------------------- correlation


def test_correlation_matrix_matches_numpy_for_complete_data():
    rng = np.random.default_rng(0)
    a = rng.normal(size=60)
    w = Well(
        "C",
        np.arange(60.0),
        {"A": a, "B": 0.7 * a + rng.normal(size=60), "C": rng.normal(size=60)},
    )
    corr = correlation_matrix(w)
    np.testing.assert_allclose(
        corr.to_numpy(),
        np.corrcoef([a, w.get_curve("B"), w.get_curve("C")]),
        atol=1e-12,
    )
    assert list(corr.columns) == ["A", "B", "C"]
    assert corr.attrs["method"] == "pearson"
    np.testing.assert_allclose(np.diag(corr.to_numpy()), 1.0)
    np.testing.assert_allclose(corr.to_numpy(), corr.to_numpy().T)


def test_correlation_uses_pairwise_complete_observations():
    a = np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0, nan, nan])
    b = np.array([2.0, 4.0, 6.0, 8.0, nan, nan, 1.0, 3.0])
    c = np.array([5.0, 3.0, 4.0, 1.0, 2.0, 9.0, 0.0, 7.0])
    w = Well("P", np.arange(8.0), {"A": a, "B": b, "C": c})
    corr = correlation_matrix(w, min_periods=3)
    assert corr.loc["A", "B"] == pytest.approx(1.0)  # only the first 4 samples overlap
    ok = np.isfinite(a) & np.isfinite(c)
    assert corr.loc["A", "C"] == pytest.approx(np.corrcoef(a[ok], c[ok])[0, 1])


def test_spearman_equals_scipy_and_is_rank_based():
    x = np.arange(1.0, 21.0)
    w = Well("S", np.arange(20.0), {"X": x, "Y": np.exp(x / 4.0), "Z": np.sin(x)})
    corr = correlation_matrix(w, method="spearman")
    assert corr.loc["X", "Y"] == pytest.approx(1.0)  # monotonic, nonlinear
    assert correlation_matrix(w, method="pearson").loc["X", "Y"] < 0.95
    assert corr.loc["X", "Z"] == pytest.approx(stats.spearmanr(x, np.sin(x)).statistic)


def test_correlation_edge_cases_and_validation(well):
    const = Well("K", np.arange(5.0), {"A": [1.0] * 5, "B": np.arange(5.0)})
    assert np.isnan(correlation_matrix(const).loc["A", "B"])
    few = Well(
        "F",
        np.arange(5.0),
        {"A": [1.0, 2.0, nan, nan, nan], "B": [1.0, 2.0, 3.0, nan, nan]},
    )
    assert np.isnan(correlation_matrix(few, min_periods=3).loc["A", "B"])
    assert correlation_matrix(
        well, ["GR", "RHOB"], depth_range=(1000.0, 1025.0)
    ).shape == (2, 2)
    with pytest.raises(ValueError, match="At least two"):
        correlation_matrix(well, ["GR"])
    with pytest.raises(ValueError, match="method must be"):
        correlation_matrix(well, method="kendall")  # type: ignore[arg-type]
    inf_well = Well(
        "I", np.arange(4.0), {"A": [1.0, 2.0, 3.0, np.inf], "B": [1.0, 2.0, 3.0, 4.0]}
    )
    assert correlation_matrix(inf_well, min_periods=3).loc["A", "B"] == pytest.approx(
        1.0
    )


def test_plot_correlation_matrix_shows_the_matrix_with_fixed_scale(well):
    ax = plot_correlation_matrix(well, ["GR", "RHOB", "LIN"])
    image = ax.images[0]
    np.testing.assert_allclose(
        np.ma.filled(image.get_array(), np.nan),
        correlation_matrix(well, ["GR", "RHOB", "LIN"]).to_numpy(),
    )
    assert image.get_clim() == (-1.0, 1.0)
    assert [t.get_text() for t in ax.get_xticklabels()] == ["GR", "RHOB", "LIN"]
    assert len(ax.texts) == 9  # annotated cells
    assert not plot_correlation_matrix(well, ["GR", "RHOB"], annotate=False).texts
    assert (
        len(plot_correlation_matrix(well, ["GR", "RHOB"], colorbar=False).figure.axes)
        == 1
    )


# --------------------------------------------------------------------- missing data


def test_missing_data_map_matches_the_mask(well):
    ax = plot_missing_data(well, ["GR", "LIN"])
    mesh = ax.collections[0]
    data = np.asarray(mesh.get_array()).reshape(well.n_samples, 2)
    expected = np.isnan(np.column_stack([well.get_curve("GR"), well.get_curve("LIN")]))
    np.testing.assert_array_equal(data.astype(bool), expected)
    assert ax.get_xticklabels()[0].get_text().startswith("GR\n3.0%")
    assert ax.get_ylim() == (
        pytest.approx(well.base + 0.25),
        pytest.approx(well.top - 0.25),
    )


def test_missing_data_condensing_never_hides_a_gap():
    n = 100_000
    gr = np.zeros(n)
    gr[54_321] = nan  # a single missing sample in a long well
    w = Well("L", np.arange(float(n)), {"GR": gr})
    ax = plot_missing_data(w, max_rows=500)
    data = np.asarray(ax.collections[0].get_array())
    assert data.size <= 500
    assert data.sum() == 1  # exactly one condensed row carries the gap


def test_missing_data_options_and_validation(well):
    ax = plot_missing_data(
        well, ["GR"], depth_range=(1000.0, 1010.0), show_percent=False
    )
    assert ax.get_xticklabels()[0].get_text() == "GR"
    assert np.asarray(ax.collections[0].get_array()).size == 21
    with pytest.raises(ValueError, match="No samples"):
        plot_missing_data(well, depth_range=(5000.0, 6000.0))
    with pytest.raises(ValueError, match="max_rows"):
        plot_missing_data(well, max_rows=0)
    with pytest.raises(ValueError, match="no curves"):
        plot_missing_data(Well("E", [1.0, 2.0], {}))
    one = plot_missing_data(Well("O", [5.0], {"A": [nan]}))
    assert np.asarray(one.collections[0].get_array()).sum() == 1


# ---------------------------------------------------------------------------- QC


def _messy():
    n = 100
    gr = 60.0 + 5.0 * np.sin(np.arange(n) / 5.0)
    gr[10:40] = nan
    gr[50] = np.inf
    gr[60] = -20.0
    return Well("MESSY", 1000.0 + np.arange(n), {"GR": gr, "RHOB": np.full(n, 2.4)})


def test_qc_panel_for_a_failing_report():
    fig = plot_qc_report(_messy().qc_report())
    g = _by_gid(fig)
    assert set(g) == {"qc:missing", "qc:problems", "qc:issues"}
    assert "FAILED" in fig._suptitle.get_text()
    assert "MESSY" in fig._suptitle.get_text()
    bars = [p.get_width() for p in g["qc:missing"].patches]
    assert bars[0] == pytest.approx(31.0)  # 30 NaN + 1 inf of 100
    assert bars[1] == 0.0
    texts = " ".join(t.get_text() for t in g["qc:issues"].texts)
    assert "infinite_values" in texts
    assert "[error]" in texts
    labels = [t.get_text() for t in g["qc:problems"].get_legend().get_texts()]
    assert labels == ["infinite", "null value kept", "out of range", "outliers"]


def test_qc_panel_for_a_clean_well_and_edge_cases(well):
    fig = plot_qc_report(well.qc_report())
    assert "PASSED" in fig._suptitle.get_text()
    g = _by_gid(fig)
    assert any("no problem samples" in t.get_text() for t in g["qc:problems"].texts)
    assert any("No findings" in t.get_text() for t in g["qc:issues"].texts)
    empty = plot_qc_report(Well("N", [1.0, 2.0], {}).qc_report())
    assert any(t.get_text() == "no curves" for t in _by_gid(empty)["qc:missing"].texts)


def test_qc_panel_truncates_long_issue_lists():
    n = 40
    curves = {f"C{i}": np.full(5, np.inf) for i in range(n)}
    rep = Well("MANY", np.arange(5.0), curves).qc_report()
    assert len(rep.issues) > 18
    texts = [t.get_text() for t in _by_gid(plot_qc_report(rep))["qc:issues"].texts]
    assert any(t.startswith("... and") for t in texts)


# ------------------------------------------------------------------- comparison


def _wells():
    a = Well("A", 1000.0 + 0.5 * np.arange(101), {"GR": np.linspace(30, 120, 101)})
    b = Well("B", 1020.0 + 0.5 * np.arange(81), {"GR": np.linspace(50, 100, 81)})
    c = Well("C", 1000.0 + 0.5 * np.arange(11), {"RHOB": np.full(11, 2.4)})
    return a, b, c


def test_side_by_side_comparison_shares_depth_and_limits():
    a, b, _ = _wells()
    fig = plot_well_comparison([a, b], "GR")
    g = _by_gid(fig)
    assert set(g) == {"compare:A", "compare:B"}
    assert (
        g["compare:A"].get_ylim() == g["compare:B"].get_ylim() == (1060.0, 1000.0)
    )  # union, downward
    assert (
        g["compare:A"].get_xlim() == g["compare:B"].get_xlim()
    )  # comparable amplitudes
    lo, hi = g["compare:A"].get_xlim()
    assert lo <= 30
    assert hi >= 120
    np.testing.assert_array_equal(g["compare:B"].lines[0].get_ydata(), b.depth)


def test_unshared_limits_adapt_per_well():
    a, b, _ = _wells()
    g = _by_gid(plot_well_comparison([a, b], "GR", shared_limits=False))
    assert g["compare:A"].get_xlim() != g["compare:B"].get_xlim()


def test_overlay_comparison_draws_one_line_per_well_with_a_legend():
    a, b, _ = _wells()
    fig = plot_well_comparison(
        WellCollection([a, b]), "GR", overlay=True, colors=["red", "blue"]
    )
    ax = _by_gid(fig)["compare:overlay"]
    assert len(ax.lines) == 2
    assert [ln.get_color() for ln in ax.lines] == ["red", "blue"]
    assert [t.get_text() for t in ax.get_legend().get_texts()] == ["A", "B"]


def test_comparison_depth_range_and_missing_curve_policy():
    a, b, c = _wells()
    g = _by_gid(plot_well_comparison([a, b], "GR", depth_range=(1020.0, 1030.0)))
    assert g["compare:A"].get_ylim() == (1030.0, 1020.0)
    with pytest.raises(CurveNotFoundError, match="well 'C'"):
        plot_well_comparison([a, c], "GR")
    skipped = plot_well_comparison([a, c, b], "GR", missing="skip")
    assert set(_by_gid(skipped)) == {"compare:A", "compare:B"}
    with pytest.raises(WellDataError, match="No well has"):
        plot_well_comparison([c], "GR", missing="skip")
    with pytest.raises(ValueError, match="missing must be"):
        plot_well_comparison([a], "GR", missing="x")  # type: ignore[arg-type]


def test_comparison_requires_a_common_depth_unit():
    a, b, _ = _wells()
    with pytest.raises(WellDataError, match="different depth units"):
        plot_well_comparison([a, b.to_depth_unit("ft")], "GR")
    fig = plot_well_comparison([a, b.to_depth_unit("m")], "GR")
    assert fig.axes


def _rt_well(name: str, factor: float) -> Well:
    return Well(name, np.arange(20.0), {"RT": np.geomspace(1, 100, 20) * factor})


def test_comparison_resistivity_uses_a_log_axis():
    wells = [_rt_well("A", 1), _rt_well("B", 3)]
    assert _by_gid(plot_well_comparison(wells, "RT"))["compare:A"].get_xscale() == "log"
    linear = plot_well_comparison(wells, "RT", scale="linear")
    assert _by_gid(linear)["compare:A"].get_xscale() == "linear"

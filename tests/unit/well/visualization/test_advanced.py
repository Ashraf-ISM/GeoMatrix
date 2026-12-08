"""Tests for advanced Phase 3 visualisations and upgraded WellLogPlot features."""

import itertools

import numpy as np
import pytest
from hypothesis import given
from hypothesis import strategies as st

pytest.importorskip("matplotlib")

import matplotlib.pyplot as plt

from geomatrix.exceptions import CurveNotFoundError, WellDataError
from geomatrix.well import CurveInfo, FormationTop, Well, WellCollection
from geomatrix.well.visualization import (
    NEUTRON_DENSITY_MATRICES,
    TEMPLATES,
    THEMES,
    CrossoverSpec,
    FaciesTrackSpec,
    FillSpec,
    WellLogPlot,
    archie_rt,
    neutron_density_matrix_curve,
    plot_before_after,
    plot_crossplot,
    plot_curve_availability,
    plot_histogram,
    plot_multiwell_section,
    plot_neutron_density_crossplot,
    plot_outlier_diagnostics,
    plot_pairplot,
    plot_pickett,
    plot_qc_report,
    plot_qc_report_plotly,
)
from geomatrix.well.visualization import _common as c

nan = np.nan


def _rich_well(name: str = "ADV-1", top: float = 1000.0, n: int = 120) -> Well:
    depth = top + 0.5 * np.arange(n)
    k = np.linspace(0.0, 1.0, n)
    # Upper sand (gas crossover), middle shale, lower limestone
    gr = np.where(k < 0.35, 35.0, np.where(k < 0.70, 110.0, 25.0)) + 4.0 * np.sin(
        np.arange(n) / 4.0
    )
    rhob = np.where(k < 0.35, 2.15, np.where(k < 0.70, 2.55, 2.42)) + 0.02 * np.cos(
        np.arange(n) / 5.0
    )
    nphi = np.where(k < 0.35, 0.14, np.where(k < 0.70, 0.34, 0.17)) + 0.01 * np.sin(
        np.arange(n) / 6.0
    )
    rt = np.where(k < 0.35, 45.0, np.where(k < 0.70, 2.5, 18.0)) * (
        1.0 + 0.1 * np.sin(np.arange(n) / 7.0)
    )
    rmed = rt * 0.75
    rxo = rt * 0.4
    dt = np.where(k < 0.35, 82.0, np.where(k < 0.70, 96.0, 68.0))
    cali = np.where(k < 0.70, 8.6, 9.8)
    bs = np.full(n, 8.5)
    drho = 0.02 * np.sin(np.arange(n) / 8.0)
    facies = np.where(k < 0.35, 1.0, np.where(k < 0.70, 0.0, 2.0))
    gr[18:22] = nan
    facies[18:22] = nan
    tops = [
        FormationTop("Upper_Sand", top, color="#D4AC0D"),
        FormationTop("Mid_Shale", top + 0.35 * 0.5 * n, color="#7D8C75"),
        FormationTop("Lower_Carb", top + 0.70 * 0.5 * n, color="#1F77B4"),
    ]
    return Well(
        name,
        depth,
        {
            "GR": gr,
            "RHOB": rhob,
            "NPHI": nphi,
            "RT": rt,
            "RMED": rmed,
            "RXO": rxo,
            "DT": dt,
            "CALI": cali,
            "BS": bs,
            "DRHO": drho,
            "FACIES": facies,
        },
        curve_info={
            "GR": CurveInfo("GR", "GAPI"),
            "RHOB": CurveInfo("RHOB", "g/cc"),
            "NPHI": CurveInfo("NPHI", "v/v"),
            "RT": CurveInfo("RT", "ohm.m"),
            "RMED": CurveInfo("RMED", "ohm.m"),
            "RXO": CurveInfo("RXO", "ohm.m"),
            "DT": CurveInfo("DT", "us/ft"),
            "CALI": CurveInfo("CALI", "in"),
            "BS": CurveInfo("BS", "in"),
            "DRHO": CurveInfo("DRHO", "g/cc"),
            "FACIES": CurveInfo("FACIES", ""),
        },
        depth_unit="m",
        tops=tops,
    )


def _gids(fig) -> dict[str, plt.Axes]:
    return {ax.get_gid(): ax for ax in fig.axes if ax.get_gid()}


# ----------------------------------------- axis coordinate mapping & themes


@given(
    v=st.lists(st.floats(-100.0, 100.0), min_size=1, max_size=25),
    reversed_axis=st.booleans(),
)
def test_property_normalize_denormalize_linear_roundtrip(v, reversed_axis):
    arr = np.array(v, dtype=np.float64)
    lims = (50.0, -50.0) if reversed_axis else (-50.0, 50.0)
    u = c.normalize_to_axis(arr, lims, "linear")
    back = c.denormalize_from_axis(u, lims, "linear")
    np.testing.assert_allclose(back, arr, rtol=1e-11, atol=1e-11)


@given(
    v=st.lists(st.floats(1e-3, 1e4), min_size=1, max_size=25),
    reversed_axis=st.booleans(),
)
def test_property_normalize_denormalize_log_roundtrip(v, reversed_axis):
    arr = np.array(v, dtype=np.float64)
    lims = (1000.0, 0.1) if reversed_axis else (0.1, 1000.0)
    u = c.normalize_to_axis(arr, lims, "log")
    back = c.denormalize_from_axis(u, lims, "log")
    np.testing.assert_allclose(back, arr, rtol=1e-10, atol=1e-12)


def test_discrete_runs_and_themes():
    d = np.arange(6.0)
    v = np.array([1.0, 1.0, nan, 2.0, 2.0, 0.0])
    assert c.discrete_runs(d, v) == [(0.0, 1.5, 1), (2.5, 4.5, 2), (4.5, 5.0, 0)]
    for name in THEMES:
        assert "font.size" in c.resolve_theme(name)
    with pytest.raises(ValueError, match="Unknown theme"):
        c.resolve_theme("neon")


# ----------------------------------------- upgraded WellLogPlot features


def test_fill_spec_modes_and_validation():
    w = _rich_well()
    plot = (
        WellLogPlot(w)
        .add_track(
            "GR",
            limits=(0, 150),
            fill=FillSpec(mode="cutoff", cutoff=75.0),
        )
        .add_track(
            "GR",
            limits=(0, 150),
            fill=FillSpec(mode="cmap", cmap="YlOrBr_r", side="left"),
        )
        .add_track(
            "RT",
            limits=(0.2, 2000.0),
            fill=FillSpec(mode="cmap", cmap="Blues", side="left"),
        )
    )
    fig = plot.build()
    assert len(fig.axes) == 3

    with pytest.raises(ValueError, match="cutoff"):
        FillSpec(mode="cutoff")
    with pytest.raises(ValueError, match="alpha"):
        FillSpec(alpha=0.0)
    with pytest.raises(ValueError, match="FillSpec mode"):
        FillSpec(mode="bad")  # type: ignore[arg-type]


def test_crossover_facies_tops_zones_refline_depth_track_and_header():
    w = _rich_well()
    plot = (
        WellLogPlot(w, theme="dark", depth_track=True, show_header=True)
        .add_track("GR", limits=(0, 150), fill=FillSpec(mode="cutoff", cutoff=75.0))
        .add_track(
            "RHOB",
            "NPHI",
            limits={"RHOB": (1.95, 2.95), "NPHI": (0.45, -0.15)},
        )
        .add_crossover(
            1,
            "RHOB",
            "NPHI",
            color_a_left="#F4D03F",
            color_b_left="#95A5A6",
        )
        .add_track("RT", "RXO", limits=(0.2, 2000.0))
        .add_crossover(2, "RXO", "RT", color_a_left="#5DADE2", color_b_left=None)
        .add_facies_track(
            "FACIES",
            classes={0: "Shale", 1: "Sand", 2: "Limestone"},
            hatches={0: "--", 1: "..", 2: "++"},
        )
        .add_tops()
        .add_zone(1002.0, 1018.0, label="Reservoir")
        .add_reference_line(0, 75.0, label="Shale line")
    )
    assert len(plot.crossovers) == 2
    assert isinstance(plot.crossovers[0], CrossoverSpec)
    assert isinstance(plot.tracks[-1], FaciesTrackSpec)
    assert len(plot.zones) == 1
    assert len(plot.top_overlays) == 1
    assert len(plot.reference_lines) == 1

    fig = plot.build()
    g = _gids(fig)
    assert "depth" in g
    assert "track3:FACIES" in g
    assert g["track1:RHOB"].collections  # crossover polygons drawn
    assert fig.legends  # facies legend rendered

    # Validation checks
    with pytest.raises(ValueError, match="out of range"):
        plot.add_crossover(99, "RHOB", "NPHI")
    with pytest.raises(ValueError, match="facies track"):
        plot.add_crossover(3, "FACIES", "GR")
    with pytest.raises(ValueError, match="two different"):
        plot.add_crossover(1, "RHOB", "RHOB")
    with pytest.raises(ValueError, match="not in track"):
        plot.add_crossover(0, "GR", "RHOB")
    with pytest.raises(ValueError, match="top < base"):
        plot.add_zone(1020.0, 1010.0)


@pytest.mark.parametrize("tpl", TEMPLATES)
def test_well_log_plot_templates_build(tpl):
    w = _rich_well()
    plot = WellLogPlot.template(w, tpl)
    fig = plot.build()
    assert plot.n_tracks >= 1
    assert len(fig.axes) >= plot.n_tracks
    if tpl in ("triple_combo", "quad_combo"):
        assert len(plot.crossovers) >= 1  # RHOB-NPHI (+ CALI-BS) crossovers
        assert len(plot.top_overlays) == 1  # well.tops overlaid automatically


def test_template_errors():
    w = _rich_well()
    with pytest.raises(ValueError, match="Unknown template"):
        WellLogPlot.template(w, "unknown")
    bare = Well("BARE", np.arange(5.0), {"XYZ": np.arange(5.0)})
    with pytest.raises(ValueError, match="no recognised curves"):
        WellLogPlot.template(bare, "triple_combo")


def test_plotly_supports_crossover_facies_tops_zones_and_dark_theme():
    pytest.importorskip("plotly")
    w = _rich_well()
    plot = (
        WellLogPlot.template(w, "triple_combo", theme="dark")
        .add_facies_track("FACIES", classes={0: "Shale", 1: "Sand", 2: "Limestone"})
        .add_zone(1002.0, 1015.0, label="Pay")
        .add_reference_line(0, 75.0)
    )
    fig = plot.to_plotly()
    assert len(fig.data) > 4  # curve traces + crossover polygons + facies hover
    assert len(fig.layout.shapes) >= 3  # missing + facies + zones + tops
    assert len(fig.layout.annotations) >= 3  # formation tops


# ----------------------------------------- petrophysical & diagnostic plots


def test_neutron_density_math_and_crossplot():
    for lith in NEUTRON_DENSITY_MATRICES:
        nphi, rhob = neutron_density_matrix_curve(lith, [0.0, 0.2], rho_fluid=1.0)
        rho_ma = NEUTRON_DENSITY_MATRICES[lith]["rho_matrix"]
        assert rhob[0] == pytest.approx(rho_ma)
        assert rhob[1] == pytest.approx(0.8 * rho_ma + 0.2 * 1.0)
        assert np.all(np.isfinite(nphi))

    w = _rich_well()
    ax = plot_neutron_density_crossplot(w, color_by="GR")
    assert ax.get_gid() == "nd_crossplot:NPHI:RHOB"
    y0, y1 = ax.get_ylim()
    assert y0 > y1  # inverted bulk density (standard petrophysical convention)

    ax_hex = plot_neutron_density_crossplot(w, kind="hexbin", porosity_unit="fraction")
    assert ax_hex.collections

    with pytest.raises(ValueError, match="Unknown lithology"):
        neutron_density_matrix_curve("granite", [0.1])


def test_pickett_math_and_plot():
    rt = archie_rt(np.array([0.2]), sw=0.5, a=1.0, m=2.0, n=2.0, rw=0.05)
    # 1.0 * 0.05 / (0.04 * 0.25) = 0.05 / 0.01 = 5.0
    assert rt[0] == pytest.approx(5.0)

    w = _rich_well()
    ax = plot_pickett(w, "NPHI", "RT", a=1.0, m=2.0, n=2.0, rw=0.05, color_by="GR")
    assert ax.get_gid() == "pickett:RT:NPHI"
    assert ax.get_xscale() == "log"
    assert ax.get_yscale() == "log"
    assert len(ax.lines) == 4  # four Sw iso-lines

    with pytest.raises(ValueError, match="sw"):
        archie_rt([0.2], sw=1.5)
    with pytest.raises(ValueError, match="rw"):
        archie_rt([0.2], sw=1.0, rw=-0.1)


def test_pairplot_scatter_and_hexbin():
    w = _rich_well()
    fig = plot_pairplot(w, ["GR", "RHOB", "NPHI"], color_by="depth", method="spearman")
    g = _gids(fig)
    assert len(g) == 9
    assert "pair:diag:GR" in g
    assert "pair:scatter:GR:RHOB" in g
    assert "pair:corr:GR:RHOB" in g

    fig_hex = plot_pairplot(w, ["GR", "RHOB"], kind="hexbin", kde=False)
    assert len(fig_hex.axes) == 4

    with pytest.raises(ValueError, match="At least two"):
        plot_pairplot(w, ["GR"])


def test_multiwell_section_correlation_and_flattening():
    w1 = _rich_well("W-1", top=1000.0)
    w2 = _rich_well("W-2", top=1012.0)  # structurally deeper by 12 m
    w3 = _rich_well("W-3", top=1005.0)
    col = WellCollection([w1, w2, w3])

    fig = plot_multiwell_section(col, ["GR", "RT"], shade_zones=True)
    g = _gids(fig)
    assert "section:W-1:GR" in g
    assert "section:W-3:RT" in g
    assert "section:bridge:0-1" in g
    assert "section:bridge:1-2" in g
    # Correlation lines drawn on bridge axes
    assert len(g["section:bridge:0-1"].lines) == 3

    # Stratigraphic flattening on Mid_Shale aligns Mid_Shale at depth 0 across all wells
    fig_flat = plot_multiwell_section(col, "GR", flatten_on="Mid_Shale")
    g_flat = _gids(fig_flat)
    assert "relative to Mid_Shale" in g_flat["section:W-1:GR"].get_ylabel()
    bridge = g_flat["section:bridge:0-1"]
    # Flattened datum line sits at y == 0 on both ends
    assert any(np.allclose(line.get_ydata(), [0.0, 0.0]) for line in bridge.lines)

    with pytest.raises(WellDataError, match="different depth units"):
        plot_multiwell_section([w1, w2.to_depth_unit("ft")], "GR")
    with pytest.raises(ValueError, match="no formation top"):
        plot_multiwell_section(
            [w1, w2.with_tops([])], "GR", flatten_on="Mid_Shale", missing="raise"
        )


def test_before_after_outlier_diagnostics_and_availability():
    w = _rich_well()
    # Inject a spike to detect and mask
    gr_spike = w.get_curve("GR").to_numpy().copy()
    gr_spike[60] = 420.0
    w_noisy = w.add_curve("GR", gr_spike, unit="GAPI", overwrite=True)

    filled = w_noisy.fill_missing("GR", max_gap=5.0)
    fig_ba = plot_before_after(w_noisy, filled, ["GR"])
    g_ba = _gids(fig_ba)
    assert "before_after:GR" in g_ba
    assert "residual:GR" in g_ba

    outliers = w_noisy.detect_outliers("modified_zscore", ["GR", "RHOB"])
    fig_out = plot_outlier_diagnostics(w_noisy, outliers)
    g_out = _gids(fig_out)
    assert "outliers:GR" in g_out
    assert "outliers:RHOB" in g_out

    w_partial = Well("PARTIAL", w.depth, {"GR": w.get_curve("GR").to_numpy()})
    ax_av = plot_curve_availability(WellCollection([w, w_partial]))
    assert ax_av.get_gid() == "availability"

    with pytest.raises(CurveNotFoundError):
        plot_outlier_diagnostics(w_noisy, outliers, curves=["UNKNOWN"])


def test_enhanced_histogram_crossplot_and_lazy_shortcuts():
    w = _rich_well()
    fig_h = plot_histogram(w, ["GR", "RT"], show_stats=True, kde=True)
    assert len(fig_h.axes) == 2

    ax_hex = plot_crossplot(w, "RHOB", "NPHI", kind="hexbin", color_by="GR")
    assert ax_hex.collections

    # Convenience methods on Well and WellCollection
    assert w.log_plot().n_tracks == 0
    assert w.quick_plot(template="triple_combo").n_tracks >= 3
    assert w.plot_curve("GR").get_gid() == "curve:GR"
    assert w.plot_crossplot("RHOB", "NPHI").get_gid() == "crossplot:RHOB:NPHI"
    assert len(w.plot_histogram(["GR"]).axes) == 1
    assert w.plot_missing_data(["GR"]).get_gid() == "missing"

    col = WellCollection([w, _rich_well("ADV-2", top=1010.0)])
    assert col.plot_comparison("GR").axes
    assert col.plot_section(["GR"]).axes
    assert col.plot_curve_availability().get_gid() == "availability"


def test_modern_qc_report_customisation_and_zero_overlap():
    w = _rich_well()
    rep = w.qc_report(expected_curves=["GR", "RHOB", "MISSING_CURVE"])
    fig_dark = plot_qc_report(
        rep,
        theme="dark",
        sort_by="problems",
        severities=("error", "warning"),
        max_issues=8,
        show_values=True,
        show_kpi=True,
        problem_scale="linear",
        palette={"n_outliers": "#22D3EE"},
        title="Custom QC",
    )
    g = _gids(fig_dark)
    assert set(g) == {"qc:missing", "qc:problems", "qc:issues"}
    assert fig_dark._suptitle.get_text() == "Custom QC"

    # Finding cards are strictly stacked without vertical overlap
    issue_texts = g["qc:issues"].texts
    ys = [t.get_position()[1] for t in issue_texts]
    assert ys == sorted(ys)
    for a, b in itertools.pairwise(ys):
        assert b - a > 0.1  # positive physical gap in inches

    # Sorting & option validation
    fig_miss = plot_qc_report(rep, sort_by="missing", show_kpi=False, show_values=False)
    assert set(_gids(fig_miss)) == {"qc:missing", "qc:problems", "qc:issues"}
    fig_name = plot_qc_report(rep, sort_by="name")
    assert set(_gids(fig_name)) == {"qc:missing", "qc:problems", "qc:issues"}

    with pytest.raises(ValueError, match="sort_by"):
        plot_qc_report(rep, sort_by="bad")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="problem_scale"):
        plot_qc_report(rep, problem_scale="log")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="max_issues"):
        plot_qc_report(rep, max_issues=0)
    with pytest.raises(ValueError, match="severity"):
        plot_qc_report(rep, severities=("critical",))  # type: ignore[arg-type]


def test_qc_report_plotly_dashboard():
    pytest.importorskip("plotly")
    w = _rich_well()
    rep = w.qc_report(expected_curves=["GR", "MISSING_CURVE"])
    fig = plot_qc_report_plotly(rep, theme="dark", sort_by="problems")
    assert len(fig.data) >= 6  # missing bar + 4 problem bars + findings table
    clean = Well("CLEAN", np.arange(10.0), {"GR": np.full(10, 50.0)}).qc_report()
    fig_clean = plot_qc_report_plotly(clean)
    assert fig_clean.data

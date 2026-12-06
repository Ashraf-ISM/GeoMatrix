"""Tests for the multi-track WellLogPlot (Matplotlib backend)."""

import numpy as np
import pytest

pytest.importorskip("matplotlib")

import matplotlib.image as mpimg
import matplotlib.pyplot as plt

from geomatrix.exceptions import CurveNotFoundError
from geomatrix.well import CurveInfo, Well
from geomatrix.well.visualization import (
    PUBLICATION_RC,
    WellLogPlot,
    save_figure,
)

nan = np.nan


def _axes(fig):
    """Map gid -> axes (the first track axes of each track, then twins)."""
    return {ax.get_gid(): ax for ax in fig.axes}


def _main_line(ax):
    return ax.lines[0]


# ---------------------------------------------------------- structure and depth


def test_example_from_the_specification_builds(well):
    plot = WellLogPlot(well)
    plot.add_track("GR", color="green")
    plot.add_track("RHOB", "NPHI" if "NPHI" in well else "LIN")
    plot.add_track("LIN")
    fig = plot.build()
    assert plot.n_tracks == 3
    assert len(fig.axes) == 4  # 3 tracks + 1 twin for the second curve of track 2


def test_every_track_shares_one_depth_axis_increasing_downward(well):
    plot = WellLogPlot(well).add_track("GR").add_track("RHOB", "LIN").add_track("LIN")
    fig = plot.build()
    axes = fig.axes
    ylims = {tuple(np.round(ax.get_ylim(), 9)) for ax in axes}
    assert len(ylims) == 1  # identical on every track and twin
    top, base = well.top, well.base
    assert ylims.pop() == (base, top)  # inverted: depth increases downward
    host = [
        a for a in axes if a.get_gid() in ("track0:GR", "track1:RHOB", "track2:LIN")
    ]
    for a in host[1:]:
        assert a.get_shared_y_axes().joined(host[0], a)


def test_depth_ticks_only_on_the_first_track(well):
    fig = WellLogPlot(well).add_track("GR").add_track("RHOB").build()
    gids = _axes(fig)
    assert gids["track0:GR"].yaxis.get_ticklabels()[0].get_visible()
    assert not gids["track1:RHOB"].yaxis._major_tick_kw.get("label1On", True)
    assert gids["track0:GR"].get_ylabel() == "Depth [m]"


def test_plotted_data_equals_the_well_data_with_gaps_preserved(well):
    fig = WellLogPlot(well).add_track("GR").add_track("LIN").build()
    gr = _main_line(_axes(fig)["track0:GR"])
    np.testing.assert_array_equal(gr.get_ydata(), well.depth)
    expected = well.get_curve("GR").to_numpy()
    np.testing.assert_array_equal(np.isnan(gr.get_xdata()), np.isnan(expected))
    np.testing.assert_allclose(
        gr.get_xdata()[~np.isnan(expected)], expected[~np.isnan(expected)]
    )
    lin = _main_line(_axes(fig)["track1:LIN"])
    np.testing.assert_allclose(lin.get_xdata(), 2.0 * lin.get_ydata() + 1.0, rtol=1e-12)


def test_track_widths_are_proportional(well):
    fig = (
        WellLogPlot(well)
        .add_track("GR", width=1.0)
        .add_track("RHOB", width=2.0)
        .add_track("LIN", width=0.5)
        .build()
    )
    g = _axes(fig)
    w = [
        g[f"track{i}:{n}"].get_position().width
        for i, n in enumerate(("GR", "RHOB", "LIN"))
    ]
    np.testing.assert_allclose(np.array(w) / w[0], [1.0, 2.0, 0.5], rtol=1e-6)


def test_tracks_touch_like_a_log_print(well):
    fig = WellLogPlot(well).add_track("GR").add_track("RHOB").build()
    g = _axes(fig)
    a, b = g["track0:GR"].get_position(), g["track1:RHOB"].get_position()
    assert a.x1 == pytest.approx(b.x0)


def test_figure_width_follows_track_widths(well):
    narrow = WellLogPlot(well).add_track("GR").build()
    wide = WellLogPlot(well).add_track("GR", width=3.0).build()
    assert wide.get_size_inches()[0] > narrow.get_size_inches()[0]
    fixed = WellLogPlot(well, figsize=(4.0, 5.0)).add_track("GR").build()
    assert tuple(fixed.get_size_inches()) == (4.0, 5.0)


# ----------------------------------------------------------------- appearance


def test_colors_and_default_conventions(well):
    fig = (
        WellLogPlot(well)
        .add_track("GR", color="purple")
        .add_track("RHOB", "LIN", color={"LIN": "orange"})
        .add_track("LIN", color=["#112233"])
        .build()
    )
    g = _axes(fig)
    assert _main_line(g["track0:GR"]).get_color() == "purple"
    assert (
        _main_line(g["track1:RHOB"]).get_color().lower() == "#d62728"
    )  # RHOB convention
    assert _main_line(g["track1:LIN"]).get_color() == "orange"
    assert _main_line(g["track2:LIN"]).get_color() == "#112233"
    assert g["track0:GR"].xaxis.label.get_color() == "purple"


def test_linestyle_linewidth_and_default_neutron_dashing():
    w = Well(
        "W", np.arange(10.0), {"NPHI": np.linspace(0.1, 0.3, 10), "A": np.arange(10.0)}
    )
    fig = (
        WellLogPlot(w)
        .add_track("NPHI")
        .add_track("A", linestyle=":", linewidth=2.5)
        .build()
    )
    g = _axes(fig)
    assert _main_line(g["track0:NPHI"]).get_linestyle() == "--"
    a = _main_line(g["track1:A"])
    assert a.get_linestyle() == ":"
    assert a.get_linewidth() == 2.5


def test_headers_show_name_and_unit_and_stack_for_shared_tracks(well):
    fig = WellLogPlot(well).add_track("GR").add_track("RHOB", "LIN").build()
    g = _axes(fig)
    assert g["track0:GR"].get_xlabel() == "GR [GAPI]"
    assert g["track1:RHOB"].get_xlabel() == "RHOB [G/CC]"
    assert g["track1:LIN"].get_xlabel() == "LIN [UNIT]"
    host, twin = g["track1:RHOB"], g["track1:LIN"]
    assert host.xaxis.get_label_position() == "top"
    kind, offset = twin.spines["top"].get_position()
    assert kind == "outward"
    assert offset > 0
    assert host.spines["top"].get_position() != twin.spines["top"].get_position()


def test_title_defaults_to_well_name_and_can_be_overridden(well):
    fig = WellLogPlot(well).add_track("GR").build()
    assert fig._suptitle.get_text() == well.name
    fig2 = WellLogPlot(well, title="My title").add_track("GR").build()
    assert fig2._suptitle.get_text() == "My title"


def test_sand_shale_fill_is_drawn_when_requested(well):
    plain = WellLogPlot(well).add_track("GR").build()
    filled = WellLogPlot(well).add_track("GR", fill="left").build()
    assert not _axes(plain)["track0:GR"].collections
    assert len(_axes(filled)["track0:GR"].collections) == 1


# ---------------------------------------------------------------- limits/scales


def test_explicit_limits_are_used_including_reversed_ones(well):
    fig = (
        WellLogPlot(well)
        .add_track("GR", limits=(0, 150))
        .add_track("LIN", limits=(3000.0, 1900.0))
        .build()
    )
    g = _axes(fig)
    assert g["track0:GR"].get_xlim() == (0.0, 150.0)
    assert g["track1:LIN"].get_xlim() == (3000.0, 1900.0)  # right-to-left axis


def test_per_curve_limits_in_a_shared_track(well):
    fig = (
        WellLogPlot(well)
        .add_track("RHOB", "LIN", limits={"RHOB": (2.0, 3.0), "LIN": (0, 5000)})
        .build()
    )
    g = _axes(fig)
    assert g["track0:RHOB"].get_xlim() == (2.0, 3.0)
    assert g["track0:LIN"].get_xlim() == (0.0, 5000.0)


def test_auto_limits_contain_all_plotted_data(well):
    fig = WellLogPlot(well).add_track("GR").add_track("RHOB").build()
    for key, name in (("track0:GR", "GR"), ("track1:RHOB", "RHOB")):
        ax = _axes(fig)[key]
        v = well.get_curve(name).dropna().to_numpy()
        lo, hi = ax.get_xlim()
        assert lo <= v.min()
        assert hi >= v.max()


def test_resistivity_gets_a_log_axis_automatically_and_nonpositive_is_not_drawn():
    rt = np.array([0.5, 5.0, 50.0, -3.0, 0.0, 500.0])
    w = Well("R", np.arange(6.0), {"RT": rt, "GR": np.arange(6.0) + 1})
    # a non-positive value forbids the automatic log choice ...
    auto = _axes(WellLogPlot(w).add_track("RT").build())["track0:RT"]
    assert auto.get_xscale() == "linear"
    # ... but an explicit log scale draws only positive samples
    fig = WellLogPlot(w).add_track("RT", scale="log").build()
    ax = _axes(fig)["track0:RT"]
    assert ax.get_xscale() == "log"
    x = _main_line(ax).get_xdata()
    assert np.isnan(x[[3, 4]]).all()
    assert np.isfinite(x[[0, 1, 2, 5]]).all()
    clean = Well("C", np.arange(4.0), {"RT": [1.0, 10.0, 100.0, 1000.0]})
    assert (
        _axes(WellLogPlot(clean).add_track("RT").build())["track0:RT"].get_xscale()
        == "log"
    )
    assert (
        _axes(WellLogPlot(clean).add_track("RT", scale="linear").build())[
            "track0:RT"
        ].get_xscale()
        == "linear"
    )


def test_log_limits_must_be_positive_at_draw_time():
    w = Well("R", np.arange(4.0), {"RT": [1.0, 10.0, 100.0, 1000.0]})
    plot = WellLogPlot(w).add_track("RT", scale="log", limits=(0.0, 100.0))
    with pytest.raises(ValueError, match="must be positive"):
        plot.build()


# ------------------------------------------------------------- depth selection


def test_depth_range_sets_the_window_and_limits_the_data(well):
    plot = WellLogPlot(well, depth_range=(1010.0, 1020.0)).add_track("LIN")
    fig = plot.build()
    ax = _axes(fig)["track0:LIN"]
    assert ax.get_ylim() == (1020.0, 1010.0)
    y = _main_line(ax).get_ydata()
    assert y.min() >= 1009.5
    assert y.max() <= 1020.5
    assert y.size == 23
    assert plot.depth_range == (1010.0, 1020.0)
    assert plot.set_depth_range(1000.0, None) is plot
    assert plot.depth_range == (1000.0, well.base)


def test_depth_range_outside_the_data_shows_no_data(well):
    fig = WellLogPlot(well, depth_range=(5000.0, 6000.0)).add_track("GR").build()
    ax = _axes(fig)["track0:GR"]
    assert any(t.get_text() == "no data" for t in ax.texts)
    assert ax.get_ylim() == (6000.0, 5000.0)


# ------------------------------------------------------------ missing data


def test_missing_interval_is_hatched_and_the_line_breaks(well):
    fig = WellLogPlot(well).add_track("GR").add_track("LIN").build()
    g = _axes(fig)
    hatched = [p for p in g["track0:GR"].patches if p.get_hatch()]
    assert len(hatched) == 1  # the 3-sample gap
    assert not [p for p in g["track1:LIN"].patches if p.get_hatch()]  # LIN has no gap
    # the hatched span covers the gap depths (1005.0 - 1006.0)
    patch = hatched[0]
    extents = patch.get_path().transformed(patch.get_patch_transform()).get_extents()
    assert extents.y0 == pytest.approx(1004.75)  # halfway to the last valid sample
    assert extents.y1 == pytest.approx(1006.25)


def test_shading_can_be_disabled_globally_or_per_track(well):
    off = WellLogPlot(well, show_missing=False).add_track("GR").build()
    assert not [p for p in _axes(off)["track0:GR"].patches if p.get_hatch()]
    per = (
        WellLogPlot(well)
        .add_track("GR", show_missing=False)
        .add_track("GR", show_missing=True)
        .build()
    )
    g = [a for a in per.axes if a.get_gid().startswith("track")]
    assert not [p for p in g[0].patches if p.get_hatch()]
    assert [p for p in g[1].patches if p.get_hatch()]


def test_shared_track_shades_only_where_all_curves_are_missing():
    d = np.arange(10.0)
    a = np.array([nan, nan, nan, 1, 2, 3, 4, 5, 6, 7.0])
    b = np.array([nan, nan, 1, 2, 3, 4, 5, 6, nan, nan])
    w = Well("S", d, {"A": a, "B": b})
    plot = WellLogPlot(w).add_track("A", "B")
    assert plot.missing_spans(plot.tracks[0]) == [
        (0.0, 1.5)
    ]  # only samples 0-1 lack both


def test_isolated_valid_sample_between_gaps_is_still_drawn():
    w = Well("I", np.arange(7.0), {"A": [1.0, nan, 5.0, nan, 2.0, 3.0, 4.0]})
    ax = _axes(WellLogPlot(w).add_track("A").build())["track0:A"]
    markers = [ln for ln in ax.lines if ln.get_marker() == "o"]
    assert len(markers) == 1
    assert sorted(markers[0].get_xdata().tolist()) == [1.0, 5.0]


def test_track_without_valid_data_says_so_and_does_not_crash():
    w = Well("E", np.arange(5.0), {"A": [nan] * 5, "B": np.arange(5.0)})
    fig = WellLogPlot(w).add_track("A").add_track("B").build()
    assert any(t.get_text() == "no data" for t in _axes(fig)["track0:A"].texts)
    assert _axes(fig)["track0:A"].get_xlim() == (0.0, 1.0)
    assert [p for p in _axes(fig)["track0:A"].patches if p.get_hatch()]  # all missing


# ------------------------------------------------ different sizes and messiness


@pytest.mark.parametrize("n", [1, 2, 3, 50, 5000])
def test_works_for_wells_of_any_size(n):
    depth = 100.0 + 0.5 * np.arange(n)
    w = Well("N", depth, {"GR": np.linspace(20, 120, n), "RT": np.geomspace(1, 100, n)})
    fig = WellLogPlot(w).add_track("GR").add_track("RT").build()
    ax = _axes(fig)["track0:GR"]
    top, base = ax.get_ylim()[1], ax.get_ylim()[0]
    assert base > top
    assert top <= depth.min()
    assert base >= depth.max()


def test_large_well_is_plotted_in_full():
    n = 100_000
    depth = 1000.0 + 0.1524 * np.arange(n)
    w = Well("BIG", depth, {"GR": np.sin(np.arange(n) / 100.0)})
    ax = _axes(WellLogPlot(w).add_track("GR").build())["track0:GR"]
    assert _main_line(ax).get_xdata().size == n


def test_unsorted_and_duplicate_depths_are_drawn_sorted_without_touching_the_well():
    d = np.array([3.0, 1.0, 2.0, 2.0, 4.0])
    w = Well("M", d, {"A": [30.0, 10.0, 20.0, 21.0, 40.0]})
    before = w.copy()
    ax = _axes(WellLogPlot(w).add_track("A").build())["track0:A"]
    line = _main_line(ax)
    assert line.get_ydata().tolist() == [1.0, 2.0, 2.0, 3.0, 4.0]
    assert line.get_xdata().tolist() == [10.0, 20.0, 21.0, 30.0, 40.0]
    assert w.equals(before)
    assert w.depth.tolist() == d.tolist()
    desc = Well("D", [3.0, 2.0, 1.0], {"A": [3.0, 2.0, 1.0]})
    ax2 = _axes(WellLogPlot(desc).add_track("A").build())["track0:A"]
    assert ax2.get_ylim() == (3.0, 1.0)


def test_plotting_never_modifies_the_well(well):
    snapshot = well.copy()
    plot = (
        WellLogPlot(well, depth_range=(1005.0, 1030.0))
        .add_track("GR", fill="right")
        .add_track("RHOB", "LIN")
    )
    plot.build()
    plot.save  # noqa: B018 - attribute exists
    assert well.equals(snapshot)
    assert well.history == snapshot.history


# ------------------------------------------------------------------ validation


def test_add_track_validation(well):
    plot = WellLogPlot(well)
    with pytest.raises(ValueError, match="at least one curve"):
        plot.add_track()
    with pytest.raises(ValueError, match="more than once"):
        plot.add_track("GR", "GR")
    with pytest.raises(CurveNotFoundError):
        plot.add_track("NOPE")
    with pytest.raises(ValueError, match="width must be positive"):
        plot.add_track("GR", width=0)
    with pytest.raises(ValueError, match="two different finite numbers"):
        plot.add_track("GR", limits=(5, 5))
    with pytest.raises(ValueError, match="two different finite numbers"):
        plot.add_track("GR", limits=(0, np.inf))
    with pytest.raises(ValueError, match="scale must be"):
        plot.add_track("GR", scale="cubic")
    with pytest.raises(ValueError, match="fill"):
        plot.add_track("GR", fill="up")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="not in this track"):
        plot.add_track("GR", color={"RHOB": "red"})
    with pytest.raises(ValueError, match="values for"):
        plot.add_track("GR", "RHOB", color=["red"])
    assert plot.n_tracks == 0  # failed calls added nothing


def test_constructor_and_build_validation(well):
    with pytest.raises(ValueError, match="at least one track"):
        WellLogPlot(well).build()
    with pytest.raises(ValueError, match="must be positive"):
        WellLogPlot(well, track_width=0)
    with pytest.raises(ValueError, match="no samples"):
        WellLogPlot(Well("E", [], {"A": []}))
    with pytest.raises(ValueError, match="must not exceed"):
        WellLogPlot(well, depth_range=(10.0, 5.0))
    empty = (
        WellLogPlot(Well("E", [], {"A": []}), depth_range=(0.0, 10.0))
        .add_track("A")
        .build()
    )
    assert any(t.get_text() == "no data" for t in _axes(empty)["track0:A"].texts)


def test_repr_lists_the_layout(well):
    plot = WellLogPlot(well).add_track("GR").add_track("RHOB", "LIN")
    r = repr(plot)
    assert "GR | RHOB+LIN" in r
    assert well.name in r
    assert "<no tracks>" in repr(WellLogPlot(well))


# -------------------------------------------------------------------- quick


def test_quick_layout_groups_conventional_families():
    d = np.arange(20.0)
    w = Well(
        "Q",
        d,
        {
            "NPHI": np.linspace(0.1, 0.3, 20),
            "ILD": np.geomspace(1, 100, 20),
            "GR": np.linspace(20, 100, 20),
            "RHOB": np.linspace(2.2, 2.6, 20),
            "XYZ": np.arange(20.0),
            "DT": np.linspace(60, 90, 20),
        },
    )
    plot = WellLogPlot.quick(w)
    assert [t.curves for t in plot.tracks] == [
        ("GR",),
        ("RHOB", "NPHI"),
        ("ILD",),
        ("DT",),
        ("XYZ",),
    ]
    assert plot.tracks[1].limits["NPHI"] == (0.45, -0.15)  # reversed, by convention
    plot.build()


def test_quick_handles_leftovers_and_limits():
    w = Well(
        "Q",
        np.arange(5.0),
        {
            "A": np.arange(5.0),
            "B": np.arange(5.0),
            "GR": np.arange(5.0),
            "GR:1": np.arange(5.0),
        },
    )
    plot = WellLogPlot.quick(w)
    placed = [c for t in plot.tracks for c in t.curves]
    assert sorted(placed) == ["A", "B", "GR", "GR:1"]  # nothing is silently dropped
    assert WellLogPlot.quick(w, max_tracks=2).n_tracks == 2
    with pytest.raises(ValueError, match="no curves"):
        WellLogPlot.quick(Well("E", [1.0, 2.0], {}))


# ------------------------------------------------------------------- output


def test_save_png_pdf_svg_have_the_right_signatures(well, tmp_path):
    plot = WellLogPlot(well).add_track("GR").add_track("RHOB")
    png = plot.save(tmp_path / "log.png", dpi=80)
    pdf = plot.save(tmp_path / "log.pdf")
    svg = plot.save(tmp_path / "log.svg")
    assert png.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"
    assert pdf.read_bytes()[:5] == b"%PDF-"
    assert b"<svg" in svg.read_bytes()[:500]


def test_saved_png_has_the_expected_size_and_is_not_blank(well, tmp_path):
    plot = WellLogPlot(well, figsize=(5.0, 6.0)).add_track("GR").add_track("RHOB")
    path = plot.save(tmp_path / "log.png", dpi=100)
    img = mpimg.imread(path)
    assert img.shape[:2] == (600, 500)
    assert img[..., :3].std() > 0.02  # curves, text and frames were actually drawn
    assert (img[..., :3] < 0.2).any()
    assert (img[..., :3] > 0.9).any()


def test_higher_dpi_gives_a_larger_raster(well, tmp_path):
    plot = WellLogPlot(well, figsize=(4.0, 5.0)).add_track("GR")
    lo = mpimg.imread(plot.save(tmp_path / "a.png", dpi=50)).shape
    hi = mpimg.imread(plot.save(tmp_path / "b.png", dpi=150)).shape
    assert hi[0] == 3 * lo[0]
    assert hi[1] == 3 * lo[1]


def test_save_refuses_to_overwrite_and_validates_extension(well, tmp_path):
    plot = WellLogPlot(well).add_track("GR")
    p = tmp_path / "x.png"
    plot.save(p, dpi=40)
    first = p.read_bytes()
    with pytest.raises(FileExistsError, match="overwrite=True"):
        plot.save(p, dpi=40)
    assert p.read_bytes() == first
    plot.save(p, dpi=40, overwrite=True)
    with pytest.raises(ValueError, match="Cannot save"):
        plot.save(tmp_path / "x.unknownext")


def test_save_releases_the_figure(well, tmp_path):
    before = set(plt.get_fignums())
    WellLogPlot(well).add_track("GR").save(tmp_path / "a.png", dpi=40)
    assert set(plt.get_fignums()) == before
    fig = WellLogPlot(well).add_track("GR").build()
    assert fig.number in plt.get_fignums()  # build() leaves the figure open for you


def test_show_returns_the_figure_and_calls_pyplot_show(well, monkeypatch):
    calls = []
    monkeypatch.setattr(plt, "show", lambda *a, **k: calls.append(1))
    fig = WellLogPlot(well).add_track("GR").show()
    assert calls == [1]
    assert fig.axes


def test_save_figure_helper_with_any_figure(tmp_path):
    fig, _ = plt.subplots()
    out = save_figure(fig, tmp_path / "f.png", dpi=30)
    assert out.exists()
    with pytest.raises(FileExistsError):
        save_figure(fig, out)


def test_publication_style_is_applied_without_changing_global_rc(well):
    before = plt.rcParams["font.size"]
    fig = WellLogPlot(well).add_track("GR").build()
    assert plt.rcParams["font.size"] == before  # rc_context restored
    assert fig.axes[0].xaxis.label.get_size() == PUBLICATION_RC["axes.labelsize"]
    custom = WellLogPlot(well, rc={"axes.labelsize": 14}).add_track("GR").build()
    assert custom.axes[0].xaxis.label.get_size() == 14


def test_curve_info_units_appear_in_headers():
    w = Well(
        "U",
        np.arange(4.0),
        {"A": np.arange(4.0)},
        curve_info={"A": CurveInfo("A", "mV", "")},
    )
    ax = _axes(WellLogPlot(w).add_track("A").build())["track0:A"]
    assert ax.get_xlabel() == "A [mV]"
    w2 = Well("U", np.arange(4.0), {"B": np.arange(4.0)})
    assert _axes(WellLogPlot(w2).add_track("B").build())["track0:B"].get_xlabel() == "B"

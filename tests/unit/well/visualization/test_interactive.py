"""Tests for the optional interactive (Plotly) rendering."""

import numpy as np
import pytest

pytest.importorskip("plotly")

from geomatrix.exceptions import OptionalDependencyError
from geomatrix.well import Well
from geomatrix.well.visualization import WellLogPlot

nan = np.nan


def _plot(well):
    return (
        WellLogPlot(well)
        .add_track("GR", color="green")
        .add_track(
            "RHOB",
            "LIN",
            color={"LIN": "orange"},
            limits={"RHOB": (2.0, 3.0), "LIN": (3000.0, 1900.0)},
        )
        .add_track("LIN", width=2.0)
    )


def test_one_trace_per_curve_with_the_right_data(well):
    fig = _plot(well).to_plotly()
    assert [t.name for t in fig.data] == ["GR", "RHOB", "LIN", "LIN"]
    gr = fig.data[0]
    np.testing.assert_array_equal(np.asarray(gr.y, dtype=float), well.depth)
    expected = well.get_curve("GR").to_numpy()
    np.testing.assert_array_equal(
        np.isnan(np.asarray(gr.x, dtype=float)), np.isnan(expected)
    )
    assert gr.line.color == "green"
    assert fig.data[2].line.color == "orange"
    assert gr.connectgaps is False  # gaps stay gaps


def test_matches_the_matplotlib_decisions(well):
    plot = _plot(well)
    fig = plot.to_plotly()
    # same limits the Matplotlib track uses (shared curve_data)
    _, _, _, lims = plot.curve_data("RHOB", plot.tracks[1])
    assert tuple(fig.layout.xaxis2.range) == lims == (2.0, 3.0)
    # reversed limits stay reversed
    overlaid = [
        ax for ax in fig.layout if ax.startswith("xaxis") and fig.layout[ax].overlaying
    ]
    assert tuple(fig.layout[overlaid[0]].range) == (3000.0, 1900.0)


def test_shared_depth_axis_increases_downward(well):
    fig = _plot(well).to_plotly()
    for key in ("yaxis", "yaxis2", "yaxis3"):
        rng = tuple(fig.layout[key].range)
        assert rng == (well.base, well.top)  # base first -> top of the plot is shallow
    assert fig.layout.yaxis.title.text == "Depth [m]"


def test_track_widths_become_column_domains(well):
    fig = _plot(well).to_plotly()
    widths = [
        fig.layout[k].domain[1] - fig.layout[k].domain[0]
        for k in ("xaxis", "xaxis2", "xaxis3")
    ]
    np.testing.assert_allclose(np.array(widths) / widths[0], [1.0, 1.0, 2.0], rtol=1e-6)


def test_stacked_headers_use_overlaid_axes_inside_the_plot_area(well):
    fig = _plot(well).to_plotly()
    extra = [
        k for k in fig.layout if k.startswith("xaxis") and fig.layout[k].overlaying
    ]
    assert len(extra) == 1  # one second curve in one track
    ax = fig.layout[extra[0]]
    assert ax.overlaying == "x2"
    assert ax.side == "top"
    assert ax.anchor == "free"
    assert 0.0 <= ax.position <= 1.0  # plotly restricts positions to [0, 1]
    assert list(ax.domain) == list(fig.layout.xaxis2.domain)
    assert ax.title.font.color == "orange"
    assert fig.layout.yaxis.domain[1] < 1.0  # room reserved for the stacked header


def test_log_axes_use_log10_ranges():
    w = Well("R", np.arange(5.0), {"RT": [1.0, 10.0, 100.0, 1000.0, 10.0]})
    fig = WellLogPlot(w).add_track("RT", limits=(1.0, 1000.0)).to_plotly()
    assert fig.layout.xaxis.type == "log"
    assert tuple(fig.layout.xaxis.range) == (0.0, 3.0)
    assert fig.layout.xaxis.title.text == "RT"  # no unit given


def test_missing_intervals_become_grey_bands(well):
    fig = _plot(well).to_plotly()
    assert len(fig.layout.shapes) == 1
    shape = fig.layout.shapes[0]
    assert shape.y0 == pytest.approx(1004.75)
    assert shape.y1 == pytest.approx(1006.25)
    off = WellLogPlot(well, show_missing=False).add_track("GR").to_plotly()
    assert not off.layout.shapes


def test_isolated_points_get_markers():
    w = Well("I", np.arange(5.0), {"A": [1.0, nan, 5.0, nan, 2.0]})
    trace = WellLogPlot(w).add_track("A").to_plotly().data[0]
    sizes = np.asarray(trace.marker.size)
    assert sizes.tolist() == [4, 0, 4, 0, 4]


def test_depth_range_is_respected(well):
    fig = WellLogPlot(well, depth_range=(1010.0, 1020.0)).add_track("LIN").to_plotly()
    assert tuple(fig.layout.yaxis.range) == (1020.0, 1010.0)
    y = np.asarray(fig.data[0].y, dtype=float)
    assert y.min() >= 1009.5
    assert y.max() <= 1020.5


def test_save_html_writes_an_interactive_page(well, tmp_path):
    plot = _plot(well)
    path = plot.save(tmp_path / "log.html")
    text = path.read_text(encoding="utf-8")
    assert "<html" in text.lower()
    assert "plotly" in text.lower()
    with pytest.raises(FileExistsError, match="overwrite=True"):
        plot.save(path)
    plot.save(path, overwrite=True)


def test_to_plotly_does_not_modify_the_well_and_validates(well):
    snapshot = well.copy()
    _plot(well).to_plotly()
    assert well.equals(snapshot)
    with pytest.raises(ValueError, match="at least one track"):
        WellLogPlot(well).to_plotly()


def test_plotly_missing_gives_an_install_hint(well, monkeypatch):
    import sys

    monkeypatch.setitem(sys.modules, "plotly", None)
    monkeypatch.setitem(sys.modules, "plotly.graph_objects", None)
    with pytest.raises(OptionalDependencyError, match=r"geomatrix\[visualization\]"):
        _plot(well).to_plotly()

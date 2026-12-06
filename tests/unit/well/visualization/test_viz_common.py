"""Tests for the backend-independent visualisation helpers (no matplotlib needed)."""

import numpy as np
import pytest
from hypothesis import given
from hypothesis import strategies as st

from geomatrix.well.visualization import _common as c

nan = np.nan

# ------------------------------------------------------------------ depth window


def test_depth_window_defaults_to_the_data_extent():
    d = np.array([1000.0, 1001.0, 1005.0])
    assert c.depth_window(d, None, None) == (1000.0, 1005.0)
    assert c.depth_window(d, 1001.0, None) == (1001.0, 1005.0)
    assert c.depth_window(d, None, 1002.0) == (1000.0, 1002.0)


def test_depth_window_degenerate_is_widened():
    assert c.depth_window(np.array([5.0]), None, None) == (4.5, 5.5)
    assert c.depth_window(np.array([1.0, 2.0]), 1.5, 1.5) == (1.0, 2.0)


def test_depth_window_errors():
    with pytest.raises(ValueError, match="must not exceed"):
        c.depth_window(np.array([1.0, 2.0]), 5.0, 3.0)
    with pytest.raises(ValueError, match="no samples"):
        c.depth_window(np.array([]), None, None)
    assert c.depth_window(np.array([]), 10.0, 20.0) == (10.0, 20.0)  # explicit is fine


# --------------------------------------------------------------------- slicing


def test_plot_slice_sorts_copies_and_keeps_one_neighbour_each_side():
    depth = np.array([5.0, 1.0, 3.0, 2.0, 4.0])
    values = np.array([50.0, 10.0, 30.0, 20.0, 40.0])
    d, v = c.plot_slice(depth, values, 2.5, 3.5)
    assert d.tolist() == [2.0, 3.0, 4.0]
    assert v.tolist() == [20.0, 30.0, 40.0]
    assert depth.tolist() == [5.0, 1.0, 3.0, 2.0, 4.0]  # inputs untouched
    assert values.tolist() == [50.0, 10.0, 30.0, 20.0, 40.0]


def test_plot_slice_edges_and_empty_window():
    depth = np.arange(5.0)
    values = np.arange(5.0) * 10
    d, _ = c.plot_slice(depth, values, 0.0, 4.0)
    assert d.tolist() == [0.0, 1.0, 2.0, 3.0, 4.0]
    d2, v2 = c.plot_slice(depth, values, 100.0, 200.0)
    assert d2.size == 0
    assert v2.size == 0


def test_plot_slice_keeps_repeated_depths():
    d, v = c.plot_slice(
        np.array([1.0, 2.0, 2.0, 3.0]), np.array([1.0, 2.0, 3.0, 4.0]), 1.0, 3.0
    )
    assert d.tolist() == [1.0, 2.0, 2.0, 3.0]
    assert v.tolist() == [1.0, 2.0, 3.0, 4.0]  # stable order


# ------------------------------------------------------------- scale and limits


def test_auto_scale_is_log_only_for_positive_resistivity():
    pos = np.array([1.0, 10.0, 100.0])
    assert c.resolve_scale("auto", "RT", pos) == "log"
    assert c.resolve_scale("auto", "ILD", pos) == "log"
    assert c.resolve_scale("auto", "GR", pos) == "linear"
    assert c.resolve_scale("auto", "RT", np.array([-1.0, 10.0])) == "linear"
    assert c.resolve_scale("auto", "RT", np.array([nan, nan])) == "linear"
    assert c.resolve_scale("log", "GR", pos) == "log"
    assert c.resolve_scale("linear", "RT", pos) == "linear"
    with pytest.raises(ValueError, match="scale must be"):
        c.resolve_scale("cubic", "GR", pos)


def test_auto_limits_linear_pads_five_percent():
    lo, hi = c.auto_limits(np.array([0.0, 100.0, nan]), "linear")
    assert (lo, hi) == (-5.0, 105.0)


def test_auto_limits_degenerate_cases():
    assert c.auto_limits(np.array([5.0, 5.0]), "linear") == (4.75, 5.25)
    assert c.auto_limits(np.array([0.0, 0.0]), "linear") == (-1.0, 1.0)
    assert c.auto_limits(np.array([nan]), "linear") == (0.0, 1.0)
    assert c.auto_limits(np.array([]), "log") == (1.0, 10.0)
    assert c.auto_limits(np.array([-3.0, 0.0]), "log") == (1.0, 10.0)
    lo, hi = c.auto_limits(np.array([4.0, 4.0]), "log")
    assert (lo, hi) == (2.0, 8.0)


@given(
    values=st.lists(st.floats(-1e6, 1e6), min_size=1, max_size=40),
)
def test_property_auto_limits_always_contain_the_data(values):
    v = np.array(values)
    lo, hi = c.auto_limits(v, "linear")
    assert lo < hi
    assert lo <= v.min()
    assert hi >= v.max()


@given(values=st.lists(st.floats(1e-6, 1e6), min_size=1, max_size=40))
def test_property_log_limits_contain_positive_data(values):
    v = np.array(values)
    lo, hi = c.auto_limits(v, "log")
    assert 0 < lo < hi
    assert lo <= v.min() * (1 + 1e-12)
    assert hi >= v.max() * (1 - 1e-12)


# --------------------------------------------------------------- arguments


def test_per_curve_expansion():
    names = ("A", "B")
    assert c.per_curve(None, names, "x") == {"A": None, "B": None}
    assert c.per_curve("red", names, "color") == {"A": "red", "B": "red"}
    assert c.per_curve(["red", "blue"], names, "color") == {"A": "red", "B": "blue"}
    assert c.per_curve({"B": "blue"}, names, "color") == {"A": None, "B": "blue"}
    assert c.per_curve((0, 1), names, "limits", is_pair=True) == {
        "A": (0.0, 1.0),
        "B": (0.0, 1.0),
    }
    assert c.per_curve({"A": (0, 1)}, names, "limits", is_pair=True)["B"] is None


def test_per_curve_errors():
    with pytest.raises(ValueError, match=r"got 3 values for 2"):
        c.per_curve(["a", "b", "c"], ("A", "B"), "color")
    with pytest.raises(ValueError, match="not in this track"):
        c.per_curve({"Z": "red"}, ("A", "B"), "color")
    with pytest.raises(ValueError, match=r"\(low, high\) pair"):
        c.per_curve((1, 2, 3), ("A",), "limits", is_pair=True)


def test_default_styles_follow_log_conventions():
    assert c.default_color(0, "GR") == c.FAMILY_STYLES["GR"].color
    assert c.default_color(0, "gr:1") == c.FAMILY_STYLES["GR"].color
    assert c.default_color(2, "XYZ") == c.DEFAULT_COLORS[2]
    assert c.default_color(len(c.DEFAULT_COLORS), "XYZ") == c.DEFAULT_COLORS[0]  # wraps
    assert c.default_linestyle("NPHI") == "--"
    assert c.default_linestyle("GR") == "-"
    assert c.default_linestyle("XYZ") == "-"


def test_labels():
    assert c.curve_label("GR", "GAPI") == "GR [GAPI]"
    assert c.curve_label("LITH", "") == "LITH"
    assert c.depth_label("m") == "Depth [m]"
    assert c.depth_label("") == "Depth"


# ------------------------------------------------------------ gaps and markers


def test_missing_runs_spans_meet_the_neighbouring_samples():
    d = np.arange(8.0)
    miss = np.array([False, True, True, False, False, True, False, False])
    assert c.missing_runs(d, miss) == [(0.5, 2.5), (4.5, 5.5)]


def test_missing_runs_at_the_ends_and_when_nothing_is_missing():
    d = np.arange(5.0)
    assert c.missing_runs(d, np.array([True, True, False, False, False])) == [
        (0.0, 1.5)
    ]
    assert c.missing_runs(d, np.array([False, False, False, True, True])) == [
        (2.5, 4.0)
    ]
    assert c.missing_runs(d, np.zeros(5, dtype=bool)) == []
    assert c.missing_runs(np.array([]), np.array([], dtype=bool)) == []
    assert c.missing_runs(d, np.ones(5, dtype=bool)) == [(0.0, 4.0)]


def test_isolated_points_are_valid_samples_no_line_can_reach():
    v = np.array([1.0, nan, 2.0, nan, 3.0, 4.0, nan, 5.0])
    assert c.isolated_points(v).tolist() == [
        True,
        False,
        True,
        False,
        False,
        False,
        False,
        True,
    ]
    assert c.isolated_points(np.array([7.0])).tolist() == [True]
    assert not c.isolated_points(np.array([1.0, 2.0, 3.0])).any()
    assert not c.isolated_points(np.array([nan, nan])).any()

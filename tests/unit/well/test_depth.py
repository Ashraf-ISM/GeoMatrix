"""Tests for geomatrix.well.depth (pure NumPy depth algorithms)."""

import numpy as np
import pytest
from hypothesis import given
from hypothesis import strategies as st

from geomatrix.exceptions import InvalidDepthError
from geomatrix.well import depth as dp

# ------------------------------------------------------------------ sampling


def test_estimate_regular_step():
    assert dp.estimate_sampling_interval(np.arange(0, 10, 0.5)) == pytest.approx(0.5)


def test_estimate_step_median_is_robust_to_gap():
    d = [0.0, 0.5, 1.0, 1.5, 10.0]
    assert dp.estimate_sampling_interval(d) == 0.5
    assert dp.estimate_sampling_interval(d, "min") == 0.5
    assert dp.estimate_sampling_interval(d, "mean") == pytest.approx(10.0 / 4)


def test_estimate_step_ignores_order_and_repeats():
    assert dp.estimate_sampling_interval([2.0, 0.0, 1.0, 1.0, 3.0]) == 1.0


@pytest.mark.parametrize("d", [[], [5.0], [5.0, 5.0]])
def test_estimate_step_degenerate_is_nan(d):
    assert np.isnan(dp.estimate_sampling_interval(d))


def test_estimate_step_unknown_method():
    with pytest.raises(ValueError, match="Unknown method"):
        dp.estimate_sampling_interval([0.0, 1.0], "mode")  # type: ignore[arg-type]


def test_inspect_regular():
    info = dp.inspect_sampling(np.arange(100.0, 110.0, 0.25))
    assert info.is_regular
    assert info.step == pytest.approx(0.25)
    assert (info.top, info.base) == (100.0, 109.75)
    assert info.n_samples == 40
    assert info.n_duplicates == 0
    assert info.n_gaps == 0
    assert info.is_monotonic_increasing
    assert not info.is_monotonic_decreasing


def test_inspect_regular_tolerates_rounded_depths():
    # LAS depths are often printed with 4 decimals: a 0.1524 m step rounds
    # to 0.1524 +/- 5e-5, i.e. ~0.03 % jitter. This must still be "regular".
    d = np.round(1000.0 + 0.1524 * np.arange(500), 4)
    assert dp.inspect_sampling(d).is_regular


def test_inspect_irregular_and_gaps():
    d = [0.0, 1.0, 2.0, 3.0, 8.0, 9.0]
    info = dp.inspect_sampling(d)
    assert not info.is_regular
    assert info.step == 1.0
    assert info.step_max == 5.0
    assert info.n_gaps == 1


def test_inspect_duplicates_and_order():
    info = dp.inspect_sampling([1.0, 2.0, 2.0, 3.0])
    assert info.n_duplicates == 1
    assert info.is_monotonic_increasing
    assert info.step == 1.0  # computed from unique depths, no zero steps


def test_inspect_decreasing():
    info = dp.inspect_sampling([3.0, 2.0, 1.0])
    assert info.is_monotonic_decreasing
    assert not info.is_monotonic_increasing
    assert info.step == 1.0


def test_inspect_unsorted():
    info = dp.inspect_sampling([1.0, 3.0, 2.0])
    assert not info.is_monotonic_increasing
    assert not info.is_monotonic_decreasing


def test_inspect_empty_and_single():
    empty = dp.inspect_sampling([])
    assert empty.n_samples == 0
    assert np.isnan(empty.top)
    assert not empty.is_regular
    single = dp.inspect_sampling([4.0])
    assert (single.top, single.base) == (4.0, 4.0)
    assert np.isnan(single.step)
    assert not single.is_regular


def test_inspect_invalid_parameters():
    with pytest.raises(ValueError, match="rtol"):
        dp.inspect_sampling([0.0, 1.0], rtol=-1)
    with pytest.raises(ValueError, match="gap_factor"):
        dp.inspect_sampling([0.0, 1.0], gap_factor=1.0)


def test_sampling_info_to_dict():
    d = dp.inspect_sampling([0.0, 1.0, 2.0]).to_dict()
    assert d["n_samples"] == 3
    assert d["is_regular"] is True


# ---------------------------------------------------------------- duplicates


def test_duplicate_mask_flags_all_occurrences():
    mask = dp.duplicate_depth_mask([1.0, 2.0, 2.0, 3.0, 1.0])
    assert mask.tolist() == [True, True, True, False, True]


def test_duplicate_mask_empty():
    assert dp.duplicate_depth_mask([]).tolist() == []


def test_duplicate_values():
    out = dp.duplicate_depth_values([5.0, 1.0, 2.0, 2.0, 2.0, 5.0])
    assert out.tolist() == [2.0, 5.0]
    assert dp.duplicate_depth_values([1.0, 2.0]).size == 0


@given(st.lists(st.integers(0, 20), min_size=0, max_size=50))
def test_duplicate_mask_consistent_with_counts(values):
    d = np.array(values, dtype=float)
    mask = dp.duplicate_depth_mask(d)
    for i, v in enumerate(d):
        assert mask[i] == (np.sum(d == v) > 1)
    assert dp.duplicate_depth_values(d).size == np.unique(d[mask]).size


# ---------------------------------------------------------------------- grid


def test_regular_grid_exact_multiple_includes_stop():
    np.testing.assert_allclose(
        dp.make_regular_grid(0.0, 1.0, 0.25), [0, 0.25, 0.5, 0.75, 1.0]
    )


def test_regular_grid_stop_not_multiple():
    g = dp.make_regular_grid(0.0, 1.0, 0.3)
    np.testing.assert_allclose(g, [0.0, 0.3, 0.6, 0.9])


def test_regular_grid_no_accumulated_error():
    g = dp.make_regular_grid(1000.0, 1000.0 + 0.1 * 100000, 0.1)
    assert g.size == 100001
    assert g[-1] == pytest.approx(1000.0 + 0.1 * 100000, abs=1e-9)


def test_regular_grid_single_point():
    assert dp.make_regular_grid(5.0, 5.0, 1.0).tolist() == [5.0]


@pytest.mark.parametrize(
    ("start", "stop", "step"),
    [(0, 1, 0), (0, 1, -1), (1, 0, 1), (np.nan, 1, 1), (0, np.inf, 1)],
)
def test_regular_grid_invalid(start, stop, step):
    with pytest.raises(ValueError, match=r"finite|positive|smaller"):
        dp.make_regular_grid(start, stop, step)


# ------------------------------------------------------------- interpolation


def test_linear_reproduces_known_linear_trend_exactly():
    d = np.array([0.0, 1.0, 2.5, 4.0, 10.0])  # irregular on purpose
    y = 3.0 * d - 7.0
    z = np.linspace(0.0, 10.0, 57)
    out = dp.interpolate_curve(d, y, z)
    np.testing.assert_allclose(out, 3.0 * z - 7.0, atol=1e-12)


def test_linear_midpoints_known_values():
    out = dp.interpolate_curve([0.0, 1.0, 2.0], [0.0, 10.0, 20.0], [0.5, 1.5])
    assert out.tolist() == [5.0, 15.0]


def test_exact_nodes_are_returned_exactly():
    d = np.array([0.0, 0.1, 0.3, 0.7])
    y = np.array([1.0, 2.0, np.pi, 4.0])
    out = dp.interpolate_curve(d, y, d)
    np.testing.assert_array_equal(out, y)


def test_out_of_range_is_nan_not_extrapolated():
    out = dp.interpolate_curve([0.0, 1.0], [0.0, 1.0], [-0.1, 1.1, np.nan])
    assert np.isnan(out).all()


def test_nan_holes_are_not_bridged():
    d = np.arange(5.0)
    y = np.array([0.0, 1.0, np.nan, 3.0, 4.0])
    out = dp.interpolate_curve(d, y, [0.5, 1.5, 2.5, 3.5])
    assert out[0] == pytest.approx(0.5)
    assert np.isnan(out[1])
    assert np.isnan(out[2])
    assert out[3] == pytest.approx(3.5)


def test_exact_hit_next_to_nan_neighbour_is_valid():
    # sample at z == d[1] is valid even though d[2] is NaN
    out = dp.interpolate_curve([0.0, 1.0, 2.0], [0.0, 5.0, np.nan], [1.0, 2.0])
    assert out[0] == 5.0
    assert np.isnan(out[1])


def test_infinite_values_treated_as_missing():
    out = dp.interpolate_curve([0.0, 1.0, 2.0], [0.0, np.inf, 2.0], [0.5, 1.5, 2.0])
    assert np.isnan(out[0])
    assert np.isnan(out[1])
    assert out[2] == 2.0


def test_nearest_picks_closest_sample_and_ties_go_shallow():
    d = [0.0, 1.0, 2.0]
    y = [10.0, 20.0, 30.0]
    out = dp.interpolate_curve(d, y, [0.2, 0.8, 0.5, 1.6], method="nearest")
    assert out.tolist() == [10.0, 20.0, 10.0, 30.0]


def test_nearest_never_averages_discrete_codes():
    d = np.arange(6.0)
    codes = np.array([1, 1, 2, 2, 3, 3], dtype=float)
    out = dp.interpolate_curve(d, codes, np.linspace(0, 5, 41), method="nearest")
    assert set(np.unique(out)) <= {1.0, 2.0, 3.0}


def test_nearest_does_not_use_nan_sample():
    out = dp.interpolate_curve([0.0, 1.0], [np.nan, 1.0], [0.2], method="nearest")
    assert np.isnan(out[0])


def test_max_gap_blocks_wide_intervals_but_not_exact_hits():
    d = np.array([0.0, 1.0, 2.0, 12.0])
    y = np.array([0.0, 1.0, 2.0, 12.0])
    out = dp.interpolate_curve(d, y, [0.5, 7.0, 12.0, 2.0], max_gap=2.0)
    assert out[0] == pytest.approx(0.5)
    assert np.isnan(out[1])  # inside the 10 m gap
    assert out[2] == 12.0  # exact hit allowed
    assert out[3] == 2.0


def test_single_sample_and_empty():
    out = dp.interpolate_curve([5.0], [7.0], [5.0, 6.0])
    assert out[0] == 7.0
    assert np.isnan(out[1])
    assert dp.interpolate_curve([], [], [1.0]).tolist() == [
        pytest.approx(np.nan, nan_ok=True)
    ]
    assert dp.interpolate_curve([0.0, 1.0], [0.0, 1.0], []).size == 0


def test_target_order_is_preserved():
    out = dp.interpolate_curve([0.0, 10.0], [0.0, 100.0], [8.0, 2.0, 5.0])
    assert out.tolist() == [80.0, 20.0, 50.0]


def test_interpolate_rejects_unsorted_or_duplicate_depth():
    with pytest.raises(InvalidDepthError):
        dp.interpolate_curve([1.0, 0.0], [1.0, 0.0], [0.5])
    with pytest.raises(InvalidDepthError):
        dp.interpolate_curve([0.0, 0.0, 1.0], [1.0, 2.0, 3.0], [0.5])


def test_interpolate_validation_errors():
    with pytest.raises(ValueError, match="Unknown method"):
        dp.interpolate_curve([0.0, 1.0], [0.0, 1.0], [0.5], method="cubic")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="max_gap"):
        dp.interpolate_curve([0.0, 1.0], [0.0, 1.0], [0.5], max_gap=0.0)
    with pytest.raises(ValueError, match="equal length"):
        dp.interpolate_curve([0.0, 1.0], [0.0], [0.5])


def test_interpolate_does_not_modify_inputs():
    d = np.array([0.0, 1.0, 2.0])
    y = np.array([0.0, np.nan, 2.0])
    z = np.array([0.5, 1.5])
    dp.interpolate_curve(d, y, z)
    np.testing.assert_array_equal(d, [0.0, 1.0, 2.0])
    np.testing.assert_array_equal(y, [0.0, np.nan, 2.0])
    np.testing.assert_array_equal(z, [0.5, 1.5])


@given(
    slope=st.floats(-1e3, 1e3),
    intercept=st.floats(-1e3, 1e3),
    gaps=st.lists(st.floats(0.05, 20.0), min_size=2, max_size=30),
    frac=st.lists(st.floats(0.0, 1.0), min_size=1, max_size=20),
)
def test_property_linear_trend_is_exact_for_any_sampling(slope, intercept, gaps, frac):
    d = np.cumsum(gaps)
    y = slope * d + intercept
    z = d[0] + np.array(frac) * (d[-1] - d[0])
    out = dp.interpolate_curve(d, y, z)
    expected = slope * z + intercept
    scale = max(1.0, np.abs(expected).max())
    np.testing.assert_allclose(out, expected, atol=1e-9 * scale)


@given(st.lists(st.floats(-1e4, 1e4), min_size=2, max_size=40, unique=True))
def test_property_resampling_onto_own_depth_is_identity(depths):
    d = np.sort(np.array(depths))
    y = np.sin(d)
    out = dp.interpolate_curve(d, y, d)
    np.testing.assert_array_equal(out, y)


# ------------------------------------------------------- resolve_duplicates


def _dups():
    depth = np.array([2.0, 1.0, 2.0, 3.0, 2.0])
    curves = {"A": np.array([10.0, 1.0, np.nan, 3.0, 30.0])}
    return depth, curves


def test_resolve_mean_ignores_nan_and_sorts():
    depth, curves = _dups()
    d, c = dp.resolve_duplicates(depth, curves, "mean")
    assert d.tolist() == [1.0, 2.0, 3.0]
    assert c["A"].tolist() == [1.0, 20.0, 3.0]


def test_resolve_mean_all_nan_stays_nan():
    d, c = dp.resolve_duplicates(
        np.array([1.0, 1.0]), {"A": np.array([np.nan, np.nan])}, "mean"
    )
    assert d.tolist() == [1.0]
    assert np.isnan(c["A"][0])


def test_resolve_first_and_last_keep_whole_rows():
    depth, curves = _dups()
    d1, c1 = dp.resolve_duplicates(depth, curves, "first")
    assert d1.tolist() == [1.0, 2.0, 3.0]
    assert c1["A"].tolist() == [1.0, 10.0, 3.0]
    d2, c2 = dp.resolve_duplicates(depth, curves, "last")
    assert d2.tolist() == [1.0, 2.0, 3.0]
    assert c2["A"].tolist() == [1.0, 30.0, 3.0]


def test_resolve_does_not_modify_inputs():
    depth, curves = _dups()
    before = (depth.copy(), curves["A"].copy())
    dp.resolve_duplicates(depth, curves, "mean")
    np.testing.assert_array_equal(depth, before[0])
    np.testing.assert_array_equal(curves["A"], before[1])


def test_resolve_unknown_method():
    depth, curves = _dups()
    with pytest.raises(ValueError, match="Unknown method"):
        dp.resolve_duplicates(depth, curves, "median")  # type: ignore[arg-type]

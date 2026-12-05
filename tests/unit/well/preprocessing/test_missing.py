"""Tests for missing-data detection, reporting and constrained filling."""

import json

import numpy as np
import pandas as pd
import pytest
from hypothesis import given
from hypothesis import strategies as st

from geomatrix.exceptions import CurveNotFoundError, InvalidDepthError
from geomatrix.well import Well
from geomatrix.well.preprocessing import (
    fill_array,
    fill_missing,
    fillable_mask,
    find_missing_intervals,
    missing_mask,
    missing_percentage,
    missing_report,
)

nan = np.nan

# ------------------------------------------------------------------ detection


def test_missing_mask_treats_nan_and_inf_as_missing():
    m = missing_mask([1.0, nan, np.inf, -np.inf, 0.0])
    assert m.tolist() == [False, True, True, True, False]


def test_missing_percentage():
    assert missing_percentage([1.0, nan, 3.0, 4.0]) == 25.0
    assert missing_percentage([nan, nan]) == 100.0
    assert missing_percentage([1.0]) == 0.0
    assert np.isnan(missing_percentage([]))


def test_find_intervals_known_layout():
    d = np.arange(10.0)
    y = np.array([1, 2, nan, nan, 5, 6, 7, nan, 9, nan])
    iv = find_missing_intervals(d, y)
    assert len(iv) == 3
    first, second, third = iv.to_dict("records")
    assert (first["start_depth"], first["end_depth"], first["n_samples"]) == (2, 3, 2)
    assert (first["valid_above"], first["valid_below"], first["gap"]) == (1, 4, 3)
    assert first["thickness"] == 1
    assert not first["is_leading"]
    assert not first["is_trailing"]
    assert (second["n_samples"], second["gap"], second["thickness"]) == (1, 2, 0)
    assert third["is_trailing"]
    assert np.isnan(third["valid_below"])
    assert np.isnan(third["gap"])


def test_find_intervals_leading_and_all_missing():
    iv = find_missing_intervals([0.0, 1.0, 2.0], [nan, nan, 3.0])
    row = iv.iloc[0]
    assert row["is_leading"]
    assert not row["is_trailing"]
    assert np.isnan(row["valid_above"])
    allm = find_missing_intervals([0.0, 1.0], [nan, nan])
    assert allm.iloc[0]["is_leading"]
    assert allm.iloc[0]["is_trailing"]


def test_find_intervals_none_gives_empty_frame_with_columns():
    iv = find_missing_intervals([0.0, 1.0], [1.0, 2.0])
    assert len(iv) == 0
    assert "gap" in iv.columns


def test_find_intervals_counts_inf_as_missing():
    iv = find_missing_intervals([0.0, 1.0, 2.0], [1.0, np.inf, 3.0])
    assert iv.iloc[0]["n_samples"] == 1


def test_find_intervals_length_mismatch():
    with pytest.raises(ValueError, match="equal length"):
        find_missing_intervals([0.0, 1.0], [1.0])


# --------------------------------------------------------------- fill_array: linear


def test_linear_fill_reproduces_known_trend_exactly():
    d = np.array([0.0, 1.0, 2.5, 4.0, 5.0, 7.5, 10.0])  # irregular
    truth = 3.0 * d - 7.0
    y = truth.copy()
    y[[2, 3, 5]] = nan
    filled, mask = fill_array(d, y, max_gap=10.0)
    np.testing.assert_allclose(filled, truth, atol=1e-12)
    assert mask.tolist() == [False, False, True, True, False, True, False]


def test_valid_samples_are_never_changed():
    d = np.arange(8.0)
    y = np.array([1.0, nan, 3.0, 4.0, nan, nan, 7.0, 8.0])
    filled, mask = fill_array(d, y, max_gap=5.0)
    valid = np.isfinite(y)
    np.testing.assert_array_equal(filled[valid], y[valid])
    assert not mask[valid].any()


def test_fill_is_all_or_nothing_per_gap_for_linear():
    d = np.arange(12.0)
    y = np.array([0, nan, nan, 3, 4, nan, nan, nan, nan, nan, 10, 11.0])
    # gap spans: 3 (idx 0..3) and 6 (idx 4..10)
    filled, mask = fill_array(d, y, max_gap=4.0)
    assert mask.tolist() == [False, True, True, False, False] + [False] * 7
    assert np.isnan(filled[5:10]).all()
    _, mask_all = fill_array(d, y, max_gap=6.0)
    assert mask_all.sum() == 7


def test_gap_equal_to_max_gap_is_filled_despite_float_rounding():
    d = np.arange(11) * 0.1
    y = np.arange(11) * 1.0
    y[2:9] = nan
    gap = d[9] - d[1]  # not exactly 0.8 in floating point
    assert gap != 0.8 or True
    _, mask = fill_array(d, y, max_gap=0.8)
    assert mask.sum() == 7


def test_leading_and_trailing_gaps_are_never_extrapolated():
    d = np.arange(6.0)
    y = np.array([nan, nan, 2.0, 3.0, nan, nan])
    for method in ("linear", "nearest"):
        filled, mask = fill_array(d, y, method=method, max_gap=100.0)
        assert not mask.any()
        assert np.isnan(filled[[0, 1, 4, 5]]).all()


def test_all_missing_or_all_valid_unchanged():
    d = np.arange(3.0)
    assert not fill_array(d, [nan, nan, nan], max_gap=5.0)[1].any()
    assert not fill_array(d, [1.0, 2.0, 3.0], max_gap=5.0)[1].any()
    assert fill_array([], [], max_gap=5.0)[0].size == 0


def test_inf_is_replaced_when_fillable():
    filled, mask = fill_array([0.0, 1.0, 2.0], [0.0, np.inf, 2.0], max_gap=5.0)
    assert filled.tolist() == [0.0, 1.0, 2.0]
    assert mask.tolist() == [False, True, False]


# ----------------------------------------------------- fill_array: other methods


def test_nearest_picks_closer_sample_and_ties_go_to_the_sample_above():
    d = np.arange(5.0)
    y = np.array([10.0, nan, nan, nan, 50.0])
    filled, _ = fill_array(d, y, method="nearest", max_gap=10.0)
    assert filled.tolist() == [10.0, 10.0, 10.0, 50.0, 50.0]  # idx 2 is a tie -> above
    d2 = np.array([0.0, 1.0, 5.0])
    y2 = np.array([1.0, nan, 9.0])
    assert fill_array(d2, y2, method="nearest", max_gap=10.0)[0][1] == 1.0


def test_nearest_never_creates_new_values():
    d = np.arange(10.0)
    codes = np.array([1, nan, nan, 2, nan, 3, nan, nan, nan, 1.0])
    filled, _ = fill_array(d, codes, method="nearest", max_gap=10.0)
    assert set(np.unique(filled)) <= {1.0, 2.0, 3.0}


def test_ffill_and_bfill_respect_limit_like_pandas():
    d = np.arange(5.0)
    y = np.array([1.0, nan, nan, nan, 5.0])
    f, mf = fill_array(d, y, method="ffill", max_gap=2.0)
    assert f.tolist()[:4] == [1.0, 1.0, 1.0, pytest.approx(np.nan, nan_ok=True)]
    assert mf.tolist() == [False, True, True, False, False]
    b, mb = fill_array(d, y, method="bfill", max_gap=2.0)
    assert mb.tolist() == [False, False, True, True, False]
    assert b[2] == 5.0
    assert np.isnan(b[1])


def test_ffill_leaves_leading_nan_and_bfill_leaves_trailing_nan():
    d = np.arange(4.0)
    assert not fill_array(d, [nan, nan, 3.0, 4.0], method="ffill", max_gap=9.0)[1].any()
    assert not fill_array(d, [1.0, 2.0, nan, nan], method="bfill", max_gap=9.0)[1].any()
    assert (
        fill_array(d, [1.0, 2.0, nan, nan], method="ffill", max_gap=9.0)[1].sum() == 2
    )


# ------------------------------------------------------------ fill_array: guards


def test_refuses_to_fill_without_an_explicit_limit():
    with pytest.raises(ValueError, match="Refusing to fill"):
        fill_array([0.0, 1.0, 2.0], [0.0, nan, 2.0])


def test_allow_unlimited_must_be_explicit():
    filled, _ = fill_array([0.0, 1.0, 2.0], [0.0, nan, 2.0], allow_unlimited=True)
    assert filled.tolist() == [0.0, 1.0, 2.0]
    d = np.arange(100.0)
    y = np.full(100, nan)
    y[0], y[-1] = 0.0, 99.0
    assert fill_array(d, y, allow_unlimited=True)[1].sum() == 98


@pytest.mark.parametrize("bad", [0.0, -1.0, np.nan])
def test_non_positive_max_gap_rejected(bad):
    with pytest.raises(ValueError, match="positive"):
        fill_array([0.0, 1.0], [0.0, 1.0], max_gap=bad)


def test_unknown_method_and_unsorted_depth():
    with pytest.raises(ValueError, match="Unknown fill method"):
        fill_array([0.0, 1.0], [0.0, 1.0], method="cubic", max_gap=1.0)  # type: ignore[arg-type]
    with pytest.raises(InvalidDepthError):
        fill_array([1.0, 0.0], [0.0, nan], max_gap=1.0)
    with pytest.raises(ValueError, match="equal length"):
        fill_array([0.0, 1.0], [0.0], max_gap=1.0)


def test_fill_array_does_not_modify_inputs_and_is_deterministic():
    d = np.arange(6.0)
    y = np.array([0.0, nan, nan, 3.0, nan, 5.0])
    d0, y0 = d.copy(), y.copy()
    a = fill_array(d, y, max_gap=4.0)
    b = fill_array(d, y, max_gap=4.0)
    np.testing.assert_array_equal(d, d0)
    np.testing.assert_array_equal(y, y0)
    np.testing.assert_array_equal(a[0], b[0])
    np.testing.assert_array_equal(a[1], b[1])


@given(
    n=st.integers(2, 60),
    seed=st.integers(0, 2**32 - 1),
    p_missing=st.floats(0.0, 0.8),
    max_gap=st.floats(0.5, 30.0),
    method=st.sampled_from(["linear", "nearest", "ffill", "bfill"]),
)
def test_property_fill_invariants(n, seed, p_missing, max_gap, method):
    rng = np.random.default_rng(seed)
    d = np.cumsum(rng.uniform(0.1, 2.0, n))
    y = rng.normal(size=n)
    y[rng.random(n) < p_missing] = nan
    filled, mask = fill_array(d, y, method=method, max_gap=max_gap)
    valid = np.isfinite(y)
    # valid samples untouched, only missing ones may be filled
    np.testing.assert_array_equal(filled[valid], y[valid])
    assert not mask[valid].any()
    assert np.isfinite(filled[mask]).all()
    # nothing is filled that was not allowed
    idx = np.flatnonzero(mask)
    for i in idx:
        prev = np.flatnonzero(valid[:i])
        nxt = i + 1 + np.flatnonzero(valid[i + 1 :])
        if method in ("linear", "nearest"):
            assert prev.size
            assert nxt.size
            assert d[nxt[0]] - d[prev[-1]] <= max_gap * (1 + 1e-9)
        elif method == "ffill":
            assert d[i] - d[prev[-1]] <= max_gap * (1 + 1e-9)
        else:
            assert d[nxt[0]] - d[i] <= max_gap * (1 + 1e-9)
    # linear fill stays within the bracketing valid values
    if method == "linear" and idx.size:
        assert filled[mask].min() >= np.nanmin(y) - 1e-12
        assert filled[mask].max() <= np.nanmax(y) + 1e-12


# ---------------------------------------------------------------- Well level


@pytest.fixture
def gappy():
    depth = np.arange(10.0)
    return Well(
        "G",
        depth,
        {
            "GR": [1.0, nan, nan, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0],
            "RHOB": [2.0, 2.1, 2.2, 2.3, 2.4, 2.5, 2.6, 2.7, 2.8, 2.9],
            "NPHI": [0.1, 0.2, nan, nan, nan, nan, nan, nan, nan, 0.3],
        },
    )


def test_fill_missing_returns_new_well_and_leaves_input_alone(gappy):
    before = gappy.copy()
    out = fill_missing(gappy, max_gap=3.0)
    assert gappy.equals(before)
    assert out is not gappy
    assert out.get_curve("GR").tolist() == [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]
    assert out.get_curve("NPHI").isna().sum() == 7  # gap of 8 > 3: untouched
    assert out.get_curve("RHOB").tolist() == gappy.get_curve("RHOB").tolist()


def test_fill_missing_records_history_and_annotates_only_changed_curves(gappy):
    out = fill_missing(gappy, max_gap=3.0)
    step = out.history[-1]
    assert step.operation == "fill_missing"
    assert step.parameters["max_gap"] == 3.0
    assert step.parameters["method"] == {
        "GR": "linear",
        "RHOB": "linear",
        "NPHI": "linear",
    }
    assert "'GR': 2" in step.notes
    assert "gaps filled" in out.get_curve_info("GR").description
    assert "gaps filled" not in out.get_curve_info("RHOB").description
    assert "gaps filled" not in out.get_curve_info("NPHI").description
    json.dumps(step.to_dict())  # serialisable


def test_fill_missing_requires_limit_and_validates_arguments(gappy):
    with pytest.raises(ValueError, match="Refusing"):
        fill_missing(gappy)
    with pytest.raises(CurveNotFoundError):
        fill_missing(gappy, ["NOPE"], max_gap=2.0)
    with pytest.raises(ValueError, match="not being filled"):
        fill_missing(gappy, ["GR"], method={"NPHI": "nearest"}, max_gap=2.0)
    unsorted = Well("U", [2.0, 1.0], {"A": [1.0, nan]})
    with pytest.raises(InvalidDepthError):
        fill_missing(unsorted, max_gap=2.0)


def test_fill_missing_curve_selection_and_per_curve_methods(gappy):
    # GR's gap spans 3 depth units; NPHI is forward-filled up to 3 units away
    out = fill_missing(gappy, ["GR", "NPHI"], method={"NPHI": "ffill"}, max_gap=3.0)
    assert out.get_curve("GR").notna().all()
    assert out.get_curve("NPHI").tolist()[:5] == [0.1, 0.2, 0.2, 0.2, 0.2]
    assert out.get_curve("NPHI").isna().sum() == 4  # depths 5-8 stay missing


def test_fill_missing_suffix_keeps_originals(gappy):
    out = fill_missing(gappy, ["GR"], max_gap=3.0, suffix="_F")
    assert out.curves == [*gappy.curves, "GR_F"]
    assert out.get_curve("GR").isna().sum() == 2
    assert out.get_curve("GR_F").notna().all()
    assert out.get_curve_info("GR_F").unit == gappy.get_curve_info("GR").unit
    from geomatrix.exceptions import DuplicateCurveError

    with pytest.raises(DuplicateCurveError):
        fill_missing(out, ["GR"], max_gap=3.0, suffix="_F")


def test_fill_is_reproducible(gappy):
    a = fill_missing(gappy, max_gap=3.0)
    b = fill_missing(gappy, max_gap=3.0)
    assert a.equals(b)


def test_fillable_mask_is_a_dry_run_matching_the_fill(gappy):
    masks = fillable_mask(gappy, max_gap=3.0)
    assert isinstance(masks, pd.DataFrame)
    assert masks.index.name == "DEPT"
    out = fill_missing(gappy, max_gap=3.0)
    for c in gappy.curves:
        changed = (
            gappy.get_curve(c).isna().to_numpy() & out.get_curve(c).notna().to_numpy()
        )
        np.testing.assert_array_equal(masks[c].to_numpy(), changed)


def test_well_method_delegates(gappy):
    assert gappy.fill_missing(max_gap=3.0).equals(fill_missing(gappy, max_gap=3.0))
    assert gappy.missing_report().curves.equals(missing_report(gappy).curves)


# --------------------------------------------------------------------- report


def test_missing_report_values(gappy):
    rep = missing_report(gappy)
    c = rep.curves
    assert c.loc["GR", "n_missing"] == 2
    assert c.loc["GR", "pct_missing"] == 20.0
    assert c.loc["GR", "n_intervals"] == 1
    assert c.loc["GR", "longest_interval_samples"] == 2
    assert c.loc["GR", "largest_gap"] == 3.0
    assert c.loc["RHOB", "n_intervals"] == 0
    assert c.loc["RHOB", "longest_interval_samples"] == 0
    assert np.isnan(c.loc["RHOB", "largest_gap"])
    assert c.loc["NPHI", "n_missing"] == 7
    assert c.loc["NPHI", "first_valid_depth"] == 0.0
    assert c.loc["NPHI", "last_valid_depth"] == 9.0
    assert list(rep.intervals["curve"]) == ["GR", "NPHI"]
    assert "GR" in str(rep)


def test_missing_report_subset_and_all_missing_curve():
    w = Well("W", [0.0, 1.0], {"A": [nan, nan], "B": [1.0, 2.0]})
    rep = missing_report(w, "A")
    assert list(rep.curves.index) == ["A"]
    assert np.isnan(rep.curves.loc["A", "first_valid_depth"])
    assert rep.curves.loc["A", "n_leading"] == 1
    assert rep.curves.loc["A", "n_trailing"] == 1
    with pytest.raises(CurveNotFoundError):
        missing_report(w, ["Z"])


def test_missing_report_is_strictly_json_serialisable(gappy):
    text = json.dumps(missing_report(gappy).to_dict(), allow_nan=False)
    back = json.loads(text)
    assert back["well_name"] == "G"
    assert back["curves"][0]["curve"] == "GR"

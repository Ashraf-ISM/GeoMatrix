"""Tests for outlier detection and masking."""

import json

import numpy as np
import pytest
from hypothesis import given
from hypothesis import strategies as st

from geomatrix.exceptions import CurveNotFoundError, WellDataError
from geomatrix.well import OutlierResult, Well
from geomatrix.well.preprocessing import (
    detect_outliers,
    iqr_outliers,
    mask_outliers,
    modified_zscore_outliers,
    range_outliers,
    rolling_outliers,
    zscore_outliers,
)

nan = np.nan

# --------------------------------------------------------------------- z-score


def test_zscore_threshold_boundary_is_known_analytically():
    # nine 1s and one 100: z of the 100 is (n-1)/sqrt(n) = 9/sqrt(10) = 2.846
    y = [1.0] * 9 + [100.0]
    assert zscore_outliers(y, threshold=2.5)[-1]
    assert not zscore_outliers(y, threshold=3.0).any()  # masked by its own inflation


def test_zscore_ignores_missing_and_degenerate_cases():
    y = np.array([1.0] * 9 + [100.0, nan, np.inf])
    flags = zscore_outliers(y, threshold=2.5)
    assert flags[9]
    assert not flags[10]
    assert not flags[11]
    assert not zscore_outliers([5.0, 5.0, 5.0]).any()  # constant
    assert not zscore_outliers([5.0]).any()
    assert not zscore_outliers([nan, nan]).any()
    assert zscore_outliers([]).size == 0


def test_zscore_is_invariant_to_positive_affine_transforms():
    rng = np.random.default_rng(0)
    y = rng.normal(size=200)
    y[7] = 9.0
    a = zscore_outliers(y)
    b = zscore_outliers(3.5 * y - 120.0)
    np.testing.assert_array_equal(a, b)


@pytest.mark.parametrize("bad", [0.0, -1.0])
def test_threshold_validation(bad):
    for f in (zscore_outliers, modified_zscore_outliers):
        with pytest.raises(ValueError, match="threshold must be positive"):
            f([1.0, 2.0], bad)
    with pytest.raises(ValueError, match="k must be positive"):
        iqr_outliers([1.0, 2.0], bad)


# --------------------------------------------------------------- modified z-score


def test_modified_zscore_hand_computed():
    # median 10.5, MAD 0.5 -> M(95) = 0.6745*84.5/0.5 = 114.0 ; M(12) = 2.0
    y = [10.0, 11.0, 9.0, 10.0, 12.0, 11.0, 10.0, 95.0]
    flags = modified_zscore_outliers(y)
    assert flags.tolist() == [False] * 7 + [True]
    assert not modified_zscore_outliers(y, threshold=200.0).any()
    # lowering the threshold below 2.0 also catches the 12
    assert modified_zscore_outliers(y, threshold=1.5)[4]


def test_modified_zscore_is_not_masked_by_the_outliers_themselves():
    y = [1.0, 2.0, 1.5, 1.2, 1.8, 1.4, 1.6, 90.0, 95.0, 100.0]
    assert modified_zscore_outliers(y)[-3:].all()  # the plain z-score misses these
    assert not zscore_outliers(y).any()


def test_modified_zscore_mad_zero_falls_back_to_mean_absolute_deviation():
    y = [5.0] * 8 + [20.0, 5.0]
    flags = modified_zscore_outliers(y)
    assert flags.tolist() == [False] * 8 + [True, False]
    assert not modified_zscore_outliers([5.0] * 6).any()


def test_modified_zscore_edge_cases():
    assert not modified_zscore_outliers([1.0]).any()
    assert not modified_zscore_outliers([nan, nan, nan]).any()


# ------------------------------------------------------------------------- IQR


def test_iqr_known_fences():
    # q1 = 3.25, q3 = 7.75, IQR = 4.5 -> fences [-3.5, 14.5]
    y = [1.0, 2, 3, 4, 5, 6, 7, 8, 9, 50]
    flags = iqr_outliers(y)
    assert flags.tolist() == [False] * 9 + [True]
    # 11 values: q1 = 3.5, q3 = 8.5, IQR = 5 -> upper fences 16.0 (k=1.5), 23.5 (k=3)
    y2 = [1.0, 2, 3, 4, 5, 6, 7, 8, 9, 14.0, 17.0]
    assert iqr_outliers(y2, k=1.5).tolist() == [False] * 10 + [True]
    assert not iqr_outliers(y2, k=3.0).any()


def test_iqr_zero_spread_flags_everything_else_as_documented():
    flags = iqr_outliers([0.0] * 8 + [1.0, 0.0])
    assert flags.tolist() == [False] * 8 + [True, False]


def test_iqr_ignores_missing():
    y = [1.0, 2, 3, 4, 5, 6, 7, 8, 9, 50, nan]
    assert not iqr_outliers(y)[-1]


# ------------------------------------------------------------------------ range


def test_range_flags_strictly_outside():
    flags = range_outliers([-5.0, 0.0, 10.0, 500.0, 600.0], lower=0.0, upper=500.0)
    assert flags.tolist() == [True, False, False, False, True]
    assert range_outliers([1.0, 9.0], upper=5.0).tolist() == [False, True]
    assert range_outliers([1.0, 9.0], lower=5.0).tolist() == [True, False]
    assert not range_outliers([nan, np.inf], lower=0, upper=1).any()


def test_range_validation():
    with pytest.raises(ValueError, match="at least one"):
        range_outliers([1.0])
    with pytest.raises(ValueError, match="must not exceed"):
        range_outliers([1.0], lower=5.0, upper=1.0)


# ---------------------------------------------------------------------- rolling


def _smooth_with_spike(n=60, at=30, size=5.0):
    y = np.sin(np.linspace(0, 6, n))
    y[at] += size
    return y


def test_rolling_finds_the_spike_and_only_the_spike():
    y = _smooth_with_spike()
    assert np.flatnonzero(rolling_outliers(y, window=7)).tolist() == [30]


def test_rolling_does_not_flag_a_smooth_trend_or_ramp():
    ramp = np.linspace(0, 100, 200)
    assert not rolling_outliers(ramp, window=11).any()
    sine = np.sin(np.linspace(0, 20, 400))
    assert not rolling_outliers(sine, window=11).any()


def test_rolling_mean_statistic():
    y = _smooth_with_spike()
    assert 30 in np.flatnonzero(
        rolling_outliers(y, window=9, statistic="mean", threshold=2.5)
    )


def test_rolling_flat_window_never_flags_and_nan_holes_are_handled():
    y = np.zeros(30)
    y[15] = 1.0  # flat neighbourhood: scale is 0 -> documented as not flagged
    assert not rolling_outliers(y, window=7).any()
    z = _smooth_with_spike()
    z[10:14] = nan
    flags = rolling_outliers(z, window=7)
    assert not flags[10:14].any()
    assert flags[30]


def test_rolling_spike_exactly_at_chunk_boundaries():
    # window 1001 -> chunk of 1998 rows; plant spikes on both sides of the seam
    n = 5000
    y = 0.001 * np.sin(np.arange(n) / 50.0)
    seams = [1997, 1998, 3995]
    y[seams] += 10.0
    flags = rolling_outliers(y, window=1001, threshold=5.0)
    assert set(np.flatnonzero(flags)) == set(seams)


def test_rolling_validation_and_edges():
    with pytest.raises(ValueError, match="odd integer"):
        rolling_outliers([1.0] * 10, window=4)
    with pytest.raises(ValueError, match="odd integer"):
        rolling_outliers([1.0] * 10, window=1)
    with pytest.raises(ValueError, match="statistic"):
        rolling_outliers([1.0] * 10, statistic="mode")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="min_periods"):
        rolling_outliers([1.0] * 10, min_periods=0)
    assert rolling_outliers([]).size == 0
    assert not rolling_outliers([nan] * 12).any()


# ------------------------------------------------------------------ properties


@given(
    seed=st.integers(0, 2**32 - 1),
    method=st.sampled_from(["zscore", "modified_zscore", "iqr", "rolling"]),
    p_missing=st.floats(0.0, 0.6),
)
def test_property_flags_never_touch_missing_samples(seed, method, p_missing):
    rng = np.random.default_rng(seed)
    y = rng.standard_cauchy(80)
    y[rng.random(80) < p_missing] = nan
    func = {
        "zscore": zscore_outliers,
        "modified_zscore": modified_zscore_outliers,
        "iqr": iqr_outliers,
        "rolling": rolling_outliers,
    }[method]
    flags = func(y)
    assert flags.dtype == bool
    assert not flags[~np.isfinite(y)].any()


@given(
    seed=st.integers(0, 2**32 - 1),
    scale=st.floats(0.1, 100.0),
    shift=st.floats(-1000.0, 1000.0),
)
def test_property_robust_detectors_are_affine_invariant(seed, scale, shift):
    rng = np.random.default_rng(seed)
    y = rng.normal(size=60)
    y[3] = 15.0
    for f in (modified_zscore_outliers, iqr_outliers):
        np.testing.assert_array_equal(f(y), f(scale * y + shift))


# --------------------------------------------------------------------- Well level


@pytest.fixture
def spiky():
    depth = 1000.0 + 0.5 * np.arange(40)
    gr = 60.0 + 5.0 * np.sin(np.arange(40) / 3.0)
    gr[12] = 400.0
    gr[25] = -30.0
    rhob = np.full(40, 2.4) + 0.01 * np.cos(np.arange(40))
    return Well("S", depth, {"GR": gr, "RHOB": rhob})


def test_detect_changes_nothing_and_reports_flags(spiky):
    before = spiky.copy()
    res = detect_outliers(spiky, "modified_zscore")
    assert spiky.equals(before)
    assert isinstance(res, OutlierResult)
    assert res.curves == ["GR", "RHOB"]
    assert res.n_flagged("GR") == 2
    assert res.n_flagged("RHOB") == 0
    np.testing.assert_allclose(res.flagged_depths("GR"), [1006.0, 1012.5])
    summ = res.summary()
    assert summ.loc["GR", "n_flagged"] == 2
    assert summ.loc["GR", "pct_flagged"] == pytest.approx(5.0)
    df = res.to_dataframe()
    assert df.shape == (40, 2)
    assert df["GR"].sum() == 2
    assert "modified_zscore" in str(res)


def test_flags_are_read_only(spiky):
    res = detect_outliers(spiky, "iqr")
    with pytest.raises(ValueError, match="read-only"):
        res.flags["GR"][0] = True
    with pytest.raises(ValueError, match="read-only"):
        res.depth[0] = 0.0


def test_detect_curve_selection_and_method_params(spiky):
    res = detect_outliers(spiky, "zscore", "GR", threshold=2.0)
    assert res.curves == ["GR"]
    assert res.params == {"threshold": 2.0}
    res2 = detect_outliers(spiky, "rolling", window=7, threshold=3.0)
    assert res2.n_flagged("GR") >= 1


def test_detect_range_with_global_and_per_curve_limits(spiky):
    glob = detect_outliers(spiky, "range", lower=0.0, upper=300.0)
    assert glob.n_flagged("GR") == 2
    per = detect_outliers(
        spiky, "range", limits={"GR": (0.0, 300.0), "RHOB": (2.0, 2.5)}
    )
    assert per.curves == ["GR", "RHOB"]
    assert per.n_flagged("RHOB") == 0
    assert per.params["limits"]["GR"] == [0.0, 300.0]
    with pytest.raises(ValueError, match="No limits"):
        detect_outliers(spiky, "range", ["GR"], limits={"GR": (None, None)})


def test_detect_validation(spiky):
    with pytest.raises(ValueError, match="Unknown outlier method"):
        detect_outliers(spiky, "magic")  # type: ignore[arg-type]
    with pytest.raises(TypeError, match=r"not accepted.*allowed"):
        detect_outliers(spiky, "iqr", threshold=3.0)
    with pytest.raises(CurveNotFoundError):
        detect_outliers(spiky, "iqr", ["NOPE"])


def test_result_to_dict_is_json_serialisable(spiky):
    res = detect_outliers(spiky, "range", limits={"GR": (0.0, 300.0)})
    d = json.loads(json.dumps(res.to_dict(), allow_nan=False))
    assert d["method"] == "range"
    assert d["summary"][0]["curve"] == "GR"


def test_mask_sets_flagged_samples_to_nan_and_records_history(spiky):
    res = detect_outliers(spiky, "modified_zscore")
    masked = mask_outliers(spiky, res)
    gr = masked.get_curve("GR").to_numpy()
    assert np.isnan(gr[[12, 25]]).all()
    assert np.isfinite(np.delete(gr, [12, 25])).all()
    assert spiky.get_curve("GR").iloc[12] == 400.0  # original untouched
    step = masked.history[-1]
    assert step.operation == "mask_outliers"
    assert step.parameters["method"] == "modified_zscore"
    assert "'GR': 2" in step.notes
    assert "outliers masked" in masked.get_curve_info("GR").description
    assert "outliers masked" not in masked.get_curve_info("RHOB").description


def test_mask_accepts_edited_mapping_and_restricts_curves(spiky):
    r1 = detect_outliers(spiky, "iqr")
    r2 = detect_outliers(spiky, "range", lower=0.0, upper=300.0)
    both = {"GR": r1.flags["GR"] & r2.flags["GR"]}
    masked = mask_outliers(spiky, both)
    assert masked.get_curve("GR").isna().sum() == int(both["GR"].sum())
    only = mask_outliers(spiky, r2, curves="GR")
    assert only.get_curve("GR").isna().sum() == 2


def test_mask_suffix_and_existing_nan_not_double_counted(spiky):
    pre = Well(
        "P",
        spiky.depth,
        {"GR": np.where(np.arange(40) == 12, nan, spiky.get_curve("GR"))},
    )
    flags = np.zeros(40, dtype=bool)
    flags[[12, 25]] = True
    out = mask_outliers(pre, {"GR": flags}, suffix="_M")
    assert out.curves == ["GR", "GR_M"]
    assert "'GR': 1" in out.history[-1].notes  # sample 12 was already missing
    assert out.get_curve("GR").isna().sum() == 1  # original kept


def test_mask_rejects_foreign_flags_and_bad_shapes(spiky):
    res = detect_outliers(spiky, "iqr")
    other = Well("O", spiky.depth + 1.0, {"GR": spiky.get_curve("GR").to_numpy()})
    with pytest.raises(WellDataError, match="different depth axis"):
        mask_outliers(other, res)
    with pytest.raises(WellDataError, match="shape"):
        mask_outliers(spiky, {"GR": [True, False]})
    only_gr = {"GR": np.zeros(40, dtype=bool)}
    with pytest.raises(
        WellDataError, match=r"No flags provided for curve\(s\) \['RHOB'\]"
    ):
        mask_outliers(spiky, only_gr, curves=["GR", "RHOB"])
    with pytest.raises(CurveNotFoundError):
        mask_outliers(spiky, {"NOPE": np.zeros(40, bool)})


def test_well_methods_delegate(spiky):
    res = spiky.detect_outliers("modified_zscore")
    assert res.n_flagged("GR") == 2
    assert spiky.mask_outliers(res).get_curve("GR").isna().sum() == 2


def test_detect_then_mask_then_fill_workflow(spiky):
    res = spiky.detect_outliers("modified_zscore")
    clean = spiky.mask_outliers(res).fill_missing(max_gap=1.5)
    assert clean.get_curve("GR").notna().all()
    # filled values are interpolations of the neighbours, far from the spike
    assert abs(clean.get_curve("GR").iloc[12] - 60.0) < 10.0
    assert [s.operation for s in clean.history] == ["mask_outliers", "fill_missing"]

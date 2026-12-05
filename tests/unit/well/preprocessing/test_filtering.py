"""Tests for smoothing and low-pass filtering."""

import numpy as np
import pytest
from hypothesis import given
from hypothesis import strategies as st

from geomatrix.exceptions import DuplicateCurveError, InvalidDepthError
from geomatrix.well import Well
from geomatrix.well.preprocessing import (
    gaussian_smooth,
    lowpass_filter,
    median_filter,
    moving_average,
    savgol_smooth,
    smooth_curves,
)

nan = np.nan

# --------------------------------------------------------------- moving average


def test_moving_average_known_values():
    out = moving_average([0.0, 0.0, 3.0, 0.0, 0.0], window=3)
    assert out.tolist() == [0.0, 1.0, 1.0, 1.0, 0.0]


def test_moving_average_preserves_constant_and_linear_trend_in_the_interior():
    assert np.allclose(moving_average(np.full(20, 7.0), 5), 7.0)
    x = np.arange(30.0)
    out = moving_average(x, 5)
    np.testing.assert_allclose(out[2:-2], x[2:-2])  # symmetric kernel keeps linear


def test_moving_average_window_one_is_identity():
    x = np.array([1.0, 5.0, 2.0])
    np.testing.assert_array_equal(moving_average(x, 1), x)


@pytest.mark.parametrize("bad", [0, 2, 4, -3])
def test_even_or_small_windows_rejected(bad):
    for f in (moving_average, median_filter):
        with pytest.raises(ValueError, match="odd integer"):
            f([1.0, 2.0, 3.0], bad)


# ---------------------------------------------------------------- no leakage


def test_filter_never_leaks_across_a_gap_and_preserves_the_gap():
    y = np.array([1.0] * 10 + [nan] + [1000.0] * 10)
    for out in (
        moving_average(y, 5),
        median_filter(y, 5),
        gaussian_smooth(y, 1.0),
        savgol_smooth(y, 5, 2),
    ):
        assert np.isnan(out[10])
        np.testing.assert_allclose(out[:10], 1.0, atol=1e-9)
        np.testing.assert_allclose(out[11:], 1000.0, atol=1e-9)


def test_non_finite_input_samples_keep_their_value():
    y = np.array([1.0, 2.0, np.inf, 4.0, 5.0, 6.0, 7.0])
    out = moving_average(y, 3)
    assert out[2] == np.inf
    assert np.isfinite(out[[0, 1]]).all()


def test_short_runs_are_kept_or_set_to_nan_by_choice():
    y = np.array([1.0, 2.0, 3.0, nan, 10.0, 20.0, nan, 5.0, 5.0, 5.0, 5.0, 5.0])
    keep = moving_average(y, 5)
    np.testing.assert_array_equal(keep[:3], y[:3])  # runs shorter than 5 unchanged
    np.testing.assert_array_equal(keep[4:6], y[4:6])
    drop = moving_average(y, 5, short_segments="nan")
    assert np.isnan(drop[[0, 1, 2, 4, 5]]).all()
    assert np.isfinite(drop[7:]).all()
    with pytest.raises(ValueError, match="short_segments"):
        moving_average(y, 5, short_segments="x")  # type: ignore[arg-type]


def test_filters_do_not_modify_their_input():
    y = np.array([1.0, nan, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0])
    y0 = y.copy()
    for f in (
        lambda v: moving_average(v, 3),
        lambda v: median_filter(v, 3),
        lambda v: gaussian_smooth(v, 0.7),
        lambda v: savgol_smooth(v, 5, 2),
    ):
        f(y)
        np.testing.assert_array_equal(y, y0)


# ----------------------------------------------------------------------- median


def test_median_removes_isolated_spike():
    assert median_filter([1.0, 1.0, 9.0, 1.0, 1.0], 3).tolist() == [1.0] * 5


def test_median_keeps_a_sharp_step_exactly_in_place():
    step = np.r_[np.zeros(10), np.ones(10)]
    np.testing.assert_array_equal(median_filter(step, 5), step)
    # ... whereas a moving average blurs it
    assert not np.array_equal(moving_average(step, 5), step)


def test_median_deletes_features_narrower_than_half_the_window():
    y = np.zeros(21)
    y[10] = 5.0  # a 1-sample bed
    assert (median_filter(y, 5) == 0).all()
    y[10:13] = 5.0  # a 3-sample bed survives a 5-sample window
    assert median_filter(y, 5)[11] == 5.0


def test_median_passes_monotonic_sequences_unchanged():
    x = np.cumsum(np.random.default_rng(0).uniform(0.1, 1.0, 40))
    np.testing.assert_array_equal(median_filter(x, 7), x)


# --------------------------------------------------------------------- gaussian


def test_gaussian_preserves_constants_and_validates_sigma():
    np.testing.assert_allclose(gaussian_smooth(np.full(30, 5.0), 1.5), 5.0, atol=1e-12)
    for bad in (0.0, -1.0, np.nan):
        with pytest.raises(ValueError, match="sigma must be positive"):
            gaussian_smooth([1.0] * 20, bad)


def test_gaussian_impulse_response_has_the_expected_shape():
    sigma = 2.0
    imp = np.zeros(101)
    imp[50] = 1.0
    h = gaussian_smooth(imp, sigma)
    j = np.arange(101) - 50
    assert h.sum() == pytest.approx(1.0, abs=1e-12)  # unit gain
    assert h[50] == pytest.approx(1 / (sigma * np.sqrt(2 * np.pi)), rel=1e-2)
    variance = float((j**2 * h).sum())
    assert variance == pytest.approx(sigma**2, rel=3e-2)
    assert (h >= 0).all()  # no overshoot, no ringing
    np.testing.assert_allclose(h, h[::-1], atol=1e-15)  # symmetric


def test_gaussian_attenuates_thin_beds_roughly_in_proportion():
    thin = np.zeros(201)
    thin[100] = 1.0
    wide = np.zeros(201)
    wide[90:111] = 1.0
    assert gaussian_smooth(thin, 3.0).max() < 0.15
    assert gaussian_smooth(wide, 3.0).max() > 0.97


# ------------------------------------------------------------------ Savitzky-Golay


def test_savgol_reproduces_polynomials_up_to_its_order_exactly_even_at_the_ends():
    x = np.arange(25.0)
    for coeffs, order in (
        ([3.0, -2.0], 1),
        ([1.0, 0.5, -0.1], 2),
        ([2.0, -1.0, 0.3, 0.02], 3),
    ):
        y = np.polyval(coeffs[::-1], x)
        out = savgol_smooth(y, window=7, polyorder=order)
        np.testing.assert_allclose(out, y, atol=1e-8)


def test_savgol_keeps_peak_height_better_than_moving_average():
    x = np.linspace(-3, 3, 121)
    peak = np.exp(-(x**2) / 0.5)
    sg = savgol_smooth(peak, window=11, polyorder=3)
    ma = moving_average(peak, 11)
    assert abs(sg.max() - peak.max()) < abs(ma.max() - peak.max())


def test_savgol_reduces_noise():
    rng = np.random.default_rng(1)
    t = np.linspace(0, 4 * np.pi, 400)
    clean = np.sin(t)
    noisy = clean + rng.normal(0, 0.2, t.size)
    out = savgol_smooth(noisy, window=21, polyorder=3)
    assert np.sqrt(np.mean((out - clean) ** 2)) < 0.5 * np.sqrt(
        np.mean((noisy - clean) ** 2)
    )


def test_savgol_validation():
    with pytest.raises(ValueError, match="odd integer"):
        savgol_smooth([1.0] * 10, window=4)
    with pytest.raises(ValueError, match="odd integer"):
        savgol_smooth([1.0] * 10, window=1)
    with pytest.raises(ValueError, match="polyorder"):
        savgol_smooth([1.0] * 10, window=5, polyorder=5)
    with pytest.raises(ValueError, match="polyorder"):
        savgol_smooth([1.0] * 10, window=5, polyorder=-1)


# ---------------------------------------------------------------------- low-pass


def _sine(freq, step=0.1, n=2000):
    t = np.arange(n) * step
    return t, np.sin(2 * np.pi * freq * t)


def test_lowpass_passes_slow_and_removes_fast_oscillations():
    step, fc = 0.1, 1.0
    _, slow = _sine(0.05, step)  # wavelength 20 m, far below the cutoff
    _, fast = _sine(4.0, step)  # 4 cycles/m, 4x the cutoff
    out_slow = lowpass_filter(slow, fc, step)
    out_fast = lowpass_filter(fast, fc, step)
    np.testing.assert_allclose(out_slow[200:-200], slow[200:-200], atol=1e-3)
    # filtfilt squares |H|^2 = 1/(1+(f/fc)^(2n)) -> 1/(1+4^8) ~ 1.5e-5 for order 4
    assert np.abs(out_fast[200:-200]).max() < 1e-3


def test_lowpass_gain_at_the_cutoff_matches_the_squared_butterworth_response():
    step, fc = 0.1, 0.8
    _, y = _sine(fc, step, n=4000)
    out = lowpass_filter(y, fc, step, order=4)
    amp = np.abs(out[500:-500]).max()
    # forward-backward gain at fc is |H|^2 = 1/(1+1) = 0.5 (the digital design is
    # bilinear-warped, so allow a few percent)
    assert amp == pytest.approx(0.5, rel=0.05)


def test_lowpass_is_zero_phase_no_depth_shift():
    step = 0.1
    t = np.arange(3000) * step
    y = np.sin(2 * np.pi * 0.1 * t) + 0.3 * np.sin(2 * np.pi * 3.0 * t)
    out = lowpass_filter(y, 0.5, step)
    ref = np.sin(2 * np.pi * 0.1 * t)
    lags = np.arange(-20, 21)
    xc = [np.dot(out[500:-500], np.roll(ref, k)[500:-500]) for k in lags]
    assert lags[int(np.argmax(xc))] == 0


def test_lowpass_preserves_gaps_and_validates_arguments():
    y = np.r_[np.ones(200), nan, np.ones(200)]
    out = lowpass_filter(y, 1.0, 0.1)
    assert np.isnan(out[200])
    np.testing.assert_allclose(out[:200], 1.0, atol=1e-6)
    with pytest.raises(ValueError, match="Nyquist"):
        lowpass_filter(y, 5.0, 0.1)  # nyquist = 5
    with pytest.raises(ValueError, match="Nyquist"):
        lowpass_filter(y, 0.0, 0.1)
    with pytest.raises(ValueError, match="step must be positive"):
        lowpass_filter(y, 1.0, 0.0)
    with pytest.raises(ValueError, match="order"):
        lowpass_filter(y, 1.0, 0.1, order=0)


# ------------------------------------------------------------------ smooth_curves


@pytest.fixture
def logw():
    d = 1000.0 + 0.5 * np.arange(60)
    rng = np.random.default_rng(3)
    gr = 60 + 20 * np.sin(np.arange(60) / 8.0) + rng.normal(0, 3, 60)
    gr[20:23] = nan
    return Well(
        "L",
        d,
        {"GR": gr, "RHOB": 2.4 + 0.05 * np.cos(np.arange(60) / 5.0)},
    )


def test_smooth_curves_each_method_runs_and_preserves_nan_mask(logw):
    opts = {
        "moving_average": {"window": 5},
        "median": {"window": 5},
        "gaussian": {"sigma": 1.5},
        "savgol": {"window": 7, "polyorder": 2},
        "lowpass": {"cutoff": 0.5, "order": 3},
    }
    for method, kw in opts.items():
        out = smooth_curves(logw, method, **kw)
        np.testing.assert_array_equal(
            out.get_curve("GR").isna().to_numpy(),
            logw.get_curve("GR").isna().to_numpy(),
        )
        assert out.depth.tolist() == logw.depth.tolist()
        assert out.curve_units() == logw.curve_units()
        assert "smoothed" in out.get_curve_info("GR").description
        step = out.history[-1]
        assert step.operation == "smooth_curves"
        assert step.parameters["method"] == method


def test_smooth_curves_reduces_roughness_and_leaves_input_untouched(logw):
    before = logw.copy()
    out = smooth_curves(logw, "gaussian", "GR", sigma=2.0)
    raw = logw.get_curve("GR").dropna().to_numpy()
    sm = out.get_curve("GR").dropna().to_numpy()
    assert np.abs(np.diff(sm)).mean() < np.abs(np.diff(raw)).mean()
    assert logw.equals(before)
    # the unsmoothed curve is untouched
    np.testing.assert_array_equal(
        out.get_curve("RHOB").to_numpy(), logw.get_curve("RHOB").to_numpy()
    )


def test_smooth_curves_suffix_keeps_originals(logw):
    out = smooth_curves(logw, "median", ["GR"], window=3, suffix="_SM")
    assert out.curves == [*logw.curves, "GR_SM"]
    np.testing.assert_array_equal(
        out.get_curve("GR").to_numpy(), logw.get_curve("GR").to_numpy()
    )
    assert "median" in out.get_curve_info("GR_SM").description
    with pytest.raises(DuplicateCurveError):
        smooth_curves(out, "median", ["GR"], window=3, suffix="_SM")


def test_smooth_curves_requires_regular_sampling_unless_told_otherwise():
    irregular = Well("I", [0.0, 1.0, 2.0, 5.0, 6.0, 7.0, 8.0], {"A": np.arange(7.0)})
    with pytest.raises(InvalidDepthError, match="not regular"):
        smooth_curves(irregular, "moving_average", window=3)
    out = smooth_curves(irregular, "moving_average", window=3, require_regular=False)
    assert out.n_samples == 7
    unsorted = Well("U", [2.0, 1.0, 0.0], {"A": [1.0, 2.0, 3.0]})
    with pytest.raises(InvalidDepthError):
        smooth_curves(unsorted, "moving_average", window=3, require_regular=False)


def test_smooth_curves_parameter_validation(logw):
    with pytest.raises(ValueError, match="Unknown smoothing method"):
        smooth_curves(logw, "magic")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="requires the parameter 'window'"):
        smooth_curves(logw, "median")
    with pytest.raises(ValueError, match="requires the parameter 'sigma'"):
        smooth_curves(logw, "gaussian")
    with pytest.raises(ValueError, match="requires the parameter 'cutoff'"):
        smooth_curves(logw, "lowpass")
    with pytest.raises(ValueError, match=r"not used by method 'gaussian'"):
        smooth_curves(logw, "gaussian", sigma=1.0, window=5)
    with pytest.raises(ValueError, match="odd integer"):
        smooth_curves(logw, "median", window=4)
    with pytest.raises(ValueError, match="sigma"):
        smooth_curves(logw, "gaussian", sigma=-1.0)
    with pytest.raises(ValueError, match="polyorder"):
        smooth_curves(logw, "savgol", window=5, polyorder=7)
    with pytest.raises(ValueError, match="order"):
        smooth_curves(logw, "lowpass", cutoff=0.5, order=0)
    with pytest.raises(ValueError, match="Nyquist"):
        smooth_curves(logw, "lowpass", cutoff=50.0)


def test_smooth_history_counts_short_runs(logw):
    out = smooth_curves(
        logw, "moving_average", "GR", window=41
    )  # both runs < 41? 20 and 37
    assert "were left unchanged" in out.history[-1].notes
    assert out.history[-1].notes.startswith("57 samples")
    nan_out = smooth_curves(
        logw, "moving_average", "GR", window=41, short_segments="nan"
    )
    assert nan_out.get_curve("GR").isna().all()


def test_well_smooth_method_delegates(logw):
    a = logw.smooth("gaussian", sigma=1.0)
    b = smooth_curves(logw, "gaussian", sigma=1.0)
    assert a.equals(b)


@given(
    seed=st.integers(0, 2**32 - 1),
    window=st.sampled_from([3, 5, 9]),
    p_missing=st.floats(0.0, 0.5),
)
def test_property_moving_average_is_convex_and_keeps_nan(seed, window, p_missing):
    rng = np.random.default_rng(seed)
    y = rng.normal(size=70)
    y[rng.random(70) < p_missing] = nan
    out = moving_average(y, window)
    np.testing.assert_array_equal(np.isnan(out), np.isnan(y))
    ok = np.isfinite(y)
    if ok.any():
        assert out[ok].min() >= y[ok].min() - 1e-12
        assert out[ok].max() <= y[ok].max() + 1e-12

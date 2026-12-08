"""Tests for cross-correlation depth-shift estimation and curve shifting."""

import json

import numpy as np
import pytest

from geomatrix.exceptions import CurveNotFoundError, InvalidDepthError, WellDataError
from geomatrix.well import Well
from geomatrix.well.preprocessing import (
    DepthShiftResult,
    estimate_depth_shift,
    shift_curve,
)

nan = np.nan


def _signal(depth: np.ndarray) -> np.ndarray:
    """Non-periodic synthetic log with distinct beds and spikes."""
    return (
        50.0
        + 40.0 * np.exp(-0.5 * ((depth - 1030.0) / 3.0) ** 2)
        - 25.0 * np.exp(-0.5 * ((depth - 1065.0) / 4.5) ** 2)
        + 35.0 * np.exp(-0.5 * ((depth - 1110.0) / 2.5) ** 2)
        + 10.0 * np.sin((depth - 1000.0) / 11.0)
    )


@pytest.mark.parametrize("true_shift", [0.0, 2.0, -1.5, 3.5])
def test_estimate_and_apply_recovers_known_shift(true_shift):
    depth = np.arange(1000.0, 1150.0, 0.5)
    ref = _signal(depth)
    # Target is mis-positioned so shifting it by +true_shift aligns it onto ref:
    # target(z) = ref(z + true_shift) -> new(z) = target(z - true_shift) = ref(z)
    tgt = _signal(depth + true_shift)
    w = Well("SHIFT-1", depth, {"GR": ref, "GR_RUN2": tgt}, depth_unit="m")

    res = w.estimate_depth_shift("GR", "GR_RUN2", max_shift=5.0)
    assert isinstance(res, DepthShiftResult)
    assert res.shift == pytest.approx(true_shift, abs=1e-9)
    assert res.correlation == pytest.approx(1.0, abs=1e-6)
    assert res.depth_unit == "m"
    # Strictly JSON-serialisable
    payload = json.loads(json.dumps(res.to_dict()))
    assert payload["shift"] == pytest.approx(true_shift)

    aligned = w.shift_curve("GR_RUN2", res.shift, suffix="_ALIGNED")
    assert "GR_RUN2_ALIGNED" in aligned
    assert aligned.history[-1].operation == "shift_curve"
    orig_tgt = w.get_curve("GR_RUN2").to_numpy()
    np.testing.assert_array_equal(orig_tgt, tgt)  # original immutable

    new_vals = aligned.get_curve("GR_RUN2_ALIGNED").to_numpy()
    interior = np.isfinite(new_vals)
    assert interior.sum() >= depth.size - int(abs(true_shift) / 0.5) - 1
    np.testing.assert_allclose(
        new_vals[interior], ref[interior], rtol=1e-10, atol=1e-10
    )


def test_shift_curve_never_extrapolates_or_bridges_gaps():
    depth = np.arange(100.0, 110.0, 1.0)  # 100..109
    vals = depth.copy()
    vals[4:6] = nan  # NaN gap at 104, 105
    w = Well("GAP", depth, {"A": vals})

    down = shift_curve(w, "A", +2.0)
    out = down.get_curve("A").to_numpy()
    # Top two depths (100, 101) cannot be extrapolated -> NaN
    assert np.isnan(out[0])
    assert np.isnan(out[1])
    # Depth 102 reads original depth 100 (= 100.0)
    assert out[2] == pytest.approx(100.0)
    # Gap shifted down by +2 -> 106, 107 are NaN
    assert np.isnan(out[6])
    assert np.isnan(out[7])
    assert out[8] == pytest.approx(106.0)


def test_estimate_depth_shift_handles_nans_and_depth_range():
    depth = np.arange(1000.0, 1120.0, 0.5)
    ref = _signal(depth)
    tgt = _signal(depth + 1.5)
    tgt[40:55] = nan
    w = Well("NAN", depth, {"GR": ref, "GR2": tgt})
    res = estimate_depth_shift(
        w, "GR", "GR2", max_shift=4.0, depth_range=(1010.0, 1110.0)
    )
    assert res.shift == pytest.approx(1.5)
    assert res.correlation > 0.999


def test_depth_shift_error_cases():
    irregular = Well(
        "IRR", [0.0, 0.5, 2.0, 2.5, 5.0], {"A": [1, 2, 3, 4, 5], "B": [1, 2, 3, 4, 5]}
    )
    with pytest.raises(InvalidDepthError, match="regular depth grid"):
        estimate_depth_shift(irregular, "A", "B", max_shift=1.0, min_overlap=2)

    depth = np.arange(20.0)
    const = Well("C", depth, {"A": np.ones(20), "B": np.arange(20.0)})
    with pytest.raises(WellDataError, match="non-constant"):
        estimate_depth_shift(const, "A", "B", max_shift=2.0)

    with pytest.raises(ValueError, match="max_shift"):
        estimate_depth_shift(const, "A", "B", max_shift=-1.0)
    with pytest.raises(ValueError, match="min_overlap"):
        estimate_depth_shift(const, "A", "B", max_shift=1.0, min_overlap=1)
    with pytest.raises(CurveNotFoundError):
        estimate_depth_shift(const, "A", "MISSING", max_shift=1.0)
    with pytest.raises(ValueError, match="finite"):
        shift_curve(const, "B", nan)

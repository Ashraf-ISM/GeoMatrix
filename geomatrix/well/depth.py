"""Depth-axis algorithms for well logs (pure NumPy, no I/O).

The functions here operate on plain arrays so that they can be tested in
isolation and reused by :class:`geomatrix.well.Well` and later modules.

Conventions
-----------
* Depth is measured depth (MD) and may be unsorted or contain repeated values
  when passed to *inspection* functions.
* Missing curve values are ``NaN``; non-finite values (``inf``) are treated as
  missing by :func:`interpolate_curve`.
* No function modifies its inputs.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np
from numpy.typing import ArrayLike, NDArray

from geomatrix.exceptions import InvalidDepthError

InterpolationMethod = Literal["linear", "nearest"]
StepEstimator = Literal["median", "mean", "min"]
DuplicateMethod = Literal["mean", "first", "last"]

INTERPOLATION_METHODS: tuple[str, ...] = ("linear", "nearest")
DUPLICATE_METHODS: tuple[str, ...] = ("mean", "first", "last")


@dataclass(frozen=True)
class SamplingInfo:
    """Summary of how a depth axis is sampled.

    Steps are computed from the *sorted unique* depths, so repeated values do
    not produce spurious zero steps.

    Attributes
    ----------
    n_samples : int
        Number of depth samples (including repeats).
    top, base : float
        Shallowest and deepest depth (``nan`` for an empty axis).
    is_monotonic_increasing, is_monotonic_decreasing : bool
        Whether the depth array is (non-strictly) sorted in that direction.
    n_duplicates : int
        Number of samples whose depth repeats an earlier sample.
    step : float
        Estimated sampling interval (median step; ``nan`` if fewer than two
        unique depths).
    step_min, step_max, step_mean : float
        Statistics of the step sizes.
    is_regular : bool
        ``True`` if every step is within ``rtol`` of the median step.
    n_gaps : int
        Number of steps larger than ``gap_factor`` times the median step.
    """

    n_samples: int
    top: float
    base: float
    is_monotonic_increasing: bool
    is_monotonic_decreasing: bool
    n_duplicates: int
    step: float
    step_min: float
    step_max: float
    step_mean: float
    is_regular: bool
    n_gaps: int

    def to_dict(self) -> dict[str, float | int | bool]:
        """Return the fields as a plain dictionary (JSON-serialisable)."""
        return {
            "n_samples": self.n_samples,
            "top": self.top,
            "base": self.base,
            "is_monotonic_increasing": self.is_monotonic_increasing,
            "is_monotonic_decreasing": self.is_monotonic_decreasing,
            "n_duplicates": self.n_duplicates,
            "step": self.step,
            "step_min": self.step_min,
            "step_max": self.step_max,
            "step_mean": self.step_mean,
            "is_regular": self.is_regular,
            "n_gaps": self.n_gaps,
        }


def _unique_steps(depth: NDArray[np.float64]) -> NDArray[np.float64]:
    """Return positive steps between sorted unique depths."""
    unique = np.unique(depth)  # sorted, duplicates removed
    if unique.size < 2:
        return np.empty(0, dtype=np.float64)
    return np.diff(unique)


def duplicate_depth_mask(depth: ArrayLike) -> NDArray[np.bool_]:
    """Flag every sample whose depth value occurs more than once.

    Equality is exact. Depths read from the same file are bit-identical when
    repeated, so no tolerance is applied.

    Parameters
    ----------
    depth : array_like
        Depth values.

    Returns
    -------
    numpy.ndarray of bool
        ``True`` for each sample that shares its depth with another sample
        (all occurrences are flagged, not only the later ones).

    Examples
    --------
    >>> duplicate_depth_mask([1.0, 2.0, 2.0, 3.0])
    array([False,  True,  True, False])
    """
    d = np.asarray(depth, dtype=np.float64)
    if d.size == 0:
        return np.zeros(0, dtype=bool)
    _, inverse, counts = np.unique(d, return_inverse=True, return_counts=True)
    return np.asarray(counts[inverse.reshape(-1)] > 1)


def duplicate_depth_values(depth: ArrayLike) -> NDArray[np.float64]:
    """Return the sorted distinct depth values that occur more than once.

    Examples
    --------
    >>> duplicate_depth_values([1.0, 2.0, 2.0, 2.0, 5.0, 5.0])
    array([2., 5.])
    """
    d = np.asarray(depth, dtype=np.float64)
    values, counts = np.unique(d, return_counts=True)
    return np.asarray(values[counts > 1])


def estimate_sampling_interval(
    depth: ArrayLike, method: StepEstimator = "median"
) -> float:
    """Estimate the nominal sampling interval of a depth axis.

    Parameters
    ----------
    depth : array_like
        Depth values; order and repeats are irrelevant.
    method : {"median", "mean", "min"}, optional
        Statistic of the step sizes. The median (default) is robust against the
        occasional large gap in otherwise regular logs.

    Returns
    -------
    float
        Estimated step, or ``nan`` if there are fewer than two unique depths.

    Raises
    ------
    ValueError
        If *method* is unknown.

    Examples
    --------
    >>> estimate_sampling_interval([0.0, 0.5, 1.0, 1.5, 10.0])
    0.5
    """
    if method not in ("median", "mean", "min"):
        msg = f"Unknown method {method!r}; use 'median', 'mean' or 'min'."
        raise ValueError(msg)
    steps = _unique_steps(np.asarray(depth, dtype=np.float64))
    if steps.size == 0:
        return float("nan")
    if method == "median":
        return float(np.median(steps))
    if method == "mean":
        return float(np.mean(steps))
    return float(np.min(steps))


def inspect_sampling(
    depth: ArrayLike, *, rtol: float = 1e-2, gap_factor: float = 1.5
) -> SamplingInfo:
    """Characterise the sampling of a depth axis.

    Parameters
    ----------
    depth : array_like
        Depth values (may be unsorted or contain repeats).
    rtol : float, optional
        Relative tolerance used to call the axis regular: every step must be
        within ``rtol * median_step`` of the median step. The default of 1 %
        absorbs the rounding of depths printed with 3-4 decimals in LAS files.
    gap_factor : float, optional
        Steps larger than ``gap_factor * median_step`` are counted as gaps.

    Returns
    -------
    SamplingInfo
        Sampling summary.

    Raises
    ------
    ValueError
        If ``rtol < 0`` or ``gap_factor <= 1``.

    Examples
    --------
    >>> info = inspect_sampling([0.0, 0.5, 1.0, 1.5])
    >>> info.is_regular, info.step
    (True, 0.5)
    """
    if rtol < 0:
        msg = "rtol must be non-negative."
        raise ValueError(msg)
    if gap_factor <= 1:
        msg = "gap_factor must be greater than 1."
        raise ValueError(msg)

    d = np.asarray(depth, dtype=np.float64)
    n = int(d.size)
    nan = float("nan")
    if n == 0:
        return SamplingInfo(0, nan, nan, True, True, 0, nan, nan, nan, nan, False, 0)

    diffs = np.diff(d)
    increasing = bool(np.all(diffs >= 0))
    decreasing = bool(np.all(diffs <= 0))
    n_dup = int(n - np.unique(d).size)
    steps = _unique_steps(d)

    if steps.size == 0:
        return SamplingInfo(
            n, float(d.min()), float(d.max()), increasing, decreasing,
            n_dup, nan, nan, nan, nan, False, 0,
        )  # fmt: skip

    median = float(np.median(steps))
    regular = bool(np.all(np.abs(steps - median) <= rtol * median))
    n_gaps = int(np.sum(steps > gap_factor * median))
    return SamplingInfo(
        n_samples=n,
        top=float(d.min()),
        base=float(d.max()),
        is_monotonic_increasing=increasing,
        is_monotonic_decreasing=decreasing,
        n_duplicates=n_dup,
        step=median,
        step_min=float(steps.min()),
        step_max=float(steps.max()),
        step_mean=float(steps.mean()),
        is_regular=regular,
        n_gaps=n_gaps,
    )


def make_regular_grid(start: float, stop: float, step: float) -> NDArray[np.float64]:
    """Create a regular depth grid ``start, start+step, ... <= stop``.

    The grid is built as ``start + step * k`` (not by accumulation) so that
    rounding error does not grow with the number of samples. A tiny tolerance
    keeps ``stop`` in the grid when it is an integer multiple of *step*.

    Parameters
    ----------
    start, stop : float
        Inclusive limits; ``stop >= start``.
    step : float
        Positive sampling interval.

    Returns
    -------
    numpy.ndarray
        Grid of depths.

    Raises
    ------
    ValueError
        If ``step <= 0``, limits are not finite, or ``stop < start``.

    Examples
    --------
    >>> make_regular_grid(0.0, 1.0, 0.25)
    array([0.  , 0.25, 0.5 , 0.75, 1.  ])
    """
    if not (np.isfinite(start) and np.isfinite(stop) and np.isfinite(step)):
        msg = "start, stop and step must be finite."
        raise ValueError(msg)
    if step <= 0:
        msg = f"step must be positive, got {step}."
        raise ValueError(msg)
    if stop < start:
        msg = f"stop ({stop}) must not be smaller than start ({start})."
        raise ValueError(msg)
    n = int(np.floor((stop - start) / step + 1e-9)) + 1
    return start + step * np.arange(n, dtype=np.float64)


def lattice_grid(
    lo: float, hi: float, step: float, origin: float = 0.0
) -> NDArray[np.float64]:
    """Return the points ``origin + k * step`` that lie inside ``[lo, hi]``.

    Unlike :func:`make_regular_grid`, the grid is anchored to a fixed *origin*,
    so grids built for different depth ranges (different wells) with the same
    ``step`` and ``origin`` contain *bit-identical* values wherever they overlap.
    This is what makes depth alignment across wells exact.

    Parameters
    ----------
    lo, hi : float
        Inclusive range limits, ``hi >= lo``.
    step : float
        Positive grid spacing.
    origin : float, optional
        Anchor of the lattice (default 0).

    Returns
    -------
    numpy.ndarray
        Lattice points in ``[lo, hi]`` (empty if none fall inside).

    Raises
    ------
    ValueError
        If ``step <= 0``, a limit is not finite, or ``hi < lo``.

    Examples
    --------
    >>> lattice_grid(1000.2, 1001.1, 0.5)
    array([1000.5, 1001. ])
    """
    if not (np.isfinite(lo) and np.isfinite(hi) and np.isfinite(step)):
        msg = "lo, hi and step must be finite."
        raise ValueError(msg)
    if step <= 0:
        msg = f"step must be positive, got {step}."
        raise ValueError(msg)
    if hi < lo:
        msg = f"hi ({hi}) must not be smaller than lo ({lo})."
        raise ValueError(msg)
    k0 = int(np.ceil((lo - origin) / step - 1e-9))
    k1 = int(np.floor((hi - origin) / step + 1e-9))
    if k1 < k0:
        return np.empty(0, dtype=np.float64)
    return origin + step * np.arange(k0, k1 + 1, dtype=np.float64)


def check_strictly_increasing(depth: NDArray[np.float64]) -> None:
    """Raise :class:`InvalidDepthError` unless *depth* is strictly increasing.

    Raises
    ------
    InvalidDepthError
        If depth is unsorted or contains repeated values.
    """
    if depth.size > 1 and not np.all(np.diff(depth) > 0):
        msg = (
            "Depth must be strictly increasing for this operation. Use "
            "sort_by_depth() and resolve_duplicate_depths() first."
        )
        raise InvalidDepthError(msg)


def interpolate_curve(
    depth: ArrayLike,
    values: ArrayLike,
    new_depth: ArrayLike,
    *,
    method: InterpolationMethod = "linear",
    max_gap: float | None = None,
) -> NDArray[np.float64]:
    """Resample one curve onto *new_depth* without inventing data.

    For each target depth ``z`` the two *adjacent* original samples that bracket
    ``z`` are located.

    * ``"linear"``: ``(1 - t) * y_lo + t * y_hi`` with
      ``t = (z - d_lo) / (d_hi - d_lo)``.
    * ``"nearest"``: the value of the closer bracketing sample (ties go to the
      shallower one).

    The result is ``NaN`` (never extrapolated or bridged) when

    * ``z`` lies outside the original depth range,
    * a required bracketing sample is missing or non-finite (NaN holes in the
      data are therefore **not** filled), or
    * ``max_gap`` is given and the bracketing interval is wider than it (exact
      hits on an original sample are exempt).

    Parameters
    ----------
    depth : array_like
        Original depths, strictly increasing.
    values : array_like
        Curve values, same length as *depth*.
    new_depth : array_like
        Target depths (any order).
    method : {"linear", "nearest"}, optional
        Interpolation method. Use ``"nearest"`` for discrete curves (e.g.
        lithology codes) where averaging is meaningless.
    max_gap : float, optional
        Maximum allowed width of the original sampling interval across which a
        value may be produced, in depth units.

    Returns
    -------
    numpy.ndarray
        Resampled values, same shape as *new_depth*.

    Raises
    ------
    InvalidDepthError
        If *depth* is not strictly increasing.
    ValueError
        If lengths differ, *method* is unknown or ``max_gap`` is not positive.

    Notes
    -----
    Linear interpolation assumes the property varies linearly between samples.
    Across thin beds or sharp boundaries this smooths contrasts; resampling to a
    coarser grid also aliases features thinner than the new step. Resampling
    never improves vertical resolution.

    Examples
    --------
    >>> interpolate_curve([0.0, 1.0, 2.0], [0.0, 10.0, 20.0], [0.5, 1.5])
    array([ 5., 15.])
    >>> interpolate_curve([0.0, 1.0], [0.0, 1.0], [5.0])
    array([nan])
    """
    if method not in INTERPOLATION_METHODS:
        msg = f"Unknown method {method!r}; use one of {INTERPOLATION_METHODS}."
        raise ValueError(msg)
    if max_gap is not None and not max_gap > 0:
        msg = "max_gap must be positive."
        raise ValueError(msg)

    d = np.asarray(depth, dtype=np.float64)
    y = np.asarray(values, dtype=np.float64)
    z = np.asarray(new_depth, dtype=np.float64)
    if d.shape != y.shape or d.ndim != 1:
        msg = "depth and values must be one-dimensional and of equal length."
        raise ValueError(msg)
    check_strictly_increasing(d)

    out = np.full(z.shape, np.nan, dtype=np.float64)
    n = d.size
    if n == 0 or z.size == 0:
        return out

    valid = np.isfinite(y)
    if n == 1:
        hit = (z == d[0]) & valid[0]
        out[hit] = y[0]
        return out

    in_range = (z >= d[0]) & (z <= d[-1])  # False for NaN targets
    hi = np.clip(np.searchsorted(d, z, side="left"), 1, n - 1)
    lo = hi - 1
    width = d[hi] - d[lo]
    t = np.where(in_range, (z - d[lo]) / width, 0.0)

    at_lo = t == 0.0
    at_hi = t == 1.0
    if method == "linear":
        y_lo = np.where(valid[lo], y[lo], 0.0)
        y_hi = np.where(valid[hi], y[hi], 0.0)
        result = (1.0 - t) * y_lo + t * y_hi
        ok = np.where(
            at_lo, valid[lo], np.where(at_hi, valid[hi], valid[lo] & valid[hi])
        )
    else:
        pick = np.where(t <= 0.5, lo, hi)
        result = y[pick]
        ok = valid[pick]

    ok = ok & in_range
    if max_gap is not None:
        ok = ok & ((width <= max_gap) | at_lo | at_hi)
    out[ok] = result[ok]
    return out


def resolve_duplicates(
    depth: NDArray[np.float64],
    curves: dict[str, NDArray[np.float64]],
    method: DuplicateMethod = "mean",
) -> tuple[NDArray[np.float64], dict[str, NDArray[np.float64]]]:
    """Collapse samples that share a depth value into one sample per depth.

    Parameters
    ----------
    depth : numpy.ndarray
        Depth values (may be unsorted).
    curves : dict of str to numpy.ndarray
        Curve arrays aligned with *depth*.
    method : {"mean", "first", "last"}, optional
        ``"mean"`` averages the valid (non-NaN) values at each depth, per
        curve; a depth where a curve has no valid value stays ``NaN``.
        ``"first"`` / ``"last"`` keep the whole row that occurs first / last in
        the original ordering (curves are not mixed between rows).

    Returns
    -------
    depth, curves
        New arrays with unique depths in ascending order.

    Raises
    ------
    ValueError
        If *method* is unknown.

    Notes
    -----
    Repeated depths usually come from repeat passes, depth resets or splices.
    Averaging assumes the repeats measure the same quantity; if they do not
    (e.g. a tool was changed), prefer ``"first"``/``"last"`` or handle the
    passes separately.
    """
    if method not in DUPLICATE_METHODS:
        msg = f"Unknown method {method!r}; use one of {DUPLICATE_METHODS}."
        raise ValueError(msg)

    if method == "first":
        uniq, idx = np.unique(depth, return_index=True)
        return uniq, {k: v[idx] for k, v in curves.items()}
    if method == "last":
        uniq, idx_rev = np.unique(depth[::-1], return_index=True)
        idx = depth.size - 1 - idx_rev
        return uniq, {k: v[idx] for k, v in curves.items()}

    uniq, inverse = np.unique(depth, return_inverse=True)
    inverse = inverse.reshape(-1)
    out: dict[str, NDArray[np.float64]] = {}
    for name, values in curves.items():
        ok = ~np.isnan(values)
        counts = np.bincount(
            inverse, weights=ok.astype(np.float64), minlength=uniq.size
        )
        sums = np.bincount(
            inverse, weights=np.where(ok, values, 0.0), minlength=uniq.size
        )
        with np.errstate(invalid="ignore", divide="ignore"):
            out[name] = np.where(counts > 0, sums / counts, np.nan)
    return uniq, out

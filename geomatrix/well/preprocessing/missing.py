"""Missing-data detection, reporting and constrained filling.

Terminology
-----------
* A sample is *missing* when its value is not finite (``NaN`` or ``inf``).
* A *missing interval* is a maximal run of consecutive missing samples.
* The *gap* of an interval is the depth distance between the valid sample just
  above it and the valid sample just below it, i.e. the span that
  interpolation would have to bridge. Leading and trailing intervals have no
  valid sample on one side and therefore no gap.

Guiding rule
------------
GeoMatrix never interpolates across a geological interval you have not
explicitly allowed. Every fill operation requires either a ``max_gap`` (in
depth units) or an explicit ``allow_unlimited=True``.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np
import pandas as pd
from numpy.typing import ArrayLike, NDArray

from geomatrix.utils.serialization import to_jsonable
from geomatrix.well import depth as _depth
from geomatrix.well.models import Well
from geomatrix.well.preprocessing._common import resolve_curves, store_curves

FillMethod = Literal["linear", "nearest", "ffill", "bfill"]
FILL_METHODS: tuple[str, ...] = ("linear", "nearest", "ffill", "bfill")

# Relative slack so that a gap of "exactly" max_gap is accepted despite
# floating-point rounding of the depth differences.
_GAP_RTOL = 1e-9


def missing_mask(values: ArrayLike) -> NDArray[np.bool_]:
    """Flag missing samples (``NaN`` or infinite).

    Examples
    --------
    >>> missing_mask([1.0, float("nan"), float("inf"), 4.0])
    array([False,  True,  True, False])
    """
    return np.asarray(~np.isfinite(np.asarray(values, dtype=np.float64)))


def missing_percentage(values: ArrayLike) -> float:
    """Return the percentage (0-100) of missing samples; ``nan`` if empty.

    Examples
    --------
    >>> missing_percentage([1.0, float("nan"), 3.0, 4.0])
    25.0
    """
    v = np.asarray(values, dtype=np.float64)
    if v.size == 0:
        return float("nan")
    return float(100.0 * missing_mask(v).sum() / v.size)


_INTERVAL_COLUMNS = [
    "start_depth",
    "end_depth",
    "n_samples",
    "valid_above",
    "valid_below",
    "gap",
    "thickness",
    "is_leading",
    "is_trailing",
]


def find_missing_intervals(depth: ArrayLike, values: ArrayLike) -> pd.DataFrame:
    """List the missing intervals of one curve.

    Intervals follow the *sample order*; sort by depth first if the depth axis
    is unsorted.

    Parameters
    ----------
    depth, values : array_like
        Depth axis and curve values (equal length).

    Returns
    -------
    pandas.DataFrame
        One row per interval with ``start_depth``/``end_depth`` (depth of its
        first/last missing sample), ``n_samples``, ``valid_above``/
        ``valid_below`` (depths of the bounding valid samples, ``nan`` at the
        edges), ``gap`` (``valid_below - valid_above``), ``thickness``
        (``end_depth - start_depth``) and ``is_leading``/``is_trailing``.

    Raises
    ------
    ValueError
        If the arrays differ in length.

    Examples
    --------
    >>> nan = float("nan")
    >>> iv = find_missing_intervals([0, 1, 2, 3, 4], [1.0, nan, nan, 4.0, 5.0])
    >>> iv[["start_depth", "end_depth", "n_samples", "gap"]].values.tolist()
    [[1.0, 2.0, 2.0, 3.0]]
    """
    d = np.asarray(depth, dtype=np.float64)
    y = np.asarray(values, dtype=np.float64)
    if d.shape != y.shape or d.ndim != 1:
        msg = "depth and values must be one-dimensional and of equal length."
        raise ValueError(msg)

    idx = np.flatnonzero(missing_mask(y))
    if idx.size == 0:
        empty: pd.DataFrame = pd.DataFrame(columns=_INTERVAL_COLUMNS)
        return empty

    breaks = np.flatnonzero(np.diff(idx) != 1) + 1
    starts = idx[np.r_[0, breaks]]
    ends = idx[np.r_[breaks - 1, idx.size - 1]]
    n = d.size
    nan = np.nan
    above = np.where(starts > 0, d[np.maximum(starts - 1, 0)], nan)
    below = np.where(ends < n - 1, d[np.minimum(ends + 1, n - 1)], nan)
    table: pd.DataFrame = pd.DataFrame(
        {
            "start_depth": d[starts],
            "end_depth": d[ends],
            "n_samples": (ends - starts + 1),
            "valid_above": above,
            "valid_below": below,
            "gap": below - above,
            "thickness": d[ends] - d[starts],
            "is_leading": starts == 0,
            "is_trailing": ends == n - 1,
        }
    )
    return table


def _neighbours(
    valid: NDArray[np.bool_],
) -> tuple[NDArray[np.intp], NDArray[np.intp]]:
    """Index of the previous / next valid sample for every sample.

    Returns ``-1`` (previous) or ``n`` (next) where no valid neighbour exists.
    """
    n = valid.size
    idx = np.arange(n)
    prev_idx = np.maximum.accumulate(np.where(valid, idx, -1))
    next_idx = np.minimum.accumulate(np.where(valid, idx, n)[::-1])[::-1]
    return prev_idx, next_idx


def fill_array(
    depth: ArrayLike,
    values: ArrayLike,
    *,
    method: FillMethod = "linear",
    max_gap: float | None = None,
    allow_unlimited: bool = False,
) -> tuple[NDArray[np.float64], NDArray[np.bool_]]:
    """Fill missing samples of one curve under an explicit gap constraint.

    Valid samples are never changed, and the function is deterministic (no
    randomness).

    Methods
    -------
    ``"linear"``
        ``(1 - t) * y_above + t * y_below`` between the bounding valid samples.
    ``"nearest"``
        Value of the closer bounding valid sample (ties go to the sample
        above).
    ``"ffill"`` / ``"bfill"``
        Propagate the last valid value downward / the next valid value upward.

    ``"linear"`` and ``"nearest"`` need a valid sample on *both* sides, so
    leading and trailing intervals are left untouched (never extrapolated), and
    they fill an interval **all or nothing**: only if its ``gap`` is at most
    ``max_gap``. ``"ffill"``/``"bfill"`` instead fill each sample whose distance
    to the source sample is at most ``max_gap`` (like pandas' ``limit``), so
    they may fill the start of a long interval and leave the rest missing.

    Parameters
    ----------
    depth : array_like
        Strictly increasing depth.
    values : array_like
        Curve values; non-finite samples are treated as missing (and replaced
        where fillable).
    method : {"linear", "nearest", "ffill", "bfill"}, optional
        Fill method.
    max_gap : float, optional
        Largest span, in depth units, that may be filled (see above).
    allow_unlimited : bool, optional
        Must be ``True`` to fill with ``max_gap=None``. This exists so that
        bridging arbitrarily thick intervals is always a conscious decision.

    Returns
    -------
    filled : numpy.ndarray
        Copy of *values* with fillable samples replaced.
    mask : numpy.ndarray of bool
        ``True`` where a sample was filled.

    Raises
    ------
    ValueError
        If *method* is unknown, ``max_gap`` is not positive, or no constraint is
        given (``max_gap=None`` without ``allow_unlimited``).
    InvalidDepthError
        If depth is not strictly increasing.

    Notes
    -----
    Filled values are *estimates*, not measurements. Linear filling assumes the
    property varies linearly across the gap and cannot reproduce beds, spikes or
    boundaries inside it. Prefer small gaps (a few samples) for continuous
    curves and flag filled samples (``mask``) for downstream use.

    Examples
    --------
    >>> y = [0.0, float("nan"), float("nan"), 3.0]
    >>> filled, mask = fill_array([0, 1, 2, 3], y, max_gap=3.0)
    >>> filled.tolist(), mask.tolist()
    ([0.0, 1.0, 2.0, 3.0], [False, True, True, False])
    >>> fill_array([0, 1, 2, 3], y, max_gap=2.0)[1].tolist()  # gap 3 > 2: untouched
    [False, False, False, False]
    """
    if method not in FILL_METHODS:
        msg = f"Unknown fill method {method!r}; use one of {FILL_METHODS}."
        raise ValueError(msg)
    if max_gap is None:
        if not allow_unlimited:
            msg = (
                "Refusing to fill without a limit: pass max_gap=<depth units> to "
                "state how thick a gap may be bridged, or allow_unlimited=True to "
                "explicitly allow filling any gap."
            )
            raise ValueError(msg)
    elif not max_gap > 0:
        msg = "max_gap must be positive."
        raise ValueError(msg)

    d = np.asarray(depth, dtype=np.float64)
    y = np.array(values, dtype=np.float64, copy=True)
    if d.shape != y.shape or d.ndim != 1:
        msg = "depth and values must be one-dimensional and of equal length."
        raise ValueError(msg)
    _depth.check_strictly_increasing(d)

    n = d.size
    mask = np.zeros(n, dtype=bool)
    if n == 0:
        return y, mask
    limit = np.inf if max_gap is None else max_gap * (1.0 + _GAP_RTOL)

    valid = ~missing_mask(y)
    if valid.all() or not valid.any():
        return y, mask
    prev_i, next_i = _neighbours(valid)
    miss = ~valid
    has_prev = prev_i >= 0
    has_next = next_i < n
    p = np.where(has_prev, prev_i, 0)
    q = np.where(has_next, next_i, n - 1)

    if method in ("linear", "nearest"):
        span = d[q] - d[p]
        ok = miss & has_prev & has_next & (span <= limit)
        if method == "linear":
            t = np.divide(d - d[p], span, out=np.zeros(n), where=span > 0)
            new = (1.0 - t) * y[p] + t * y[q]
        else:
            new = np.where((d - d[p]) <= (d[q] - d), y[p], y[q])
    elif method == "ffill":
        ok = miss & has_prev & ((d - d[p]) <= limit)
        new = y[p]
    else:  # bfill
        ok = miss & has_next & ((d[q] - d) <= limit)
        new = y[q]

    y[ok] = new[ok]
    return y, ok


@dataclass(frozen=True, eq=False)
class MissingDataReport:
    """Per-curve account of the missing data in a well.

    Attributes
    ----------
    well_name : str
        Name of the analysed well.
    n_samples : int
        Number of depth samples.
    curves : pandas.DataFrame
        One row per curve: ``n_missing``, ``pct_missing``, ``n_intervals``,
        ``n_leading``/``n_trailing`` (0 or 1), ``longest_interval_samples``,
        ``largest_gap`` (``nan`` if no bracketed interval), ``first_valid_depth``
        and ``last_valid_depth``.
    intervals : pandas.DataFrame
        Every missing interval, with a leading ``curve`` column and the columns
        of :func:`find_missing_intervals`.
    """

    well_name: str
    n_samples: int
    curves: pd.DataFrame
    intervals: pd.DataFrame

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serialisable dictionary."""
        return {
            "well_name": self.well_name,
            "n_samples": self.n_samples,
            "curves": to_jsonable(self.curves),
            "intervals": to_jsonable(self.intervals),
        }

    def __str__(self) -> str:
        """Format a compact text report."""
        head = f"Missing data in well {self.well_name!r} ({self.n_samples} samples)\n"
        return head + self.curves.to_string(float_format=lambda v: f"{v:.4g}")


def missing_report(
    well: Well, curves: str | Iterable[str] | None = None
) -> MissingDataReport:
    """Report missing data per curve, including every missing interval.

    Parameters
    ----------
    well : Well
        Well to analyse (not modified).
    curves : str or iterable of str, optional
        Curves to include (default: all).

    Returns
    -------
    MissingDataReport
        Summary table plus the full interval list. Intervals follow the sample
        order, so sort the well first if its depth is unsorted.

    Raises
    ------
    CurveNotFoundError
        If a requested curve does not exist.
    """
    names = resolve_curves(well, curves)
    depth = well.depth
    rows: dict[str, dict[str, Any]] = {}
    frames: list[pd.DataFrame] = []
    nan = float("nan")
    for name in names:
        values = well.get_curve(name).to_numpy()
        iv = find_missing_intervals(depth, values)
        valid_idx = np.flatnonzero(~missing_mask(values))
        n_miss = int(missing_mask(values).sum())
        rows[name] = {
            "n_missing": n_miss,
            "pct_missing": missing_percentage(values),
            "n_intervals": len(iv),
            "n_leading": int(iv["is_leading"].sum()) if len(iv) else 0,
            "n_trailing": int(iv["is_trailing"].sum()) if len(iv) else 0,
            "longest_interval_samples": int(iv["n_samples"].max()) if len(iv) else 0,
            "largest_gap": float(iv["gap"].max())
            if len(iv) and iv["gap"].notna().any()
            else nan,
            "first_valid_depth": float(depth[valid_idx[0]]) if valid_idx.size else nan,
            "last_valid_depth": float(depth[valid_idx[-1]]) if valid_idx.size else nan,
        }
        if len(iv):
            tagged = iv.copy()
            tagged.insert(0, "curve", name)
            frames.append(tagged)

    table: pd.DataFrame = pd.DataFrame.from_dict(rows, orient="index")
    table.index.name = "curve"
    if frames:
        intervals: pd.DataFrame = pd.concat(frames, ignore_index=True)
    else:
        intervals = pd.DataFrame(columns=["curve", *_INTERVAL_COLUMNS])
    return MissingDataReport(well.name, well.n_samples, table, intervals)


def _methods_for(
    names: list[str], method: FillMethod | Mapping[str, FillMethod]
) -> dict[str, FillMethod]:
    if isinstance(method, str):
        return dict.fromkeys(names, method)
    unknown = [n for n in method if n not in names]
    if unknown:
        msg = f"method refers to curves not being filled: {unknown}."
        raise ValueError(msg)
    return {n: method.get(n, "linear") for n in names}


def _fill_well(
    well: Well,
    curves: str | Iterable[str] | None,
    method: FillMethod | Mapping[str, FillMethod],
    max_gap: float | None,
    allow_unlimited: bool,
) -> tuple[list[str], dict[str, NDArray[np.float64]], dict[str, NDArray[np.bool_]]]:
    names = resolve_curves(well, curves)
    methods = _methods_for(names, method)
    filled: dict[str, NDArray[np.float64]] = {}
    masks: dict[str, NDArray[np.bool_]] = {}
    for n in names:
        filled[n], masks[n] = fill_array(
            well.depth,
            well.get_curve(n).to_numpy(),
            method=methods[n],
            max_gap=max_gap,
            allow_unlimited=allow_unlimited,
        )
    return names, filled, masks


def fillable_mask(
    well: Well,
    curves: str | Iterable[str] | None = None,
    *,
    method: FillMethod | Mapping[str, FillMethod] = "linear",
    max_gap: float | None = None,
    allow_unlimited: bool = False,
) -> pd.DataFrame:
    """Preview which samples :func:`fill_missing` would fill (a dry run).

    Takes the same arguments as :func:`fill_missing` and changes nothing.

    Returns
    -------
    pandas.DataFrame
        Boolean table indexed by depth, one column per curve; ``True`` marks a
        sample that would be filled.
    """
    names, _, masks = _fill_well(well, curves, method, max_gap, allow_unlimited)
    table: pd.DataFrame = pd.DataFrame(
        {n: masks[n] for n in names},
        index=pd.Index(well.depth.copy(), name=well.depth_name),
    )
    return table


def fill_missing(
    well: Well,
    curves: str | Iterable[str] | None = None,
    *,
    method: FillMethod | Mapping[str, FillMethod] = "linear",
    max_gap: float | None = None,
    allow_unlimited: bool = False,
    suffix: str | None = None,
) -> Well:
    """Fill missing samples without bridging gaps you have not allowed.

    See :func:`fill_array` for the exact rules of every method. The input well
    is never modified; the operation and its parameters are appended to
    :attr:`Well.history`, including how many samples were filled.

    Parameters
    ----------
    well : Well
        Well to process.
    curves : str or iterable of str, optional
        Curves to fill (default: all).
    method : {"linear", "nearest", "ffill", "bfill"} or mapping, optional
        One method for all curves, or ``{curve: method}`` (unlisted curves use
        ``"linear"``). Use ``"nearest"`` for discrete curves such as lithology.
    max_gap : float, optional
        Largest gap, in the well's depth unit, that may be filled.
    allow_unlimited : bool, optional
        Explicitly allow ``max_gap=None`` (fill gaps of any thickness).
    suffix : str, optional
        Keep the original curves and add the filled versions as
        ``<curve><suffix>`` instead of replacing them.

    Returns
    -------
    Well
        New well. Valid samples are unchanged.

    Raises
    ------
    ValueError
        If neither ``max_gap`` nor ``allow_unlimited`` is given, or arguments are
        invalid.
    InvalidDepthError
        If depth is not strictly increasing (sort and resolve duplicates first).
    CurveNotFoundError
        If a named curve does not exist.
    DuplicateCurveError
        If a suffixed name is already in use.

    Examples
    --------
    >>> nan = float("nan")
    >>> w = Well("W", [0.0, 1.0, 2.0, 3.0], {"GR": [0.0, nan, nan, 3.0]})
    >>> fill_missing(w, max_gap=3.0).get_curve("GR").tolist()
    [0.0, 1.0, 2.0, 3.0]
    """
    names, filled, masks = _fill_well(well, curves, method, max_gap, allow_unlimited)
    counts = {n: int(masks[n].sum()) for n in names}
    methods = _methods_for(names, method)
    # In place, only curves that actually changed are touched (and annotated);
    # with a suffix every filled curve is added so the user can compare.
    to_store = filled if suffix else {n: v for n, v in filled.items() if counts[n]}
    return store_curves(
        well,
        to_store,
        suffix=suffix,
        operation="fill_missing",
        parameters={
            "method": dict(methods),
            "max_gap": max_gap,
            "allow_unlimited": allow_unlimited,
            "suffix": suffix,
        },
        notes=f"filled samples per curve: {counts}",
        description_note="gaps filled",
    )

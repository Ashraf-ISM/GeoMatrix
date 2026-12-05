"""Outlier detection for well-log curves.

Detection never changes data. Every detector returns *flags* so you can inspect
the flagged samples (their depths, values and counts) before deciding what to do
with them; :func:`mask_outliers` then sets chosen flags to ``NaN`` explicitly,
and :func:`~geomatrix.well.preprocessing.missing.fill_missing` can fill them
under a gap constraint if you want.

All detectors

* ignore samples that are already missing (``NaN``/``inf``) and never flag them,
* compute their statistics from the finite samples of each curve separately,
* are deterministic.

.. warning::
   A statistical outlier is **not** necessarily a bad measurement. Thin beds,
   coal seams, evaporites, fractures or casing can produce real extreme values
   that carry geological information. Inspect before removing.
"""

from __future__ import annotations

import inspect
import warnings
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np
import pandas as pd
from numpy.lib.stride_tricks import sliding_window_view
from numpy.typing import ArrayLike, NDArray

from geomatrix.exceptions import WellDataError
from geomatrix.utils.serialization import to_jsonable
from geomatrix.well.models import Well
from geomatrix.well.preprocessing._common import resolve_curves, store_curves

OutlierMethod = Literal["zscore", "modified_zscore", "iqr", "rolling", "range"]

#: Scale factor turning a MAD into a standard-deviation estimate for normal data.
_MAD_TO_SIGMA = 1.4826
#: Constant of the Iglewicz-Hoaglin modified z-score (``1 / 1.4826``).
_MOD_Z_CONSTANT = 0.6745
#: Constant used when the MAD is zero (IBM / Iglewicz-Hoaglin).
_MEAN_AD_CONSTANT = 1.253314


def _prepare(values: ArrayLike) -> tuple[NDArray[np.float64], NDArray[np.bool_]]:
    y = np.asarray(values, dtype=np.float64)
    if y.ndim != 1:
        msg = "values must be one-dimensional."
        raise ValueError(msg)
    return y, np.isfinite(y)


def _positive(value: float, name: str) -> None:
    if not value > 0:
        msg = f"{name} must be positive, got {value}."
        raise ValueError(msg)


def zscore_outliers(values: ArrayLike, threshold: float = 3.0) -> NDArray[np.bool_]:
    r"""Flag samples with ``|z| > threshold`` where ``z = (x - mean) / std``.

    The mean and the sample standard deviation (``ddof=1``) are computed from
    the finite samples.

    Parameters
    ----------
    values : array_like
        Curve values.
    threshold : float, optional
        Number of standard deviations (default 3).

    Returns
    -------
    numpy.ndarray of bool
        Flags (``False`` for missing samples, for curves with fewer than two
        finite samples and for constant curves).

    Notes
    -----
    The mean and standard deviation are themselves inflated by the outliers, so
    a few extreme values can *mask* each other (and with ``n`` samples
    :math:`|z|` can never exceed :math:`(n-1)/\sqrt{n}`). Prefer
    :func:`modified_zscore_outliers` for small or heavily contaminated samples.
    The rule assumes roughly normal data, which many logs (e.g. resistivity)
    are not; consider transforming (``log10``) first.

    Examples
    --------
    >>> zscore_outliers([1, 1, 1, 1, 1, 1, 1, 1, 1, 100], threshold=2.5).tolist()[-3:]
    [False, False, True]
    """
    _positive(threshold, "threshold")
    y, ok = _prepare(values)
    flags = np.zeros(y.size, dtype=bool)
    if ok.sum() < 2:
        return flags
    mean = y[ok].mean()
    std = y[ok].std(ddof=1)
    if std > 0:
        flags[ok] = np.abs(y[ok] - mean) / std > threshold
    return flags


def modified_zscore_outliers(
    values: ArrayLike, threshold: float = 3.5
) -> NDArray[np.bool_]:
    r"""Flag samples with ``|M| > threshold`` using the robust modified z-score.

    .. math::
       M_i = 0.6745\,\frac{x_i - \tilde{x}}{\mathrm{MAD}},\qquad
       \mathrm{MAD} = \operatorname{median}|x_i - \tilde{x}|

    where :math:`\tilde{x}` is the median (Iglewicz & Hoaglin, 1993). If
    ``MAD == 0`` (more than half of the values identical, common for rounded
    logs), the mean absolute deviation is used instead:
    :math:`M_i = (x_i - \tilde{x}) / (1.253314\,\mathrm{MeanAD})`.

    Parameters
    ----------
    values : array_like
        Curve values.
    threshold : float, optional
        Flagging threshold; 3.5 is the value recommended by Iglewicz & Hoaglin.

    Returns
    -------
    numpy.ndarray of bool
        Flags (nothing is flagged if the finite samples are all identical).

    Notes
    -----
    Based on the median and MAD, so unlike the plain z-score it is not distorted
    by the outliers themselves. It still assumes a unimodal, roughly symmetric
    distribution: curves with several distinct populations (e.g. sand/shale
    bimodal GR) will have the minority population flagged.

    Examples
    --------
    >>> modified_zscore_outliers([10, 11, 9, 10, 12, 11, 10, 95]).tolist()[-2:]
    [False, True]
    """
    _positive(threshold, "threshold")
    y, ok = _prepare(values)
    flags = np.zeros(y.size, dtype=bool)
    if ok.sum() < 2:
        return flags
    dev = y[ok] - np.median(y[ok])
    mad = np.median(np.abs(dev))
    if mad > 0:
        m = _MOD_Z_CONSTANT * dev / mad
    else:
        mean_ad = np.mean(np.abs(dev))
        if mean_ad == 0:
            return flags
        m = dev / (_MEAN_AD_CONSTANT * mean_ad)
    flags[ok] = np.abs(m) > threshold
    return flags


def iqr_outliers(values: ArrayLike, k: float = 1.5) -> NDArray[np.bool_]:
    r"""Flag samples outside Tukey's fences ``[Q1 - k*IQR, Q3 + k*IQR]``.

    Quartiles use linear interpolation (:func:`numpy.percentile` default).

    Parameters
    ----------
    values : array_like
        Curve values.
    k : float, optional
        Fence multiplier: 1.5 (default) flags "outliers", 3.0 "far outliers".

    Returns
    -------
    numpy.ndarray of bool
        Flags (``False`` for missing samples or fewer than two finite samples).

    Notes
    -----
    Distribution-free and robust. If more than a quarter of the samples are
    identical the IQR can be 0, in which case every value different from the
    quartile is flagged - inspect the flags or use another method for such
    discrete-valued curves.

    Examples
    --------
    >>> iqr_outliers([1, 2, 3, 4, 5, 6, 7, 8, 9, 50]).tolist()[-2:]
    [False, True]
    """
    _positive(k, "k")
    y, ok = _prepare(values)
    flags = np.zeros(y.size, dtype=bool)
    if ok.sum() < 2:
        return flags
    q1, q3 = np.percentile(y[ok], [25, 75])
    iqr = q3 - q1
    flags[ok] = (y[ok] < q1 - k * iqr) | (y[ok] > q3 + k * iqr)
    return flags


def range_outliers(
    values: ArrayLike, lower: float | None = None, upper: float | None = None
) -> NDArray[np.bool_]:
    """Flag finite samples strictly outside ``[lower, upper]``.

    A configurable threshold (physical-range) check, e.g. gamma ray below 0 or
    bulk density above 3.5 g/cc. Either bound may be omitted.

    Parameters
    ----------
    values : array_like
        Curve values.
    lower, upper : float, optional
        Inclusive limits of the acceptable range; at least one is required.

    Returns
    -------
    numpy.ndarray of bool
        Flags; missing samples are never flagged.

    Raises
    ------
    ValueError
        If no bound is given or ``lower > upper``.

    Examples
    --------
    >>> range_outliers([-5.0, 10.0, 600.0], lower=0.0, upper=500.0).tolist()
    [True, False, True]
    """
    if lower is None and upper is None:
        msg = "Provide at least one of 'lower' or 'upper'."
        raise ValueError(msg)
    if lower is not None and upper is not None and lower > upper:
        msg = f"lower ({lower}) must not exceed upper ({upper})."
        raise ValueError(msg)
    y, ok = _prepare(values)
    flags = np.zeros(y.size, dtype=bool)
    if lower is not None:
        flags[ok] |= y[ok] < lower
    if upper is not None:
        flags[ok] |= y[ok] > upper
    return flags


def rolling_outliers(
    values: ArrayLike,
    window: int = 11,
    threshold: float = 3.0,
    statistic: Literal["median", "mean"] = "median",
    min_periods: int = 3,
) -> NDArray[np.bool_]:
    r"""Flag samples that deviate from their local neighbourhood.

    For every sample a centred window of ``window`` samples (truncated at the
    ends of the curve, ignoring missing samples) gives a local centre and scale;
    the sample is flagged if :math:`|x_i - c_i| > \text{threshold}\cdot s_i`.

    * ``statistic="median"`` (Hampel identifier): :math:`c_i` is the window
      median and :math:`s_i = 1.4826\,\mathrm{MAD}_i`. Robust; recommended.
    * ``statistic="mean"``: :math:`c_i` is the window mean and :math:`s_i` the
      window sample standard deviation.

    Parameters
    ----------
    values : array_like
        Curve values, assumed regularly sampled.
    window : int, optional
        Odd window length in samples (>= 3).
    threshold : float, optional
        Number of local scale units (default 3).
    statistic : {"median", "mean"}, optional
        Local centre/scale estimator.
    min_periods : int, optional
        Minimum number of finite samples in a window for a decision (default 3).

    Returns
    -------
    numpy.ndarray of bool
        Flags. Windows whose scale is zero (perfectly flat) never flag.

    Notes
    -----
    Adapts to slowly varying trends, so it finds *spikes* rather than gradual
    excursions, and it will not flag a feature wider than about half the window.
    The window is in samples; for physical thickness use
    ``window = thickness / step``. Memory is bounded (processed in chunks).

    Examples
    --------
    >>> import numpy as np
    >>> y = np.sin(np.linspace(0, 6, 60)); y[30] += 5.0
    >>> int(np.flatnonzero(rolling_outliers(y, window=7))[0])
    30
    """
    _positive(threshold, "threshold")
    if window < 3 or window % 2 == 0:
        msg = f"window must be an odd integer >= 3, got {window}."
        raise ValueError(msg)
    if statistic not in ("median", "mean"):
        msg = "statistic must be 'median' or 'mean'."
        raise ValueError(msg)
    if min_periods < 1:
        msg = "min_periods must be at least 1."
        raise ValueError(msg)

    y, ok = _prepare(values)
    n = y.size
    flags = np.zeros(n, dtype=bool)
    if n == 0:
        return flags
    work = np.where(ok, y, np.nan)
    half = window // 2
    padded = np.concatenate([np.full(half, np.nan), work, np.full(half, np.nan)])
    windows = sliding_window_view(padded, window)
    chunk = max(1, 2_000_000 // window)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)  # all-NaN windows
        for s in range(0, n, chunk):
            w = windows[s : s + chunk]
            center = work[s : s + chunk]
            count = np.isfinite(w).sum(axis=1)
            if statistic == "median":
                loc = np.nanmedian(w, axis=1)
                scale = _MAD_TO_SIGMA * np.nanmedian(np.abs(w - loc[:, None]), axis=1)
            else:
                loc = np.nanmean(w, axis=1)
                scale = np.nanstd(w, axis=1, ddof=1)
            flags[s : s + chunk] = (
                np.isfinite(center)
                & (count >= min_periods)
                & (scale > 0)
                & (np.abs(center - loc) > threshold * scale)
            )
    return flags


_DETECTORS: dict[str, Callable[..., NDArray[np.bool_]]] = {
    "zscore": zscore_outliers,
    "modified_zscore": modified_zscore_outliers,
    "iqr": iqr_outliers,
    "rolling": rolling_outliers,
    "range": range_outliers,
}


@dataclass(frozen=True, eq=False)
class OutlierResult:
    """Flags produced by :func:`detect_outliers` (nothing has been changed yet).

    Attributes
    ----------
    method : str
        Detection method.
    params : dict
        Parameters used (per-curve for ``"range"`` limits).
    depth : numpy.ndarray
        Depth of the analysed well (read-only), used to make sure the flags are
        only applied to the same sample positions.
    flags : dict of str to numpy.ndarray
        Boolean flags per curve (read-only arrays).
    """

    method: str
    params: dict[str, Any]
    depth: NDArray[np.float64]
    flags: dict[str, NDArray[np.bool_]]

    @property
    def curves(self) -> list[str]:
        """Curves that were analysed."""
        return list(self.flags)

    def n_flagged(self, curve: str) -> int:
        """Return the number of flagged samples of *curve*."""
        return int(self.flags[curve].sum())

    def flagged_depths(self, curve: str) -> NDArray[np.float64]:
        """Depths of the samples flagged in *curve*."""
        return np.asarray(self.depth[self.flags[curve]])

    def to_dataframe(self) -> pd.DataFrame:
        """Return the flags as a boolean DataFrame indexed by depth."""
        table: pd.DataFrame = pd.DataFrame(
            {c: f.copy() for c, f in self.flags.items()},
            index=pd.Index(self.depth.copy(), name="depth"),
        )
        return table

    def summary(self) -> pd.DataFrame:
        """Return ``n_samples``, ``n_flagged`` and ``pct_flagged`` per curve.

        The percentage is relative to the curve's valid samples as seen by the
        detector, approximated by all samples.
        """
        n = int(self.depth.size)
        rows = {
            c: {
                "n_samples": n,
                "n_flagged": int(f.sum()),
                "pct_flagged": 100.0 * float(f.sum()) / n if n else float("nan"),
            }
            for c, f in self.flags.items()
        }
        table: pd.DataFrame = pd.DataFrame.from_dict(rows, orient="index")
        table.index.name = "curve"
        return table

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serialisable summary (flag arrays are not included)."""
        return {
            "method": self.method,
            "params": to_jsonable(self.params),
            "summary": to_jsonable(self.summary()),
        }

    def __str__(self) -> str:
        """Format a compact text report."""
        return f"Outliers ({self.method}, {self.params})\n" + self.summary().to_string(
            float_format=lambda v: f"{v:.3g}"
        )


def _freeze_bool(arr: NDArray[np.bool_]) -> NDArray[np.bool_]:
    out = np.array(arr, dtype=bool, copy=True)
    out.setflags(write=False)
    return out


def detect_outliers(
    well: Well,
    method: OutlierMethod = "modified_zscore",
    curves: str | Iterable[str] | None = None,
    **params: Any,
) -> OutlierResult:
    """Flag outliers in the curves of a well without changing anything.

    Parameters
    ----------
    well : Well
        Well to analyse.
    method : {"zscore", "modified_zscore", "iqr", "rolling", "range"}, optional
        Detection method; see the matching ``*_outliers`` function for the
        mathematics, assumptions and limitations, and for the accepted
        ``params`` (e.g. ``threshold``, ``k``, ``window``, ``lower``, ``upper``).
        For ``"range"`` you may also pass ``limits={curve: (lower, upper)}``;
        then *curves* defaults to the keys of *limits*.
    curves : str or iterable of str, optional
        Curves to analyse (default: all).
    **params
        Method parameters; unknown names raise ``TypeError``.

    Returns
    -------
    OutlierResult
        Flags per curve. Inspect with ``result.summary()``,
        ``result.flagged_depths(curve)`` or ``result.to_dataframe()``; apply with
        :func:`mask_outliers`.

    Raises
    ------
    ValueError
        If *method* is unknown or parameters are invalid.
    TypeError
        If a parameter is not accepted by the method.
    CurveNotFoundError
        If a named curve does not exist.

    Examples
    --------
    >>> w = Well("W", [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0],
    ...          {"GR": [10.0, 11.0, 9.0, 10.0, 12.0, 11.0, 10.0, 95.0]})
    >>> res = detect_outliers(w, "modified_zscore")
    >>> res.flagged_depths("GR").tolist()
    [8.0]
    """
    if method not in _DETECTORS:
        msg = f"Unknown outlier method {method!r}; use one of {sorted(_DETECTORS)}."
        raise ValueError(msg)

    limits: Mapping[str, tuple[float | None, float | None]] | None = None
    if method == "range" and "limits" in params:
        limits = params.pop("limits")
        if curves is None and limits is not None:
            curves = list(limits)
    names = resolve_curves(well, curves)

    func = _DETECTORS[method]
    allowed = [p for p in inspect.signature(func).parameters if p != "values"]
    bad = [p for p in params if p not in allowed]
    if bad:
        msg = (
            f"Parameter(s) {bad} not accepted by method {method!r}; allowed: {allowed}."
        )
        raise TypeError(msg)

    flags: dict[str, NDArray[np.bool_]] = {}
    for name in names:
        values = well.get_curve(name).to_numpy()
        if limits is not None:
            lo, hi = limits.get(name, (None, None))
            if lo is None and hi is None:
                msg = f"No limits given for curve {name!r}."
                raise ValueError(msg)
            flags[name] = _freeze_bool(range_outliers(values, lo, hi))
        else:
            flags[name] = _freeze_bool(func(values, **params))

    recorded = dict(params)
    if limits is not None:
        recorded["limits"] = {k: list(v) for k, v in limits.items()}
    depth = np.array(well.depth, copy=True)
    depth.setflags(write=False)
    return OutlierResult(method, recorded, depth, flags)


def mask_outliers(
    well: Well,
    flags: OutlierResult | Mapping[str, ArrayLike],
    *,
    curves: str | Iterable[str] | None = None,
    suffix: str | None = None,
) -> Well:
    """Set flagged samples to ``NaN`` (an explicit, recorded step).

    Parameters
    ----------
    well : Well
        Well to process (not modified).
    flags : OutlierResult or mapping
        Either the result of :func:`detect_outliers` for *this* well, or a
        mapping ``{curve: boolean array}``. A mapping lets you combine or edit
        flags first, e.g. ``{"GR": r1.flags["GR"] & r2.flags["GR"]}``.
    curves : str or iterable of str, optional
        Restrict to some of the flagged curves (default: all in *flags*).
    suffix : str, optional
        Keep the original curves and add masked versions as ``<curve><suffix>``.

    Returns
    -------
    Well
        New well; the masked sample counts are recorded in :attr:`Well.history`.

    Raises
    ------
    WellDataError
        If an ``OutlierResult`` was computed for a different depth axis, or a
        flag array has the wrong length.
    CurveNotFoundError
        If a flagged curve does not exist in *well*.
    """
    if isinstance(flags, OutlierResult):
        if flags.depth.shape != well.depth.shape or not np.array_equal(
            flags.depth, well.depth
        ):
            msg = (
                "These flags were computed for a different depth axis; "
                "re-run detect_outliers on this well."
            )
            raise WellDataError(msg)
        flag_map: dict[str, NDArray[np.bool_]] = dict(flags.flags)
        method: str | None = flags.method
        params: dict[str, Any] = dict(flags.params)
    else:
        flag_map = {}
        for k, v in flags.items():
            arr = np.asarray(v, dtype=bool)
            if arr.shape != well.depth.shape:
                msg = (
                    f"Flags for {k!r} have shape {arr.shape}, expected "
                    f"{well.depth.shape}."
                )
                raise WellDataError(msg)
            flag_map[k] = arr
        method, params = None, {}

    names = resolve_curves(well, curves if curves is not None else list(flag_map))
    missing = [n for n in names if n not in flag_map]
    if missing:
        msg = f"No flags provided for curve(s) {missing}."
        raise WellDataError(msg)

    results: dict[str, NDArray[np.float64]] = {}
    counts: dict[str, int] = {}
    for n in names:
        values = np.array(well.get_curve(n).to_numpy(), dtype=np.float64, copy=True)
        newly = flag_map[n] & np.isfinite(values)
        values[newly] = np.nan
        results[n] = values
        counts[n] = int(newly.sum())

    to_store = results if suffix else {n: v for n, v in results.items() if counts[n]}
    return store_curves(
        well,
        to_store,
        suffix=suffix,
        operation="mask_outliers",
        parameters={"method": method, "params": to_jsonable(params), "suffix": suffix},
        notes=f"samples set to NaN per curve: {counts}",
        description_note="outliers masked",
    )

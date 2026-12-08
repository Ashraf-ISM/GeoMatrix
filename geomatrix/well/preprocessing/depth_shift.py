"""Depth-shift estimation (cross-correlation) and curve shifting.

Separate logging runs (for example density/neutron versus resistivity) frequently
exhibit a small constant depth mismatch. :func:`estimate_depth_shift` inspects the
lagged Pearson cross-correlation between a reference curve and a target curve
without modifying the well; :func:`shift_curve` explicitly applies a chosen shift
using the validated interpolation rules (never extrapolating or bridging NaN gaps).

Sign convention
---------------
A **positive** ``shift`` shifts the target curve **downward** (towards larger
depths): ``shifted(z) = original(z - shift)``. Consequently, if a marker peak
appears at 100 m in ``reference`` and at 99 m in ``target`` (too shallow by 1 m),
:func:`estimate_depth_shift` returns ``shift = +1.0``, and passing that value
directly to :func:`shift_curve` aligns ``target`` onto ``reference``.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, cast

import numpy as np
from numpy.typing import NDArray

from geomatrix.exceptions import InvalidDepthError, WellDataError
from geomatrix.utils.serialization import to_jsonable
from geomatrix.well import depth as _depth
from geomatrix.well.depth import InterpolationMethod
from geomatrix.well.preprocessing._common import resolve_curves

if TYPE_CHECKING:
    from geomatrix.well.models import Well


@dataclass(frozen=True)
class DepthShiftResult:
    """Result of cross-correlation depth-shift estimation.

    Attributes
    ----------
    reference : str
        Reference curve name (held fixed).
    target : str
        Target curve name whose lag was estimated.
    shift : float
        Recommended depth shift to pass to :func:`shift_curve`, in the well's
        depth unit (positive shifts *target* downward).
    correlation : float
        Pearson correlation coefficient at the optimal lag.
    lags : numpy.ndarray
        Evaluated depth lags (read-only), same unit as *shift*.
    correlations : numpy.ndarray
        Pearson correlation at each lag (``NaN`` where overlap was insufficient
        or a curve was constant; read-only).
    n_overlap : int
        Number of finite overlapping sample pairs at the optimal lag.
    depth_unit : str
        Depth unit of *shift* and *lags*.
    """

    reference: str
    target: str
    shift: float
    correlation: float
    lags: NDArray[np.float64]
    correlations: NDArray[np.float64]
    n_overlap: int
    depth_unit: str

    def to_dict(self) -> dict[str, Any]:
        """Return a strictly JSON-serialisable dictionary."""
        return cast(
            "dict[str, Any]",
            to_jsonable(
                {
                    "reference": self.reference,
                    "target": self.target,
                    "shift": self.shift,
                    "correlation": self.correlation,
                    "n_overlap": self.n_overlap,
                    "depth_unit": self.depth_unit,
                    "lags": self.lags.tolist(),
                    "correlations": self.correlations.tolist(),
                }
            ),
        )


def _pearson(
    a: NDArray[np.float64], b: NDArray[np.float64], min_overlap: int
) -> tuple[float, int]:
    """Return ``(r, n_overlap)`` over finite overlapping pairs, or ``(nan, n)``."""
    ok = np.isfinite(a) & np.isfinite(b)
    n = int(ok.sum())
    if n < min_overlap:
        return float("nan"), n
    xa = a[ok] - float(np.mean(a[ok]))
    xb = b[ok] - float(np.mean(b[ok]))
    denom = float(np.sqrt(np.dot(xa, xa) * np.dot(xb, xb)))
    if denom == 0.0:
        return float("nan"), n
    r = float(np.clip(np.dot(xa, xb) / denom, -1.0, 1.0))
    return r, n


def estimate_depth_shift(
    well: Well,
    reference: str,
    target: str,
    *,
    max_shift: float,
    min_overlap: int = 10,
    depth_range: tuple[float, float] | None = None,
) -> DepthShiftResult:
    """Estimate the constant depth shift aligning *target* onto *reference*.

    The well must have a strictly increasing, regular depth grid (resample first
    otherwise). Correlation is computed over finite overlapping pairs at every
    integer sample lag ``|k * step| <= max_shift``. The well is never modified.

    Parameters
    ----------
    well : Well
        Source well.
    reference, target : str
        Curve names to correlate (for example ``"GR"`` and ``"GR_RUN2"``).
    max_shift : float
        Maximum absolute lag to search, in the well's depth unit (``>= 0``).
    min_overlap : int, optional
        Minimum number of finite overlapping samples required at a lag (default 10).
    depth_range : tuple of float, optional
        Optional ``(top, base)`` interval on which to compute the correlation.

    Returns
    -------
    DepthShiftResult
        Optimal shift, peak correlation and the full lag-correlation curve.

    Raises
    ------
    CurveNotFoundError
        If *reference* or *target* does not exist.
    InvalidDepthError
        If depth is not strictly increasing or not regularly sampled.
    ValueError
        If *max_shift* is negative/non-finite or *min_overlap* < 2.
    WellDataError
        If no lag has enough non-constant finite overlapping samples.

    Notes
    -----
    Cross-correlation estimates a **constant** bulk shift; it cannot detect
    depth-varying stretch/squeeze, and periodic or strongly trended lithologies
    can produce secondary correlation peaks. Always inspect ``lags`` and
    ``correlations`` (or plot before/after) before applying a shift.
    """
    if not np.isfinite(max_shift) or max_shift < 0:
        msg = f"max_shift must be finite and >= 0, got {max_shift!r}."
        raise ValueError(msg)
    if min_overlap < 2:
        msg = f"min_overlap must be at least 2, got {min_overlap}."
        raise ValueError(msg)
    well.get_curve_info(reference)
    well.get_curve_info(target)

    work = well.slice_depth(*depth_range) if depth_range is not None else well
    _depth.check_strictly_increasing(work.depth)
    info = work.sampling
    if not info.is_regular or not np.isfinite(info.step) or info.step <= 0:
        msg = (
            "estimate_depth_shift requires a regular depth grid; "
            "resample the well first with well.resample(step)."
        )
        raise InvalidDepthError(msg)

    step = float(info.step)
    ref = np.asarray(work.get_curve(reference).to_numpy(), dtype=np.float64)
    tgt = np.asarray(work.get_curve(target).to_numpy(), dtype=np.float64)
    max_k = int(np.floor(max_shift / step + 1e-9))

    ks = np.arange(-max_k, max_k + 1, dtype=int)
    lags = ks.astype(np.float64) * step
    corrs = np.full(ks.size, np.nan, dtype=np.float64)
    overlaps = np.zeros(ks.size, dtype=int)

    for idx, k in enumerate(ks):
        if k > 0:
            a, b = ref[k:], tgt[:-k]
        elif k < 0:
            a, b = ref[:k], tgt[-k:]
        else:
            a, b = ref, tgt
        corrs[idx], overlaps[idx] = _pearson(a, b, min_overlap)

    finite = np.isfinite(corrs)
    if not finite.any():
        msg = (
            f"Could not estimate a shift between {reference!r} and {target!r}: "
            f"no lag had >= {min_overlap} finite non-constant overlapping samples."
        )
        raise WellDataError(msg)

    best_idx = int(np.nanargmax(corrs))
    lags.setflags(write=False)
    corrs.setflags(write=False)
    return DepthShiftResult(
        reference=reference,
        target=target,
        shift=float(lags[best_idx]),
        correlation=float(corrs[best_idx]),
        lags=lags,
        correlations=corrs,
        n_overlap=int(overlaps[best_idx]),
        depth_unit=well.depth_unit,
    )


def shift_curve(
    well: Well,
    curves: str | Iterable[str],
    shift: float,
    *,
    method: InterpolationMethod = "linear",
    max_gap: float | None = None,
    suffix: str | None = None,
) -> Well:
    """Shift one or more curves along the depth axis onto the well's depth grid.

    Positive *shift* moves curve values **downward** (to larger depths):
    ``new(z) = old(z - shift)``. Interpolation uses
    :func:`geomatrix.well.depth.interpolate_curve`, so values outside the
    shifted depth range become ``NaN`` (never extrapolated) and NaN holes are
    never bridged.

    Parameters
    ----------
    well : Well
        Source well (never modified).
    curves : str or iterable of str
        Curve name(s) to shift.
    shift : float
        Depth offset in the well's depth unit (positive = shift downward).
    method : {"linear", "nearest"}, optional
        Interpolation method (use ``"nearest"`` for discrete curves).
    max_gap : float, optional
        Maximum original sampling interval across which values are interpolated.
    suffix : str, optional
        If provided, keep the original curves and store shifted results under
        ``f"{name}{suffix}"``.

    Returns
    -------
    Well
        New well with shifted curve(s) and a :class:`ProcessingStep` in history.

    Raises
    ------
    ValueError
        If *shift* is non-finite or *curves* is empty.
    InvalidDepthError
        If depth is not strictly increasing.
    CurveNotFoundError
        If a curve does not exist.
    """
    if not np.isfinite(shift):
        msg = f"shift must be finite, got {shift!r}."
        raise ValueError(msg)
    names = resolve_curves(well, curves)
    if not names:
        msg = "Specify at least one curve to shift."
        raise ValueError(msg)
    depth = np.asarray(well.depth, dtype=np.float64)
    _depth.check_strictly_increasing(depth)

    out_curves = {
        n: np.asarray(well.get_curve(n).to_numpy(), dtype=np.float64).copy()
        for n in well.curves
    }
    out_info = dict(well.curve_info)
    shifted_depth = depth + float(shift)
    affected: list[str] = []

    for name in names:
        arr = np.asarray(well.get_curve(name).to_numpy(), dtype=np.float64)
        shifted_arr = _depth.interpolate_curve(
            shifted_depth, arr, depth, method=method, max_gap=max_gap
        )
        target_name = f"{name}{suffix}" if suffix else name
        out_curves[target_name] = shifted_arr
        if suffix:
            src_info = well.get_curve_info(name)
            from dataclasses import replace

            out_info[target_name] = replace(src_info, mnemonic=target_name)
        affected.append(target_name)

    note = f"shifted {len(names)} curve(s) by {float(shift):+g} {well.depth_unit}"
    return well._evolve_logged(
        "shift_curve",
        {
            "curves": list(names),
            "shift": float(shift),
            "method": method,
            "max_gap": max_gap,
            "suffix": suffix,
        },
        affected=affected,
        notes=note.strip(),
        curves=out_curves,
        curve_info=out_info,
    )


__all__ = ["DepthShiftResult", "estimate_depth_shift", "shift_curve"]

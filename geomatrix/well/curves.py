"""Curve comparison utilities."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike

from geomatrix.exceptions import WellDataError


@dataclass(frozen=True)
class CurveComparison:
    """Sample-by-sample comparison of two curves on the same depth axis.

    Differences are ``a - b`` and are computed only where *both* curves have
    finite values.

    Attributes
    ----------
    name_a, name_b : str
        Curve names.
    unit_a, unit_b : str
        Curve units as recorded in the well(s).
    units_match : bool
        ``True`` if the units are identical after stripping whitespace. Values
        are **not** converted: differing units make the statistics below
        physically meaningless.
    n_samples : int
        Number of samples compared.
    n_both_valid, n_only_a, n_only_b, n_neither : int
        Counts of samples by validity pattern.
    mean_diff, mean_abs_diff, max_abs_diff, rmse : float
        Difference statistics (``nan`` when there is no overlap).
    correlation : float
        Pearson correlation over the overlap (``nan`` if fewer than two
        overlapping samples or either curve is constant there).
    """

    name_a: str
    name_b: str
    unit_a: str
    unit_b: str
    units_match: bool
    n_samples: int
    n_both_valid: int
    n_only_a: int
    n_only_b: int
    n_neither: int
    mean_diff: float
    mean_abs_diff: float
    max_abs_diff: float
    rmse: float
    correlation: float

    def to_dict(self) -> dict[str, str | int | float | bool]:
        """Return the fields as a plain dictionary (JSON-serialisable)."""
        return dict(self.__dict__)


def compare_arrays(
    a: ArrayLike,
    b: ArrayLike,
    *,
    name_a: str = "a",
    name_b: str = "b",
    unit_a: str = "",
    unit_b: str = "",
) -> CurveComparison:
    """Compare two equally long curves.

    Parameters
    ----------
    a, b : array_like
        Curve values; ``NaN`` and ``inf`` count as missing.
    name_a, name_b, unit_a, unit_b : str, optional
        Labels carried into the result.

    Returns
    -------
    CurveComparison
        Comparison statistics.

    Raises
    ------
    WellDataError
        If the curves differ in length.

    Examples
    --------
    >>> cmp = compare_arrays([1.0, 2.0, 3.0], [1.0, 2.0, 5.0])
    >>> cmp.max_abs_diff
    2.0
    """
    x = np.asarray(a, dtype=np.float64)
    y = np.asarray(b, dtype=np.float64)
    if x.shape != y.shape or x.ndim != 1:
        msg = f"Curves must be 1-D and of equal length, got {x.shape} and {y.shape}."
        raise WellDataError(msg)

    vx = np.isfinite(x)
    vy = np.isfinite(y)
    both = vx & vy
    n_both = int(both.sum())
    nan = float("nan")

    if n_both == 0:
        mean_d = mean_abs = max_abs = rmse = corr = nan
    else:
        xs, ys = x[both], y[both]
        d = xs - ys
        mean_d = float(d.mean())
        mean_abs = float(np.abs(d).mean())
        max_abs = float(np.abs(d).max())
        rmse = float(np.sqrt(np.mean(d**2)))
        xc, yc = xs - xs.mean(), ys - ys.mean()
        denom = float(np.sqrt((xc**2).sum() * (yc**2).sum()))
        corr = float((xc * yc).sum() / denom) if n_both > 1 and denom > 0 else nan

    ua, ub = unit_a.strip(), unit_b.strip()
    return CurveComparison(
        name_a=name_a,
        name_b=name_b,
        unit_a=ua,
        unit_b=ub,
        units_match=ua == ub,
        n_samples=int(x.size),
        n_both_valid=n_both,
        n_only_a=int((vx & ~vy).sum()),
        n_only_b=int((~vx & vy).sum()),
        n_neither=int((~vx & ~vy).sum()),
        mean_diff=mean_d,
        mean_abs_diff=mean_abs,
        max_abs_diff=max_abs,
        rmse=rmse,
        correlation=corr,
    )

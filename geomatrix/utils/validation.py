"""Input validation helpers shared by the scientific modules."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
from numpy.typing import ArrayLike, NDArray

from geomatrix.exceptions import WellDataError


def as_float_array(values: ArrayLike, name: str) -> NDArray[np.float64]:
    """Convert *values* to a new one-dimensional ``float64`` array.

    The input is always copied, so later changes to the caller's data can never
    leak into GeoMatrix objects (and vice versa).

    Parameters
    ----------
    values : array_like
        Numeric data. Non-numeric entries raise an error.
    name : str
        Name used in error messages.

    Returns
    -------
    numpy.ndarray
        One-dimensional ``float64`` copy of the input.

    Raises
    ------
    WellDataError
        If the data are not numeric or not one-dimensional.

    Examples
    --------
    >>> as_float_array([1, 2, 3], "x")
    array([1., 2., 3.])
    """
    try:
        arr = np.array(values, dtype=np.float64, copy=True)
    except (TypeError, ValueError) as exc:
        msg = f"'{name}' must contain numeric values: {exc}"
        raise WellDataError(msg) from exc
    if arr.ndim != 1:
        msg = f"'{name}' must be one-dimensional, got {arr.ndim} dimensions."
        raise WellDataError(msg)
    return arr


def check_names_unique(names: Sequence[Any], what: str = "curve") -> None:
    """Raise :class:`WellDataError` if *names* contains duplicates.

    Parameters
    ----------
    names : sequence
        Names to check.
    what : str, optional
        Noun used in the error message.

    Raises
    ------
    WellDataError
        If any name occurs more than once.
    """
    seen: set[Any] = set()
    dups: list[Any] = []
    for n in names:
        if n in seen and n not in dups:
            dups.append(n)
        seen.add(n)
    if dups:
        msg = f"Duplicate {what} names: {dups}."
        raise WellDataError(msg)

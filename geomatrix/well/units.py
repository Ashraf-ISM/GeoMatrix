"""Unit handling for well data.

Only what Phase 1 needs is implemented: normalisation of unit strings and
conversion between the two depth units that dominate LAS files, metres and
international feet.

Limitations
-----------
* Only depth units are converted. Curve units (e.g. ``GAPI``, ``G/CC``) are
  reported but never changed, because physical unit conversion is
  curve-specific.
* The *international* foot (exactly 0.3048 m) is used. The US survey foot
  (1200/3937 m) differs by about 2 ppm and is deliberately not aliased to
  ``ft``.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike, NDArray

#: Metres per canonical depth unit.
DEPTH_UNIT_IN_METRES: dict[str, float] = {"m": 1.0, "ft": 0.3048}

# LAS files are inconsistent about depth-unit spelling. ``F`` is accepted *only*
# for the depth axis, where it is overwhelmingly used for feet.
_DEPTH_ALIASES: dict[str, str] = {
    "m": "m",
    "meter": "m",
    "meters": "m",
    "metre": "m",
    "metres": "m",
    "ft": "ft",
    "f": "ft",
    "foot": "ft",
    "feet": "ft",
}

_TIME_UNITS = frozenset({"s", "sec", "secs", "second", "seconds", "ms", "us", "min"})


def normalize_unit(unit: str | None) -> str:
    """Strip surrounding whitespace from a unit string (``None`` -> ``""``).

    Parameters
    ----------
    unit : str or None
        Unit as found in a file.

    Returns
    -------
    str
        The stripped unit; case is preserved because units such as ``mV`` and
        ``MV`` differ.

    Examples
    --------
    >>> normalize_unit("  GAPI ")
    'GAPI'
    >>> normalize_unit(None)
    ''
    """
    return "" if unit is None else str(unit).strip()


def normalize_depth_unit(unit: str | None) -> str | None:
    """Map a depth-unit spelling to ``"m"`` or ``"ft"``.

    Parameters
    ----------
    unit : str or None
        Unit string such as ``"M"``, ``"METRES"``, ``"FT"`` or ``"F"``.

    Returns
    -------
    str or None
        ``"m"`` or ``"ft"``; ``None`` if the unit is not recognised.

    Examples
    --------
    >>> normalize_depth_unit("METRES")
    'm'
    >>> normalize_depth_unit("F")
    'ft'
    >>> normalize_depth_unit("furlong") is None
    True
    """
    return _DEPTH_ALIASES.get(normalize_unit(unit).lower())


def is_time_unit(unit: str | None) -> bool:
    """Return ``True`` if *unit* looks like a time unit (time-indexed log).

    Examples
    --------
    >>> is_time_unit("ms")
    True
    >>> is_time_unit("m")
    False
    """
    return normalize_unit(unit).lower() in _TIME_UNITS


def depth_conversion_factor(from_unit: str, to_unit: str) -> float:
    """Return the factor that converts depths from *from_unit* to *to_unit*.

    Parameters
    ----------
    from_unit, to_unit : str
        Depth units (any spelling accepted by :func:`normalize_depth_unit`).

    Returns
    -------
    float
        Multiplicative factor.

    Raises
    ------
    ValueError
        If either unit is not a recognised depth unit.

    Examples
    --------
    >>> depth_conversion_factor("ft", "m")
    0.3048
    >>> depth_conversion_factor("m", "m")
    1.0
    """
    src = normalize_depth_unit(from_unit)
    dst = normalize_depth_unit(to_unit)
    for original, canon in ((from_unit, src), (to_unit, dst)):
        if canon is None:
            msg = (
                f"Unrecognised depth unit {original!r}; supported units are "
                f"{sorted(DEPTH_UNIT_IN_METRES)}."
            )
            raise ValueError(msg)
    assert src is not None
    assert dst is not None
    return DEPTH_UNIT_IN_METRES[src] / DEPTH_UNIT_IN_METRES[dst]


def convert_depth(
    depth: ArrayLike, from_unit: str, to_unit: str
) -> NDArray[np.float64]:
    """Convert depth values between ``m`` and ``ft``.

    Parameters
    ----------
    depth : array_like
        Depth values. The input is not modified.
    from_unit, to_unit : str
        Depth units.

    Returns
    -------
    numpy.ndarray
        New array of converted depths.

    Raises
    ------
    ValueError
        If a unit is not recognised.

    Examples
    --------
    >>> convert_depth([0.0, 100.0], "m", "ft").round(4).tolist()
    [0.0, 328.084]
    """
    factor = depth_conversion_factor(from_unit, to_unit)
    return np.asarray(depth, dtype=np.float64) * factor

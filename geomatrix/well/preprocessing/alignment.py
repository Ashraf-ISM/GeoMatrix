"""Depth alignment of several wells onto a common grid."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from typing import Literal

import numpy as np
from numpy.typing import NDArray

from geomatrix.exceptions import InvalidDepthError
from geomatrix.well import depth as _depth
from geomatrix.well.depth import InterpolationMethod
from geomatrix.well.models import Well
from geomatrix.well.units import normalize_depth_unit

Overlap = Literal["intersection", "union"]


def _in_common_unit(
    wells: list[Well], depth_unit: str | None
) -> tuple[list[Well], str]:
    unit = depth_unit if depth_unit is not None else wells[0].depth_unit
    canon = normalize_depth_unit(unit)
    if canon is None:
        msg = (
            f"Unrecognised depth unit {unit!r}; pass depth_unit='m' or 'ft' "
            "(or fix the unit of the first well)."
        )
        raise ValueError(msg)
    converted = [
        w
        if normalize_depth_unit(w.depth_unit) == canon and w.depth_unit == unit
        else w.to_depth_unit(canon)
        for w in wells
    ]
    return converted, canon


def common_depth_grid(
    wells: Iterable[Well],
    step: float,
    *,
    overlap: Overlap = "intersection",
    origin: float = 0.0,
    depth_unit: str | None = None,
) -> NDArray[np.float64]:
    """Build one regular depth grid that suits several wells.

    The grid is the set of ``origin + k * step`` inside the chosen depth range,
    expressed in a single depth unit. Because it is anchored to *origin*,
    separately built grids with the same ``step`` and ``origin`` agree exactly
    wherever they overlap.

    Parameters
    ----------
    wells : iterable of Well
        Wells (at least one, none empty).
    step : float
        Grid spacing in the target depth unit.
    overlap : {"intersection", "union"}, optional
        ``"intersection"`` (default) keeps only depths covered by *every* well;
        ``"union"`` spans from the shallowest top to the deepest base (curves of
        wells that do not reach a depth will be ``NaN`` there after alignment).
    origin : float, optional
        Anchor of the lattice (default 0).
    depth_unit : str, optional
        Target unit (default: the first well's). Wells in another unit are
        converted.

    Returns
    -------
    numpy.ndarray
        The grid, in the target unit.

    Raises
    ------
    ValueError
        If *wells* is empty or a unit is not recognised.
    InvalidDepthError
        If a well is empty, or the intersection is empty or contains no grid
        point.
    """
    items = list(wells)
    if not items:
        msg = "At least one well is required."
        raise ValueError(msg)
    if overlap not in ("intersection", "union"):
        msg = "overlap must be 'intersection' or 'union'."
        raise ValueError(msg)
    empties = [w.name for w in items if w.n_samples == 0]
    if empties:
        msg = f"Cannot align empty well(s): {empties}."
        raise InvalidDepthError(msg)
    converted, _ = _in_common_unit(items, depth_unit)
    tops = [w.top for w in converted]
    bases = [w.base for w in converted]
    lo, hi = (
        (max(tops), min(bases))
        if overlap == "intersection"
        else (min(tops), max(bases))
    )
    if hi < lo:
        msg = "The wells have no depth interval in common; use overlap='union'."
        raise InvalidDepthError(msg)
    grid = _depth.lattice_grid(lo, hi, step, origin)
    if grid.size == 0:
        msg = (
            f"No grid point (step {step:g}) falls inside the depth range {lo:g}-{hi:g}."
        )
        raise InvalidDepthError(msg)
    return grid


def align_wells(
    wells: Iterable[Well],
    step: float,
    *,
    overlap: Overlap = "intersection",
    origin: float = 0.0,
    depth_unit: str | None = None,
    method: InterpolationMethod | Mapping[str, InterpolationMethod] = "linear",
    max_gap: float | None = None,
) -> list[Well]:
    """Resample several wells onto one common regular depth grid.

    Every returned well shares *identical* depth values (and unit), so curves can
    be compared or stacked sample by sample. Resampling follows
    :meth:`geomatrix.well.Well.resample`: nothing is extrapolated and NaN holes
    are not filled.

    Parameters
    ----------
    wells : iterable of Well
        Wells to align (each needs strictly increasing depth).
    step, overlap, origin, depth_unit
        See :func:`common_depth_grid`.
    method, max_gap
        Interpolation options, as for :meth:`~geomatrix.well.Well.resample`.

    Returns
    -------
    list of Well
        Aligned wells in the input order.

    Raises
    ------
    InvalidDepthError
        If depths are unsorted/duplicated (fix them first) or no common grid
        exists.
    """
    items = list(wells)
    grid = common_depth_grid(
        items, step, overlap=overlap, origin=origin, depth_unit=depth_unit
    )
    converted, _ = _in_common_unit(items, depth_unit)
    return [w.resample(depth=grid, method=method, max_gap=max_gap) for w in converted]

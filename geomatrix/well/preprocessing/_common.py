"""Shared helpers for the preprocessing operations."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import replace
from typing import Any

import numpy as np
from numpy.typing import NDArray

from geomatrix.exceptions import DuplicateCurveError
from geomatrix.well.models import CurveInfo, Well


def resolve_curves(well: Well, curves: str | Iterable[str] | None) -> list[str]:
    """Return the validated list of curve names an operation should act on.

    Parameters
    ----------
    well : Well
        Well providing the curves.
    curves : str, iterable of str or None
        ``None`` selects every curve; a string selects one.

    Raises
    ------
    CurveNotFoundError
        If a name does not exist in *well*.
    """
    if curves is None:
        return well.curves
    names = [curves] if isinstance(curves, str) else list(dict.fromkeys(curves))
    for n in names:
        well.get_curve_info(n)  # raises CurveNotFoundError with a helpful message
    return names


def store_curves(
    well: Well,
    results: Mapping[str, NDArray[np.float64]],
    *,
    suffix: str | None,
    operation: str,
    parameters: Mapping[str, Any],
    notes: str = "",
    description_note: str = "",
    unit: str | None = None,
) -> Well:
    """Return a new well in which *results* replace (or are added next to) curves.

    Parameters
    ----------
    well : Well
        Source well (never modified).
    results : mapping of str to numpy.ndarray
        Processed values keyed by the *source* curve name.
    suffix : str or None
        ``None`` replaces the curves in place (in the returned well). A string
        keeps the originals and adds each result as ``<name><suffix>``.
    operation, parameters, notes
        Recorded in :attr:`Well.history`.
    description_note : str, optional
        Appended to the curve description, e.g. ``"smoothed (gaussian)"``.
    unit : str, optional
        New unit for the processed curves (e.g. ``""`` after normalisation);
        ``None`` keeps the original unit.

    Raises
    ------
    DuplicateCurveError
        If a suffixed name already exists or equals the depth mnemonic.
    """
    curves = {n: well._curves[n] for n in well.curves}
    info = dict(well.curve_info)

    def _described(ci: CurveInfo, name: str) -> CurveInfo:
        desc = ci.description
        if description_note:
            desc = f"{desc} [{description_note}]" if desc else f"[{description_note}]"
        return replace(
            ci,
            mnemonic=name,
            description=desc,
            unit=ci.unit if unit is None else unit,
        )

    for name, values in results.items():
        if suffix is None:
            curves[name] = values
            info[name] = _described(info[name], name)
        else:
            new_name = f"{name}{suffix}"
            if new_name in curves or new_name == well.depth_name:
                msg = (
                    f"Cannot add curve {new_name!r}: the name is already in use. "
                    "Choose a different suffix or drop the existing curve first."
                )
                raise DuplicateCurveError(msg)
            curves[new_name] = values
            info[new_name] = _described(info[name], new_name)

    return well._evolve_logged(
        operation,
        parameters,
        affected=list(results),
        notes=notes,
        curves=curves,
        curve_info=info,
    )

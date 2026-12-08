"""Formation tops, geological intervals and zonal well-log statistics.

Formation tops mark geological boundaries along a well's measured depth axis.
A :class:`FormationTop` can represent either a *pick* (a single top depth,
``base=None``) or an explicit *zone* (both ``depth`` and ``base``). From an
ordered set of picks, :func:`derive_zone_intervals` derives contiguous
stratigraphic intervals and :func:`zonal_statistics` computes per-zone curve
summaries without double-counting boundary samples.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from os import PathLike
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd

if TYPE_CHECKING:
    from geomatrix.well.models import Well


@dataclass(frozen=True)
class FormationTop:
    """A stratigraphic marker (pick) or explicit depth interval along a well.

    Attributes
    ----------
    name : str
        Formation or marker name (non-empty).
    depth : float
        Top measured depth in the well's depth unit.
    base : float or None, optional
        Optional explicit base depth (must exceed *depth*). When ``None``, the
        marker is a point pick whose interval extends to the next deeper pick.
    description : str, optional
        Optional geological note or lithology description.
    color : str or None, optional
        Optional display colour used by visualisations.
    """

    name: str
    depth: float
    base: float | None = None
    description: str = ""
    color: str | None = None

    def __post_init__(self) -> None:
        """Validate and normalise top fields."""
        clean = str(self.name).strip()
        if not clean:
            msg = "FormationTop name must be a non-empty string."
            raise ValueError(msg)
        object.__setattr__(self, "name", clean)
        top = float(self.depth)
        if not np.isfinite(top):
            msg = f"FormationTop {clean!r} depth must be finite, got {self.depth!r}."
            raise ValueError(msg)
        object.__setattr__(self, "depth", top)
        if self.base is not None:
            b = float(self.base)
            if not np.isfinite(b) or b <= top:
                msg = (
                    f"FormationTop {clean!r} base ({self.base!r}) must be finite "
                    f"and strictly greater than depth ({top})."
                )
                raise ValueError(msg)
            object.__setattr__(self, "base", b)
        object.__setattr__(self, "description", str(self.description))

    @property
    def is_interval(self) -> bool:
        """``True`` when an explicit *base* depth is set."""
        return self.base is not None

    @property
    def thickness(self) -> float | None:
        """Interval thickness (``base - depth``), or ``None`` for a point pick."""
        return None if self.base is None else self.base - self.depth

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serialisable dictionary."""
        return {
            "name": self.name,
            "depth": self.depth,
            "base": self.base,
            "description": self.description,
            "color": self.color,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> FormationTop:
        """Construct a :class:`FormationTop` from a mapping."""
        return cls(
            name=str(data["name"]),
            depth=float(data["depth"]),
            base=None if data.get("base") is None else float(data["base"]),
            description=str(data.get("description", "")),
            color=None if data.get("color") is None else str(data["color"]),
        )


@dataclass(frozen=True)
class ZoneInterval:
    """A resolved ``[top, base]`` depth zone derived from formation tops.

    Attributes
    ----------
    name : str
        Zone or formation name.
    top, base : float
        Depth bounds (``top < base``).
    color : str or None
        Optional display colour.
    description : str
        Optional description.
    explicit : bool
        ``True`` if *base* came from an explicit interval top rather than being
        inferred from the next deeper pick.
    """

    name: str
    top: float
    base: float
    color: str | None = None
    description: str = ""
    explicit: bool = False

    @property
    def thickness(self) -> float:
        """Measured-depth thickness ``base - top``."""
        return self.base - self.top


def derive_zone_intervals(
    tops: Sequence[FormationTop],
    *,
    well_base: float | None = None,
) -> tuple[ZoneInterval, ...]:
    """Derive depth intervals from formation tops.

    * Tops with an explicit :attr:`FormationTop.base` keep ``[depth, base]``.
    * Point picks (``base=None``) are ordered by depth; each pick spans from its
      depth to the next deeper pick, and the deepest pick spans to *well_base*
      when ``well_base`` is provided and strictly deeper than the pick.

    Parameters
    ----------
    tops : sequence of FormationTop
        Formation tops or explicit intervals.
    well_base : float, optional
        Bottom measured depth of the well, used to close the deepest point pick.

    Returns
    -------
    tuple of ZoneInterval
        Intervals sorted by ``(top, base, name)``.
    """
    intervals: list[ZoneInterval] = []
    picks: list[FormationTop] = []
    for t in tops:
        if t.base is not None:
            intervals.append(
                ZoneInterval(
                    name=t.name,
                    top=t.depth,
                    base=t.base,
                    color=t.color,
                    description=t.description,
                    explicit=True,
                )
            )
        else:
            picks.append(t)

    picks.sort(key=lambda t: (t.depth, t.name))
    for i, pick in enumerate(picks):
        if i + 1 < len(picks):
            nxt = picks[i + 1].depth
            if nxt > pick.depth:
                intervals.append(
                    ZoneInterval(
                        name=pick.name,
                        top=pick.depth,
                        base=nxt,
                        color=pick.color,
                        description=pick.description,
                        explicit=False,
                    )
                )
        elif (
            well_base is not None and np.isfinite(well_base) and well_base > pick.depth
        ):
            intervals.append(
                ZoneInterval(
                    name=pick.name,
                    top=pick.depth,
                    base=float(well_base),
                    color=pick.color,
                    description=pick.description,
                    explicit=False,
                )
            )

    intervals.sort(key=lambda z: (z.top, z.base, z.name))
    return tuple(intervals)


def tops_from_dataframe(
    df: pd.DataFrame,
    *,
    name_col: str = "name",
    depth_col: str = "depth",
    base_col: str | None = "base",
    description_col: str | None = "description",
    color_col: str | None = "color",
) -> tuple[FormationTop, ...]:
    """Build :class:`FormationTop` objects from a :class:`pandas.DataFrame`.

    Parameters
    ----------
    df : pandas.DataFrame
        Table with at least formation name and depth columns.
    name_col, depth_col : str, optional
        Column names for formation name and top depth.
    base_col, description_col, color_col : str or None, optional
        Optional column names; ignored when absent from *df* or ``None``.

    Returns
    -------
    tuple of FormationTop
        Tops sorted ascending by depth.

    Raises
    ------
    KeyError
        If *name_col* or *depth_col* is missing from *df*.
    """
    for required in (name_col, depth_col):
        if required not in df.columns:
            msg = (
                f"Column {required!r} not found. Available columns: {list(df.columns)}."
            )
            raise KeyError(msg)
    base_key = base_col if (base_col is not None and base_col in df.columns) else None
    desc_key = (
        description_col
        if (description_col is not None and description_col in df.columns)
        else None
    )
    color_key = (
        color_col if (color_col is not None and color_col in df.columns) else None
    )

    tops: list[FormationTop] = []
    for _, row in df.iterrows():
        base_val = row[base_key] if base_key is not None else None
        base = None if base_val is None or pd.isna(base_val) else float(base_val)
        desc_val = row[desc_key] if desc_key is not None else ""
        desc = "" if desc_val is None or pd.isna(desc_val) else str(desc_val)
        col_val = row[color_key] if color_key is not None else None
        color = None if col_val is None or pd.isna(col_val) else str(col_val)
        tops.append(
            FormationTop(
                name=str(row[name_col]),
                depth=float(row[depth_col]),
                base=base,
                description=desc,
                color=color,
            )
        )
    tops.sort(key=lambda t: (t.depth, t.name))
    return tuple(tops)


def tops_to_dataframe(tops: Iterable[FormationTop]) -> pd.DataFrame:
    """Convert formation tops into a tidy :class:`pandas.DataFrame`."""
    rows = [t.to_dict() for t in tops]
    columns = ["name", "depth", "base", "description", "color"]
    table: pd.DataFrame = pd.DataFrame(rows, columns=columns)
    return table


def read_tops_csv(
    path: str | PathLike[str],
    *,
    name_col: str = "name",
    depth_col: str = "depth",
    base_col: str | None = "base",
    description_col: str | None = "description",
    color_col: str | None = "color",
    **csv_kwargs: Any,
) -> tuple[FormationTop, ...]:
    """Read formation tops from a CSV file.

    Parameters
    ----------
    path : path-like
        CSV file containing at least formation names and top depths.
    name_col, depth_col, base_col, description_col, color_col
        Column mappings forwarded to :func:`tops_from_dataframe`.
    **csv_kwargs
        Extra keyword arguments forwarded to :func:`pandas.read_csv`.
    """
    df = pd.read_csv(path, **csv_kwargs)
    return tops_from_dataframe(
        df,
        name_col=name_col,
        depth_col=depth_col,
        base_col=base_col,
        description_col=description_col,
        color_col=color_col,
    )


def zonal_statistics(
    well: Well,
    tops: Sequence[FormationTop] | None = None,
    curves: str | Iterable[str] | None = None,
    *,
    inclusive_base: bool = False,
) -> pd.DataFrame:
    """Compute per-formation summary statistics for one or more curves.

    Contiguous zones derived from point picks use half-open intervals
    ``[top, base)`` (with the deepest zone closed at ``base``) so that a sample
    sitting exactly on a formation boundary is never counted twice. Explicit
    interval tops (``base`` set) or ``inclusive_base=True`` use closed
    ``[top, base]`` intervals.

    Parameters
    ----------
    well : Well
        Source well (never modified).
    tops : sequence of FormationTop, optional
        Formation tops or intervals (default: :attr:`Well.tops`).
    curves : str or iterable of str, optional
        Curves to summarise (default: all curves of *well*).
    inclusive_base : bool, optional
        Include the upper boundary ``depth == base`` for every zone.

    Returns
    -------
    pandas.DataFrame
        One row per ``(zone, curve)`` with columns ``zone``, ``top``, ``base``,
        ``thickness``, ``curve``, ``unit``, ``n_samples``, ``count``,
        ``n_missing``, ``pct_missing``, ``mean``, ``std``, ``min``, ``p10``,
        ``median``, ``p90``, ``max``. Sample standard deviation uses ``ddof=1``.

    Raises
    ------
    ValueError
        If no tops/intervals are available or the well has no curves.
    CurveNotFoundError
        If a requested curve does not exist.
    """
    src_tops = tuple(well.tops if tops is None else tops)
    if not src_tops:
        msg = "No formation tops supplied and well.tops is empty."
        raise ValueError(msg)
    from geomatrix.well.preprocessing._common import resolve_curves

    names = resolve_curves(well, curves)
    if not names:
        msg = "The well has no curves to summarise."
        raise ValueError(msg)
    well_base = well.base if well.n_samples else None
    intervals = derive_zone_intervals(src_tops, well_base=well_base)
    if not intervals:
        msg = (
            "Could not derive any depth intervals from the supplied tops "
            "(provide at least two picks, an explicit base, or a non-empty well)."
        )
        raise ValueError(msg)

    depth = np.asarray(well.depth, dtype=np.float64)
    # Find the last derived (non-explicit) interval so its bottom edge is closed.
    last_derived = max(
        (i for i, z in enumerate(intervals) if not z.explicit),
        default=-1,
    )

    rows: list[dict[str, Any]] = []
    for idx, zone in enumerate(intervals):
        close_base = inclusive_base or zone.explicit or idx == last_derived
        mask = (
            (depth >= zone.top) & (depth <= zone.base)
            if close_base
            else (depth >= zone.top) & (depth < zone.base)
        )
        n_total = int(mask.sum())
        for cname in names:
            arr = np.asarray(well.get_curve(cname).to_numpy(), dtype=np.float64)[mask]
            valid = arr[np.isfinite(arr)]
            n_valid = int(valid.size)
            n_miss = n_total - n_valid
            pct_miss = (100.0 * n_miss / n_total) if n_total else float("nan")
            if n_valid:
                q10, q50, q90 = np.percentile(valid, [10.0, 50.0, 90.0])
                mean_v = float(np.mean(valid))
                std_v = float(np.std(valid, ddof=1)) if n_valid >= 2 else float("nan")
                min_v = float(np.min(valid))
                max_v = float(np.max(valid))
                p10_v, med_v, p90_v = float(q10), float(q50), float(q90)
            else:
                mean_v = std_v = min_v = max_v = p10_v = med_v = p90_v = float("nan")
            rows.append(
                {
                    "zone": zone.name,
                    "top": zone.top,
                    "base": zone.base,
                    "thickness": zone.thickness,
                    "curve": cname,
                    "unit": well.get_curve_info(cname).unit,
                    "n_samples": n_total,
                    "count": n_valid,
                    "n_missing": n_miss,
                    "pct_missing": pct_miss,
                    "mean": mean_v,
                    "std": std_v,
                    "min": min_v,
                    "p10": p10_v,
                    "median": med_v,
                    "p90": p90_v,
                    "max": max_v,
                }
            )
    columns = [
        "zone", "top", "base", "thickness", "curve", "unit", "n_samples",
        "count", "n_missing", "pct_missing", "mean", "std", "min",
        "p10", "median", "p90", "max",
    ]  # fmt: skip
    result: pd.DataFrame = pd.DataFrame(rows, columns=columns)
    return result


__all__ = [
    "FormationTop",
    "ZoneInterval",
    "derive_zone_intervals",
    "read_tops_csv",
    "tops_from_dataframe",
    "tops_to_dataframe",
    "zonal_statistics",
]

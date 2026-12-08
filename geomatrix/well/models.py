"""Standard well-log data model.

The :class:`Well` class is the common representation produced by every reader
(LAS today, other formats later) and consumed by every well-log algorithm.

Design principles
-----------------
* **Immutable.** A ``Well`` never changes after construction: its arrays are
  read-only and every editing method returns a *new* ``Well``. Input data can
  therefore never be silently modified, and curves are never silently
  overwritten.
* **Metadata preserving.** Curve units/descriptions and the LAS header and
  parameter sections are kept so that a ``Well`` can be written back out.
* **Irregular sampling aware.** Depth is stored explicitly (not as
  ``start + k * step``), may be unsorted or contain repeats, and these are
  detected rather than assumed away.
* **Missing data are ``NaN``.** File-specific null values (e.g. ``-999.25``) are
  converted at read time and restored at write time.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Any, Literal

import numpy as np
import pandas as pd
from numpy.typing import ArrayLike, NDArray

from geomatrix.exceptions import (
    CurveNotFoundError,
    DuplicateCurveError,
    InvalidDepthError,
    WellDataError,
)
from geomatrix.utils.validation import as_float_array, check_names_unique
from geomatrix.well import depth as _depth
from geomatrix.well.curves import CurveComparison, compare_arrays
from geomatrix.well.depth import (
    DuplicateMethod,
    InterpolationMethod,
    SamplingInfo,
)
from geomatrix.well.tops import FormationTop, derive_zone_intervals, zonal_statistics
from geomatrix.well.units import (
    convert_depth,
    normalize_depth_unit,
    normalize_unit,
)

if TYPE_CHECKING:
    from matplotlib.axes import Axes
    from matplotlib.figure import Figure

    from geomatrix.well.preprocessing.depth_shift import DepthShiftResult
    from geomatrix.well.preprocessing.missing import FillMethod, MissingDataReport
    from geomatrix.well.preprocessing.outliers import OutlierResult
    from geomatrix.well.qc.report import WellQCReport
    from geomatrix.well.visualization.logplot import WellLogPlot

#: LAS mnemonics that are derived from the data and cannot be edited directly.
DERIVED_METADATA_KEYS = frozenset({"VERS", "STRT", "STOP", "STEP", "NULL"})


@dataclass(frozen=True)
class CurveInfo:
    """Descriptive metadata of one curve.

    Attributes
    ----------
    mnemonic : str
        Curve name (identical to the key under which the curve is stored).
    unit : str
        Measurement unit as written in the source (e.g. ``"GAPI"``).
    description : str
        Free-text description.
    api_code : str
        Optional API/service code carried in the LAS curve line.
    """

    mnemonic: str
    unit: str = ""
    description: str = ""
    api_code: str = ""


@dataclass(frozen=True)
class HeaderItem:
    """One line of a LAS header or parameter section.

    Attributes
    ----------
    mnemonic : str
        Item name, e.g. ``"COMP"``.
    value : Any
        Parsed value (``str``, ``int``, ``float``...).
    unit : str
        Unit of the value, if any.
    description : str
        Description text after the colon.
    """

    mnemonic: str
    value: Any = ""
    unit: str = ""
    description: str = ""


@dataclass(frozen=True)
class ProcessingStep:
    """One recorded data-changing operation in a well's processing history.

    Every operation that changes values or the depth axis (resampling, filling,
    smoothing, normalisation, masking...) appends a step to
    :attr:`Well.history`, so a result can be traced and reproduced without
    keeping the original object around.

    Attributes
    ----------
    operation : str
        Operation name, e.g. ``"fill_missing"``.
    parameters : dict
        The arguments that determine the result (JSON-serialisable values).
    curves : tuple of str
        Curves the operation acted on (empty if it acted on the depth axis or
        the whole well).
    notes : str
        Optional free text, e.g. a count of samples that were changed.
    """

    operation: str
    parameters: dict[str, Any]
    curves: tuple[str, ...] = ()
    notes: str = ""

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serialisable dictionary."""
        return {
            "operation": self.operation,
            "parameters": dict(self.parameters),
            "curves": list(self.curves),
            "notes": self.notes,
        }


@dataclass(frozen=True, eq=False)
class WellSummary:
    """Human- and machine-readable overview of a :class:`Well`.

    Attributes
    ----------
    name : str
        Well name.
    las_version : str or None
        LAS version of the source file, if known.
    n_samples : int
        Number of depth samples.
    top, base : float
        Depth extent (``nan`` for an empty well).
    depth_unit : str
        Unit of the depth axis.
    sampling : SamplingInfo
        Sampling characteristics of the depth axis.
    curves : pandas.DataFrame
        One row per curve with ``unit``, ``description``, ``n_valid``,
        ``n_missing``, ``pct_missing``, ``min``, ``max``, ``mean`` and ``std``.
        Statistics ignore non-finite samples; ``std`` is the sample standard
        deviation (``ddof=1``).
    """

    name: str
    las_version: str | None
    n_samples: int
    top: float
    base: float
    depth_unit: str
    sampling: SamplingInfo
    curves: pd.DataFrame

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serialisable dictionary."""
        return {
            "name": self.name,
            "las_version": self.las_version,
            "n_samples": self.n_samples,
            "top": self.top,
            "base": self.base,
            "depth_unit": self.depth_unit,
            "sampling": self.sampling.to_dict(),
            "curves": self.curves.reset_index(names="curve").to_dict("records"),
        }

    def __str__(self) -> str:
        """Format a compact text report."""
        s = self.sampling
        step = "n/a" if np.isnan(s.step) else f"{s.step:g} {self.depth_unit}"
        kind = "regular" if s.is_regular else "irregular"
        head = (
            f"Well {self.name!r} (LAS {self.las_version or 'unknown'})\n"
            f"  samples : {self.n_samples}\n"
            f"  depth   : {self.top:g} - {self.base:g} {self.depth_unit}\n"
            f"  step    : {step} ({kind}; {s.n_duplicates} duplicate depths, "
            f"{s.n_gaps} gaps)\n"
        )
        table = self.curves.to_string(float_format=lambda v: f"{v:.4g}")
        return head + table


def _check_choice(value: str, choices: tuple[str, ...], name: str) -> None:
    if value not in choices:
        msg = f"{name} must be one of {choices}, got {value!r}."
        raise ValueError(msg)


def _freeze(arr: NDArray[np.float64]) -> NDArray[np.float64]:
    arr.setflags(write=False)
    return arr


def _readonly_view(arr: NDArray[np.float64]) -> NDArray[np.float64]:
    view: NDArray[np.float64] = arr.view()
    view.flags.writeable = False
    return view


class Well:
    """A single well: a depth axis plus a set of named log curves.

    Parameters
    ----------
    name : str
        Well name.
    depth : array_like
        Measured depth (MD) of each sample. Must be finite; may be unsorted or
        contain repeats (use :meth:`sort_by_depth` and
        :meth:`resolve_duplicate_depths` to normalise).
    curves : mapping of str to array_like
        Curve name -> values (same length as *depth*). ``NaN`` marks missing
        samples. Insertion order is preserved.
    depth_name : str, optional
        Mnemonic of the depth axis (default ``"DEPT"``). Must not be the name
        of a curve.
    depth_unit : str, optional
        Unit of *depth* (default ``"m"``).
    curve_info : mapping of str to CurveInfo, optional
        Curve metadata. Missing entries get a default :class:`CurveInfo`.
    header : mapping of str to HeaderItem, optional
        LAS well-section items other than ``WELL``/``STRT``/``STOP``/``STEP``/
        ``NULL`` (those are derived or held elsewhere).
    parameters : mapping of str to HeaderItem, optional
        LAS parameter-section items.
    other : str, optional
        Free text of the LAS ``~Other`` section.
    las_version : str, optional
        LAS version of the source, if any.
    null_value : float, optional
        Null value to use when writing LAS (default ``-999.25``).
    source : str, optional
        Origin of the data (e.g. a file path), for provenance only.

    Raises
    ------
    WellDataError
        On mismatched lengths, non-numeric data, duplicate or empty curve names.
    InvalidDepthError
        If *depth* contains NaN or infinite values.

    Notes
    -----
    All input arrays are copied. The attributes returned by properties are
    read-only views or copies, so a ``Well`` cannot be modified through them.

    Examples
    --------
    >>> w = Well("W-1", [100.0, 100.5, 101.0], {"GR": [50.0, np.nan, 60.0]})
    >>> w.curves
    ['GR']
    >>> w.get_curve("GR").tolist()[0]
    50.0
    """

    def __init__(
        self,
        name: str,
        depth: ArrayLike,
        curves: Mapping[str, ArrayLike],
        *,
        depth_name: str = "DEPT",
        depth_unit: str = "m",
        curve_info: Mapping[str, CurveInfo] | None = None,
        header: Mapping[str, HeaderItem] | None = None,
        parameters: Mapping[str, HeaderItem] | None = None,
        other: str = "",
        las_version: str | None = None,
        null_value: float = -999.25,
        source: str | None = None,
        history: Iterable[ProcessingStep] = (),
        tops: Iterable[FormationTop] = (),
    ) -> None:
        self._name = str(name).strip() or "UNNAMED"
        d = as_float_array(depth, "depth")
        bad = ~np.isfinite(d)
        if bad.any():
            msg = (
                f"Depth contains {int(bad.sum())} NaN/infinite value(s) "
                "(first at sample index "
                f"{int(np.flatnonzero(bad)[0])}); every sample needs a valid depth."
            )
            raise InvalidDepthError(msg)
        self._depth = _freeze(d)
        self._depth_name = str(depth_name)
        self._depth_unit = normalize_unit(depth_unit)

        names = list(curves.keys())
        for n in names:
            if not isinstance(n, str) or not n.strip():
                msg = f"Curve names must be non-empty strings, got {n!r}."
                raise WellDataError(msg)
        check_names_unique(names)
        if self._depth_name in names:
            msg = f"A curve is named {self._depth_name!r}, the same as the depth axis."
            raise WellDataError(msg)

        self._curves: dict[str, NDArray[np.float64]] = {}
        for n in names:
            arr = as_float_array(curves[n], n)
            if arr.size != d.size:
                msg = f"Curve {n!r} has {arr.size} samples but depth has {d.size}."
                raise WellDataError(msg)
            self._curves[n] = _freeze(arr)

        info = dict(curve_info or {})
        extra = set(info) - set(names)
        if extra:
            msg = f"curve_info refers to unknown curves: {sorted(extra)}."
            raise WellDataError(msg)
        self._info: dict[str, CurveInfo] = {
            n: replace(info[n], mnemonic=n) if n in info else CurveInfo(n)
            for n in names
        }

        self._header = dict(header or {})
        self._parameters = dict(parameters or {})
        self._other = str(other)
        self._las_version = None if las_version is None else str(las_version)
        self._null_value = float(null_value)
        self._source = source
        self._history: tuple[ProcessingStep, ...] = tuple(history)
        raw_tops = list(tops)
        for t in raw_tops:
            if not isinstance(t, FormationTop):
                msg = f"tops must hold FormationTop objects, got {type(t).__name__}."
                raise WellDataError(msg)
        self._tops: tuple[FormationTop, ...] = tuple(
            sorted(raw_tops, key=lambda t: (t.depth, t.name))
        )

    # ------------------------------------------------------------------ basic
    def _kwargs(self) -> dict[str, Any]:
        return {
            "name": self._name,
            "depth": self._depth,
            "curves": self._curves,
            "depth_name": self._depth_name,
            "depth_unit": self._depth_unit,
            "curve_info": self._info,
            "header": self._header,
            "parameters": self._parameters,
            "other": self._other,
            "las_version": self._las_version,
            "null_value": self._null_value,
            "source": self._source,
            "history": self._history,
            "tops": self._tops,
        }

    def _evolve(self, **changes: Any) -> Well:
        kwargs = self._kwargs()
        kwargs.update(changes)
        return Well(**kwargs)

    def _evolve_logged(
        self,
        operation: str,
        parameters: Mapping[str, Any],
        affected: Iterable[str] = (),
        notes: str = "",
        **changes: Any,
    ) -> Well:
        """Like :meth:`_evolve`, appending a :class:`ProcessingStep` to history.

        *affected* lists the curve names the operation acted on; keyword
        arguments in *changes* replace constructor arguments (including the
        curves data).
        """
        step = ProcessingStep(operation, dict(parameters), tuple(affected), notes)
        changes["history"] = (*self._history, step)
        return self._evolve(**changes)

    def copy(self) -> Well:
        """Return an independent copy of this well."""
        return self._evolve()

    @property
    def history(self) -> tuple[ProcessingStep, ...]:
        """Recorded data-changing operations, oldest first (immutable).

        Covers resampling, depth sorting/de-duplication, unit conversion and the
        preprocessing operations. Curve/metadata edits (rename, add, drop...) are
        not data-changing and are not recorded. History is *not* written to LAS
        files.
        """
        return self._history

    @property
    def tops(self) -> tuple[FormationTop, ...]:
        """Formation tops / markers attached to this well, sorted by depth."""
        return self._tops

    def with_tops(self, tops: Iterable[FormationTop]) -> Well:
        """Return a new well with its formation tops replaced by *tops*."""
        return self._evolve(tops=tops)

    def add_top(
        self,
        name: str,
        depth: float,
        *,
        base: float | None = None,
        description: str = "",
        color: str | None = None,
    ) -> Well:
        """Return a new well with one additional :class:`FormationTop`."""
        top = FormationTop(
            name=name, depth=depth, base=base, description=description, color=color
        )
        return self._evolve(tops=(*self._tops, top))

    @property
    def name(self) -> str:
        """Well name."""
        return self._name

    @property
    def depth(self) -> NDArray[np.float64]:
        """Measured depth of every sample (read-only array)."""
        return _readonly_view(self._depth)

    @property
    def depth_name(self) -> str:
        """Mnemonic of the depth axis, e.g. ``"DEPT"``."""
        return self._depth_name

    @property
    def depth_unit(self) -> str:
        """Unit of the depth axis as recorded (may be empty if unknown)."""
        return self._depth_unit

    @property
    def curves(self) -> list[str]:
        """Names of the curves, excluding the depth axis, in stored order."""
        return list(self._curves)

    @property
    def curve_info(self) -> dict[str, CurveInfo]:
        """Mapping of curve name to :class:`CurveInfo` (a copy)."""
        return dict(self._info)

    @property
    def header(self) -> dict[str, HeaderItem]:
        """LAS well-section items other than the derived ones (a copy)."""
        return dict(self._header)

    @property
    def parameters(self) -> dict[str, HeaderItem]:
        """LAS parameter-section items (a copy)."""
        return dict(self._parameters)

    @property
    def other(self) -> str:
        """Free text of the LAS ``~Other`` section."""
        return self._other

    @property
    def las_version(self) -> str | None:
        """LAS version of the source file, or ``None``."""
        return self._las_version

    @property
    def null_value(self) -> float:
        """Null value used when exporting to LAS."""
        return self._null_value

    @property
    def source(self) -> str | None:
        """Provenance of the data (e.g. file path), if known."""
        return self._source

    @property
    def n_samples(self) -> int:
        """Number of depth samples."""
        return int(self._depth.size)

    @property
    def top(self) -> float:
        """Shallowest depth (``nan`` for an empty well)."""
        return float(self._depth.min()) if self._depth.size else float("nan")

    @property
    def base(self) -> float:
        """Deepest depth (``nan`` for an empty well)."""
        return float(self._depth.max()) if self._depth.size else float("nan")

    @property
    def metadata(self) -> dict[str, Any]:
        """LAS-style metadata as a flat ``{mnemonic: value}`` dictionary.

        Contains ``WELL`` (the well name), every header item, and the derived
        items ``VERS``, ``STRT``, ``STOP`` (first/last sample), ``STEP`` (the
        estimated step, or ``0.0`` if irregular, per LAS convention) and
        ``NULL``. The result is a copy; use :meth:`update_metadata` to edit.
        """
        s = self.sampling
        step = s.step if s.is_regular else 0.0
        meta: dict[str, Any] = {
            "VERS": self._las_version,
            "WELL": self._name,
            "STRT": float(self._depth[0]) if self._depth.size else float("nan"),
            "STOP": float(self._depth[-1]) if self._depth.size else float("nan"),
            "STEP": step,
            "NULL": self._null_value,
        }
        meta.update({k: v.value for k, v in self._header.items()})
        return meta

    def __len__(self) -> int:
        """Return the number of depth samples."""
        return self.n_samples

    def __contains__(self, curve: object) -> bool:
        """Return whether *curve* is a curve name of this well."""
        return curve in self._curves

    def __repr__(self) -> str:
        """Return a short unambiguous description."""
        extent = (
            "empty"
            if not self.n_samples
            else f"{self.top:g}-{self.base:g} {self._depth_unit}".rstrip()
        )
        return (
            f"Well(name={self._name!r}, n_samples={self.n_samples}, "
            f"depth={extent}, curves={self.curves})"
        )

    # ------------------------------------------------------------ curve access
    def _require(self, name: str) -> NDArray[np.float64]:
        try:
            return self._curves[name]
        except KeyError:
            near = [c for c in self._curves if c.lower() == str(name).lower()]
            hint = f" Did you mean {near}?" if near else ""
            msg = (
                f"Curve {name!r} not found in well {self._name!r}. "
                f"Available curves: {self.curves}.{hint}"
            )
            raise CurveNotFoundError(msg) from None

    def get_curve(self, name: str) -> pd.Series:
        """Return a curve as a :class:`pandas.Series` indexed by depth.

        Parameters
        ----------
        name : str
            Exact curve name (case-sensitive).

        Returns
        -------
        pandas.Series
            Copy of the curve; modifying it does not affect the well.

        Raises
        ------
        CurveNotFoundError
            If the curve does not exist.

        Examples
        --------
        >>> w = Well("W", [1.0, 2.0], {"GR": [10.0, 20.0]})
        >>> w.get_curve("GR").to_dict()
        {1.0: 10.0, 2.0: 20.0}
        """
        values = self._require(name).copy()
        index = pd.Index(self._depth.copy(), name=self._depth_name)
        series: pd.Series = pd.Series(values, index=index, name=name)
        return series

    def __getitem__(self, name: str) -> pd.Series:
        """Return ``get_curve(name)``."""
        return self.get_curve(name)

    def get_curve_info(self, name: str) -> CurveInfo:
        """Return the :class:`CurveInfo` of a curve.

        Raises
        ------
        CurveNotFoundError
            If the curve does not exist.
        """
        self._require(name)
        return self._info[name]

    def curve_units(self) -> dict[str, str]:
        """Return ``{curve name: unit}`` for every curve (units are not altered)."""
        return {n: i.unit for n, i in self._info.items()}

    def missing_curves(self, required: Iterable[str]) -> list[str]:
        """Return the names in *required* that this well does not contain.

        Examples
        --------
        >>> w = Well("W", [1.0], {"GR": [1.0]})
        >>> w.missing_curves(["GR", "RHOB"])
        ['RHOB']
        """
        return [n for n in required if n not in self._curves]

    def empty_curves(self) -> list[str]:
        """Return curves that contain no finite value at all."""
        return [n for n, a in self._curves.items() if not np.isfinite(a).any()]

    def compare_curves(self, a: str, b: str) -> CurveComparison:
        """Compare two curves of this well sample by sample.

        See :class:`geomatrix.well.curves.CurveComparison` for the statistics.
        Units are reported but not converted.

        Raises
        ------
        CurveNotFoundError
            If either curve does not exist.
        """
        return compare_arrays(
            self._require(a),
            self._require(b),
            name_a=a,
            name_b=b,
            unit_a=self._info[a].unit,
            unit_b=self._info[b].unit,
        )

    # ------------------------------------------------------------- conversion
    def to_dataframe(self, curves: Sequence[str] | None = None) -> pd.DataFrame:
        """Convert to a :class:`pandas.DataFrame` indexed by depth.

        Parameters
        ----------
        curves : sequence of str, optional
            Subset of curves (default: all).

        Returns
        -------
        pandas.DataFrame
            Index named after the depth mnemonic; one column per curve. Repeated
            depths are kept as repeated index entries. Metadata is stored in
            ``df.attrs`` (``well_name``, ``depth_unit``, ``units``,
            ``descriptions``, ``null_value``, ``las_version``) and is used by
            :meth:`from_dataframe` to round-trip.

        Raises
        ------
        CurveNotFoundError
            If a requested curve does not exist.
        """
        names = self.curves if curves is None else list(curves)
        data = {n: self._require(n).copy() for n in names}
        df: pd.DataFrame = pd.DataFrame(
            data, index=pd.Index(self._depth.copy(), name=self._depth_name)
        )
        df.attrs = {
            "well_name": self._name,
            "depth_unit": self._depth_unit,
            "units": {n: self._info[n].unit for n in names},
            "descriptions": {n: self._info[n].description for n in names},
            "null_value": self._null_value,
            "las_version": self._las_version,
        }
        return df

    @classmethod
    def from_dataframe(
        cls,
        df: pd.DataFrame,
        *,
        name: str | None = None,
        depth: str | None = None,
        depth_unit: str | None = None,
        units: Mapping[str, str] | None = None,
        descriptions: Mapping[str, str] | None = None,
        header: Mapping[str, HeaderItem] | None = None,
    ) -> Well:
        """Build a well from a :class:`pandas.DataFrame`.

        Parameters
        ----------
        df : pandas.DataFrame
            Table of numeric curves. The frame is not modified.
        name : str, optional
            Well name (default: ``df.attrs["well_name"]`` or ``"UNNAMED"``).
        depth : str, optional
            Column holding the depth. If omitted, the (numeric, single-level)
            index is used.
        depth_unit : str, optional
            Depth unit (default: ``df.attrs["depth_unit"]`` or ``"m"``).
        units, descriptions : mapping, optional
            Curve units/descriptions; fall back to ``df.attrs`` entries.
        header : mapping of str to HeaderItem, optional
            LAS header items to attach.

        Returns
        -------
        Well
            New well.

        Raises
        ------
        WellDataError
            If columns are not uniquely named strings, or data are non-numeric.
        InvalidDepthError
            If the depth contains NaN/inf.

        Examples
        --------
        >>> idx = pd.Index([10.0, 11.0], name="DEPT")
        >>> df = pd.DataFrame({"GR": [1.0, 2.0]}, index=idx)
        >>> Well.from_dataframe(df, name="W").depth.tolist()
        [10.0, 11.0]
        """
        attrs = df.attrs
        if depth is not None:
            if depth not in df.columns:
                msg = f"Depth column {depth!r} not found in the DataFrame."
                raise WellDataError(msg)
            depth_values = df[depth].to_numpy()
            depth_name = depth
            frame = df.drop(columns=[depth])
        else:
            if isinstance(df.index, pd.MultiIndex):
                msg = "A MultiIndex cannot be used as depth; pass depth=<column>."
                raise WellDataError(msg)
            depth_values = df.index.to_numpy()
            depth_name = str(df.index.name) if df.index.name is not None else "DEPT"
            frame = df

        cols = list(frame.columns)
        bad = [c for c in cols if not isinstance(c, str)]
        if bad:
            msg = f"Column names must be strings, got {bad}."
            raise WellDataError(msg)
        check_names_unique(cols)

        unit_map = {**dict(attrs.get("units", {})), **dict(units or {})}
        desc_map = {**dict(attrs.get("descriptions", {})), **dict(descriptions or {})}
        info = {c: CurveInfo(c, unit_map.get(c, ""), desc_map.get(c, "")) for c in cols}
        return cls(
            name=name if name is not None else attrs.get("well_name", "UNNAMED"),
            depth=depth_values,
            curves={c: frame[c].to_numpy() for c in cols},
            depth_name=depth_name,
            depth_unit=depth_unit
            if depth_unit is not None
            else attrs.get("depth_unit", "m"),
            curve_info=info,
            header=header,
            null_value=attrs.get("null_value", -999.25),
            las_version=attrs.get("las_version"),
        )

    def summary(self) -> WellSummary:
        """Summarise the well: extent, sampling and per-curve statistics.

        Returns
        -------
        WellSummary
            Printable (``print(well.summary())``) and machine-readable
            (:meth:`WellSummary.to_dict`) summary.
        """
        rows: dict[str, dict[str, Any]] = {}
        nan = float("nan")
        n = self.n_samples
        for cname, arr in self._curves.items():
            ok = np.isfinite(arr)
            vals = arr[ok]
            n_valid = int(vals.size)
            rows[cname] = {
                "unit": self._info[cname].unit,
                "description": self._info[cname].description,
                "n_valid": n_valid,
                "n_missing": n - n_valid,
                "pct_missing": 100.0 * (n - n_valid) / n if n else nan,
                "min": float(vals.min()) if n_valid else nan,
                "max": float(vals.max()) if n_valid else nan,
                "mean": float(vals.mean()) if n_valid else nan,
                "std": float(vals.std(ddof=1)) if n_valid > 1 else nan,
            }
        columns = [
            "unit", "description", "n_valid", "n_missing", "pct_missing",
            "min", "max", "mean", "std",
        ]  # fmt: skip
        table = pd.DataFrame.from_dict(rows, orient="index", columns=columns)
        table.index.name = "curve"
        return WellSummary(
            name=self._name,
            las_version=self._las_version,
            n_samples=n,
            top=self.top,
            base=self.base,
            depth_unit=self._depth_unit,
            sampling=self.sampling,
            curves=table,
        )

    # --------------------------------------------------------- curve management
    def add_curve(
        self,
        name: str,
        values: ArrayLike,
        *,
        unit: str = "",
        description: str = "",
        api_code: str = "",
        overwrite: bool = False,
    ) -> Well:
        """Return a new well with an added (or explicitly replaced) curve.

        Parameters
        ----------
        name : str
            New curve name.
        values : array_like
            Values, one per depth sample.
        unit, description, api_code : str, optional
            Curve metadata.
        overwrite : bool, optional
            Allow replacing an existing curve of the same name. Defaults to
            ``False`` so that curves are never overwritten silently.

        Raises
        ------
        DuplicateCurveError
            If the curve exists and ``overwrite`` is ``False``, or *name*
            equals the depth mnemonic.
        WellDataError
            If *values* has the wrong length or is non-numeric.
        """
        if name == self._depth_name:
            msg = f"{name!r} is the depth mnemonic and cannot be used for a curve."
            raise DuplicateCurveError(msg)
        if name in self._curves and not overwrite:
            msg = (
                f"Curve {name!r} already exists in well {self._name!r}; "
                "pass overwrite=True to replace it."
            )
            raise DuplicateCurveError(msg)
        curves = dict(self._curves)
        curves[name] = np.asarray(values)  # validated and copied in __init__
        info = dict(self._info)
        info[name] = CurveInfo(name, normalize_unit(unit), description, api_code)
        return self._evolve(curves=curves, curve_info=info)

    def rename_curves(self, mapping: Mapping[str, str]) -> Well:
        """Return a new well with curves renamed (``{old: new}``).

        Swaps such as ``{"A": "B", "B": "A"}`` are allowed; the *final* set of
        names must be unique.

        Raises
        ------
        CurveNotFoundError
            If an old name does not exist.
        DuplicateCurveError
            If the renaming would create duplicate names or use the depth
            mnemonic.
        """
        for old in mapping:
            self._require(old)
        new_names = [mapping.get(n, n) for n in self._curves]
        dups = sorted({n for n in new_names if new_names.count(n) > 1})
        if dups or self._depth_name in new_names:
            msg = (
                f"Renaming would create duplicate or reserved curve names "
                f"{dups or [self._depth_name]}; no curve was renamed."
            )
            raise DuplicateCurveError(msg)
        curves = {mapping.get(n, n): a for n, a in self._curves.items()}
        info = {
            mapping.get(n, n): replace(i, mnemonic=mapping.get(n, n))
            for n, i in self._info.items()
        }
        return self._evolve(curves=curves, curve_info=info)

    def select_curves(
        self, names: Iterable[str], *, missing: Literal["raise", "ignore"] = "raise"
    ) -> Well:
        """Return a new well containing only the given curves.

        Parameters
        ----------
        names : iterable of str
            Curves to keep; the result follows this order (repeats ignored).
        missing : {"raise", "ignore"}, optional
            What to do with names that do not exist.

        Raises
        ------
        CurveNotFoundError
            For unknown names when ``missing="raise"``.
        """
        wanted = list(dict.fromkeys(names))
        _check_choice(missing, ("raise", "ignore"), "missing")
        if missing == "raise":
            for n in wanted:
                self._require(n)
        keep = [n for n in wanted if n in self._curves]
        return self._evolve(
            curves={n: self._curves[n] for n in keep},
            curve_info={n: self._info[n] for n in keep},
        )

    def drop_curves(
        self, names: Iterable[str], *, missing: Literal["raise", "ignore"] = "raise"
    ) -> Well:
        """Return a new well without the given curves.

        Raises
        ------
        CurveNotFoundError
            For unknown names when ``missing="raise"``.
        """
        drop = set(names)
        _check_choice(missing, ("raise", "ignore"), "missing")
        if missing == "raise":
            for n in drop:
                self._require(n)
        keep = [n for n in self._curves if n not in drop]
        return self._evolve(
            curves={n: self._curves[n] for n in keep},
            curve_info={n: self._info[n] for n in keep},
        )

    def update_curve_info(
        self,
        name: str,
        *,
        unit: str | None = None,
        description: str | None = None,
        api_code: str | None = None,
    ) -> Well:
        """Return a new well with updated metadata for one curve.

        Only the fields that are passed are changed. The unit is *relabelled*,
        not converted: the numbers are untouched.

        Raises
        ------
        CurveNotFoundError
            If the curve does not exist.
        """
        old = self.get_curve_info(name)
        new = replace(
            old,
            unit=old.unit if unit is None else normalize_unit(unit),
            description=old.description if description is None else description,
            api_code=old.api_code if api_code is None else api_code,
        )
        info = dict(self._info)
        info[name] = new
        return self._evolve(curve_info=info)

    def update_metadata(
        self, updates: Mapping[str, Any] | None = None, **kwargs: Any
    ) -> Well:
        """Return a new well with header values set or added.

        Existing items keep their unit/description; new items get empty ones.
        The key ``"WELL"`` renames the well.

        Parameters
        ----------
        updates : mapping, optional
            ``{mnemonic: value}``.
        **kwargs
            Same, as keyword arguments (e.g. ``COMP="ACME"``).

        Raises
        ------
        ValueError
            If a key is derived from the data (``VERS``, ``STRT``, ``STOP``,
            ``STEP``, ``NULL``) and therefore cannot be edited.
        """
        merged = {**dict(updates or {}), **kwargs}
        reserved = sorted(set(merged) & DERIVED_METADATA_KEYS)
        if reserved:
            msg = (
                f"{reserved} are derived from the data and cannot be edited via "
                "metadata (STRT/STOP/STEP follow the depth axis; NULL is set "
                "when writing)."
            )
            raise ValueError(msg)
        header = dict(self._header)
        name = self._name
        for key, value in merged.items():
            if key == "WELL":
                name = str(value)
            elif key in header:
                header[key] = replace(header[key], value=value)
            else:
                header[key] = HeaderItem(key, value)
        return self._evolve(name=name, header=header)

    def with_name(self, name: str) -> Well:
        """Return a copy of this well with a different name."""
        return self._evolve(name=name)

    # ------------------------------------------------------------ depth handling
    def sampling_info(
        self, *, rtol: float = 1e-2, gap_factor: float = 1.5
    ) -> SamplingInfo:
        """Characterise the depth sampling.

        See :func:`geomatrix.well.depth.inspect_sampling` for the meaning of
        *rtol* and *gap_factor*.
        """
        return _depth.inspect_sampling(self._depth, rtol=rtol, gap_factor=gap_factor)

    @property
    def sampling(self) -> SamplingInfo:
        """Sampling characteristics using default tolerances."""
        return self.sampling_info()

    @property
    def is_sorted(self) -> bool:
        """``True`` if depth is sorted ascending (repeats allowed)."""
        return bool(np.all(np.diff(self._depth) >= 0))

    @property
    def has_duplicate_depths(self) -> bool:
        """``True`` if any depth value occurs more than once."""
        return bool(np.unique(self._depth).size != self._depth.size)

    def find_duplicate_depths(self) -> NDArray[np.float64]:
        """Return the distinct depth values that occur more than once."""
        return _depth.duplicate_depth_values(self._depth)

    def duplicate_depth_mask(self) -> NDArray[np.bool_]:
        """Return a boolean mask of samples that share their depth with another."""
        return _depth.duplicate_depth_mask(self._depth)

    def sort_by_depth(self, *, ascending: bool = True) -> Well:
        """Return a new well with samples ordered by depth.

        The sort is stable, so repeated depths keep their original relative
        order.

        Parameters
        ----------
        ascending : bool, optional
            Sort shallow-to-deep (default) or deep-to-shallow.
        """
        key = self._depth if ascending else -self._depth
        order = np.argsort(key, kind="stable")
        return self._evolve_logged(
            "sort_by_depth",
            {"ascending": ascending},
            depth=self._depth[order],
            curves={n: a[order] for n, a in self._curves.items()},
        )

    def resolve_duplicate_depths(self, method: DuplicateMethod = "mean") -> Well:
        """Return a new well with one sample per depth, sorted ascending.

        Parameters
        ----------
        method : {"mean", "first", "last"}, optional
            How repeated samples are combined; see
            :func:`geomatrix.well.depth.resolve_duplicates`. Averaging assumes
            the repeats measure the same quantity.
        """
        depth, curves = _depth.resolve_duplicates(
            self._depth, self._curves, method=method
        )
        return self._evolve_logged(
            "resolve_duplicate_depths",
            {"method": method},
            notes=f"{self.n_samples} -> {depth.size} samples",
            depth=depth,
            curves=curves,
        )

    def slice_depth(self, top: float | None = None, base: float | None = None) -> Well:
        """Return the samples with ``top <= depth <= base`` (order preserved).

        Formation tops attached to the well are retained when they fall inside
        (or overlap) the sliced window; interval tops are clipped to the window.

        Parameters
        ----------
        top, base : float, optional
            Inclusive limits in the well's depth unit; ``None`` leaves that side
            open.
        """
        mask = np.ones(self._depth.size, dtype=bool)
        if top is not None:
            mask &= self._depth >= top
        if base is not None:
            mask &= self._depth <= base
        kept_tops: list[FormationTop] = []
        for t in self._tops:
            if t.base is None:
                if (top is None or t.depth >= top) and (
                    base is None or t.depth <= base
                ):
                    kept_tops.append(t)
            else:
                lo = t.depth if top is None else max(t.depth, float(top))
                hi = t.base if base is None else min(t.base, float(base))
                if hi > lo:
                    kept_tops.append(replace(t, depth=lo, base=hi))
        return self._evolve_logged(
            "slice_depth",
            {"top": top, "base": base},
            notes=f"{self.n_samples} -> {int(mask.sum())} samples",
            depth=self._depth[mask],
            curves={n: a[mask] for n, a in self._curves.items()},
            tops=kept_tops,
        )

    def slice_zone(self, name: str) -> Well:
        """Slice the well to the depth interval of formation *name*.

        Uses :func:`~geomatrix.well.tops.derive_zone_intervals` on :attr:`tops`.

        Raises
        ------
        KeyError
            If *name* is not among the well's derived formation intervals.
        """
        well_base = self.base if self.n_samples else None
        intervals = derive_zone_intervals(self._tops, well_base=well_base)
        for z in intervals:
            if z.name == name:
                return self.slice_depth(z.top, z.base)
        available = [z.name for z in intervals]
        msg = f"Formation zone {name!r} not found. Available zones: {available}."
        raise KeyError(msg)

    def zonal_statistics(
        self,
        curves: str | Iterable[str] | None = None,
        *,
        tops: Sequence[FormationTop] | None = None,
        inclusive_base: bool = False,
    ) -> pd.DataFrame:
        """Compute per-formation summary statistics (see :func:`zonal_statistics`)."""
        return zonal_statistics(
            self, tops=tops, curves=curves, inclusive_base=inclusive_base
        )

    def describe(
        self,
        curves: str | Iterable[str] | None = None,
        *,
        depth_range: tuple[float, float] | None = None,
    ) -> pd.DataFrame:
        """Return rich per-curve descriptive statistics (percentiles + missingness).

        Parameters
        ----------
        curves : str or iterable of str, optional
            Curves to describe (default: all).
        depth_range : tuple of float, optional
            Optional ``(top, base)`` window.

        Returns
        -------
        pandas.DataFrame
            Indexed by ``curve`` with columns ``unit``, ``count``, ``n_missing``,
            ``pct_missing``, ``mean``, ``std``, ``min``, ``p10``, ``p25``,
            ``median``, ``p75``, ``p90``, ``max``.
        """
        from geomatrix.well.preprocessing._common import resolve_curves

        names = resolve_curves(self, curves)
        work = self.slice_depth(*depth_range) if depth_range is not None else self
        rows: list[dict[str, Any]] = []
        n_total = work.n_samples
        for name in names:
            arr = work._curves[name]
            valid = arr[np.isfinite(arr)]
            n_valid = int(valid.size)
            n_miss = n_total - n_valid
            pct_miss = (100.0 * n_miss / n_total) if n_total else float("nan")
            if n_valid:
                p10, p25, p50, p75, p90 = np.percentile(
                    valid, [10.0, 25.0, 50.0, 75.0, 90.0]
                )
                mean_v = float(np.mean(valid))
                std_v = float(np.std(valid, ddof=1)) if n_valid >= 2 else float("nan")
                min_v = float(np.min(valid))
                max_v = float(np.max(valid))
                q10, q25, q50, q75, q90 = (
                    float(p10),
                    float(p25),
                    float(p50),
                    float(p75),
                    float(p90),
                )
            else:
                mean_v = std_v = min_v = max_v = float("nan")
                q10 = q25 = q50 = q75 = q90 = float("nan")
            rows.append(
                {
                    "curve": name,
                    "unit": work._info[name].unit,
                    "count": n_valid,
                    "n_missing": n_miss,
                    "pct_missing": pct_miss,
                    "mean": mean_v,
                    "std": std_v,
                    "min": min_v,
                    "p10": q10,
                    "p25": q25,
                    "median": q50,
                    "p75": q75,
                    "p90": q90,
                    "max": max_v,
                }
            )
        columns = [
            "curve", "unit", "count", "n_missing", "pct_missing",
            "mean", "std", "min", "p10", "p25", "median", "p75", "p90", "max",
        ]  # fmt: skip
        table: pd.DataFrame = pd.DataFrame(rows, columns=columns).set_index("curve")
        return table

    def to_depth_unit(self, unit: str) -> Well:
        """Return a new well with the depth axis (and any tops) converted to *unit*.

        Only depth coordinates are converted (``m`` <-> ``ft``); curve values and
        curve units are untouched.

        Raises
        ------
        ValueError
            If the current or target unit is not a recognised depth unit.
        """
        target = normalize_depth_unit(unit)
        current = normalize_depth_unit(self._depth_unit)
        if target is None:
            msg = f"Unrecognised target depth unit {unit!r}; use 'm' or 'ft'."
            raise ValueError(msg)
        if current is None:
            msg = f"Cannot convert from unrecognised depth unit {self._depth_unit!r}."
            raise ValueError(msg)
        if current == target:
            return self.copy()
        converted_tops = tuple(
            replace(
                t,
                depth=float(convert_depth(np.array([t.depth]), current, target)[0]),
                base=None
                if t.base is None
                else float(convert_depth(np.array([t.base]), current, target)[0]),
            )
            for t in self._tops
        )
        return self._evolve_logged(
            "to_depth_unit",
            {"from": current, "to": target},
            depth=convert_depth(self._depth, current, target),
            depth_unit=target,
            tops=converted_tops,
        )

    def resample(
        self,
        step: float | None = None,
        *,
        depth: ArrayLike | None = None,
        start: float | None = None,
        stop: float | None = None,
        method: InterpolationMethod | Mapping[str, InterpolationMethod] = "linear",
        max_gap: float | None = None,
    ) -> Well:
        """Resample all curves onto a new depth axis.

        Provide *either* a regular ``step`` (optionally with ``start``/``stop``)
        *or* an explicit target ``depth`` array. See
        :func:`geomatrix.well.depth.interpolate_curve` for the exact rules:
        nothing is extrapolated, NaN holes are not filled, and ``max_gap``
        optionally forbids bridging wide sampling gaps.

        Parameters
        ----------
        step : float, optional
            Regular spacing in the well's depth unit.
        depth : array_like, optional
            Explicit target depths in the well's depth unit.
        start, stop : float, optional
            Limits of the regular grid (default: the well's top and base).
            Ignored when *depth* is given.
        method : {"linear", "nearest"} or mapping, optional
            Interpolation method for all curves, or ``{curve: method}`` for
            curve-specific methods (unlisted curves use ``"linear"``). Use
            ``"nearest"`` for discrete curves.
        max_gap : float, optional
            Maximum original sampling interval across which values are produced.

        Returns
        -------
        Well
            New well on the target depth axis (same metadata).

        Raises
        ------
        InvalidDepthError
            If depth is not strictly increasing (sort and resolve duplicates
            first) or the well is empty when ``step`` is used.
        ValueError
            If both or neither of *step* and *depth* are given, or *method* is
            invalid.
        CurveNotFoundError
            If *method* names an unknown curve.

        Notes
        -----
        Resampling cannot add vertical resolution. Going to a coarser grid
        aliases features thinner than the new step; going finer only
        interpolates between existing samples.
        """
        if (step is None) == (depth is None):
            msg = "Specify exactly one of 'step' or 'depth'."
            raise ValueError(msg)
        _depth.check_strictly_increasing(self._depth)

        if depth is not None:
            new_depth = as_float_array(depth, "depth")
        else:
            assert step is not None
            if self.n_samples == 0:
                msg = "Cannot build a regular grid for an empty well."
                raise InvalidDepthError(msg)
            new_depth = _depth.make_regular_grid(
                self.top if start is None else start,
                self.base if stop is None else stop,
                step,
            )

        methods: dict[str, InterpolationMethod]
        if isinstance(method, str):
            methods = dict.fromkeys(self._curves, method)
        else:
            for n in method:
                self._require(n)
            methods = {n: method.get(n, "linear") for n in self._curves}

        curves = {
            n: _depth.interpolate_curve(
                self._depth, a, new_depth, method=methods[n], max_gap=max_gap
            )
            for n, a in self._curves.items()
        }
        params: dict[str, Any] = {
            "step": step,
            "start": start,
            "stop": stop,
            "n_target_depths": int(new_depth.size) if depth is not None else None,
            "method": method if isinstance(method, str) else dict(method),
            "max_gap": max_gap,
        }
        return self._evolve_logged(
            "resample",
            params,
            notes=f"{self.n_samples} -> {new_depth.size} samples",
            depth=new_depth,
            curves=curves,
        )

    def align_to(
        self,
        reference: Well | ArrayLike,
        *,
        method: InterpolationMethod | Mapping[str, InterpolationMethod] = "linear",
        max_gap: float | None = None,
    ) -> Well:
        """Resample onto the depth axis of another well (or an explicit array).

        When *reference* is a :class:`Well`, this well is first converted to the
        reference's depth unit, so the returned well shares the reference depth
        values exactly and the two can be compared sample by sample.

        Parameters
        ----------
        reference : Well or array_like
            Target depths. An array is interpreted in this well's depth unit.
        method, max_gap
            As for :meth:`resample`.

        Raises
        ------
        ValueError
            If the depth units of the two wells are not recognised/convertible.
        """
        if isinstance(reference, Well):
            base = (
                self
                if normalize_unit(reference.depth_unit) == self._depth_unit
                else self.to_depth_unit(reference.depth_unit)
            )
            return base.resample(depth=reference.depth, method=method, max_gap=max_gap)
        return self.resample(depth=reference, method=method, max_gap=max_gap)

    # ----------------------------------------------- preprocessing and quality control
    def missing_report(
        self, curves: str | Iterable[str] | None = None
    ) -> MissingDataReport:
        """Report missing data per curve, including every missing interval.

        See :func:`geomatrix.well.preprocessing.missing_report`.
        """
        from geomatrix.well.preprocessing.missing import missing_report

        return missing_report(self, curves)

    def fill_missing(
        self,
        curves: str | Iterable[str] | None = None,
        *,
        method: FillMethod | Mapping[str, FillMethod] = "linear",
        max_gap: float | None = None,
        allow_unlimited: bool = False,
        suffix: str | None = None,
    ) -> Well:
        """Fill missing samples without bridging gaps you have not allowed.

        ``max_gap`` (depth units) or ``allow_unlimited=True`` is required. See
        :func:`geomatrix.well.preprocessing.fill_missing`.
        """
        from geomatrix.well.preprocessing.missing import fill_missing

        return fill_missing(
            self,
            curves,
            method=method,
            max_gap=max_gap,
            allow_unlimited=allow_unlimited,
            suffix=suffix,
        )

    def detect_outliers(
        self,
        method: str = "modified_zscore",
        curves: str | Iterable[str] | None = None,
        **params: Any,
    ) -> OutlierResult:
        """Flag outliers without changing the well.

        See :func:`geomatrix.well.preprocessing.detect_outliers`.
        """
        from geomatrix.well.preprocessing.outliers import detect_outliers

        return detect_outliers(self, method, curves, **params)  # type: ignore[arg-type]

    def mask_outliers(
        self,
        flags: OutlierResult | Mapping[str, ArrayLike],
        *,
        curves: str | Iterable[str] | None = None,
        suffix: str | None = None,
    ) -> Well:
        """Set flagged samples to ``NaN`` (explicit, recorded in history).

        See :func:`geomatrix.well.preprocessing.mask_outliers`.
        """
        from geomatrix.well.preprocessing.outliers import mask_outliers

        return mask_outliers(self, flags, curves=curves, suffix=suffix)

    def smooth(
        self,
        method: str,
        curves: str | Iterable[str] | None = None,
        **options: Any,
    ) -> Well:
        """Smooth or low-pass filter curves.

        ``method`` is one of ``"moving_average"``, ``"median"``, ``"gaussian"``,
        ``"savgol"`` or ``"lowpass"``. See
        :func:`geomatrix.well.preprocessing.smooth_curves` for the parameters and
        the geological implications of each method.
        """
        from geomatrix.well.preprocessing.filtering import smooth_curves

        return smooth_curves(self, method, curves, **options)  # type: ignore[arg-type]

    def qc_report(self, **options: Any) -> WellQCReport:
        """Run the quality-control checks (the well is not modified).

        See :func:`geomatrix.well.qc.qc_report` for the options.
        """
        from geomatrix.well.qc.report import qc_report

        return qc_report(self, **options)

    def clip_curve(
        self,
        curves: str | Iterable[str] | None = None,
        *,
        lower: float | None = None,
        upper: float | None = None,
        suffix: str | None = None,
    ) -> Well:
        """Clip finite values of selected curve(s) to ``[lower, upper]``.

        Missing samples (``NaN``/``inf``) are preserved untouched.

        Parameters
        ----------
        curves : str or iterable of str, optional
            Curves to clip (default: all).
        lower, upper : float, optional
            At least one finite bound must be specified.
        suffix : str, optional
            If given, write clipped values into ``f"{name}{suffix}"`` and keep
            the original curves intact.

        Raises
        ------
        ValueError
            If both bounds are ``None``, non-finite, or ``lower > upper``.
        """
        from geomatrix.well.preprocessing._common import resolve_curves

        if lower is None and upper is None:
            msg = "Specify at least one of 'lower' or 'upper'."
            raise ValueError(msg)
        if lower is not None and not np.isfinite(lower):
            msg = f"lower must be finite, got {lower!r}."
            raise ValueError(msg)
        if upper is not None and not np.isfinite(upper):
            msg = f"upper must be finite, got {upper!r}."
            raise ValueError(msg)
        if lower is not None and upper is not None and lower > upper:
            msg = f"lower ({lower}) must not exceed upper ({upper})."
            raise ValueError(msg)

        names = resolve_curves(self, curves)
        out_curves = {n: a.copy() for n, a in self._curves.items()}
        out_info = dict(self._info)
        affected: list[str] = []
        n_clipped = 0
        for name in names:
            arr = self._curves[name]
            finite = np.isfinite(arr)
            clipped = arr.copy()
            if finite.any():
                new_vals = np.clip(arr[finite], lower, upper)
                n_clipped += int(np.sum(new_vals != arr[finite]))
                clipped[finite] = new_vals
            target = f"{name}{suffix}" if suffix else name
            out_curves[target] = clipped
            if suffix:
                out_info[target] = replace(self._info[name], mnemonic=target)
            affected.append(target)
        return self._evolve_logged(
            "clip_curve",
            {
                "curves": list(names),
                "lower": lower,
                "upper": upper,
                "suffix": suffix,
            },
            affected=affected,
            notes=f"clipped {n_clipped} sample(s)",
            curves=out_curves,
            curve_info=out_info,
        )

    def estimate_depth_shift(
        self,
        reference: str,
        target: str,
        *,
        max_shift: float,
        min_overlap: int = 10,
        depth_range: tuple[float, float] | None = None,
    ) -> DepthShiftResult:
        """Estimate the bulk depth shift aligning *target* onto *reference*.

        See :func:`geomatrix.well.preprocessing.estimate_depth_shift`.
        """
        from geomatrix.well.preprocessing.depth_shift import estimate_depth_shift

        return estimate_depth_shift(
            self,
            reference,
            target,
            max_shift=max_shift,
            min_overlap=min_overlap,
            depth_range=depth_range,
        )

    def shift_curve(
        self,
        curves: str | Iterable[str],
        shift: float,
        *,
        method: InterpolationMethod = "linear",
        max_gap: float | None = None,
        suffix: str | None = None,
    ) -> Well:
        """Shift one or more curves along depth (positive = downward).

        See :func:`geomatrix.well.preprocessing.shift_curve`.
        """
        from geomatrix.well.preprocessing.depth_shift import shift_curve

        return shift_curve(
            self,
            curves,
            shift,
            method=method,
            max_gap=max_gap,
            suffix=suffix,
        )

    # ---------------------------------------------- lazy visualisation shortcuts
    def log_plot(
        self,
        *,
        depth_range: tuple[float, float] | None = None,
        title: str | None = None,
        **kwargs: Any,
    ) -> WellLogPlot:
        """Create an empty :class:`~geomatrix.well.visualization.WellLogPlot`."""
        from geomatrix.well.visualization.logplot import WellLogPlot

        return WellLogPlot(self, depth_range=depth_range, title=title, **kwargs)

    def quick_plot(
        self,
        *,
        template: str | None = None,
        depth_range: tuple[float, float] | None = None,
        **kwargs: Any,
    ) -> WellLogPlot:
        """Create a ready-to-draw :class:`~geomatrix.well.visualization.WellLogPlot`.

        When *template* is ``None``, uses :meth:`WellLogPlot.quick`; otherwise
        uses :meth:`WellLogPlot.template` (e.g. ``"triple_combo"``,
        ``"quad_combo"``, ``"qc"``).
        """
        from geomatrix.well.visualization.logplot import WellLogPlot

        if template is None:
            return WellLogPlot.quick(self, depth_range=depth_range, **kwargs)
        return WellLogPlot.template(self, template, depth_range=depth_range, **kwargs)

    def plot_curve(self, curve: str, **kwargs: Any) -> Axes:
        """Plot a single curve against depth (lazy wrapper around :func:`plot_curve`)."""
        from geomatrix.well.visualization.plots import plot_curve

        return plot_curve(self, curve, **kwargs)

    def plot_crossplot(self, x: str, y: str, **kwargs: Any) -> Axes:
        """Plot a crossplot of *x* versus *y* (lazy wrapper around :func:`plot_crossplot`)."""
        from geomatrix.well.visualization.plots import plot_crossplot

        return plot_crossplot(self, x, y, **kwargs)

    def plot_histogram(
        self, curves: str | Iterable[str] | None = None, **kwargs: Any
    ) -> Figure:
        """Plot curve histograms (lazy wrapper around :func:`plot_histogram`)."""
        from geomatrix.well.visualization.plots import plot_histogram

        return plot_histogram(self, curves, **kwargs)

    def plot_missing_data(
        self, curves: str | Iterable[str] | None = None, **kwargs: Any
    ) -> Axes:
        """Plot the missing-data map (lazy wrapper around :func:`plot_missing_data`)."""
        from geomatrix.well.visualization.plots import plot_missing_data

        return plot_missing_data(self, curves, **kwargs)

    # ---------------------------------------------------------------- comparison
    def equals(
        self,
        other: object,
        *,
        rtol: float = 1e-9,
        atol: float = 0.0,
        check_metadata: bool = True,
    ) -> bool:
        """Test whether two wells hold the same data (NaN == NaN).

        Parameters
        ----------
        other : object
            Object to compare with; non-wells return ``False``.
        rtol, atol : float, optional
            Tolerances for depth and curve values (see :func:`numpy.allclose`).
        check_metadata : bool, optional
            Also compare name, units, descriptions, header, parameters and tops.
        """
        if not isinstance(other, Well):
            return False
        if self.curves != other.curves or self._depth.shape != other._depth.shape:
            return False
        if not np.allclose(self._depth, other._depth, rtol=rtol, atol=atol):
            return False
        for n in self._curves:
            if not np.allclose(
                self._curves[n], other._curves[n], rtol=rtol, atol=atol, equal_nan=True
            ):
                return False
        if check_metadata:
            return (
                self._name == other._name
                and self._depth_name == other._depth_name
                and self._depth_unit == other._depth_unit
                and self._info == other._info
                and self._header == other._header
                and self._parameters == other._parameters
                and self._tops == other._tops
            )
        return True

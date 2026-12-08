"""Collections of wells for multi-well workflows."""

from __future__ import annotations

import warnings
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from os import PathLike
from pathlib import Path
from typing import Any, Literal, TypeVar

import pandas as pd

from geomatrix.exceptions import GeoMatrixError, WellDataError
from geomatrix.well.depth import InterpolationMethod
from geomatrix.well.models import Well
from geomatrix.well.qc.ranges import canonical_unit
from geomatrix.well.qc.report import WellQCReport, qc_report

T = TypeVar("T")


class WellCollection:
    """An ordered set of wells with unique names.

    The collection is immutable: :meth:`add`, :meth:`remove`, :meth:`apply` and
    the batch helpers return a *new* collection and leave the original (and its
    wells) untouched.

    Parameters
    ----------
    wells : iterable of Well
        Wells to hold. Names must be unique.

    Raises
    ------
    WellDataError
        If two wells share a name or an item is not a :class:`Well`.

    Examples
    --------
    >>> a = Well("A", [1.0, 2.0], {"GR": [1.0, 2.0], "RHOB": [2.3, 2.4]})
    >>> b = Well("B", [1.0, 2.0], {"GR": [3.0, 4.0]})
    >>> wells = WellCollection([a, b])
    >>> wells.names
    ['A', 'B']
    >>> wells.common_curves()
    ['GR']
    """

    def __init__(self, wells: Iterable[Well] = ()) -> None:
        items: tuple[Any, ...] = tuple(wells)
        for w in items:
            if not isinstance(w, Well):
                msg = f"WellCollection holds Well objects, got {type(w).__name__}."
                raise WellDataError(msg)
        names = [w.name for w in items]
        dups = sorted({n for n in names if names.count(n) > 1})
        if dups:
            msg = (
                f"Duplicate well names {dups}. Rename the wells (Well.with_name) "
                "or read files with name_from='file'."
            )
            raise WellDataError(msg)
        self._wells: dict[str, Well] = {w.name: w for w in items}

    # ----------------------------------------------------------- construction
    @classmethod
    def from_files(
        cls,
        paths: Iterable[str | PathLike[str]],
        *,
        name_from: Literal["header", "file"] = "header",
        on_error: Literal["raise", "warn"] = "raise",
        **read_options: Any,
    ) -> WellCollection:
        """Read several LAS files into a collection.

        Parameters
        ----------
        paths : iterable of path-like
            LAS files, in the order wells should appear.
        name_from : {"header", "file"}, optional
            Name wells from the LAS ``WELL`` entry (default, falling back to the
            file name) or always from the file name (useful if headers repeat
            the same name).
        on_error : {"raise", "warn"}, optional
            ``"raise"`` stops at the first unreadable file; ``"warn"`` emits a
            :class:`UserWarning` and skips it.
        **read_options
            Forwarded to :func:`geomatrix.io.well.read_las`.

        Raises
        ------
        GeoMatrixError, OSError
            If a file cannot be read and ``on_error="raise"``.
        WellDataError
            If well names collide.
        """
        from geomatrix.io.well.las import read_las  # lazy: needs optional lasio

        if name_from not in ("header", "file"):
            msg = "name_from must be 'header' or 'file'."
            raise ValueError(msg)
        if on_error not in ("raise", "warn"):
            msg = "on_error must be 'raise' or 'warn'."
            raise ValueError(msg)

        wells: list[Well] = []
        for p in paths:
            path = Path(p)
            try:
                opts = dict(read_options)
                if name_from == "file":
                    opts["name"] = path.stem
                wells.append(read_las(path, **opts))
            except (GeoMatrixError, OSError) as exc:
                if on_error == "raise":
                    raise
                warnings.warn(f"Skipping {path}: {exc}", UserWarning, stacklevel=2)
        return cls(wells)

    @classmethod
    def from_directory(
        cls,
        directory: str | PathLike[str],
        *,
        pattern: str = "*.las",
        recursive: bool = False,
        **kwargs: Any,
    ) -> WellCollection:
        """Read every matching LAS file of a directory (sorted by name).

        Parameters
        ----------
        directory : path-like
            Directory to search; must exist.
        pattern : str, optional
            Glob pattern, matched case-insensitively on the file name.
        recursive : bool, optional
            Search sub-directories too.
        **kwargs
            Forwarded to :meth:`from_files`.

        Raises
        ------
        NotADirectoryError
            If *directory* is not an existing directory.
        """
        root = Path(directory)
        if not root.is_dir():
            msg = f"Not a directory: {root}"
            raise NotADirectoryError(msg)
        it = root.rglob("*") if recursive else root.glob("*")
        import fnmatch

        files = sorted(
            p
            for p in it
            if p.is_file() and fnmatch.fnmatch(p.name.lower(), pattern.lower())
        )
        return cls.from_files(files, **kwargs)

    # ----------------------------------------------------------------- access
    @property
    def names(self) -> list[str]:
        """Well names in collection order."""
        return list(self._wells)

    @property
    def wells(self) -> list[Well]:
        """The wells in collection order."""
        return list(self._wells.values())

    def __len__(self) -> int:
        """Return the number of wells."""
        return len(self._wells)

    def __iter__(self) -> Iterator[Well]:
        """Iterate over the wells."""
        return iter(self._wells.values())

    def __contains__(self, name: object) -> bool:
        """Return whether a well with this name exists."""
        return name in self._wells

    def __getitem__(self, key: str | int) -> Well:
        """Return a well by name or by position."""
        if isinstance(key, int):
            return self.wells[key]
        try:
            return self._wells[key]
        except KeyError:
            msg = f"Well {key!r} not found. Available wells: {self.names}."
            raise KeyError(msg) from None

    def get(self, name: str, default: Well | None = None) -> Well | None:
        """Return the well called *name*, or *default* if absent."""
        return self._wells.get(name, default)

    def __repr__(self) -> str:
        """Return a short description."""
        return f"WellCollection(n_wells={len(self)}, names={self.names})"

    def add(self, well: Well, *, overwrite: bool = False) -> WellCollection:
        """Return a new collection including *well*.

        Raises
        ------
        WellDataError
            If a well of that name exists and ``overwrite`` is ``False``.
        """
        if well.name in self._wells and not overwrite:
            msg = (
                f"Well {well.name!r} already exists; pass overwrite=True to replace it."
            )
            raise WellDataError(msg)
        wells = {**self._wells, well.name: well}
        return WellCollection(wells.values())

    def remove(self, name: str) -> WellCollection:
        """Return a new collection without the well called *name*.

        Raises
        ------
        KeyError
            If the well does not exist.
        """
        self[name]  # raises a helpful KeyError
        return WellCollection(w for n, w in self._wells.items() if n != name)

    # ------------------------------------------------------ curve availability
    def all_curves(self) -> list[str]:
        """Return every curve name found in any well (first-seen order)."""
        seen: dict[str, None] = {}
        for w in self:
            seen.update(dict.fromkeys(w.curves))
        return list(seen)

    def common_curves(self) -> list[str]:
        """Return the curve names present in *every* well (first well's order)."""
        if not self._wells:
            return []
        sets = [set(w.curves) for w in self]
        common = set.intersection(*sets)
        return [c for c in self.wells[0].curves if c in common]

    def curve_availability(self) -> pd.DataFrame:
        """Return a boolean table (rows: wells, columns: curves).

        ``True`` means the well has the curve *and* it holds at least one finite
        value; a curve that exists but is entirely null is ``False``.
        """
        cols = self.all_curves()
        data = {
            w.name: {c: (c in w and c not in w.empty_curves()) for c in cols}
            for w in self
        }
        table: pd.DataFrame = pd.DataFrame.from_dict(data, orient="index", columns=cols)
        table.index.name = "well"
        result: pd.DataFrame = table.astype(bool)
        return result

    def missing_curves(self, required: Iterable[str]) -> dict[str, list[str]]:
        """Return ``{well: [missing curves]}`` for wells lacking *required* curves."""
        req = list(required)
        out = {w.name: w.missing_curves(req) for w in self}
        return {k: v for k, v in out.items() if v}

    def summary(self) -> pd.DataFrame:
        """Return one row per well: size, depth extent, sampling and curves."""
        rows = []
        for w in self:
            s = w.sampling
            rows.append(
                {
                    "well": w.name,
                    "n_samples": w.n_samples,
                    "top": w.top,
                    "base": w.base,
                    "depth_unit": w.depth_unit,
                    "step": s.step,
                    "is_regular": s.is_regular,
                    "n_duplicates": s.n_duplicates,
                    "n_curves": len(w.curves),
                    "n_empty_curves": len(w.empty_curves()),
                }
            )
        columns = [
            "well", "n_samples", "top", "base", "depth_unit", "step",
            "is_regular", "n_duplicates", "n_curves", "n_empty_curves",
        ]  # fmt: skip
        table: pd.DataFrame = pd.DataFrame(rows, columns=columns).set_index("well")
        return table

    # --------------------------------------------------------- batch operations
    def apply(
        self,
        func: Callable[[Well], Well],
        *,
        on_error: Literal["raise", "warn"] = "raise",
    ) -> WellCollection:
        """Apply a ``Well -> Well`` function to every well.

        Parameters
        ----------
        func : callable
            Function returning a new well, e.g.
            ``lambda w: w.resample(0.5)``.
        on_error : {"raise", "warn"}, optional
            With ``"warn"`` a failing well is dropped with a
            :class:`UserWarning` instead of aborting the batch.

        Returns
        -------
        WellCollection
            Collection of the results. The original is unchanged.
        """
        results: list[Well] = []
        for w in self:
            try:
                results.append(func(w))
            except (GeoMatrixError, ValueError, KeyError) as exc:
                if on_error == "raise":
                    raise
                warnings.warn(
                    f"Skipping well {w.name!r}: {exc}", UserWarning, stacklevel=2
                )
        return WellCollection(results)

    def map(self, func: Callable[[Well], T]) -> dict[str, T]:
        """Apply *func* to every well and return ``{well name: result}``."""
        return {w.name: func(w) for w in self}

    def select_curves(
        self, names: Sequence[str], *, missing: Literal["raise", "ignore"] = "raise"
    ) -> WellCollection:
        """Keep only *names* in every well (see :meth:`Well.select_curves`)."""
        return self.apply(lambda w: w.select_curves(names, missing=missing))

    def rename_curves(
        self,
        mapping: Mapping[str, str],
        *,
        missing: Literal["raise", "ignore"] = "raise",
    ) -> WellCollection:
        """Rename curves in every well.

        With ``missing="ignore"``, entries of *mapping* that a particular well
        does not have are skipped for that well (handy for harmonising
        mnemonics across wells).
        """

        def _rename(w: Well) -> Well:
            m = (
                mapping
                if missing == "raise"
                else {k: v for k, v in mapping.items() if k in w}
            )
            return w.rename_curves(m)

        return self.apply(_rename)

    def to_depth_unit(self, unit: str) -> WellCollection:
        """Convert the depth axis of every well to *unit*."""
        return self.apply(lambda w: w.to_depth_unit(unit))

    def resample(
        self,
        step: float,
        *,
        method: InterpolationMethod | Mapping[str, InterpolationMethod] = "linear",
        max_gap: float | None = None,
    ) -> WellCollection:
        """Resample every well to a regular *step* (see :meth:`Well.resample`)."""
        return self.apply(lambda w: w.resample(step, method=method, max_gap=max_gap))

    def to_dataframe(self, curves: Sequence[str] | None = None) -> pd.DataFrame:
        """Stack all wells into one DataFrame indexed by ``(WELL, DEPTH)``.

        Parameters
        ----------
        curves : sequence of str, optional
            Curves to include (default: curves common to all wells).

        Raises
        ------
        WellDataError
            If wells use different depth units (convert them first with
            :meth:`to_depth_unit`).
        """
        if not self._wells:
            empty: pd.DataFrame = pd.DataFrame()
            return empty
        units = {w.depth_unit for w in self}
        if len(units) > 1:
            msg = (
                f"Wells use different depth units {sorted(units)}; convert them "
                "with to_depth_unit() before stacking."
            )
            raise WellDataError(msg)
        cols = self.common_curves() if curves is None else list(curves)
        frames = {}
        for w in self:
            df = w.to_dataframe(cols)
            df.index.name = "DEPTH"
            frames[w.name] = df
        out = pd.concat(frames, names=["WELL"])
        out.attrs = {"depth_unit": next(iter(units))}
        return out

    # ------------------------------------------------- alignment and quality control
    def align(
        self,
        step: float,
        *,
        overlap: Literal["intersection", "union"] = "intersection",
        origin: float = 0.0,
        depth_unit: str | None = None,
        method: InterpolationMethod | Mapping[str, InterpolationMethod] = "linear",
        max_gap: float | None = None,
    ) -> WellCollection:
        """Resample every well onto one common regular depth grid.

        All returned wells share *identical* depth values and unit, so they can be
        compared or stacked sample by sample. See
        :func:`geomatrix.well.preprocessing.align_wells`.

        Parameters
        ----------
        step : float
            Grid spacing in the target depth unit.
        overlap : {"intersection", "union"}, optional
            Depth range of the grid: covered by every well, or by any well.
        origin : float, optional
            Anchor of the grid lattice.
        depth_unit : str, optional
            Target unit (default: that of the first well).
        method, max_gap
            Interpolation options (see :meth:`Well.resample`).

        Raises
        ------
        InvalidDepthError
            If a well's depth is unsorted/duplicated or there is no common grid.
        """
        from geomatrix.well.preprocessing.alignment import align_wells

        aligned = align_wells(
            self.wells,
            step,
            overlap=overlap,
            origin=origin,
            depth_unit=depth_unit,
            method=method,
            max_gap=max_gap,
        )
        return WellCollection(aligned)

    def align_to(
        self,
        reference: str | Well,
        *,
        method: InterpolationMethod | Mapping[str, InterpolationMethod] = "linear",
        max_gap: float | None = None,
    ) -> WellCollection:
        """Resample every well onto the depth axis of a reference well.

        Parameters
        ----------
        reference : str or Well
            A well of this collection (by name) or any :class:`Well`.
        method, max_gap
            Interpolation options (see :meth:`Well.resample`).
        """
        ref = self[reference] if isinstance(reference, str) else reference
        return self.apply(lambda w: w.align_to(ref, method=method, max_gap=max_gap))

    def qc_reports(self, **options: Any) -> dict[str, WellQCReport]:
        """Return ``{well name: WellQCReport}`` (options as for :func:`qc_report`)."""
        return {w.name: qc_report(w, **options) for w in self}

    def qc_summary(self, **options: Any) -> pd.DataFrame:
        """Return one QC row per well (counts of issues and worst curve statistics)."""
        rows = []
        for name, rep in self.qc_reports(**options).items():
            c = rep.curves
            rows.append(
                {
                    "well": name,
                    "passed": rep.passed,
                    "n_errors": len(rep.errors),
                    "n_warnings": len(rep.warnings),
                    "n_samples": rep.well["n_samples"],
                    "n_curves": rep.well["n_curves"],
                    "max_pct_missing": float(c["pct_missing"].max())
                    if len(c)
                    else float("nan"),
                    "n_inf": int(c["n_inf"].sum()) if len(c) else 0,
                    "n_out_of_range": int(c["n_out_of_range"].sum()) if len(c) else 0,
                    "n_outliers": int(c["n_outliers"].sum()) if len(c) else 0,
                    "n_duplicate_depths": rep.duplicates["n_duplicate_depths"],
                    "is_regular": rep.sampling["is_regular"],
                }
            )
        columns = [
            "well", "passed", "n_errors", "n_warnings", "n_samples", "n_curves",
            "max_pct_missing", "n_inf", "n_out_of_range", "n_outliers",
            "n_duplicate_depths", "is_regular",
        ]  # fmt: skip
        table: pd.DataFrame = pd.DataFrame(rows, columns=columns).set_index("well")
        return table

    def unit_conflicts(self) -> pd.DataFrame:
        """List curves whose unit differs between wells.

        Units are compared after canonicalising common spellings (``g/cm3`` and
        ``G/CC`` agree). Curves with an empty unit are reported as the unit
        ``""`` so a missing unit in one well is also flagged as a conflict.

        Returns
        -------
        pandas.DataFrame
            Rows ``(curve, well, unit, canonical_unit)`` for every curve found with
            more than one distinct canonical unit; empty if there are none.
        """
        seen: dict[str, dict[str, tuple[str, str]]] = {}
        for w in self:
            for cname, unit in w.curve_units().items():
                seen.setdefault(cname, {})[w.name] = (unit, canonical_unit(unit))
        rows = [
            {"curve": c, "well": wn, "unit": u, "canonical_unit": cu}
            for c, per_well in seen.items()
            if len({cu for _, cu in per_well.values()}) > 1
            for wn, (u, cu) in per_well.items()
        ]
        table: pd.DataFrame = pd.DataFrame(
            rows, columns=["curve", "well", "unit", "canonical_unit"]
        )
        return table

    # ---------------------------------------------- lazy visualisation shortcuts
    def plot_comparison(self, curve: str, **kwargs: Any) -> Any:
        """Compare one curve across wells (lazy wrapper around :func:`plot_well_comparison`)."""
        from geomatrix.well.visualization.plots import plot_well_comparison

        return plot_well_comparison(self, curve, **kwargs)

    def plot_section(self, curves: str | Sequence[str], **kwargs: Any) -> Any:
        """Plot a multi-well correlation section (lazy wrapper around :func:`plot_multiwell_section`)."""
        from geomatrix.well.visualization.advanced import plot_multiwell_section

        return plot_multiwell_section(self, curves, **kwargs)

    def plot_curve_availability(self, **kwargs: Any) -> Any:
        """Plot the multi-well curve availability matrix (lazy wrapper)."""
        from geomatrix.well.visualization.advanced import plot_curve_availability

        return plot_curve_availability(self, **kwargs)

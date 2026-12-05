"""Well quality-control report.

:func:`qc_report` inspects a well *without changing it* and returns a
:class:`WellQCReport` that is both readable (``print(report)``) and machine
readable (:meth:`WellQCReport.to_dict`, :meth:`WellQCReport.to_json`).

What is checked
---------------
missing data, duplicate depths, invalid measurements (infinite values, leaked
null values, values outside a plausible range), statistical outliers, curve
availability, depth coverage, sampling irregularities and unit inconsistencies.

The ``issues`` list turns the numbers into findings using *screening thresholds*
(``missing_warn_pct``, ``outlier_warn_pct``, ...). They are conventions for
triage, not standards: tune them for your data. A clean report means no
*detectable* problem, not that the data are correct.
"""

from __future__ import annotations

import json
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import numpy as np
import pandas as pd

from geomatrix.utils.serialization import to_jsonable
from geomatrix.well.models import Well
from geomatrix.well.preprocessing.missing import MissingDataReport, missing_report
from geomatrix.well.preprocessing.outliers import detect_outliers
from geomatrix.well.qc.ranges import (
    COMMON_PHYSICAL_RANGES,
    canonical_unit,
    curve_family,
)
from geomatrix.well.units import normalize_depth_unit

Severity = Literal["error", "warning", "info"]
RangeSpec = Mapping[str, tuple[float | None, float | None]]


@dataclass(frozen=True)
class QCIssue:
    """One finding of a QC report.

    Attributes
    ----------
    severity : {"error", "warning", "info"}
        ``error``: data are unusable or violate an invariant; ``warning``:
        likely problem worth inspecting; ``info``: noteworthy but benign.
    code : str
        Stable machine-readable identifier, e.g. ``"high_missing"``.
    message : str
        Human-readable explanation.
    curve : str or None
        Curve concerned, if any.
    """

    severity: Severity
    code: str
    message: str
    curve: str | None = None

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serialisable dictionary."""
        return {
            "severity": self.severity,
            "code": self.code,
            "curve": self.curve,
            "message": self.message,
        }


@dataclass(frozen=True, eq=False)
class WellQCReport:
    """Quality-control findings for one well.

    Attributes
    ----------
    well : dict
        ``name``, ``n_samples``, ``n_curves``, ``depth_unit``, ``las_version``,
        ``source``.
    depth : dict
        Depth coverage: ``top``, ``base``, ``thickness``, ``is_sorted``,
        ``is_strictly_increasing``.
    sampling : dict
        :class:`~geomatrix.well.SamplingInfo` fields plus ``gaps`` (the largest
        sampling gaps as ``top``/``base``/``thickness`` records).
    duplicates : dict
        ``n_duplicate_samples``, ``n_duplicate_depths`` and a (capped) list of
        ``depth_values``.
    curves : pandas.DataFrame
        One row per curve: unit, validity counts (``n_valid``, ``n_missing``,
        ``pct_missing``, ``n_nan``, ``n_inf``), ``n_null_value`` (samples equal to
        the well's null value, i.e. nulls that were never converted),
        ``n_out_of_range`` with the applied ``range_lower``/``range_upper``,
        ``n_outliers``/``pct_outliers`` (percentage of valid samples), and the
        first/last valid depth.
    missing : MissingDataReport
        Missing-data analysis, including every interval.
    availability : dict
        ``expected``, ``present``, ``missing`` and ``empty`` curve lists.
    units : pandas.DataFrame
        Per curve: ``unit``, ``canonical_unit``, ``family``, ``expected_unit`` and
        a ``status`` of ``ok``, ``missing_unit``, ``unexpected_unit`` or
        ``unchecked``.
    outliers : dict
        Method, parameters and per-curve counts.
    issues : tuple of QCIssue
        Findings derived from the numbers above.
    settings : dict
        Thresholds and options used, for reproducibility.
    """

    well: dict[str, Any]
    depth: dict[str, Any]
    sampling: dict[str, Any]
    duplicates: dict[str, Any]
    curves: pd.DataFrame
    missing: MissingDataReport
    availability: dict[str, Any]
    units: pd.DataFrame
    outliers: dict[str, Any]
    issues: tuple[QCIssue, ...]
    settings: dict[str, Any]

    @property
    def errors(self) -> list[QCIssue]:
        """Issues with severity ``error``."""
        return [i for i in self.issues if i.severity == "error"]

    @property
    def warnings(self) -> list[QCIssue]:
        """Issues with severity ``warning``."""
        return [i for i in self.issues if i.severity == "warning"]

    @property
    def passed(self) -> bool:
        """``True`` if there are no errors (warnings and info are allowed)."""
        return not self.errors

    def to_dict(self) -> dict[str, Any]:
        """Return the whole report as a JSON-serialisable dictionary.

        ``NaN``/``inf`` become ``None``; tables become lists of records.
        """
        return {
            "well": to_jsonable(self.well),
            "passed": self.passed,
            "n_errors": len(self.errors),
            "n_warnings": len(self.warnings),
            "depth": to_jsonable(self.depth),
            "sampling": to_jsonable(self.sampling),
            "duplicates": to_jsonable(self.duplicates),
            "curves": to_jsonable(self.curves),
            "missing": self.missing.to_dict(),
            "availability": to_jsonable(self.availability),
            "units": to_jsonable(self.units),
            "outliers": to_jsonable(self.outliers),
            "issues": [i.to_dict() for i in self.issues],
            "settings": to_jsonable(self.settings),
        }

    def to_json(self, path: str | Path | None = None, *, indent: int | None = 2) -> str:
        """Serialise the report to JSON.

        Parameters
        ----------
        path : str or pathlib.Path, optional
            If given, the JSON is also written to this file (overwriting it).
        indent : int, optional
            JSON indentation (``None`` for compact output).

        Returns
        -------
        str
            The JSON text (strictly valid: no ``NaN`` tokens).
        """
        text = json.dumps(self.to_dict(), indent=indent, allow_nan=False)
        if path is not None:
            Path(path).write_text(text, encoding="utf-8")
        return text

    def __str__(self) -> str:
        """Format a readable text report."""
        w = self.well
        lines = [
            f"QC report for well {w['name']!r}: "
            f"{'PASSED' if self.passed else 'FAILED'} "
            f"({len(self.errors)} error(s), {len(self.warnings)} warning(s))",
            f"  samples {w['n_samples']}, curves {w['n_curves']}, "
            f"depth {self.depth['top']:g}-{self.depth['base']:g} {w['depth_unit']}",
        ]
        for i in self.issues:
            where = f" ({i.curve})" if i.curve else ""
            lines.append(f"  [{i.severity}] {i.code}{where}: {i.message}")
        if len(self.curves):
            lines.append("")
            lines.append(
                self.curves[
                    ["unit", "pct_missing", "n_inf", "n_out_of_range", "n_outliers"]
                ].to_string(float_format=lambda v: f"{v:.3g}")
            )
        return "\n".join(lines)


def _apply_range(
    name: str, unit: str, physical_ranges: Literal["common"] | RangeSpec | None
) -> tuple[float | None, float | None] | None:
    if physical_ranges is None:
        return None
    if isinstance(physical_ranges, str):
        family = curve_family(name)
        if family is None:
            return None
        pr = COMMON_PHYSICAL_RANGES[family]
        if canonical_unit(unit) != pr.unit:
            return None
        return pr.lower, pr.upper
    return physical_ranges.get(name)


def qc_report(
    well: Well,
    *,
    expected_curves: Iterable[str] | None = None,
    outlier_method: Literal[
        "zscore", "modified_zscore", "iqr", "rolling", "range"
    ] = "modified_zscore",
    outlier_params: Mapping[str, Any] | None = None,
    physical_ranges: Literal["common"] | RangeSpec | None = "common",
    missing_warn_pct: float = 25.0,
    outlier_warn_pct: float = 1.0,
    gap_factor: float = 1.5,
    rtol: float = 1e-2,
    max_listed: int = 50,
) -> WellQCReport:
    """Run the quality-control checks on a well (the well is not modified).

    Parameters
    ----------
    well : Well
        Well to inspect.
    expected_curves : iterable of str, optional
        Curves the well should have; absent ones are errors, entirely missing
        ones warnings.
    outlier_method : str, optional
        Outlier detector (see :func:`~geomatrix.well.preprocessing.detect_outliers`).
    outlier_params : mapping, optional
        Parameters for the detector.
    physical_ranges : {"common"} or mapping or None, optional
        ``"common"`` (default) checks curves whose mnemonic is recognised
        *and* whose unit matches against generous built-in bounds
        (:data:`~geomatrix.well.qc.COMMON_PHYSICAL_RANGES`). A mapping
        ``{curve: (lower, upper)}`` applies your own bounds regardless of unit.
        ``None`` disables range checks.
    missing_warn_pct : float, optional
        Warn when a curve is at least this percent missing (default 25).
    outlier_warn_pct : float, optional
        Warn when at least this percent of a curve's valid samples are flagged
        (default 1).
    gap_factor, rtol : float, optional
        Sampling analysis settings (see
        :func:`~geomatrix.well.depth.inspect_sampling`).
    max_listed : int, optional
        Cap on the number of listed gaps and duplicate depths.

    Returns
    -------
    WellQCReport
        The report; ``report.passed`` is ``True`` when there are no errors.

    Raises
    ------
    ValueError
        If the outlier method or parameters are invalid.

    Notes
    -----
    Screening thresholds and the built-in ranges are conventions for triage, not
    standards. The report states what was *detected*; it cannot prove data are
    correct.

    Examples
    --------
    >>> from geomatrix.well import CurveInfo
    >>> w = Well("W", [1.0, 2.0, 3.0, 4.0], {"GR": [50.0, float("nan"), 55.0, 60.0]},
    ...          curve_info={"GR": CurveInfo("GR", "GAPI")})
    >>> r = qc_report(w)
    >>> r.passed, round(float(r.curves.loc["GR", "pct_missing"]), 1)
    (True, 25.0)
    """
    sampling = well.sampling_info(rtol=rtol, gap_factor=gap_factor)
    depth_arr = well.depth
    n = well.n_samples
    nan = float("nan")

    # ------------------------------------------------------------ depth axis
    depth_info = {
        "top": well.top,
        "base": well.base,
        "thickness": well.base - well.top if n else nan,
        "is_sorted": well.is_sorted,
        "is_strictly_increasing": bool(n < 2 or np.all(np.diff(depth_arr) > 0)),
    }
    gaps: list[dict[str, float]] = []
    uniq = np.unique(depth_arr)
    if uniq.size > 1 and np.isfinite(sampling.step):
        steps = np.diff(uniq)
        bad = np.flatnonzero(steps > gap_factor * sampling.step)
        for k in bad[np.argsort(steps[bad])[::-1]][:max_listed]:
            gaps.append(
                {
                    "top": float(uniq[k]),
                    "base": float(uniq[k + 1]),
                    "thickness": float(steps[k]),
                }
            )
    sampling_info: dict[str, Any] = {**sampling.to_dict(), "gaps": gaps}
    dup_values = well.find_duplicate_depths()
    duplicates = {
        "n_duplicate_samples": sampling.n_duplicates,
        "n_duplicate_depths": int(dup_values.size),
        "depth_values": dup_values[:max_listed].tolist(),
    }

    # --------------------------------------------------------- missing data
    missing = missing_report(well)

    # -------------------------------------------------------------- outliers
    params = dict(outlier_params or {})
    flags: dict[str, Any] = {}
    if well.curves and n:
        result = detect_outliers(well, outlier_method, **params)
        flags = dict(result.flags)

    # ----------------------------------------------------------- per curve
    rows: dict[str, dict[str, Any]] = {}
    unit_rows: dict[str, dict[str, Any]] = {}
    issues: list[QCIssue] = []

    def add(sev: Severity, code: str, msg: str, curve: str | None = None) -> None:
        issues.append(QCIssue(sev, code, msg, curve))

    for name in well.curves:
        values = well.get_curve(name).to_numpy()
        info = well.get_curve_info(name)
        finite = np.isfinite(values)
        n_valid = int(finite.sum())
        n_nan = int(np.isnan(values).sum())
        n_inf = int(np.isinf(values).sum())
        n_null = int((values == well.null_value).sum())
        rng = _apply_range(name, info.unit, physical_ranges)
        n_oor = 0
        if rng is not None:
            lo, hi = rng
            v = values[finite]
            n_oor = int(
                ((v < lo) if lo is not None else np.zeros(v.size, bool)).sum()
            ) + int(((v > hi) if hi is not None else np.zeros(v.size, bool)).sum())
        n_out = int(flags[name].sum()) if name in flags else 0
        pct_missing = 100.0 * (n - n_valid) / n if n else nan
        valid_depth = depth_arr[finite]
        rows[name] = {
            "unit": info.unit,
            "n_valid": n_valid,
            "n_missing": n - n_valid,
            "pct_missing": pct_missing,
            "n_nan": n_nan,
            "n_inf": n_inf,
            "n_null_value": n_null,
            "n_out_of_range": n_oor,
            "range_lower": nan if rng is None or rng[0] is None else float(rng[0]),
            "range_upper": nan if rng is None or rng[1] is None else float(rng[1]),
            "n_outliers": n_out,
            "pct_outliers": 100.0 * n_out / n_valid if n_valid else nan,
            "first_valid_depth": float(valid_depth.min()) if n_valid else nan,
            "last_valid_depth": float(valid_depth.max()) if n_valid else nan,
        }

        family = curve_family(name)
        expected_unit = COMMON_PHYSICAL_RANGES[family].unit if family else ""
        canon = canonical_unit(info.unit)
        if not canon:
            status = "missing_unit"
        elif family and canon != expected_unit:
            status = "unexpected_unit"
        elif family:
            status = "ok"
        else:
            status = "unchecked"
        unit_rows[name] = {
            "unit": info.unit,
            "canonical_unit": canon,
            "family": family or "",
            "expected_unit": expected_unit,
            "status": status,
        }

        if n_valid == 0 and n:
            add("warning", "empty_curve", "The curve has no valid samples.", name)
        elif pct_missing >= missing_warn_pct:
            add(
                "warning",
                "high_missing",
                f"{pct_missing:.1f}% of samples are missing.",
                name,
            )
        if n_inf:
            add("error", "infinite_values", f"{n_inf} infinite value(s).", name)
        if n_null:
            add(
                "error",
                "null_value_leaked",
                f"{n_null} sample(s) equal the null value {well.null_value:g} and were "
                "not converted to NaN.",
                name,
            )
        if n_oor:
            add(
                "warning",
                "out_of_range",
                f"{n_oor} sample(s) outside the plausible range {rng}.",
                name,
            )
        if n_valid and 100.0 * n_out / n_valid >= outlier_warn_pct:
            add(
                "warning",
                "outliers_flagged",
                f"{n_out} sample(s) ({100.0 * n_out / n_valid:.1f}% of valid) "
                f"flagged by {outlier_method}; inspect before removing.",
                name,
            )
        if status == "missing_unit":
            add("info", "missing_unit", "The curve has no unit.", name)
        elif status == "unexpected_unit":
            add(
                "warning",
                "unexpected_unit",
                f"Unit {info.unit!r} is unusual for a {family} curve (expected "
                f"{expected_unit}); range checks were skipped.",
                name,
            )

    curves_table: pd.DataFrame = pd.DataFrame.from_dict(rows, orient="index")
    curves_table.index.name = "curve"
    units_table: pd.DataFrame = pd.DataFrame.from_dict(unit_rows, orient="index")
    units_table.index.name = "curve"

    # ---------------------------------------------------------- availability
    expected = (
        list(dict.fromkeys(expected_curves)) if expected_curves is not None else []
    )
    absent = well.missing_curves(expected)
    empty = [c for c in expected if c in well.empty_curves()]
    availability = {
        "expected": expected,
        "present": [c for c in expected if c in well],
        "missing": absent,
        "empty": empty,
    }
    for c in absent:
        add("error", "missing_expected_curve", "Expected curve is absent.", c)
    for c in empty:
        if not any(i.code == "empty_curve" and i.curve == c for i in issues):
            add("warning", "empty_curve", "The curve has no valid samples.", c)

    # ------------------------------------------------------ depth / sampling
    if n == 0:
        add("error", "no_data", "The well has no depth samples.")
    else:
        if not depth_info["is_sorted"]:
            add("warning", "unsorted_depth", "Depth is not sorted ascending.")
        if sampling.n_duplicates:
            add(
                "warning",
                "duplicate_depths",
                f"{sampling.n_duplicates} sample(s) repeat an earlier depth "
                f"({duplicates['n_duplicate_depths']} distinct depth value(s)).",
            )
        if n > 1 and not sampling.is_regular:
            add(
                "info",
                "irregular_sampling",
                f"Sampling is irregular (step {sampling.step_min:g}-"
                f"{sampling.step_max:g}, median {sampling.step:g}).",
            )
        if sampling.n_gaps:
            worst = gaps[0]["thickness"] if gaps else nan
            add(
                "warning",
                "depth_gaps",
                f"{sampling.n_gaps} sampling gap(s) larger than {gap_factor:g}x "
                f"the median step (largest {worst:g}).",
            )
    if normalize_depth_unit(well.depth_unit) is None:
        add(
            "warning",
            "unrecognised_depth_unit",
            f"Depth unit {well.depth_unit!r} is not recognised (expected m or ft).",
        )

    outliers = {
        "method": outlier_method,
        "params": params,
        "counts": {c: int(f.sum()) for c, f in flags.items()},
    }
    settings = {
        "missing_warn_pct": missing_warn_pct,
        "outlier_warn_pct": outlier_warn_pct,
        "gap_factor": gap_factor,
        "rtol": rtol,
        "max_listed": max_listed,
        "physical_ranges": (
            physical_ranges
            if physical_ranges is None or isinstance(physical_ranges, str)
            else {k: list(v) for k, v in physical_ranges.items()}
        ),
    }
    well_info = {
        "name": well.name,
        "n_samples": n,
        "n_curves": len(well.curves),
        "depth_unit": well.depth_unit,
        "las_version": well.las_version,
        "source": well.source,
    }
    return WellQCReport(
        well=well_info,
        depth=depth_info,
        sampling=sampling_info,
        duplicates=duplicates,
        curves=curves_table,
        missing=missing,
        availability=availability,
        units=units_table,
        outliers=outliers,
        issues=tuple(issues),
        settings=settings,
    )

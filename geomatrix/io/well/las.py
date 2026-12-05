"""LAS (Log ASCII Standard) reading, validation and writing.

`lasio <https://lasio.readthedocs.io>`_ is the parser/serialiser; GeoMatrix adds
the conversion to the standard :class:`~geomatrix.well.Well` model, explicit
handling of null values, validation, and safe-by-default writing.

Supported versions
------------------
LAS 1.2 and 2.0 are read and written. LAS 3.0 files are read on a best-effort
basis (only the first ``~Well``/``~Curve``/``~ASCII`` blocks as interpreted by
lasio) and a warning is issued. Files indexed by *time* rather than depth are
rejected.

Text input
----------
A ``str`` or path-like argument is always a **file path**. To parse LAS text
already in memory, wrap it in :class:`io.StringIO`.
"""

from __future__ import annotations

import io
import re
import warnings
from collections.abc import Iterable
from dataclasses import dataclass
from os import PathLike
from pathlib import Path
from typing import Any, Literal, TextIO, cast

import numpy as np

from geomatrix.exceptions import LASError
from geomatrix.io.base import WellFormat
from geomatrix.utils.optional import import_optional
from geomatrix.well.depth import inspect_sampling
from geomatrix.well.models import CurveInfo, HeaderItem, Well
from geomatrix.well.units import is_time_unit, normalize_unit

LASSource = str | PathLike[str] | TextIO
NullPolicy = Literal["none", "strict", "common", "aggressive", "all"]

SUPPORTED_LAS_VERSIONS = ("1.2", "2.0")

# Well-section items stored outside ``Well.header``.
_NON_HEADER_WELL_ITEMS = frozenset({"STRT", "STOP", "STEP", "NULL", "WELL"})

_VERS_RE = re.compile(r"^[ \t]*VERS[ \t]*\.[^\s:]*[ \t]+([^\s:]+)", re.I | re.M)
_WRAP_RE = re.compile(r"^[ \t]*WRAP[ \t]*\.[^\s:]*[ \t]+([^\s:]+)", re.I | re.M)
_SECTION_RE = re.compile(r"^\s*~\s*([A-Za-z])")


# --------------------------------------------------------------------- helpers
def _decode(raw: bytes) -> str:
    """Decode bytes as UTF-8, falling back to Windows-1252 (common in LAS)."""
    try:
        return raw.decode("utf-8-sig")
    except UnicodeDecodeError:
        return raw.decode("cp1252", errors="replace")


def _load_text(source: LASSource) -> tuple[str, str | None]:
    """Return ``(text, path)`` for a path or text stream."""
    if hasattr(source, "read"):
        content = source.read()
        text = _decode(content) if isinstance(content, bytes) else str(content)
        return text, None
    path = Path(source)
    if not path.is_file():
        msg = f"LAS file not found: {path}"
        raise FileNotFoundError(msg)
    return _decode(path.read_bytes()), str(path)


def _normalise_version(raw: str) -> str:
    try:
        return f"{float(raw):.1f}"
    except ValueError:
        return raw


def _version_from_text(text: str) -> str | None:
    m = _VERS_RE.search(text)
    return _normalise_version(m.group(1)) if m else None


def _split_sections(text: str) -> dict[str, list[str]]:
    """Group lines by the first letter of their ``~`` section (first one wins)."""
    sections: dict[str, list[str]] = {}
    current: list[str] | None = None
    for line in text.splitlines():
        m = _SECTION_RE.match(line)
        if m:
            key = m.group(1).upper()
            if key in sections:
                current = None
            else:
                current = sections.setdefault(key, [])
            continue
        if current is not None:
            current.append(line)
    return sections


def _py(value: Any) -> Any:
    """Convert NumPy scalars to Python scalars."""
    return value.item() if isinstance(value, np.generic) else value


def _header_items(
    section: Iterable[Any], skip: frozenset[str]
) -> dict[str, HeaderItem]:
    items: dict[str, HeaderItem] = {}
    for it in section:
        mnemonic = str(it.mnemonic)
        if mnemonic in skip or not mnemonic:
            continue
        items[mnemonic] = HeaderItem(
            mnemonic=mnemonic,
            value=_py(it.value),
            unit=normalize_unit(it.unit),
            description=str(it.descr or "").strip(),
        )
    return items


# -------------------------------------------------------------------- version
def detect_las_version(source: LASSource) -> str | None:
    r"""Detect the LAS version declared in a file's ``~Version`` section.

    Parameters
    ----------
    source : str, path-like or text stream
        LAS file path or an open text stream.

    Returns
    -------
    str or None
        Version such as ``"1.2"``, ``"2.0"`` or ``"3.0"``; ``None`` if no
        ``VERS`` entry exists.

    Raises
    ------
    FileNotFoundError
        If a path is given and does not exist.

    Examples
    --------
    >>> import io
    >>> detect_las_version(io.StringIO("~V\nVERS. 2.0 : CWLS\n"))
    '2.0'
    """
    text, _ = _load_text(source)
    return _version_from_text(text)


# ----------------------------------------------------------------------- read
def read_las(
    source: LASSource,
    *,
    name: str | None = None,
    null_policy: NullPolicy = "strict",
    required_curves: Iterable[str] | None = None,
    on_missing: Literal["warn", "raise", "ignore"] = "warn",
) -> Well:
    """Read a LAS file into a :class:`~geomatrix.well.Well`.

    Null values are converted to ``NaN`` (and restored by :func:`write_las`).
    Header and parameter sections, curve units/descriptions and the LAS version
    are preserved on the returned well.

    Parameters
    ----------
    source : str, path-like or text stream
        Path to a LAS file, or an open text stream (e.g. :class:`io.StringIO`).
    name : str, optional
        Well name. Default: the LAS ``WELL`` entry, else the file stem, else
        ``"UNNAMED"``.
    null_policy : {"none", "strict", "common", "aggressive", "all"}, optional
        How lasio recognises null values. ``"strict"`` (default) replaces only
        the value declared as ``NULL`` in the header (plus values lasio
        considers unambiguous); see the lasio documentation for the others.
        ``"none"`` keeps all numbers as they are.
    required_curves : iterable of str, optional
        Curves the caller expects; see *on_missing*. Curves that exist but
        contain no valid data are reported as missing too.
    on_missing : {"warn", "raise", "ignore"}, optional
        Action when a required curve is absent or entirely null.

    Returns
    -------
    Well
        The loaded well.

    Raises
    ------
    FileNotFoundError
        If a path is given and does not exist.
    LASError
        If the content cannot be parsed, has no curves, is indexed by time, or a
        required curve is missing with ``on_missing="raise"``.
    InvalidDepthError
        If the depth column contains null/NaN values.
    OptionalDependencyError
        If ``lasio`` is not installed (``pip install "geomatrix[well]"``).

    Warns
    -----
    UserWarning
        For LAS versions other than 1.2/2.0 (or a missing version), and for
        missing required curves when ``on_missing="warn"``.

    Notes
    -----
    * Only measured-depth (MD) indexed logs are supported.
    * Duplicate mnemonics are renamed by lasio (``GR:1``, ``GR:2``); GeoMatrix
      keeps those names.
    * The depth is *not* sorted or de-duplicated; use
      :meth:`Well.sort_by_depth` / :meth:`Well.resolve_duplicate_depths`.

    Examples
    --------
    >>> import io
    >>> text = '''~V
    ... VERS. 2.0 : CWLS
    ... WRAP. NO : one line per depth
    ... ~W
    ... NULL. -999.25 : null
    ... WELL. DEMO-1 : well
    ... ~C
    ... DEPT.M : depth
    ... GR.GAPI : gamma ray
    ... ~A
    ... 100.0 55.0
    ... 100.5 -999.25
    ... '''
    >>> w = read_las(io.StringIO(text))
    >>> w.name, w.curves, w.get_curve("GR").isna().tolist()
    ('DEMO-1', ['GR'], [False, True])
    """
    if on_missing not in ("warn", "raise", "ignore"):
        msg = "on_missing must be 'warn', 'raise' or 'ignore'."
        raise ValueError(msg)
    lasio = import_optional("lasio", "well")
    text, path = _load_text(source)

    version = _version_from_text(text)
    try:
        las = lasio.read(io.StringIO(text), null_policy=null_policy)
    except Exception as exc:
        where = f" ({path})" if path else ""
        msg = f"Could not parse LAS data{where}: {exc}"
        raise LASError(msg) from exc

    # Warn only once the content is known to be parseable LAS.
    if version not in SUPPORTED_LAS_VERSIONS:
        shown = version if version else "undeclared"
        warnings.warn(
            f"LAS version {shown} is not fully supported (supported: "
            f"{', '.join(SUPPORTED_LAS_VERSIONS)}); the file is read on a "
            "best-effort basis.",
            UserWarning,
            stacklevel=2,
        )

    curves = list(las.curves)
    if not curves:
        msg = "The LAS file defines no curves in its ~Curve section."
        raise LASError(msg)

    depth_item = curves[0]
    depth_name = str(depth_item.mnemonic)
    try:
        strt_unit = las.well["STRT"].unit
    except (KeyError, AttributeError):
        strt_unit = ""
    depth_unit = normalize_unit(depth_item.unit) or normalize_unit(strt_unit)
    if is_time_unit(depth_unit) or depth_name.upper().startswith("TIME"):
        msg = (
            f"The log is indexed by time ({depth_name!r} [{depth_unit}]); only "
            "depth-indexed logs are supported."
        )
        raise LASError(msg)

    depth = np.asarray(depth_item.data, dtype=np.float64)
    arrays: dict[str, Any] = {}
    info: dict[str, CurveInfo] = {}
    for c in curves[1:]:
        data = np.asarray(c.data, dtype=np.float64)
        if data.size != depth.size:
            msg = (
                f"Curve {c.mnemonic!r} has {data.size} values but the depth "
                f"column has {depth.size}; the ~ASCII section is inconsistent "
                "with the ~Curve section."
            )
            raise LASError(msg)
        arrays[str(c.mnemonic)] = data
        info[str(c.mnemonic)] = CurveInfo(
            mnemonic=str(c.mnemonic),
            unit=normalize_unit(c.unit),
            description=str(c.descr or "").strip(),
            api_code=str(_py(c.value) or "").strip(),
        )

    try:
        null_value = float(las.well["NULL"].value)
    except (KeyError, AttributeError, TypeError, ValueError):
        null_value = -999.25

    if name is None:
        try:
            name = str(las.well["WELL"].value).strip()
        except (KeyError, AttributeError):
            name = ""
        if not name:
            name = Path(path).stem if path else "UNNAMED"

    well = Well(
        name=name,
        depth=depth,
        curves=arrays,
        depth_name=depth_name,
        depth_unit=depth_unit,
        curve_info=info,
        header=_header_items(las.well, _NON_HEADER_WELL_ITEMS),
        parameters=_header_items(las.params, frozenset()),
        other=str(las.other or ""),
        las_version=version,
        null_value=null_value,
        source=path,
    )

    if required_curves is not None and on_missing != "ignore":
        absent = well.missing_curves(required_curves)
        empty = [c for c in well.empty_curves() if c in set(required_curves)]
        problems = absent + [c for c in empty if c not in absent]
        if problems:
            msg = (
                f"Required curve(s) missing or entirely null in well "
                f"{well.name!r}: {problems}."
            )
            if on_missing == "raise":
                raise LASError(msg)
            warnings.warn(msg, UserWarning, stacklevel=2)
    return well


# ---------------------------------------------------------------------- write
def write_las(
    well: Well,
    destination: str | PathLike[str] | TextIO,
    *,
    version: Literal["1.2", "2.0"] = "2.0",
    null_value: float | None = None,
    overwrite: bool = False,
    float_format: str = "%.10g",
) -> Path | None:
    """Write a well to LAS 1.2 or 2.0.

    ``NaN`` samples are written as the null value. The file is assembled in
    memory first, so a failure never leaves a partially written file, and an
    existing file is never replaced unless ``overwrite=True``.

    Parameters
    ----------
    well : Well
        Well to export.
    destination : path-like or text stream
        Output path or open text stream.
    version : {"1.2", "2.0"}, optional
        LAS version to write.
    null_value : float, optional
        Null value (default: ``well.null_value``, normally ``-999.25``).
    overwrite : bool, optional
        Replace an existing file.
    float_format : str, optional
        ``printf`` format for numbers. The default ``"%.10g"`` keeps 10
        significant digits, so values round-trip to about ``1e-10`` relative
        precision (not bit-exactly).

    Returns
    -------
    pathlib.Path or None
        The written path, or ``None`` when a stream was given.

    Raises
    ------
    FileExistsError
        If the file exists and ``overwrite`` is ``False``.
    LASError
        If the well is empty, contains infinite values, or any data value equals
        the null value (the file would be ambiguous), or *version* is invalid.
    OptionalDependencyError
        If ``lasio`` is not installed.

    Notes
    -----
    ``STEP`` is written as the estimated sampling interval for regularly
    sampled wells and ``0`` for irregular ones (per the LAS standard).
    The blank well-section fields that LAS 2.0 makes mandatory (``FLD``,
    ``LOC``, ``UWI``, ...) are added by lasio when missing, so a re-read well
    may carry extra *empty* header items; existing items are never altered.
    Units containing spaces and some special characters cannot be represented
    in LAS and may be mangled by lasio.
    """
    if version not in SUPPORTED_LAS_VERSIONS:
        msg = (
            f"Unsupported LAS version {version!r}; use one of {SUPPORTED_LAS_VERSIONS}."
        )
        raise LASError(msg)
    lasio = import_optional("lasio", "well")
    if well.n_samples == 0:
        msg = "Cannot write an empty well (no depth samples)."
        raise LASError(msg)

    nv = well.null_value if null_value is None else float(null_value)
    for cname in [well.depth_name, *well.curves]:
        values = (
            well.depth if cname == well.depth_name else well.get_curve(cname).to_numpy()
        )
        if np.isinf(values).any():
            msg = (
                f"Curve {cname!r} contains infinite values, which LAS cannot "
                "represent; replace or remove them explicitly."
            )
            raise LASError(msg)
        if (values == nv).any():
            msg = (
                f"Curve {cname!r} contains the null value {nv}; choose a "
                "different null_value so valid data are not read back as missing."
            )
            raise LASError(msg)

    path: Path | None = None
    if not hasattr(destination, "write"):
        path = Path(destination)
        if path.exists() and not overwrite:
            msg = f"{path} already exists; pass overwrite=True to replace it."
            raise FileExistsError(msg)

    las = lasio.LASFile()
    las.well["NULL"].value = nv
    las.well["WELL"].value = well.name
    wanted_keys = set(las.well.keys())
    for item in well.header.values():
        new = lasio.HeaderItem(item.mnemonic, item.unit, item.value, item.description)
        if item.mnemonic in wanted_keys:
            las.well[item.mnemonic] = new
        else:
            las.well.append(new)
    for item in well.parameters.values():
        las.params.append(
            lasio.HeaderItem(item.mnemonic, item.unit, item.value, item.description)
        )
    las.other = well.other

    las.append_curve(
        well.depth_name, well.depth.copy(), unit=well.depth_unit, descr="DEPTH"
    )
    for cname in well.curves:
        ci = well.get_curve_info(cname)
        las.append_curve(
            cname,
            well.get_curve(cname).to_numpy(),
            unit=ci.unit,
            descr=ci.description,
            value=ci.api_code,
        )

    samp = inspect_sampling(well.depth)
    step = 0.0
    if samp.is_regular:
        step = samp.step * (-1.0 if well.depth[-1] < well.depth[0] else 1.0)

    buffer = io.StringIO()
    las.write(
        buffer,
        version=float(version),
        STRT=float(well.depth[0]),
        STOP=float(well.depth[-1]),
        STEP=step,
        fmt=float_format,
    )
    text = buffer.getvalue()

    if path is None:
        cast(TextIO, destination).write(text)
        return None
    path.write_text(text, encoding="utf-8")
    return path


# ------------------------------------------------------------------ validation
@dataclass(frozen=True)
class LASIssue:
    """One finding of :func:`validate_las`.

    Attributes
    ----------
    severity : {"error", "warning", "info"}
        ``error`` means the file is unusable or violates the standard in a way
        that can corrupt data; ``warning`` flags suspicious but readable
        content.
    code : str
        Stable machine-readable identifier, e.g. ``"missing_section"``.
    message : str
        Human-readable explanation.
    """

    severity: Literal["error", "warning", "info"]
    code: str
    message: str


@dataclass(frozen=True)
class LASValidationReport:
    """Result of :func:`validate_las`.

    Attributes
    ----------
    source : str or None
        File path, if validated from a path.
    las_version : str or None
        Declared LAS version.
    issues : tuple of LASIssue
        All findings.
    """

    source: str | None
    las_version: str | None
    issues: tuple[LASIssue, ...]

    @property
    def errors(self) -> list[LASIssue]:
        """Issues with severity ``error``."""
        return [i for i in self.issues if i.severity == "error"]

    @property
    def warnings(self) -> list[LASIssue]:
        """Issues with severity ``warning``."""
        return [i for i in self.issues if i.severity == "warning"]

    @property
    def is_valid(self) -> bool:
        """``True`` if there are no errors (warnings are allowed)."""
        return not self.errors

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serialisable dictionary."""
        return {
            "source": self.source,
            "las_version": self.las_version,
            "is_valid": self.is_valid,
            "issues": [
                {"severity": i.severity, "code": i.code, "message": i.message}
                for i in self.issues
            ],
        }

    def __str__(self) -> str:
        """Format the report as text."""
        head = f"LAS validation of {self.source or '<stream>'}: " + (
            "VALID" if self.is_valid else "INVALID"
        )
        lines = [head] + [
            f"  [{i.severity}] {i.code}: {i.message}" for i in self.issues
        ]
        return "\n".join(lines)


def _first_data_tokens(lines: list[str]) -> int | None:
    for line in lines:
        s = line.strip()
        if s and not s.startswith("#"):
            return len([t for t in re.split(r"[,\s]+", s) if t])
    return None


def validate_las(source: LASSource) -> LASValidationReport:
    """Check a LAS file for structural and consistency problems.

    The file is not loaded into a :class:`Well`; problems are *reported*, not
    raised, so a whole directory can be screened.

    Checks include: required sections (``~V``, ``~W``, ``~C``, ``~A``), declared
    version, parseability, null-value declaration, time-indexed logs, null or
    non-monotonic depth, repeated depths, irregular sampling, consistency of
    ``STRT``/``STOP``/``STEP`` with the data, number of data columns versus
    curves, duplicate or unit-less curves, and curves without valid data.

    Parameters
    ----------
    source : str, path-like or text stream
        LAS file path or open text stream.

    Returns
    -------
    LASValidationReport
        Findings; use ``report.is_valid`` and ``report.to_dict()``.

    Raises
    ------
    FileNotFoundError
        If a path is given and does not exist.
    OptionalDependencyError
        If ``lasio`` is not installed.

    Examples
    --------
    >>> import io
    >>> r = validate_las(io.StringIO("not a las file"))
    >>> r.is_valid
    False
    """
    lasio = import_optional("lasio", "well")
    text, path = _load_text(source)
    issues: list[LASIssue] = []

    def add(sev: Literal["error", "warning", "info"], code: str, msg: str) -> None:
        issues.append(LASIssue(sev, code, msg))

    version = _version_from_text(text)
    sections = _split_sections(text)

    required = (
        ("V", "~Version"),
        ("W", "~Well"),
        ("C", "~Curve"),
        ("A", "~ASCII data"),
    )
    for letter, label in required:
        if letter not in sections:
            add("error", "missing_section", f"Required section {label} is missing.")

    if version is None:
        add("warning", "no_version", "No VERS entry found in the ~Version section.")
    elif version not in SUPPORTED_LAS_VERSIONS:
        add(
            "warning",
            "unsupported_version",
            f"LAS version {version} is not fully supported by GeoMatrix.",
        )

    wrap_m = _WRAP_RE.search(text)
    wrapped = bool(wrap_m and wrap_m.group(1).upper().startswith("Y"))

    if "C" in sections:
        names = [
            ln.split(".", 1)[0].strip()
            for ln in sections["C"]
            if ln.strip() and not ln.strip().startswith("#") and "." in ln
        ]
        dups = sorted({n for n in names if names.count(n) > 1})
        if dups:
            add("warning", "duplicate_mnemonics", f"Duplicate curve mnemonics: {dups}.")
        if "A" in sections and not wrapped:
            ncols = _first_data_tokens(sections["A"])
            if ncols is not None and ncols != len(names):
                add(
                    "error",
                    "column_count_mismatch",
                    f"The first data row has {ncols} columns but {len(names)} "
                    "curves are declared.",
                )

    if any(i.severity == "error" for i in issues):
        return LASValidationReport(path, version, tuple(issues))

    try:
        las = lasio.read(io.StringIO(text), null_policy="strict")
    except Exception as exc:
        add("error", "parse_error", f"lasio could not parse the file: {exc}")
        return LASValidationReport(path, version, tuple(issues))

    try:
        float(las.well["NULL"].value)
    except (KeyError, AttributeError, TypeError, ValueError):
        add("warning", "no_null_value", "No numeric NULL value declared in ~Well.")

    curves = list(las.curves)
    if not curves:
        add("error", "no_curves", "No curves defined.")
        return LASValidationReport(path, version, tuple(issues))

    depth_item = curves[0]
    depth_unit = normalize_unit(depth_item.unit)
    if is_time_unit(depth_unit) or str(depth_item.mnemonic).upper().startswith("TIME"):
        add("error", "time_indexed", "The log is indexed by time, not depth.")
    elif not depth_unit:
        add("info", "no_depth_unit", "The depth curve has no unit.")

    depth = np.asarray(depth_item.data, dtype=np.float64)
    if depth.size == 0:
        add("warning", "no_data", "The ~ASCII section contains no data rows.")
    else:
        n_bad = int((~np.isfinite(depth)).sum())
        if n_bad:
            add(
                "error",
                "invalid_depth",
                f"{n_bad} depth value(s) are null or non-finite.",
            )
        else:
            s = inspect_sampling(depth)
            if not (s.is_monotonic_increasing or s.is_monotonic_decreasing):
                add("warning", "unsorted_depth", "Depth is not monotonic.")
            if s.n_duplicates:
                add(
                    "warning",
                    "duplicate_depths",
                    f"{s.n_duplicates} repeated depth value(s).",
                )
            if not s.is_regular and s.n_samples > 1:
                add(
                    "info",
                    "irregular_sampling",
                    f"Depth sampling is irregular (step range {s.step_min:g}"
                    f"-{s.step_max:g}, {s.n_gaps} gap(s)).",
                )
            _check_header_consistency(las, depth, s, add)

    for c in curves[1:]:
        data = np.asarray(c.data, dtype=np.float64)
        if data.size and not np.isfinite(data).any():
            add("warning", "empty_curve", f"Curve {c.mnemonic!r} has no valid data.")
        if not normalize_unit(c.unit):
            add("info", "no_unit", f"Curve {c.mnemonic!r} has no unit.")

    return LASValidationReport(path, version, tuple(issues))


def _check_header_consistency(las: Any, depth: Any, samp: Any, add: Any) -> None:
    """Compare ``STRT``/``STOP``/``STEP`` header values with the data."""

    def hv(key: str) -> float | None:
        try:
            return float(las.well[key].value)
        except (KeyError, AttributeError, TypeError, ValueError):
            return None

    for key, actual in (("STRT", depth[0]), ("STOP", depth[-1])):
        declared = hv(key)
        if declared is None:
            add("warning", f"no_{key.lower()}", f"{key} is missing or not numeric.")
        elif abs(declared - actual) > 1e-6 * max(1.0, abs(actual)):
            where = "starts" if key == "STRT" else "ends"
            add(
                "warning",
                f"{key.lower()}_mismatch",
                f"{key} declares {declared:g} but the data {where} at {actual:g}.",
            )

    step = hv("STEP")
    if step and samp.is_regular and not np.isnan(samp.step):
        if abs(abs(step) - samp.step) > 0.01 * samp.step:
            add(
                "warning",
                "step_mismatch",
                f"STEP declares {step:g} but the data are sampled every {samp.step:g}.",
            )
    elif step and not samp.is_regular:
        add(
            "warning",
            "step_mismatch",
            f"STEP declares {step:g} but sampling is irregular.",
        )


# ---------------------------------------------------------------------- format
class LASFormat(WellFormat):
    """:class:`~geomatrix.io.base.WellFormat` implementation for LAS files."""

    name = "las"
    extensions = (".las",)

    def read(self, source: LASSource, **options: Any) -> Well:
        """Read a LAS file; see :func:`read_las` for the options."""
        return read_las(source, **options)

    def write(
        self, well: Well, destination: str | PathLike[str] | TextIO, **options: Any
    ) -> Path | None:
        """Write a LAS file; see :func:`write_las` for the options."""
        return write_las(well, destination, **options)

"""Shared helpers for the visualisation module (backend access, styling, limits).

Matplotlib is imported lazily, so importing :mod:`geomatrix.well.visualization`
(or :mod:`geomatrix`) works without the optional ``visualization`` extra; only
*drawing* needs it.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from types import ModuleType
from typing import Any, Literal

import numpy as np
from numpy.typing import NDArray

from geomatrix.utils.optional import import_optional
from geomatrix.well.qc.ranges import curve_family

Scale = Literal["linear", "log", "auto"]
Limits = tuple[float, float]

#: Colour-blind-safe palette (Okabe & Ito, 2008), used when no colour is given.
DEFAULT_COLORS: tuple[str, ...] = (
    "#0072B2",
    "#D55E00",
    "#009E73",
    "#CC79A7",
    "#E69F00",
    "#56B4E9",
    "#000000",
    "#F0E442",
)

#: Default colours for discrete lithology / facies tracks.
DEFAULT_FACIES_COLORS: tuple[str, ...] = (
    "#7D8C75",  # shale / mudstone
    "#F4D03F",  # sandstone
    "#5DADE2",  # limestone
    "#AF7AC5",  # dolomite
    "#34495E",  # coal / tight
    "#EB984E",  # siltstone
    "#48C9B0",  # marl / chalk
    "#EC7063",  # evaporite / anhydrite
)

#: Curve families whose ``scale="auto"`` defaults to logarithmic when strictly positive.
RESISTIVITY_FAMILIES: frozenset[str] = frozenset({"RT", "RMED", "RXO"})


@dataclass(frozen=True)
class CurveStyle:
    """Conventional default look of a curve family."""

    color: str
    linestyle: str = "-"


#: Conventional styling of common curve families (override with ``color=``).
FAMILY_STYLES: dict[str, CurveStyle] = {
    "GR": CurveStyle("#2CA02C"),
    "SP": CurveStyle("#0072B2"),
    "RHOB": CurveStyle("#D62728"),
    "DRHO": CurveStyle("#7F7F7F", ":"),
    "NPHI": CurveStyle("#1F77B4", "--"),
    "DT": CurveStyle("#9467BD"),
    "DTS": CurveStyle("#CC79A7", "--"),
    "CALI": CurveStyle("#000000"),
    "BS": CurveStyle("#666666", "--"),
    "RT": CurveStyle("#000000"),
    "RMED": CurveStyle("#E69F00", "--"),
    "RXO": CurveStyle("#D55E00", ":"),
    "PEF": CurveStyle("#8C564B"),
}

#: Matplotlib rc settings applied (temporarily) to every GeoMatrix figure.
PUBLICATION_RC: dict[str, Any] = {
    "font.size": 9,
    "axes.labelsize": 9,
    "axes.titlesize": 10,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "legend.fontsize": 8,
    "axes.linewidth": 0.8,
    "xtick.direction": "in",
    "ytick.direction": "in",
    "xtick.top": False,
    "grid.linewidth": 0.5,
    "grid.alpha": 0.35,
    "savefig.dpi": 300,
    "pdf.fonttype": 42,  # editable text in PDF
    "ps.fonttype": 42,
}

#: Named visual themes for GeoMatrix figures.
THEMES: dict[str, dict[str, Any]] = {
    "publication": dict(PUBLICATION_RC),
    "presentation": {
        **PUBLICATION_RC,
        "font.size": 11,
        "axes.labelsize": 11,
        "axes.titlesize": 12,
        "xtick.labelsize": 9.5,
        "ytick.labelsize": 9.5,
        "legend.fontsize": 9.5,
        "axes.linewidth": 1.0,
    },
    "dark": {
        **PUBLICATION_RC,
        "figure.facecolor": "#11161D",
        "axes.facecolor": "#161C26",
        "savefig.facecolor": "#11161D",
        "text.color": "#E8EEF5",
        "axes.labelcolor": "#E8EEF5",
        "axes.edgecolor": "#4B586B",
        "xtick.color": "#C9D4E2",
        "ytick.color": "#C9D4E2",
        "grid.color": "#2E3A4D",
        "grid.alpha": 0.55,
    },
    "high_contrast": {
        **PUBLICATION_RC,
        "axes.linewidth": 1.2,
        "grid.color": "#4A4A4A",
        "grid.alpha": 0.45,
        "font.weight": "bold",
    },
}

HEADER_BASE_IN = 0.55  # inches reserved above the tracks for the first header
HEADER_STEP_IN = 0.46  # extra inches per additional curve stacked in a track


def resolve_theme(theme: str | None) -> dict[str, Any]:
    """Return the rc dictionary for *theme* (default ``"publication"``).

    Raises
    ------
    ValueError
        If *theme* is not in :data:`THEMES`.
    """
    key = "publication" if theme is None else theme
    if key not in THEMES:
        msg = f"Unknown theme {key!r}. Choose from {sorted(THEMES)}."
        raise ValueError(msg)
    return dict(THEMES[key])


def pyplot() -> ModuleType:
    """Return :mod:`matplotlib.pyplot`, with an install hint if it is missing."""
    return import_optional("matplotlib.pyplot", "visualization")


def rc_context(
    rc: Mapping[str, Any] | None = None, *, theme: str = "publication"
) -> Any:
    """Return a ``matplotlib.rc_context`` with *theme* plus any *rc* overrides."""
    mpl = import_optional("matplotlib", "visualization")
    settings = resolve_theme(theme)
    if rc:
        settings.update(rc)
    return mpl.rc_context(settings)


def prune_edge_ticks(axis: Any) -> None:
    """Drop tick labels at both ends of a linear axis.

    Adjacent log tracks touch, so a label at the right edge of one track would
    collide with the label at the left edge of the next. The axis limits are
    unchanged; only the end labels are omitted.
    """
    ticker = import_optional("matplotlib.ticker", "visualization")
    axis.set_major_locator(ticker.MaxNLocator(nbins=4, prune="both"))


def format_log_axis(axis: Any) -> None:
    """Give a logarithmic axis readable, plain-number tick labels.

    Major ticks (decades) are labelled ``1, 10, 100``; minor ticks at 2 and 5 are
    labelled only while the visible range spans fewer than 2.5 decades, so labels
    never collide.
    """
    ticker = import_optional("matplotlib.ticker", "visualization")

    def major(value: float, _pos: int) -> str:
        return f"{value:g}"

    def minor(value: float, _pos: int) -> str:
        lo, hi = axis.get_view_interval()
        if lo > 0 and np.log10(max(hi, lo) / lo) < 2.5:
            return f"{value:g}"
        return ""

    axis.set_major_formatter(ticker.FuncFormatter(major))
    axis.set_minor_locator(ticker.LogLocator(base=10.0, subs=(2.0, 5.0), numticks=12))
    axis.set_minor_formatter(ticker.FuncFormatter(minor))


def depth_window(
    depth: NDArray[np.float64],
    top: float | None,
    base: float | None,
) -> tuple[float, float]:
    """Return a valid ``(top, base)`` depth window.

    Missing limits default to the data extent. A degenerate window (one sample or
    ``top == base``) is widened by one depth unit so axes stay valid.

    Raises
    ------
    ValueError
        If ``top > base`` or the well is empty and no window is given.
    """
    if depth.size == 0 and (top is None or base is None):
        msg = "The well has no samples; pass depth_range=(top, base) explicitly."
        raise ValueError(msg)
    lo = float(depth.min()) if top is None else float(top)
    hi = float(depth.max()) if base is None else float(base)
    if lo > hi:
        msg = f"depth_range top ({lo}) must not exceed base ({hi})."
        raise ValueError(msg)
    if lo == hi:
        lo, hi = lo - 0.5, hi + 0.5
    return lo, hi


def plot_slice(
    depth: NDArray[np.float64],
    values: NDArray[np.float64],
    top: float,
    base: float,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Return depth-sorted copies of the samples inside ``[top, base]``.

    One neighbouring sample on each side is kept so that lines run to the edge of
    the window. The inputs are never modified; sorting only affects what is drawn.
    """
    order = np.argsort(depth, kind="stable")
    d = depth[order]
    v = values[order]
    inside = (d >= top) & (d <= base)
    if inside.any():
        idx = np.flatnonzero(inside)
        lo = max(int(idx[0]) - 1, 0)
        hi = min(int(idx[-1]) + 2, d.size)
        return d[lo:hi], v[lo:hi]
    return d[:0], v[:0]


def resolve_scale(scale: str, curve: str, values: NDArray[np.float64]) -> str:
    """Resolve ``"auto"`` to ``"log"`` or ``"linear"``.

    ``"auto"`` chooses a logarithmic axis for resistivity curves (families
    ``RT``, ``RMED``, ``RXO``) whose finite values are all strictly positive,
    and a linear axis otherwise.

    Raises
    ------
    ValueError
        If *scale* is not ``"linear"``, ``"log"`` or ``"auto"``.
    """
    if scale not in ("linear", "log", "auto"):
        msg = f"scale must be 'linear', 'log' or 'auto', got {scale!r}."
        raise ValueError(msg)
    if scale != "auto":
        return scale
    finite = values[np.isfinite(values)]
    if curve_family(curve) in RESISTIVITY_FAMILIES and finite.size and bool(
        (finite > 0).all()
    ):
        return "log"
    return "linear"


def auto_limits(values: NDArray[np.float64], scale: str) -> Limits:
    """Return padded axis limits covering the finite *values*.

    Linear axes get 5 % padding; log axes pad multiplicatively and ignore
    non-positive values. A constant or empty curve yields a sensible default.
    """
    v = values[np.isfinite(values)]
    if scale == "log":
        v = v[v > 0]
        if v.size == 0:
            return 1.0, 10.0
        lo, hi = float(v.min()), float(v.max())
        if lo == hi:
            return lo / 2.0, hi * 2.0
        pad = (hi / lo) ** 0.05
        return lo / pad, hi * pad
    if v.size == 0:
        return 0.0, 1.0
    lo, hi = float(v.min()), float(v.max())
    if lo == hi:
        delta = abs(lo) * 0.05 or 1.0
        return lo - delta, hi + delta
    pad = 0.05 * (hi - lo)
    return lo - pad, hi + pad


def normalize_to_axis(
    values: NDArray[np.float64], limits: Limits, scale: str
) -> NDArray[np.float64]:
    """Map *values* to visual track fraction ``u`` (0 = left edge, 1 = right edge).

    Works identically for forward limits (``lo < hi``), reversed limits
    (``lo > hi``, e.g. neutron porosity ``(0.45, -0.15)``), and logarithmic axes.
    Non-finite values (or non-positive values on a log axis) map to ``NaN``.
    """
    lo, hi = float(limits[0]), float(limits[1])
    arr = np.asarray(values, dtype=np.float64)
    if scale == "log":
        if lo <= 0 or hi <= 0:
            msg = f"Log-scale limits must be positive, got {limits}."
            raise ValueError(msg)
        log_lo, log_hi = np.log10(lo), np.log10(hi)
        out = np.full(arr.shape, np.nan, dtype=np.float64)
        pos = np.isfinite(arr) & (arr > 0)
        out[pos] = (np.log10(arr[pos]) - log_lo) / (log_hi - log_lo)
        return out
    out = np.full(arr.shape, np.nan, dtype=np.float64)
    ok = np.isfinite(arr)
    out[ok] = (arr[ok] - lo) / (hi - lo)
    return out


def denormalize_from_axis(
    u: NDArray[np.float64], limits: Limits, scale: str
) -> NDArray[np.float64]:
    """Inverse of :func:`normalize_to_axis`: map track fraction ``u`` to data values."""
    lo, hi = float(limits[0]), float(limits[1])
    frac = np.asarray(u, dtype=np.float64)
    if scale == "log":
        if lo <= 0 or hi <= 0:
            msg = f"Log-scale limits must be positive, got {limits}."
            raise ValueError(msg)
        log_lo, log_hi = np.log10(lo), np.log10(hi)
        out = np.full(frac.shape, np.nan, dtype=np.float64)
        ok = np.isfinite(frac)
        out[ok] = np.power(10.0, log_lo + frac[ok] * (log_hi - log_lo))
        return out
    out = np.full(frac.shape, np.nan, dtype=np.float64)
    ok = np.isfinite(frac)
    out[ok] = lo + frac[ok] * (hi - lo)
    return out


def per_curve(
    param: Any, curves: Sequence[str], what: str, *, is_pair: bool = False
) -> dict[str, Any]:
    """Expand a scalar / sequence / mapping argument into ``{curve: value}``.

    * ``None`` -> every curve maps to ``None``;
    * a mapping -> looked up by curve (missing curves map to ``None``; unknown keys
      are an error);
    * for ``is_pair=True`` a 2-sequence of numbers applies to every curve;
    * otherwise a string or non-sequence scalar applies to every curve and a
      sequence assigns by position.
    """
    out: dict[str, Any] = dict.fromkeys(curves)
    if param is None:
        return out
    if isinstance(param, Mapping):
        unknown = [k for k in param if k not in curves]
        if unknown:
            msg = f"{what} refers to curves not in this track: {unknown}."
            raise ValueError(msg)
        out.update(param)
        return out
    if is_pair:
        if len(param) != 2:
            msg = f"{what} must be a (low, high) pair or a mapping curve -> pair."
            raise ValueError(msg)
        return {c: (float(param[0]), float(param[1])) for c in curves}
    if isinstance(param, str) or not isinstance(param, Sequence):
        return dict.fromkeys(curves, param)
    items = list(param)
    if len(items) != len(curves):
        msg = f"{what}: got {len(items)} values for {len(curves)} curve(s)."
        raise ValueError(msg)
    return dict(zip(curves, items, strict=True))


def default_color(index: int, curve: str) -> str:
    """Return the default colour for *curve* at position *index* in its track."""
    family = curve_family(curve)
    if family in FAMILY_STYLES:
        return FAMILY_STYLES[family].color
    return DEFAULT_COLORS[index % len(DEFAULT_COLORS)]


def default_linestyle(curve: str) -> str:
    """Return the default line style for *curve* (dashed for neutron porosity)."""
    family = curve_family(curve)
    return FAMILY_STYLES[family].linestyle if family in FAMILY_STYLES else "-"


def curve_label(name: str, unit: str) -> str:
    """Return ``"name [unit]"`` (or just *name* when the unit is empty)."""
    return f"{name} [{unit}]" if unit else name


def depth_label(unit: str, name: str = "Depth") -> str:
    """Return the depth-axis label, e.g. ``"Depth [m]"``."""
    return f"{name} [{unit}]" if unit else name


def isolated_points(values: NDArray[np.float64]) -> NDArray[np.bool_]:
    """Flag finite samples that no line segment can reach.

    A valid sample whose neighbours (in drawing order) are both missing, or that is
    the only sample, produces no visible line. These points are drawn as small
    markers so valid data never silently disappear next to a gap.
    """
    ok = np.isfinite(values)
    left = np.r_[False, ok[:-1]]
    right = np.r_[ok[1:], False]
    return np.asarray(ok & ~left & ~right)


def missing_runs(
    depth_sorted: NDArray[np.float64], missing: NDArray[np.bool_]
) -> list[tuple[float, float]]:
    """Return depth spans ``(start, end)`` of runs of missing samples.

    Span edges lie halfway to the neighbouring valid samples (or at the sample
    itself at the ends of the data), so the shading visually *meets* the lines.
    """
    n = depth_sorted.size
    if n == 0 or not missing.any():
        return []
    padded = np.r_[False, missing, False].astype(np.int8)
    edges = np.flatnonzero(np.diff(padded))
    spans: list[tuple[float, float]] = []
    for start, stop in zip(edges[::2], edges[1::2], strict=True):
        first, last = int(start), int(stop) - 1
        lo = (
            (depth_sorted[first - 1] + depth_sorted[first]) / 2
            if first > 0
            else depth_sorted[first]
        )
        hi = (
            (depth_sorted[last] + depth_sorted[last + 1]) / 2
            if last < n - 1
            else depth_sorted[last]
        )
        spans.append((float(lo), float(hi)))
    return spans


def discrete_runs(
    depth_sorted: NDArray[np.float64], values_sorted: NDArray[np.float64]
) -> list[tuple[float, float, int]]:
    """Return ``(start_depth, end_depth, code)`` spans of constant finite integer codes.

    Boundary depths lie halfway between neighbouring samples, matching
    :func:`missing_runs`. Non-finite samples break runs cleanly.
    """
    n = depth_sorted.size
    if n == 0:
        return []
    finite = np.isfinite(values_sorted)
    if not finite.any():
        return []
    codes = np.where(finite, np.rint(values_sorted), np.nan)
    spans: list[tuple[float, float, int]] = []
    i = 0
    while i < n:
        if not finite[i]:
            i += 1
            continue
        code = int(codes[i])
        j = i + 1
        while j < n and finite[j] and int(codes[j]) == code:
            j += 1
        last = j - 1
        lo = (
            (depth_sorted[i - 1] + depth_sorted[i]) / 2
            if i > 0
            else depth_sorted[i]
        )
        hi = (
            (depth_sorted[last] + depth_sorted[last + 1]) / 2
            if last < n - 1
            else depth_sorted[last]
        )
        spans.append((float(lo), float(hi), code))
        i = j
    return spans

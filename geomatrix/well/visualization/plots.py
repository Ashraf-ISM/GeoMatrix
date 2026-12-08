"""Standalone well-log plots.

Single curve, histogram, crossplot, correlation matrix, missing-data map, QC report
panel and multi-well comparison.

Every function

* never modifies its input,
* ignores missing samples (``NaN``/``inf``) in statistics and scatter/histogram data,
* returns the Matplotlib object it drew on (``Axes`` or ``Figure``), so it can be
  customised or saved (:func:`geomatrix.well.visualization.save_figure`),
* accepts ``ax=`` where a single axes makes sense, to embed the plot in your own
  figure.
"""

from __future__ import annotations

import warnings
from collections.abc import Iterable, Sequence
from typing import TYPE_CHECKING, Any, Literal, cast

import numpy as np
import pandas as pd
from numpy.typing import NDArray

from geomatrix.exceptions import CurveNotFoundError, WellDataError
from geomatrix.well.collection import WellCollection
from geomatrix.well.models import Well
from geomatrix.well.preprocessing._common import resolve_curves
from geomatrix.well.qc.report import WellQCReport
from geomatrix.well.visualization import _common as c

if TYPE_CHECKING:
    from matplotlib.axes import Axes
    from matplotlib.figure import Figure

Orientation = Literal["vertical", "horizontal"]


# --------------------------------------------------------------------- helpers
def _window_values(
    well: Well, curve: str, depth_range: tuple[float, float] | None
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Depth and values of *curve* inside the window (insertion order, copies)."""
    depth = np.asarray(well.depth)
    values = np.asarray(well.get_curve(curve).to_numpy(), dtype=np.float64)
    if depth_range is None:
        return depth.copy(), values.copy()
    top, base = depth_range
    inside = (depth >= top) & (depth <= base)
    return depth[inside], values[inside]


def _frame(
    well: Well, curves: Sequence[str], depth_range: tuple[float, float] | None
) -> pd.DataFrame:
    """Copy of the selected curves inside the depth window, indexed by depth."""
    frame: pd.DataFrame = well.to_dataframe(list(curves))
    if depth_range is not None:
        top, base = depth_range
        frame = frame[(frame.index >= top) & (frame.index <= base)]
    return frame


def _new_axes(ax: Axes | None, figsize: tuple[float, float]) -> tuple[Axes, bool]:
    """Return ``(axes, created)``: the given axes, or a new figure's axes."""
    if ax is not None:
        return ax, False
    plt = c.pyplot()
    with c.rc_context():
        _, new_ax = plt.subplots(figsize=figsize)
    return new_ax, True


def _finish(ax: Axes, created: bool) -> None:
    """Fit a figure we created ourselves (never one the caller passed in)."""
    if created:
        cast("Figure", ax.figure).tight_layout()


def _no_data(ax: Axes, text: str = "no valid data") -> None:
    ax.text(
        0.5, 0.5, text, transform=ax.transAxes, ha="center", va="center", color="0.4"
    )


def _unit(well: Well, curve: str) -> str:
    return well.get_curve_info(curve).unit


# ---------------------------------------------------------------- single curve
def plot_curve(
    well: Well,
    curve: str,
    *,
    ax: Axes | None = None,
    depth_range: tuple[float, float] | None = None,
    color: str | None = None,
    limits: c.Limits | None = None,
    scale: str = "auto",
    orientation: Orientation = "vertical",
    linewidth: float = 1.0,
    show_missing: bool = True,
    figsize: tuple[float, float] = (2.8, 8.0),
) -> Axes:
    """Plot one curve against depth.

    Parameters
    ----------
    well : Well
        Source well (not modified).
    curve : str
        Curve name.
    ax : matplotlib.axes.Axes, optional
        Axes to draw on; a new figure is created if omitted.
    depth_range : tuple of float, optional
        ``(top, base)`` window in the well's depth unit.
    color : str, optional
        Line colour (default follows log conventions).
    limits : (low, high), optional
        Value-axis limits; reversed limits flip the axis.
    scale : {"linear", "log", "auto"}, optional
        Value-axis scale; ``"auto"`` is logarithmic for resistivity curves with
        strictly positive values.
    orientation : {"vertical", "horizontal"}, optional
        ``"vertical"`` (default) puts depth on the y axis increasing downward, as
        on a log print; ``"horizontal"`` puts depth on the x axis.
    linewidth : float, optional
        Line width in points.
    show_missing : bool, optional
        Hatch depth intervals where the curve is missing; the line itself always
        breaks at missing samples.
    figsize : tuple of float, optional
        Size of the new figure when *ax* is not given.

    Returns
    -------
    matplotlib.axes.Axes
        The axes drawn on.

    Raises
    ------
    CurveNotFoundError
        If the curve does not exist.
    ValueError
        If *orientation* or *scale* is invalid, or the window is invalid.
    """
    if orientation not in ("vertical", "horizontal"):
        msg = "orientation must be 'vertical' or 'horizontal'."
        raise ValueError(msg)
    well.get_curve_info(curve)
    top, base = (
        c.depth_window(np.asarray(well.depth), *(depth_range or (None, None)))
        if (depth_range is not None or well.n_samples)
        else (0.0, 1.0)
    )
    depth = np.asarray(well.depth)
    values = np.asarray(well.get_curve(curve).to_numpy(), dtype=np.float64)
    d, v = c.plot_slice(depth, values, top, base)
    resolved = c.resolve_scale(scale, curve, v)
    v_drawn = np.where(v > 0, v, np.nan) if resolved == "log" else v
    inside = (d >= top) & (d <= base)
    lims = limits or c.auto_limits(
        v_drawn[inside] if inside.any() else v_drawn, resolved
    )
    col = color or c.default_color(0, curve)

    axes, created = _new_axes(ax, figsize)
    with c.rc_context():
        vertical = orientation == "vertical"
        if show_missing:
            order = np.argsort(depth, kind="stable")
            spans = c.missing_runs(depth[order], ~np.isfinite(values[order]))
            for lo, hi in spans:
                lo, hi = max(lo, top), min(hi, base)
                if hi > lo:
                    span = axes.axhspan if vertical else axes.axvspan
                    span(
                        lo,
                        hi,
                        facecolor="#EFEFEF",
                        edgecolor="#B5B5B5",
                        hatch="////",
                        linewidth=0,
                        zorder=0,
                    )
        if vertical:
            axes.plot(v_drawn, d, color=col, linewidth=linewidth)
            lonely = c.isolated_points(v_drawn)
            if lonely.any():
                axes.plot(
                    v_drawn[lonely],
                    d[lonely],
                    linestyle="none",
                    marker="o",
                    markersize=2.5,
                    color=col,
                )
            axes.set_ylim(base, top)
            axes.set_xscale(resolved)
            axes.set_xlim(*lims)
            if resolved == "log":
                c.format_log_axis(axes.xaxis)
            axes.set_xlabel(c.curve_label(curve, _unit(well, curve)), color=col)
            axes.xaxis.set_label_position("top")
            axes.xaxis.tick_top()
            axes.set_ylabel(c.depth_label(well.depth_unit))
        else:
            axes.plot(d, v_drawn, color=col, linewidth=linewidth)
            lonely = c.isolated_points(v_drawn)
            if lonely.any():
                axes.plot(
                    d[lonely],
                    v_drawn[lonely],
                    linestyle="none",
                    marker="o",
                    markersize=2.5,
                    color=col,
                )
            axes.set_xlim(top, base)
            axes.set_yscale(resolved)
            axes.set_ylim(*lims)
            if resolved == "log":
                c.format_log_axis(axes.yaxis)
            axes.set_ylabel(c.curve_label(curve, _unit(well, curve)), color=col)
            axes.set_xlabel(c.depth_label(well.depth_unit))
        axes.grid(True)
        if not np.isfinite(v_drawn).any():
            _no_data(axes)
    axes.set_gid(f"curve:{curve}")
    _finish(axes, created)
    return axes


# ------------------------------------------------------------------- histogram
def plot_histogram(
    well: Well,
    curves: str | Iterable[str] | None = None,
    *,
    bins: int | str | Sequence[float] = "auto",
    density: bool = False,
    depth_range: tuple[float, float] | None = None,
    xscale: str = "auto",
    ncols: int = 3,
    color: str | None = None,
    show_stats: bool = False,
    kde: bool = False,
    figsize: tuple[float, float] | None = None,
) -> Figure:
    """Plot one histogram per curve, using only valid samples.

    Parameters
    ----------
    well : Well
        Source well (not modified).
    curves : str or iterable of str, optional
        Curves to plot (default: all).
    bins : int, str or sequence, optional
        Anything accepted by :func:`numpy.histogram_bin_edges` (default
        ``"auto"``, the larger of the Sturges and Freedman-Diaconis estimates).
    density : bool, optional
        Normalise so the area is 1 instead of showing counts.
    depth_range : tuple of float, optional
        ``(top, base)`` window.
    xscale : {"linear", "log", "auto"}, optional
        ``"log"`` uses logarithmically spaced bins (non-positive values are left
        out); ``"auto"`` chooses log for positive resistivity curves.
    ncols : int, optional
        Number of subplot columns.
    color : str, optional
        Bar colour (default: conventional curve colour).
    show_stats : bool, optional
        Overlay mean (solid) and median (dashed) vertical lines plus P10/P50/P90
        summary annotation.
    kde : bool, optional
        Overlay a Gaussian kernel density estimate (computed in log10 space on
        logarithmic axes, scaled to match counts when ``density=False``).
    figsize : tuple of float, optional
        Figure size in inches.

    Returns
    -------
    matplotlib.figure.Figure
        Figure with one axes per curve (``gid`` ``"hist:<curve>"``).

    Raises
    ------
    CurveNotFoundError
        If a curve does not exist.
    ValueError
        If the well has no curves or *ncols* < 1.
    """
    names = resolve_curves(well, curves)
    if not names:
        msg = "The well has no curves to plot."
        raise ValueError(msg)
    if ncols < 1:
        msg = "ncols must be at least 1."
        raise ValueError(msg)
    plt = c.pyplot()
    cols = min(ncols, len(names))
    rows = int(np.ceil(len(names) / cols))
    size = figsize or (3.2 * cols, 2.6 * rows)
    with c.rc_context():
        fig, axes = plt.subplots(rows, cols, figsize=size, squeeze=False)
        flat = list(axes.ravel())
        for i, name in enumerate(names):
            ax = flat[i]
            ax.set_gid(f"hist:{name}")
            _, values = _window_values(well, name, depth_range)
            v = values[np.isfinite(values)]
            scale = c.resolve_scale(xscale, name, v)
            if scale == "log":
                v = v[v > 0]
            col = color or c.default_color(0, name)
            if v.size:
                if scale == "log":
                    edges = 10.0 ** np.histogram_bin_edges(np.log10(v), bins=bins)
                    ax.set_xscale("log")
                    c.format_log_axis(ax.xaxis)
                else:
                    edges = np.histogram_bin_edges(v, bins=bins)
                counts, _, _ = ax.hist(
                    v,
                    bins=edges,
                    density=density,
                    color=col,
                    alpha=0.8,
                    edgecolor="white",
                    linewidth=0.4,
                )
                if kde and v.size >= 3 and float(np.ptp(v)) > 0:
                    from scipy.stats import gaussian_kde

                    if scale == "log":
                        lv = np.log10(v)
                        if float(np.ptp(lv)) > 0:
                            est = gaussian_kde(lv)
                            lgrid = np.linspace(float(lv.min()), float(lv.max()), 150)
                            xgrid = 10.0**lgrid
                            y_kde = est(lgrid)
                            if density:
                                y_kde = y_kde / (xgrid * np.log(10.0))
                            else:
                                dlog = float(np.median(np.diff(np.log10(edges))))
                                y_kde = y_kde * v.size * dlog
                            ax.plot(xgrid, y_kde, color="#1B2631", linewidth=1.2)
                    else:
                        est = gaussian_kde(v)
                        xgrid = np.linspace(float(v.min()), float(v.max()), 150)
                        y_kde = est(xgrid)
                        if not density:
                            bw = float(np.median(np.diff(edges)))
                            y_kde = y_kde * v.size * bw
                        ax.plot(xgrid, y_kde, color="#1B2631", linewidth=1.2)
                if show_stats:
                    mean_v = float(np.mean(v))
                    p10, med_v, p90 = (
                        float(q) for q in np.percentile(v, [10.0, 50.0, 90.0])
                    )
                    ax.axvline(mean_v, color="#B3261E", linewidth=1.1, label="mean")
                    ax.axvline(
                        med_v,
                        color="#1B2631",
                        linestyle="--",
                        linewidth=1.1,
                        label="median",
                    )
                    ax.set_title(
                        f"n={v.size} | P10={p10:.3g}, P50={med_v:.3g}, P90={p90:.3g}",
                        fontsize=7.5,
                        loc="right",
                        color="0.30",
                    )
                    ax.legend(loc="upper right", frameon=False, fontsize=7)
                else:
                    ax.set_title(f"n = {v.size}", fontsize=8, loc="right", color="0.35")
                _ = counts
            else:
                _no_data(ax)
            ax.set_xlabel(c.curve_label(name, _unit(well, name)))
            ax.set_ylabel("Density" if density else "Count")
            ax.grid(True, axis="y")
        for ax in flat[len(names) :]:
            ax.set_visible(False)
        fig.tight_layout()
    return fig  # type: ignore[no-any-return]


# ------------------------------------------------------------------- crossplot
def plot_crossplot(
    well: Well,
    x: str,
    y: str,
    *,
    color_by: str | None = None,
    color: str = "#0072B2",
    ax: Axes | None = None,
    depth_range: tuple[float, float] | None = None,
    xlim: c.Limits | None = None,
    ylim: c.Limits | None = None,
    xscale: str = "auto",
    yscale: str = "auto",
    kind: Literal["scatter", "hexbin"] = "scatter",
    gridsize: int = 35,
    cmap: str = "viridis",
    s: float = 10.0,
    alpha: float = 0.7,
    max_points: int = 50_000,
    trendline: bool = False,
    colorbar: bool = True,
    figsize: tuple[float, float] = (5.0, 4.5),
) -> Axes:
    """Crossplot one curve against another, optionally colour-coded.

    Only samples where *both* curves (and the colour curve) are valid are drawn;
    on a log axis non-positive values are left out.

    Parameters
    ----------
    well : Well
        Source well (not modified).
    x, y : str
        Curves for the horizontal and vertical axes.
    color_by : str, optional
        A curve name, or ``"depth"``, to colour points by; omit for a single colour.
    color : str, optional
        Point colour when *color_by* is not given.
    ax : matplotlib.axes.Axes, optional
        Axes to draw on.
    depth_range : tuple of float, optional
        ``(top, base)`` window.
    xlim, ylim : (low, high), optional
        Axis limits (default: data range plus padding).
    xscale, yscale : {"linear", "log", "auto"}, optional
        Axis scales (``"auto"``: log for positive resistivity curves).
    kind : {"scatter", "hexbin"}, optional
        ``"scatter"`` (default) draws points; ``"hexbin"`` draws 2D hexagonal
        density bins (or mean of *color_by* per hex bin), avoiding overplotting
        on large wells.
    gridsize : int, optional
        Hexbin grid resolution when ``kind="hexbin"`` (default 35).
    cmap : str, optional
        Colormap for *color_by* or ``kind="hexbin"``.
    s, alpha : float, optional
        Marker area and opacity.
    max_points : int, optional
        Cap on drawn points. Larger data sets are thinned *deterministically* with
        a regular stride (no randomness); the title then reports "n of N". The
        trend line and R² use all valid points.
    trendline : bool, optional
        Add an ordinary least-squares line (in log10 space for log axes) with its
        R² in the legend.
    colorbar : bool, optional
        Add a colour bar when *color_by* or ``kind="hexbin"`` is used.
    figsize : tuple of float, optional
        Size of the new figure when *ax* is not given.

    Returns
    -------
    matplotlib.axes.Axes
        The axes drawn on.

    Raises
    ------
    CurveNotFoundError
        If a curve does not exist.
    ValueError
        If *max_points* < 1, *kind* is invalid, or a scale is invalid.

    Notes
    -----
    The trend line is descriptive only. Log samples are strongly autocorrelated in
    depth, so the nominal number of points greatly overstates the information
    content; do not use the R² for significance testing.
    """
    if max_points < 1:
        msg = "max_points must be at least 1."
        raise ValueError(msg)
    if kind not in ("scatter", "hexbin"):
        msg = f"kind must be 'scatter' or 'hexbin', got {kind!r}."
        raise ValueError(msg)
    needed = [x, y] + ([color_by] if color_by not in (None, "depth") else [])
    for name in needed:
        well.get_curve_info(name)
    depth, xv = _window_values(well, x, depth_range)
    _, yv = _window_values(well, y, depth_range)
    cv = depth if color_by == "depth" else None
    if color_by not in (None, "depth"):
        assert color_by is not None
        _, cv = _window_values(well, color_by, depth_range)

    sx = c.resolve_scale(xscale, x, xv)
    sy = c.resolve_scale(yscale, y, yv)
    ok = np.isfinite(xv) & np.isfinite(yv)
    if cv is not None:
        ok &= np.isfinite(cv)
    if sx == "log":
        ok &= xv > 0
    if sy == "log":
        ok &= yv > 0
    xs, ys = xv[ok], yv[ok]
    cs = cv[ok] if cv is not None else None
    n_valid = int(xs.size)

    keep = np.arange(n_valid)
    if kind == "scatter" and n_valid > max_points:
        keep = np.unique(np.rint(np.linspace(0, n_valid - 1, max_points)).astype(int))

    axes, created = _new_axes(ax, figsize)
    with c.rc_context():
        if n_valid:
            if kind == "hexbin":
                hx: Literal["linear", "log"] = "log" if sx == "log" else "linear"
                hy: Literal["linear", "log"] = "log" if sy == "log" else "linear"
                hb = axes.hexbin(
                    xs,
                    ys,
                    C=cs,
                    gridsize=gridsize,
                    cmap=cmap,
                    mincnt=1,
                    xscale=hx,
                    yscale=hy,
                )
                if colorbar:
                    cb_label = (
                        "Count"
                        if cs is None
                        else (
                            c.depth_label(well.depth_unit)
                            if color_by == "depth"
                            else c.curve_label(
                                color_by or "", _unit(well, color_by or "")
                            )
                        )
                    )
                    axes.figure.colorbar(hb, ax=axes, label=cb_label, pad=0.02)
            else:
                sc = axes.scatter(
                    xs[keep],
                    ys[keep],
                    c=cs[keep] if cs is not None else color,
                    cmap=cmap if cs is not None else None,
                    s=s,
                    alpha=alpha,
                    linewidths=0,
                    rasterized=n_valid > 2000,
                )
                if cs is not None and colorbar:
                    label = (
                        c.depth_label(well.depth_unit)
                        if color_by == "depth"
                        else c.curve_label(color_by or "", _unit(well, color_by or ""))
                    )
                    axes.figure.colorbar(sc, ax=axes, label=label, pad=0.02)
            if trendline and n_valid >= 3:
                fx = np.log10(xs) if sx == "log" else xs
                fy = np.log10(ys) if sy == "log" else ys
                if np.ptp(fx) > 0:
                    slope, intercept = np.polyfit(fx, fy, 1)
                    pred = slope * fx + intercept
                    ss_res = float(((fy - pred) ** 2).sum())
                    ss_tot = float(((fy - fy.mean()) ** 2).sum())
                    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else float("nan")
                    grid = np.linspace(fx.min(), fx.max(), 100)
                    line_x = 10.0**grid if sx == "log" else grid
                    line_y = slope * grid + intercept
                    line_y = 10.0**line_y if sy == "log" else line_y
                    axes.plot(
                        line_x,
                        line_y,
                        color="black",
                        linewidth=1.2,
                        label=f"OLS fit (R² = {r2:.2f}, n = {n_valid})",
                    )
                    axes.legend(loc="best", frameon=False)
        else:
            _no_data(axes, "no samples with valid data in all curves")
        axes.set_xscale(sx)
        axes.set_yscale(sy)
        axes.set_xlim(*(xlim or c.auto_limits(xs, sx)))
        axes.set_ylim(*(ylim or c.auto_limits(ys, sy)))
        if sx == "log":
            c.format_log_axis(axes.xaxis)
        if sy == "log":
            c.format_log_axis(axes.yaxis)
        axes.set_xlabel(c.curve_label(x, _unit(well, x)))
        axes.set_ylabel(c.curve_label(y, _unit(well, y)))
        axes.grid(True)
        if kind == "scatter" and n_valid > max_points:
            axes.set_title(
                f"{keep.size:,} of {n_valid:,} points (regular stride)",
                fontsize=8,
                color="0.35",
            )
    axes.set_gid(f"crossplot:{x}:{y}")
    _finish(axes, created)
    return axes


# --------------------------------------------------------- correlation matrix
def correlation_matrix(
    well: Well,
    curves: str | Iterable[str] | None = None,
    *,
    method: Literal["pearson", "spearman"] = "pearson",
    depth_range: tuple[float, float] | None = None,
    min_periods: int = 3,
) -> pd.DataFrame:
    """Return the pairwise correlation matrix of curves.

    Each coefficient uses the samples where *both* curves are valid
    (pairwise-complete observations), so different pairs may rest on different
    numbers of samples.

    Parameters
    ----------
    well : Well
        Source well (not modified).
    curves : str or iterable of str, optional
        Curves to include (default: all).
    method : {"pearson", "spearman"}, optional
        Linear (Pearson) or rank (Spearman) correlation. Spearman is robust to
        outliers and to monotonic non-linearity (e.g. resistivity vs porosity).
    depth_range : tuple of float, optional
        ``(top, base)`` window.
    min_periods : int, optional
        Minimum number of overlapping valid samples for a coefficient; otherwise
        ``NaN`` (default 3).

    Returns
    -------
    pandas.DataFrame
        Square table (index and columns are curve names) with ``attrs["method"]``.

    Raises
    ------
    ValueError
        If *method* is unknown or fewer than two curves are selected.
    CurveNotFoundError
        If a curve does not exist.

    Notes
    -----
    Logs share strong depth trends (compaction, lithology), so many curves
    correlate for reasons that are not causal; a high coefficient does not imply a
    physical relationship. Coefficients also mix units and depends on the
    sampled interval.
    """
    if method not in ("pearson", "spearman"):
        msg = "method must be 'pearson' or 'spearman'."
        raise ValueError(msg)
    names = resolve_curves(well, curves)
    if len(names) < 2:
        msg = "At least two curves are needed for a correlation matrix."
        raise ValueError(msg)
    frame = _frame(well, names, depth_range).replace([np.inf, -np.inf], np.nan)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)  # constant columns -> NaN
        corr: pd.DataFrame = frame.corr(method=method, min_periods=min_periods)
    corr.attrs["method"] = method
    return corr


def plot_correlation_matrix(
    well: Well,
    curves: str | Iterable[str] | None = None,
    *,
    method: Literal["pearson", "spearman"] = "pearson",
    depth_range: tuple[float, float] | None = None,
    min_periods: int = 3,
    ax: Axes | None = None,
    annotate: bool = True,
    cmap: str = "RdBu_r",
    colorbar: bool = True,
    figsize: tuple[float, float] | None = None,
) -> Axes:
    """Plot the correlation matrix of curves as an annotated heat map.

    See :func:`correlation_matrix` for the definition, caveats and parameters.
    The colour scale is fixed to ``[-1, 1]`` (so figures are comparable) with a
    diverging colormap; undefined coefficients are left blank.

    Parameters
    ----------
    well, curves, method, depth_range, min_periods
        See :func:`correlation_matrix`.
    ax : matplotlib.axes.Axes, optional
        Axes to draw on.
    annotate : bool, optional
        Write each coefficient in its cell.
    cmap : str, optional
        Diverging colormap.
    colorbar : bool, optional
        Add a colour bar.
    figsize : tuple of float, optional
        Size of the new figure (default scales with the number of curves).

    Returns
    -------
    matplotlib.axes.Axes
        The axes drawn on.
    """
    corr = correlation_matrix(
        well, curves, method=method, depth_range=depth_range, min_periods=min_periods
    )
    n = len(corr)
    size = figsize or (1.0 + 0.7 * n, 0.8 + 0.7 * n)
    axes, created = _new_axes(ax, size)
    # NaN (undefined coefficients) is drawn as blank by imshow
    data = corr.to_numpy(dtype=np.float64)
    with c.rc_context():
        im = axes.imshow(data, cmap=cmap, vmin=-1.0, vmax=1.0, aspect="equal")
        axes.set_xticks(range(n), labels=list(corr.columns), rotation=45, ha="right")
        axes.set_yticks(range(n), labels=list(corr.index))
        axes.tick_params(top=False, bottom=True, labeltop=False, labelbottom=True)
        if annotate:
            coefficients = corr.to_numpy(dtype=np.float64)
            for i in range(n):
                for j in range(n):
                    val = float(coefficients[i, j])
                    if np.isfinite(val):
                        axes.text(
                            j,
                            i,
                            f"{val:.2f}",
                            ha="center",
                            va="center",
                            fontsize=8,
                            color="white" if abs(val) > 0.6 else "black",
                        )
        if colorbar:
            axes.figure.colorbar(
                im, ax=axes, label=f"{method.capitalize()} r", fraction=0.046, pad=0.04
            )
        axes.set_title(f"{method.capitalize()} correlation")
    axes.set_gid("correlation")
    _finish(axes, created)
    return axes


# ---------------------------------------------------------------- missing data
def plot_missing_data(
    well: Well,
    curves: str | Iterable[str] | None = None,
    *,
    depth_range: tuple[float, float] | None = None,
    ax: Axes | None = None,
    max_rows: int = 2000,
    show_percent: bool = True,
    figsize: tuple[float, float] | None = None,
) -> Axes:
    """Map where each curve is missing along depth.

    Curves are columns and depth runs downward; dark cells are missing samples
    (``NaN`` or ``inf``). Long wells are condensed to at most *max_rows* rows by
    marking a row dark if **any** of its samples is missing, so no gap can hide.

    Parameters
    ----------
    well : Well
        Source well (not modified).
    curves : str or iterable of str, optional
        Curves to show (default: all).
    depth_range : tuple of float, optional
        ``(top, base)`` window.
    ax : matplotlib.axes.Axes, optional
        Axes to draw on.
    max_rows : int, optional
        Maximum number of depth rows drawn.
    show_percent : bool, optional
        Append the percentage missing to each column label.
    figsize : tuple of float, optional
        Size of the new figure.

    Returns
    -------
    matplotlib.axes.Axes
        The axes drawn on.

    Raises
    ------
    ValueError
        If the well has no curves/samples in the window or ``max_rows < 1``.
    CurveNotFoundError
        If a curve does not exist.
    """
    names = resolve_curves(well, curves)
    if not names:
        msg = "The well has no curves to plot."
        raise ValueError(msg)
    if max_rows < 1:
        msg = "max_rows must be at least 1."
        raise ValueError(msg)
    frame = _frame(well, names, depth_range).sort_index(kind="stable")
    if frame.empty:
        msg = "No samples inside the requested depth range."
        raise ValueError(msg)
    depth = frame.index.to_numpy(dtype=np.float64)
    miss = ~np.isfinite(frame.to_numpy(dtype=np.float64))  # (n_samples, n_curves)
    n = depth.size

    block = int(np.ceil(n / max_rows))
    n_blocks = int(np.ceil(n / block))
    pad = n_blocks * block - n
    padded = (
        np.vstack([miss, np.zeros((pad, miss.shape[1]), dtype=bool)]) if pad else miss
    )
    condensed = padded.reshape(n_blocks, block, -1).any(axis=1)
    mid = (depth[:-1] + depth[1:]) / 2 if n > 1 else np.array([])
    edges_full = np.r_[
        depth[0] - (mid[0] - depth[0] if n > 1 else 0.5),
        mid,
        depth[-1] + (depth[-1] - mid[-1] if n > 1 else 0.5),
    ]
    edge_idx = np.minimum(np.arange(n_blocks + 1) * block, n)
    y_edges = edges_full[edge_idx]

    size = figsize or (1.2 + 0.7 * len(names), 6.0)
    axes, created = _new_axes(ax, size)
    mpl_colors = import_colors()
    with c.rc_context():
        axes.pcolormesh(
            np.arange(len(names) + 1),
            y_edges,
            condensed.astype(float),
            cmap=mpl_colors.ListedColormap(["#FFFFFF", "#2B2B2B"]),
            vmin=0,
            vmax=1,
            edgecolors="none",
            rasterized=True,
        )
        pct = 100.0 * miss.mean(axis=0)
        labels = [
            f"{nm}\n{p:.1f}%" if show_percent else nm
            for nm, p in zip(names, pct, strict=True)
        ]
        axes.set_xticks(np.arange(len(names)) + 0.5, labels=labels)
        axes.xaxis.tick_top()
        axes.set_ylim(y_edges[-1], y_edges[0])
        axes.set_ylabel(c.depth_label(well.depth_unit))
        axes.set_title(
            "Missing data (dark = missing)", pad=28 if show_percent else 18, fontsize=9
        )
    axes.set_gid("missing")
    _finish(axes, created)
    return axes


def import_colors() -> Any:
    """Return :mod:`matplotlib.colors` (lazy import)."""
    from geomatrix.utils.optional import import_optional

    return import_optional("matplotlib.colors", "visualization")


# ------------------------------------------------------------------- QC report
def plot_qc_report(
    report: WellQCReport, *, figsize: tuple[float, float] | None = None
) -> Figure:
    """Draw a one-page visual summary of a :class:`~geomatrix.well.WellQCReport`.

    Left: percentage missing per curve (with the report's warning threshold).
    Middle: counts of problem samples per curve (infinite, unconverted null value,
    out of range, flagged outliers). Right/bottom: the list of findings, coloured by
    severity. The title states PASSED or FAILED.

    Parameters
    ----------
    report : WellQCReport
        Report to draw (see :meth:`geomatrix.well.Well.qc_report`).
    figsize : tuple of float, optional
        Figure size in inches.

    Returns
    -------
    matplotlib.figure.Figure
        Figure with axes ``gid`` ``"qc:missing"``, ``"qc:problems"`` and
        ``"qc:issues"``.
    """
    plt = c.pyplot()
    curves = report.curves
    n = len(curves)
    size = figsize or (11.0, max(4.5, 1.2 + 0.45 * max(n, 6)))
    with c.rc_context():
        fig, (ax1, ax2, ax3) = plt.subplots(
            1, 3, figsize=size, gridspec_kw={"width_ratios": [1.0, 1.1, 1.6]}
        )
        ax1.set_gid("qc:missing")
        ax2.set_gid("qc:problems")
        ax3.set_gid("qc:issues")
        status = "PASSED" if report.passed else "FAILED"
        fig.suptitle(
            f"QC report: {report.well['name']} - {status} "
            f"({len(report.errors)} error(s), {len(report.warnings)} warning(s))",
            fontweight="bold",
            color="#1B7F3B" if report.passed else "#B3261E",
        )
        y = np.arange(n)
        if n:
            ax1.barh(y, curves["pct_missing"].fillna(0.0).to_numpy(), color="#56B4E9")
            ax1.axvline(
                report.settings["missing_warn_pct"],
                color="#D55E00",
                linestyle="--",
                linewidth=1,
                label="warning level",
            )
            ax1.set_yticks(y, labels=list(curves.index))
            ax1.invert_yaxis()
            ax1.set_xlim(0, 100)
            ax1.legend(loc="lower right", frameon=False)
            problem_cols = ("n_inf", "n_null_value", "n_out_of_range", "n_outliers")
            has_problems = bool(curves[list(problem_cols)].to_numpy().sum())
            width = 0.2
            for k, (col, label, colr) in enumerate(
                (
                    ("n_inf", "infinite", "#D55E00"),
                    ("n_null_value", "null value kept", "#CC79A7"),
                    ("n_out_of_range", "out of range", "#E69F00"),
                    ("n_outliers", "outliers", "#009E73"),
                )
            ):
                ax2.barh(
                    y + (k - 1.5) * width,
                    curves[col].to_numpy(),
                    height=width,
                    color=colr,
                    label=label,
                )
            ax2.set_yticks(y, labels=list(curves.index))
            ax2.invert_yaxis()
            if has_problems:
                ax2.set_xscale("symlog", linthresh=1)
                ax2.set_xlim(left=0)
                ax2.legend(loc="lower right", frameon=False)
            else:
                ax2.set_xlim(0, 1)
                ax2.set_xticks([])
                _no_data(ax2, "no problem samples found")
        else:
            _no_data(ax1, "no curves")
            _no_data(ax2, "no curves")
        ax1.set_xlabel("Missing samples [%]")
        ax2.set_xlabel("Problem samples [count]")
        ax1.grid(True, axis="x")
        ax2.grid(True, axis="x")

        ax3.axis("off")
        ax3.set_title("Findings", loc="left", fontsize=9)
        colors = {"error": "#B3261E", "warning": "#B26A00", "info": "#4A4A4A"}
        if report.issues:
            lines = [
                (
                    f"[{i.severity}] {i.code}"
                    + (f" ({i.curve})" if i.curve else "")
                    + f": {i.message}",
                    colors[i.severity],
                )
                for i in report.issues[:18]
            ]
            if len(report.issues) > 18:
                lines.append((f"... and {len(report.issues) - 18} more", "#4A4A4A"))
            for k, (text, col) in enumerate(lines):
                ax3.text(
                    0.0,
                    1.0 - 0.052 * k,
                    _wrap(text, 62),
                    transform=ax3.transAxes,
                    va="top",
                    fontsize=7.5,
                    color=col,
                )
        else:
            ax3.text(
                0.0,
                0.95,
                "No findings.",
                transform=ax3.transAxes,
                va="top",
                color="#1B7F3B",
            )
        fig.tight_layout(rect=(0, 0, 1, 0.94))
    return fig  # type: ignore[no-any-return]


def _wrap(text: str, width: int) -> str:
    import textwrap

    return "\n".join(textwrap.wrap(text, width, subsequent_indent="    ")[:2])


# -------------------------------------------------------------- well comparison
def plot_well_comparison(
    wells: WellCollection | Iterable[Well],
    curve: str,
    *,
    overlay: bool = False,
    depth_range: tuple[float, float] | None = None,
    shared_limits: bool = True,
    scale: str = "auto",
    missing: Literal["raise", "skip"] = "raise",
    colors: Sequence[str] | None = None,
    figsize: tuple[float, float] | None = None,
) -> Figure:
    """Compare one curve across several wells on a common depth axis.

    Parameters
    ----------
    wells : WellCollection or iterable of Well
        Wells to compare. They must share one depth unit (convert with
        :meth:`~geomatrix.well.Well.to_depth_unit` otherwise).
    curve : str
        Curve to compare.
    overlay : bool, optional
        ``False`` (default): one track per well, side by side, with a shared depth
        axis. ``True``: all wells on one axes, one line per well, with a legend.
    depth_range : tuple of float, optional
        ``(top, base)`` window; default is the union of the wells' extents.
    shared_limits : bool, optional
        Use the same value limits in every track (default), so amplitudes are
        directly comparable.
    scale : {"linear", "log", "auto"}, optional
        Value-axis scale.
    missing : {"raise", "skip"}, optional
        What to do with wells that lack the curve.
    colors : sequence of str, optional
        Colours per well (default: colour-blind-safe palette).
    figsize : tuple of float, optional
        Figure size in inches.

    Returns
    -------
    matplotlib.figure.Figure
        Figure; axes have ``gid`` ``"compare:<well>"`` (``"compare:overlay"`` when
        overlaid).

    Raises
    ------
    CurveNotFoundError
        If a well lacks the curve and ``missing="raise"``.
    WellDataError
        If the wells use different depth units or none can be plotted.
    """
    items = list(wells)
    if missing not in ("raise", "skip"):
        msg = "missing must be 'raise' or 'skip'."
        raise ValueError(msg)
    usable: list[Well] = []
    for w in items:
        if curve in w:
            usable.append(w)
        elif missing == "raise":
            msg = f"Curve {curve!r} not found in well {w.name!r}."
            raise CurveNotFoundError(msg)
    if not usable:
        msg = f"No well has the curve {curve!r}."
        raise WellDataError(msg)
    units = {w.depth_unit for w in usable}
    if len(units) > 1:
        msg = f"Wells use different depth units {sorted(units)}; convert them first."
        raise WellDataError(msg)

    tops = [w.top for w in usable if w.n_samples]
    bases = [w.base for w in usable if w.n_samples]
    top, base = (
        depth_range
        if depth_range is not None
        else (min(tops), max(bases))
        if tops
        else (0.0, 1.0)
    )
    top, base = c.depth_window(np.array([top, base]), None, None)

    # common value limits / scale across wells
    pooled = np.concatenate(
        [np.asarray(w.get_curve(curve).to_numpy(), dtype=np.float64) for w in usable]
    )
    resolved = c.resolve_scale(scale, curve, pooled)
    drawn_pool = np.where(pooled > 0, pooled, np.nan) if resolved == "log" else pooled
    common = c.auto_limits(drawn_pool, resolved)
    palette = list(colors) if colors else list(c.DEFAULT_COLORS)
    plt = c.pyplot()
    n = len(usable)
    unit = usable[0].get_curve_info(curve).unit
    dlabel = c.depth_label(usable[0].depth_unit)

    def _draw(ax: Any, w: Well, color: str, limits: c.Limits | None) -> None:
        depth = np.asarray(w.depth)
        vals = np.asarray(w.get_curve(curve).to_numpy(), dtype=np.float64)
        d, v = c.plot_slice(depth, vals, top, base)
        if resolved == "log":
            v = np.where(v > 0, v, np.nan)
        ax.plot(v, d, color=color, linewidth=1.0, label=w.name)
        if limits is not None:
            ax.set_xlim(*limits)

    with c.rc_context():
        if overlay:
            size = figsize or (4.5, 8.0)
            fig, ax = plt.subplots(figsize=size)
            ax.set_gid("compare:overlay")
            ax.set_xscale(resolved)
            for i, w in enumerate(usable):
                _draw(ax, w, palette[i % len(palette)], None)
            ax.set_xlim(*common)
            if resolved == "log":
                c.format_log_axis(ax.xaxis)
            ax.set_ylim(base, top)
            ax.set_xlabel(c.curve_label(curve, unit))
            ax.set_ylabel(dlabel)
            ax.xaxis.set_label_position("top")
            ax.xaxis.tick_top()
            ax.grid(True)
            ax.legend(loc="lower right", frameon=False)
        else:
            size = figsize or (1.0 + 1.9 * n, 8.0)
            fig, axes = plt.subplots(
                1,
                n,
                sharey=True,
                figsize=size,
                squeeze=False,
                gridspec_kw={"wspace": 0.0},
            )
            for i, (ax, w) in enumerate(zip(axes[0], usable, strict=True)):
                ax.set_gid(f"compare:{w.name}")
                ax.set_xscale(resolved)
                own = None
                if not shared_limits:
                    _, v_ = c.plot_slice(
                        np.asarray(w.depth),
                        np.asarray(w.get_curve(curve).to_numpy(), dtype=np.float64),
                        top,
                        base,
                    )
                    own = c.auto_limits(
                        np.where(v_ > 0, v_, np.nan) if resolved == "log" else v_,
                        resolved,
                    )
                _draw(ax, w, palette[i % len(palette)], own or common)
                if resolved == "log":
                    c.format_log_axis(ax.xaxis)
                else:
                    c.prune_edge_ticks(ax.xaxis)
                ax.set_xlabel(
                    f"{w.name}\n{c.curve_label(curve, unit)}",
                    color=palette[i % len(palette)],
                    fontsize=8,
                )
                ax.xaxis.set_label_position("top")
                ax.xaxis.tick_top()
                ax.grid(True)
                if i > 0:
                    ax.tick_params(axis="y", labelleft=False)
            axes[0][0].set_ylim(base, top)
            axes[0][0].set_ylabel(dlabel)
            fig.subplots_adjust(left=0.9 / size[0], right=0.98, top=0.86, bottom=0.06)
        fig.suptitle(f"{curve}: well comparison", fontweight="bold")
    return fig  # type: ignore[no-any-return]

"""Multi-track well-log display.

:class:`WellLogPlot` lays out one or more *tracks* side by side against a shared,
downward-increasing depth axis. Each track holds one or more curves; curves that
share a track keep their own scale (stacked headers), as on a conventional log
print.

Conventions
-----------
* Depth increases downward and is **identical for every track** (shared y axis).
* Missing samples (``NaN``) break the line; optional grey hatching marks depth
  intervals where *every* curve of a track is missing.
* ``scale="auto"`` uses a logarithmic axis for resistivity curves (recognised
  mnemonics) whose valid values are all positive; non-positive values are never
  drawn on a log axis.
* Reversed limits, e.g. ``limits=(0.45, -0.15)``, draw the axis right-to-left,
  the usual convention for neutron porosity over density.
* Plotting never modifies the well; sorting for display happens on copies.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal, cast

import numpy as np
from numpy.typing import NDArray

from geomatrix.utils.optional import import_optional
from geomatrix.well.models import Well
from geomatrix.well.qc.ranges import curve_family
from geomatrix.well.visualization import _common as c

if TYPE_CHECKING:
    from matplotlib.figure import Figure

Fill = Literal["left", "right"]


@dataclass(frozen=True)
class TrackSpec:
    """Resolved description of one track of a :class:`WellLogPlot`.

    All per-curve dictionaries are keyed by curve name.
    """

    curves: tuple[str, ...]
    width: float
    colors: dict[str, str]
    limits: dict[str, c.Limits | None]
    scales: dict[str, str]
    linestyles: dict[str, str]
    linewidths: dict[str, float]
    fills: dict[str, str | None]
    grid: bool
    show_missing: bool


def save_figure(
    fig: Figure,
    path: str | Path,
    *,
    dpi: int | None = None,
    overwrite: bool = False,
    **kwargs: Any,
) -> Path:
    """Save a Matplotlib figure; refuses to overwrite unless asked.

    Parameters
    ----------
    fig : matplotlib.figure.Figure
        Figure to save.
    path : str or pathlib.Path
        Destination; the extension selects the format (``png``, ``pdf``, ``svg``,
        ``jpg``...).
    dpi : int, optional
        Resolution for raster formats (default: 300).
    overwrite : bool, optional
        Replace an existing file.
    **kwargs
        Passed to :meth:`matplotlib.figure.Figure.savefig`.

    Returns
    -------
    pathlib.Path
        The written path.

    Raises
    ------
    FileExistsError
        If the file exists and ``overwrite`` is ``False``.
    ValueError
        If the extension is not a format Matplotlib can write.
    """
    target = Path(path)
    supported = set(fig.canvas.get_supported_filetypes())
    ext = target.suffix.lstrip(".").lower()
    if ext not in supported:
        msg = (
            f"Cannot save to '.{ext}': supported formats are {sorted(supported)}. "
            "Use an extension such as .png, .pdf or .svg."
        )
        raise ValueError(msg)
    if target.exists() and not overwrite:
        msg = f"{target} already exists; pass overwrite=True to replace it."
        raise FileExistsError(msg)
    fig.savefig(target, dpi=300 if dpi is None else dpi, **kwargs)
    return target


class WellLogPlot:
    """Build a publication-quality multi-track log display of a well.

    Parameters
    ----------
    well : Well
        Well to display (never modified).
    depth_range : tuple of float, optional
        ``(top, base)`` window in the well's depth unit. Default: the whole well.
    title : str, optional
        Figure title (default: the well name).
    figsize : tuple of float, optional
        Figure size in inches. By default the width follows the track widths and
        the height is *height*.
    track_width : float, optional
        Width in inches of a track of relative width 1 (default 1.7).
    height : float, optional
        Figure height in inches when *figsize* is not given (default 9).
    show_missing : bool, optional
        Default for hatching depth intervals where all curves of a track are
        missing (can be overridden per track).
    rc : mapping, optional
        Matplotlib rc overrides applied on top of the publication style.

    Raises
    ------
    ValueError
        If the well is empty and no ``depth_range`` is given, or the depth range
        is invalid.

    Examples
    --------
    >>> import numpy as np
    >>> from geomatrix.well import Well
    >>> w = Well("W", np.arange(10.0), {"GR": np.linspace(20, 120, 10)})
    >>> plot = WellLogPlot(w)
    >>> plot.add_track("GR", color="green").n_tracks
    1
    """

    def __init__(
        self,
        well: Well,
        *,
        depth_range: tuple[float, float] | None = None,
        title: str | None = None,
        figsize: tuple[float, float] | None = None,
        track_width: float = 1.7,
        height: float = 9.0,
        show_missing: bool = True,
        rc: Mapping[str, Any] | None = None,
    ) -> None:
        top, base = (None, None) if depth_range is None else depth_range
        self._window = c.depth_window(np.asarray(well.depth), top, base)
        if track_width <= 0 or height <= 0:
            msg = "track_width and height must be positive."
            raise ValueError(msg)
        self._well = well
        self._title = title
        self._figsize = figsize
        self._track_width = float(track_width)
        self._height = float(height)
        self._show_missing = show_missing
        self._rc = dict(rc) if rc else None
        self._tracks: list[TrackSpec] = []

    # ------------------------------------------------------------- properties
    @property
    def well(self) -> Well:
        """The displayed well."""
        return self._well

    @property
    def tracks(self) -> tuple[TrackSpec, ...]:
        """The tracks added so far."""
        return tuple(self._tracks)

    @property
    def n_tracks(self) -> int:
        """Number of tracks."""
        return len(self._tracks)

    @property
    def depth_range(self) -> tuple[float, float]:
        """The ``(top, base)`` depth window being displayed."""
        return self._window

    @property
    def title(self) -> str:
        """Figure title."""
        return self._title if self._title is not None else self._well.name

    def __repr__(self) -> str:
        """Return a short description."""
        layout = " | ".join("+".join(t.curves) for t in self._tracks) or "<no tracks>"
        top, base = self._window
        return (
            f"WellLogPlot(well={self._well.name!r}, depth={top:g}-{base:g}, "
            f"tracks=[{layout}])"
        )

    def set_depth_range(self, top: float | None, base: float | None) -> WellLogPlot:
        """Change the displayed depth window (``None`` = well extent). Chainable."""
        self._window = c.depth_window(np.asarray(self._well.depth), top, base)
        return self

    # ------------------------------------------------------------- composition
    def add_track(
        self,
        *curves: str,
        width: float = 1.0,
        color: str | Sequence[str] | Mapping[str, str] | None = None,
        limits: c.Limits | Mapping[str, c.Limits] | None = None,
        scale: str | Mapping[str, str] = "auto",
        linestyle: str | Sequence[str] | Mapping[str, str] | None = None,
        linewidth: float | Mapping[str, float] = 1.0,
        fill: Fill | Mapping[str, Fill] | None = None,
        grid: bool = True,
        show_missing: bool | None = None,
    ) -> WellLogPlot:
        """Add a track holding one or more curves. Chainable.

        Parameters
        ----------
        *curves : str
            Curve names (at least one). Several curves share the track; each
            keeps its own scale and header.
        width : float, optional
            Relative track width (default 1).
        color : str, sequence of str or mapping, optional
            One colour for all curves, one per curve, or ``{curve: colour}``.
            Defaults follow log conventions (GR green, RHOB red, NPHI dashed blue,
            ...) or a colour-blind-safe palette.
        limits : (low, high) or mapping, optional
            Axis limits, for all curves or ``{curve: (low, high)}``. Pass them
            reversed, e.g. ``(0.45, -0.15)``, to draw right-to-left. Default:
            data range plus padding within the depth window.
        scale : {"linear", "log", "auto"} or mapping, optional
            Axis scale per curve (see the module notes for ``"auto"``).
        linestyle : str, sequence of str or mapping, optional
            Matplotlib line style(s).
        linewidth : float or mapping, optional
            Line width(s) in points.
        fill : {"left", "right"} or mapping, optional
            Shade between the curve and the left/right edge of its axis (useful
            for sand/shale shading of gamma ray).
        grid : bool, optional
            Draw a light grid.
        show_missing : bool, optional
            Hatch depth intervals where every curve of this track is missing
            (default: the plot-level setting).

        Returns
        -------
        WellLogPlot
            ``self``.

        Raises
        ------
        ValueError
            If no curve is given, a curve is repeated, or an argument is invalid.
        CurveNotFoundError
            If a curve does not exist in the well.

        Examples
        --------
        >>> import numpy as np
        >>> from geomatrix.well import Well
        >>> w = Well("W", np.arange(5.0), {"A": np.arange(5.0), "B": np.arange(5.0)})
        >>> lims = {"A": (0, 5), "B": (5, 0)}
        >>> WellLogPlot(w).add_track("A", "B", limits=lims).n_tracks
        1
        """
        if not curves:
            msg = "A track needs at least one curve."
            raise ValueError(msg)
        if len(set(curves)) != len(curves):
            msg = f"A curve appears more than once in the track: {list(curves)}."
            raise ValueError(msg)
        if width <= 0:
            msg = f"width must be positive, got {width}."
            raise ValueError(msg)
        for name in curves:
            if name not in self._well:
                self._well.get_curve_info(name)  # raises CurveNotFoundError

        names = tuple(curves)
        colors_in = c.per_curve(color, names, "color")
        limits_in = c.per_curve(limits, names, "limits", is_pair=True)
        scale_in = c.per_curve(scale, names, "scale")
        style_in = c.per_curve(linestyle, names, "linestyle")
        lw_in = c.per_curve(
            None if isinstance(linewidth, int | float) else linewidth,
            names,
            "linewidth",
        )
        fill_in = c.per_curve(fill, names, "fill")
        for fname, f in fill_in.items():
            if f not in (None, "left", "right"):
                msg = f"fill for {fname!r} must be 'left', 'right' or None, got {f!r}."
                raise ValueError(msg)

        resolved_limits: dict[str, c.Limits | None] = {}
        for name, lim in limits_in.items():
            if lim is None:
                resolved_limits[name] = None
                continue
            lo, hi = float(lim[0]), float(lim[1])
            if lo == hi or not (np.isfinite(lo) and np.isfinite(hi)):
                msg = f"limits for {name!r} must be two different finite numbers."
                raise ValueError(msg)
            resolved_limits[name] = (lo, hi)

        spec = TrackSpec(
            curves=names,
            width=float(width),
            colors={
                n: colors_in[n] or c.default_color(i, n) for i, n in enumerate(names)
            },
            limits=resolved_limits,
            scales={n: str(scale_in[n]) for n in names},
            linestyles={n: style_in[n] or c.default_linestyle(n) for n in names},
            linewidths={
                n: float(
                    linewidth if isinstance(linewidth, int | float) else lw_in[n] or 1.0
                )
                for n in names
            },
            fills={n: fill_in[n] for n in names},
            grid=grid,
            show_missing=self._show_missing if show_missing is None else show_missing,
        )
        for n in names:  # validate scales now, not at draw time
            c.resolve_scale(spec.scales[n], n, np.array([1.0]))
        self._tracks.append(spec)
        return self

    @classmethod
    def quick(
        cls,
        well: Well,
        *,
        max_tracks: int = 8,
        depth_range: tuple[float, float] | None = None,
        **kwargs: Any,
    ) -> WellLogPlot:
        """Create a sensible default layout from the curves a well has.

        Recognised families are grouped in the conventional order: ``GR``;
        ``RHOB`` with ``NPHI`` (neutron limits reversed); resistivity; sonic;
        caliper. Every other curve gets its own track, up to *max_tracks*.

        Parameters
        ----------
        well : Well
            Well to display.
        max_tracks : int, optional
            Upper bound on the number of tracks.
        depth_range : tuple of float, optional
            ``(top, base)`` window.
        **kwargs
            Passed to the constructor.

        Raises
        ------
        ValueError
            If the well has no curves.
        """
        if not well.curves:
            msg = "The well has no curves to plot."
            raise ValueError(msg)
        fam: dict[str, list[str]] = {}
        for name in well.curves:
            family = curve_family(name)
            if family is not None:
                fam.setdefault(family, []).append(name)

        layout: list[tuple[str, ...]] = []
        if fam.get("GR"):
            layout.append((fam["GR"][0],))
        porosity_pair = (*fam.get("RHOB", [])[:1], *fam.get("NPHI", [])[:1])
        if porosity_pair:
            layout.append(porosity_pair)
        for family in ("RT", "DT", "CALI"):
            if fam.get(family):
                layout.append((fam[family][0],))
        placed = {n for track in layout for n in track}
        layout.extend((n,) for n in well.curves if n not in placed)

        plot = cls(well, depth_range=depth_range, **kwargs)
        for curves in layout[:max_tracks]:
            reversed_limits: dict[str, c.Limits] = {
                n: (0.45, -0.15) for n in curves if curve_family(n) == "NPHI"
            }
            plot.add_track(*curves, limits=reversed_limits or None)
        return plot

    # ---------------------------------------------------------- shared decisions
    def curve_data(
        self, name: str, spec: TrackSpec
    ) -> tuple[NDArray[np.float64], NDArray[np.float64], str, c.Limits]:
        """Return ``(depth, values, scale, limits)`` exactly as they are drawn.

        Depth is sorted ascending and restricted to the displayed window (plus one
        neighbouring sample per side); on a log axis non-positive values are
        replaced by ``NaN``. Both backends use this method, so they always agree.
        """
        top, base = self._window
        depth = np.asarray(self._well.depth)
        values = np.asarray(self._well.get_curve(name).to_numpy(), dtype=np.float64)
        d, v = c.plot_slice(depth, values, top, base)
        scale = c.resolve_scale(spec.scales[name], name, v)
        v_drawn = np.where(v > 0, v, np.nan) if scale == "log" else v
        limits = spec.limits[name]
        if limits is None:
            inside = (d >= top) & (d <= base)
            limits = c.auto_limits(v_drawn[inside] if inside.any() else v_drawn, scale)
        elif scale == "log" and min(limits) <= 0:
            msg = f"Log-scale limits for {name!r} must be positive, got {limits}."
            raise ValueError(msg)
        return d, v_drawn, scale, limits

    def missing_spans(self, spec: TrackSpec) -> list[tuple[float, float]]:
        """Return depth spans (within the window) where the whole track is missing."""
        top, base = self._window
        depth = np.asarray(self._well.depth)
        order = np.argsort(depth, kind="stable")
        d = depth[order]
        all_missing = np.ones(d.size, dtype=bool)
        for name in spec.curves:
            v = np.asarray(self._well.get_curve(name).to_numpy())[order]
            all_missing &= ~np.isfinite(v)
        spans = c.missing_runs(d, all_missing)
        clipped = [
            (max(a, top), min(b, base)) for a, b in spans if b > top and a < base
        ]
        return [(a, b) for a, b in clipped if b > a]

    # ----------------------------------------------------------------- drawing
    def build(self) -> Figure:
        """Draw the display and return a new Matplotlib figure.

        Every call creates a fresh figure (managed by :mod:`matplotlib.pyplot`;
        close it with ``plt.close(fig)`` when done, or use :meth:`save`, which
        closes it for you). Axes carry a ``gid`` of ``"track<j>:<curve>"``.

        Raises
        ------
        ValueError
            If no track was added.
        ImportError
            (:class:`~geomatrix.exceptions.OptionalDependencyError`) If matplotlib
            is not installed.
        """
        if not self._tracks:
            msg = "Add at least one track with add_track() before drawing."
            raise ValueError(msg)
        plt = c.pyplot()
        n = len(self._tracks)
        widths = [t.width for t in self._tracks]
        max_curves = max(len(t.curves) for t in self._tracks)
        left_in, right_in, bottom_in = 1.0, 0.3, 0.4
        header_in = (
            c.HEADER_BASE_IN
            + c.HEADER_STEP_IN * (max_curves - 1)
            + (0.35 if self.title else 0.0)
        )
        fig_w = (
            self._figsize[0]
            if self._figsize
            else left_in + right_in + self._track_width * sum(widths)
        )
        fig_h = self._figsize[1] if self._figsize else self._height
        top, base = self._window

        with c.rc_context(self._rc):
            fig, axes = plt.subplots(
                1,
                n,
                sharey=True,
                figsize=(fig_w, fig_h),
                squeeze=False,
                gridspec_kw={"width_ratios": widths, "wspace": 0.0},
            )
            host_axes = list(axes[0])
            fig.subplots_adjust(
                left=left_in / fig_w,
                right=1.0 - right_in / fig_w,
                top=1.0 - header_in / fig_h,
                bottom=bottom_in / fig_h,
            )
            for j, (ax, spec) in enumerate(zip(host_axes, self._tracks, strict=True)):
                self._draw_track(ax, spec, j)

            host_axes[0].set_ylim(base, top)  # shared by all tracks (and twins)
            host_axes[0].set_ylabel(c.depth_label(self._well.depth_unit))
            for ax in host_axes[1:]:
                ax.tick_params(axis="y", labelleft=False)
            if self.title:
                fig.suptitle(
                    self.title, y=1.0 - 0.08 / fig_h, va="top", fontweight="bold"
                )
        return cast("Figure", fig)

    def _draw_track(self, host: Any, spec: TrackSpec, index: int) -> None:
        host.set_gid(f"track{index}:{spec.curves[0]}")
        top, base = self._window
        if spec.show_missing:
            for lo, hi in self.missing_spans(spec):
                host.axhspan(
                    lo,
                    hi,
                    facecolor="#EFEFEF",
                    edgecolor="#B5B5B5",
                    hatch="////",
                    linewidth=0,
                    zorder=0,
                )
        if spec.grid:
            host.grid(True, which="major", axis="y")
            host.yaxis.set_minor_locator(_minor_locator())
            host.grid(True, which="minor", axis="y", alpha=0.15)

        for k, name in enumerate(spec.curves):
            ax = host if k == 0 else host.twiny()
            ax.set_gid(f"track{index}:{name}")
            d, v, scale, limits = self.curve_data(name, spec)
            color = spec.colors[name]
            if scale == "log":
                ax.set_xscale("log")
                c.format_log_axis(ax.xaxis)
            else:
                c.prune_edge_ticks(ax.xaxis)
            has_data = bool(np.isfinite(v).any())
            ax.plot(
                v,
                d,
                color=color,
                linewidth=spec.linewidths[name],
                linestyle=spec.linestyles[name],
                zorder=3,
            )
            lonely = c.isolated_points(v)
            if lonely.any():  # valid samples between gaps would otherwise be invisible
                ax.plot(
                    v[lonely],
                    d[lonely],
                    linestyle="none",
                    marker="o",
                    markersize=2.5,
                    color=color,
                    zorder=3,
                )
            ax.set_xlim(*limits)
            fill = spec.fills[name]
            if fill is not None and has_data:
                edge = ax.get_xlim()[0 if fill == "left" else 1]
                ax.fill_betweenx(
                    d,
                    edge,
                    v,
                    where=np.isfinite(v),
                    color=color,
                    alpha=0.25,
                    linewidth=0,
                    zorder=2,
                )
            info = self._well.get_curve_info(name)
            ax.set_xlabel(c.curve_label(name, info.unit), color=color, labelpad=3)
            ax.xaxis.set_label_position("top")
            ax.xaxis.set_ticks_position("top")
            ax.tick_params(
                axis="x",
                colors=color,
                top=True,
                labeltop=True,
                bottom=False,
                labelbottom=False,
            )
            ax.spines["top"].set_color(color)
            ax.spines["top"].set_linewidth(1.6)
            if k > 0:
                ax.spines["top"].set_position(("outward", 36 * k))
                for side in ("left", "right", "bottom"):
                    ax.spines[side].set_visible(False)
            if spec.grid and k == 0:
                ax.grid(True, which="major", axis="x")
            if not has_data:
                ax.text(
                    0.5,
                    0.5,
                    "no data",
                    transform=ax.transAxes,
                    ha="center",
                    va="center",
                    color="0.45",
                    rotation=90,
                    fontsize=9,
                )
        # twiny() resets the host's x ticks to the bottom: put them back on top.
        host.xaxis.set_label_position("top")
        host.xaxis.set_ticks_position("top")
        host.tick_params(
            axis="x", top=True, labeltop=True, bottom=False, labelbottom=False
        )
        host.set_ylim(base, top)

    # ------------------------------------------------------------------- output
    def show(self) -> Figure:
        """Draw the display and show it with the active Matplotlib backend.

        Returns
        -------
        matplotlib.figure.Figure
            The displayed figure.
        """
        fig = self.build()
        c.pyplot().show()
        return fig

    def save(
        self,
        path: str | Path,
        *,
        dpi: int | None = None,
        overwrite: bool = False,
        **kwargs: Any,
    ) -> Path:
        """Render and save the display, then release the figure.

        The extension selects the format. ``.html`` writes an interactive Plotly
        page (requires plotly); every other extension uses Matplotlib
        (``png``, ``pdf``, ``svg``...; see :func:`save_figure`).

        Parameters
        ----------
        path : str or pathlib.Path
            Destination file.
        dpi : int, optional
            Raster resolution (default 300); ignored for vector formats and HTML.
        overwrite : bool, optional
            Replace an existing file (default: refuse).
        **kwargs
            Passed to ``Figure.savefig`` (Matplotlib) or ``write_html`` (Plotly).

        Returns
        -------
        pathlib.Path
            The written file.

        Raises
        ------
        FileExistsError
            If the file exists and ``overwrite`` is ``False``.
        ValueError
            If the format is not supported or no track was added.
        """
        target = Path(path)
        if target.suffix.lower() == ".html":
            if target.exists() and not overwrite:
                msg = f"{target} already exists; pass overwrite=True to replace it."
                raise FileExistsError(msg)
            self.to_plotly().write_html(str(target), **kwargs)
            return target
        fig = self.build()
        try:
            return save_figure(fig, target, dpi=dpi, overwrite=overwrite, **kwargs)
        finally:
            c.pyplot().close(fig)

    def to_plotly(self) -> Any:
        """Return the same display as an interactive :mod:`plotly` figure.

        Tracks, curve colours, limits, scales and the shared depth axis follow
        the Matplotlib rendering (both use :meth:`curve_data`). Interactivity is
        optional: Plotly is only imported here.

        Returns
        -------
        plotly.graph_objects.Figure
            Figure; call ``.show()`` or ``.write_html(path)``.

        Raises
        ------
        OptionalDependencyError
            If plotly is not installed.
        ValueError
            If no track was added.
        """
        from geomatrix.well.visualization.interactive import build_plotly_figure

        return build_plotly_figure(self)


def _minor_locator() -> Any:
    ticker = import_optional("matplotlib.ticker", "visualization")
    return ticker.AutoMinorLocator(5)


__all__ = ["TrackSpec", "WellLogPlot", "save_figure"]

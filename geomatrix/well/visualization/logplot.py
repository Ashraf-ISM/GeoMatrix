"""Multi-track well-log display.

:class:`WellLogPlot` lays out one or more *tracks* side by side against a shared,
downward-increasing depth axis. Each track holds one or more curves (with
stacked headers), or discrete lithology/facies blocks
(:meth:`WellLogPlot.add_facies_track`).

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
* Crossover shading (:meth:`WellLogPlot.add_crossover`) normalises both curves
  into visual track coordinates ``[0, 1]`` so gas/shale crossovers across
  different, reversed, or logarithmic scales are exact.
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
from geomatrix.well.tops import FormationTop
from geomatrix.well.visualization import _common as c

if TYPE_CHECKING:
    from matplotlib.figure import Figure

Fill = Literal["left", "right"]
FillMode = Literal["left", "right", "cutoff", "cmap"]
TemplateName = Literal["triple_combo", "quad_combo", "qc", "basic"]

#: Built-in multi-track templates supported by :meth:`WellLogPlot.template`.
TEMPLATES: tuple[str, ...] = ("triple_combo", "quad_combo", "qc", "basic")


@dataclass(frozen=True)
class FillSpec:
    """Configurable curve fill for a track of :class:`WellLogPlot`.

    Attributes
    ----------
    mode : {"left", "right", "cutoff", "cmap"}
        * ``"left"`` / ``"right"``: solid fill between curve and track edge.
        * ``"cutoff"``: two-colour fill around *cutoff* (*color_low* where
          ``v < cutoff`` and *color_high* where ``v >= cutoff``).
        * ``"cmap"``: continuous colormap fill between curve and *side*
          (classic sand-to-shale gamma ray shading).
    cutoff : float or None, optional
        Required when ``mode="cutoff"``.
    color : str or None, optional
        Override colour for ``"left"`` / ``"right"`` modes (defaults to curve colour).
    color_low, color_high : str, optional
        Colours below/above *cutoff* for ``mode="cutoff"``.
    cmap : str, optional
        Matplotlib colormap name for ``mode="cmap"``.
    side : {"left", "right"}, optional
        Track edge toward which ``mode="cmap"`` fills.
    alpha : float, optional
        Fill opacity in ``(0, 1]``.
    """

    mode: FillMode = "left"
    cutoff: float | None = None
    color: str | None = None
    color_low: str = "#F4D03F"
    color_high: str = "#8C9A8E"
    cmap: str = "YlOrBr_r"
    side: Fill = "left"
    alpha: float = 0.35

    def __post_init__(self) -> None:
        """Validate fill parameters."""
        if self.mode not in ("left", "right", "cutoff", "cmap"):
            msg = (
                "FillSpec mode must be 'left', 'right', 'cutoff' or 'cmap', "
                f"got {self.mode!r}."
            )
            raise ValueError(msg)
        if self.side not in ("left", "right"):
            msg = f"FillSpec side must be 'left' or 'right', got {self.side!r}."
            raise ValueError(msg)
        if not (0.0 < self.alpha <= 1.0):
            msg = f"FillSpec alpha must be in (0, 1], got {self.alpha!r}."
            raise ValueError(msg)
        if self.mode == "cutoff":
            if self.cutoff is None or not np.isfinite(self.cutoff):
                msg = "FillSpec with mode='cutoff' requires a finite cutoff value."
                raise ValueError(msg)


@dataclass(frozen=True)
class TrackSpec:
    """Resolved description of one curve track of a :class:`WellLogPlot`.

    All per-curve dictionaries are keyed by curve name.
    """

    curves: tuple[str, ...]
    width: float
    colors: dict[str, str]
    limits: dict[str, c.Limits | None]
    scales: dict[str, str]
    linestyles: dict[str, str]
    linewidths: dict[str, float]
    fills: dict[str, str | FillSpec | None]
    grid: bool
    show_missing: bool


@dataclass(frozen=True)
class FaciesTrackSpec:
    """Resolved description of a discrete lithology / facies track."""

    curve: str
    width: float
    classes: dict[int, str]
    colors: dict[int, str]
    hatches: dict[int, str]
    label: str
    show_legend: bool
    show_missing: bool

    @property
    def curves(self) -> tuple[str, ...]:
        """Single-element tuple with :attr:`curve` (matches :class:`TrackSpec`)."""
        return (self.curve,)


@dataclass(frozen=True)
class CrossoverSpec:
    """Shading between two curves sharing a track in visual track coordinates.

    Attributes
    ----------
    track : int
        Zero-based track index.
    curve_a, curve_b : str
        Two distinct curves belonging to *track*.
    color_a_left : str or None
        Fill colour where *curve_a* plots visually to the **left** of *curve_b*
        (e.g. yellow gas crossover when ``RHOB`` is left of reversed ``NPHI``).
    color_b_left : str or None
        Fill colour where *curve_b* plots visually to the **left** of *curve_a*
        (e.g. grey shale separation when reversed ``NPHI`` is left of ``RHOB``).
    alpha : float
        Fill opacity.
    label_a_left, label_b_left : str or None
        Optional labels describing the two crossover regions.
    """

    track: int
    curve_a: str
    curve_b: str
    color_a_left: str | None = "#F4D03F"
    color_b_left: str | None = "#95A5A6"
    alpha: float = 0.45
    label_a_left: str | None = None
    label_b_left: str | None = None


@dataclass(frozen=True)
class ZoneSpec:
    """A highlighted depth interval drawn across every track."""

    top: float
    base: float
    label: str = ""
    color: str = "#F9E79F"
    alpha: float = 0.22


@dataclass(frozen=True)
class TopOverlaySpec:
    """Configuration for formation-top marker lines across every track."""

    tops: tuple[FormationTop, ...]
    color: str | None = None
    linestyle: str = "--"
    linewidth: float = 0.9
    show_depth: bool = True
    fontsize: float = 8.0


@dataclass(frozen=True)
class ReferenceLineSpec:
    """A vertical baseline / cutoff line drawn on one track."""

    track: int
    value: float
    curve: str | None = None
    color: str = "#555555"
    linestyle: str = ":"
    linewidth: float = 0.9
    label: str | None = None


AnyTrackSpec = TrackSpec | FaciesTrackSpec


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
    theme : {"publication", "presentation", "dark", "high_contrast"}, optional
        Named visual theme (default ``"publication"``).
    depth_track : bool, optional
        When ``True``, add a dedicated bordered depth column on the left with
        centred depth labels (conventional log-print style).
    show_header : bool, optional
        When ``True``, draw a structured well-header summary bar above the
        tracks (well name, header metadata if available, depth range, step).
    rc : mapping, optional
        Matplotlib rc overrides applied on top of *theme*.

    Raises
    ------
    ValueError
        If the well is empty and no ``depth_range`` is given, the depth range
        is invalid, or *theme* is unknown.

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
        theme: str = "publication",
        depth_track: bool = False,
        show_header: bool = False,
        rc: Mapping[str, Any] | None = None,
    ) -> None:
        top, base = (None, None) if depth_range is None else depth_range
        self._window = c.depth_window(np.asarray(well.depth), top, base)
        if track_width <= 0 or height <= 0:
            msg = "track_width and height must be positive."
            raise ValueError(msg)
        c.resolve_theme(theme)  # validate eagerly
        self._well = well
        self._title = title
        self._figsize = figsize
        self._track_width = float(track_width)
        self._height = float(height)
        self._show_missing = show_missing
        self._theme = theme
        self._depth_track = bool(depth_track)
        self._show_header = bool(show_header)
        self._rc = dict(rc) if rc else None
        self._tracks: list[AnyTrackSpec] = []
        self._crossovers: list[CrossoverSpec] = []
        self._zones: list[ZoneSpec] = []
        self._top_overlays: list[TopOverlaySpec] = []
        self._reference_lines: list[ReferenceLineSpec] = []

    # ------------------------------------------------------------- properties
    @property
    def well(self) -> Well:
        """The displayed well."""
        return self._well

    @property
    def tracks(self) -> tuple[AnyTrackSpec, ...]:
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

    @property
    def theme(self) -> str:
        """Active theme name."""
        return self._theme

    @property
    def depth_track(self) -> bool:
        """Whether a dedicated bordered depth track is drawn."""
        return self._depth_track

    @property
    def show_header(self) -> bool:
        """Whether a structured well-header bar is drawn."""
        return self._show_header

    @property
    def crossovers(self) -> tuple[CrossoverSpec, ...]:
        """Configured curve crossover shadings."""
        return tuple(self._crossovers)

    @property
    def zones(self) -> tuple[ZoneSpec, ...]:
        """Configured highlighted depth zones."""
        return tuple(self._zones)

    @property
    def top_overlays(self) -> tuple[TopOverlaySpec, ...]:
        """Configured formation-top overlays."""
        return tuple(self._top_overlays)

    @property
    def reference_lines(self) -> tuple[ReferenceLineSpec, ...]:
        """Configured vertical reference lines."""
        return tuple(self._reference_lines)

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
        fill: Fill | FillSpec | Mapping[str, Fill | FillSpec] | None = None,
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
        fill : {"left", "right"} or FillSpec or mapping, optional
            Shade between the curve and an axis edge, around a cutoff, or using a
            continuous colormap (via :class:`FillSpec`).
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
            if f not in (None, "left", "right") and not isinstance(f, FillSpec):
                msg = (
                    f"fill for {fname!r} must be 'left', 'right', FillSpec or None, "
                    f"got {f!r}."
                )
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
                n: colors_in[n] or self._theme_default_color(i, n)
                for i, n in enumerate(names)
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

    def _theme_default_color(self, index: int, curve: str) -> str:
        col = c.default_color(index, curve)
        if self._theme == "dark" and col.upper() == "#000000":
            return "#E8EEF5"
        return col

    def add_facies_track(
        self,
        curve: str,
        *,
        classes: Mapping[int, str] | None = None,
        colors: Mapping[int, str] | None = None,
        hatches: Mapping[int, str] | None = None,
        width: float = 0.6,
        label: str | None = None,
        show_legend: bool = True,
        show_missing: bool | None = None,
    ) -> WellLogPlot:
        """Add a discrete lithology / electrofacies / flag track. Chainable.

        Parameters
        ----------
        curve : str
            Discrete integer/numeric curve in the well.
        classes : mapping of int to str, optional
            Human-readable labels per code (default: auto-discovered from data).
        colors : mapping of int to str, optional
            Fill colour per code (default: geological/colour-blind-safe cycle).
        hatches : mapping of int to str, optional
            Optional Matplotlib hatch pattern per code (e.g. ``{0: "--", 1: ".."}``).
        width : float, optional
            Relative track width (default 0.6).
        label : str, optional
            Track header title (default: *curve*).
        show_legend : bool, optional
            Show a legend bar for the facies classes below the tracks.
        show_missing : bool, optional
            Hatch intervals where *curve* is missing (default: plot setting).

        Raises
        ------
        CurveNotFoundError
            If *curve* does not exist in the well.
        ValueError
            If *width* <= 0.
        """
        if width <= 0:
            msg = f"width must be positive, got {width}."
            raise ValueError(msg)
        self._well.get_curve_info(curve)

        arr = np.asarray(self._well.get_curve(curve).to_numpy(), dtype=np.float64)
        finite = arr[np.isfinite(arr)]
        discovered = sorted({int(v) for v in np.rint(finite)})
        all_codes = sorted(
            set(discovered)
            | set(classes or {})
            | set(colors or {})
            | set(hatches or {})
        )

        resolved_classes = {
            code: (classes[code] if classes and code in classes else f"Class {code}")
            for code in all_codes
        }
        resolved_colors = {
            code: (
                colors[code]
                if colors and code in colors
                else c.DEFAULT_FACIES_COLORS[i % len(c.DEFAULT_FACIES_COLORS)]
            )
            for i, code in enumerate(all_codes)
        }
        resolved_hatches = {
            code: (hatches[code] if hatches and code in hatches else "")
            for code in all_codes
        }

        self._tracks.append(
            FaciesTrackSpec(
                curve=curve,
                width=float(width),
                classes=resolved_classes,
                colors=resolved_colors,
                hatches=resolved_hatches,
                label=curve if label is None else label,
                show_legend=bool(show_legend),
                show_missing=self._show_missing
                if show_missing is None
                else show_missing,
            )
        )
        return self

    def add_crossover(
        self,
        track: int,
        curve_a: str,
        curve_b: str,
        *,
        color_a_left: str | None = "#F4D03F",
        color_b_left: str | None = "#95A5A6",
        alpha: float = 0.45,
        label_a_left: str | None = None,
        label_b_left: str | None = None,
    ) -> WellLogPlot:
        """Shade crossover regions between two curves sharing a track. Chainable.

        Both curves are mapped into normalised track coordinates ``[0, 1]``
        (handling different units, reversed axes such as ``NPHI (0.45, -0.15)``,
        and logarithmic axes).

        * Regions where *curve_a* plots visually to the **left** of *curve_b*
          (``u_a < u_b``) are shaded with *color_a_left* (for example yellow gas
          crossover when ``RHOB`` is left of reversed ``NPHI``).
        * Regions where *curve_b* plots visually to the **left** of *curve_a*
          (``u_b < u_a``) are shaded with *color_b_left* (for example grey shale
          effect when reversed ``NPHI`` is left of ``RHOB``).

        Set either colour to ``None`` to shade only one side.

        Raises
        ------
        ValueError
            If *track* is out of range, is not a curve track, or does not contain
            two distinct curves *curve_a* and *curve_b*.
        """
        idx = track if track >= 0 else len(self._tracks) + track
        if not (0 <= idx < len(self._tracks)):
            msg = f"track index {track} out of range (0..{len(self._tracks) - 1})."
            raise ValueError(msg)
        spec = self._tracks[idx]
        if not isinstance(spec, TrackSpec):
            msg = f"Track {track} is a facies track and cannot carry a curve crossover."
            raise ValueError(msg)
        if curve_a == curve_b:
            msg = "curve_a and curve_b must be two different curves."
            raise ValueError(msg)
        for name in (curve_a, curve_b):
            if name not in spec.curves:
                msg = f"Curve {name!r} is not in track {idx} (has {list(spec.curves)})."
                raise ValueError(msg)
        if not (0.0 < alpha <= 1.0):
            msg = f"alpha must be in (0, 1], got {alpha!r}."
            raise ValueError(msg)
        self._crossovers.append(
            CrossoverSpec(
                track=idx,
                curve_a=curve_a,
                curve_b=curve_b,
                color_a_left=color_a_left,
                color_b_left=color_b_left,
                alpha=float(alpha),
                label_a_left=label_a_left,
                label_b_left=label_b_left,
            )
        )
        return self

    def add_tops(
        self,
        tops: Sequence[FormationTop] | None = None,
        *,
        color: str | None = None,
        linestyle: str = "--",
        linewidth: float = 0.9,
        show_depth: bool = True,
        fontsize: float = 8.0,
    ) -> WellLogPlot:
        """Overlay horizontal formation-top lines and labels across every track.

        Parameters
        ----------
        tops : sequence of FormationTop, optional
            Formation tops to draw (default: :attr:`Well.tops`).
        color : str, optional
            Default line/text colour (overridden per top by ``top.color``).
        linestyle, linewidth : optional
            Line styling.
        show_depth : bool, optional
            Append the pick depth to each label (e.g. ``"Tarbert (1845)"``).
        fontsize : float, optional
            Label font size in points.

        Raises
        ------
        ValueError
            If no tops are supplied and ``well.tops`` is empty.
        """
        resolved = tuple(self._well.tops if tops is None else tops)
        if not resolved:
            msg = "No formation tops supplied and well.tops is empty."
            raise ValueError(msg)
        self._top_overlays.append(
            TopOverlaySpec(
                tops=resolved,
                color=color,
                linestyle=linestyle,
                linewidth=float(linewidth),
                show_depth=bool(show_depth),
                fontsize=float(fontsize),
            )
        )
        return self

    def add_zone(
        self,
        top: float,
        base: float,
        *,
        label: str = "",
        color: str = "#F9E79F",
        alpha: float = 0.22,
    ) -> WellLogPlot:
        """Shade a depth interval ``[top, base]`` across every track. Chainable."""
        t, b = float(top), float(base)
        if not (np.isfinite(t) and np.isfinite(b)) or t >= b:
            msg = f"Zone requires finite top < base, got ({top}, {base})."
            raise ValueError(msg)
        if not (0.0 < alpha <= 1.0):
            msg = f"alpha must be in (0, 1], got {alpha!r}."
            raise ValueError(msg)
        self._zones.append(
            ZoneSpec(top=t, base=b, label=str(label), color=color, alpha=float(alpha))
        )
        return self

    def add_reference_line(
        self,
        track: int,
        value: float,
        *,
        curve: str | None = None,
        color: str = "#555555",
        linestyle: str = ":",
        linewidth: float = 0.9,
        label: str | None = None,
    ) -> WellLogPlot:
        """Add a vertical baseline or cutoff line on *track*. Chainable."""
        idx = track if track >= 0 else len(self._tracks) + track
        if not (0 <= idx < len(self._tracks)):
            msg = f"track index {track} out of range (0..{len(self._tracks) - 1})."
            raise ValueError(msg)
        spec = self._tracks[idx]
        if not isinstance(spec, TrackSpec):
            msg = f"Track {track} is a facies track and cannot carry a reference line."
            raise ValueError(msg)
        if not np.isfinite(value):
            msg = f"Reference line value must be finite, got {value!r}."
            raise ValueError(msg)
        if curve is not None and curve not in spec.curves:
            msg = f"Curve {curve!r} is not in track {idx} (has {list(spec.curves)})."
            raise ValueError(msg)
        self._reference_lines.append(
            ReferenceLineSpec(
                track=idx,
                value=float(value),
                curve=curve,
                color=color,
                linestyle=linestyle,
                linewidth=float(linewidth),
                label=label,
            )
        )
        return self

    # -------------------------------------------------------- factory presets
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

    @classmethod
    def template(
        cls,
        well: Well,
        name: TemplateName | str = "triple_combo",
        *,
        depth_range: tuple[float, float] | None = None,
        include_tops: bool = True,
        **kwargs: Any,
    ) -> WellLogPlot:
        """Build a standard petrophysical log display from recognised curve families.

        Available templates:

        * ``"triple_combo"``: Track 1 ``GR`` (sand/shale colormap shading) +
          ``CALI``/``BS``/``SP``; Track 2 deep/medium/shallow resistivity on log
          scale ``(0.2, 2000)``; Track 3 ``RHOB`` ``(1.95, 2.95)`` + reversed
          ``NPHI`` ``(0.45, -0.15)`` with yellow gas / grey shale crossover.
        * ``"quad_combo"``: Triple Combo plus Track 4 sonic ``DT`` ``(140, 40)``
          (and ``DTS`` if present).
        * ``"qc"``: Borehole quality layout — ``CALI`` + ``BS`` (washout shading),
          ``DRHO``, ``GR``, and ``RHOB``.
        * ``"basic"``: Delegates to :meth:`quick`.

        Parameters
        ----------
        well : Well
            Well to display.
        name : {"triple_combo", "quad_combo", "qc", "basic"}, optional
            Template preset name.
        depth_range : tuple of float, optional
            ``(top, base)`` window.
        include_tops : bool, optional
            Automatically overlay :attr:`Well.tops` when present (default ``True``).
        **kwargs
            Forwarded to :class:`WellLogPlot`.

        Raises
        ------
        ValueError
            If *name* is unknown or none of the template's curve families exist
            in *well*.
        """
        if name not in TEMPLATES:
            msg = f"Unknown template {name!r}. Choose from {list(TEMPLATES)}."
            raise ValueError(msg)
        if name == "basic":
            plot = cls.quick(well, depth_range=depth_range, **kwargs)
            if include_tops and well.tops:
                plot.add_tops()
            return plot

        fam: dict[str, list[str]] = {}
        for cname in well.curves:
            f = curve_family(cname)
            if f is not None:
                fam.setdefault(f, []).append(cname)

        plot = cls(well, depth_range=depth_range, **kwargs)

        if name in ("triple_combo", "quad_combo"):
            # Track 1: Lithology & borehole (GR + optional CALI / BS / SP)
            t1: list[str] = []
            t1_lims: dict[str, c.Limits] = {}
            t1_fills: dict[str, Fill | FillSpec] = {}
            if fam.get("GR"):
                gr = fam["GR"][0]
                t1.append(gr)
                t1_lims[gr] = (0.0, 150.0)
                t1_fills[gr] = FillSpec(
                    mode="cmap", cmap="YlOrBr_r", side="left", alpha=0.45
                )
            if fam.get("CALI"):
                t1.append(fam["CALI"][0])
            if fam.get("BS"):
                t1.append(fam["BS"][0])
            elif fam.get("SP") and len(t1) < 2:
                t1.append(fam["SP"][0])
            if t1:
                plot.add_track(
                    *t1,
                    limits=t1_lims or None,
                    fill=t1_fills or None,
                )
                if fam.get("BS") and fam.get("CALI"):
                    plot.add_crossover(
                        plot.n_tracks - 1,
                        fam["BS"][0],
                        fam["CALI"][0],
                        color_a_left="#E74C3C",
                        color_b_left="#5DADE2",
                        alpha=0.35,
                    )

            # Track 2: Resistivity (deep + optional medium / shallow on log scale)
            res_curves = [fam[f][0] for f in ("RT", "RMED", "RXO") if fam.get(f)]
            if res_curves:
                res_lims: dict[str, c.Limits] = {}
                for rc_name in res_curves:
                    vals = np.asarray(
                        well.get_curve(rc_name).to_numpy(), dtype=np.float64
                    )
                    fin = vals[np.isfinite(vals)]
                    if fin.size and bool((fin > 0).all()):
                        res_lims[rc_name] = (0.2, 2000.0)
                plot.add_track(
                    *res_curves,
                    limits=res_lims or None,
                    width=1.15,
                )

            # Track 3: Porosity (RHOB + reversed NPHI with crossover)
            por_curves: list[str] = []
            por_lims: dict[str, c.Limits] = {}
            if fam.get("RHOB"):
                por_curves.append(fam["RHOB"][0])
                por_lims[fam["RHOB"][0]] = (1.95, 2.95)
            if fam.get("NPHI"):
                por_curves.append(fam["NPHI"][0])
                por_lims[fam["NPHI"][0]] = (0.45, -0.15)
            if por_curves:
                plot.add_track(*por_curves, limits=por_lims, width=1.15)
                if fam.get("RHOB") and fam.get("NPHI"):
                    plot.add_crossover(
                        plot.n_tracks - 1,
                        fam["RHOB"][0],
                        fam["NPHI"][0],
                        color_a_left="#F4D03F",
                        color_b_left="#95A5A6",
                        alpha=0.45,
                    )

            # Track 4 (quad_combo only): Sonic
            if name == "quad_combo":
                sonic = [fam[f][0] for f in ("DT", "DTS") if fam.get(f)]
                if sonic:
                    sonic_lims: dict[str, c.Limits] = {}
                    if fam.get("DT"):
                        sonic_lims[fam["DT"][0]] = (140.0, 40.0)
                    plot.add_track(*sonic, limits=sonic_lims or None)

        elif name == "qc":
            cal_pair = [fam[f][0] for f in ("BS", "CALI") if fam.get(f)]
            if cal_pair:
                plot.add_track(*cal_pair)
                if len(cal_pair) == 2:
                    plot.add_crossover(
                        plot.n_tracks - 1,
                        cal_pair[0],
                        cal_pair[1],
                        color_a_left="#E74C3C",
                        color_b_left="#5DADE2",
                        alpha=0.35,
                    )
            for f in ("DRHO", "GR", "RHOB"):
                if fam.get(f):
                    plot.add_track(fam[f][0])

        if plot.n_tracks == 0:
            msg = (
                f"Template {name!r} found no recognised curves in well {well.name!r} "
                f"(curves: {well.curves}). Use WellLogPlot.quick() or add_track()."
            )
            raise ValueError(msg)
        if include_tops and well.tops:
            plot.add_tops()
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

    def missing_spans(self, spec: AnyTrackSpec) -> list[tuple[float, float]]:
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

    def facies_spans(self, spec: FaciesTrackSpec) -> list[tuple[float, float, int]]:
        """Return clipped ``(top, base, code)`` spans for a :class:`FaciesTrackSpec`."""
        top, base = self._window
        depth = np.asarray(self._well.depth, dtype=np.float64)
        values = np.asarray(
            self._well.get_curve(spec.curve).to_numpy(), dtype=np.float64
        )
        order = np.argsort(depth, kind="stable")
        raw = c.discrete_runs(depth[order], values[order])
        out: list[tuple[float, float, int]] = []
        for lo, hi, code in raw:
            a, b = max(lo, top), min(hi, base)
            if b > a:
                out.append((a, b, code))
        return out

    # ----------------------------------------------------------------- drawing
    def build(self) -> Figure:
        """Draw the display and return a new Matplotlib figure.

        Every call creates a fresh figure (managed by :mod:`matplotlib.pyplot`;
        close it with ``plt.close(fig)`` when done, or use :meth:`save`, which
        closes it for you). Axes carry a ``gid`` of ``"track<j>:<curve>"`` (and
        ``"depth"`` when ``depth_track=True``).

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
        track_widths = [t.width for t in self._tracks]
        widths = ([0.48, *track_widths]) if self._depth_track else track_widths
        ncols = n + (1 if self._depth_track else 0)
        max_curves = max(len(t.curves) for t in self._tracks)

        has_right_labels = bool(self._top_overlays) or any(
            bool(z.label) for z in self._zones
        )
        has_facies_legend = any(
            isinstance(t, FaciesTrackSpec) and t.show_legend for t in self._tracks
        )

        left_in = 0.35 if self._depth_track else 1.0
        right_in = 1.45 if has_right_labels else 0.3
        bottom_in = 0.85 if has_facies_legend else 0.4
        header_extra = 0.48 if self._show_header else 0.0
        header_in = (
            c.HEADER_BASE_IN
            + c.HEADER_STEP_IN * (max_curves - 1)
            + (0.35 if self.title else 0.0)
            + header_extra
        )
        fig_w = (
            self._figsize[0]
            if self._figsize
            else left_in + right_in + self._track_width * sum(widths)
        )
        fig_h = self._figsize[1] if self._figsize else self._height
        top, base = self._window

        with c.rc_context(self._rc, theme=self._theme):
            fig, axes = plt.subplots(
                1,
                ncols,
                sharey=True,
                figsize=(fig_w, fig_h),
                squeeze=False,
                gridspec_kw={"width_ratios": widths, "wspace": 0.0},
            )
            all_hosts = list(axes[0])
            fig.subplots_adjust(
                left=left_in / fig_w,
                right=1.0 - right_in / fig_w,
                top=1.0 - header_in / fig_h,
                bottom=bottom_in / fig_h,
            )

            depth_ax: Any | None = all_hosts[0] if self._depth_track else None
            host_axes = all_hosts[1:] if self._depth_track else all_hosts

            track_curve_axes: list[dict[str, Any]] = []
            for j, (ax, spec) in enumerate(zip(host_axes, self._tracks, strict=True)):
                if isinstance(spec, FaciesTrackSpec):
                    self._draw_facies_track(ax, spec, j)
                    track_curve_axes.append({spec.curve: ax})
                else:
                    curve_map = self._draw_track(ax, spec, j)
                    track_curve_axes.append(curve_map)

            for xover in self._crossovers:
                spec_x = self._tracks[xover.track]
                assert isinstance(spec_x, TrackSpec)
                self._draw_crossover(track_curve_axes[xover.track], spec_x, xover)

            for ref in self._reference_lines:
                spec_r = self._tracks[ref.track]
                assert isinstance(spec_r, TrackSpec)
                target_curve = ref.curve or spec_r.curves[0]
                target_ax = track_curve_axes[ref.track][target_curve]
                target_ax.axvline(
                    ref.value,
                    color=ref.color,
                    linestyle=ref.linestyle,
                    linewidth=ref.linewidth,
                    zorder=4,
                )
                if ref.label:
                    target_ax.text(
                        ref.value,
                        top + 0.02 * (base - top),
                        f" {ref.label}",
                        color=ref.color,
                        fontsize=7.5,
                        va="top",
                        ha="left",
                        zorder=5,
                    )

            self._draw_zones(host_axes, top, base)
            self._draw_tops(host_axes, top, base)

            all_hosts[0].set_ylim(base, top)  # shared by all tracks (and twins)
            if depth_ax is not None:
                self._draw_depth_track(depth_ax)
                for ax in host_axes:
                    ax.tick_params(axis="y", labelleft=False)
            else:
                host_axes[0].set_ylabel(c.depth_label(self._well.depth_unit))
                for ax in host_axes[1:]:
                    ax.tick_params(axis="y", labelleft=False)

            if has_facies_legend:
                self._draw_facies_legend(fig)

            if self._show_header:
                self._draw_header_banner(fig, fig_h, top, base)
            elif self.title:
                fig.suptitle(
                    self.title, y=1.0 - 0.08 / fig_h, va="top", fontweight="bold"
                )
        return cast("Figure", fig)

    def _draw_depth_track(self, ax: Any) -> None:
        ax.set_gid("depth")
        ax.set_xlim(0.0, 1.0)
        ax.set_xticks([])
        ax.set_xlabel(
            c.depth_label(self._well.depth_unit), fontweight="bold", labelpad=4
        )
        ax.xaxis.set_label_position("top")
        ax.tick_params(
            axis="y",
            left=True,
            right=True,
            labelleft=False,
            labelright=False,
            direction="in",
        )
        ax.yaxis.set_minor_locator(_minor_locator())
        top, base = self._window
        for tick in ax.get_yticks():
            if top <= tick <= base:
                ax.text(
                    0.5,
                    tick,
                    f"{tick:g}",
                    ha="center",
                    va="center",
                    fontsize=8,
                    fontweight="bold",
                    bbox={
                        "facecolor": ax.get_facecolor(),
                        "edgecolor": "none",
                        "pad": 1.0,
                    },
                    zorder=4,
                )

    def _draw_header_banner(
        self, fig: Any, fig_h: float, top: float, base: float
    ) -> None:
        parts = [f"Depth: {top:g}-{base:g} {self._well.depth_unit}".strip()]
        step = self._well.sampling.step
        if np.isfinite(step):
            parts.append(f"Step: {step:g} {self._well.depth_unit}".strip())
        for key, label in (("COMP", "Company"), ("FLD", "Field"), ("UWI", "UWI")):
            item = self._well.header.get(key)
            if item is not None and str(item.value).strip():
                parts.append(f"{label}: {item.value}")
        subtitle = "  |  ".join(parts)
        fig.suptitle(
            self.title, y=1.0 - 0.07 / fig_h, va="top", fontweight="bold", fontsize=11
        )
        fig.text(
            0.5,
            1.0 - 0.34 / fig_h,
            subtitle,
            ha="center",
            va="top",
            fontsize=8,
            color="#A9B8CC" if self._theme == "dark" else "#444444",
        )

    def _draw_track(self, host: Any, spec: TrackSpec, index: int) -> dict[str, Any]:
        host.set_gid(f"track{index}:{spec.curves[0]}")
        top, base = self._window
        if spec.show_missing:
            for lo, hi in self.missing_spans(spec):
                host.axhspan(
                    lo,
                    hi,
                    facecolor="#2A3240" if self._theme == "dark" else "#EFEFEF",
                    edgecolor="#5B6980" if self._theme == "dark" else "#B5B5B5",
                    hatch="////",
                    linewidth=0,
                    zorder=0,
                )
        if spec.grid:
            host.grid(True, which="major", axis="y")
            host.yaxis.set_minor_locator(_minor_locator())
            host.grid(True, which="minor", axis="y", alpha=0.15)

        axes_by_curve: dict[str, Any] = {}
        for k, name in enumerate(spec.curves):
            ax = host if k == 0 else host.twiny()
            ax.set_gid(f"track{index}:{name}")
            axes_by_curve[name] = ax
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
                self._apply_fill(ax, d, v, scale, limits, color, fill)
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
        return axes_by_curve

    def _apply_fill(
        self,
        ax: Any,
        d: NDArray[np.float64],
        v: NDArray[np.float64],
        scale: str,
        limits: c.Limits,
        curve_color: str,
        fill: str | FillSpec,
    ) -> None:
        finite = np.isfinite(v)
        if isinstance(fill, str):
            edge = ax.get_xlim()[0 if fill == "left" else 1]
            ax.fill_betweenx(
                d,
                edge,
                v,
                where=finite,
                color=curve_color,
                alpha=0.25,
                linewidth=0,
                zorder=2,
            )
            return

        if fill.mode in ("left", "right"):
            edge = ax.get_xlim()[0 if fill.mode == "left" else 1]
            ax.fill_betweenx(
                d,
                edge,
                v,
                where=finite,
                color=fill.color or curve_color,
                alpha=fill.alpha,
                linewidth=0,
                zorder=2,
            )
            return

        if fill.mode == "cutoff":
            assert fill.cutoff is not None
            cut = fill.cutoff
            ax.fill_betweenx(
                d,
                cut,
                v,
                where=finite & (v < cut),
                interpolate=True,
                color=fill.color_low,
                alpha=fill.alpha,
                linewidth=0,
                zorder=2,
            )
            ax.fill_betweenx(
                d,
                cut,
                v,
                where=finite & (v >= cut),
                interpolate=True,
                color=fill.color_high,
                alpha=fill.alpha,
                linewidth=0,
                zorder=2,
            )
            ax.axvline(cut, color="#666666", linestyle=":", linewidth=0.7, zorder=2.5)
            return

        # mode == "cmap": gradient strip clipped to the exact non-NaN polygon(s)
        mpl_path = import_optional("matplotlib.path", "visualization")
        edge = ax.get_xlim()[0 if fill.side == "left" else 1]
        poly = ax.fill_betweenx(
            d,
            edge,
            v,
            where=finite,
            facecolor="none",
            edgecolor="none",
            zorder=2,
        )
        paths = poly.get_paths()
        if not paths:
            return
        clip_path = mpl_path.Path.make_compound_path(*paths)
        lo, hi = limits
        top, base = self._window
        if scale == "log":
            xs = np.geomspace(min(lo, hi), max(lo, hi), 65)
            vals = np.linspace(0.0, 1.0, 64).reshape(1, -1)
            if lo > hi:
                vals = vals[:, ::-1]
            mesh = ax.pcolormesh(
                xs,
                np.array([top, base]),
                vals,
                cmap=fill.cmap,
                alpha=fill.alpha,
                shading="flat",
                zorder=2,
            )
            mesh.set_clip_path(clip_path, ax.transData)
        else:
            grad = np.linspace(0.0, 1.0, 256).reshape(1, -1)
            im = ax.imshow(
                grad,
                aspect="auto",
                cmap=fill.cmap,
                alpha=fill.alpha,
                extent=(lo, hi, base, top),
                origin="upper",
                zorder=2,
            )
            im.set_clip_path(clip_path, ax.transData)

    def _draw_crossover(
        self,
        curve_axes: Mapping[str, Any],
        spec: TrackSpec,
        xover: CrossoverSpec,
    ) -> None:
        d, v_a, scale_a, lims_a = self.curve_data(xover.curve_a, spec)
        _, v_b, scale_b, lims_b = self.curve_data(xover.curve_b, spec)
        if d.size == 0:
            return
        u_a = c.normalize_to_axis(v_a, lims_a, scale_a)
        u_b = c.normalize_to_axis(v_b, lims_b, scale_b)
        both = np.isfinite(u_a) & np.isfinite(u_b)
        if not both.any():
            return
        v_b_on_a = c.denormalize_from_axis(u_b, lims_a, scale_a)
        ax_a = curve_axes[xover.curve_a]
        if xover.color_a_left is not None:
            ax_a.fill_betweenx(
                d,
                v_a,
                v_b_on_a,
                where=both & (u_a < u_b),
                interpolate=True,
                color=xover.color_a_left,
                alpha=xover.alpha,
                linewidth=0,
                zorder=1.5,
            )
        if xover.color_b_left is not None:
            ax_a.fill_betweenx(
                d,
                v_a,
                v_b_on_a,
                where=both & (u_b < u_a),
                interpolate=True,
                color=xover.color_b_left,
                alpha=xover.alpha,
                linewidth=0,
                zorder=1.5,
            )

    def _draw_facies_track(self, host: Any, spec: FaciesTrackSpec, index: int) -> None:
        host.set_gid(f"track{index}:{spec.curve}")
        top, base = self._window
        host.set_xlim(0.0, 1.0)
        host.set_xticks([])
        if spec.show_missing:
            for lo, hi in self.missing_spans(spec):
                host.axhspan(
                    lo,
                    hi,
                    facecolor="#2A3240" if self._theme == "dark" else "#EFEFEF",
                    edgecolor="#5B6980" if self._theme == "dark" else "#B5B5B5",
                    hatch="////",
                    linewidth=0,
                    zorder=0,
                )
        spans = self.facies_spans(spec)
        edge_col = "#11161D" if self._theme == "dark" else "#333333"
        for lo, hi, code in spans:
            col = spec.colors.get(code, c.DEFAULT_FACIES_COLORS[0])
            hatch = spec.hatches.get(code, "")
            host.axhspan(
                lo,
                hi,
                facecolor=col,
                edgecolor=edge_col if hatch else "none",
                hatch=hatch or None,
                linewidth=0.0,
                zorder=2,
            )
        if not spans:
            host.text(
                0.5,
                0.5,
                "no data",
                transform=host.transAxes,
                ha="center",
                va="center",
                color="0.45",
                rotation=90,
                fontsize=9,
            )
        host.set_xlabel(spec.label, labelpad=4)
        host.xaxis.set_label_position("top")
        host.spines["top"].set_linewidth(1.6)
        host.set_ylim(base, top)

    def _draw_facies_legend(self, fig: Any) -> None:
        patches = import_optional("matplotlib.patches", "visualization")
        handles: list[Any] = []
        seen: set[tuple[str, str, str]] = set()
        for spec in self._tracks:
            if not isinstance(spec, FaciesTrackSpec) or not spec.show_legend:
                continue
            for code, label in spec.classes.items():
                col = spec.colors[code]
                hatch = spec.hatches.get(code, "")
                key = (label, col, hatch)
                if key in seen:
                    continue
                seen.add(key)
                handles.append(
                    patches.Patch(
                        facecolor=col,
                        edgecolor="#333333",
                        hatch=hatch or None,
                        label=label,
                    )
                )
        if handles:
            fig.legend(
                handles=handles,
                loc="lower center",
                ncol=min(len(handles), 6),
                frameon=False,
                bbox_to_anchor=(0.5, 0.01),
            )

    def _draw_zones(self, host_axes: Sequence[Any], top: float, base: float) -> None:
        right_ax = host_axes[-1]
        for z in self._zones:
            lo, hi = max(z.top, top), min(z.base, base)
            if hi <= lo:
                continue
            for ax in host_axes:
                ax.axhspan(
                    lo, hi, facecolor=z.color, alpha=z.alpha, linewidth=0, zorder=0.5
                )
            if z.label:
                right_ax.text(
                    1.03,
                    0.5 * (lo + hi),
                    z.label,
                    transform=right_ax.get_yaxis_transform(),
                    va="center",
                    ha="left",
                    fontsize=7.5,
                    fontstyle="italic",
                    clip_on=False,
                )

    def _draw_tops(self, host_axes: Sequence[Any], top: float, base: float) -> None:
        if not self._top_overlays:
            return
        right_ax = host_axes[-1]
        default_col = "#E8EEF5" if self._theme == "dark" else "#1B2631"
        span = max(base - top, 1e-9)
        min_gap = 0.025 * span
        placed_y: list[float] = []

        for overlay in self._top_overlays:
            visible = sorted(
                (t for t in overlay.tops if top <= t.depth <= base),
                key=lambda t: t.depth,
            )
            for item in visible:
                col = item.color or overlay.color or default_col
                for ax in host_axes:
                    ax.axhline(
                        item.depth,
                        color=col,
                        linestyle=overlay.linestyle,
                        linewidth=overlay.linewidth,
                        zorder=4.5,
                    )
                label_y = item.depth
                for prev in placed_y:
                    if abs(label_y - prev) < min_gap:
                        label_y = prev + min_gap
                placed_y.append(label_y)
                text = (
                    f"{item.name} ({item.depth:g})" if overlay.show_depth else item.name
                )
                right_ax.text(
                    1.02,
                    label_y,
                    text,
                    transform=right_ax.get_yaxis_transform(),
                    color=col,
                    fontsize=overlay.fontsize,
                    fontweight="semibold",
                    va="center",
                    ha="left",
                    clip_on=False,
                )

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

        Tracks, curve colours, limits, scales, crossovers, facies blocks,
        formation tops, zones, reference lines and the shared depth axis follow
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


__all__ = [
    "TEMPLATES",
    "CrossoverSpec",
    "FaciesTrackSpec",
    "FillSpec",
    "ReferenceLineSpec",
    "TopOverlaySpec",
    "TrackSpec",
    "WellLogPlot",
    "ZoneSpec",
    "save_figure",
]

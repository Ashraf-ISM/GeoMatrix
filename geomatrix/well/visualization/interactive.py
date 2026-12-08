"""Interactive (Plotly) rendering of a well-log display.

This converts a :class:`~geomatrix.well.visualization.WellLogPlot`.

Plotly is optional and only imported when :meth:`WellLogPlot.to_plotly` is called.
The figure reproduces the Matplotlib layout: same tracks and widths, curve colours,
limits, scales, crossover shadings, discrete facies blocks, formation tops, zones,
reference lines, one shared downward-increasing depth axis, and grey bands for
intervals where every curve of a track is missing.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Any

import numpy as np
from numpy.typing import NDArray

from geomatrix.utils.optional import import_optional
from geomatrix.well.visualization import _common as c
from geomatrix.well.visualization.logplot import FaciesTrackSpec, TrackSpec

if TYPE_CHECKING:
    from geomatrix.well.visualization.logplot import CrossoverSpec, WellLogPlot

#: Fraction of the figure height reserved per additional stacked header axis.
_HEADER_STEP = 0.055


def _rgba(hex_color: str, alpha: float) -> str:
    """Convert ``#RRGGBB`` (or named colour) plus *alpha* to an ``rgba(...)`` string."""
    s = hex_color.strip()
    if s.startswith("#") and len(s) == 7:
        r, g, b = int(s[1:3], 16), int(s[3:5], 16), int(s[5:7], 16)
        return f"rgba({r},{g},{b},{alpha:.3f})"
    return s


def _crossover_polygons(
    d: NDArray[np.float64],
    v_a: NDArray[np.float64],
    v_b_on_a: NDArray[np.float64],
    u_a: NDArray[np.float64],
    u_b: NDArray[np.float64],
    *,
    a_left: bool,
) -> list[tuple[list[float], list[float]]]:
    """Build closed ``(xs, ys)`` crossover polygons with linearly interpolated roots."""
    diff = (u_b - u_a) if a_left else (u_a - u_b)
    both = np.isfinite(diff) & np.isfinite(v_a) & np.isfinite(v_b_on_a)
    polygons: list[tuple[list[float], list[float]]] = []
    seg_d: list[float] = []
    seg_a: list[float] = []
    seg_b: list[float] = []

    def _flush() -> None:
        if len(seg_d) >= 2:
            xs = seg_a + list(reversed(seg_b))
            ys = seg_d + list(reversed(seg_d))
            polygons.append((xs, ys))
        seg_d.clear()
        seg_a.clear()
        seg_b.clear()

    n = d.size
    for i in range(n):
        if not both[i]:
            _flush()
            continue
        cur_pos = bool(diff[i] > 0)
        if i > 0 and both[i - 1]:
            prev_pos = bool(diff[i - 1] > 0)
            if cur_pos != prev_pos and diff[i] != diff[i - 1]:
                t = float(-diff[i - 1] / (diff[i] - diff[i - 1]))
                dc = float(d[i - 1] + t * (d[i] - d[i - 1]))
                xc = float(v_a[i - 1] + t * (v_a[i] - v_a[i - 1]))
                if prev_pos:
                    seg_d.append(dc)
                    seg_a.append(xc)
                    seg_b.append(xc)
                    _flush()
                else:
                    seg_d.append(dc)
                    seg_a.append(xc)
                    seg_b.append(xc)
        if cur_pos:
            seg_d.append(float(d[i]))
            seg_a.append(float(v_a[i]))
            seg_b.append(float(v_b_on_a[i]))
        else:
            _flush()
    _flush()
    return polygons


def build_plotly_figure(plot: WellLogPlot) -> Any:
    """Convert *plot* to a :class:`plotly.graph_objects.Figure`.

    Raises
    ------
    ValueError
        If the plot has no tracks.
    OptionalDependencyError
        If plotly is not installed.
    """
    tracks = plot.tracks
    if not tracks:
        msg = "Add at least one track with add_track() before drawing."
        raise ValueError(msg)
    go = import_optional("plotly.graph_objects", "visualization")
    subplots = import_optional("plotly.subplots", "visualization")

    n = len(tracks)
    widths = [t.width for t in tracks]
    top, base = plot.depth_range
    fig = subplots.make_subplots(
        rows=1,
        cols=n,
        shared_yaxes=True,
        column_widths=[w / sum(widths) for w in widths],
        horizontal_spacing=0.0,
    )

    max_curves = max(len(t.curves) for t in tracks)
    # Plotly keeps axis positions within [0, 1], so the room for stacked headers is
    # reserved at the top of the y domain instead of outside the plot area.
    reserve = _HEADER_STEP * (max_curves - 1)
    extra_axis = n  # next free x-axis number (primary axes are 1..n)
    is_dark = plot.theme == "dark"
    grid_color = "rgba(255,255,255,0.14)" if is_dark else "rgba(0,0,0,0.12)"
    missing_fill = "rgba(90,105,128,0.35)" if is_dark else "rgba(160,160,160,0.35)"

    track_curve_xref: list[dict[str, str]] = []
    for j, spec in enumerate(tracks):
        primary = j + 1
        primary_ref = "x" if primary == 1 else f"x{primary}"
        primary_yref = "y" if primary == 1 else f"y{primary}"
        domain = list(fig.layout["xaxis" if primary == 1 else f"xaxis{primary}"].domain)

        if isinstance(spec, FaciesTrackSpec):
            track_curve_xref.append({spec.curve: primary_ref})
            spans = plot.facies_spans(spec)
            for lo_d, hi_d, code in spans:
                fig.add_hrect(
                    y0=lo_d,
                    y1=hi_d,
                    fillcolor=spec.colors.get(code, c.DEFAULT_FACIES_COLORS[0]),
                    line_width=0,
                    layer="below",
                    row=1,
                    col=primary,
                )
            # Invisible hover trace reporting facies label at every depth sample
            depth_arr = np.asarray(plot.well.depth, dtype=np.float64)
            vals_arr = np.asarray(
                plot.well.get_curve(spec.curve).to_numpy(), dtype=np.float64
            )
            d_s, v_s = c.plot_slice(depth_arr, vals_arr, top, base)
            hover_text = [
                spec.classes.get(round(float(val)), f"Class {round(float(val))}")
                if np.isfinite(val)
                else "missing"
                for val in v_s
            ]
            hover_tpl = f"{spec.label}: %{{text}}<br>depth: %{{y:.2f}}<extra></extra>"
            fig.add_trace(
                go.Scatter(
                    x=np.full(d_s.size, 0.5),
                    y=d_s,
                    mode="markers",
                    name=spec.label,
                    marker={"opacity": 0.0, "size": 1},
                    text=hover_text,
                    hovertemplate=hover_tpl,
                    xaxis=primary_ref,
                    yaxis=primary_yref,
                    showlegend=False,
                ),
                row=1,
                col=primary,
            )
            axis_key = "xaxis" if primary == 1 else f"xaxis{primary}"
            fig.update_layout(
                {
                    axis_key: {
                        "range": [0.0, 1.0],
                        "showticklabels": False,
                        "ticks": "",
                        "showgrid": False,
                        "side": "top",
                        "title": {"text": spec.label, "font": {"size": 11}},
                    }
                }
            )
        else:
            xrefs: dict[str, str] = {}
            for k, name in enumerate(spec.curves):
                d, v, scale, limits = plot.curve_data(name, spec)
                color = spec.colors[name]
                unit = plot.well.get_curve_info(name).unit
                dash = {"-": "solid", "--": "dash", ":": "dot", "-.": "dashdot"}.get(
                    spec.linestyles[name], "solid"
                )

                if k == 0:
                    axis_number = primary
                    axis_key = "xaxis" if primary == 1 else f"xaxis{primary}"
                    x_ref = primary_ref
                else:
                    extra_axis += 1
                    axis_number = extra_axis
                    axis_key = f"xaxis{axis_number}"
                    x_ref = f"x{axis_number}"
                xrefs[name] = x_ref

                fig.add_trace(
                    go.Scatter(
                        x=np.where(np.isfinite(v), v, np.nan),
                        y=d,
                        mode="lines+markers",
                        name=name,
                        line={
                            "color": color,
                            "width": spec.linewidths[name],
                            "dash": dash,
                        },
                        marker={
                            "color": color,
                            "size": np.where(c.isolated_points(v), 4, 0),
                        },
                        xaxis=x_ref,
                        yaxis=primary_yref,
                        connectgaps=False,
                        hovertemplate=(
                            f"{name}: %{{x:.4g}}<br>depth: %{{y:.2f}}<extra></extra>"
                        ),
                    ),
                    row=1 if k == 0 else None,
                    col=primary if k == 0 else None,
                )

                lo, hi = limits
                axis: dict[str, Any] = {
                    "range": [math.log10(lo), math.log10(hi)]
                    if scale == "log"
                    else [lo, hi],
                    "type": "log" if scale == "log" else "linear",
                    "title": {
                        "text": c.curve_label(name, unit),
                        "font": {"color": color, "size": 11},
                    },
                    "tickfont": {"color": color, "size": 9},
                    "linecolor": color,
                    "linewidth": 2,
                    "side": "top",
                    "showgrid": spec.grid and k == 0,
                    "gridcolor": grid_color,
                    "mirror": False,
                    "ticks": "outside",
                }
                if k > 0:
                    axis.update(
                        {
                            "overlaying": primary_ref,
                            "anchor": "free",
                            "position": (1.0 - reserve) + _HEADER_STEP * k,
                            "domain": domain,
                            "showgrid": False,
                        }
                    )
                fig.update_layout({axis_key: axis})
            track_curve_xref.append(xrefs)

        if spec.show_missing:
            for lo_d, hi_d in plot.missing_spans(spec):
                fig.add_hrect(
                    y0=lo_d,
                    y1=hi_d,
                    fillcolor=missing_fill,
                    line_width=0,
                    layer="below",
                    row=1,
                    col=primary,
                )

    # Crossovers
    for xover in plot.crossovers:
        spec_x = tracks[xover.track]
        assert isinstance(spec_x, TrackSpec)
        _add_plotly_crossover(
            fig, go, plot, spec_x, xover, track_curve_xref[xover.track]
        )

    # Reference lines
    for ref in plot.reference_lines:
        spec_r = tracks[ref.track]
        assert isinstance(spec_r, TrackSpec)
        col_idx = ref.track + 1
        fig.add_vline(
            x=ref.value,
            line_color=ref.color,
            line_width=ref.linewidth,
            line_dash={"-": "solid", "--": "dash", ":": "dot", "-.": "dashdot"}.get(
                ref.linestyle, "dot"
            ),
            row=1,
            col=col_idx,
        )

    # Shaded zones
    for z in plot.zones:
        lo_z, hi_z = max(z.top, top), min(z.base, base)
        if hi_z <= lo_z:
            continue
        for col_idx in range(1, n + 1):
            fig.add_hrect(
                y0=lo_z,
                y1=hi_z,
                fillcolor=_rgba(z.color, z.alpha),
                line_width=0,
                layer="below",
                row=1,
                col=col_idx,
            )

    # Formation tops
    has_right_labels = False
    default_top_col = "#E8EEF5" if is_dark else "#1B2631"
    for overlay in plot.top_overlays:
        dash = {"-": "solid", "--": "dash", ":": "dot", "-.": "dashdot"}.get(
            overlay.linestyle, "dash"
        )
        for item in overlay.tops:
            if not (top <= item.depth <= base):
                continue
            has_right_labels = True
            col_t = item.color or overlay.color or default_top_col
            for col_idx in range(1, n + 1):
                fig.add_hline(
                    y=item.depth,
                    line_color=col_t,
                    line_width=overlay.linewidth,
                    line_dash=dash,
                    row=1,
                    col=col_idx,
                )
            label = f"{item.name} ({item.depth:g})" if overlay.show_depth else item.name
            fig.add_annotation(
                x=1.01,
                xref="paper",
                y=item.depth,
                yref="y",
                text=label,
                showarrow=False,
                xanchor="left",
                font={"color": col_t, "size": 10},
            )

    fig.update_yaxes(
        domain=[0.0, 1.0 - reserve],
        range=[base, top],  # reversed: depth increases downward
        showgrid=True,
        gridcolor=grid_color,
        ticks="outside",
    )
    fig.update_yaxes(title_text=c.depth_label(plot.well.depth_unit), row=1, col=1)
    fig.update_layout(
        title={"text": plot.title, "x": 0.5},
        showlegend=False,
        template="plotly_dark" if is_dark else "simple_white",
        height=900,
        margin={"t": 100, "l": 70, "r": 120 if has_right_labels else 20, "b": 40},
        hovermode="y unified",
    )
    return fig


def _add_plotly_crossover(
    fig: Any,
    go: Any,
    plot: WellLogPlot,
    spec: TrackSpec,
    xover: CrossoverSpec,
    xrefs: dict[str, str],
) -> None:
    d, v_a, scale_a, lims_a = plot.curve_data(xover.curve_a, spec)
    _, v_b, scale_b, lims_b = plot.curve_data(xover.curve_b, spec)
    if d.size == 0:
        return
    u_a = c.normalize_to_axis(v_a, lims_a, scale_a)
    u_b = c.normalize_to_axis(v_b, lims_b, scale_b)
    v_b_on_a = c.denormalize_from_axis(u_b, lims_a, scale_a)
    x_ref = xrefs[xover.curve_a]
    y_ref = "y" if xover.track == 0 else f"y{xover.track + 1}"

    for a_left, col in ((True, xover.color_a_left), (False, xover.color_b_left)):
        if col is None:
            continue
        fill_rgba = _rgba(col, xover.alpha)
        for xs, ys in _crossover_polygons(d, v_a, v_b_on_a, u_a, u_b, a_left=a_left):
            fig.add_trace(
                go.Scatter(
                    x=xs,
                    y=ys,
                    fill="toself",
                    fillcolor=fill_rgba,
                    line={"width": 0},
                    mode="none",
                    xaxis=x_ref,
                    yaxis=y_ref,
                    showlegend=False,
                    hoverinfo="skip",
                )
            )

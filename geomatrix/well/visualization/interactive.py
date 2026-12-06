"""Interactive (Plotly) rendering of a well-log display.

This converts a :class:`~geomatrix.well.visualization.WellLogPlot`.

Plotly is optional and only imported when :meth:`WellLogPlot.to_plotly` is called.
The figure reproduces the Matplotlib layout: same tracks and widths, curve colours,
limits and scales (taken from :meth:`WellLogPlot.curve_data`), one shared
downward-increasing depth axis, and grey bands for intervals where every curve of a
track is missing. Curves sharing a track get overlaid x axes stacked above it, each
in the colour of its curve.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Any

import numpy as np

from geomatrix.utils.optional import import_optional
from geomatrix.well.visualization import _common as c

if TYPE_CHECKING:
    from geomatrix.well.visualization.logplot import WellLogPlot

#: Fraction of the figure height reserved per additional stacked header axis.
_HEADER_STEP = 0.055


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
    for j, spec in enumerate(tracks):
        primary = j + 1
        primary_ref = "x" if primary == 1 else f"x{primary}"
        domain = list(fig.layout["xaxis" if primary == 1 else f"xaxis{primary}"].domain)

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

            fig.add_trace(
                go.Scatter(
                    x=np.where(np.isfinite(v), v, np.nan),
                    y=d,
                    mode="lines+markers",
                    name=name,
                    line={"color": color, "width": spec.linewidths[name], "dash": dash},
                    marker={
                        "color": color,
                        "size": np.where(c.isolated_points(v), 4, 0),
                    },
                    xaxis=x_ref,
                    yaxis="y" if primary == 1 else f"y{primary}",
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
                "gridcolor": "rgba(0,0,0,0.12)",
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

        if spec.show_missing:
            for lo_d, hi_d in plot.missing_spans(spec):
                fig.add_hrect(
                    y0=lo_d,
                    y1=hi_d,
                    fillcolor="rgba(160,160,160,0.35)",
                    line_width=0,
                    layer="below",
                    row=1,
                    col=primary,
                )

    fig.update_yaxes(
        domain=[0.0, 1.0 - reserve],
        range=[base, top],  # reversed: depth increases downward
        showgrid=True,
        gridcolor="rgba(0,0,0,0.12)",
        ticks="outside",
    )
    fig.update_yaxes(title_text=c.depth_label(plot.well.depth_unit), row=1, col=1)
    fig.update_layout(
        title={"text": plot.title, "x": 0.5},
        showlegend=False,
        template="simple_white",
        height=900,
        margin={"t": 100, "l": 70, "r": 20, "b": 40},
        hovermode="y unified",
    )
    return fig

"""Advanced well-log and petrophysical visualisations.

Includes classic diagnostic crossplots (neutron-density with lithology matrix
lines, Pickett log-log plot with Archie water-saturation lines), multi-curve
pairplots, multi-well stratigraphic/structural correlation sections with
formation-top tie lines and datum flattening, preprocessing before/after
residual comparisons, outlier diagnostics, and multi-well curve coverage maps.

Every function preserves immutability, imports Matplotlib lazily, and documents
its physical/statistical assumptions explicitly.
"""

from __future__ import annotations

import warnings
from collections.abc import Iterable, Mapping, Sequence
from typing import TYPE_CHECKING, Any, Literal, cast

import numpy as np
from numpy.typing import ArrayLike, NDArray

from geomatrix.exceptions import CurveNotFoundError, WellDataError
from geomatrix.well.collection import WellCollection
from geomatrix.well.models import Well
from geomatrix.well.preprocessing._common import resolve_curves
from geomatrix.well.preprocessing.outliers import OutlierResult
from geomatrix.well.qc.ranges import canonical_unit, curve_family
from geomatrix.well.qc.report import WellQCReport
from geomatrix.well.tops import FormationTop
from geomatrix.well.visualization import _common as c
from geomatrix.well.visualization.plots import (
    _finish,
    _new_axes,
    _no_data,
    _unit,
    _window_values,
    correlation_matrix,
)

if TYPE_CHECKING:
    from matplotlib.axes import Axes
    from matplotlib.figure import Figure

#: Clean-matrix density (g/cc) and limestone-calibrated neutron porosity nodes
#: at true porosity ``[0.0, 0.1, 0.2, 0.3, 0.4, 0.45]`` (fresh water reference,
#: Schlumberger CP-1e conventions).
NEUTRON_DENSITY_POROSITY_GRID: tuple[float, ...] = (0.0, 0.1, 0.2, 0.3, 0.4, 0.45)

NEUTRON_DENSITY_MATRICES: dict[str, dict[str, Any]] = {
    "sandstone": {
        "label": "Sandstone (2.65)",
        "rho_matrix": 2.65,
        "nphi_nodes": (-0.02, 0.06, 0.16, 0.265, 0.37, 0.42),
        "color": "#D4AC0D",
        "linestyle": "-",
    },
    "limestone": {
        "label": "Limestone (2.71)",
        "rho_matrix": 2.71,
        "nphi_nodes": (0.00, 0.10, 0.20, 0.30, 0.40, 0.45),
        "color": "#1F77B4",
        "linestyle": "--",
    },
    "dolomite": {
        "label": "Dolomite (2.87)",
        "rho_matrix": 2.87,
        "nphi_nodes": (0.01, 0.125, 0.245, 0.355, 0.45, 0.495),
        "color": "#8E44AD",
        "linestyle": "-.",
    },
}


def neutron_density_matrix_curve(
    lithology: str,
    porosity: ArrayLike,
    *,
    rho_fluid: float = 1.0,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Return ``(nphi, rhob)`` along a clean-matrix reference line.

    Bulk density follows exact mass balance
    ``rhob = (1 - phi) * rho_matrix + phi * rho_fluid``; apparent
    limestone-calibrated neutron porosity interpolates
    :data:`NEUTRON_DENSITY_MATRICES`.

    Parameters
    ----------
    lithology : {"sandstone", "limestone", "dolomite"}
        Matrix lithology name.
    porosity : array_like
        Fractional porosity in ``[0, 0.45]``.
    rho_fluid : float, optional
        Pore-fluid density in ``g/cc`` (default ``1.0``, fresh water).

    Returns
    -------
    nphi, rhob : numpy.ndarray
        Apparent neutron porosity (v/v) and bulk density (g/cc).
    """
    key = lithology.strip().lower()
    if key not in NEUTRON_DENSITY_MATRICES:
        msg = (
            f"Unknown lithology {lithology!r}. "
            f"Choose from {sorted(NEUTRON_DENSITY_MATRICES)}."
        )
        raise ValueError(msg)
    if not np.isfinite(rho_fluid) or rho_fluid <= 0:
        msg = f"rho_fluid must be positive and finite, got {rho_fluid!r}."
        raise ValueError(msg)
    phi = np.asarray(porosity, dtype=np.float64)
    spec = NEUTRON_DENSITY_MATRICES[key]
    rho_ma = float(spec["rho_matrix"])
    rhob = (1.0 - phi) * rho_ma + phi * float(rho_fluid)
    nphi = np.interp(
        phi,
        np.asarray(NEUTRON_DENSITY_POROSITY_GRID, dtype=np.float64),
        np.asarray(spec["nphi_nodes"], dtype=np.float64),
    )
    return nphi, rhob


def archie_rt(
    porosity: ArrayLike,
    sw: float,
    *,
    a: float = 1.0,
    m: float = 2.0,
    n: float = 2.0,
    rw: float = 0.05,
) -> NDArray[np.float64]:
    """Compute Archie formation resistivity ``Rt = a * Rw / (phi^m * Sw^n)``.

    All parameters are exposed explicitly; see the Pickett plot documentation
    for clean-formation assumptions.
    """
    if not (np.isfinite(a) and a > 0):
        msg = f"Archie tortuosity factor a must be > 0, got {a!r}."
        raise ValueError(msg)
    if not (np.isfinite(m) and m > 0):
        msg = f"Archie cementation exponent m must be > 0, got {m!r}."
        raise ValueError(msg)
    if not (np.isfinite(n) and n > 0):
        msg = f"Archie saturation exponent n must be > 0, got {n!r}."
        raise ValueError(msg)
    if not (np.isfinite(rw) and rw > 0):
        msg = f"Formation water resistivity rw must be > 0, got {rw!r}."
        raise ValueError(msg)
    if not (np.isfinite(sw) and 0.0 < sw <= 1.0):
        msg = f"Water saturation sw must be in (0, 1], got {sw!r}."
        raise ValueError(msg)
    phi = np.asarray(porosity, dtype=np.float64)
    out = np.full(phi.shape, np.nan, dtype=np.float64)
    pos = np.isfinite(phi) & (phi > 0)
    out[pos] = (float(a) * float(rw)) / (
        np.power(phi[pos], float(m)) * float(sw) ** float(n)
    )
    return out


def _is_percent_porosity(unit: str, values: NDArray[np.float64], mode: str) -> bool:
    if mode == "percent":
        return True
    if mode == "fraction":
        return False
    if mode != "auto":
        msg = f"porosity_unit must be 'auto', 'fraction' or 'percent', got {mode!r}."
        raise ValueError(msg)
    cu = canonical_unit(unit)
    if cu in ("%", "PU", "PERCENT", "PCT"):
        return True
    if cu == "V/V":
        return False
    fin = values[np.isfinite(values)]
    return bool(fin.size and float(np.percentile(fin, 95)) > 1.5)


def _find_family_curve(well: Well, family: str) -> str:
    for name in well.curves:
        if curve_family(name) == family:
            return name
    msg = (
        f"No {family} curve found in well {well.name!r} "
        f"(available curves: {well.curves}); pass the curve name explicitly."
    )
    raise CurveNotFoundError(msg)


# -------------------------------------------- 1. Neutron-Density Crossplot
def plot_neutron_density_crossplot(
    well: Well,
    *,
    nphi: str | None = None,
    rhob: str | None = None,
    color_by: str | None = None,
    depth_range: tuple[float, float] | None = None,
    rho_fluid: float = 1.0,
    porosity_unit: Literal["auto", "fraction", "percent"] = "auto",
    matrix_lines: Sequence[str] = ("sandstone", "limestone", "dolomite"),
    show_porosity_ticks: bool = True,
    kind: Literal["scatter", "hexbin"] = "scatter",
    gridsize: int = 35,
    xlim: c.Limits | None = None,
    ylim: c.Limits | None = None,
    cmap: str = "viridis",
    s: float = 12.0,
    alpha: float = 0.75,
    max_points: int = 50_000,
    colorbar: bool = True,
    ax: Axes | None = None,
    figsize: tuple[float, float] = (5.8, 5.2),
) -> Axes:
    """Draw a classic inverted-RHOB versus NPHI lithology crossplot.

    Bulk density increases **downward** (standard petrophysical convention) and
    clean-matrix trajectories for quartz sandstone, calcite limestone, and
    dolomite (with porosity markers at 0-40 %) are overlaid as reference guides.

    Parameters
    ----------
    well : Well
        Source well (not modified).
    nphi, rhob : str, optional
        Curve names; if omitted, resolved automatically by mnemonic family.
    color_by : str, optional
        Curve name or ``"depth"`` used to colour points.
    depth_range : tuple of float, optional
        ``(top, base)`` window.
    rho_fluid : float, optional
        Pore-fluid density in ``g/cc`` for the reference lines (default 1.0).
    porosity_unit : {"auto", "fraction", "percent"}, optional
        Scale the reference lines for fractional (``v/v``) or percentage
        (``%`` / ``PU``) neutron porosity logs.
    matrix_lines : sequence of str, optional
        Subset of ``("sandstone", "limestone", "dolomite")`` to draw.
    show_porosity_ticks : bool, optional
        Draw porosity tick markers and labels (0, 10, 20, 30, 40 %) on matrix lines.
    kind : {"scatter", "hexbin"}, optional
        Scatter points or 2D hexagonal density bins.
    xlim, ylim : (low, high), optional
        Axis limits (default: ``(-0.05, 0.45)`` v/v and ``(3.0, 1.9)`` g/cc).
    ax : matplotlib.axes.Axes, optional
        Axes to draw on.

    Returns
    -------
    matplotlib.axes.Axes
        Axes with ``gid`` ``"nd_crossplot:<nphi>:<rhob>"``.
    """
    nphi_name = nphi if nphi is not None else _find_family_curve(well, "NPHI")
    rhob_name = rhob if rhob is not None else _find_family_curve(well, "RHOB")
    well.get_curve_info(nphi_name)
    well.get_curve_info(rhob_name)
    if color_by not in (None, "depth"):
        assert color_by is not None
        well.get_curve_info(color_by)
    if kind not in ("scatter", "hexbin"):
        msg = f"kind must be 'scatter' or 'hexbin', got {kind!r}."
        raise ValueError(msg)

    depth, nv = _window_values(well, nphi_name, depth_range)
    _, rv = _window_values(well, rhob_name, depth_range)
    cv = depth if color_by == "depth" else None
    if color_by not in (None, "depth"):
        assert color_by is not None
        _, cv = _window_values(well, color_by, depth_range)

    ok = np.isfinite(nv) & np.isfinite(rv)
    if cv is not None:
        ok &= np.isfinite(cv)
    xs, ys = nv[ok], rv[ok]
    cs = cv[ok] if cv is not None else None
    n_valid = int(xs.size)

    in_pct = _is_percent_porosity(_unit(well, nphi_name), xs, porosity_unit)
    scale_phi = 100.0 if in_pct else 1.0

    axes, created = _new_axes(ax, figsize)
    with c.rc_context():
        if n_valid:
            if kind == "hexbin":
                hb = axes.hexbin(
                    xs, ys, C=cs, gridsize=gridsize, cmap=cmap, mincnt=1, zorder=2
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
                keep = (
                    np.unique(
                        np.rint(np.linspace(0, n_valid - 1, max_points)).astype(int)
                    )
                    if n_valid > max_points
                    else np.arange(n_valid)
                )
                sc = axes.scatter(
                    xs[keep],
                    ys[keep],
                    c=cs[keep] if cs is not None else "#0072B2",
                    cmap=cmap if cs is not None else None,
                    s=s,
                    alpha=alpha,
                    linewidths=0,
                    rasterized=n_valid > 2000,
                    zorder=2,
                )
                if cs is not None and colorbar:
                    label = (
                        c.depth_label(well.depth_unit)
                        if color_by == "depth"
                        else c.curve_label(color_by or "", _unit(well, color_by or ""))
                    )
                    axes.figure.colorbar(sc, ax=axes, label=label, pad=0.02)
        else:
            _no_data(axes, "no samples with valid NPHI and RHOB")

        phi_dense = np.linspace(0.0, 0.45, 91)
        phi_ticks = np.array([0.0, 0.1, 0.2, 0.3, 0.4])
        for lith in matrix_lines:
            key = lith.strip().lower()
            spec = NEUTRON_DENSITY_MATRICES[key]
            lx, ly = neutron_density_matrix_curve(key, phi_dense, rho_fluid=rho_fluid)
            axes.plot(
                lx * scale_phi,
                ly,
                color=spec["color"],
                linestyle=spec["linestyle"],
                linewidth=1.6,
                label=spec["label"],
                zorder=4,
            )
            if show_porosity_ticks:
                tx, ty = neutron_density_matrix_curve(
                    key, phi_ticks, rho_fluid=rho_fluid
                )
                axes.scatter(
                    tx * scale_phi,
                    ty,
                    color=spec["color"],
                    s=20,
                    zorder=5,
                    edgecolor="white",
                    linewidth=0.5,
                )
                if key == "limestone" or len(matrix_lines) == 1:
                    for p_val, px, py in zip(
                        phi_ticks, tx * scale_phi, ty, strict=True
                    ):
                        axes.annotate(
                            f"{round(float(p_val) * 100)}%",
                            (float(px), float(py)),
                            textcoords="offset points",
                            xytext=(4, -3),
                            fontsize=7.5,
                            color="#222222",
                            zorder=6,
                        )

        default_xlim = (-5.0, 45.0) if in_pct else (-0.05, 0.45)
        axes.set_xlim(*(xlim or default_xlim))
        axes.set_ylim(*(ylim or (3.0, 1.9)))  # inverted density (standard)
        axes.set_xlabel(c.curve_label(nphi_name, _unit(well, nphi_name)))
        axes.set_ylabel(c.curve_label(rhob_name, _unit(well, rhob_name)))
        axes.set_title(
            f"Neutron-Density crossplot ({well.name}, rho_f={rho_fluid:g} g/cc)",
            fontsize=9.5,
        )
        axes.grid(True)
        if matrix_lines:
            axes.legend(loc="lower left", frameon=True, framealpha=0.85, fontsize=7.5)
    axes.set_gid(f"nd_crossplot:{nphi_name}:{rhob_name}")
    _finish(axes, created)
    return axes


# -------------------------------------------- 2. Pickett Plot (Archie Sw lines)
def plot_pickett(
    well: Well,
    porosity: str,
    resistivity: str,
    *,
    a: float = 1.0,
    m: float = 2.0,
    n: float = 2.0,
    rw: float = 0.05,
    sw_lines: Sequence[float] = (1.0, 0.5, 0.25, 0.1),
    porosity_unit: Literal["auto", "fraction", "percent"] = "auto",
    color_by: str | None = None,
    depth_range: tuple[float, float] | None = None,
    xlim: c.Limits | None = None,
    ylim: c.Limits | None = None,
    cmap: str = "viridis",
    s: float = 12.0,
    alpha: float = 0.75,
    max_points: int = 50_000,
    colorbar: bool = True,
    ax: Axes | None = None,
    figsize: tuple[float, float] = (5.8, 5.2),
) -> Axes:
    """Draw a log-log Pickett crossplot with Archie water-saturation iso-lines.

    Plots resistivity (horizontal log axis) against porosity (vertical log axis)
    and overlays ``Rt = a * Rw / (phi^m * Sw^n)`` for every saturation in
    *sw_lines*.

    Parameters
    ----------
    well : Well
        Source well (not modified).
    porosity, resistivity : str
        Porosity and deep-resistivity curve names.
    a, m, n, rw : float, optional
        Archie tortuosity, cementation exponent, saturation exponent, and
        formation-water resistivity (ohm·m). Exposed explicitly as reference
        guide parameters.
    sw_lines : sequence of float, optional
        Water saturations in ``(0, 1]`` for reference iso-lines.
    porosity_unit : {"auto", "fraction", "percent"}, optional
        Whether *porosity* is fractional (``v/v``) or percentage (``%``).
    color_by : str, optional
        Optional curve name or ``"depth"`` for point colours.
    depth_range : tuple of float, optional
        ``(top, base)`` window.

    Returns
    -------
    matplotlib.axes.Axes
        Axes with ``gid`` ``"pickett:<resistivity>:<porosity>"``.

    Notes
    -----
    Archie's equation assumes a clean, clay-free, water-wet formation with
    constant ``Rw``, ``a``, ``m`` and ``n``. Shaly intervals or salinity changes
    shift points away from the clean iso-lines.
    """
    well.get_curve_info(porosity)
    well.get_curve_info(resistivity)
    if color_by not in (None, "depth"):
        assert color_by is not None
        well.get_curve_info(color_by)
    # Validate Archie parameters upfront (even when sw_lines is empty)
    archie_rt(np.array([0.2]), 1.0, a=a, m=m, n=n, rw=rw)
    for sw in sw_lines:
        archie_rt(np.array([0.2]), sw, a=a, m=m, n=n, rw=rw)

    depth, pv = _window_values(well, porosity, depth_range)
    _, rv = _window_values(well, resistivity, depth_range)
    cv = depth if color_by == "depth" else None
    if color_by not in (None, "depth"):
        assert color_by is not None
        _, cv = _window_values(well, color_by, depth_range)

    ok = np.isfinite(pv) & np.isfinite(rv) & (pv > 0) & (rv > 0)
    if cv is not None:
        ok &= np.isfinite(cv)
    xs, ys = rv[ok], pv[ok]
    cs = cv[ok] if cv is not None else None
    n_valid = int(xs.size)

    in_pct = _is_percent_porosity(_unit(well, porosity), ys, porosity_unit)
    scale_phi = 100.0 if in_pct else 1.0

    axes, created = _new_axes(ax, figsize)
    with c.rc_context():
        if n_valid:
            keep = (
                np.unique(np.rint(np.linspace(0, n_valid - 1, max_points)).astype(int))
                if n_valid > max_points
                else np.arange(n_valid)
            )
            sc = axes.scatter(
                xs[keep],
                ys[keep],
                c=cs[keep] if cs is not None else "#0072B2",
                cmap=cmap if cs is not None else None,
                s=s,
                alpha=alpha,
                linewidths=0,
                rasterized=n_valid > 2000,
                zorder=2,
            )
            if cs is not None and colorbar:
                label = (
                    c.depth_label(well.depth_unit)
                    if color_by == "depth"
                    else c.curve_label(color_by or "", _unit(well, color_by or ""))
                )
                axes.figure.colorbar(sc, ax=axes, label=label, pad=0.02)
        else:
            _no_data(axes, "no strictly positive porosity and resistivity samples")

        phi_line = np.geomspace(0.01, 0.5, 80)
        line_colors = ("#1B4F72", "#2874A6", "#D4AC0D", "#C0392B", "#7D3C98")
        for idx, sw in enumerate(sorted(sw_lines, reverse=True)):
            rt_vals = archie_rt(phi_line, sw, a=a, m=m, n=n, rw=rw)
            col = line_colors[idx % len(line_colors)]
            axes.plot(
                rt_vals,
                phi_line * scale_phi,
                color=col,
                linestyle="-" if sw == 1.0 else "--",
                linewidth=1.5 if sw == 1.0 else 1.2,
                label=f"Sw = {sw * 100:g}%",
                zorder=4,
            )

        axes.set_xscale("log")
        axes.set_yscale("log")
        default_ylim = (1.0, 50.0) if in_pct else (0.01, 0.5)
        axes.set_xlim(
            *(xlim or (c.auto_limits(xs, "log") if n_valid else (0.1, 1000.0)))
        )
        axes.set_ylim(*(ylim or default_ylim))
        c.format_log_axis(axes.xaxis)
        c.format_log_axis(axes.yaxis)
        axes.set_xlabel(c.curve_label(resistivity, _unit(well, resistivity)))
        axes.set_ylabel(c.curve_label(porosity, _unit(well, porosity)))
        axes.set_title(
            f"Pickett plot ({well.name}: a={a:g}, m={m:g}, n={n:g}, Rw={rw:g})",
            fontsize=9,
        )
        axes.grid(True, which="both", alpha=0.3)
        if sw_lines:
            axes.legend(loc="lower left", frameon=True, framealpha=0.85, fontsize=7.5)
    axes.set_gid(f"pickett:{resistivity}:{porosity}")
    _finish(axes, created)
    return axes


# -------------------------------------------- 3. Multi-Curve Pairplot Matrix
def plot_pairplot(
    well: Well,
    curves: Sequence[str] | None = None,
    *,
    color_by: str | None = None,
    depth_range: tuple[float, float] | None = None,
    method: Literal["pearson", "spearman"] = "spearman",
    kind: Literal["scatter", "hexbin"] = "scatter",
    kde: bool = True,
    cmap: str = "viridis",
    max_points: int = 10_000,
    figsize: tuple[float, float] | None = None,
) -> Figure:
    """Draw a pairwise matrix of crossplots, marginal distributions and correlations.

    * **Diagonal**: histogram + optional Gaussian KDE per curve.
    * **Lower triangle**: crossplot (scatter or hexbin), optionally coloured by
      *color_by*.
    * **Upper triangle**: annotated correlation badge (Pearson or Spearman) with
      sample count.

    Raises
    ------
    ValueError
        If fewer than two curves are selected or *method* / *kind* is invalid.
    """
    names = resolve_curves(well, curves)
    if len(names) < 2:
        msg = "At least two curves are required for a pairplot."
        raise ValueError(msg)
    if kind not in ("scatter", "hexbin"):
        msg = f"kind must be 'scatter' or 'hexbin', got {kind!r}."
        raise ValueError(msg)
    if color_by not in (None, "depth"):
        assert color_by is not None
        well.get_curve_info(color_by)

    corr = correlation_matrix(well, names, method=method, depth_range=depth_range)
    corr_arr = corr.to_numpy(dtype=np.float64)
    n = len(names)
    depth = np.asarray(well.depth, dtype=np.float64)
    in_win = (
        np.ones(depth.size, dtype=bool)
        if depth_range is None
        else (depth >= depth_range[0]) & (depth <= depth_range[1])
    )
    arrays = {
        nm: np.asarray(well.get_curve(nm).to_numpy(), dtype=np.float64)[in_win]
        for nm in names
    }
    cv: NDArray[np.float64] | None = None
    if color_by == "depth":
        cv = depth[in_win]
    elif color_by is not None:
        cv = np.asarray(well.get_curve(color_by).to_numpy(), dtype=np.float64)[in_win]

    plt = c.pyplot()
    cm = c.pyplot().get_cmap("RdBu_r")
    size = figsize or (2.15 * n + 0.6, 2.05 * n + 0.6)
    with c.rc_context():
        fig, axes = plt.subplots(n, n, figsize=size, squeeze=False)
        for i in range(n):
            for j in range(n):
                ax = axes[i, j]
                ni, nj = names[i], names[j]
                if i == j:
                    ax.set_gid(f"pair:diag:{ni}")
                    v = arrays[ni][np.isfinite(arrays[ni])]
                    col = c.default_color(i, ni)
                    if v.size:
                        edges = np.histogram_bin_edges(v, bins="auto")
                        ax.hist(
                            v,
                            bins=edges,
                            density=True,
                            color=col,
                            alpha=0.7,
                            edgecolor="white",
                            linewidth=0.3,
                        )
                        if kde and v.size >= 3 and float(np.ptp(v)) > 0:
                            from scipy.stats import gaussian_kde

                            est = gaussian_kde(v)
                            xg = np.linspace(float(v.min()), float(v.max()), 100)
                            ax.plot(xg, est(xg), color="#1B2631", linewidth=1.0)
                    else:
                        _no_data(ax, "no data")
                    ax.set_yticks([])
                elif i > j:
                    ax.set_gid(f"pair:scatter:{nj}:{ni}")
                    xv, yv = arrays[nj], arrays[ni]
                    ok = np.isfinite(xv) & np.isfinite(yv)
                    if cv is not None:
                        ok &= np.isfinite(cv)
                    xs, ys = xv[ok], yv[ok]
                    cs = cv[ok] if cv is not None else None
                    if xs.size:
                        if kind == "hexbin":
                            ax.hexbin(xs, ys, C=cs, gridsize=22, cmap=cmap, mincnt=1)
                        else:
                            keep = (
                                np.unique(
                                    np.rint(
                                        np.linspace(0, xs.size - 1, max_points)
                                    ).astype(int)
                                )
                                if xs.size > max_points
                                else np.arange(xs.size)
                            )
                            ax.scatter(
                                xs[keep],
                                ys[keep],
                                c=cs[keep] if cs is not None else "#0072B2",
                                cmap=cmap if cs is not None else None,
                                s=6,
                                alpha=0.6,
                                linewidths=0,
                                rasterized=xs.size > 1500,
                            )
                    else:
                        _no_data(ax, "no overlap")
                    ax.grid(True, alpha=0.25)
                else:
                    ax.set_gid(f"pair:corr:{ni}:{nj}")
                    r = float(corr_arr[i, j])
                    n_ov = int(
                        (np.isfinite(arrays[ni]) & np.isfinite(arrays[nj])).sum()
                    )
                    ax.set_xticks([])
                    ax.set_yticks([])
                    if np.isfinite(r):
                        bg = cm(0.5 * (r + 1.0))
                        ax.set_facecolor(bg)
                        fg = "white" if abs(r) > 0.55 else "#111111"
                        ax.text(
                            0.5,
                            0.55,
                            f"r = {r:+.2f}",
                            transform=ax.transAxes,
                            ha="center",
                            va="center",
                            fontsize=10,
                            fontweight="bold",
                            color=fg,
                        )
                        ax.text(
                            0.5,
                            0.28,
                            f"n = {n_ov}",
                            transform=ax.transAxes,
                            ha="center",
                            va="center",
                            fontsize=7.5,
                            color=fg,
                        )
                    else:
                        ax.text(
                            0.5,
                            0.5,
                            "n/a",
                            transform=ax.transAxes,
                            ha="center",
                            va="center",
                            color="0.45",
                        )

                if i == n - 1:
                    ax.set_xlabel(c.curve_label(nj, _unit(well, nj)), fontsize=8)
                else:
                    ax.tick_params(axis="x", labelbottom=False)
                if j == 0 and i > 0:
                    ax.set_ylabel(c.curve_label(ni, _unit(well, ni)), fontsize=8)
                elif j == 0 and i == 0:
                    ax.set_ylabel(ni, fontsize=8)
                elif i > j:
                    ax.tick_params(axis="y", labelleft=False)
        fig.suptitle(
            f"{well.name}: pairwise curves ({method.capitalize()} r)",
            fontweight="bold",
        )
        fig.tight_layout(rect=(0, 0, 1, 0.96))
    return cast("Figure", fig)


# -------------------------------------------- 4. Multi-Well Correlation Section
def plot_multiwell_section(
    wells: WellCollection | Iterable[Well],
    curves: str | Sequence[str],
    *,
    tops: Mapping[str, Sequence[FormationTop]] | None = None,
    flatten_on: str | None = None,
    correlate_tops: bool = True,
    shade_zones: bool = False,
    depth_range: tuple[float, float] | None = None,
    shared_limits: bool = True,
    scale: str = "auto",
    missing: Literal["raise", "skip"] = "skip",
    figsize: tuple[float, float] | None = None,
) -> Figure:
    """Plot a multi-well correlation cross-section with formation-top tie lines.

    Each well displays one or more tracks side by side, separated by narrow
    correlation panels connecting matching formation tops between adjacent wells.
    Passing ``flatten_on="<Formation>"`` shifts each well's depth axis relative
    to that marker (stratigraphic flattening on a datum).

    Parameters
    ----------
    wells : WellCollection or iterable of Well
        Wells in left-to-right cross-section order (must share one depth unit).
    curves : str or sequence of str
        One or more curves to display in each well.
    tops : mapping of str to sequence of FormationTop, optional
        Per-well tops override (default: each well's :attr:`Well.tops`).
    flatten_on : str, optional
        Formation top name used as the stratigraphic datum (plotted at depth 0).
    correlate_tops : bool, optional
        Draw dashed correlation lines connecting matching tops between adjacent wells.
    shade_zones : bool, optional
        Shade correlated formation intervals between adjacent wells.
    depth_range : tuple of float, optional
        Explicit ``(top, base)`` window (in datum-relative depth when flattened).
    shared_limits : bool, optional
        Use shared x-limits per curve across all wells (default ``True``).
    scale : {"linear", "log", "auto"}, optional
        Scale rule per curve.
    missing : {"raise", "skip"}, optional
        Behaviour when a well lacks a requested curve or the *flatten_on* datum.
    figsize : tuple of float, optional
        Figure size in inches.

    Returns
    -------
    matplotlib.figure.Figure
        Figure with ``gid`` ``"section:<well>:<curve>"`` for well tracks and
        ``"section:bridge:<i>-<j>"`` for inter-well correlation bridges.
    """
    curve_list = [curves] if isinstance(curves, str) else list(curves)
    if not curve_list:
        msg = "Specify at least one curve to plot."
        raise ValueError(msg)
    if missing not in ("raise", "skip"):
        msg = "missing must be 'raise' or 'skip'."
        raise ValueError(msg)

    raw_wells = list(wells)
    if not raw_wells:
        msg = "At least one well is required."
        raise WellDataError(msg)

    # Resolve per-well tops and filter usable wells
    usable: list[tuple[Well, dict[str, FormationTop], float]] = []
    for w in raw_wells:
        missing_c = [cn for cn in curve_list if cn not in w]
        if missing_c:
            if missing == "raise":
                msg = f"Well {w.name!r} is missing curve(s): {missing_c}."
                raise CurveNotFoundError(msg)
            warnings.warn(
                f"Skipping well {w.name!r}: missing curves {missing_c}.",
                UserWarning,
                stacklevel=2,
            )
            continue
        w_tops = tuple(tops[w.name] if tops and w.name in tops else w.tops)
        top_map = {t.name: t for t in w_tops}
        offset = 0.0
        if flatten_on is not None:
            if flatten_on not in top_map:
                if missing == "raise":
                    msg = f"Well {w.name!r} has no formation top {flatten_on!r}."
                    raise ValueError(msg)
                warnings.warn(
                    f"Skipping well {w.name!r}: no formation top {flatten_on!r}.",
                    UserWarning,
                    stacklevel=2,
                )
                continue
            offset = -top_map[flatten_on].depth
        usable.append((w, top_map, offset))

    if not usable:
        msg = "No wells remained to plot."
        raise WellDataError(msg)
    units = {w.depth_unit for w, _, _ in usable}
    if len(units) > 1:
        msg = f"Wells use different depth units {sorted(units)}; convert them first."
        raise WellDataError(msg)
    depth_unit = next(iter(units))

    # Common vertical window (shifted if flattened)
    ext_tops = [w.top + off for w, _, off in usable if w.n_samples]
    ext_bases = [w.base + off for w, _, off in usable if w.n_samples]
    win_top, win_base = (
        depth_range
        if depth_range is not None
        else (min(ext_tops), max(ext_bases))
        if ext_tops
        else (0.0, 1.0)
    )
    win_top, win_base = c.depth_window(np.array([win_top, win_base]), None, None)

    # Pooled limits & scales per curve
    curve_scales: dict[str, str] = {}
    curve_limits: dict[str, c.Limits] = {}
    for cname in curve_list:
        pooled = np.concatenate(
            [
                np.asarray(w.get_curve(cname).to_numpy(), dtype=np.float64)
                for w, _, _ in usable
            ]
        )
        sc = c.resolve_scale(scale, cname, pooled)
        curve_scales[cname] = sc
        drawn = np.where(pooled > 0, pooled, np.nan) if sc == "log" else pooled
        curve_limits[cname] = (
            (0.45, -0.15) if curve_family(cname) == "NPHI" else c.auto_limits(drawn, sc)
        )

    n_wells = len(usable)
    n_c = len(curve_list)
    # Build columns: [well0 curves..., bridge0-1, well1 curves..., ...]
    col_widths: list[float] = []
    col_roles: list[
        tuple[str, int, int]
    ] = []  # ("track", w_idx, c_idx) or ("bridge", w_idx, w_idx+1)
    for wi in range(n_wells):
        for ci in range(n_c):
            col_widths.append(1.0)
            col_roles.append(("track", wi, ci))
        if wi < n_wells - 1:
            col_widths.append(0.85)
            col_roles.append(("bridge", wi, wi + 1))

    plt = c.pyplot()
    size = figsize or (1.2 + 1.5 * sum(col_widths), 8.2)
    with c.rc_context():
        fig, axes_grid = plt.subplots(
            1,
            len(col_roles),
            sharey=True,
            figsize=size,
            squeeze=False,
            gridspec_kw={"width_ratios": col_widths, "wspace": 0.0},
        )
        axes_row = list(axes_grid[0])
        fig.subplots_adjust(left=0.95 / size[0], right=0.96, top=0.84, bottom=0.06)

        well_axes: list[list[Any]] = [[] for _ in range(n_wells)]
        for ax, (role, a, b) in zip(axes_row, col_roles, strict=True):
            if role == "track":
                w, top_map, offset = usable[a]
                cname = curve_list[b]
                ax.set_gid(f"section:{w.name}:{cname}")
                sc = curve_scales[cname]
                depth_s = np.asarray(w.depth, dtype=np.float64) + offset
                vals_s = np.asarray(w.get_curve(cname).to_numpy(), dtype=np.float64)
                d, v = c.plot_slice(depth_s, vals_s, win_top, win_base)
                if sc == "log":
                    v = np.where(v > 0, v, np.nan)
                col = c.default_color(b, cname)
                ax.plot(
                    v, d, color=col, linewidth=1.0, linestyle=c.default_linestyle(cname)
                )
                ax.set_xscale(sc)
                if shared_limits:
                    lims = curve_limits[cname]
                else:
                    lims = (
                        (0.45, -0.15)
                        if curve_family(cname) == "NPHI"
                        else c.auto_limits(v, sc)
                    )
                ax.set_xlim(*lims)
                if sc == "log":
                    c.format_log_axis(ax.xaxis)
                else:
                    c.prune_edge_ticks(ax.xaxis)
                ax.set_xlabel(
                    c.curve_label(cname, _unit(w, cname)), color=col, fontsize=7.5
                )
                ax.xaxis.set_label_position("top")
                ax.xaxis.tick_top()
                ax.tick_params(axis="x", colors=col, labelsize=7)
                ax.grid(True, alpha=0.3)
                # Horizontal top lines inside the well tracks
                for idx_t, t in enumerate(
                    sorted(top_map.values(), key=lambda x: x.depth)
                ):
                    yt = t.depth + offset
                    if win_top <= yt <= win_base:
                        tcol = (
                            t.color or c.DEFAULT_COLORS[idx_t % len(c.DEFAULT_COLORS)]
                        )
                        ax.axhline(
                            yt, color=tcol, linestyle="--", linewidth=0.9, zorder=4
                        )
                well_axes[a].append(ax)
            else:
                ax.set_gid(f"section:bridge:{a}-{b}")
                ax.set_xlim(0.0, 1.0)
                ax.set_xticks([])
                for side in ("top", "bottom", "left", "right"):
                    ax.spines[side].set_visible(False)
                ax.tick_params(axis="y", left=False, right=False, labelleft=False)
                ax.patch.set_alpha(0.0)
                _, map_a, off_a = usable[a]
                _, map_b, off_b = usable[b]
                shared_names = [
                    t.name
                    for t in sorted(map_a.values(), key=lambda x: x.depth)
                    if t.name in map_b
                ]
                if correlate_tops:
                    for idx_t, tname in enumerate(shared_names):
                        ya = map_a[tname].depth + off_a
                        yb = map_b[tname].depth + off_b
                        tcol = (
                            map_a[tname].color
                            or map_b[tname].color
                            or c.DEFAULT_COLORS[idx_t % len(c.DEFAULT_COLORS)]
                        )
                        ax.plot(
                            [0.0, 1.0],
                            [ya, yb],
                            color=tcol,
                            linestyle="--",
                            linewidth=1.0,
                            zorder=4,
                        )
                        ymid = 0.5 * (ya + yb)
                        if win_top <= ymid <= win_base:
                            ax.text(
                                0.5,
                                ymid,
                                tname.replace("_", " "),
                                ha="center",
                                va="center",
                                fontsize=6.8,
                                color=tcol,
                                fontweight="bold",
                                clip_on=False,
                                bbox={
                                    "facecolor": "white",
                                    "alpha": 0.85,
                                    "edgecolor": "none",
                                    "pad": 1.2,
                                },
                                zorder=6,
                            )
                if shade_zones and len(shared_names) >= 2:
                    for idx_t in range(len(shared_names) - 1):
                        n1, n2 = shared_names[idx_t], shared_names[idx_t + 1]
                        ya1, ya2 = map_a[n1].depth + off_a, map_a[n2].depth + off_a
                        yb1, yb2 = map_b[n1].depth + off_b, map_b[n2].depth + off_b
                        zcol = (
                            map_a[n1].color
                            or c.DEFAULT_FACIES_COLORS[
                                idx_t % len(c.DEFAULT_FACIES_COLORS)
                            ]
                        )
                        ax.fill(
                            [0.0, 1.0, 1.0, 0.0],
                            [ya1, yb1, yb2, ya2],
                            color=zcol,
                            alpha=0.18,
                            linewidth=0,
                            zorder=1,
                        )

        # Well titles centred above each well's track group
        for (w, _, _), w_ax_list in zip(usable, well_axes, strict=True):
            x0 = w_ax_list[0].get_position().x0
            x1 = w_ax_list[-1].get_position().x1
            fig.text(
                0.5 * (x0 + x1),
                0.92,
                w.name,
                ha="center",
                va="bottom",
                fontsize=9.5,
                fontweight="bold",
            )

        axes_row[0].set_ylim(win_base, win_top)
        ylabel = (
            f"Depth relative to {flatten_on} [{depth_unit}]"
            if flatten_on
            else c.depth_label(depth_unit)
        )
        axes_row[0].set_ylabel(ylabel)
        for ax in axes_row[1:]:
            ax.tick_params(axis="y", labelleft=False)
        title = (
            f"Multi-well stratigraphic section (flattened on {flatten_on})"
            if flatten_on
            else "Multi-well correlation section"
        )
        fig.suptitle(title, y=0.98, fontweight="bold")
    return cast("Figure", fig)


# -------------------------------------------- 5. Before / After Comparison
def plot_before_after(
    raw: Well,
    processed: Well,
    curves: str | Iterable[str] | None = None,
    *,
    depth_range: tuple[float, float] | None = None,
    show_residual: bool = True,
    highlight_changed: bool = True,
    raw_label: str = "Raw",
    processed_label: str = "Processed",
    figsize: tuple[float, float] | None = None,
) -> Figure:
    """Compare raw versus processed well curves and optionally show residuals.

    Designed for visually verifying Phase 2 preprocessing (gap filling,
    smoothing, outlier masking, depth shifting) without modifying either well.

    Parameters
    ----------
    raw, processed : Well
        Before and after wells (must share one depth unit).
    curves : str or iterable of str, optional
        Curves to compare (default: curves common to both wells).
    depth_range : tuple of float, optional
        ``(top, base)`` window.
    show_residual : bool, optional
        Add a ``processed - raw`` residual track next to each curve when both
        wells share the same depth grid (default ``True``).
    highlight_changed : bool, optional
        Mark newly filled samples (NaN -> finite) and newly masked samples
        (finite -> NaN) when depth grids match.
    raw_label, processed_label : str, optional
        Legend labels.
    figsize : tuple of float, optional
        Figure size in inches.

    Returns
    -------
    matplotlib.figure.Figure
        Figure with ``gid`` ``"before_after:<curve>"`` and (when shown)
        ``"residual:<curve>"``.
    """
    if raw.depth_unit != processed.depth_unit:
        msg = (
            f"Depth unit mismatch: raw has {raw.depth_unit!r}, "
            f"processed has {processed.depth_unit!r}."
        )
        raise WellDataError(msg)
    if curves is None:
        names = [cn for cn in raw.curves if cn in processed]
        if not names:
            msg = "raw and processed wells have no curves in common."
            raise WellDataError(msg)
    else:
        names = resolve_curves(raw, curves)
        for cn in names:
            processed.get_curve_info(cn)

    same_grid = bool(
        raw.depth.shape == processed.depth.shape
        and np.allclose(raw.depth, processed.depth, rtol=1e-9, atol=1e-9)
    )
    do_res = show_residual and same_grid

    tops = [w.top for w in (raw, processed) if w.n_samples]
    bases = [w.base for w in (raw, processed) if w.n_samples]
    top, base = (
        depth_range
        if depth_range is not None
        else (min(tops), max(bases))
        if tops
        else (0.0, 1.0)
    )
    top, base = c.depth_window(np.array([top, base]), None, None)

    ncols = len(names) * (2 if do_res else 1)
    width_ratios = [1.4, 0.9] * len(names) if do_res else [1.0] * len(names)
    plt = c.pyplot()
    size = figsize or (1.1 + 1.9 * sum(width_ratios), 8.0)

    with c.rc_context():
        fig, axes_grid = plt.subplots(
            1,
            ncols,
            sharey=True,
            figsize=size,
            squeeze=False,
            gridspec_kw={"width_ratios": width_ratios, "wspace": 0.12},
        )
        row = list(axes_grid[0])
        for idx, cname in enumerate(names):
            ax = row[2 * idx] if do_res else row[idx]
            ax.set_gid(f"before_after:{cname}")
            dr, vr = c.plot_slice(
                np.asarray(raw.depth, dtype=np.float64),
                np.asarray(raw.get_curve(cname).to_numpy(), dtype=np.float64),
                top,
                base,
            )
            dp, vp = c.plot_slice(
                np.asarray(processed.depth, dtype=np.float64),
                np.asarray(processed.get_curve(cname).to_numpy(), dtype=np.float64),
                top,
                base,
            )
            col = c.default_color(idx, cname)
            ax.plot(
                vr,
                dr,
                color="#888888",
                linestyle="--",
                linewidth=1.0,
                label=raw_label,
                zorder=2,
            )
            ax.plot(vp, dp, color=col, linewidth=1.2, label=processed_label, zorder=3)
            if highlight_changed and same_grid and dr.size == dp.size:
                filled = ~np.isfinite(vr) & np.isfinite(vp)
                masked = np.isfinite(vr) & ~np.isfinite(vp)
                if filled.any():
                    ax.scatter(
                        vp[filled],
                        dp[filled],
                        marker="^",
                        s=18,
                        color="#009E73",
                        label=f"filled ({int(filled.sum())})",
                        zorder=4,
                    )
                if masked.any():
                    ax.scatter(
                        vr[masked],
                        dr[masked],
                        marker="x",
                        s=22,
                        color="#B3261E",
                        label=f"masked ({int(masked.sum())})",
                        zorder=4,
                    )
            ax.set_xlabel(c.curve_label(cname, _unit(raw, cname)))
            ax.xaxis.set_label_position("top")
            ax.xaxis.tick_top()
            ax.grid(True, alpha=0.35)
            ax.legend(loc="lower right", frameon=True, framealpha=0.85, fontsize=7)

            if do_res:
                rax = row[2 * idx + 1]
                rax.set_gid(f"residual:{cname}")
                diff = vp - vr
                rax.axvline(0.0, color="#444444", linewidth=0.8, linestyle="--")
                rax.plot(diff, dp, color="#D55E00", linewidth=0.9)
                fin = diff[np.isfinite(diff)]
                if fin.size:
                    rmse = float(np.sqrt(np.mean(fin**2)))
                    rax.set_xlabel(f"Δ{cname}\nRMSE={rmse:.3g}", fontsize=7.5)
                else:
                    rax.set_xlabel(f"Δ{cname}", fontsize=7.5)
                    _no_data(rax, "no overlap")
                rax.xaxis.set_label_position("top")
                rax.xaxis.tick_top()
                rax.grid(True, alpha=0.3)

        row[0].set_ylim(base, top)
        row[0].set_ylabel(c.depth_label(raw.depth_unit))
        for ax in row[1:]:
            ax.tick_params(axis="y", labelleft=False)
        fig.subplots_adjust(left=0.95 / size[0], right=0.97, top=0.86, bottom=0.06)
        fig.suptitle(
            f"{raw.name}: {raw_label} vs {processed_label}",
            y=0.97,
            fontweight="bold",
        )
    return cast("Figure", fig)


# -------------------------------------------- 6. Outlier Diagnostics Panel
def plot_outlier_diagnostics(
    well: Well,
    outliers: OutlierResult,
    *,
    curves: str | Iterable[str] | None = None,
    depth_range: tuple[float, float] | None = None,
    figsize: tuple[float, float] | None = None,
) -> Figure:
    """Visualise flagged outliers from :func:`detect_outliers` along depth.

    Draws each curve against inverted depth, overlays flagged samples as red
    markers, and draws threshold fences whenever *outliers.bounds* has finite
    limits for that curve.

    Returns
    -------
    matplotlib.figure.Figure
        Figure with axes ``gid`` ``"outliers:<curve>"``.
    """
    available = list(outliers.flags.keys())
    if curves is None:
        names = available
    else:
        names = [curves] if isinstance(curves, str) else list(curves)
        for cn in names:
            if cn not in outliers.flags:
                msg = f"Curve {cn!r} not in OutlierResult (has {available})."
                raise CurveNotFoundError(msg)
    if not names:
        msg = "OutlierResult contains no curves."
        raise ValueError(msg)

    top, base = c.depth_window(
        np.asarray(well.depth, dtype=np.float64),
        *(depth_range or (None, None)),
    )
    depth = np.asarray(well.depth, dtype=np.float64)
    order = np.argsort(depth, kind="stable")
    d_sorted = depth[order]
    in_win = (d_sorted >= top) & (d_sorted <= base)

    plt = c.pyplot()
    size = figsize or (1.1 + 2.3 * len(names), 8.0)
    with c.rc_context():
        fig, axes_grid = plt.subplots(
            1,
            len(names),
            sharey=True,
            figsize=size,
            squeeze=False,
            gridspec_kw={"wspace": 0.08},
        )
        row = list(axes_grid[0])
        for idx, (ax, cname) in enumerate(zip(row, names, strict=True)):
            ax.set_gid(f"outliers:{cname}")
            vals = np.asarray(well.get_curve(cname).to_numpy(), dtype=np.float64)[order]
            flags = np.asarray(outliers.flags[cname], dtype=bool)[order]
            dw, vw, fw = d_sorted[in_win], vals[in_win], flags[in_win]
            col = c.default_color(idx, cname)
            ax.plot(vw, dw, color=col, linewidth=0.95, zorder=2)
            flagged_valid = fw & np.isfinite(vw)
            n_flag = int(flagged_valid.sum())
            n_fin = int(np.isfinite(vw).sum())
            if n_flag:
                ax.scatter(
                    vw[flagged_valid],
                    dw[flagged_valid],
                    color="#B3261E",
                    s=24,
                    zorder=4,
                    label=f"flagged ({n_flag})",
                )
            if outliers.method == "range":
                limits_param = outliers.params.get("limits")
                lo_b: float | None = None
                hi_b: float | None = None
                if isinstance(limits_param, Mapping) and cname in limits_param:
                    pair = limits_param[cname]
                    if isinstance(pair, Sequence) and len(pair) == 2:
                        lo_b, hi_b = pair[0], pair[1]
                else:
                    lo_b = outliers.params.get("lower")
                    hi_b = outliers.params.get("upper")
                if lo_b is not None and np.isfinite(lo_b):
                    ax.axvline(
                        float(lo_b), color="#D55E00", linestyle="--", linewidth=0.8
                    )
                if hi_b is not None and np.isfinite(hi_b):
                    ax.axvline(
                        float(hi_b), color="#D55E00", linestyle="--", linewidth=0.8
                    )
            pct = (100.0 * n_flag / n_fin) if n_fin else 0.0
            ax.set_xlabel(
                f"{c.curve_label(cname, _unit(well, cname))}\n"
                f"{n_flag} flagged ({pct:.1f}%)",
                fontsize=8,
            )
            ax.xaxis.set_label_position("top")
            ax.xaxis.tick_top()
            ax.grid(True, alpha=0.3)
            if n_flag:
                ax.legend(loc="lower right", frameon=True, framealpha=0.85, fontsize=7)

        row[0].set_ylim(base, top)
        row[0].set_ylabel(c.depth_label(well.depth_unit))
        for ax in row[1:]:
            ax.tick_params(axis="y", labelleft=False)
        fig.subplots_adjust(left=0.95 / size[0], right=0.97, top=0.86, bottom=0.06)
        fig.suptitle(
            f"Outlier diagnostics ({well.name}, method={outliers.method})",
            y=0.97,
            fontweight="bold",
        )
    return cast("Figure", fig)


# -------------------------------------------- 7. Multi-Well Curve Availability
def plot_curve_availability(
    wells: WellCollection | Iterable[Well],
    *,
    curves: Sequence[str] | None = None,
    show_percent: bool = True,
    cmap: str = "YlGn",
    ax: Axes | None = None,
    figsize: tuple[float, float] | None = None,
) -> Axes:
    """Plot a multi-well curve inventory heatmap showing valid data coverage (%).

    Cells where a curve is absent from a well are drawn light grey and labelled
    ``"—"``; present curves are shaded from 0 % to 100 % valid samples.

    Returns
    -------
    matplotlib.axes.Axes
        Axes with ``gid`` ``"availability"``.
    """
    col = wells if isinstance(wells, WellCollection) else WellCollection(wells)
    if len(col) == 0:
        msg = "WellCollection is empty."
        raise WellDataError(msg)
    curve_names = list(curves) if curves is not None else col.all_curves()
    if not curve_names:
        msg = "No curves available to display."
        raise ValueError(msg)

    well_names = col.names
    mat = np.full((len(well_names), len(curve_names)), np.nan, dtype=np.float64)
    for i, w in enumerate(col):
        n_samp = w.n_samples
        for j, cname in enumerate(curve_names):
            if cname in w:
                if n_samp == 0:
                    mat[i, j] = 0.0
                else:
                    arr = np.asarray(w.get_curve(cname).to_numpy(), dtype=np.float64)
                    mat[i, j] = 100.0 * float(np.isfinite(arr).mean())

    size = figsize or (1.5 + 0.75 * len(curve_names), 1.2 + 0.5 * len(well_names))
    axes, created = _new_axes(ax, size)
    with c.rc_context():
        cmap_obj = c.pyplot().get_cmap(cmap).with_extremes(bad="#E5E7EB")
        im = axes.imshow(mat, cmap=cmap_obj, vmin=0.0, vmax=100.0, aspect="auto")
        axes.set_xticks(
            range(len(curve_names)), labels=curve_names, rotation=45, ha="right"
        )
        axes.set_yticks(range(len(well_names)), labels=well_names)
        if show_percent:
            for i in range(len(well_names)):
                for j in range(len(curve_names)):
                    val = float(mat[i, j])
                    if np.isnan(val):
                        axes.text(
                            j,
                            i,
                            "—",
                            ha="center",
                            va="center",
                            fontsize=8,
                            color="#6B7280",
                        )
                    else:
                        axes.text(
                            j,
                            i,
                            f"{val:.0f}%",
                            ha="center",
                            va="center",
                            fontsize=7.5,
                            color="white" if val >= 65.0 else "#111827",
                        )
        axes.figure.colorbar(im, ax=axes, label="Valid coverage [%]", pad=0.02)
        axes.set_title("Multi-well curve availability & coverage")
    axes.set_gid("availability")
    _finish(axes, created)
    return axes


# -------------------------------------------- 8. Interactive Plotly QC Report
def plot_qc_report_plotly(
    report: WellQCReport,
    *,
    theme: str = "publication",
    sort_by: Literal["original", "missing", "problems", "name"] = "original",
    severities: Sequence[Literal["error", "warning", "info"]] | None = None,
    title: str | None = None,
) -> Any:
    """Build an interactive Plotly dashboard for a :class:`WellQCReport`.

    Displays interactive missing-data (%) bars, problem-sample counts with hover
    tooltips, and a colour-coded Findings table.

    Parameters
    ----------
    report : WellQCReport
        Report to render.
    theme : {"publication", "presentation", "dark", "high_contrast"}, optional
        Visual theme (``"dark"`` selects ``plotly_dark``).
    sort_by : {"original", "missing", "problems", "name"}, optional
        Curve ordering.
    severities : sequence of {"error", "warning", "info"}, optional
        Filter the Findings table by severity.
    title : str, optional
        Optional custom dashboard title.

    Returns
    -------
    plotly.graph_objects.Figure
        Interactive dashboard figure.
    """
    from geomatrix.utils.optional import import_optional

    c.resolve_theme(theme)
    if sort_by not in ("original", "missing", "problems", "name"):
        msg = (
            "sort_by must be 'original', 'missing', 'problems' or 'name', "
            f"got {sort_by!r}."
        )
        raise ValueError(msg)

    go = import_optional("plotly.graph_objects", "visualization")
    subplots = import_optional("plotly.subplots", "visualization")

    problem_cols = ("n_inf", "n_null_value", "n_out_of_range", "n_outliers")
    curves = report.curves.copy()
    if len(curves):
        if sort_by == "missing":
            curves = curves.sort_values(
                "pct_missing", ascending=False, na_position="last", kind="mergesort"
            )
        elif sort_by == "problems":
            totals = curves[list(problem_cols)].fillna(0).sum(axis=1)
            curves = curves.iloc[np.argsort(-totals.to_numpy(), kind="stable")]
        elif sort_by == "name":
            curves = curves.sort_index(kind="mergesort")

    is_dark = theme == "dark"
    warn_pct = float(report.settings["missing_warn_pct"])
    sev_order = {"error": 0, "warning": 1, "info": 2}
    issues = sorted(
        [i for i in report.issues if severities is None or i.severity in severities],
        key=lambda i: sev_order.get(i.severity, 9),
    )

    fig = subplots.make_subplots(
        rows=1,
        cols=3,
        specs=[[{"type": "xy"}, {"type": "xy"}, {"type": "table"}]],
        column_widths=[0.27, 0.31, 0.42],
        subplot_titles=(
            "Missing samples [%]",
            "Problem samples [count]",
            f"Findings ({len(issues)})",
        ),
        horizontal_spacing=0.07,
    )

    if len(curves):
        names = list(curves.index)
        pct = curves["pct_missing"].fillna(0.0).to_numpy(dtype=float)
        bar_cols = ["#EF4444" if v >= warn_pct else "#0EA5E9" for v in pct]
        fig.add_trace(
            go.Bar(
                y=names,
                x=pct,
                orientation="h",
                marker={"color": bar_cols},
                text=[f"{v:.1f}%" if v > 0 else "" for v in pct],
                textposition="outside",
                name="Missing %",
                showlegend=False,
                hovertemplate="%{y}: %{x:.2f}% missing<extra></extra>",
            ),
            row=1,
            col=1,
        )
        fig.add_vline(
            x=warn_pct,
            line_dash="dash",
            line_color="#D97706",
            annotation_text=f"warn {warn_pct:g}%",
            annotation_position="top right",
            row=1,
            col=1,
        )
        for col_name, label, colr in (
            ("n_inf", "infinite", "#DC2626"),
            ("n_null_value", "null value kept", "#9333EA"),
            ("n_out_of_range", "out of range", "#F59E0B"),
            ("n_outliers", "outliers", "#0D9488"),
        ):
            vals = curves[col_name].fillna(0).to_numpy(dtype=int)
            fig.add_trace(
                go.Bar(
                    y=names,
                    x=vals,
                    orientation="h",
                    name=label,
                    marker={"color": colr},
                    hovertemplate=f"%{{y}} ({label}): %{{x}}<extra></extra>",
                ),
                row=1,
                col=2,
            )

    # Findings table
    if issues:
        sev_bg = (
            {"error": "#3B181E", "warning": "#332814", "info": "#1E293B"}
            if is_dark
            else {"error": "#FEF2F2", "warning": "#FFFBEB", "info": "#F8FAFC"}
        )
        row_bg = [sev_bg.get(i.severity, sev_bg["info"]) for i in issues]
        fig.add_trace(
            go.Table(
                columnwidth=[58, 72, 230],
                header={
                    "values": ["<b>Severity</b>", "<b>Curve</b>", "<b>Finding</b>"],
                    "fill_color": "#1E293B" if is_dark else "#E2E8F0",
                    "font": {
                        "color": "#F8FAFC" if is_dark else "#0F172A",
                        "size": 11,
                    },
                    "align": "left",
                },
                cells={
                    "values": [
                        [i.severity.upper() for i in issues],
                        [i.curve or "—" for i in issues],
                        [f"{i.code}: {i.message}" for i in issues],
                    ],
                    "fill_color": [row_bg, row_bg, row_bg],
                    "font": {
                        "color": "#E2E8F0" if is_dark else "#1E293B",
                        "size": 10.5,
                    },
                    "align": "left",
                    "height": 26,
                },
            ),
            row=1,
            col=3,
        )
    else:
        fig.add_trace(
            go.Table(
                header={"values": ["<b>Status</b>"], "align": "left"},
                cells={
                    "values": [["No findings — all QC checks passed."]],
                    "fill_color": "#132A1F" if is_dark else "#F0FDF4",
                    "font": {"color": "#4ADE80" if is_dark else "#15803D"},
                    "align": "left",
                },
            ),
            row=1,
            col=3,
        )

    status = "PASSED" if report.passed else "FAILED"
    fig.update_yaxes(autorange="reversed", row=1, col=1)
    fig.update_yaxes(autorange="reversed", row=1, col=2)
    fig.update_xaxes(range=[0, 108], row=1, col=1)
    fig.update_layout(
        title={
            "text": title
            or (
                f"QC report: {report.well['name']} - {status} "
                f"({len(report.errors)} error(s), {len(report.warnings)} warning(s))"
            ),
            "x": 0.5,
        },
        barmode="group",
        template="plotly_dark" if is_dark else "simple_white",
        height=max(460, 220 + 34 * max(len(curves), len(issues), 6)),
        legend={
            "orientation": "h",
            "yanchor": "bottom",
            "y": -0.14,
            "xanchor": "center",
            "x": 0.44,
        },
        margin={"t": 85, "l": 70, "r": 25, "b": 60},
    )
    return fig


__all__ = [
    "NEUTRON_DENSITY_MATRICES",
    "NEUTRON_DENSITY_POROSITY_GRID",
    "archie_rt",
    "neutron_density_matrix_curve",
    "plot_before_after",
    "plot_curve_availability",
    "plot_multiwell_section",
    "plot_neutron_density_crossplot",
    "plot_outlier_diagnostics",
    "plot_pairplot",
    "plot_pickett",
    "plot_qc_report_plotly",
]

"""Example 7: advanced well-log analysis and publication visualisations.

Demonstrates formation tops, zonal statistics, cross-correlation depth-shift
correction, industry templates (triple combo with RHOB-NPHI crossover), discrete
facies tracks, dark theme, Neutron-Density and Pickett crossplots, pairplots,
before/after residual plots, outlier diagnostics, multi-well stratigraphic
correlation sections, and multi-well curve availability maps.

Run (requires ``pip install "geomatrix[visualization]"``)::

    python examples/well_logs/07_advanced_well_and_visualisation.py --out ./figs
    python examples/well_logs/07_advanced_well_and_visualisation.py --out ./figs --show
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path

import numpy as np


def _make_petro_well(name: str, *, top: float = 1800.0, seed: int = 0):
    """Build a synthetic multi-zone well with tops, facies, gas sand, and a gap."""
    from geomatrix.well import CurveInfo, FormationTop, Well

    rng = np.random.default_rng(seed)
    n = 240
    depth = top + 0.5 * np.arange(n)  # 120 m interval
    k = np.linspace(0.0, 1.0, n)

    # Three formations: Upper Cap Shale, Gas Reservoir Sand, Lower Carbonate
    gr = np.where(k < 0.30, 108.0, np.where(k < 0.68, 32.0, 24.0)) + rng.normal(
        0, 5.0, n
    )
    rhob = np.where(k < 0.30, 2.52, np.where(k < 0.68, 2.16, 2.48)) + rng.normal(
        0, 0.025, n
    )
    nphi = np.where(k < 0.30, 0.34, np.where(k < 0.68, 0.16, 0.14)) + rng.normal(
        0, 0.015, n
    )
    rt = np.where(k < 0.30, 2.2, np.where(k < 0.68, 42.0, 15.0)) * np.exp(
        rng.normal(0, 0.12, n)
    )
    rmed = rt * 0.72
    rxo = rt * 0.38
    dt = np.where(k < 0.30, 94.0, np.where(k < 0.68, 82.0, 62.0)) + rng.normal(
        0, 1.8, n
    )
    bs = np.full(n, 8.5)
    cali = np.where(k < 0.30, 9.4, 8.55) + rng.normal(0, 0.08, n)
    facies = np.where(k < 0.30, 0.0, np.where(k < 0.68, 1.0, 2.0))

    # Realistic logging gap & one spike for preprocessing diagnostics
    gr[45:51] = np.nan
    gr[140] = 285.0
    # Second gamma-ray pass shifted upward by 1.5 m (needs +1.5 m shift to align)
    gr_run2 = np.interp(depth + 1.5, depth, np.nan_to_num(gr, nan=60.0))

    tops = [
        FormationTop("Cap_Shale", top, description="Marine seal", color="#7D8C75"),
        FormationTop(
            "Reservoir_Sand",
            top + 36.0,
            description="Clean gas sandstone",
            color="#D4AC0D",
        ),
        FormationTop(
            "Lower_Carbonate",
            top + 81.5,
            description="Tight limestone",
            color="#1F77B4",
        ),
    ]
    return Well(
        name,
        depth,
        {
            "GR": gr,
            "GR_RUN2": gr_run2,
            "RHOB": rhob,
            "NPHI": nphi,
            "RT": rt,
            "RMED": rmed,
            "RXO": rxo,
            "DT": dt,
            "CALI": cali,
            "BS": bs,
            "FACIES": facies,
        },
        curve_info={
            "GR": CurveInfo("GR", "GAPI", "Gamma ray"),
            "GR_RUN2": CurveInfo("GR_RUN2", "GAPI", "Repeat pass GR"),
            "RHOB": CurveInfo("RHOB", "g/cc", "Bulk density"),
            "NPHI": CurveInfo("NPHI", "v/v", "Neutron porosity"),
            "RT": CurveInfo("RT", "ohm.m", "Deep resistivity"),
            "RMED": CurveInfo("RMED", "ohm.m", "Medium resistivity"),
            "RXO": CurveInfo("RXO", "ohm.m", "Shallow resistivity"),
            "DT": CurveInfo("DT", "us/ft", "Compressional slowness"),
            "CALI": CurveInfo("CALI", "in", "Caliper"),
            "BS": CurveInfo("BS", "in", "Bit size"),
            "FACIES": CurveInfo("FACIES", "", "Electrofacies code"),
        },
        depth_unit="m",
        tops=tops,
    )


def main(argv: list[str] | None = None) -> int:
    """Run the advanced well-log & Phase 3 visualisation showcase."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, default=Path("geomatrix_advanced_figures"))
    parser.add_argument("--show", action="store_true", help="open interactive windows")
    args = parser.parse_args(argv)
    if not args.show:
        os.environ.setdefault("MPLBACKEND", "Agg")

    import matplotlib.pyplot as plt

    from geomatrix.well import WellCollection
    from geomatrix.well.visualization import (
        WellLogPlot,
        plot_before_after,
        plot_curve_availability,
        plot_multiwell_section,
        plot_neutron_density_crossplot,
        plot_outlier_diagnostics,
        plot_pairplot,
        plot_pickett,
        save_figure,
    )

    args.out.mkdir(parents=True, exist_ok=True)
    saved: list[Path] = []

    def keep(fig, name: str) -> None:
        saved.append(save_figure(fig, args.out / name, dpi=200, overwrite=True))
        if args.show:
            plt.show()
        else:
            plt.close(fig)

    well = _make_petro_well("NORTH-1", top=1800.0, seed=10)

    # 1. Zonal statistics, descriptive summary & depth-shift estimation
    zstats = well.zonal_statistics(["GR", "RHOB", "NPHI"])
    shift_res = well.estimate_depth_shift("GR", "GR_RUN2", max_shift=4.0)
    print(
        f"Computed zonal stats ({len(zstats)} rows); "
        f"estimated shift = {shift_res.shift:+.2f} m"
    )

    # 2. Triple-combo template with depth track, header, facies, pay zone & crossover
    triple = (
        WellLogPlot.template(well, "triple_combo", depth_track=True, show_header=True)
        .add_facies_track(
            "FACIES",
            classes={0: "Shale", 1: "Sandstone", 2: "Limestone"},
            hatches={0: "--", 1: "..", 2: "++"},
        )
        .add_zone(1836.0, 1881.5, label="Target Pay")
        .add_reference_line(0, 75.0, label="Shale")
    )
    saved.append(triple.save(args.out / "triple_combo.png", overwrite=True))
    try:
        saved.append(triple.save(args.out / "triple_combo.html", overwrite=True))
    except ImportError:
        pass

    # 3. Dark-theme quad combo
    quad_dark = WellLogPlot.template(well, "quad_combo", theme="dark", show_header=True)
    saved.append(quad_dark.save(args.out / "quad_combo_dark.png", overwrite=True))

    # 4. Classic petrophysical diagnostic crossplots
    keep(
        plot_neutron_density_crossplot(well, color_by="GR").figure,
        "neutron_density.png",
    )
    keep(
        plot_pickett(
            well, "NPHI", "RT", a=1.0, m=2.0, n=2.0, rw=0.05, color_by="GR"
        ).figure,
        "pickett.png",
    )
    keep(
        plot_pairplot(well, ["GR", "RHOB", "NPHI", "DT"], color_by="depth"),
        "pairplot.png",
    )

    # 5. Preprocessing diagnostics: outliers & before/after residual
    outliers = well.detect_outliers("modified_zscore", ["GR", "RHOB"])
    keep(plot_outlier_diagnostics(well, outliers), "outlier_diagnostics.png")
    cleaned = well.mask_outliers(outliers).fill_missing("GR", max_gap=4.0)
    keep(plot_before_after(well, cleaned, ["GR"]), "before_after.png")

    # 6. Multi-well structural & stratigraphically flattened sections + availability
    w2 = _make_petro_well("NORTH-2", top=1814.0, seed=20)
    w3 = _make_petro_well("NORTH-3", top=1806.0, seed=30).drop_curves(["DT"])
    wells = WellCollection([well, w2, w3])
    keep(
        plot_multiwell_section(wells, ["GR", "RT"], shade_zones=True),
        "multiwell_section.png",
    )
    keep(
        plot_multiwell_section(
            wells, ["GR", "RHOB"], flatten_on="Reservoir_Sand", shade_zones=True
        ),
        "multiwell_flattened.png",
    )
    keep(plot_curve_availability(wells).figure, "curve_availability.png")

    print(f"Wrote {len(saved)} files to {args.out.resolve()}:")
    for path in saved:
        print("  -", path.name)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

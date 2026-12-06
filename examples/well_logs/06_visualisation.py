"""Example 6: well-log visualisation.

Run (requires ``pip install "geomatrix[well,visualization]"``)::

    python examples/well_logs/06_visualisation.py --out ./figures
    python examples/well_logs/06_visualisation.py --out ./figures --show

The first form saves PNG/PDF/SVG/HTML files; ``--show`` also opens windows.

Without ``--show`` a non-interactive backend is used, so the example also runs on
servers and in CI. Figures are written with ``overwrite=True`` so you can re-run it.
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path


def main(argv: list[str] | None = None) -> int:
    """Run the example."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, default=Path("geomatrix_figures"))
    parser.add_argument("--show", action="store_true", help="open interactive windows")
    args = parser.parse_args(argv)
    if not args.show:
        os.environ.setdefault("MPLBACKEND", "Agg")  # must precede the first plot

    import matplotlib.pyplot as plt

    from geomatrix.well import WellCollection
    from geomatrix.well.visualization import (
        WellLogPlot,
        plot_correlation_matrix,
        plot_crossplot,
        plot_histogram,
        plot_missing_data,
        plot_qc_report,
        plot_well_comparison,
        save_figure,
    )

    from _synthetic import make_demo_well

    args.out.mkdir(parents=True, exist_ok=True)
    saved: list[Path] = []

    def keep(fig, name: str) -> None:
        saved.append(save_figure(fig, args.out / name, dpi=200, overwrite=True))
        if args.show:
            plt.show()
        else:
            plt.close(fig)

    well = make_demo_well()  # synthetic: GR (with a logging gap), RHOB, NPHI, RT

    # 1. A quick default layout, then a hand-built publication-style log
    WellLogPlot.quick(well).save(args.out / "quick_log.png", overwrite=True)
    saved.append(args.out / "quick_log.png")

    plot = (
        WellLogPlot(well, depth_range=(1000.0, 1100.0), title="DEMO-1, upper interval")
        .add_track("GR", color="green", limits=(0, 150), fill="left")
        .add_track(
            "RHOB",
            "NPHI",
            limits={"RHOB": (1.95, 2.95), "NPHI": (0.45, -0.15)},  # neutron reversed
        )
        .add_track("RT", width=1.2)  # log axis chosen automatically
    )
    for ext in ("png", "pdf", "svg"):
        saved.append(plot.save(args.out / f"log.{ext}", overwrite=True))
    if args.show:
        plot.show()

    # 2. Interactive version (optional dependency)
    try:
        saved.append(plot.save(args.out / "log.html", overwrite=True))
    except ImportError as exc:
        print("skipping interactive HTML:", exc)

    # 3. Statistics views
    keep(plot_histogram(well), "histograms.png")
    keep(
        plot_crossplot(well, "RHOB", "NPHI", color_by="depth", trendline=True).figure,
        "crossplot.png",
    )
    keep(plot_correlation_matrix(well, method="spearman").figure, "correlation.png")

    # 4. Data quality
    keep(plot_missing_data(well).figure, "missing_data.png")
    keep(
        plot_qc_report(well.qc_report(expected_curves=["GR", "RHOB", "NPHI", "DT"])),
        "qc_report.png",
    )

    # 5. Several wells on one depth axis
    other = make_demo_well("DEMO-2", top=1020.0, n=300, step=0.6, seed=1)
    keep(
        plot_well_comparison(WellCollection([well, other]), "GR"),
        "compare_side_by_side.png",
    )
    keep(plot_well_comparison([well, other], "GR", overlay=True), "compare_overlay.png")

    print(f"Wrote {len(saved)} files to {args.out.resolve()}:")
    for path in saved:
        print("  -", path.name)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

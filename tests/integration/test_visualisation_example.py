"""Integration tests: the visualisation example and a read-clean-plot workflow."""

import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("matplotlib")
pytest.importorskip("lasio")

import matplotlib.image as mpimg

from geomatrix.io.well import read_las
from geomatrix.well.visualization import WellLogPlot, plot_qc_report

from fixtures.synthetic import make_las_text

pytestmark = pytest.mark.integration

EXAMPLE = (
    Path(__file__).resolve().parents[2]
    / "examples"
    / "well_logs"
    / "06_visualisation.py"
)
ADV_EXAMPLE = (
    Path(__file__).resolve().parents[2]
    / "examples"
    / "well_logs"
    / "07_advanced_well_and_visualisation.py"
)


def test_example_writes_every_figure_and_can_be_rerun(tmp_path):
    out = tmp_path / "figs"
    cmd = [
        sys.executable,
        "-W",
        "error::DeprecationWarning",
        str(EXAMPLE),
        "--out",
        str(out),
    ]
    first = subprocess.run(
        cmd, capture_output=True, text=True, cwd=tmp_path, timeout=300
    )
    assert first.returncode == 0, first.stderr
    names = {p.name for p in out.iterdir()}
    assert {
        "quick_log.png", "log.png", "log.pdf", "log.svg", "histograms.png",
        "crossplot.png", "correlation.png", "missing_data.png", "qc_report.png",
        "compare_side_by_side.png", "compare_overlay.png",
    } <= names  # fmt: skip
    assert (out / "log.png").read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"
    assert (out / "log.pdf").read_bytes()[:5] == b"%PDF-"
    for png in out.glob("*.png"):
        img = mpimg.imread(png)
        assert img[..., :3].std() > 0.01, f"{png.name} looks blank"
    again = subprocess.run(
        cmd, capture_output=True, text=True, cwd=tmp_path, timeout=300
    )
    assert again.returncode == 0, again.stderr  # overwrite=True inside the example


def test_raw_versus_processed_curve_in_one_track(tmp_path):
    n = 120
    depth = [1000.0 + 0.5 * i for i in range(n)]
    gr = [60.0 + 10.0 * np.sin(i / 8.0) for i in range(n)]
    for i in range(30, 36):
        gr[i] = float("nan")
    gr[70] = 900.0
    las = tmp_path / "w.las"
    las.write_text(
        make_las_text(depth, {"GR": gr}, units={"GR": "GAPI"}, well="MESSY-1")
    )
    well = read_las(las)

    flags = well.detect_outliers("modified_zscore", "GR")
    clean = well.mask_outliers(flags).fill_missing(max_gap=3.5, suffix="_F")
    plot = WellLogPlot(clean, title="Raw vs. processed").add_track(
        "GR", "GR_F", limits={"GR": (0, 1000), "GR_F": (0, 150)}
    )
    fig = plot.build()
    axes = {ax.get_gid(): ax for ax in fig.axes}
    raw = axes["track0:GR"].lines[0].get_xdata()
    filled = axes["track0:GR_F"].lines[0].get_xdata()
    assert np.isnan(raw).sum() == 7  # 6 gap samples + the masked spike
    assert np.isfinite(filled).all()  # gap and spike bridged in the processed copy
    assert axes["track0:GR_F"].get_xlim() == (0.0, 150.0)

    png = plot.save(tmp_path / "compare.png", dpi=100)
    assert mpimg.imread(png)[..., :3].std() > 0.02
    # the same data feed the QC panel
    qc = plot_qc_report(clean.qc_report())
    assert "QC report" in qc._suptitle.get_text()
    assert well.get_curve("GR").iloc[70] == 900.0  # the raw well was never touched


def test_advanced_example_writes_every_figure(tmp_path):
    out = tmp_path / "adv_figs"
    cmd = [
        sys.executable,
        "-W",
        "error::DeprecationWarning",
        str(ADV_EXAMPLE),
        "--out",
        str(out),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, cwd=tmp_path, timeout=300)
    assert res.returncode == 0, res.stderr
    names = {p.name for p in out.iterdir()}
    assert {
        "triple_combo.png",
        "quad_combo_dark.png",
        "neutron_density.png",
        "pickett.png",
        "pairplot.png",
        "outlier_diagnostics.png",
        "before_after.png",
        "multiwell_section.png",
        "multiwell_flattened.png",
        "curve_availability.png",
    } <= names
    for png in out.glob("*.png"):
        img = mpimg.imread(png)
        assert img[..., :3].std() > 0.01, f"{png.name} looks blank"

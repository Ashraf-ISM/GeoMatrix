"""Visualisation stays optional: importing GeoMatrix never needs plotting libraries."""

import subprocess
import sys

import pytest

from geomatrix.exceptions import OptionalDependencyError

PROBE = """
import sys
sys.modules["matplotlib"] = None          # simulate "not installed"
sys.modules["matplotlib.pyplot"] = None
sys.modules["plotly"] = None
import geomatrix
import geomatrix.well
import geomatrix.well.visualization as v
loaded = [m for m in ("matplotlib", "plotly") if sys.modules.get(m) is not None]
print("LOADED=" + ",".join(loaded))
import numpy as np
from geomatrix.well import Well
w = Well("W", np.arange(3.0), {"GR": np.arange(3.0)})
plot = v.WellLogPlot(w).add_track("GR")       # building the spec needs no matplotlib
try:
    plot.build()
except ImportError as exc:
    print("HINT=" + str('geomatrix[visualization]' in str(exc)))
"""


def test_importing_and_composing_does_not_need_matplotlib_or_plotly():
    out = subprocess.run(
        [sys.executable, "-c", PROBE], capture_output=True, text=True, check=True
    ).stdout
    assert "LOADED=\n" in out  # nothing was imported by importing GeoMatrix
    assert "HINT=True" in out


def test_core_import_pulls_in_no_plotting_libs():
    code = (
        "import sys, geomatrix, geomatrix.well, geomatrix.well.visualization;"
        "print([m for m in ('matplotlib','plotly') if m in sys.modules])"
    )
    out = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=True
    ).stdout
    assert out.strip() == "[]"


def test_drawing_without_matplotlib_raises_a_helpful_error(monkeypatch):
    import numpy as np

    from geomatrix.well import Well
    from geomatrix.well.visualization import WellLogPlot, plot_curve

    monkeypatch.setitem(sys.modules, "matplotlib", None)
    monkeypatch.setitem(sys.modules, "matplotlib.pyplot", None)
    w = Well("W", np.arange(3.0), {"GR": np.arange(3.0)})
    with pytest.raises(
        OptionalDependencyError, match=r"pip install .geomatrix\[visualization\]"
    ):
        WellLogPlot(w).add_track("GR").build()
    with pytest.raises(OptionalDependencyError):
        plot_curve(w, "GR")

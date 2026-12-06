"""Well-log visualisation (Matplotlib by default, Plotly optionally).

Importing this module does not import matplotlib or plotly; they are loaded when a
figure is drawn. Install them with ``pip install "geomatrix[visualization]"``.
"""

from geomatrix.well.visualization._common import (
    DEFAULT_COLORS,
    FAMILY_STYLES,
    PUBLICATION_RC,
)
from geomatrix.well.visualization.logplot import TrackSpec, WellLogPlot, save_figure
from geomatrix.well.visualization.plots import (
    correlation_matrix,
    plot_correlation_matrix,
    plot_crossplot,
    plot_curve,
    plot_histogram,
    plot_missing_data,
    plot_qc_report,
    plot_well_comparison,
)

__all__ = [
    "DEFAULT_COLORS",
    "FAMILY_STYLES",
    "PUBLICATION_RC",
    "TrackSpec",
    "WellLogPlot",
    "correlation_matrix",
    "plot_correlation_matrix",
    "plot_crossplot",
    "plot_curve",
    "plot_histogram",
    "plot_missing_data",
    "plot_qc_report",
    "plot_well_comparison",
    "save_figure",
]

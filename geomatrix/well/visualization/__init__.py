"""Well-log visualisation (Matplotlib by default, Plotly optionally).

Importing this module does not import matplotlib or plotly; they are loaded when a
figure is drawn. Install them with ``pip install "geomatrix[visualization]"``.
"""

from geomatrix.well.visualization._common import (
    DEFAULT_COLORS,
    DEFAULT_FACIES_COLORS,
    FAMILY_STYLES,
    PUBLICATION_RC,
    THEMES,
)
from geomatrix.well.visualization.advanced import (
    NEUTRON_DENSITY_MATRICES,
    archie_rt,
    neutron_density_matrix_curve,
    plot_before_after,
    plot_curve_availability,
    plot_multiwell_section,
    plot_neutron_density_crossplot,
    plot_outlier_diagnostics,
    plot_pairplot,
    plot_pickett,
    plot_qc_report_plotly,
)
from geomatrix.well.visualization.logplot import (
    TEMPLATES,
    CrossoverSpec,
    FaciesTrackSpec,
    FillSpec,
    ReferenceLineSpec,
    TopOverlaySpec,
    TrackSpec,
    WellLogPlot,
    ZoneSpec,
    save_figure,
)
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
    "DEFAULT_FACIES_COLORS",
    "FAMILY_STYLES",
    "NEUTRON_DENSITY_MATRICES",
    "PUBLICATION_RC",
    "TEMPLATES",
    "THEMES",
    "CrossoverSpec",
    "FaciesTrackSpec",
    "FillSpec",
    "ReferenceLineSpec",
    "TopOverlaySpec",
    "TrackSpec",
    "WellLogPlot",
    "ZoneSpec",
    "archie_rt",
    "correlation_matrix",
    "neutron_density_matrix_curve",
    "plot_before_after",
    "plot_correlation_matrix",
    "plot_crossplot",
    "plot_curve",
    "plot_curve_availability",
    "plot_histogram",
    "plot_missing_data",
    "plot_multiwell_section",
    "plot_neutron_density_crossplot",
    "plot_outlier_diagnostics",
    "plot_pairplot",
    "plot_pickett",
    "plot_qc_report",
    "plot_qc_report_plotly",
    "plot_well_comparison",
    "save_figure",
]

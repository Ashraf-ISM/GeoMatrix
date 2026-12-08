"""Well-log data model, depth handling, preprocessing, QC and multi-well management."""

from geomatrix.well.collection import WellCollection
from geomatrix.well.curves import CurveComparison
from geomatrix.well.depth import SamplingInfo
from geomatrix.well.models import (
    CurveInfo,
    HeaderItem,
    ProcessingStep,
    Well,
    WellSummary,
)
from geomatrix.well.preprocessing import (
    DepthShiftResult,
    MissingDataReport,
    Normalizer,
    OutlierResult,
)
from geomatrix.well.qc import QCIssue, WellQCReport
from geomatrix.well.tops import (
    FormationTop,
    ZoneInterval,
    derive_zone_intervals,
    read_tops_csv,
    tops_from_dataframe,
    tops_to_dataframe,
    zonal_statistics,
)

__all__ = [
    "CurveComparison",
    "CurveInfo",
    "DepthShiftResult",
    "FormationTop",
    "HeaderItem",
    "MissingDataReport",
    "Normalizer",
    "OutlierResult",
    "ProcessingStep",
    "QCIssue",
    "SamplingInfo",
    "Well",
    "WellCollection",
    "WellQCReport",
    "WellSummary",
    "ZoneInterval",
    "derive_zone_intervals",
    "read_tops_csv",
    "tops_from_dataframe",
    "tops_to_dataframe",
    "zonal_statistics",
]

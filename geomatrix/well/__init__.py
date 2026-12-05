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
    MissingDataReport,
    Normalizer,
    OutlierResult,
)
from geomatrix.well.qc import QCIssue, WellQCReport

__all__ = [
    "CurveComparison",
    "CurveInfo",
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
]

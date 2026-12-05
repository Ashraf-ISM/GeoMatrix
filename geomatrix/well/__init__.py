"""Well-log data model, depth handling and multi-well management."""

from geomatrix.well.collection import WellCollection
from geomatrix.well.curves import CurveComparison
from geomatrix.well.depth import SamplingInfo
from geomatrix.well.models import CurveInfo, HeaderItem, Well, WellSummary

__all__ = [
    "CurveComparison",
    "CurveInfo",
    "HeaderItem",
    "SamplingInfo",
    "Well",
    "WellCollection",
    "WellSummary",
]

"""Preprocessing tools for well logs: missing data, outliers, smoothing, scaling."""

from geomatrix.well.preprocessing.alignment import align_wells, common_depth_grid
from geomatrix.well.preprocessing.depth_shift import (
    DepthShiftResult,
    estimate_depth_shift,
    shift_curve,
)
from geomatrix.well.preprocessing.filtering import (
    gaussian_smooth,
    lowpass_filter,
    median_filter,
    moving_average,
    savgol_smooth,
    smooth_curves,
)
from geomatrix.well.preprocessing.missing import (
    MissingDataReport,
    fill_array,
    fill_missing,
    fillable_mask,
    find_missing_intervals,
    missing_mask,
    missing_percentage,
    missing_report,
)
from geomatrix.well.preprocessing.normalization import Normalizer, normalize_curves
from geomatrix.well.preprocessing.outliers import (
    OutlierResult,
    detect_outliers,
    iqr_outliers,
    mask_outliers,
    modified_zscore_outliers,
    range_outliers,
    rolling_outliers,
    zscore_outliers,
)

__all__ = [
    "DepthShiftResult",
    "MissingDataReport",
    "Normalizer",
    "OutlierResult",
    "align_wells",
    "common_depth_grid",
    "detect_outliers",
    "estimate_depth_shift",
    "fill_array",
    "fill_missing",
    "fillable_mask",
    "find_missing_intervals",
    "gaussian_smooth",
    "iqr_outliers",
    "lowpass_filter",
    "mask_outliers",
    "median_filter",
    "missing_mask",
    "missing_percentage",
    "missing_report",
    "modified_zscore_outliers",
    "moving_average",
    "normalize_curves",
    "range_outliers",
    "rolling_outliers",
    "savgol_smooth",
    "shift_curve",
    "smooth_curves",
    "zscore_outliers",
]

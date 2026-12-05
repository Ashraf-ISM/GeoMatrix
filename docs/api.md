# API reference

## Well data model

::: geomatrix.well
    options:
      members:
        - Well
        - WellCollection
        - CurveInfo
        - HeaderItem
        - WellSummary
        - SamplingInfo
        - CurveComparison

## Depth and unit algorithms

::: geomatrix.well.depth
    options:
      members:
        - inspect_sampling
        - estimate_sampling_interval
        - duplicate_depth_mask
        - duplicate_depth_values
        - make_regular_grid
        - interpolate_curve
        - resolve_duplicates

::: geomatrix.well.units

## Well-log I/O

::: geomatrix.io.well

::: geomatrix.io.base

## Exceptions

::: geomatrix.exceptions

## Package

::: geomatrix

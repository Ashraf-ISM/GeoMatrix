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
        - ProcessingStep
        - FormationTop
        - ZoneInterval
        - DepthShiftResult

## Formation tops and zonal statistics

::: geomatrix.well.tops

## Preprocessing

::: geomatrix.well.preprocessing

::: geomatrix.well.preprocessing.missing

::: geomatrix.well.preprocessing.outliers

::: geomatrix.well.preprocessing.filtering

::: geomatrix.well.preprocessing.normalization

::: geomatrix.well.preprocessing.alignment

::: geomatrix.well.preprocessing.depth_shift

## Quality control

::: geomatrix.well.qc

## Visualisation

::: geomatrix.well.visualization

::: geomatrix.well.visualization.advanced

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

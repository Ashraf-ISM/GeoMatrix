# Preprocessing and quality control tutorial

Phase 2 builds on the [well-log tutorial](well-logs.md). The rule throughout is
the same: **nothing is changed silently**. Every function returns a new `Well`,
detection is separate from replacement, filling needs an explicit limit, and each
data-changing step is recorded in `well.history`.

```python
from geomatrix.io.well import read_las
from geomatrix.well import Normalizer, WellCollection

well = read_las("example.las")
```

## 1. Quality control first

Look before you touch anything:

```python
report = well.qc_report(expected_curves=["GR", "RHOB", "NPHI"])
print(report)  # PASSED / FAILED, then each finding
report.passed  # True when there are no errors
report.curves  # per-curve table (missing, inf, outliers, ranges)
report.to_json("qc.json")  # strict, machine-readable JSON
```

It covers missing data, duplicate depths, invalid measurements (infinite values,
null values that were never converted, values outside a plausible range),
outlier statistics, curve availability, depth coverage, sampling irregularities
and unit inconsistencies. The report never modifies the well.

!!! note "Thresholds are conventions"
    `missing_warn_pct` (25), `outlier_warn_pct` (1) and the built-in
    `physical_ranges="common"` bounds are *screening defaults*, not standards.
    Ranges are applied only to recognised mnemonics whose **unit matches**;
    pass `physical_ranges={"GR": (0, 300)}` for your own bounds, or `None` to
    disable them.

For several wells:

```python
wells = WellCollection.from_directory("logs/")
wells.qc_summary()  # one row per well
wells.unit_conflicts()  # same curve, different unit across wells
```

## 2. Missing data

```python
rep = well.missing_report()
rep.curves  # n_missing, pct_missing, n_intervals, largest_gap, ...
rep.intervals  # every missing interval with start/end depth and gap
```

Filling needs an **explicit limit**, so you never bridge a geological interval by
accident:

```python
well.fill_missing(max_gap=2.0)  # bridge gaps up to 2 depth units
well.fill_missing(["GR"], method="linear", max_gap=1.0)
well.fill_missing(method={"LITH": "nearest"}, max_gap=3.0)  # discrete curves
well.fill_missing(["NPHI"], method="ffill", max_gap=1.0)  # or "bfill"
well.fill_missing()  # ValueError: refusing to fill without a limit
well.fill_missing(allow_unlimited=True)  # the explicit opt-in
```

Preview with `fillable_mask(well, max_gap=2.0)` (a dry run), and keep the original
next to the result with `suffix="_F"`.

- `linear` and `nearest` fill a gap **all or nothing** and never extrapolate past
  the first/last valid sample.
- `ffill`/`bfill` fill each sample within `max_gap` of the source sample.

## 3. Outliers: detect, inspect, then decide

```python
flags = well.detect_outliers("modified_zscore", ["GR", "RHOB"])
flags.summary()  # counts per curve
flags.flagged_depths("RHOB")  # where
flags.to_dataframe()  # boolean table indexed by depth

masked = well.mask_outliers(flags)  # explicit: flagged samples become NaN
clean = masked.fill_missing(max_gap=1.5)
```

Methods: `"zscore"`, `"modified_zscore"` (robust, default), `"iqr"`,
`"rolling"` (Hampel filter for spikes), and `"range"` (thresholds, per curve with
`limits={"GR": (0, 300)}`). Flags can be combined or edited before applying:
`well.mask_outliers({"GR": f1.flags["GR"] & f2.flags["GR"]})`.

!!! warning
    A statistical outlier is not necessarily a bad measurement. Thin beds, coal,
    evaporites and fractures produce real extremes. Look before removing.

## 4. Smoothing and filtering

```python
well.smooth("median", ["GR"], window=5)  # despike, keeps boundaries
well.smooth("gaussian", sigma=2.0)  # smooth, no ringing
well.smooth("savgol", window=11, polyorder=3)  # preserves peaks better
well.smooth("lowpass", cutoff=0.5)  # cycles per depth unit
well.smooth("moving_average", window=5, suffix="_SM")  # keep the raw curve too
```

Filters need a regularly sampled well (`well.resample(step)` first), never leak
across gaps, and leave the gap itself empty. Each method's docstring explains
what it does to thin beds and boundaries; see
[Scientific methods](../scientific-methods.md#smoothing-and-filtering).

## 5. Normalisation

```python
norm = Normalizer("robust").fit(train_wells)  # a Well or a WellCollection
norm.params  # exposed, per curve
scaled_test = norm.transform(test_well)  # same parameters, no leakage
original = norm.inverse_transform(scaled_test)  # reversible

state = norm.to_dict()  # JSON-friendly
same = Normalizer.from_dict(state)  # reproducible
```

Methods: `"minmax"`, `"standard"`, `"robust"`, `"quantile"` (uniform or normal
output). Fit on the **training wells only**. Normalised curves are
dimensionless, their description records the method, and the fitted parameters are
stored in the well's history. Use `suffix="_N"` to keep the originals.

## 6. Depth alignment across wells

```python
aligned = wells.align(0.5)  # common grid, intersection of ranges
aligned = wells.align(0.5, overlap="union")  # curves are NaN where a well is absent
aligned = wells.align_to("WELL-A")  # onto one well's depth axis
aligned.to_dataframe()  # stack with identical depths
```

The grid is anchored to `origin` (default 0), so separately built grids agree
exactly. Wells in different units are converted. The depth axis must be sorted
and free of repeats (`sort_by_depth()`, `resolve_duplicate_depths()`).

## 7. Audit trail

```python
for step in clean.history:
    print(step.operation, step.parameters, step.notes)
```

`history` records resampling, depth clean-up, unit conversion, filling, masking,
smoothing and normalisation (with the fitted parameters). It is immutable and
JSON-serialisable (`step.to_dict()`), but it is **not** written to LAS files.

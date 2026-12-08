# Well-log tutorial

This tutorial walks through the Phase 1 workflow: read a LAS file, inspect it,
manage curves, handle the depth axis, work with several wells, and export.
Every snippet below also exists as a runnable script in
[`examples/well_logs/`](https://github.com/Ashraf-ISM/GeoMatrix/tree/main/examples/well_logs).

!!! note "Requirements"
    LAS support needs the optional `lasio` dependency:
    `pip install "geomatrix[well]"`. The `Well` data model itself needs only the
    core dependencies.

## Design in one minute

- A **`Well`** is *immutable*. Every editing method returns a new `Well`; your
  original object (and your file) is never modified.
- **Curves are never overwritten silently.** `add_curve` raises unless you pass
  `overwrite=True`.
- Missing data are `NaN`. File null values (e.g. `-999.25`) are converted when
  reading and restored when writing.
- Depth is stored explicitly, so irregular sampling, unsorted depth and repeated
  depths are **detected and reported**, not assumed away.

## 1. Read and validate

```python
from geomatrix.io.well import read_las, validate_las

report = validate_las("example.las")  # never raises for bad content
print(report)  # errors, warnings, info
assert report.is_valid

well = read_las("example.las")
print(well)  # Well(name='...', n_samples=..., ...)
print(well.summary())  # extent, sampling, per-curve statistics
```

`read_las` accepts a path or an open text stream. To parse LAS text that is
already in memory, wrap it in `io.StringIO`. A plain string is always a *path*.

Useful options:

```python
read_las("w.las", name="WELL-A")  # override the name
read_las("w.las", null_policy="none")  # keep raw numbers
read_las(
    "w.las",
    required_curves=["GR", "RHOB"],  # detect missing curves
    on_missing="raise",
)  # or "warn" (default), "ignore"
```

!!! warning "Supported LAS versions"
    LAS 1.2 and 2.0 are fully supported. LAS 3.0 files are read on a best-effort
    basis and emit a `UserWarning`. Time-indexed logs are rejected.

## 2. Inspect

```python
well.curves  # ['GR', 'RHOB', ...]  (depth axis excluded)
well.depth  # read-only array, in well.depth_unit
well.metadata  # {'WELL': ..., 'STRT': ..., 'STEP': ..., 'COMP': ...}
well.header["COMP"]  # HeaderItem(mnemonic, value, unit, description)
well.parameters  # LAS ~Parameter section
well.get_curve("GR")  # pandas Series indexed by depth (a copy)
well.get_curve_info("GR")  # CurveInfo(unit='GAPI', description='Gamma ray', ...)
well.curve_units()  # {'GR': 'GAPI', ...}
well.missing_curves(["GR", "DT"])  # ['DT']
well.empty_curves()  # curves containing no valid sample
```

## 3. Curve management

```python
w2 = well.rename_curves({"RT": "ILD"})
w3 = w2.select_curves(["GR", "ILD"])
w4 = w3.add_curve("GR_N", (w3.get_curve("GR") - 70) / 35, unit="")
w5 = w4.drop_curves(["ILD"])
w6 = w5.update_curve_info("GR", description="Gamma ray, corrected")

w4.add_curve("GR_N", values)  # DuplicateCurveError
w4.add_curve("GR_N", values, overwrite=True)  # explicit replacement

well.compare_curves("RHOB", "NPHI")  # overlap counts, bias, RMSE, correlation
```

`update_curve_info` *relabels*: it never changes the numbers. Curve units are
reported but never converted automatically.

## 4. Depth handling

```python
info = well.sampling  # SamplingInfo
info.step, info.is_regular, info.n_gaps, info.n_duplicates

well.is_sorted
well.find_duplicate_depths()  # array of repeated depths

# stable sort first, then keep one sample per depth ("mean", "first" or "last")
clean = well.sort_by_depth().resolve_duplicate_depths("mean")

fine = clean.resample(0.25)  # regular grid
custom = clean.resample(depth=[1000.0, 1000.3])  # explicit depths
mixed = clean.resample(0.5, method={"LITH": "nearest"}, max_gap=2.0)

ft = clean.to_depth_unit("ft")  # converts depth axis only
same = clean.align_to(other_well)  # onto another well's depth grid
top = clean.slice_depth(1000.0, 1100.0)
```

Resampling is deliberately conservative: nothing is extrapolated, **NaN holes
are not filled**, and `max_gap` can forbid bridging wide sampling gaps. See
[Scientific methods](../scientific-methods.md#depth-resampling) for the exact rules.

## 5. Convert to and from pandas

```python
df = well.to_dataframe()  # index = depth, one column per curve
df.attrs["units"]  # metadata travels with the frame

back = Well.from_dataframe(df)  # round trip
w = Well.from_dataframe(
    df2, name="W-1", depth="MD", depth_unit="m", units={"GR": "GAPI"}
)
```

## 6. Several wells

```python
from geomatrix.well import WellCollection

wells = WellCollection.from_files(["well_01.las", "well_02.las", "well_03.las"])
wells = WellCollection.from_directory("logs/")  # *.las, sorted

wells.names
wells.common_curves()  # present in every well
wells.curve_availability()  # wells x curves boolean table
wells.missing_curves(["GR", "RHOB"])  # {'well_02': ['RHOB']}
wells.summary()  # one row per well

harmonised = wells.select_curves(wells.common_curves()).resample(0.5)
stacked = harmonised.to_dataframe()  # index (WELL, DEPTH)
```

If two files carry the same `WELL` name, `from_files` raises; use
`name_from="file"` to name wells after their files. Pass `on_error="warn"` to
skip unreadable files with a warning instead of stopping.

## 7. Export

```python
from geomatrix.io.well import write_las

write_las(well, "out.las")  # refuses to overwrite
write_las(well, "out.las", overwrite=True)
write_las(well, "out.las", version="1.2", null_value=-9999.0)
```

The file is assembled in memory first, so a failure never leaves a partial file.
Writing refuses data that would be ambiguous: infinite values, or valid values
equal to the null value. Numbers are written with 10 significant digits
(`float_format="%.10g"`), so a round trip is accurate to about 1e-10 relative,
not bit-exact.

## 8. Formation tops, zonal statistics and depth-shift correction

Attach stratigraphic picks or explicit depth intervals directly to a `Well` (they stay
synchronised automatically across `to_depth_unit()` and `slice_depth()`):

```python
from geomatrix.well import FormationTop, read_tops_csv

well = well.with_tops(
    [
        FormationTop("Cap_Shale", 1800.0, color="#7D8C75"),
        FormationTop("Reservoir_Sand", 1836.0, color="#D4AC0D"),
        FormationTop("Lower_Carbonate", 1881.5, color="#1F77B4"),
    ]
)

# Rich descriptive table with P10/P25/median/P75/P90
print(well.describe(["GR", "RHOB", "NPHI"]))

# Per-formation summary statistics (no double-counting at boundaries)
print(well.zonal_statistics(["GR", "RHOB", "NPHI"]))

# Extract one formation zone or explicitly clip curve bounds
reservoir = well.slice_zone("Reservoir_Sand")
clipped = well.clip_curve("GR", lower=0.0, upper=200.0, suffix="_CLIP")

# Load tops from CSV (columns: name, depth[, base, description, color])
# tops = read_tops_csv("formation_tops.csv")
```

To align a mis-shifted logging run against a reference curve without extrapolating or
bridging gaps:

```python
shift = well.estimate_depth_shift("GR", "GR_RUN2", max_shift=4.0)
print(shift.shift, shift.correlation)  # positive = shift downward
aligned = well.shift_curve("GR_RUN2", shift.shift, suffix="_ALIGNED")
```

## 9. Format-agnostic API

```python
from geomatrix.io import read_well, write_well, available_formats

available_formats()  # ['las']
well = read_well("w.las")  # format inferred from the extension
```

New formats (e.g. DLIS) plug in by subclassing `geomatrix.io.WellFormat` and
calling `register_format`.

## Running on public data

GeoMatrix never assumes a dataset exists locally. `examples/well_logs/04_public_datasets.py`
can optionally download a few small LAS files from the MIT-licensed
[lasio](https://github.com/kinverarity1/lasio) repository. Other permissively
licensed public sources include the FORCE 2020 competition data (CC BY 4.0) and
the Kansas Geological Survey. Always check a dataset's licence.

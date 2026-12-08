# Visualisation tutorial

GeoMatrix draws with **Matplotlib** (default, publication quality) and offers an
optional interactive **Plotly** version of the multi-track log. Install them with

```bash
pip install "geomatrix[visualization]"
```

Nothing is imported until you draw, so the rest of GeoMatrix works without them.
Plotting never modifies your well.

## 1. Multi-track log display

```python
from geomatrix.well.visualization import WellLogPlot

plot = WellLogPlot(well)
plot.add_track("GR", color="green")
plot.add_track("RHOB", "NPHI")  # two curves share a track
plot.add_track("RT")
plot.show()  # or plot.save("log.png")
```

Conventions you can rely on:

- **One depth axis for every track**, increasing downward; depth labels are shown
  once, on the left.
- Each curve has its own header (`name [unit]`, in the curve's colour). Curves that
  share a track keep their own scale and their headers are stacked.
- Gaps are honest: the line **breaks** at missing samples, and depth intervals
  where *every* curve of a track is missing are hatched grey.
- Resistivity curves get a **log axis automatically** when all valid values are
  positive (`scale="auto"`); force it with `scale="log"` or `"linear"`. Non-positive
  values are never drawn on a log axis.
- Defaults follow log conventions: GR green, RHOB red, NPHI dashed blue; unknown
  curves use a colour-blind-safe palette.

Customising:

```python
plot = (
    WellLogPlot(well, depth_range=(1000, 1100), title="DEMO-1")
    .add_track("GR", color="green", limits=(0, 150), fill="left")
    .add_track(
        "RHOB",
        "NPHI",
        limits={
            "RHOB": (1.95, 2.95),
            "NPHI": (0.45, -0.15),
        },  # reversed = right-to-left
    )
    .add_track("RT", width=1.5, linewidth=1.5)
)
```

`width` is relative, `color`/`linestyle`/`limits`/`scale`/`fill` accept one value for
all curves of the track or a `{curve: value}` mapping. `WellLogPlot.quick(well)` builds
a sensible default layout from the curves a well has.

## 2. Saving and exporting

```python
plot.save("log.png", dpi=300)  # raster
plot.save("log.pdf")  # vector, editable text
plot.save("log.svg")
plot.save("log.html")  # interactive (needs plotly)
fig = plot.build()  # the Matplotlib Figure, to customise yourself
```

`save` refuses to overwrite an existing file unless you pass `overwrite=True`, and
releases the figure afterwards. For other figures use
`geomatrix.well.visualization.save_figure(fig, "x.png")`.

## 3. Interactive Plotly

```python
fig = plot.to_plotly()  # same tracks, colours, limits, scales, depth axis
fig.show()
plot.show()  # Matplotlib window instead
```

Static image export from Plotly additionally needs `kaleido`; HTML export does not.

## 4. Single curves and statistics

```python
from geomatrix.well.visualization import (
    plot_curve,
    plot_histogram,
    plot_crossplot,
    plot_correlation_matrix,
)

plot_curve(well, "GR", depth_range=(1000, 1100))  # one curve vs depth
plot_curve(well, "GR", orientation="horizontal")
plot_histogram(well, ["GR", "RHOB"], bins=30)  # valid samples only
plot_crossplot(well, "RHOB", "NPHI", color_by="depth", trendline=True)
plot_correlation_matrix(well, method="spearman")
```

Every function takes `depth_range=(top, base)` and returns the Matplotlib object it
drew on, so you can embed it: `plot_curve(well, "GR", ax=my_axes)`. Crossplots use only
samples where all involved curves are valid, thin very large data sets
**deterministically** (no randomness) and report it in the title.

!!! warning "Correlation is not causation"
    Logs share depth trends, so many pairs correlate for non-physical reasons.
    The trend-line R² is descriptive only: samples are autocorrelated in depth and
    must not be used for significance tests. See
    [Visualisation conventions](../scientific-methods.md#visualisation-conventions).

## 5. Data quality views

```python
from geomatrix.well.visualization import (
    plot_missing_data,
    plot_qc_report,
    plot_qc_report_plotly,
)

plot_missing_data(well)  # curves x depth map of missing samples
rep = well.qc_report()
plot_qc_report(rep)  # modern KPI + bar + card QC dashboard
plot_qc_report(rep, theme="dark", sort_by="problems", problem_scale="linear")
plot_qc_report_plotly(rep)  # interactive Plotly QC dashboard
```

`plot_missing_data` condenses very long wells by marking a row dark if **any** sample
in it is missing, so no gap can hide. `plot_qc_report` supports `theme`, `sort_by`
(`"original"`, `"missing"`, `"problems"`, `"name"`), `severities`, `max_issues`,
`show_kpi`, `show_values`, `problem_scale`, and custom `palette` overrides.

## 6. Comparing wells and stratigraphic sections

```python
from geomatrix.well.visualization import (
    plot_well_comparison,
    plot_multiwell_section,
    plot_curve_availability,
)

plot_well_comparison(wells, "GR")  # side by side, shared depth
plot_well_comparison(wells, "GR", overlay=True)  # one axes, one line per well
plot_well_comparison(wells, "GR", missing="skip")  # ignore wells without GR

# Multi-curve correlation panel with formation-top tie lines
plot_multiwell_section(wells, ["GR", "RT"], shade_zones=True)

# Stratigraphic flattening: shift every well relative to a datum formation
plot_multiwell_section(wells, ["GR", "RHOB"], flatten_on="Reservoir_Sand")

# Multi-well curve inventory & coverage heatmap (%)
plot_curve_availability(wells)
```

Wells must share a depth unit (convert with `to_depth_unit`). Value limits are shared
across wells by default so amplitudes are directly comparable.

## 7. Industry templates, crossovers, facies tracks, tops and themes

`WellLogPlot.template` builds standard petrophysical displays (`"triple_combo"`,
`"quad_combo"`, `"qc"`, `"basic"`) automatically from recognised curve families:

```python
from geomatrix.well.visualization import FillSpec, WellLogPlot

plot = (
    WellLogPlot.template(
        well,
        "triple_combo",
        theme="publication",  # or "presentation", "dark", "high_contrast"
        depth_track=True,  # dedicated bordered depth column
        show_header=True,  # framed well metadata banner
    )
    .add_facies_track(
        "FACIES",
        classes={0: "Shale", 1: "Sandstone", 2: "Limestone"},
        hatches={0: "--", 1: "..", 2: "++"},
    )
    .add_zone(1836.0, 1881.5, label="Target Pay")
    .add_reference_line(0, 75.0, label="Shale line")
)
plot.save("triple_combo.png")
plot.save("triple_combo.html")  # interactive Plotly with crossovers, facies & tops
```

Custom track shading and crossover fills:

```python
plot = (
    WellLogPlot(well)
    .add_track(
        "GR",
        limits=(0, 150),
        fill=FillSpec(mode="cutoff", cutoff=75.0),  # or mode="cmap", cmap="YlOrBr_r"
    )
    .add_track(
        "RHOB",
        "NPHI",
        limits={"RHOB": (1.95, 2.95), "NPHI": (0.45, -0.15)},
    )
    .add_crossover(1, "RHOB", "NPHI", color_a_left="#F4D03F", color_b_left="#95A5A6")
    .add_tops()  # uses well.tops automatically
)
```

## 8. Petrophysical & preprocessing diagnostics

```python
from geomatrix.well.visualization import (
    plot_before_after,
    plot_neutron_density_crossplot,
    plot_outlier_diagnostics,
    plot_pairplot,
    plot_pickett,
)

# Classic inverted-RHOB vs NPHI crossplot with sandstone/limestone/dolomite matrix lines
plot_neutron_density_crossplot(well, color_by="GR")

# Log-log Pickett plot with Archie water-saturation iso-lines (explicit parameters)
plot_pickett(well, "NPHI", "RT", a=1.0, m=2.0, n=2.0, rw=0.05, color_by="GR")

# Multi-curve pairwise matrix (hist + KDE on diagonal, scatter/hexbin, Spearman r)
plot_pairplot(well, ["GR", "RHOB", "NPHI", "DT"], color_by="depth")

# Preprocessing verification & outlier inspection
outliers = well.detect_outliers("modified_zscore", ["GR", "RHOB"])
plot_outlier_diagnostics(well, outliers)
cleaned = well.mask_outliers(outliers).fill_missing("GR", max_gap=4.0)
plot_before_after(well, cleaned, ["GR"])
```

`plot_histogram(..., show_stats=True, kde=True)` adds mean/median/P10/P50/P90
annotations and a Gaussian KDE; `plot_crossplot(..., kind="hexbin")` avoids scatter
overplotting on large wells.

Lazy convenience shortcuts are also available directly on `Well` and `WellCollection`
(`well.quick_plot(template="triple_combo")`, `well.plot_curve("GR")`,
`wells.plot_section(["GR", "RT"])`, `wells.plot_curve_availability()`).

See `examples/well_logs/07_advanced_well_and_visualisation.py` for a complete runnable
workflow.

## 9. Headless use

Set a non-interactive backend before plotting (the examples and tests do):

```python
import os

os.environ["MPLBACKEND"] = "Agg"
```

Figures made with `build()` or the standalone functions are managed by
`matplotlib.pyplot`; close them with `plt.close(fig)` when you are done (`save` does
this for you).

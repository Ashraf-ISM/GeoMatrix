# Scientific methods

Every scientific algorithm in GeoMatrix is documented here with its mathematical
description, input requirements, assumptions and limitations, together with the
synthetic or analytical tests that validate it.

## Validation policy

- Algorithms are tested against known analytical or synthetic results.
- Boundary conditions, missing values and numerical stability are tested explicitly.
- Accuracy is never claimed beyond what the tests demonstrate.
- Input data are never silently modified.

---

# Well logs (Phase 1)

## Missing data

LAS files mark missing samples with a *null value* (typically `-999.25`). On
reading, samples equal to the declared `NULL` become `NaN` (lasio's
`null_policy="strict"`, configurable). `NaN` and `inf` are both treated as
*missing* by all statistics and by resampling. On writing, `NaN` is converted back
to the null value; the writer refuses data in which a *valid* sample equals the
null value, because it would be read back as missing.

**Limitation.** Null recognition relies on the value declared in the file header.
Files that use undeclared sentinel values need `null_policy="common"`/`"aggressive"`
and manual review.

## Sampling analysis

For depths $d_1,\dots,d_n$ (any order, repeats allowed) the *sorted unique* depths
$u_1<\dots<u_m$ give the steps $\Delta_k=u_{k+1}-u_k$. GeoMatrix reports

- the nominal step $\tilde\Delta=\operatorname{median}(\Delta_k)$ (robust to occasional gaps),
- *regular* iff $|\Delta_k-\tilde\Delta|\le r\,\tilde\Delta$ for all $k$ (default $r=10^{-2}$,
  which absorbs the rounding of depths printed with 3–4 decimals),
- *gaps*: the number of $\Delta_k > 1.5\,\tilde\Delta$,
- the number of repeated depths $n-m$.

**Validation.** Known regular and irregular axes, rounded LAS-style depths, empty and
single-sample axes (`tests/unit/well/test_depth.py`).

## Duplicate depths

Repeated depths typically come from repeat passes, depth resets or file splices.
`resolve_duplicate_depths` collapses them to one sample per depth, sorted ascending:

- `"mean"` – per curve, the mean of the non-NaN values at that depth (all-NaN stays NaN);
- `"first"` / `"last"` – the whole row occurring first/last in the original order.

**Assumption.** Averaging assumes the repeats measure the same quantity. If a tool
changed between passes, prefer `"first"`/`"last"` or handle the passes separately.

## Depth resampling

For a target depth $z$ with original depths $d_{lo}\le z\le d_{hi}$ (the two
*adjacent* samples bracketing $z$), linear interpolation gives

$$
y(z) = (1-t)\,y_{lo} + t\,y_{hi},\qquad t=\frac{z-d_{lo}}{d_{hi}-d_{lo}},
$$

and nearest-neighbour takes $y_{lo}$ if $t\le \tfrac12$ else $y_{hi}$. The result is
`NaN` — it is never extrapolated, bridged or invented — when

1. $z$ is outside $[d_1,d_n]$;
2. a required bracketing sample is missing (**NaN holes in the data are not filled**;
   an exact hit on a valid sample is always returned);
3. `max_gap` is set and the bracketing interval $d_{hi}-d_{lo}$ exceeds it (exact hits exempt).

Regular grids are built as $z_k=z_0+k\,\Delta$ (not by accumulation) so rounding
error does not grow with $k$.

**Requirements.** Original depth must be strictly increasing; otherwise an
`InvalidDepthError` asks you to `sort_by_depth()` and `resolve_duplicate_depths()`
explicitly.

**Limitations.**

- Linear interpolation assumes the property varies linearly between samples; it
  smooths sharp bed boundaries.
- Resampling to a coarser grid aliases features thinner than the new step;
  resampling to a finer grid does **not** add vertical resolution.
- Use `"nearest"` for discrete curves (lithology codes, flags); averaging them is
  meaningless.

**Validation.** A known linear trend is reproduced to $10^{-12}$ for arbitrary
irregular sampling (property-based test, `hypothesis`); resampling onto the
original depths is the exact identity; NaN-hole, range, tie and `max_gap` behaviour
are tested case by case.

## Depth unit conversion

Only the depth axis is converted, between metres and the *international* foot
(exactly $0.3048\,\text{m}$): $d_\text{ft}=d_\text{m}/0.3048$. The US survey foot
($1200/3937$ m) differs by about 2 ppm and is deliberately not aliased. Curve
values and curve units are never converted automatically.

**Validation.** Exact factor, round trip $m\to ft\to m$ to $10^{-12}$ relative.

## LAS validation checks

`validate_las` reports (without raising) missing required sections, undeclared or
unsupported versions, parse failures, a column count that disagrees with the
declared curves, time-indexed logs, null depths, non-monotonic or repeated depths,
irregular sampling, `STRT`/`STOP`/`STEP` that disagree with the data, curves with no
valid data, duplicate mnemonics and missing units. Severity is `error` (unusable or
corrupting), `warning` (suspicious) or `info`.

**Limitation.** Validation checks structural consistency, not whether the
*measurements* are physically plausible; that is the subject of the Phase 2 QC
tools.

---

# Well-log preprocessing and QC (Phase 2)

General principles: nothing is changed silently, detection is separate from
replacement, every data-changing step is recorded in `Well.history`, and
non-finite samples (`NaN`, `inf`) are treated as *missing*.

## Filling missing data

A *missing interval* is a maximal run of missing samples. Its **gap** is
$g = d_{below} - d_{above}$, the distance between the valid samples bounding it.
For a missing sample at depth $d$ with bounding valid samples $(d_a, y_a)$ and
$(d_b, y_b)$:

- `linear`: $y(d) = (1-t)\,y_a + t\,y_b,\; t = (d-d_a)/(d_b-d_a)$
- `nearest`: $y_a$ if $d-d_a \le d_b-d$, else $y_b$ (ties go to the sample above)
- `ffill`: $y_a$ when $d - d_a \le g_{max}$; `bfill`: $y_b$ when $d_b - d \le g_{max}$

`linear` and `nearest` fill an interval **only if $g \le g_{max}$** (all or nothing)
and need a valid sample on both sides, so leading and trailing intervals are never
extrapolated. A `max_gap` (or an explicit `allow_unlimited=True`) is mandatory, so
bridging a geological interval is always a conscious decision. The function is
deterministic and never alters a valid sample.

**Assumption and limitation.** Filled values are *estimates*, not measurements.
Linear filling assumes the property varies linearly across the gap and cannot
reproduce beds, spikes or boundaries inside it. Use gaps of a few samples for
continuous curves, `nearest` for discrete ones, and carry the mask of filled
samples into downstream work.

**Validation.** A known linear trend is reproduced to $10^{-12}$ on irregular
depths; property tests verify that valid samples never change, that only missing
samples are filled, and that no filled sample violates the gap constraint for any
method.

## Outlier detection

Detectors return flags; they never alter data. Statistics use the finite samples
of each curve separately.

| Method | Rule | Notes |
|---|---|---|
| z-score | $\lvert x-\bar x\rvert / s > k$ (default $k=3$, $s$ with $ddof=1$) | Outliers inflate $\bar x$ and $s$ (masking); with $n$ samples $\lvert z\rvert \le (n-1)/\sqrt n$. Assumes roughly normal data. |
| modified z-score | $M = 0.6745\,(x-\tilde x)/\mathrm{MAD} > 3.5$ | Iglewicz & Hoaglin (1993). If $\mathrm{MAD}=0$ uses $(x-\tilde x)/(1.253314\,\mathrm{MeanAD})$. Robust, but assumes one unimodal population. |
| IQR | outside $[Q_1 - k\,\mathrm{IQR},\; Q_3 + k\,\mathrm{IQR}]$, $k=1.5$ | Tukey's fences. If $\mathrm{IQR}=0$ every value different from the quartile is flagged. |
| rolling (Hampel) | $\lvert x_i - c_i\rvert > k\, s_i$ over a centred window; $c_i$ = window median, $s_i = 1.4826\,\mathrm{MAD}_i$ (or mean/std) | Finds spikes, adapts to trends; features wider than ~half the window are not flagged; flat windows never flag. |
| range | $x < \ell$ or $x > u$ | Configurable physical limits. |

**Limitation.** A statistical outlier is not necessarily a bad measurement; thin
beds, coal, evaporites and fractures give real extremes. The QC report's built-in
ranges are *screening bounds* applied only when the mnemonic is recognised and the
unit matches.

**Validation.** Hand-computed examples (e.g. $z_{max} = 9/\sqrt{10}$ for nine equal
values and one outlier; $M = 114$ for a worked median/MAD example), affine
invariance of the robust detectors, no flag ever on a missing sample, and a spike
test across the internal chunk boundaries of the rolling detector.

## Smoothing and filtering

All filters work in sample space, require a regular depth grid, and filter every
run of valid samples **independently**, so values never leak across a gap and the
gap itself stays empty. Boundaries use edge replication (Savitzky-Golay: a
polynomial fit of the edge window).

| Filter | Operation | Geological implications |
|---|---|---|
| moving average (window $w$) | $\bar x_i = \frac1w\sum_{j} x_{i+j}$ | Attenuates features thinner than $\sim w$ samples, blurs boundaries over $w$ samples, side-lobed response. Reproduces constants and linear trends. |
| median (window $w$) | running median | Removes spikes and keeps monotonic boundaries sharp, but deletes real features narrower than $w/2$ (thin beds, stringers). |
| Gaussian ($\sigma$) | convolution with $e^{-j^2/2\sigma^2}$, truncated at $\pm4\sigma$ | No overshoot or ringing; blurs symmetrically; thin beds ($t \ll \sigma$) attenuated roughly $\propto t/\sigma$. |
| Savitzky-Golay ($w$, order $p$) | local least-squares polynomial | Reproduces polynomials of degree $\le p$ exactly (peak heights and widths preserved); side lobes can overshoot near steps. |
| Butterworth low-pass ($f_c$, order $n$) | zero-phase forward-backward IIR, $\lvert H\rvert^2 = [1+(f/f_c)^{2n}]^{-2}$ | Flat passband, no depth shift; rings near abrupt boundaries; effective resolution $\approx 1/(2f_c)$. |

!!! warning
    Smoothing changes real geological signal. Never interpret bed thickness, peak
    values or net pay from smoothed curves without checking the raw data.

**Validation.** Constants and linear trends preserved (moving average), exact
reproduction of polynomials up to the order (Savitzky-Golay, including the edges),
sharp steps untouched by the median, Gaussian impulse response with unit gain and
variance $\sigma^2$, Butterworth passband gain $\approx1$, stopband gain
$1/(1+4^8)$ for a signal at $4f_c$ and gain $0.5$ at $f_c$, zero lag by
cross-correlation, no leakage across gaps.

## Normalisation

Fitted per curve on the finite samples and applied to finite samples only.

| Method | Transform |
|---|---|
| minmax | $x' = a + (b-a)\,(x - x_{min})/(x_{max}-x_{min})$ |
| standard | $x' = (x-\mu)/\sigma$ (population $\sigma$, $ddof=0$) |
| robust | $x' = (x - \tilde x)/(Q_{hi}-Q_{lo})$ (default IQR) |
| quantile | empirical CDF (uniform) or $\Phi^{-1}$ of it (normal) via interpolation of reference quantiles; ties averaged |

A zero scale is replaced by 1 so constant curves do not produce NaN/inf. The
quantile transform is monotonic and robust but non-linear, clips values outside
the fitted range, and its inverse is exact only inside that range. Fitting is
separate from transforming (`Normalizer.fit`/`transform`), so parameters learned
on training wells can be applied to held-out wells without leakage; parameters are
recorded in the history and serialisable.

**Limitation.** Per-curve scaling removes physical units and can erase genuine
between-well differences; use it for model input, not interpretation.

**Validation.** Hand-computed minmax/standard/robust values, exact quantile
mapping when the reference quantiles equal the data, inverse round trips
(property tests), outlier robustness, train/test parameter reuse.

## Depth alignment across wells

Wells are placed on the lattice $z_k = z_0 + k\,\Delta$ ($z_0$ the `origin`)
restricted to the intersection (or union) of their depth ranges, after converting
to one depth unit. Because every grid is a subset of the same lattice, separately
built grids agree **bit for bit** where they overlap. Resampling follows the Phase 1
rules (no extrapolation, NaN holes not filled).

## Quality-control report

`qc_report` summarises missing data, duplicate depths, invalid measurements,
outliers, availability, coverage, sampling and units, and derives `issues`
(`error`/`warning`/`info`) using screening thresholds. *Invalid measurements* are
infinite values, samples equal to the well's null value (a null that was never
converted) and values outside a plausible range (built-in ranges apply only to
recognised mnemonics **in matching units**, or your own mapping). The output is
strictly valid JSON (`NaN` becomes `null`).

**Limitation.** A clean report means no *detectable* problem. Thresholds and
built-in ranges are triage conventions, not standards.

---

# Visualisation (Phase 3)

Plots are *views of the data*, not analyses. The conventions below are what a
figure guarantees, and the caveats are what it cannot.

## Visualisation conventions

- **Depth axis.** Depth increases downward and is the *same* axis for every track
  (shared y axis). Samples are drawn in ascending depth order on copies, so unsorted
  or repeated depths never produce zig-zag lines and the well is never changed.
- **Windows.** For a depth window $[t, b]$ the samples inside it plus one neighbour on
  each side are drawn, so lines run to the edge of the window.
- **Missing data.** `NaN`/`inf` break the line. A valid sample whose neighbours are
  both missing would produce no segment, so it is drawn as a small marker. Depth
  spans where all curves of a track are missing are hatched; span edges lie halfway
  to the neighbouring valid samples.
- **Automatic limits.** Linear axes cover the data in the window plus 5 %
  $(\min - 0.05\,R,\ \max + 0.05\,R)$ with $R = \max - \min$; log axes pad
  multiplicatively by $(\max/\min)^{0.05}$ and ignore non-positive values.
  Reversed limits draw an axis right-to-left.
- **Log scale rule.** `scale="auto"` is logarithmic only for resistivity curves
  (recognised mnemonics) whose valid values are all strictly positive. A log axis
  never draws non-positive values.

## Histogram

Bins follow `numpy.histogram_bin_edges` (`"auto"` = larger of Sturges,
$\lceil\log_2 n\rceil + 1$, and Freedman-Diaconis, width $2\,\mathrm{IQR}\,n^{-1/3}$).
Logarithmic axes use bins equally spaced in $\log_{10}$. Only valid samples are used
and $n$ is printed on each panel. **Limitation:** the shape depends on the bin
width; very small $n$ or sticky (rounded) data produce misleading histograms.

## Crossplot

Points are the samples where *all* plotted curves are valid. More than `max_points`
(default 50 000) are thinned with a regular stride
$i_k = \mathrm{round}\big(k\,(N-1)/(m-1)\big)$ — deterministic and spanning the whole
interval — and the title states "m of N points". The optional trend line is the
ordinary least-squares fit $y = a x + b$ (in $\log_{10}$ space for log axes), with
$R^2 = 1 - \sum (y_i-\hat y_i)^2 / \sum (y_i-\bar y)^2$ computed on **all** valid
points.

**Limitation.** Neighbouring log samples are strongly autocorrelated, so the nominal
sample count overstates the information content; $R^2$ is descriptive and must not
be used for significance testing. OLS ignores error in $x$ and assumes a single
population: crossplots mixing lithologies will mislead.

## Correlation matrix

Each coefficient uses the samples where *both* curves are valid (pairwise-complete
observations), so different cells may rest on different numbers of samples;
coefficients with fewer than `min_periods` overlapping samples are undefined (blank).
Pearson $r = \operatorname{cov}(x,y)/(\sigma_x\sigma_y)$ measures linear association;
Spearman is Pearson's $r$ of the *ranks*, robust to outliers and monotonic
non-linearity (e.g. resistivity versus porosity). The colour scale is fixed to
$[-1, 1]$ so figures are comparable.

**Limitation.** Logs share depth trends (compaction, lithology cycles), so a large
$|r|$ does not imply a physical relationship, and $r$ depends on the interval chosen
and mixes units. Constant curves have no correlation.

## Missing-data map

Rows are depth, columns are curves, dark cells are missing samples. For wells with
more than `max_rows` samples, consecutive samples are condensed into blocks and a
block is dark if **any** of its samples is missing, so a single missing sample can
never disappear.

## Interactive (Plotly) rendering

The Plotly figure is built from the same decisions as the Matplotlib one (shared
`curve_data`): identical windows, limits, scales, crossovers, discrete facies blocks,
formation tops, zones, reference lines and colours. Differences are presentation only
(Plotly cannot place stacked header axes outside the plot area, so room is reserved
inside the figure).

## Formation tops and zonal statistics

Point picks sorted by depth $z_1 < z_2 < \dots < z_k$ define contiguous zones
$[z_1, z_2),\,[z_2, z_3),\,\dots,\,[z_k, z_{\text{base}}]$ (half-open on every
internal boundary, closed at the well base), ensuring a depth sample sitting exactly
on a formation boundary is never counted twice. Explicit interval tops (where `base`
is supplied) use closed intervals $[z_{\text{top}}, z_{\text{base}}]$. Per-zone
summaries compute `count`, missingness, sample mean, sample standard deviation
(`ddof=1`), `min`, `P10`, `median`, `P90`, and `max` on finite samples only.

## Cross-correlation depth-shift estimation and curve shifting

On a strictly increasing regular depth grid with step $\Delta z$,
`estimate_depth_shift(well, reference, target, max_shift)` evaluates the pairwise-finite
Pearson correlation $r(k\,\Delta z)$ between $\text{reference}(z)$ and
$\text{target}(z - k\,\Delta z)$ for every integer lag
$|k| \le \lfloor \text{max\_shift}/\Delta z \rfloor$ with at least `min_overlap`
finite overlapping pairs. A positive shift $s > 0$ means `target` is shallow relative
to `reference` and must be shifted downward via
$\text{new}(z) = \text{old}(z - s)$ (`shift_curve`), evaluated with the validated
Phase 1 `interpolate_curve` rules (zero extrapolation, NaN holes never bridged).

**Limitation.** Cross-correlation estimates a single constant bulk shift; it cannot
correct depth-varying cable stretch, and periodic formations can have competing
secondary correlation peaks. Always inspect `lags`/`correlations` and a before/after
plot before applying a shift.

## Crossover shading (axis normalisation)

To shade crossover regions between two curves $A$ and $B$ sharing a track across
arbitrary units, reversed axes, or logarithmic scales, each curve is mapped into
normalised visual track coordinates $u \in [0, 1]$ (0 = left edge, 1 = right edge):

$$
u_{\text{lin}}(v) = \frac{v - x_0}{x_1 - x_0}, \qquad
u_{\text{log}}(v) = \frac{\log_{10} v - \log_{10} x_0}{\log_{10} x_1 - \log_{10} x_0}.
$$

Curve $B$ is mapped onto curve $A$'s data coordinate system via
$v_{B \to A} = u_A^{-1}(u_B(v_B))$. Curve $A$ lies visually to the left of curve $B$
precisely where $u_A < u_B$ (for example, low `RHOB` left of reversed `NPHI` indicating
gas crossover), regardless of axis direction or scale.

## Neutron-density lithology reference curves

`plot_neutron_density_crossplot` displays bulk density inverted on the vertical axis
against neutron porosity on the horizontal axis and overlays clean-matrix reference
guides for quartz sandstone ($\rho_{ma} = 2.65\ \text{g/cc}$), calcite limestone
($\rho_{ma} = 2.71\ \text{g/cc}$) and dolomite ($\rho_{ma} = 2.87\ \text{g/cc}$).
Bulk density along each line follows exact mass balance:

$$
\rho_b(\phi) = (1 - \phi)\,\rho_{ma} + \phi\,\rho_f
$$

with configurable pore-fluid density $\rho_f$ (default $1.0\ \text{g/cc}$). Apparent
limestone-calibrated neutron porosity $\phi_N(\phi)$ follows standard Schlumberger
CP-1e reference nodes interpolated on $\phi \in [0, 0.45]$.

**Limitation.** These reference lines assume fresh-water-saturated, clay-free,
limestone-calibrated thermal neutron logs. Gas shifts points upward-left (lower
$\rho_b$ and lower $\phi_N$); clay/shale shifts points downward-right; thermal versus
epithermal tool responses and saline mud filtrates alter the exact trajectories.

## Pickett crossplot (Archie water-saturation lines)

`plot_pickett` plots formation resistivity $R_t$ versus porosity $\phi$ on log-log
axes and overlays iso-$S_w$ reference lines from Archie's equation (Pickett, 1973):

$$
R_t(\phi, S_w) = \frac{a \, R_w}{\phi^m \, S_w^n}
\quad \Longleftrightarrow \quad
\log_{10} R_t = \log_{10}(a R_w) - m \log_{10} \phi - n \log_{10} S_w.
$$

All four parameters ($a$, $m$, $n$, $R_w$) are explicit arguments printed on the figure.

**Limitation.** Archie's relation assumes a clean, clay-free, water-wet formation with
constant $R_w$, $a$, $m$ and $n$. Clay conductivity, variable water salinity, or
vuggy/fractured porosity invalidate straight parallel clean-sand iso-lines.

## Multi-well stratigraphic flattening

In `plot_multiwell_section(..., flatten_on=datum)`, each well $j$ with marker depth
$z_{\text{datum}, j}$ is displayed against shifted depth
$z'_j = z_j - z_{\text{datum}, j}$, placing the datum marker horizontally at $z' = 0$
across every well without modifying any well's stored depths.

**Validation.** Figures and algorithms are validated quantitatively rather than by eye:
drawn line data equal the well data (gaps preserved), every axis shares one inverted
depth range, track widths are proportional, axis normalisation round-trips to
$10^{-10}$ (Hypothesis property tests), depth-shift recovery matches known shifts to
$10^{-9}$, zonal statistics never double-count boundary samples, clean-matrix density
lines satisfy mass balance exactly, Archie iso-lines satisfy $R_t = a R_w/(\phi^m S_w^n)$
exactly, flattened datum tie lines sit at $y = 0$, and saved PNG/PDF/SVG files are
verified non-blank with valid file signatures.


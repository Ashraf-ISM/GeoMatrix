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

# Changelog

All notable changes to GeoMatrix are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added

- **Phase 3: well-log visualisation** (`geomatrix.well.visualization`).
  - `WellLogPlot`: multi-track log display with a depth axis shared by every
    track (increasing downward), configurable track widths, colours, limits (also
    reversed), log/linear scales (automatic log for resistivity), curve fill,
    stacked headers for curves sharing a track, depth-interval selection, hatched
    missing-data intervals, `quick()` default layouts, and `show()` / `save()`
    (PNG, PDF, SVG; HTML via Plotly). `to_plotly()` gives the same display as an
    optional interactive figure.
  - Standalone plots: `plot_curve`, `plot_histogram`, `plot_crossplot` (colour by
    depth/curve, trend line, deterministic thinning), `correlation_matrix` and
    `plot_correlation_matrix` (Pearson/Spearman, pairwise-complete),
    `plot_missing_data`, `plot_qc_report` and `plot_well_comparison`
    (side by side or overlaid).
  - `save_figure` (refuses to overwrite unless asked). Matplotlib and Plotly are
    imported lazily; `geomatrix` still imports without them.
  - Example `examples/well_logs/06_visualisation.py`, tutorial, and a
    "Visualisation conventions" section in the scientific-methods page.
- CI now installs the `visualization` extra for the tests and the type check.
- Release tooling and documentation: `scripts/release.py` and `scripts/release.sh`
  (one-command and interactive/desktop-launcher helper for pre-flight checks,
  TestPyPI rehearsal, and PyPI Trusted Publishing releases) and `docs/publishing.md`.
- **Advanced well-log & Phase 3 visualisation enhancements:**
  - **Formation tops & zonal analysis** (`geomatrix.well.tops`): immutable
    `FormationTop` / `ZoneInterval`, CSV/DataFrame I/O (`read_tops_csv`,
    `tops_from_dataframe`, `tops_to_dataframe`), `derive_zone_intervals`,
    `zonal_statistics` (non-double-counting boundary intervals with P10/P50/P90),
    `Well.tops` / `with_tops` / `add_top` / `slice_zone` (synchronised across
    `to_depth_unit` and `slice_depth`), `Well.describe`, and `Well.clip_curve`.
  - **Depth-shift estimation & correction** (`geomatrix.well.preprocessing.depth_shift`):
    cross-correlation lag estimation (`estimate_depth_shift` / `DepthShiftResult`)
    and conservative curve shifting (`shift_curve` / `Well.shift_curve`, never
    extrapolating or bridging gaps).
  - **Expanded logging mnemonic families** (`SP`, `PEF`, `DRHO`, `BS`, `RMED`,
    `RXO`, `DTS`, `AT90`/`M2R9`, etc.) with automatic log scaling for medium and
    shallow resistivity.
  - **Upgraded `WellLogPlot`** (both Matplotlib and Plotly): crossover shading
    (`add_crossover` in exact normalised axis coordinates across linear, reversed
    and log scales), `FillSpec` (edge, cutoff, and clipped colormap gradient fill),
    discrete lithology/facies tracks (`add_facies_track` with hatches and legend),
    formation-top overlays (`add_tops`), highlighted depth zones (`add_zone`),
    vertical reference lines (`add_reference_line`), standard presets
    (`WellLogPlot.template`: `"triple_combo"`, `"quad_combo"`, `"qc"`, `"basic"`),
    named themes (`THEMES`: `"publication"`, `"presentation"`, `"dark"`,
    `"high_contrast"`), bordered `depth_track=True`, and `show_header=True`.
  - **Advanced petrophysical & diagnostic plots**
    (`geomatrix.well.visualization.advanced`): `plot_neutron_density_crossplot`
    (inverted RHOB with clean-matrix sandstone/limestone/dolomite lines),
    `plot_pickett` (log-log plot with Archie $S_w$ iso-lines), `plot_pairplot`,
    `plot_multiwell_section` (multi-curve correlation panels with formation-top
    tie lines, shaded zones, and stratigraphic datum flattening via `flatten_on`),
    `plot_before_after` (raw vs processed + residual RMSE track),
    `plot_outlier_diagnostics`, `plot_curve_availability`, histogram stats/KDE
    (`show_stats`, `kde`), crossplot `kind="hexbin"`, and lazy plotting shortcuts
    on `Well` and `WellCollection`.
  - **Modern customisable QC dashboards**: redesigned `plot_qc_report` with KPI
    summary cards, open-spine bars with exact data labels, non-overlapping header
    legends, severity-prioritised rounded finding cards flowed in physical units
    (zero text overlap), `theme`, `sort_by`, `severities`, `max_issues`,
    `problem_scale`, `show_kpi`, `show_values`, and `palette` options, plus
    interactive `plot_qc_report_plotly`.
  - Runnable showcase example `examples/well_logs/07_advanced_well_and_visualisation.py`.

### Added (Phase 2)

- **Phase 2: well-log preprocessing and quality control.**
  - Missing data: `missing_report`, `find_missing_intervals`, and constrained
    filling (`fill_missing`: linear, nearest, ffill, bfill) that **requires** an
    explicit `max_gap` (or `allow_unlimited=True`); `fillable_mask` dry run.
  - Outliers: `detect_outliers` (z-score, modified z-score, IQR, rolling/Hampel,
    range) returns inspectable flags; `mask_outliers` applies them explicitly.
  - Smoothing: `smooth_curves` / `Well.smooth` (moving average, median, Gaussian,
    Savitzky-Golay, zero-phase Butterworth low-pass), gap-safe, with documented
    geological implications.
  - Normalisation: `Normalizer` (minmax, standard, robust, quantile) with
    separate fit/transform, inverse, serialisation and pooled multi-well fitting.
  - Depth alignment across wells: `common_depth_grid`, `align_wells`,
    `WellCollection.align` / `align_to`, built on the new `lattice_grid`.
  - `WellQCReport` (`qc_report` / `Well.qc_report`) with strict, machine-readable
    JSON output; `WellCollection.qc_reports`, `qc_summary`, `unit_conflicts`.
  - `Well.history`: immutable, JSON-serialisable record (`ProcessingStep`) of
    every data-changing operation, including the Phase 1 depth operations.
  - Example `examples/well_logs/05_preprocessing_and_qc.py`, a tutorial, and
    scientific-methods documentation for every algorithm.
- `scipy-stubs` added to the `dev` extra for type checking.

### Added (Phase 1)

- **Phase 1: well-log data handling.**
  - `geomatrix.well.Well`: immutable well model (depth, curves, curve units and
    descriptions, LAS header/parameter sections, sampling information) with
    `get_curve`, `get_curve_info`, `to_dataframe`/`from_dataframe`, `summary`
    and `metadata`.
  - Curve management that never mutates or silently overwrites: `add_curve`,
    `rename_curves`, `select_curves`, `drop_curves`, `update_curve_info`,
    `update_metadata`, `compare_curves`, missing/empty-curve detection.
  - Depth handling: sorting, duplicate-depth detection and resolution, sampling
    analysis, slicing, `m`/`ft` conversion, resampling (linear/nearest, per-curve
    methods, `max_gap`) and alignment to another well.
  - `geomatrix.well.WellCollection`: multi-well loading (`from_files`,
    `from_directory`), curve availability, common curves, summaries and batch
    operations.
  - `geomatrix.io.well`: `read_las`, `write_las`, `validate_las`,
    `detect_las_version` (LAS 1.2/2.0; LAS 3.0 best effort) on top of `lasio`.
  - `geomatrix.io`: format registry (`WellFormat`, `register_format`,
    `read_well`, `write_well`) so further formats can be added without changes.
  - Exceptions hierarchy in `geomatrix.exceptions`.
  - Examples in `examples/well_logs/`, a well-log tutorial, and a scientific-methods
    page documenting the algorithms, assumptions and limitations.
  - Tests: unit, property-based (Hypothesis), integration and example tests;
    doctests for all docstring examples.
- `dlis` extra (`dlisio`) for the future DLIS reader.
- CI job that tests a core-only install (no optional extras).

### Changed

- **Project renamed from GeoForge to GeoMatrix** before any release, because the
  old name was already taken on PyPI. The import package is now `geomatrix`
  (`import geomatrix`), the distribution is `geomatrix`, the base exception is
  `GeoMatrixError`, and the test-data environment variable is
  `GEOMATRIX_PUBLIC_LAS_DIR`. Nothing was published under the old name, so no
  migration is needed.

- The `well` extra now contains only `lasio`; `dlisio` moved to the new `dlis`
  extra because it has no wheels on some platforms and is not used yet.
- `pandas-stubs` added to the `dev` extra for type checking.

### Added (Phase 0)

- Phase 0 project foundation: package skeleton, version management
  (`geomatrix.__version__`), `pyproject.toml` with optional dependency groups
  (`well`, `seismic`, `visualization`, `ml`, `dl`, `docs`, `dev`).
- Tooling configuration: Ruff, Pytest, MyPy (strict), pre-commit.
- GitHub Actions workflows (tests, lint, type check, docs, package build),
  issue templates and pull request template.
- Documentation site skeleton (MkDocs Material + mkdocstrings).
- Community files: `CONTRIBUTING.md`, `CODE_OF_CONDUCT.md`, `CITATION.cff`.
- Package import and version tests.

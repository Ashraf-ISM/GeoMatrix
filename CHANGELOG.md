# Changelog

All notable changes to GeoMatrix are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added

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

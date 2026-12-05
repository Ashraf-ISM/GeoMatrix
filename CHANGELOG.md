# Changelog

All notable changes to GeoForge are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added

- Phase 0 project foundation: package skeleton, version management
  (`geoforge.__version__`), `pyproject.toml` with optional dependency groups
  (`well`, `seismic`, `visualization`, `ml`, `dl`, `docs`, `dev`).
- Tooling configuration: Ruff, Pytest, MyPy (strict), pre-commit.
- GitHub Actions workflows (tests, lint, type check, docs, package build),
  issue templates and pull request template.
- Documentation site skeleton (MkDocs Material + mkdocstrings).
- Community files: `CONTRIBUTING.md`, `CODE_OF_CONDUCT.md`, `CITATION.cff`.
- Package import and version tests.

<p align="center">
  <img src="docs/assets/logo.svg" alt="GeoForge logo" width="120">
</p>

<h1 align="center">GeoForge</h1>

<p align="center"><em>Building Open Tools for Computational Geoscience.</em></p>

<p align="center">
  <img alt="License: BSD-3-Clause" src="https://img.shields.io/badge/license-BSD--3--Clause-blue.svg">
  <img alt="Status: pre-alpha" src="https://img.shields.io/badge/status-pre--alpha-orange.svg">
</p>

GeoForge is an open-source Python library of reusable, scientifically validated
algorithms for computational geoscience. It aims to make well-log and seismic
data processing simpler and reproducible, and to provide a shared foundation for
machine-learning workflows and benchmarks in the geosciences.

> **Status: pre-alpha (Phase 0).** The repository foundation is in place; there
> is no scientific functionality yet. APIs will change before the first release.

## Installation

GeoForge supports Python 3.10+ on Linux, Windows and macOS. It is not yet
published on PyPI; install from source:

```bash
git clone https://github.com/geoforge-dev/geoforge.git
cd geoforge
pip install -e ".[dev]"
```

Only NumPy, SciPy and pandas are installed by default. Install optional groups
as needed:

| Extra           | Purpose                                         |
| --------------- | ----------------------------------------------- |
| `well`          | Well-log formats (lasio, dlisio)                |
| `seismic`       | SEG-Y and array tooling (segyio, xarray, dask, zarr) |
| `visualization` | Matplotlib and Plotly                           |
| `ml`            | scikit-learn, XGBoost                           |
| `dl`            | PyTorch                                         |
| `docs`          | MkDocs documentation toolchain                  |
| `dev`           | Tests, linting, type checking, packaging        |

```bash
pip install -e ".[well,visualization]"
```

## Quick start

```python
import geoforge

print(geoforge.__version__)
```

## Planned features

GeoForge is developed in gated phases; each phase must pass its acceptance
criteria (implementation, tests, scientific validation, documentation,
examples) before the next begins.

| Phase | Module                                    | Status      |
| ----- | ----------------------------------------- | ----------- |
| 0     | Project foundation                        | In progress |
| 1     | Well-log data handling (LAS, `Well`)      | Planned     |
| 2     | Well-log preprocessing and QC             | Planned     |
| 3     | Well-log visualisation                    | Planned     |
| 4     | Seismic data handling (SEG-Y)             | Planned     |
| 5     | Seismic processing                        | Planned     |
| 6     | Seismic attributes                        | Planned     |
| Later | Petrophysics, ML, DL, benchmarking        | Future      |

## Documentation

Documentation is built with MkDocs Material from the [`docs/`](docs/) folder:

```bash
pip install -e ".[docs]"
mkdocs serve
```

## Contributing

Contributions are very welcome. Please read [CONTRIBUTING.md](CONTRIBUTING.md)
and the [Code of Conduct](CODE_OF_CONDUCT.md) first. Scientific contributions
must include tests against known analytical or synthetic results.

## Testing

```bash
pytest          # run the test suite
ruff check .    # lint
mypy            # type check
```

Continuous integration runs these checks through GitHub Actions
(see [`.github/workflows`](.github/workflows)).

## License

GeoForge is released under the [BSD 3-Clause License](LICENSE).

## Citation

If you use GeoForge in your work, please cite it using [CITATION.cff](CITATION.cff)
(GitHub's "Cite this repository" button reads this file).

# Installation

GeoForge requires **Python 3.10 or newer** and runs on Linux, Windows and macOS.
It is not yet on PyPI, so install from source.

```bash
git clone https://github.com/Ashraf-ISM/GeoForge.git
cd geoforge
python3 -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -e .
```

Using [uv](https://docs.astral.sh/uv/) instead:

```bash
uv venv && source .venv/bin/activate
uv pip install -e .
```

## Optional dependency groups

Only NumPy, SciPy and pandas are installed by default.

| Extra           | Installs                                  |
| --------------- | ----------------------------------------- |
| `well`          | lasio, dlisio                             |
| `seismic`       | segyio, xarray, dask, zarr                |
| `visualization` | matplotlib, plotly                        |
| `ml`            | scikit-learn, xgboost                     |
| `dl`            | torch                                     |
| `docs`          | mkdocs, mkdocs-material, mkdocstrings     |
| `dev`           | pytest, hypothesis, ruff, mypy, pre-commit, build, twine |

```bash
pip install -e ".[well,visualization]"
```

## Verify

```bash
python -c "import geoforge; print(geoforge.__version__)"
```

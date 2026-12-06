# Developer guide

## Setup 

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
pre-commit install
```

## Everyday commands

| Task               | Command                                   |
| ------------------ | ----------------------------------------- |
| Run tests          | `pytest`                                  |
| Coverage           | `pytest --cov=geomatrix`                   |
| Lint               | `ruff check .`                            |
| Format             | `ruff format .`                           |
| Type check         | `mypy`                                    |
| Build docs         | `pip install -e ".[docs]" && mkdocs build --strict` |
| Build package      | `python -m build`                         |

## Versioning and publishing

The single source of truth is `geomatrix/_version.py`. Follow Semantic Versioning
and record every user-visible change in `CHANGELOG.md`.

For the complete step-by-step release process and one-command / one-click release
helper (`./scripts/release.sh`), see [Publishing to PyPI](publishing.md).

## Repository layout

Directories are created only when needed; the target architecture is described in
the project roadmap. Currently: `geomatrix/` (package), `tests/unit`,
`tests/integration`, `docs/`.

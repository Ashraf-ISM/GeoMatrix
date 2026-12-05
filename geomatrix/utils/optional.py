"""Helpers for importing optional dependencies lazily."""

from __future__ import annotations

import importlib
from types import ModuleType

from geomatrix.exceptions import OptionalDependencyError


def import_optional(module: str, extra: str) -> ModuleType:
    """Import an optional dependency, with an actionable error if missing.

    Parameters
    ----------
    module : str
        Importable module name, e.g. ``"lasio"``.
    extra : str
        Name of the GeoMatrix extra that installs the module, e.g. ``"well"``.

    Returns
    -------
    types.ModuleType
        The imported module.

    Raises
    ------
    OptionalDependencyError
        If the module cannot be imported.

    Examples
    --------
    >>> import_optional("math", "none").__name__
    'math'
    """
    try:
        return importlib.import_module(module)
    except ImportError as exc:
        msg = (
            f"The optional dependency '{module}' is required for this feature. "
            f'Install it with: pip install "geomatrix[{extra}]"'
        )
        raise OptionalDependencyError(msg) from exc

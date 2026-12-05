"""Helpers for turning results into plain, JSON-serialisable Python objects."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pandas as pd


def to_jsonable(obj: Any) -> Any:
    """Recursively convert *obj* into JSON-serialisable built-in types.

    * NumPy scalars/arrays and pandas objects become Python scalars/lists/records.
    * ``NaN`` and infinities become ``None`` (JSON has no representation for them).
    * Mappings, sequences and dataclasses with ``to_dict`` are converted
      recursively; tuples become lists.

    Parameters
    ----------
    obj : Any
        Object to convert.

    Returns
    -------
    Any
        A structure containing only ``dict``, ``list``, ``str``, ``int``,
        ``float``, ``bool`` and ``None``.

    Examples
    --------
    >>> to_jsonable({"a": np.float64("nan"), "b": np.array([1, 2]), "c": (1, 2)})
    {'a': None, 'b': [1, 2], 'c': [1, 2]}
    """
    if obj is None or isinstance(obj, (bool, str)):
        return obj
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    if isinstance(obj, (int, np.integer)):
        return int(obj)
    if isinstance(obj, (float, np.floating)):
        f = float(obj)
        return f if math.isfinite(f) else None
    if isinstance(obj, np.ndarray):
        return [to_jsonable(x) for x in obj.tolist()]
    if isinstance(obj, pd.DataFrame):
        return to_jsonable(obj.reset_index().to_dict("records"))
    if isinstance(obj, pd.Series):
        return to_jsonable(obj.to_dict())
    if isinstance(obj, dict):
        return {str(k): to_jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple, set, frozenset)):
        return [to_jsonable(v) for v in obj]
    to_dict = getattr(obj, "to_dict", None)
    if callable(to_dict):
        return to_jsonable(to_dict())
    return str(obj)

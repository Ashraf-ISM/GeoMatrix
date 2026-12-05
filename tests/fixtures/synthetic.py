"""Synthetic well-log data with analytically known properties.

Nothing here is real data: every value is generated from simple functions so
tests can assert exact expected results.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence

import numpy as np

from geomatrix.well import Well


def synthetic_well(
    n: int = 101,
    step: float = 0.5,
    top: float = 1000.0,
    name: str = "SYNTH-1",
) -> Well:
    """Return a regular well with known curves.

    Curves
    ------
    GR   : ``60 + 30 sin(2 pi (d - top) / 20)`` with NaN at samples 10-12.
    RHOB : ``2.3 + 0.1 cos(2 pi (d - top) / 40)``, no gaps.
    LIN  : ``2 d + 1`` (exactly linear in depth, used for interpolation tests).
    """
    depth = top + step * np.arange(n)
    rel = depth - top
    gr = 60.0 + 30.0 * np.sin(2 * np.pi * rel / 20.0)
    if n > 12:
        gr[10:13] = np.nan
    rhob = 2.3 + 0.1 * np.cos(2 * np.pi * rel / 40.0)
    lin = 2.0 * depth + 1.0
    from geomatrix.well import CurveInfo

    return Well(
        name,
        depth,
        {"GR": gr, "RHOB": rhob, "LIN": lin},
        depth_name="DEPT",
        depth_unit="m",
        curve_info={
            "GR": CurveInfo("GR", "GAPI", "Gamma ray"),
            "RHOB": CurveInfo("RHOB", "G/CC", "Bulk density"),
            "LIN": CurveInfo("LIN", "UNIT", "Linear test curve"),
        },
    )


def _fmt(value: float, null: float) -> str:
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return repr(float(null))
    return repr(float(value))


def make_las_text(
    depth: Sequence[float],
    curves: Mapping[str, Sequence[float]],
    *,
    version: str | None = "2.0",
    null: float = -999.25,
    well: str | None = "SYNTH-1",
    wrap: str = "NO",
    depth_unit: str = "M",
    depth_mnemonic: str = "DEPT",
    units: Mapping[str, str] | None = None,
    descriptions: Mapping[str, str] | None = None,
    strt: float | str = "auto",
    stop: float | str = "auto",
    step: float | str = "auto",
    extra_well: Sequence[str] = (),
    params: Sequence[str] = (),
    other: str = "",
    include_ascii: bool = True,
) -> str:
    """Build the text of a LAS file from arrays (NaN is written as *null*)."""
    units = dict(units or {})
    descriptions = dict(descriptions or {})
    d = list(depth)
    if strt == "auto":
        strt = d[0] if d else 0.0
    if stop == "auto":
        stop = d[-1] if d else 0.0
    if step == "auto":
        step = (d[1] - d[0]) if len(d) > 1 else 0.0

    lines: list[str] = ["~Version Information"]
    if version is not None:
        lines.append(f"VERS.   {version} : CWLS LOG ASCII STANDARD")
    lines.append(f"WRAP.   {wrap} : one line per depth step")
    lines.append("~Well Information")
    lines += [
        f"STRT.{depth_unit}   {strt} : START DEPTH",
        f"STOP.{depth_unit}   {stop} : STOP DEPTH",
        f"STEP.{depth_unit}   {step} : STEP",
        f"NULL.   {null} : NULL VALUE",
    ]
    if well is not None:
        lines.append(f"WELL.   {well} : WELL")
    lines += list(extra_well)
    lines.append("~Curve Information")
    lines.append(f"{depth_mnemonic}.{depth_unit} : Depth")
    for c in curves:
        lines.append(f"{c}.{units.get(c, '')} : {descriptions.get(c, c)}")
    if params:
        lines.append("~Parameter Information")
        lines += list(params)
    if other:
        lines.append("~Other")
        lines.append(other)
    if include_ascii:
        lines.append("~ASCII")
        for i, z in enumerate(d):
            row = [repr(float(z))] + [_fmt(curves[c][i], null) for c in curves]
            lines.append(" ".join(row))
    return "\n".join(lines) + "\n"


def standard_las_text() -> str:
    """A small LAS 2.0 text with header, parameters, other text and nulls."""
    depth = [100.0, 100.5, 101.0, 101.5, 102.0]
    return make_las_text(
        depth,
        {
            "GR": [50.0, float("nan"), 55.0, 56.0, 57.0],
            "RHOB": [2.4, 2.45, float("nan"), 2.5, 2.55],
        },
        units={"GR": "GAPI", "RHOB": "G/CC"},
        descriptions={"GR": "Gamma ray", "RHOB": "Bulk density"},
        extra_well=["COMP.   SYNTHETIC CO : COMPANY", "FLD .   TESTFIELD : FIELD"],
        params=["BHT .DEGC   85.5 : Bottom hole temperature"],
        other="A free text note.",
    )

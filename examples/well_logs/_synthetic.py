"""Synthetic demo wells shared by the well-log examples.

The values are generated from simple smooth functions plus seeded noise; they
are *not* real data and carry no licence restrictions.
"""

from __future__ import annotations

import numpy as np

from geomatrix.well import CurveInfo, Well


def make_demo_well(
    name: str = "DEMO-1",
    top: float = 1000.0,
    n: int = 400,
    step: float = 0.5,
    seed: int = 0,
) -> Well:
    """Create a regularly sampled synthetic well (GR, RHOB, NPHI, RT)."""
    rng = np.random.default_rng(seed)
    depth = top + step * np.arange(n)
    rel = (depth - top) / (n * step)
    gr = 70 + 35 * np.sin(2 * np.pi * 6 * rel) + rng.normal(0, 4, n)
    rhob = 2.45 - 0.15 * np.sin(2 * np.pi * 6 * rel) + rng.normal(0, 0.01, n)
    nphi = 0.20 + 0.10 * np.sin(2 * np.pi * 6 * rel) + rng.normal(0, 0.005, n)
    rt = 10.0 ** (0.8 + 0.6 * np.cos(2 * np.pi * 3 * rel) + rng.normal(0, 0.03, n))
    gr[40:48] = np.nan  # a short logging gap
    return Well(
        name,
        depth,
        {"GR": gr, "RHOB": rhob, "NPHI": nphi, "RT": rt},
        depth_name="DEPT",
        depth_unit="m",
        curve_info={
            "GR": CurveInfo("GR", "GAPI", "Gamma ray (synthetic)"),
            "RHOB": CurveInfo("RHOB", "G/CC", "Bulk density (synthetic)"),
            "NPHI": CurveInfo("NPHI", "V/V", "Neutron porosity (synthetic)"),
            "RT": CurveInfo("RT", "OHMM", "True resistivity (synthetic)"),
        },
    )

"""Shared pytest configuration."""

from __future__ import annotations

import os
import sys

# Headless, deterministic plotting: must be set before matplotlib is imported.
os.environ.setdefault("MPLBACKEND", "Agg")

import pytest
from hypothesis import HealthCheck, settings

from geomatrix.well import Well

from fixtures.synthetic import standard_las_text, synthetic_well

# Deterministic property-based tests so that CI failures are reproducible.
settings.register_profile(
    "geomatrix",
    derandomize=True,
    deadline=None,
    max_examples=60,
    suppress_health_check=[HealthCheck.too_slow],
)
settings.load_profile("geomatrix")


@pytest.fixture
def well() -> Well:
    """A regular synthetic well with known curves (GR has NaN gaps)."""
    return synthetic_well()


@pytest.fixture
def las_text() -> str:
    """Text of a small LAS 2.0 file."""
    return standard_las_text()


@pytest.fixture(autouse=True)
def _close_matplotlib_figures():
    """Close every figure a test opened (no leaks, no 'too many figures' warnings)."""
    yield
    plt = sys.modules.get("matplotlib.pyplot")
    if plt is not None:
        plt.close("all")

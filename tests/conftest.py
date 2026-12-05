"""Shared pytest configuration."""

from __future__ import annotations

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

"""Integration test: installed metadata agrees with the in-source version."""

from importlib import metadata

import geoforge
import pytest

pytestmark = pytest.mark.integration


def test_installed_version_matches_source() -> None:
    assert metadata.version("geoforge") == geoforge.__version__


def test_installed_license_metadata() -> None:
    meta = metadata.metadata("geoforge")
    assert meta.get("License-Expression") == "BSD-3-Clause"


def test_optional_extras_are_declared() -> None:
    extras = set(metadata.metadata("geoforge").get_all("Provides-Extra") or [])
    expected = {"well", "seismic", "visualization", "ml", "dl", "docs", "dev"}
    assert expected <= extras

"""Basic package import and version tests."""

import importlib
import re
import subprocess
import sys

import geomatrix

# Simplified PEP 440 public-version pattern covering the forms GeoMatrix uses.
_PEP440 = re.compile(r"^\d+(\.\d+)*((a|b|rc)\d+)?(\.post\d+)?(\.dev\d+)?$")

_OPTIONAL_MODULES = ("lasio", "dlisio", "segyio", "torch", "matplotlib", "plotly")


def test_import() -> None:
    assert importlib.import_module("geomatrix") is geomatrix


def test_version_is_string() -> None:
    assert isinstance(geomatrix.__version__, str)
    assert geomatrix.__version__


def test_version_is_pep440() -> None:
    assert _PEP440.match(geomatrix.__version__)


def test_public_api() -> None:
    assert geomatrix.__all__ == ["__version__"]


def test_import_does_not_load_optional_dependencies() -> None:
    """A bare ``import geomatrix`` must not import any optional extra."""
    code = (
        "import sys, geomatrix; "
        f"loaded = [m for m in {_OPTIONAL_MODULES!r} if m in sys.modules]; "
        "print(','.join(loaded))"
    )
    result = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        check=True,
    )
    assert result.stdout.strip() == ""

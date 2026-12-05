"""Tests for geomatrix.well.units."""

import numpy as np
import pytest

from geomatrix.well.units import (
    convert_depth,
    depth_conversion_factor,
    is_time_unit,
    normalize_depth_unit,
    normalize_unit,
)


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("m", "m"),
        ("M", "m"),
        ("METRES", "m"),
        (" meters ", "m"),
        ("ft", "ft"),
        ("FT", "ft"),
        ("F", "ft"),
        ("feet", "ft"),
        ("furlong", None),
        ("", None),
        (None, None),
    ],
)
def test_normalize_depth_unit(raw, expected):
    assert normalize_depth_unit(raw) == expected


def test_normalize_unit_strips_but_keeps_case():
    assert normalize_unit("  GAPI ") == "GAPI"
    assert normalize_unit("mV") == "mV"
    assert normalize_unit(None) == ""


@pytest.mark.parametrize("unit", ["s", "ms", "SEC", "us"])
def test_time_units(unit):
    assert is_time_unit(unit)


@pytest.mark.parametrize("unit", ["m", "ft", "", None])
def test_not_time_units(unit):
    assert not is_time_unit(unit)


def test_known_conversion_factor():
    # The international foot is defined as exactly 0.3048 m.
    assert depth_conversion_factor("ft", "m") == 0.3048
    assert depth_conversion_factor("m", "ft") == pytest.approx(1 / 0.3048)
    assert depth_conversion_factor("M", "m") == 1.0


def test_convert_depth_known_values():
    out = convert_depth([0.0, 100.0, 1000.0], "ft", "m")
    np.testing.assert_allclose(out, [0.0, 30.48, 304.8])


def test_convert_roundtrip():
    x = np.linspace(0, 5000, 101)
    back = convert_depth(convert_depth(x, "m", "ft"), "ft", "m")
    np.testing.assert_allclose(back, x, rtol=1e-12)


def test_convert_does_not_modify_input():
    x = np.array([1.0, 2.0])
    convert_depth(x, "m", "ft")
    np.testing.assert_array_equal(x, [1.0, 2.0])


@pytest.mark.parametrize(("src", "dst"), [("yard", "m"), ("m", "yard"), ("", "m")])
def test_unknown_unit_raises(src, dst):
    with pytest.raises(ValueError, match="Unrecognised depth unit"):
        depth_conversion_factor(src, dst)

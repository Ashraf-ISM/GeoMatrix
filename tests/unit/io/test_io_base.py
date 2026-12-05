"""Tests for the format registry and optional-dependency handling."""

import io
import sys

import pytest

from geomatrix.exceptions import (
    GeoMatrixError,
    OptionalDependencyError,
    UnsupportedFormatError,
)
from geomatrix.io import base
from geomatrix.io.base import (
    WellFormat,
    available_formats,
    get_format,
    read_well,
    register_format,
    write_well,
)
from geomatrix.utils.optional import import_optional
from geomatrix.well import Well


@pytest.fixture
def clean_registry():
    """Restore the registry after a test that modifies it."""
    saved = dict(base._REGISTRY)
    yield
    base._REGISTRY.clear()
    base._REGISTRY.update(saved)


class _ToyFormat(WellFormat):
    name = "toy"
    extensions = (".toy",)

    def read(self, source, **options):
        return Well("TOY", [1.0, 2.0], {"A": [float(options.get("v", 1)), 2.0]})


def test_las_is_registered_by_default():
    import geomatrix.io  # noqa: F401

    assert "las" in available_formats()
    assert get_format("las").extensions == (".las",)
    assert get_format("LAS").name == "las"


def test_infer_from_extension_is_case_insensitive():
    assert get_format(path="a/b/well.LAS").name == "las"
    assert get_format(path="well.las").name == "las"


def test_unknown_extension_and_format_errors():
    with pytest.raises(UnsupportedFormatError, match="Cannot infer"):
        get_format(path="well.xyz")
    with pytest.raises(UnsupportedFormatError, match="Unknown well format"):
        get_format("nope")
    with pytest.raises(UnsupportedFormatError, match="either"):
        get_format()
    assert issubclass(UnsupportedFormatError, GeoMatrixError)


def test_register_custom_format_and_read(clean_registry):
    register_format(_ToyFormat())
    assert "toy" in available_formats()
    w = read_well("anything.toy", v=7)
    assert w.name == "TOY"
    assert w.get_curve("A").iloc[0] == 7.0
    assert read_well("whatever.bin", format="toy").name == "TOY"


def test_duplicate_registration_requires_replace(clean_registry):
    register_format(_ToyFormat())
    with pytest.raises(ValueError, match="already registered"):
        register_format(_ToyFormat())
    register_format(_ToyFormat(), replace=True)


def test_read_only_format_cannot_write(clean_registry):
    register_format(_ToyFormat())
    with pytest.raises(UnsupportedFormatError, match="does not support writing"):
        write_well(Well("W", [1.0], {}), "out.toy")


def test_format_is_abstract():
    with pytest.raises(TypeError):
        WellFormat()  # type: ignore[abstract]


def test_read_and_write_well_dispatch_for_las(tmp_path, well):
    pytest.importorskip("lasio")
    p = tmp_path / "w.las"
    assert write_well(well, p) == p
    back = read_well(p)
    assert back.curves == well.curves


# ---------------------------------------------------------- optional deps


def test_import_optional_success():
    assert import_optional("math", "none").__name__ == "math"


def test_import_optional_failure_has_install_hint():
    with pytest.raises(OptionalDependencyError) as exc:
        import_optional("definitely_not_a_module_xyz", "well")
    assert 'pip install "geomatrix[well]"' in str(exc.value)
    assert isinstance(exc.value, ImportError)


def test_well_features_fail_cleanly_without_lasio(monkeypatch):
    from geomatrix.io.well import read_las, validate_las, write_las

    monkeypatch.setitem(sys.modules, "lasio", None)  # makes `import lasio` fail
    with pytest.raises(OptionalDependencyError, match="geomatrix\\[well\\]"):
        read_las(io.StringIO("~V\n"))
    with pytest.raises(OptionalDependencyError):
        write_las(Well("W", [1.0], {}), io.StringIO())
    with pytest.raises(OptionalDependencyError):
        validate_las(io.StringIO("~V\n"))


def test_core_well_model_does_not_need_lasio(monkeypatch):
    monkeypatch.setitem(sys.modules, "lasio", None)
    w = Well("W", [1.0, 2.0], {"A": [1.0, 2.0]})
    assert w.resample(0.5).n_samples == 3
    assert w.to_dataframe().shape == (2, 1)

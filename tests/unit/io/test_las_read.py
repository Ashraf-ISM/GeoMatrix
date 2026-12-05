"""Tests for LAS reading (requires the optional ``lasio`` dependency)."""

import io
import warnings

import numpy as np
import pytest

pytest.importorskip("lasio")

from geomatrix.exceptions import InvalidDepthError, LASError
from geomatrix.io.well import detect_las_version, read_las

from fixtures.synthetic import make_las_text, standard_las_text


def _read(text, **kw):
    return read_las(io.StringIO(text), **kw)


# -------------------------------------------------------------------- basics


def test_reads_curves_units_descriptions_and_depth(las_text):
    w = _read(las_text)
    assert w.name == "SYNTH-1"
    assert w.curves == ["GR", "RHOB"]
    assert w.depth.tolist() == [100.0, 100.5, 101.0, 101.5, 102.0]
    assert w.depth_name == "DEPT"
    assert w.depth_unit == "M"
    assert w.curve_units() == {"GR": "GAPI", "RHOB": "G/CC"}
    assert w.get_curve_info("GR").description == "Gamma ray"
    assert w.las_version == "2.0"
    assert w.null_value == -999.25


def test_null_values_become_nan(las_text):
    w = _read(las_text)
    assert w.get_curve("GR").isna().tolist() == [False, True, False, False, False]
    assert w.get_curve("RHOB").isna().tolist() == [False, False, True, False, False]
    assert not (w.get_curve("GR") == -999.25).any()


def test_header_parameters_and_other_are_preserved(las_text):
    w = _read(las_text)
    assert w.header["COMP"].value == "SYNTHETIC CO"
    assert w.header["COMP"].description == "COMPANY"
    assert w.header["FLD"].value == "TESTFIELD"
    assert "STRT" not in w.header  # derived items are not stored
    assert "WELL" not in w.header
    assert w.parameters["BHT"].value == 85.5
    assert w.parameters["BHT"].unit == "DEGC"
    assert w.other == "A free text note."
    m = w.metadata
    assert m["COMP"] == "SYNTHETIC CO"
    assert m["STRT"] == 100.0
    assert m["STOP"] == 102.0
    assert m["STEP"] == pytest.approx(0.5)


def test_python_native_header_values(las_text):
    w = _read(las_text)
    assert type(w.parameters["BHT"].value) is float
    assert type(w.header["COMP"].value) is str


def test_reading_from_path_str_and_pathlib(tmp_path, las_text):
    p = tmp_path / "demo_well.las"
    p.write_text(las_text)
    for src in (p, str(p)):
        w = read_las(src)
        assert w.source == str(p)
        assert w.curves == ["GR", "RHOB"]


def test_name_resolution(tmp_path):
    text_no_well = make_las_text([1.0, 2.0], {"GR": [1.0, 2.0]}, well=None)
    assert _read(text_no_well).name == "UNNAMED"
    p = tmp_path / "fallback_name.las"
    p.write_text(text_no_well)
    assert read_las(p).name == "fallback_name"
    assert read_las(p, name="override").name == "override"


def test_missing_file(tmp_path):
    with pytest.raises(FileNotFoundError, match="not found"):
        read_las(tmp_path / "nope.las")


def test_url_like_strings_are_treated_as_paths_not_fetched():
    with pytest.raises(FileNotFoundError):
        read_las("https://example.invalid/some.las")


# ------------------------------------------------------------------ versions


@pytest.mark.parametrize(
    ("vers", "expected"), [("1.2", "1.2"), ("2.0", "2.0"), ("2", "2.0")]
)
def test_detect_version(vers, expected):
    text = make_las_text([1.0], {"A": [1.0]}, version=vers)
    assert detect_las_version(io.StringIO(text)) == expected


def test_detect_version_missing():
    text = make_las_text([1.0], {"A": [1.0]}, version=None)
    assert detect_las_version(io.StringIO(text)) is None


def test_detect_version_from_path(tmp_path, las_text):
    p = tmp_path / "x.las"
    p.write_text(las_text)
    assert detect_las_version(p) == "2.0"
    with pytest.raises(FileNotFoundError):
        detect_las_version(tmp_path / "missing.las")


def test_las_12_reads_without_warning():
    text = make_las_text([1.0, 2.0], {"GR": [1.0, 2.0]}, version="1.2")
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        w = _read(text)
    assert w.las_version == "1.2"


def test_las_3_warns_but_reads():
    text = make_las_text([1.0, 2.0], {"GR": [1.0, 2.0]}, version="3.0")
    with pytest.warns(UserWarning, match="not fully supported"):
        w = _read(text)
    assert w.las_version == "3.0"
    assert w.curves == ["GR"]


def test_missing_version_warns():
    text = make_las_text([1.0, 2.0], {"GR": [1.0, 2.0]}, version=None)
    with pytest.warns(UserWarning, match="undeclared"):
        w = _read(text)
    assert w.las_version is None


# --------------------------------------------------------------- null handling


def test_custom_null_value_is_used_and_recorded():
    text = make_las_text(
        [1.0, 2.0, 3.0], {"GR": [1.0, float("nan"), 3.0]}, null=-9999.0
    )
    w = _read(text)
    assert w.null_value == -9999.0
    assert w.get_curve("GR").isna().tolist() == [False, True, False]


def test_null_policy_none_keeps_raw_numbers(las_text):
    w = _read(las_text, null_policy="none")
    assert w.get_curve("GR").iloc[1] == -999.25


def test_curve_entirely_null_is_detected():
    text = make_las_text(
        [1.0, 2.0, 3.0], {"GR": [1.0, 2.0, 3.0], "BAD": [float("nan")] * 3}
    )
    w = _read(text)
    assert w.empty_curves() == ["BAD"]
    assert w.curves == ["GR", "BAD"]  # kept, not silently dropped


def test_required_curves_modes():
    text = make_las_text(
        [1.0, 2.0], {"GR": [1.0, 2.0], "BAD": [float("nan"), float("nan")]}
    )
    with pytest.warns(
        UserWarning, match=r"missing or entirely null.*\['NPHI', 'BAD'\]"
    ):
        _read(text, required_curves=["GR", "NPHI", "BAD"])
    with pytest.raises(LASError, match="NPHI"):
        _read(text, required_curves=["GR", "NPHI"], on_missing="raise")
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        _read(text, required_curves=["GR", "NPHI"], on_missing="ignore")
        _read(text, required_curves=["GR"])  # all present: no warning
    with pytest.raises(ValueError, match="on_missing"):
        _read(text, on_missing="explode")  # type: ignore[arg-type]


# -------------------------------------------------------------- depth handling


def test_depth_not_silently_sorted_or_deduplicated():
    depth = [3.0, 1.0, 2.0, 2.0]
    w = _read(make_las_text(depth, {"A": [30.0, 10.0, 20.0, 21.0]}, step=1.0))
    assert w.depth.tolist() == depth
    assert not w.is_sorted
    assert w.has_duplicate_depths


def test_decreasing_depth_is_read_as_is():
    w = _read(make_las_text([3.0, 2.0, 1.0], {"A": [3.0, 2.0, 1.0]}, step=-1.0))
    assert w.depth.tolist() == [3.0, 2.0, 1.0]
    assert w.sampling.is_monotonic_decreasing


def test_irregular_depth_sampling_is_preserved():
    depth = [0.0, 0.5, 1.0, 3.0, 3.5]
    w = _read(make_las_text(depth, {"A": [1.0] * 5}, step=0.0))
    assert w.depth.tolist() == depth
    assert not w.sampling.is_regular
    assert w.sampling.n_gaps == 1


def test_null_depth_is_rejected():
    text = make_las_text([1.0, float("nan"), 3.0], {"A": [1.0, 2.0, 3.0]})
    with pytest.raises(InvalidDepthError):
        _read(text)


def test_duplicate_mnemonics_are_renamed_by_lasio():
    text = make_las_text([1.0, 2.0], {"GR": [1.0, 2.0], "GR2": [3.0, 4.0]}).replace(
        "GR2.", "GR."
    )
    w = _read(text)
    assert w.curves == ["GR:1", "GR:2"]


def test_wrapped_las_is_supported():
    text = """~V
VERS. 2.0 : CWLS
WRAP. YES : wrapped
~W
STRT.M 1.0 : s
STOP.M 3.0 : e
STEP.M 1.0 : st
NULL. -999.25 : null
WELL. WRAPPED : well
~C
DEPT.M : depth
A. : a
B. : b
~A
1.0
10.0 11.0
2.0
20.0 21.0
3.0
30.0 31.0
"""
    w = _read(text)
    assert w.depth.tolist() == [1.0, 2.0, 3.0]
    assert w.get_curve("A").tolist() == [10.0, 20.0, 30.0]
    assert w.get_curve("B").tolist() == [11.0, 21.0, 31.0]


def test_empty_data_section_gives_empty_well():
    text = make_las_text([], {"GR": []}, include_ascii=False) + "~ASCII\n"
    w = _read(text)
    assert w.n_samples == 0
    assert w.curves == ["GR"]


# ------------------------------------------------------------------- bad input


@pytest.mark.parametrize("bad", ["", "not a las file", "garbage\nmore garbage\n"])
def test_non_las_content_raises_las_error(bad):
    with pytest.raises(LASError, match="Could not parse"):
        _read(bad)


def test_time_indexed_log_rejected():
    text = make_las_text(
        [0.0, 1.0], {"GR": [1.0, 2.0]}, depth_unit="S", depth_mnemonic="TIME"
    )
    with pytest.raises(LASError, match="indexed by time"):
        _read(text)


def test_las_error_is_a_value_error_and_geomatrix_error():
    from geomatrix.exceptions import GeoMatrixError

    with pytest.raises(ValueError, match="Could not parse"):
        _read("garbage")
    with pytest.raises(GeoMatrixError):
        _read("garbage")


# -------------------------------------------------------------------- encodings


def test_utf8_bom_and_cp1252_files(tmp_path):
    text = make_las_text(
        [1.0, 2.0],
        {"GR": [1.0, 2.0]},
        descriptions={"GR": "Gamma ray \u00e9"},
        extra_well=["COMP.   Soci\u00e9t\u00e9 : COMPANY"],
    )
    bom = tmp_path / "bom.las"
    bom.write_bytes(b"\xef\xbb\xbf" + text.encode("utf-8"))
    assert read_las(bom).header["COMP"].value == "Soci\u00e9t\u00e9"

    legacy = tmp_path / "cp1252.las"
    legacy.write_bytes(text.encode("cp1252"))
    w = read_las(legacy)
    assert w.header["COMP"].value == "Soci\u00e9t\u00e9"
    assert w.get_curve_info("GR").description == "Gamma ray \u00e9"


def test_bytes_stream_is_accepted(las_text):
    w = read_las(io.StringIO(las_text))
    assert w.n_samples == 5
    # a text stream that already holds the content of standard_las_text()
    assert standard_las_text() == las_text


def test_values_are_float64():
    w = _read(standard_las_text())
    assert w.depth.dtype == np.float64
    assert w.get_curve("GR").dtype == np.float64


def test_depth_unit_falls_back_to_strt_unit_when_curve_has_none():
    text = make_las_text([1.0, 2.0], {"GR": [1.0, 2.0]}).replace("DEPT.M :", "DEPT. :")
    assert _read(text).depth_unit == "M"


def test_binary_stream_is_decoded(las_text):
    w = read_las(io.BytesIO(las_text.encode("utf-8")))
    assert w.curves == ["GR", "RHOB"]

"""Tests for LAS validation (requires ``lasio``)."""

import io
import json

import pytest

pytest.importorskip("lasio")

from geomatrix.io.well import validate_las

from fixtures.synthetic import make_las_text, standard_las_text


def _validate(text):
    return validate_las(io.StringIO(text))


def _codes(report):
    return {i.code for i in report.issues}


def test_clean_file_is_valid_without_warnings():
    r = _validate(standard_las_text())
    assert r.is_valid
    assert r.errors == []
    assert r.warnings == []
    assert r.las_version == "2.0"


def test_report_serialisation_and_text():
    r = _validate("garbage")
    d = json.loads(json.dumps(r.to_dict()))
    assert d["is_valid"] is False
    assert d["issues"][0]["severity"] == "error"
    assert "INVALID" in str(r)
    assert "[error]" in str(_validate("garbage"))


def test_non_las_text_reports_missing_sections():
    r = _validate("not a las file")
    assert not r.is_valid
    assert _codes(r) >= {"missing_section"}
    assert len([i for i in r.errors if i.code == "missing_section"]) == 4


def test_missing_ascii_section():
    r = _validate(make_las_text([1.0], {"A": [1.0]}, include_ascii=False))
    assert not r.is_valid
    assert any("ASCII" in i.message for i in r.errors)


def test_missing_and_unsupported_version():
    r = _validate(make_las_text([1.0, 2.0], {"A": [1.0, 2.0]}, version=None))
    assert "no_version" in _codes(r)
    assert r.is_valid  # a warning only
    r3 = _validate(make_las_text([1.0, 2.0], {"A": [1.0, 2.0]}, version="3.0"))
    assert "unsupported_version" in _codes(r3)
    assert r3.is_valid


def test_duplicate_mnemonics_flagged():
    text = make_las_text([1.0, 2.0], {"GR": [1.0, 2.0], "GR2": [1.0, 2.0]}).replace(
        "GR2.", "GR."
    )
    assert "duplicate_mnemonics" in _codes(_validate(text))


def test_column_count_mismatch_is_an_error():
    text = make_las_text([1.0, 2.0], {"A": [1.0, 2.0], "B": [1.0, 2.0]})
    broken = text.replace("1.0 1.0 1.0", "1.0 1.0")
    r = _validate(broken)
    assert "column_count_mismatch" in _codes(r)
    assert not r.is_valid


def test_time_indexed_is_error():
    text = make_las_text(
        [0.0, 1.0], {"A": [1.0, 2.0]}, depth_unit="S", depth_mnemonic="TIME"
    )
    r = _validate(text)
    assert "time_indexed" in _codes(r)
    assert not r.is_valid


def test_null_depth_is_error():
    r = _validate(make_las_text([1.0, float("nan"), 3.0], {"A": [1.0, 2.0, 3.0]}))
    assert "invalid_depth" in _codes(r)
    assert not r.is_valid


def test_depth_quality_warnings():
    unsorted = _validate(make_las_text([1.0, 3.0, 2.0], {"A": [1.0, 2.0, 3.0]}))
    assert "unsorted_depth" in _codes(unsorted)
    dup = _validate(
        make_las_text([1.0, 2.0, 2.0, 3.0], {"A": [1.0, 2.0, 3.0, 4.0]}, step=1.0)
    )
    assert "duplicate_depths" in _codes(dup)
    assert dup.is_valid


def test_irregular_sampling_is_informational():
    r = _validate(make_las_text([0.0, 1.0, 2.0, 9.0], {"A": [1.0] * 4}, step=0.0))
    codes = {i.code: i.severity for i in r.issues}
    assert codes["irregular_sampling"] == "info"
    assert r.is_valid


def test_header_depth_mismatch_warnings():
    text = make_las_text(
        [100.0, 100.5, 101.0], {"A": [1.0] * 3}, strt=90.0, stop=200.0, step=0.1
    )
    codes = _codes(_validate(text))
    assert {"strt_mismatch", "stop_mismatch", "step_mismatch"} <= codes


def test_empty_curve_and_missing_unit():
    text = make_las_text(
        [1.0, 2.0], {"A": [1.0, 2.0], "BAD": [float("nan")] * 2}, units={"A": "V/V"}
    )
    r = _validate(text)
    codes = _codes(r)
    assert "empty_curve" in codes
    assert "no_unit" in codes  # BAD has no unit
    assert r.is_valid


def test_no_data_rows_warns():
    text = make_las_text([], {"A": []}, include_ascii=False) + "~ASCII\n"
    assert "no_data" in _codes(_validate(text))


def test_validate_path_and_missing_file(tmp_path):
    p = tmp_path / "x.las"
    p.write_text(standard_las_text())
    r = validate_las(p)
    assert r.source == str(p)
    assert r.is_valid
    with pytest.raises(FileNotFoundError):
        validate_las(tmp_path / "missing.las")


def test_validate_never_raises_for_bad_content():
    for bad in ["", "~V\n", "~W\n~C\n~A\n", "\x00\x01"]:
        r = _validate(bad)  # must return a report, not raise
        assert isinstance(r.is_valid, bool)


def test_missing_strt_and_stop_are_reported():
    text = make_las_text([1.0, 2.0], {"A": [1.0, 2.0]})
    stripped = "\n".join(
        ln for ln in text.splitlines() if not ln.startswith(("STRT", "STOP"))
    )
    codes = _codes(_validate(stripped))
    assert {"no_strt", "no_stop"} <= codes


def test_missing_null_declaration_is_reported():
    text = make_las_text([1.0, 2.0], {"A": [1.0, 2.0]})
    stripped = "\n".join(ln for ln in text.splitlines() if not ln.startswith("NULL"))
    assert "no_null_value" in _codes(_validate(stripped))

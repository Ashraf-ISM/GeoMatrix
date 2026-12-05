"""Tests for LAS writing and round-tripping (requires ``lasio``)."""

import io

import numpy as np
import pytest
from hypothesis import given
from hypothesis import strategies as st

pytest.importorskip("lasio")

from geomatrix.exceptions import LASError
from geomatrix.io.well import read_las, write_las
from geomatrix.well import CurveInfo, HeaderItem, Well

from fixtures.synthetic import standard_las_text, synthetic_well


def _roundtrip(well, **kw):
    buf = io.StringIO()
    write_las(well, buf, **kw)
    return buf.getvalue(), read_las(io.StringIO(buf.getvalue()))


def test_roundtrip_preserves_data_and_curve_metadata(well):
    _, back = _roundtrip(well)
    assert back.curves == well.curves
    np.testing.assert_allclose(back.depth, well.depth, rtol=1e-9)
    for c in well.curves:
        np.testing.assert_allclose(
            back.get_curve(c).to_numpy(), well.get_curve(c).to_numpy(), rtol=1e-9
        )
    assert back.curve_units() == well.curve_units()
    assert back.get_curve_info("GR").description == "Gamma ray"
    assert back.depth_unit == "m"
    assert back.name == well.name


def test_roundtrip_nan_survives_as_null(well):
    text, back = _roundtrip(well)
    assert np.isnan(back.get_curve("GR").to_numpy()[10:13]).all()
    assert "-999.25" in text
    assert "nan" not in text.lower().split("~ascii")[1]


def test_roundtrip_from_real_las_preserves_metadata():
    original = read_las(io.StringIO(standard_las_text()))
    _, back = _roundtrip(original)
    assert back.header["COMP"].value == "SYNTHETIC CO"
    assert back.header["FLD"].value == "TESTFIELD"
    assert back.parameters["BHT"].value == 85.5
    assert back.parameters["BHT"].unit == "DEGC"
    assert back.other == "A free text note."
    assert back.name == original.name
    # nothing from the original header is lost or altered ...
    for key, item in original.header.items():
        assert back.header[key] == item
    assert back.parameters == original.parameters
    assert back.curve_info == original.curve_info
    # ... lasio only adds the blank well fields mandatory in LAS 2.0
    added = set(back.header) - set(original.header)
    assert all(back.header[k].value in ("", None) for k in added)
    assert back.equals(original, rtol=1e-9, check_metadata=False)


def test_custom_null_value_roundtrip(well):
    text, back = _roundtrip(well, null_value=-9999.0)
    assert back.null_value == -9999.0
    assert "-9999" in text
    assert np.isnan(back.get_curve("GR").to_numpy()[10])


@pytest.mark.parametrize("version", ["1.2", "2.0"])
def test_versions(well, version):
    text, back = _roundtrip(well, version=version)
    assert f"VERS.   {version}" in text
    assert back.las_version == version


def test_invalid_version_rejected(well):
    with pytest.raises(LASError, match="Unsupported LAS version"):
        write_las(well, io.StringIO(), version="3.0")  # type: ignore[arg-type]


def test_step_written_for_regular_and_zero_for_irregular():
    reg = Well("R", [0.0, 0.5, 1.0], {"A": [1.0, 2.0, 3.0]})
    text, _ = _roundtrip(reg)
    step_line = next(ln for ln in text.splitlines() if ln.startswith("STEP"))
    assert float(step_line.split()[1]) == pytest.approx(0.5)

    irr = Well("I", [0.0, 0.5, 3.0], {"A": [1.0, 2.0, 3.0]})
    text, back = _roundtrip(irr)
    step_line = next(ln for ln in text.splitlines() if ln.startswith("STEP"))
    assert float(step_line.split()[1]) == 0.0
    assert back.depth.tolist() == [0.0, 0.5, 3.0]


def test_decreasing_depth_gets_negative_step():
    w = Well("D", [3.0, 2.0, 1.0], {"A": [1.0, 2.0, 3.0]})
    text, back = _roundtrip(w)
    step_line = next(ln for ln in text.splitlines() if ln.startswith("STEP"))
    assert float(step_line.split()[1]) == pytest.approx(-1.0)
    assert back.depth.tolist() == [3.0, 2.0, 1.0]


def test_unsorted_and_duplicate_depth_written_as_is():
    w = Well("U", [2.0, 1.0, 1.0], {"A": [1.0, 2.0, 3.0]})
    _, back = _roundtrip(w)
    assert back.depth.tolist() == [2.0, 1.0, 1.0]
    assert back.get_curve("A").tolist() == [1.0, 2.0, 3.0]


def test_duplicate_style_names_roundtrip():
    w = Well("W", [1.0, 2.0], {"GR:1": [1.0, 2.0], "GR:2": [3.0, 4.0]})
    _, back = _roundtrip(w)
    assert back.curves == ["GR:1", "GR:2"]


def test_writing_never_modifies_the_well(well):
    snapshot = well.copy()
    _roundtrip(well)
    assert well.equals(snapshot)


# ----------------------------------------------------------- file safety


def test_write_to_path_and_no_silent_overwrite(tmp_path, well):
    p = tmp_path / "out.las"
    assert write_las(well, p) == p
    assert p.exists()
    first = p.read_text()
    with pytest.raises(FileExistsError, match="overwrite=True"):
        write_las(well.drop_curves(["GR"]), p)
    assert p.read_text() == first  # untouched
    write_las(well.drop_curves(["GR"]), p, overwrite=True)
    assert "GR" not in read_las(p).curves


def test_str_path_accepted(tmp_path, well):
    p = tmp_path / "s.las"
    write_las(well, str(p))
    assert read_las(str(p)).n_samples == well.n_samples


def test_failed_write_leaves_no_file(tmp_path):
    p = tmp_path / "bad.las"
    w = Well("W", [1.0, 2.0], {"A": [1.0, np.inf]})
    with pytest.raises(LASError):
        write_las(w, p)
    assert not p.exists()


def test_stream_returns_none(well):
    assert write_las(well, io.StringIO()) is None


# ---------------------------------------------------------- invalid content


def test_infinite_values_rejected():
    w = Well("W", [1.0, 2.0], {"A": [1.0, np.inf]})
    with pytest.raises(LASError, match="infinite"):
        write_las(w, io.StringIO())


def test_value_equal_to_null_rejected_to_avoid_ambiguity():
    w = Well("W", [1.0, 2.0], {"A": [1.0, -999.25]})
    with pytest.raises(LASError, match="null value"):
        write_las(w, io.StringIO())
    # choosing another null value makes it writable and exact
    _, back = _roundtrip(w, null_value=-9999.0)
    assert back.get_curve("A").tolist() == [1.0, -999.25]


def test_empty_well_rejected():
    with pytest.raises(LASError, match="empty"):
        write_las(Well("E", [], {"A": []}), io.StringIO())


def test_float_format_controls_precision():
    w = Well("W", [1.0, 2.0], {"A": [1 / 3, 2 / 3]})
    _, hi = _roundtrip(w)
    _, lo = _roundtrip(w, float_format="%.3f")
    assert abs(hi.get_curve("A").iloc[0] - 1 / 3) < 1e-9
    assert lo.get_curve("A").iloc[0] == pytest.approx(0.333, abs=1e-12)


def test_header_and_parameter_objects_written():
    w = Well(
        "W",
        [1.0, 2.0],
        {"A": [1.0, 2.0]},
        header={
            "COMP": HeaderItem("COMP", "ACME", "", "Company"),
            "XTRA": HeaderItem("XTRA", 12.5, "m", "extra"),
        },
        parameters={"BHT": HeaderItem("BHT", 85.5, "DEGC", "bht")},
        other="note",
        curve_info={"A": CurveInfo("A", "V/V", "desc", "code")},
    )
    _, back = _roundtrip(w)
    assert back.header["COMP"].value == "ACME"
    assert back.header["XTRA"].value == 12.5
    assert back.header["XTRA"].unit == "m"
    assert back.parameters["BHT"].value == 85.5
    assert back.other == "note"
    assert back.get_curve_info("A").unit == "V/V"


def test_well_name_from_object_is_written():
    text, _ = _roundtrip(Well("MY-WELL", [1.0], {"A": [1.0]}))
    assert "MY-WELL" in text


# ----------------------------------------------------------- property tests


@given(
    n=st.integers(1, 40),
    seed=st.integers(0, 2**32 - 1),
    nan_frac=st.floats(0.0, 0.9),
)
def test_property_las_roundtrip(n, seed, nan_frac):
    rng = np.random.default_rng(seed)
    depth = 100.0 + np.cumsum(rng.uniform(0.01, 2.0, n))
    a = rng.normal(50, 20, n)
    b = 10.0 ** rng.uniform(-3, 3, n)
    a[rng.random(n) < nan_frac] = np.nan
    w = Well("P", depth, {"A": a, "B": b})
    _, back = _roundtrip(w)
    np.testing.assert_allclose(back.depth, w.depth, rtol=1e-9)
    np.testing.assert_allclose(
        back.get_curve("A").to_numpy(), a, rtol=1e-9, equal_nan=True
    )
    np.testing.assert_allclose(back.get_curve("B").to_numpy(), b, rtol=1e-9)


def test_synthetic_well_end_to_end_resample_after_roundtrip():
    original = synthetic_well()
    _, back = _roundtrip(original)
    r = back.resample(0.25)
    np.testing.assert_allclose(
        r.get_curve("LIN").to_numpy(), 2.0 * r.depth + 1.0, rtol=1e-9
    )

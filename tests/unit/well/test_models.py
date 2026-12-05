"""Tests for the Well data model (construction, access, depth handling)."""

import json

import numpy as np
import pytest

from geomatrix.exceptions import (
    CurveNotFoundError,
    InvalidDepthError,
    WellDataError,
)
from geomatrix.well import CurveInfo, HeaderItem, Well

# ------------------------------------------------------------- construction


def test_basic_properties(well):
    assert well.name == "SYNTH-1"
    assert well.curves == ["GR", "RHOB", "LIN"]
    assert well.n_samples == len(well) == 101
    assert (well.top, well.base) == (1000.0, 1050.0)
    assert well.depth_unit == "m"
    assert well.depth_name == "DEPT"
    assert "GR" in well
    assert "XX" not in well


def test_repr_mentions_key_facts(well):
    r = repr(well)
    assert "SYNTH-1" in r
    assert "101" in r
    assert "GR" in r


def test_empty_well_is_allowed():
    w = Well("E", [], {"GR": []})
    assert w.n_samples == 0
    assert np.isnan(w.top)
    assert "empty" in repr(w)
    assert w.summary().curves.loc["GR", "n_valid"] == 0


def test_blank_name_becomes_unnamed():
    assert Well("  ", [1.0], {}).name == "UNNAMED"


@pytest.mark.parametrize("bad", [[1.0, np.nan], [1.0, np.inf], [-np.inf, 1.0]])
def test_invalid_depth_rejected(bad):
    with pytest.raises(InvalidDepthError, match="NaN/infinite"):
        Well("W", bad, {})


def test_length_mismatch_rejected():
    with pytest.raises(WellDataError, match="has 2 samples but depth has 3"):
        Well("W", [1.0, 2.0, 3.0], {"GR": [1.0, 2.0]})


def test_non_numeric_curve_rejected():
    with pytest.raises(WellDataError, match="numeric"):
        Well("W", [1.0, 2.0], {"GR": ["a", "b"]})


def test_two_dimensional_curve_rejected():
    with pytest.raises(WellDataError, match="one-dimensional"):
        Well("W", [1.0, 2.0], {"GR": [[1.0, 2.0], [3.0, 4.0]]})


def test_curve_named_like_depth_rejected():
    with pytest.raises(WellDataError, match="same as the depth axis"):
        Well("W", [1.0], {"DEPT": [1.0]})


@pytest.mark.parametrize("bad_name", ["", "  ", 5])
def test_bad_curve_names_rejected(bad_name):
    with pytest.raises(WellDataError, match="non-empty strings"):
        Well("W", [1.0], {bad_name: [1.0]})


def test_curve_info_for_unknown_curve_rejected():
    with pytest.raises(WellDataError, match="unknown curves"):
        Well("W", [1.0], {"GR": [1.0]}, curve_info={"XX": CurveInfo("XX")})


def test_default_curve_info():
    w = Well("W", [1.0], {"GR": [1.0]})
    assert w.get_curve_info("GR") == CurveInfo("GR", "", "", "")


def test_curve_info_mnemonic_is_forced_to_match_key():
    w = Well("W", [1.0], {"GR": [1.0]}, curve_info={"GR": CurveInfo("OTHER", "GAPI")})
    assert w.get_curve_info("GR").mnemonic == "GR"
    assert w.get_curve_info("GR").unit == "GAPI"


# ------------------------------------------------------------ immutability


def test_constructor_copies_input_arrays():
    depth = np.array([1.0, 2.0, 3.0])
    gr = np.array([10.0, 20.0, 30.0])
    w = Well("W", depth, {"GR": gr})
    depth[0] = 999.0
    gr[0] = 999.0
    assert w.depth[0] == 1.0
    assert w.get_curve("GR").iloc[0] == 10.0


def test_depth_is_read_only(well):
    with pytest.raises(ValueError, match="read-only"):
        well.depth[0] = 0.0
    with pytest.raises(ValueError, match=r"read-only|cannot set WRITEABLE"):
        well.depth.setflags(write=True)


def test_get_curve_returns_independent_copy(well):
    s = well.get_curve("LIN")
    s.iloc[0] = -1.0
    assert well.get_curve("LIN").iloc[0] == pytest.approx(2001.0)


def test_metadata_and_collections_are_copies():
    w = Well(
        "W",
        [1.0],
        {"GR": [1.0]},
        header={"COMP": HeaderItem("COMP", "ACME")},
    )
    w.metadata["COMP"] = "changed"
    w.header.clear()
    w.curve_info.clear()
    assert w.metadata["COMP"] == "ACME"
    assert "COMP" in w.header
    assert "GR" in w.curve_info


# --------------------------------------------------------------- curve access


def test_get_curve_series_indexed_by_depth(well):
    s = well.get_curve("RHOB")
    assert s.name == "RHOB"
    assert s.index.name == "DEPT"
    np.testing.assert_array_equal(s.index.to_numpy(), well.depth)
    assert well["RHOB"].equals(s)


def test_get_curve_known_values(well):
    lin = well.get_curve("LIN")
    np.testing.assert_allclose(lin.to_numpy(), 2.0 * well.depth + 1.0)


def test_missing_curve_error_lists_available_and_hints_case(well):
    with pytest.raises(CurveNotFoundError) as exc:
        well.get_curve("gr")
    msg = str(exc.value)
    assert "Available curves" in msg
    assert "Did you mean ['GR']" in msg
    assert isinstance(exc.value, KeyError)


def test_get_curve_info_and_units(well):
    ci = well.get_curve_info("GR")
    assert (ci.unit, ci.description) == ("GAPI", "Gamma ray")
    assert well.curve_units() == {"GR": "GAPI", "RHOB": "G/CC", "LIN": "UNIT"}
    with pytest.raises(CurveNotFoundError):
        well.get_curve_info("NOPE")


def test_missing_and_empty_curve_detection():
    w = Well("W", [1.0, 2.0], {"GR": [np.nan, np.nan], "RT": [1.0, 2.0]})
    assert w.missing_curves(["GR", "RT", "NPHI"]) == ["NPHI"]
    assert w.empty_curves() == ["GR"]


def test_compare_curves_known_values():
    w = Well(
        "W",
        [1.0, 2.0, 3.0, 4.0],
        {"A": [1.0, 2.0, 3.0, np.nan], "B": [2.0, 3.0, np.nan, 5.0]},
        curve_info={"A": CurveInfo("A", "m"), "B": CurveInfo("B", "ft")},
    )
    c = w.compare_curves("A", "B")
    assert c.n_both_valid == 2
    assert (c.n_only_a, c.n_only_b, c.n_neither) == (1, 1, 0)
    assert c.mean_diff == -1.0
    assert c.max_abs_diff == 1.0
    assert c.rmse == pytest.approx(1.0)
    assert c.correlation == pytest.approx(1.0)
    assert not c.units_match
    assert c.to_dict()["name_a"] == "A"
    with pytest.raises(CurveNotFoundError):
        w.compare_curves("A", "Z")


def test_compare_curves_no_overlap_gives_nan():
    w = Well("W", [1.0, 2.0], {"A": [1.0, np.nan], "B": [np.nan, 2.0]})
    c = w.compare_curves("A", "B")
    assert c.n_both_valid == 0
    assert np.isnan(c.mean_diff)
    assert np.isnan(c.correlation)


def test_compare_constant_curve_correlation_is_nan():
    w = Well("W", [1.0, 2.0, 3.0], {"A": [1.0, 1.0, 1.0], "B": [1.0, 2.0, 3.0]})
    assert np.isnan(w.compare_curves("A", "B").correlation)


# ------------------------------------------------------------------- metadata


def test_metadata_contains_derived_and_header_items():
    w = Well(
        "DEMO",
        [100.0, 100.5, 101.0],
        {"GR": [1.0, 2.0, 3.0]},
        las_version="2.0",
        header={"COMP": HeaderItem("COMP", "ACME", "", "Company")},
    )
    m = w.metadata
    assert m["WELL"] == "DEMO"
    assert m["VERS"] == "2.0"
    assert m["STRT"] == 100.0
    assert m["STOP"] == 101.0
    assert m["STEP"] == pytest.approx(0.5)
    assert m["NULL"] == -999.25
    assert m["COMP"] == "ACME"


def test_metadata_step_is_zero_when_irregular():
    w = Well("W", [0.0, 1.0, 5.0], {})
    assert w.metadata["STEP"] == 0.0


def test_update_metadata_adds_and_edits_without_touching_original():
    w = Well("W", [1.0], {}, header={"COMP": HeaderItem("COMP", "A", "", "Company")})
    w2 = w.update_metadata({"COMP": "B"}, FLD="FIELD1")
    assert w.metadata["COMP"] == "A"
    assert "FLD" not in w.metadata
    assert w2.metadata["COMP"] == "B"
    assert w2.metadata["FLD"] == "FIELD1"
    assert w2.header["COMP"].description == "Company"  # description preserved


def test_update_metadata_well_renames():
    assert Well("A", [1.0], {}).update_metadata(WELL="B").name == "B"
    assert Well("A", [1.0], {}).with_name("C").name == "C"


@pytest.mark.parametrize("key", ["STRT", "STOP", "STEP", "NULL", "VERS"])
def test_update_metadata_rejects_derived_keys(key):
    with pytest.raises(ValueError, match="derived"):
        Well("W", [1.0], {}).update_metadata({key: 1})


# --------------------------------------------------------------------- summary


def test_summary_known_statistics():
    w = Well(
        "W",
        [1.0, 2.0, 3.0, 4.0],
        {"A": [10.0, 20.0, np.nan, 30.0]},
        curve_info={"A": CurveInfo("A", "GAPI", "alpha")},
        depth_unit="m",
        las_version="2.0",
    )
    s = w.summary()
    row = s.curves.loc["A"]
    assert row["n_valid"] == 3
    assert row["n_missing"] == 1
    assert row["pct_missing"] == pytest.approx(25.0)
    assert (row["min"], row["max"], row["mean"]) == (10.0, 30.0, 20.0)
    assert row["std"] == pytest.approx(10.0)  # sample std of 10, 20, 30
    assert row["unit"] == "GAPI"
    assert s.n_samples == 4
    assert s.sampling.is_regular
    text = str(s)
    assert "Well 'W'" in text
    assert "GAPI" in text


def test_summary_treats_inf_as_missing():
    w = Well("W", [1.0, 2.0], {"A": [1.0, np.inf]})
    row = w.summary().curves.loc["A"]
    assert row["n_valid"] == 1
    assert row["max"] == 1.0


def test_summary_to_dict_is_json_serialisable(well):
    d = well.summary().to_dict()
    text = json.dumps(d)
    assert "GR" in text
    assert d["sampling"]["is_regular"] is True


# ---------------------------------------------------------------- depth: info


def test_sampling_properties(well):
    assert well.sampling.step == pytest.approx(0.5)
    assert well.sampling.is_regular
    assert well.is_sorted
    assert not well.has_duplicate_depths
    assert well.sampling_info(rtol=1e-6).is_regular


def test_duplicates_detected():
    w = Well("W", [1.0, 2.0, 2.0, 3.0], {"A": [1.0, 2.0, 3.0, 4.0]})
    assert w.has_duplicate_depths
    assert w.find_duplicate_depths().tolist() == [2.0]
    assert w.duplicate_depth_mask().tolist() == [False, True, True, False]
    assert w.sampling.n_duplicates == 1


def test_sort_by_depth_is_stable_and_keeps_rows_together():
    w = Well("W", [3.0, 1.0, 2.0, 1.0], {"A": [30.0, 10.0, 20.0, 11.0]})
    s = w.sort_by_depth()
    assert s.depth.tolist() == [1.0, 1.0, 2.0, 3.0]
    assert s.get_curve("A").tolist() == [10.0, 11.0, 20.0, 30.0]  # stable
    assert w.depth.tolist() == [3.0, 1.0, 2.0, 1.0]  # original untouched
    assert s.is_sorted
    assert not w.is_sorted


def test_sort_descending():
    w = Well("W", [1.0, 3.0, 2.0], {"A": [1.0, 3.0, 2.0]})
    s = w.sort_by_depth(ascending=False)
    assert s.depth.tolist() == [3.0, 2.0, 1.0]
    assert s.get_curve("A").tolist() == [3.0, 2.0, 1.0]


def test_resolve_duplicate_depths_modes():
    w = Well("W", [1.0, 2.0, 2.0], {"A": [1.0, 10.0, 30.0]})
    assert w.resolve_duplicate_depths("mean").get_curve("A").tolist() == [1.0, 20.0]
    assert w.resolve_duplicate_depths("first").get_curve("A").tolist() == [1.0, 10.0]
    assert w.resolve_duplicate_depths("last").get_curve("A").tolist() == [1.0, 30.0]
    assert w.n_samples == 3  # original untouched
    assert not w.resolve_duplicate_depths().has_duplicate_depths


def test_slice_depth_inclusive_and_open_ended(well):
    s = well.slice_depth(1010.0, 1020.0)
    assert (s.top, s.base) == (1010.0, 1020.0)
    assert s.n_samples == 21
    assert well.slice_depth(top=1049.0).n_samples == 3
    assert well.slice_depth(base=1000.4).n_samples == 1
    assert well.slice_depth(2000.0, 3000.0).n_samples == 0
    assert well.n_samples == 101


# ------------------------------------------------------------ depth: unit conv


def test_to_depth_unit_converts_depth_only(well):
    ft = well.to_depth_unit("ft")
    assert ft.depth_unit == "ft"
    np.testing.assert_allclose(ft.depth, well.depth / 0.3048)
    # curve values and curve units are untouched
    np.testing.assert_array_equal(
        ft.get_curve("GR").to_numpy(), well.get_curve("GR").to_numpy()
    )
    assert ft.curve_units() == well.curve_units()
    assert well.depth_unit == "m"


def test_to_depth_unit_same_unit_is_copy(well):
    w = well.to_depth_unit("METRES")
    assert w is not well
    assert w.equals(well)


def test_to_depth_unit_unknown_units():
    with pytest.raises(ValueError, match="target depth unit"):
        Well("W", [1.0], {}).to_depth_unit("yd")
    with pytest.raises(ValueError, match="unrecognised depth unit"):
        Well("W", [1.0], {}, depth_unit="yd").to_depth_unit("m")


# ----------------------------------------------------------------- resampling


def test_resample_linear_curve_is_exact(well):
    r = well.resample(0.25)
    assert r.n_samples == 201
    np.testing.assert_allclose(r.depth, 1000.0 + 0.25 * np.arange(201))
    np.testing.assert_allclose(r.get_curve("LIN").to_numpy(), 2.0 * r.depth + 1.0)
    assert well.n_samples == 101  # input untouched


def test_resample_preserves_metadata(well):
    r = well.resample(1.0)
    assert r.name == well.name
    assert r.curve_units() == well.curve_units()
    assert r.depth_unit == well.depth_unit


def test_resample_does_not_fill_gap_in_data(well):
    # GR has NaN at samples 10-12 (depth 1005.0-1006.0)
    r = well.resample(0.5)
    gr = r.get_curve("GR").to_numpy()
    assert np.isnan(gr[10:13]).all()
    # neighbours at the edge of the hole are bracketed by NaN on one side
    r2 = well.resample(0.25)
    gr2 = r2.get_curve("GR").to_numpy()
    assert np.isnan(gr2[19:25]).all()  # 1004.75 .. 1006.0 touches the hole
    assert np.isfinite(gr2[18])  # 1004.5 is an exact original sample


def test_resample_explicit_depth_and_limits(well):
    r = well.resample(depth=[1000.0, 1000.25, 2000.0])
    assert r.depth.tolist() == [1000.0, 1000.25, 2000.0]
    assert np.isnan(r.get_curve("LIN").iloc[2])
    r2 = well.resample(1.0, start=1010.0, stop=1012.0)
    assert r2.depth.tolist() == [1010.0, 1011.0, 1012.0]


def test_resample_curve_specific_methods():
    w = Well(
        "W",
        [0.0, 1.0, 2.0],
        {"GR": [0.0, 10.0, 20.0], "LITH": [1.0, 2.0, 3.0]},
    )
    r = w.resample(0.5, method={"LITH": "nearest"})
    assert r.get_curve("GR").tolist() == [0.0, 5.0, 10.0, 15.0, 20.0]
    assert set(r.get_curve("LITH").to_numpy()) <= {1.0, 2.0, 3.0}


def test_resample_method_names_must_exist():
    w = Well("W", [0.0, 1.0], {"GR": [0.0, 1.0]})
    with pytest.raises(CurveNotFoundError):
        w.resample(0.5, method={"XX": "nearest"})


def test_resample_requires_exactly_one_target(well):
    with pytest.raises(ValueError, match="exactly one"):
        well.resample()
    with pytest.raises(ValueError, match="exactly one"):
        well.resample(0.5, depth=[1000.0])


def test_resample_rejects_unsorted_or_duplicate_depth():
    w = Well("W", [2.0, 1.0], {"A": [1.0, 2.0]})
    with pytest.raises(InvalidDepthError, match="strictly increasing"):
        w.resample(0.5)
    w2 = Well("W", [1.0, 1.0, 2.0], {"A": [1.0, 2.0, 3.0]})
    with pytest.raises(InvalidDepthError):
        w2.resample(0.5)
    # ... and works after the explicit fix
    assert w2.resolve_duplicate_depths().resample(0.5).n_samples == 3


def test_resample_empty_well_with_step_raises():
    with pytest.raises(InvalidDepthError, match="empty well"):
        Well("E", [], {"A": []}).resample(1.0)


def test_resample_max_gap():
    w = Well("W", [0.0, 1.0, 11.0], {"A": [0.0, 1.0, 11.0]})
    r = w.resample(depth=[0.5, 5.0, 11.0], max_gap=2.0)
    assert r.get_curve("A").iloc[0] == pytest.approx(0.5)
    assert np.isnan(r.get_curve("A").iloc[1])
    assert r.get_curve("A").iloc[2] == 11.0


# ------------------------------------------------------------------ alignment


def test_align_to_other_well_in_other_unit(well):
    ref = Well("REF", np.linspace(1000.0, 1010.0, 6) / 0.3048, {}, depth_unit="ft")
    aligned = well.align_to(ref)
    assert aligned.depth_unit == "ft"
    np.testing.assert_allclose(aligned.depth, ref.depth)
    # LIN = 2 d + 1 with d in metres: value at the first ref depth (1000 m)
    assert aligned.get_curve("LIN").iloc[0] == pytest.approx(2001.0)
    assert well.depth_unit == "m"


def test_align_to_array_in_own_unit(well):
    a = well.align_to([1000.0, 1000.25])
    assert a.get_curve("LIN").tolist() == pytest.approx([2001.0, 2001.5])
    assert a.depth_unit == "m"


def test_align_same_unit_well(well):
    ref = Well("REF", [1000.0, 1001.0], {})
    a = well.align_to(ref, method="nearest")
    assert a.depth.tolist() == [1000.0, 1001.0]


# --------------------------------------------------------------------- equality


def test_equals_semantics(well):
    assert well.equals(well.copy())
    assert not well.equals("not a well")
    assert not well.equals(well.drop_curves(["GR"]))
    changed = well.add_curve("GR", np.zeros(well.n_samples), overwrite=True)
    assert not well.equals(changed)
    renamed = well.with_name("OTHER")
    assert not well.equals(renamed)
    assert well.equals(renamed, check_metadata=False)


def test_equals_treats_nan_as_equal(well):
    assert well.equals(well.copy())  # GR contains NaN


def test_compare_arrays_rejects_unequal_lengths():
    from geomatrix.well.curves import compare_arrays

    with pytest.raises(WellDataError, match="equal length"):
        compare_arrays([1.0, 2.0], [1.0])

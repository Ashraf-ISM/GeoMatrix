"""Tests for DataFrame <-> Well conversion."""

import numpy as np
import pandas as pd
import pytest
from hypothesis import given
from hypothesis import strategies as st

from geomatrix.exceptions import InvalidDepthError, WellDataError
from geomatrix.well import HeaderItem, Well

# ------------------------------------------------------------- Well -> DataFrame


def test_to_dataframe_structure(well):
    df = well.to_dataframe()
    assert list(df.columns) == ["GR", "RHOB", "LIN"]
    assert df.index.name == "DEPT"
    np.testing.assert_array_equal(df.index.to_numpy(), well.depth)
    assert df.attrs["well_name"] == "SYNTH-1"
    assert df.attrs["depth_unit"] == "m"
    assert df.attrs["units"]["GR"] == "GAPI"
    assert df.attrs["descriptions"]["GR"] == "Gamma ray"


def test_to_dataframe_subset_and_unknown(well):
    df = well.to_dataframe(["LIN"])
    assert list(df.columns) == ["LIN"]
    from geomatrix.exceptions import CurveNotFoundError

    with pytest.raises(CurveNotFoundError):
        well.to_dataframe(["NOPE"])


def test_to_dataframe_is_independent_copy(well):
    df = well.to_dataframe()
    df.iloc[0, 0] = -123.0
    df.index = df.index + 1
    assert well.get_curve("GR").iloc[0] != -123.0
    assert well.depth[0] == 1000.0


def test_to_dataframe_keeps_repeated_depths():
    w = Well("W", [1.0, 1.0, 2.0], {"A": [1.0, 2.0, 3.0]})
    df = w.to_dataframe()
    assert df.index.tolist() == [1.0, 1.0, 2.0]
    assert len(df) == 3


def test_to_dataframe_of_well_without_curves():
    df = Well("W", [1.0, 2.0], {}).to_dataframe()
    assert df.shape == (2, 0)


# ------------------------------------------------------------- DataFrame -> Well


def test_from_dataframe_uses_index_as_depth():
    df = pd.DataFrame({"GR": [1.0, 2.0]}, index=pd.Index([10.0, 11.0], name="MD"))
    w = Well.from_dataframe(df, name="W")
    assert w.depth.tolist() == [10.0, 11.0]
    assert w.depth_name == "MD"
    assert w.name == "W"
    assert w.curves == ["GR"]


def test_from_dataframe_default_depth_name_and_unit():
    df = pd.DataFrame({"GR": [1.0, 2.0]}, index=[10.0, 11.0])
    w = Well.from_dataframe(df)
    assert w.depth_name == "DEPT"
    assert w.depth_unit == "m"
    assert w.name == "UNNAMED"


def test_from_dataframe_depth_column():
    df = pd.DataFrame({"DEPTH": [1.0, 2.0], "GR": [5.0, 6.0]})
    w = Well.from_dataframe(df, depth="DEPTH", depth_unit="ft", units={"GR": "GAPI"})
    assert w.curves == ["GR"]
    assert w.depth_name == "DEPTH"
    assert w.depth_unit == "ft"
    assert w.get_curve_info("GR").unit == "GAPI"


def test_from_dataframe_missing_depth_column():
    with pytest.raises(WellDataError, match="Depth column"):
        Well.from_dataframe(pd.DataFrame({"GR": [1.0]}), depth="MD")


def test_from_dataframe_does_not_modify_input():
    df = pd.DataFrame({"DEPTH": [2.0, 1.0], "GR": [5.0, np.nan]})
    before = df.copy(deep=True)
    Well.from_dataframe(df, depth="DEPTH")
    pd.testing.assert_frame_equal(df, before)


def test_from_dataframe_copies_data():
    df = pd.DataFrame({"GR": [1.0, 2.0]}, index=[1.0, 2.0])
    w = Well.from_dataframe(df)
    df.iloc[0, 0] = 99.0
    assert w.get_curve("GR").iloc[0] == 1.0


def test_from_dataframe_validations():
    with pytest.raises(WellDataError, match="strings"):
        Well.from_dataframe(pd.DataFrame({1: [1.0]}, index=[1.0]))
    with pytest.raises(WellDataError, match="numeric"):
        Well.from_dataframe(pd.DataFrame({"A": ["x"]}, index=[1.0]))
    mi = pd.MultiIndex.from_tuples([("a", 1.0), ("a", 2.0)])
    with pytest.raises(WellDataError, match="MultiIndex"):
        Well.from_dataframe(pd.DataFrame({"A": [1.0, 2.0]}, index=mi))
    with pytest.raises(InvalidDepthError):
        Well.from_dataframe(pd.DataFrame({"A": [1.0, 2.0]}, index=[1.0, np.nan]))


def test_from_dataframe_explicit_arguments_override_attrs(well):
    df = well.to_dataframe()
    w = Well.from_dataframe(
        df,
        name="NEW",
        depth_unit="ft",
        units={"GR": "API"},
        descriptions={"GR": "edited"},
        header={"COMP": HeaderItem("COMP", "ACME")},
    )
    assert w.name == "NEW"
    assert w.depth_unit == "ft"
    assert w.get_curve_info("GR").unit == "API"
    assert w.get_curve_info("GR").description == "edited"
    assert w.get_curve_info("RHOB").unit == "G/CC"  # falls back to attrs
    assert w.header["COMP"].value == "ACME"


# ------------------------------------------------------------------ round trips


def test_roundtrip_preserves_data_and_metadata(well):
    back = Well.from_dataframe(well.to_dataframe())
    assert back.equals(well)
    assert back.curve_units() == well.curve_units()
    assert back.name == well.name


@given(
    n=st.integers(0, 30),
    seed=st.integers(0, 2**32 - 1),
)
def test_property_roundtrip_with_nans(n, seed):
    rng = np.random.default_rng(seed)
    depth = np.sort(rng.uniform(0, 5000, n))
    a = rng.normal(size=n)
    a[rng.random(n) < 0.3] = np.nan
    w = Well("P", depth, {"A": a, "B": rng.normal(size=n)})
    back = Well.from_dataframe(w.to_dataframe())
    assert back.equals(w)


def test_from_dataframe_duplicate_column_names_rejected():
    df = pd.DataFrame([[1.0, 2.0]], columns=["A", "A"], index=[1.0])
    with pytest.raises(WellDataError, match="Duplicate"):
        Well.from_dataframe(df)

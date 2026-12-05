"""Tests for WellCollection (no file I/O needed)."""

import numpy as np
import pandas as pd
import pytest

from geomatrix.exceptions import CurveNotFoundError, WellDataError
from geomatrix.well import Well, WellCollection


def _wells():
    a = Well(
        "A",
        [1.0, 2.0, 3.0],
        {"GR": [1.0, 2.0, 3.0], "RHOB": [2.3, 2.4, 2.5], "EMPTY": [np.nan] * 3},
    )
    b = Well("B", [1.0, 2.0, 3.0, 4.0], {"GR": [4.0, 5.0, 6.0, 7.0], "NPHI": [0.1] * 4})
    c = Well("C", [10.0, 20.0], {"GR": [1.0, 2.0], "RHOB": [2.0, 2.1]})
    return a, b, c


@pytest.fixture
def wells():
    return WellCollection(_wells())


def test_listing_and_access(wells):
    assert wells.names == ["A", "B", "C"]
    assert len(wells) == 3
    assert [w.name for w in wells] == ["A", "B", "C"]
    assert "A" in wells
    assert "Z" not in wells
    assert wells["B"].name == "B"
    assert wells[0].name == "A"
    assert wells[-1].name == "C"
    assert wells.get("Z") is None
    assert wells.get("A") is wells["A"]
    assert "n_wells=3" in repr(wells)


def test_missing_well_message_lists_names(wells):
    with pytest.raises(KeyError, match="Available wells"):
        wells["Z"]


def test_duplicate_names_rejected():
    a, _, _ = _wells()
    with pytest.raises(WellDataError, match="Duplicate well names"):
        WellCollection([a, a.copy()])


def test_non_well_rejected():
    with pytest.raises(WellDataError, match="Well objects"):
        WellCollection(["not a well"])  # type: ignore[list-item]


def test_empty_collection():
    c = WellCollection()
    assert len(c) == 0
    assert c.common_curves() == []
    assert c.all_curves() == []
    assert c.to_dataframe().empty


def test_add_remove_are_non_mutating(wells):
    extra = Well("D", [1.0], {"GR": [1.0]})
    bigger = wells.add(extra)
    assert bigger.names == ["A", "B", "C", "D"]
    assert wells.names == ["A", "B", "C"]
    smaller = wells.remove("B")
    assert smaller.names == ["A", "C"]
    assert wells.names == ["A", "B", "C"]


def test_add_existing_requires_overwrite(wells):
    replacement = Well("A", [1.0], {"X": [1.0]})
    with pytest.raises(WellDataError, match="overwrite=True"):
        wells.add(replacement)
    replaced = wells.add(replacement, overwrite=True)
    assert replaced["A"].curves == ["X"]
    assert wells["A"].curves != ["X"]


def test_remove_unknown(wells):
    with pytest.raises(KeyError):
        wells.remove("Z")


def test_curve_sets(wells):
    assert wells.all_curves() == ["GR", "RHOB", "EMPTY", "NPHI"]
    assert wells.common_curves() == ["GR"]


def test_curve_availability_table_treats_empty_curve_as_unavailable(wells):
    t = wells.curve_availability()
    assert t.index.tolist() == ["A", "B", "C"]
    assert t.loc["A", "GR"]
    assert not t.loc["A", "EMPTY"]  # exists but entirely null
    assert not t.loc["B", "RHOB"]
    assert t.loc["B", "NPHI"]
    assert t.dtypes.eq(bool).all()


def test_missing_curves_report(wells):
    assert wells.missing_curves(["GR", "RHOB"]) == {"B": ["RHOB"]}
    assert wells.missing_curves(["GR"]) == {}


def test_summary_table(wells):
    s = wells.summary()
    assert s.index.tolist() == ["A", "B", "C"]
    assert s.loc["A", "n_samples"] == 3
    assert s.loc["B", "n_samples"] == 4
    assert s.loc["A", "n_empty_curves"] == 1
    assert s.loc["C", "step"] == 10.0
    assert bool(s.loc["A", "is_regular"])


def test_apply_returns_new_collection_and_leaves_original(wells):
    out = wells.apply(lambda w: w.select_curves(["GR"]))
    assert all(w.curves == ["GR"] for w in out)
    assert wells["A"].curves == ["GR", "RHOB", "EMPTY"]


def test_apply_raise_vs_warn(wells):
    def needs_rhob(w):
        return w.select_curves(["RHOB"])

    with pytest.raises(CurveNotFoundError):
        wells.apply(needs_rhob)
    with pytest.warns(UserWarning, match="Skipping well 'B'"):
        out = wells.apply(needs_rhob, on_error="warn")
    assert out.names == ["A", "C"]


def test_map(wells):
    assert wells.map(lambda w: w.n_samples) == {"A": 3, "B": 4, "C": 2}


def test_select_and_rename_batch(wells):
    sel = wells.select_curves(["GR"])
    assert sel.names == wells.names
    with pytest.raises(CurveNotFoundError):
        wells.select_curves(["RHOB"])
    assert wells.select_curves(["RHOB"], missing="ignore")["B"].curves == []

    ren = wells.rename_curves({"RHOB": "DEN"}, missing="ignore")
    assert "DEN" in ren["A"].curves
    assert ren["B"].curves == wells["B"].curves
    with pytest.raises(CurveNotFoundError):
        wells.rename_curves({"RHOB": "DEN"})


def test_batch_resample_and_units(wells):
    r = wells.select_curves(["GR"]).resample(0.5)
    assert r["A"].n_samples == 5
    ft = wells.to_depth_unit("ft")
    assert all(w.depth_unit == "ft" for w in ft)
    assert all(w.depth_unit == "m" for w in wells)


def test_to_dataframe_multiindex_over_common_curves(wells):
    df = wells.to_dataframe()
    assert df.index.names == ["WELL", "DEPTH"]
    assert list(df.columns) == ["GR"]
    assert len(df) == 3 + 4 + 2
    assert df.loc[("B", 4.0), "GR"] == 7.0
    assert df.attrs["depth_unit"] == "m"
    assert isinstance(wells.to_dataframe(["GR"]), pd.DataFrame)
    with pytest.raises(CurveNotFoundError):  # well B lacks RHOB
        wells.to_dataframe(["GR", "RHOB"])


def test_to_dataframe_rejects_mixed_depth_units(wells):
    mixed = wells.add(wells["A"].to_depth_unit("ft").with_name("A_ft"))
    with pytest.raises(WellDataError, match="different depth units"):
        mixed.to_dataframe()

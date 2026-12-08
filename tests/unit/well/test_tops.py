"""Tests for formation tops, zones, zonal statistics, describe and clip_curve."""

import json

import numpy as np
import pytest

from geomatrix.exceptions import CurveNotFoundError, WellDataError
from geomatrix.well import (
    CurveInfo,
    FormationTop,
    Well,
    derive_zone_intervals,
    read_tops_csv,
    tops_from_dataframe,
    tops_to_dataframe,
    zonal_statistics,
)

nan = np.nan


def _layered_well() -> Well:
    depth = np.arange(1000.0, 1030.5, 1.0)  # 31 samples: 1000..1030
    gr = np.where(depth < 1010.0, 30.0, np.where(depth < 1020.0, 90.0, 50.0))
    gr[5] = nan  # one missing sample in Zone A
    rhob = np.where(depth < 1010.0, 2.2, np.where(depth < 1020.0, 2.55, 2.35))
    tops = [
        FormationTop("Zone_B", 1010.0, color="#7D8C75"),
        FormationTop("Zone_A", 1000.0, description="Upper sand", color="#F4D03F"),
        FormationTop("Zone_C", 1020.0, color="#5DADE2"),
    ]
    return Well(
        "LAYER-1",
        depth,
        {"GR": gr, "RHOB": rhob},
        curve_info={
            "GR": CurveInfo("GR", "GAPI"),
            "RHOB": CurveInfo("RHOB", "g/cc"),
        },
        depth_unit="m",
        tops=tops,
    )


# ----------------------------------------------------------- FormationTop & I/O


def test_formation_top_validation_and_serialization():
    pick = FormationTop("  Tarbert  ", 1845.5, description="Main reservoir")
    assert pick.name == "Tarbert"
    assert pick.depth == 1845.5
    assert not pick.is_interval
    assert pick.thickness is None

    zone = FormationTop("Pay", 1850.0, base=1875.0, color="#F4D03F")
    assert zone.is_interval
    assert zone.thickness == pytest.approx(25.0)
    rebuilt = FormationTop.from_dict(json.loads(json.dumps(zone.to_dict())))
    assert rebuilt == zone

    with pytest.raises(ValueError, match="non-empty"):
        FormationTop("   ", 100.0)
    with pytest.raises(ValueError, match="finite"):
        FormationTop("A", nan)
    with pytest.raises(ValueError, match="strictly greater"):
        FormationTop("A", 100.0, base=100.0)
    with pytest.raises(ValueError, match="strictly greater"):
        FormationTop("A", 100.0, base=90.0)


def test_tops_dataframe_and_csv_roundtrip(tmp_path):
    tops = [
        FormationTop("Shale", 1010.0, description="Cap rock"),
        FormationTop("Sand", 1000.0, base=1010.0, color="#F4D03F"),
    ]
    df = tops_to_dataframe(tops)
    assert list(df.columns) == ["name", "depth", "base", "description", "color"]
    parsed = tops_from_dataframe(df)
    assert [t.name for t in parsed] == ["Sand", "Shale"]  # sorted by depth
    assert parsed[0].base == 1010.0
    assert parsed[1].base is None

    csv_path = tmp_path / "tops.csv"
    df.to_csv(csv_path, index=False)
    from_csv = read_tops_csv(csv_path)
    assert from_csv == parsed

    with pytest.raises(KeyError, match="missing_col"):
        tops_from_dataframe(df, depth_col="missing_col")


def test_derive_zone_intervals_point_picks_and_explicit():
    picks = [
        FormationTop("B", 1010.0),
        FormationTop("A", 1000.0),
        FormationTop("Pay", 1002.0, base=1008.0),
    ]
    zones = derive_zone_intervals(picks, well_base=1030.0)
    by_name = {z.name: z for z in zones}
    assert (by_name["A"].top, by_name["A"].base, by_name["A"].explicit) == (
        1000.0,
        1010.0,
        False,
    )
    assert (by_name["B"].top, by_name["B"].base, by_name["B"].explicit) == (
        1010.0,
        1030.0,
        False,
    )
    assert (by_name["Pay"].top, by_name["Pay"].base, by_name["Pay"].explicit) == (
        1002.0,
        1008.0,
        True,
    )
    assert by_name["Pay"].thickness == pytest.approx(6.0)


# ----------------------------------------------------------- Well integration


def test_well_tops_are_sorted_immutable_and_checked():
    w = _layered_well()
    assert [t.name for t in w.tops] == ["Zone_A", "Zone_B", "Zone_C"]
    w2 = w.add_top("Marker", 1015.0)
    assert len(w.tops) == 3  # original untouched
    assert [t.name for t in w2.tops] == ["Zone_A", "Zone_B", "Marker", "Zone_C"]
    assert not w.equals(w2, check_metadata=True)
    assert w.equals(w2, check_metadata=False)

    w3 = w.with_tops([FormationTop("Only", 1005.0)])
    assert [t.name for t in w3.tops] == ["Only"]

    with pytest.raises(WellDataError, match="FormationTop"):
        Well("BAD", [1.0, 2.0], {"GR": [1.0, 2.0]}, tops=["not_a_top"])  # type: ignore[list-item]


def test_to_depth_unit_and_slice_depth_keep_tops_synchronized():
    w = _layered_well().add_top("Pay", 1002.0, base=1018.0)
    w_ft = w.to_depth_unit("ft")
    factor = 1.0 / 0.3048
    by_name = {t.name: t for t in w_ft.tops}
    assert by_name["Zone_A"].depth == pytest.approx(1000.0 * factor)
    assert by_name["Pay"].depth == pytest.approx(1002.0 * factor)
    assert by_name["Pay"].base == pytest.approx(1018.0 * factor)

    sliced = w.slice_depth(1005.0, 1015.0)
    s_map = {t.name: t for t in sliced.tops}
    assert "Zone_A" not in s_map  # pick above slice
    assert "Zone_C" not in s_map  # pick below slice
    assert s_map["Zone_B"].depth == 1010.0
    assert (s_map["Pay"].depth, s_map["Pay"].base) == (1005.0, 1015.0)  # clipped


def test_slice_zone():
    w = _layered_well()
    zb = w.slice_zone("Zone_B")
    assert zb.top == 1010.0
    assert zb.base == 1020.0
    with pytest.raises(KeyError, match="Unknown"):
        w.slice_zone("Unknown")


def test_zonal_statistics_does_not_double_count_boundaries():
    w = _layered_well()
    stats = w.zonal_statistics("GR")
    # Zone A: 1000..1009 (10 samples, 1 missing); B: 1010..1019 (10); C: 1020..1030 (11)
    assert int(stats["n_samples"].sum()) == w.n_samples
    by_zone = stats.set_index("zone")
    assert by_zone.loc["Zone_A", "n_samples"] == 10
    assert by_zone.loc["Zone_A", "count"] == 9
    assert by_zone.loc["Zone_A", "n_missing"] == 1
    assert by_zone.loc["Zone_A", "mean"] == pytest.approx(30.0)
    assert by_zone.loc["Zone_B", "mean"] == pytest.approx(90.0)
    assert by_zone.loc["Zone_C", "n_samples"] == 11
    assert by_zone.loc["Zone_C", "mean"] == pytest.approx(50.0)

    with pytest.raises(ValueError, match="No formation tops"):
        zonal_statistics(Well("X", [1.0, 2.0], {"GR": [1.0, 2.0]}))


def test_describe_and_clip_curve():
    w = _layered_well()
    desc = w.describe()
    assert list(desc.index) == ["GR", "RHOB"]
    assert desc.loc["GR", "count"] == 30
    assert desc.loc["GR", "n_missing"] == 1
    assert desc.loc["GR", "min"] == pytest.approx(30.0)
    assert desc.loc["GR", "max"] == pytest.approx(90.0)
    assert desc.loc["GR", "median"] == pytest.approx(50.0)

    sub = w.describe("GR", depth_range=(1010.0, 1019.0))
    assert sub.loc["GR", "mean"] == pytest.approx(90.0)

    clipped = w.clip_curve("GR", lower=40.0, upper=80.0, suffix="_CLIP")
    assert "GR_CLIP" in clipped
    arr = clipped.get_curve("GR_CLIP").to_numpy()
    assert np.isnan(arr[5])  # missing sample preserved
    fin = arr[np.isfinite(arr)]
    assert fin.min() == pytest.approx(40.0)
    assert fin.max() == pytest.approx(80.0)
    assert clipped.history[-1].operation == "clip_curve"
    assert w.get_curve("GR").min() == pytest.approx(30.0)  # original immutable

    with pytest.raises(ValueError, match="at least one"):
        w.clip_curve("GR")
    with pytest.raises(ValueError, match="must not exceed"):
        w.clip_curve("GR", lower=100.0, upper=50.0)
    with pytest.raises(CurveNotFoundError):
        w.describe("MISSING")

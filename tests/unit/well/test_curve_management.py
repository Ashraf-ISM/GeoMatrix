"""Tests for curve management: add, rename, select, drop, edit metadata."""

import numpy as np
import pytest

from geomatrix.exceptions import (
    CurveNotFoundError,
    DuplicateCurveError,
    WellDataError,
)
from geomatrix.well import Well


def _snapshot(w: Well):
    return (w.curves, w.depth.copy(), {n: w.get_curve(n).to_numpy() for n in w.curves})


def _unchanged(w: Well, snap) -> bool:
    curves, depth, data = snap
    return (
        w.curves == curves
        and np.array_equal(w.depth, depth)
        and all(
            np.array_equal(w.get_curve(n).to_numpy(), data[n], equal_nan=True)
            for n in curves
        )
    )


# ------------------------------------------------------------------ add_curve


def test_add_curve_returns_new_well_and_keeps_original(well):
    snap = _snapshot(well)
    new = well.add_curve(
        "NPHI", np.full(well.n_samples, 0.2), unit="V/V", description="Neutron"
    )
    assert new.curves == [*well.curves, "NPHI"]
    assert new.get_curve_info("NPHI").unit == "V/V"
    assert new.get_curve_info("NPHI").description == "Neutron"
    assert _unchanged(well, snap)


def test_add_curve_never_overwrites_silently(well):
    snap = _snapshot(well)
    with pytest.raises(DuplicateCurveError, match="overwrite=True"):
        well.add_curve("GR", np.zeros(well.n_samples))
    assert _unchanged(well, snap)


def test_add_curve_explicit_overwrite(well):
    new = well.add_curve("GR", np.zeros(well.n_samples), overwrite=True, unit="X")
    assert (new.get_curve("GR") == 0).all()
    assert new.get_curve_info("GR").unit == "X"
    assert new.curves == well.curves  # position unchanged
    assert not np.all(well.get_curve("GR").fillna(0) == 0)  # original intact


def test_add_curve_validates_length_and_name(well):
    with pytest.raises(WellDataError, match="samples"):
        well.add_curve("BAD", [1.0, 2.0])
    with pytest.raises(DuplicateCurveError, match="depth mnemonic"):
        well.add_curve("DEPT", np.zeros(well.n_samples))
    with pytest.raises(WellDataError, match="numeric"):
        well.add_curve("BAD", ["a"] * well.n_samples)


def test_add_curve_copies_values(well):
    values = np.zeros(well.n_samples)
    new = well.add_curve("Z", values)
    values[:] = 1.0
    assert (new.get_curve("Z") == 0).all()


# --------------------------------------------------------------------- rename


def test_rename_curves_updates_names_and_info(well):
    snap = _snapshot(well)
    new = well.rename_curves({"GR": "GAMMA"})
    assert new.curves == ["GAMMA", "RHOB", "LIN"]
    assert new.get_curve_info("GAMMA").mnemonic == "GAMMA"
    assert new.get_curve_info("GAMMA").unit == "GAPI"
    np.testing.assert_array_equal(
        new.get_curve("GAMMA").to_numpy(), well.get_curve("GR").to_numpy()
    )
    assert _unchanged(well, snap)


def test_rename_swap_is_allowed(well):
    new = well.rename_curves({"GR": "RHOB", "RHOB": "GR"})
    np.testing.assert_array_equal(
        new.get_curve("RHOB").to_numpy(), well.get_curve("GR").to_numpy()
    )
    assert new.get_curve_info("RHOB").unit == "GAPI"


def test_rename_collision_rejected_and_nothing_changes(well):
    with pytest.raises(DuplicateCurveError):
        well.rename_curves({"GR": "RHOB"})
    with pytest.raises(DuplicateCurveError):
        well.rename_curves({"GR": "DEPT"})
    assert well.curves == ["GR", "RHOB", "LIN"]


def test_rename_unknown_curve(well):
    with pytest.raises(CurveNotFoundError):
        well.rename_curves({"NOPE": "X"})


# ------------------------------------------------------------ select and drop


def test_select_curves_follows_requested_order(well):
    sel = well.select_curves(["LIN", "GR"])
    assert sel.curves == ["LIN", "GR"]
    assert sel.get_curve_info("GR").unit == "GAPI"
    assert well.curves == ["GR", "RHOB", "LIN"]


def test_select_ignores_repeats(well):
    assert well.select_curves(["GR", "GR"]).curves == ["GR"]


def test_select_missing_modes(well):
    with pytest.raises(CurveNotFoundError):
        well.select_curves(["GR", "NOPE"])
    assert well.select_curves(["GR", "NOPE"], missing="ignore").curves == ["GR"]
    with pytest.raises(ValueError, match="missing must be one of"):
        well.select_curves(["GR"], missing="skip")  # type: ignore[arg-type]


def test_drop_curves(well):
    snap = _snapshot(well)
    d = well.drop_curves(["GR"])
    assert d.curves == ["RHOB", "LIN"]
    assert "GR" not in d.curve_info
    assert _unchanged(well, snap)


def test_drop_missing_modes(well):
    with pytest.raises(CurveNotFoundError):
        well.drop_curves(["NOPE"])
    assert well.drop_curves(["NOPE"], missing="ignore").curves == well.curves
    with pytest.raises(ValueError, match="missing must be one of"):
        well.drop_curves(["GR"], missing="skip")  # type: ignore[arg-type]


def test_drop_all_curves_leaves_depth(well):
    d = well.drop_curves(well.curves)
    assert d.curves == []
    assert d.n_samples == well.n_samples


# ------------------------------------------------------------- update info


def test_update_curve_info_partial_and_relabel_only(well):
    new = well.update_curve_info("GR", unit="API", description="GR (edited)")
    assert new.get_curve_info("GR").unit == "API"
    assert new.get_curve_info("GR").description == "GR (edited)"
    # only the label changes: numbers are untouched
    np.testing.assert_array_equal(
        new.get_curve("GR").to_numpy(), well.get_curve("GR").to_numpy()
    )
    assert well.get_curve_info("GR").unit == "GAPI"
    only_desc = well.update_curve_info("GR", description="x")
    assert only_desc.get_curve_info("GR").unit == "GAPI"


def test_update_curve_info_unknown_curve(well):
    with pytest.raises(CurveNotFoundError):
        well.update_curve_info("NOPE", unit="x")


def test_update_curve_info_api_code(well):
    new = well.update_curve_info("GR", api_code="07 310 01 00")
    assert new.get_curve_info("GR").api_code == "07 310 01 00"

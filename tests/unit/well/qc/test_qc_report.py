"""Tests for the well QC report and its reference tables."""

import json

import numpy as np
import pandas as pd
import pytest

from geomatrix.well import CurveInfo, Well, WellCollection, WellQCReport
from geomatrix.well.qc import (
    COMMON_PHYSICAL_RANGES,
    QCIssue,
    canonical_unit,
    curve_family,
    qc_report,
)

nan = np.nan


def _messy() -> Well:
    """A well with a precisely known set of defects."""
    n = 200
    depth = 1000.0 + 0.5 * np.arange(n)
    k = np.arange(n)
    gr = 60.0 + 10.0 * np.sin(k / 10.0)
    gr[40:80] = nan  # 40 missing
    gr[100] = np.inf  # 1 infinite
    gr[120] = -999.25  # leaked null value (finite, never converted)
    gr[130] = -20.0  # impossible negative gamma ray
    rhob = 2.4 + 0.02 * np.sin(k / 7.0)
    rt = 10.0 + np.sin(k / 9.0)
    rt[150] = -5.0  # negative resistivity
    nphi = 20.0 + np.sin(k / 6.0)  # percent, not V/V
    xyz = np.full(n, nan)
    return Well(
        "MESSY",
        depth,
        {"GR": gr, "RHOB": rhob, "RT": rt, "NPHI": nphi, "XYZ": xyz},
        curve_info={
            "GR": CurveInfo("GR", "GAPI"),
            "RHOB": CurveInfo("RHOB", "g/cm3"),
            "RT": CurveInfo("RT", "OHM-M"),
            "NPHI": CurveInfo("NPHI", "%"),
            "XYZ": CurveInfo("XYZ", ""),
        },
        depth_unit="m",
    )


def _codes(report, curve=None):
    return {i.code for i in report.issues if curve is None or i.curve == curve}


# -------------------------------------------------------------- exact counts


def test_messy_well_counts_are_exact():
    rep = qc_report(_messy())
    c = rep.curves
    gr = c.loc["GR"]
    assert gr["n_valid"] == 200 - 41
    assert gr["n_nan"] == 40
    assert gr["n_inf"] == 1
    assert gr["n_missing"] == 41
    assert gr["pct_missing"] == pytest.approx(20.5)
    assert gr["n_null_value"] == 1
    assert gr["n_out_of_range"] == 2  # -999.25 and -20 are < 0
    assert gr["n_outliers"] == 2
    assert gr["pct_outliers"] == pytest.approx(100 * 2 / 159)
    assert gr["first_valid_depth"] == 1000.0
    assert gr["last_valid_depth"] == 1000.0 + 0.5 * 199
    assert (gr["range_lower"], gr["range_upper"]) == (0.0, 500.0)
    assert c.loc["RHOB", "n_out_of_range"] == 0
    assert c.loc["RT", "n_out_of_range"] == 1
    assert np.isnan(c.loc["RT", "range_upper"])  # unbounded above
    assert c.loc["XYZ", "n_valid"] == 0
    assert np.isnan(c.loc["XYZ", "first_valid_depth"])


def test_units_table_and_unit_awareness_of_the_range_check():
    rep = qc_report(_messy())
    u = rep.units
    assert u.loc["RHOB", "canonical_unit"] == "G/CC"  # g/cm3 spelling recognised
    assert u.loc["RHOB", "status"] == "ok"
    assert u.loc["RT", "status"] == "ok"
    assert u.loc["NPHI", "status"] == "unexpected_unit"
    assert u.loc["XYZ", "status"] == "missing_unit"
    assert u.loc["GR", "family"] == "GR"
    # NPHI is in percent: the V/V range was NOT applied, so 20 is not "out of range"
    assert rep.curves.loc["NPHI", "n_out_of_range"] == 0
    assert np.isnan(rep.curves.loc["NPHI", "range_lower"])


def test_issues_match_the_defects():
    rep = qc_report(_messy())
    assert {
        "infinite_values",
        "null_value_leaked",
        "out_of_range",
        "outliers_flagged",
    } <= _codes(rep, "GR")
    assert "out_of_range" in _codes(rep, "RT")
    assert "unexpected_unit" in _codes(rep, "NPHI")
    assert {"empty_curve", "missing_unit"} <= _codes(rep, "XYZ")
    assert "high_missing" not in _codes(rep, "GR")  # 20.5 % < 25 %
    severity = {(i.code, i.curve): i.severity for i in rep.issues}
    assert severity[("infinite_values", "GR")] == "error"
    assert severity[("null_value_leaked", "GR")] == "error"
    assert severity[("missing_unit", "XYZ")] == "info"
    assert not rep.passed
    assert len(rep.errors) == 2
    assert rep.warnings


def test_missing_warn_threshold_is_configurable():
    rep = qc_report(_messy(), missing_warn_pct=20.0)
    assert "high_missing" in _codes(rep, "GR")
    rep2 = qc_report(_messy(), outlier_warn_pct=5.0)
    assert "outliers_flagged" not in _codes(rep2, "GR")


def test_missing_report_is_embedded():
    rep = qc_report(_messy())
    assert (
        rep.missing.curves.loc["GR", "n_intervals"] == 2
    )  # 40-block and the inf sample
    assert rep.missing.curves.loc["GR", "longest_interval_samples"] == 40


# ------------------------------------------------------------------ clean well


def test_clean_well_passes_without_findings(well):
    rep = qc_report(well)
    assert rep.passed
    assert rep.errors == []
    assert rep.warnings == []
    assert rep.curves.loc["GR", "n_missing"] == 3
    assert rep.units.loc["LIN", "status"] == "unchecked"
    assert rep.depth["is_strictly_increasing"]
    assert rep.sampling["is_regular"]
    assert rep.duplicates["n_duplicate_depths"] == 0
    assert rep.depth["thickness"] == 50.0


def test_report_does_not_modify_the_well(well):
    before = well.copy()
    qc_report(well)
    assert well.equals(before)
    assert well.history == ()


# ----------------------------------------------------------- depth and sampling


def test_depth_and_sampling_findings():
    w = Well(
        "D",
        [1000.0, 1000.5, 1000.5, 1001.0, 1005.0, 1005.5, 1004.0],
        {"GR": [50.0, 51.0, 52.0, 53.0, 54.0, 55.0, 56.0]},
        curve_info={"GR": CurveInfo("GR", "GAPI")},
    )
    rep = qc_report(w)
    assert {
        "unsorted_depth",
        "duplicate_depths",
        "depth_gaps",
        "irregular_sampling",
    } <= _codes(rep)
    assert rep.duplicates["n_duplicate_samples"] == 1
    assert rep.duplicates["depth_values"] == [1000.5]
    assert not rep.depth["is_sorted"]
    gap = rep.sampling["gaps"][0]
    assert (gap["top"], gap["base"], gap["thickness"]) == (1001.0, 1004.0, 3.0)
    assert rep.passed  # warnings only


def test_empty_well_is_an_error_and_unrecognised_depth_unit_is_flagged():
    rep = qc_report(Well("E", [], {"GR": []}))
    assert "no_data" in _codes(rep)
    assert not rep.passed
    odd = qc_report(Well("O", [1.0, 2.0], {"A": [1.0, 2.0]}, depth_unit="fathoms"))
    assert "unrecognised_depth_unit" in _codes(odd)


def test_well_without_curves_is_reported_cleanly():
    rep = qc_report(Well("N", [1.0, 2.0, 3.0], {}))
    assert rep.curves.empty
    assert rep.passed
    json.loads(rep.to_json())


# ------------------------------------------------------ availability and ranges


def test_expected_curves():
    rep = qc_report(_messy(), expected_curves=["GR", "NPHI_CORR", "XYZ"])
    av = rep.availability
    assert av["missing"] == ["NPHI_CORR"]
    assert av["present"] == ["GR", "XYZ"]
    assert av["empty"] == ["XYZ"]
    assert "missing_expected_curve" in _codes(rep, "NPHI_CORR")
    assert (
        sum(i.code == "empty_curve" and i.curve == "XYZ" for i in rep.issues) == 1
    )  # no dupes


def test_user_ranges_override_regardless_of_unit_and_none_disables():
    w = _messy()
    custom = qc_report(w, physical_ranges={"GR": (0.0, 65.0), "NPHI": (0.0, 1.0)})
    assert custom.curves.loc["GR", "range_upper"] == 65.0
    assert custom.curves.loc["GR", "n_out_of_range"] > 2
    assert custom.curves.loc["NPHI", "n_out_of_range"] == 200  # unit-agnostic
    off = qc_report(w, physical_ranges=None)
    assert (off.curves["n_out_of_range"] == 0).all()
    assert "out_of_range" not in _codes(off)
    assert "null_value_leaked" in _codes(off)  # not range based, still reported


def test_outlier_method_and_params_are_used_and_recorded():
    rep = qc_report(
        _messy(), outlier_method="range", outlier_params={"lower": 0.0, "upper": 500.0}
    )
    assert rep.curves.loc["GR", "n_outliers"] == 2
    assert rep.outliers["method"] == "range"
    assert rep.outliers["params"] == {"lower": 0.0, "upper": 500.0}
    assert rep.outliers["counts"]["GR"] == 2
    with pytest.raises(TypeError):
        qc_report(_messy(), outlier_method="iqr", outlier_params={"threshold": 3})


# --------------------------------------------------------------- machine output


def test_to_json_is_strictly_valid_and_complete(tmp_path):
    rep = qc_report(_messy())
    path = tmp_path / "qc.json"
    text = rep.to_json(path)

    def _reject(token):  # json.loads calls this for NaN / Infinity / -Infinity tokens
        raise AssertionError(f"invalid JSON constant {token!r} in output")

    json.loads(text, parse_constant=_reject)
    data = json.loads(path.read_text(encoding="utf-8"))
    assert data == json.loads(text)
    assert data["well"]["name"] == "MESSY"
    assert data["passed"] is False
    assert data["n_errors"] == 2
    for key in (
        "depth", "sampling", "duplicates", "curves", "missing", "availability",
        "units", "outliers", "issues", "settings",
    ):  # fmt: skip
        assert key in data
    gr = next(r for r in data["curves"] if r["curve"] == "GR")
    assert gr["n_inf"] == 1
    xyz = next(r for r in data["curves"] if r["curve"] == "XYZ")
    assert xyz["first_valid_depth"] is None  # NaN -> null
    assert {"severity", "code", "message", "curve"} <= set(data["issues"][0])
    assert data["settings"]["physical_ranges"] == "common"
    compact = rep.to_json(indent=None)
    assert "\n" not in compact


def test_to_dict_roundtrips_through_json():
    d = qc_report(_messy()).to_dict()
    assert json.loads(json.dumps(d, allow_nan=False)) == d


def test_text_report():
    text = str(qc_report(_messy()))
    assert "FAILED" in text
    assert "MESSY" in text
    assert "infinite_values" in text
    assert "PASSED" in str(qc_report(Well("C", [1.0, 2.0], {"A": [1.0, 2.0]})))


def test_issue_to_dict_and_report_type():
    rep = qc_report(_messy())
    assert isinstance(rep, WellQCReport)
    assert all(isinstance(i, QCIssue) for i in rep.issues)
    assert rep.issues[0].to_dict()["severity"] in {"error", "warning", "info"}


def test_well_method_delegates(well):
    assert well.qc_report().passed == qc_report(well).passed
    assert well.qc_report(expected_curves=["GR", "NPHI"]).availability["missing"] == [
        "NPHI"
    ]


# ------------------------------------------------------------------ collection


def test_collection_reports_summary_and_unit_conflicts():
    a = Well(
        "A",
        [1.0, 2.0, 3.0],
        {"GR": [50.0, 55.0, 60.0], "RHOB": [2.3, 2.4, 2.5]},
        curve_info={"GR": CurveInfo("GR", "GAPI"), "RHOB": CurveInfo("RHOB", "G/CC")},
    )
    b = Well(
        "B",
        [1.0, 2.0, 3.0],
        {
            "GR": [50.0, nan, 60.0],
            "RHOB": [2300.0, 2400.0, 2500.0],
            "NPHI": [0.1, 0.2, 0.3],
        },
        curve_info={
            "GR": CurveInfo("GR", "API"),  # same unit, different spelling
            "RHOB": CurveInfo("RHOB", "K/M3"),  # a genuine conflict
            "NPHI": CurveInfo("NPHI", ""),
        },
    )
    c = Well(
        "C",
        [1.0, 2.0],
        {"NPHI": [0.1, 0.2]},
        curve_info={"NPHI": CurveInfo("NPHI", "V/V")},
    )
    wells = WellCollection([a, b, c])

    reports = wells.qc_reports()
    assert set(reports) == {"A", "B", "C"}
    assert all(isinstance(r, WellQCReport) for r in reports.values())

    summary = wells.qc_summary()
    assert list(summary.index) == ["A", "B", "C"]
    assert summary.loc["B", "max_pct_missing"] == pytest.approx(100 / 3)
    assert summary.loc["A", "passed"]
    assert isinstance(summary, pd.DataFrame)

    conflicts = wells.unit_conflicts()
    assert set(conflicts["curve"]) == {"RHOB", "NPHI"}  # GR: GAPI vs API agree
    nphi = conflicts[conflicts["curve"] == "NPHI"].set_index("well")
    assert nphi.loc["B", "unit"] == ""
    assert nphi.loc["C", "unit"] == "V/V"
    assert wells.select_curves(["GR"], missing="ignore").unit_conflicts().empty


# ----------------------------------------------------------------- ranges module


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("g/cm3", "G/CC"), ("G/C3", "G/CC"), ("GM/CC", "G/CC"),
        (" gAPI ", "GAPI"), ("API", "GAPI"),
        ("v/v", "V/V"), ("m3/m3", "V/V"), ("frac", "V/V"),
        ("us/ft", "US/F"), ("USEC/FT", "US/F"),
        ("inches", "IN"), ("ohm-m", "OHMM"), ("OHM.M", "OHMM"),
        ("", ""), (None, ""), ("weird unit", "WEIRDUNIT"),
    ],
)  # fmt: skip
def test_canonical_unit(raw, expected):
    assert canonical_unit(raw) == expected


@pytest.mark.parametrize(
    ("mnemonic", "family"),
    [("GR", "GR"), ("gr", "GR"), ("GR:1", "GR"), ("RHOZ", "RHOB"), ("tnph", "NPHI"),
     ("ILD", "RT"), ("DTCO", "DT"), ("CAL", "CALI"), ("XYZ", None), ("", None)],
)  # fmt: skip
def test_curve_family(mnemonic, family):
    assert curve_family(mnemonic) == family


def test_common_ranges_are_well_formed():
    for fam, pr in COMMON_PHYSICAL_RANGES.items():
        assert pr.unit == canonical_unit(pr.unit), fam
        if pr.lower is not None and pr.upper is not None:
            assert pr.lower < pr.upper, fam

"""Integration tests for the Phase 2 preprocessing/QC workflow (needs ``lasio``)."""

import io
import json

import numpy as np
import pytest

pytest.importorskip("lasio")

from geomatrix.io.well import read_las, write_las
from geomatrix.well import Normalizer, WellCollection

from fixtures.synthetic import make_las_text

pytestmark = pytest.mark.integration

nan = float("nan")


def _messy_las_text() -> str:
    n = 120
    depth = [1000.0 + 0.5 * i for i in range(n)]
    gr = [60.0 + 10.0 * np.sin(i / 8.0) for i in range(n)]
    for i in range(30, 36):
        gr[i] = nan  # a 3 m logging gap
    gr[70] = 900.0  # spike
    rhob = [2.4 + 0.03 * np.cos(i / 6.0) for i in range(n)]
    rhob[90] = nan
    return make_las_text(
        depth,
        {"GR": gr, "RHOB": rhob},
        units={"GR": "GAPI", "RHOB": "G/CC"},
        descriptions={"GR": "Gamma ray", "RHOB": "Bulk density"},
        well="MESSY-1",
    )


def test_read_qc_clean_and_export_roundtrip(tmp_path):
    src = tmp_path / "messy.las"
    text = _messy_las_text()
    src.write_text(text)

    well = read_las(src)
    before = well.qc_report()
    assert not before.errors  # nothing invalid, but the spike is out of range
    assert "out_of_range" in {i.code for i in before.warnings}
    # 1 flagged of 114 valid samples is 0.88 %: below the default 1 % warning level
    assert "outliers_flagged" not in {i.code for i in before.warnings}
    stricter = well.qc_report(outlier_warn_pct=0.5)
    assert "outliers_flagged" in {i.code for i in stricter.warnings}
    assert before.missing.curves.loc["GR", "n_intervals"] == 1

    flags = well.detect_outliers("modified_zscore", "GR")
    assert flags.flagged_depths("GR").tolist() == [1035.0]
    clean = (
        well.mask_outliers(flags).fill_missing(max_gap=3.5).smooth("savgol", window=7)
    )
    gr = clean.get_curve("GR")
    assert gr.iloc[:30].notna().all()
    assert gr.notna().sum() == 120  # both gaps (3 m logging gap, masked spike) bridged
    assert abs(gr.iloc[70] - 60.0) < 15.0  # spike replaced by an interpolation

    after = clean.qc_report()
    assert after.curves.loc["GR", "n_outliers"] == 0
    assert after.curves.loc["GR", "pct_missing"] == 0.0

    # provenance is explicit and serialisable
    assert [s.operation for s in clean.history] == [
        "mask_outliers",
        "fill_missing",
        "smooth_curves",
    ]
    json.dumps([s.to_dict() for s in clean.history], allow_nan=False)

    # export and re-read: processed values survive, source file is untouched
    out = tmp_path / "clean.las"
    write_las(clean, out)
    back = read_las(out)
    np.testing.assert_allclose(back.get_curve("GR"), clean.get_curve("GR"), rtol=1e-9)
    assert src.read_text() == text
    assert well.get_curve("GR").iloc[70] == 900.0


def test_train_test_normalisation_without_leakage_across_wells(tmp_path):
    train = tmp_path / "train.las"
    test = tmp_path / "test.las"
    train.write_text(
        make_las_text([1.0, 2.0, 3.0], {"GR": [10.0, 20.0, 30.0]}, well="TRAIN")
    )
    test.write_text(
        make_las_text([1.0, 2.0, 3.0], {"GR": [110.0, 120.0, 130.0]}, well="TEST")
    )
    wells = WellCollection.from_files([train, test])

    norm = Normalizer("minmax").fit(wells["TRAIN"])  # fitted on training data only
    out_train = norm.transform(wells["TRAIN"]).get_curve("GR")
    out_test = norm.transform(wells["TEST"]).get_curve("GR")
    np.testing.assert_allclose(out_train, [0.0, 0.5, 1.0])
    np.testing.assert_allclose(out_test, [5.0, 5.5, 6.0])  # not squeezed into [0, 1]

    restored = Normalizer.from_dict(json.loads(json.dumps(norm.to_dict())))
    np.testing.assert_allclose(
        restored.transform(wells["TEST"]).get_curve("GR"), out_test
    )


def test_multi_well_qc_align_and_stack(tmp_path):
    a = make_las_text(
        [1000.0 + 0.5 * i for i in range(60)],
        {"GR": [50.0 + i for i in range(60)]},
        well="A",
        units={"GR": "GAPI"},
    )
    b = make_las_text(
        [1010.0 + 0.4 * i for i in range(80)],
        {"GR": [40.0 + i for i in range(80)]},
        well="B",
        units={"GR": "API"},
    )
    (tmp_path / "a.las").write_text(a)
    (tmp_path / "b.las").write_text(b)
    wells = WellCollection.from_directory(tmp_path)

    summary = wells.qc_summary()
    assert summary["passed"].all()
    assert wells.unit_conflicts().empty  # GAPI and API are the same unit

    aligned = wells.align(1.0)
    np.testing.assert_array_equal(aligned["A"].depth, aligned["B"].depth)
    stacked = aligned.to_dataframe()
    assert stacked.index.names == ["WELL", "DEPTH"]
    assert stacked["GR"].notna().all()


def test_whole_pipeline_leaves_the_input_well_unchanged():
    well = read_las(io.StringIO(_messy_las_text()))
    snapshot = well.copy()
    flags = well.detect_outliers("rolling", window=9)
    (
        well.mask_outliers(flags)
        .fill_missing(max_gap=3.0)
        .smooth("median", window=5)
        .resample(0.25)
    )
    well.qc_report()
    assert well.equals(snapshot)
    assert well.history == ()

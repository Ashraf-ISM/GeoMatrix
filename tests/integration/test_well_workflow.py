"""Integration tests for the Phase 1 well-log workflow (requires ``lasio``)."""

import io
import os
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("lasio")

from geomatrix.io import read_well, write_well
from geomatrix.io.well import read_las, validate_las, write_las
from geomatrix.well import WellCollection

from fixtures.synthetic import make_las_text, synthetic_well

pytestmark = pytest.mark.integration


def test_full_single_well_workflow(tmp_path):
    """Read a messy file, clean the depth axis, edit, resample, export, re-read."""
    depth = [1000.0, 1000.5, 1000.5, 1001.0, 1002.0, 1001.5]  # dup + unsorted
    text = make_las_text(
        depth,
        {
            "GR": [50.0, 52.0, 54.0, float("nan"), 62.0, 58.0],
            "RHOB": [2.3, 2.31, 2.33, 2.35, 2.40, 2.38],
        },
        units={"GR": "GAPI", "RHOB": "G/CC"},
        well="MESSY-1",
        step=0.0,
    )
    src = tmp_path / "messy.las"
    src.write_text(text)

    assert validate_las(src).is_valid
    well = read_las(src)
    assert well.has_duplicate_depths
    assert not well.is_sorted

    clean = well.sort_by_depth().resolve_duplicate_depths("mean")
    assert clean.is_sorted
    assert not clean.has_duplicate_depths
    assert clean.get_curve("GR").iloc[1] == pytest.approx(53.0)  # mean of 52 and 54

    edited = clean.rename_curves({"GR": "GAMMA"}).add_curve(
        "RATIO", clean.get_curve("GR") / clean.get_curve("RHOB"), unit=""
    )
    resampled = edited.resample(0.25)
    assert resampled.depth_unit == "M"
    assert resampled.n_samples == 9

    out = tmp_path / "final.las"
    write_las(resampled, out)
    back = read_las(out)
    assert back.curves == resampled.curves
    np.testing.assert_allclose(back.depth, resampled.depth)
    assert back.get_curve_info("GAMMA").unit == "GAPI"

    # the original file and object were never modified
    assert src.read_text() == text
    assert well.depth.tolist() == depth


def test_format_agnostic_api_roundtrip(tmp_path):
    w = synthetic_well()
    p = tmp_path / "x.las"
    write_well(w, p)
    back = read_well(p)
    assert back.equals(w, rtol=1e-9, check_metadata=False)


def test_multi_well_workflow(tmp_path):
    for i in range(3):
        w = synthetic_well(name=f"W{i + 1}", top=1000.0 + 10 * i)
        if i == 1:
            w = w.drop_curves(["RHOB"])
        write_las(w, tmp_path / f"w{i + 1}.las")

    wells = WellCollection.from_directory(tmp_path)
    assert wells.names == ["W1", "W2", "W3"]
    assert set(wells.common_curves()) == {"GR", "LIN"}
    assert wells.missing_curves(["RHOB"]) == {"W2": ["RHOB"]}

    harmonised = wells.select_curves(["GR", "LIN"]).resample(1.0)
    df = harmonised.to_dataframe()
    assert df.index.names == ["WELL", "DEPTH"]
    assert set(df.index.get_level_values("WELL")) == {"W1", "W2", "W3"}
    # LIN = 2 d + 1 must be reproduced exactly after write -> read -> resample
    d = df.index.get_level_values("DEPTH").to_numpy()
    np.testing.assert_allclose(df["LIN"].to_numpy(), 2.0 * d + 1.0, rtol=1e-9)


def test_unit_conversion_and_alignment_between_wells():
    a = synthetic_well(name="A")
    b = synthetic_well(name="B", n=51, step=1.0).to_depth_unit("ft")
    aligned = a.align_to(b)
    assert aligned.depth_unit == "ft"
    np.testing.assert_allclose(aligned.depth, b.depth)
    # LIN is a function of depth in METRES (2 d + 1): check at the first sample
    assert aligned.get_curve("LIN").iloc[0] == pytest.approx(2.0 * 1000.0 + 1.0)


def test_inputs_survive_whole_pipeline_unmodified():
    w = synthetic_well()
    snapshot = w.copy()
    (
        w.sort_by_depth()
        .resolve_duplicate_depths()
        .resample(0.3)
        .rename_curves({"GR": "G"})
        .to_depth_unit("ft")
        .to_dataframe()
    )
    buf = io.StringIO()
    write_las(w, buf)
    assert w.equals(snapshot)


PUBLIC_DIR = os.environ.get("GEOMATRIX_PUBLIC_LAS_DIR")


@pytest.mark.skipif(
    not PUBLIC_DIR or not Path(PUBLIC_DIR or "").is_dir(),
    reason="set GEOMATRIX_PUBLIC_LAS_DIR to a directory of public LAS files",
)
def test_public_datasets_roundtrip():
    """Optional: robustness on real public files; never required to exist."""
    files = sorted(Path(PUBLIC_DIR or ".").glob("*.las"))
    assert files
    for f in files:
        report = validate_las(f)
        assert report.is_valid, f"{f.name}: {report}"
        well = read_las(f)
        assert not any(
            (well.get_curve(c) == well.null_value).any() for c in well.curves
        )
        buf = io.StringIO()
        write_las(well, buf)
        back = read_las(io.StringIO(buf.getvalue()))
        assert back.curves == well.curves
        for c in well.curves:
            np.testing.assert_allclose(
                back.get_curve(c).to_numpy(),
                well.get_curve(c).to_numpy(),
                rtol=1e-9,
                equal_nan=True,
            )

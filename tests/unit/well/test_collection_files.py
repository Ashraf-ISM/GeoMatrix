"""Tests for multi-well file loading (requires ``lasio``)."""

import pytest

pytest.importorskip("lasio")

from geomatrix.exceptions import LASError, WellDataError
from geomatrix.well import WellCollection

from fixtures.synthetic import make_las_text


def _write(tmp_path, fname, well, curves, depth=(1.0, 2.0, 3.0), **kw):
    p = tmp_path / fname
    p.write_text(make_las_text(list(depth), curves, well=well, **kw))
    return p


@pytest.fixture
def three_files(tmp_path):
    return [
        _write(
            tmp_path,
            "well_01.las",
            "W1",
            {"GR": [1.0, 2.0, 3.0], "RHOB": [2.3, 2.4, 2.5]},
        ),
        _write(tmp_path, "well_02.las", "W2", {"GR": [4.0, 5.0, 6.0]}),
        _write(
            tmp_path,
            "well_03.las",
            "W3",
            {"GR": [7.0, 8.0, 9.0], "NPHI": [0.1, 0.2, 0.3]},
        ),
    ]


def test_from_files_builds_collection_in_order(three_files):
    wells = WellCollection.from_files(three_files)
    assert wells.names == ["W1", "W2", "W3"]
    assert wells.common_curves() == ["GR"]
    assert wells.all_curves() == ["GR", "RHOB", "NPHI"]
    assert wells["W2"].source == str(three_files[1])
    assert wells.missing_curves(["GR", "RHOB"]) == {"W2": ["RHOB"], "W3": ["RHOB"]}


def test_from_files_accepts_strings(three_files):
    wells = WellCollection.from_files([str(p) for p in three_files])
    assert len(wells) == 3


def test_from_files_forwards_read_options(tmp_path):
    p = _write(tmp_path, "a.las", "W", {"GR": [1.0, float("nan"), 3.0]})
    w = WellCollection.from_files([p], null_policy="none")["W"]
    assert w.get_curve("GR").iloc[1] == -999.25


def test_name_from_file_resolves_identical_headers(tmp_path):
    a = _write(tmp_path, "first.las", "SAME", {"GR": [1.0, 2.0, 3.0]})
    b = _write(tmp_path, "second.las", "SAME", {"GR": [4.0, 5.0, 6.0]})
    with pytest.raises(WellDataError, match="Duplicate well names"):
        WellCollection.from_files([a, b])
    wells = WellCollection.from_files([a, b], name_from="file")
    assert wells.names == ["first", "second"]


def test_unreadable_file_raises_by_default(tmp_path, three_files):
    bad = tmp_path / "bad.las"
    bad.write_text("garbage")
    with pytest.raises(LASError):
        WellCollection.from_files([*three_files, bad])
    with pytest.raises(FileNotFoundError):
        WellCollection.from_files([tmp_path / "missing.las"])


def test_unreadable_file_can_be_skipped_with_warning(tmp_path, three_files):
    bad = tmp_path / "bad.las"
    bad.write_text("garbage")
    with pytest.warns(UserWarning, match="Skipping .*bad.las"):
        wells = WellCollection.from_files([bad, *three_files], on_error="warn")
    assert wells.names == ["W1", "W2", "W3"]


def test_invalid_options(three_files):
    with pytest.raises(ValueError, match="name_from"):
        WellCollection.from_files(three_files, name_from="x")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="on_error"):
        WellCollection.from_files(three_files, on_error="x")  # type: ignore[arg-type]


def test_from_directory_sorted_case_insensitive_and_recursive(tmp_path):
    _write(tmp_path, "b.las", "B", {"GR": [1.0, 2.0, 3.0]})
    _write(tmp_path, "a.LAS", "A", {"GR": [1.0, 2.0, 3.0]})
    (tmp_path / "notes.txt").write_text("not a log")
    sub = tmp_path / "sub"
    sub.mkdir()
    _write(sub, "c.las", "C", {"GR": [1.0, 2.0, 3.0]})

    flat = WellCollection.from_directory(tmp_path)
    assert flat.names == ["A", "B"]
    deep = WellCollection.from_directory(tmp_path, recursive=True)
    assert sorted(deep.names) == ["A", "B", "C"]
    assert WellCollection.from_directory(tmp_path, pattern="b.*").names == ["B"]


def test_from_directory_errors(tmp_path):
    with pytest.raises(NotADirectoryError):
        WellCollection.from_directory(tmp_path / "nope")
    assert len(WellCollection.from_directory(tmp_path)) == 0


def test_batch_pipeline_on_loaded_wells(three_files):
    wells = WellCollection.from_files(three_files)
    out = wells.select_curves(["GR"]).resample(0.5)
    assert all(w.n_samples == 5 for w in out)
    df = out.to_dataframe()
    assert df.index.names == ["WELL", "DEPTH"]
    assert len(df) == 15

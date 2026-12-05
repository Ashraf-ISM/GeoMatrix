"""Tests for cross-well depth alignment and the depth lattice."""

import numpy as np
import pytest

from geomatrix.exceptions import InvalidDepthError
from geomatrix.well import Well, WellCollection
from geomatrix.well.depth import lattice_grid
from geomatrix.well.preprocessing import align_wells, common_depth_grid

# --------------------------------------------------------------------- lattice


def test_lattice_grid_known_values():
    np.testing.assert_allclose(lattice_grid(1000.2, 1001.1, 0.5), [1000.5, 1001.0])
    np.testing.assert_allclose(lattice_grid(0.0, 1.0, 0.25), [0, 0.25, 0.5, 0.75, 1.0])
    assert lattice_grid(0.1, 0.2, 0.5).size == 0


def test_lattice_with_origin():
    np.testing.assert_allclose(lattice_grid(0.0, 3.0, 1.0, origin=0.5), [0.5, 1.5, 2.5])


def test_overlapping_lattices_are_bit_identical():
    a = lattice_grid(1000.0, 1200.0, 0.1524)
    b = lattice_grid(1100.0, 1300.0, 0.1524)
    common = np.intersect1d(a, b)
    in_a = a[(a >= b[0]) & (a <= a[-1])]
    np.testing.assert_array_equal(common, in_a)  # exact, no tolerance


@pytest.mark.parametrize(
    ("lo", "hi", "step"),
    [(0, 1, 0), (0, 1, -1), (1, 0, 1), (np.nan, 1, 1), (0, np.inf, 1)],
)
def test_lattice_invalid_arguments(lo, hi, step):
    with pytest.raises(ValueError, match=r"finite|positive|smaller"):
        lattice_grid(lo, hi, step)


# ------------------------------------------------------------------ common grid


def _wells():
    a = Well(
        "A",
        1000.0 + 0.5 * np.arange(101),
        {"LIN": 2 * (1000.0 + 0.5 * np.arange(101)) + 1},
    )
    b = Well(
        "B",
        1020.0 + 0.4 * np.arange(120),
        {"LIN": 2 * (1020.0 + 0.4 * np.arange(120)) + 1},
    )
    return a, b


def test_intersection_grid_is_inside_every_well():
    a, b = _wells()
    g = common_depth_grid([a, b], 1.0)
    assert g[0] == 1020.0
    assert g[-1] == 1050.0
    assert g.size == 31


def test_union_grid_spans_all_wells():
    a, b = _wells()
    g = common_depth_grid([a, b], 1.0, overlap="union")
    assert g[0] == 1000.0
    assert g[-1] == 1067.0


def test_grid_is_anchored_to_origin():
    a, _ = _wells()
    g = common_depth_grid([a], 3.0, origin=0.5)
    assert g[0] == 1002.5  # first lattice point 0.5 + 3k that is >= 1000
    np.testing.assert_allclose((g - 0.5) % 3.0, 0.0, atol=1e-9)
    np.testing.assert_allclose(np.diff(g), 3.0)


def test_grid_converts_units():
    a, b = _wells()
    bft = b.to_depth_unit("ft")
    g_m = common_depth_grid([a, bft], 1.0, depth_unit="m")
    assert g_m[0] == 1020.0
    g_ft = common_depth_grid([a, bft], 1.0, depth_unit="ft")
    assert g_ft[0] == np.ceil(1020.0 / 0.3048)


def test_no_overlap_and_no_grid_point_errors():
    a, _ = _wells()
    far = Well("F", [5000.0, 5001.0], {"X": [1.0, 2.0]})
    with pytest.raises(InvalidDepthError, match="no depth interval in common"):
        common_depth_grid([a, far], 1.0)
    assert common_depth_grid([a, far], 1.0, overlap="union").size > 0
    tiny = Well("T", [1000.1, 1000.4], {"X": [1.0, 2.0]})
    with pytest.raises(InvalidDepthError, match="No grid point"):
        common_depth_grid([tiny], 1.0)


def test_grid_argument_validation():
    a, _ = _wells()
    with pytest.raises(ValueError, match="At least one"):
        common_depth_grid([], 1.0)
    with pytest.raises(ValueError, match="overlap"):
        common_depth_grid([a], 1.0, overlap="x")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="Unrecognised depth unit"):
        common_depth_grid([a], 1.0, depth_unit="yd")
    with pytest.raises(InvalidDepthError, match="empty"):
        common_depth_grid([Well("E", [], {})], 1.0)


# ------------------------------------------------------------------- aligning


def test_aligned_wells_share_identical_depths_and_stay_exact():
    a, b = _wells()
    aa, bb = align_wells([a, b], 1.0)
    np.testing.assert_array_equal(aa.depth, bb.depth)
    for w in (aa, bb):
        np.testing.assert_allclose(
            w.get_curve("LIN").to_numpy(), 2 * w.depth + 1, rtol=1e-12
        )
    assert a.n_samples == 101  # inputs untouched


def test_union_alignment_leaves_nan_where_a_well_does_not_reach():
    a, b = _wells()
    aa, bb = align_wells([a, b], 1.0, overlap="union")
    assert np.isnan(aa.get_curve("LIN").to_numpy()[-1])  # a ends at 1050
    assert np.isnan(bb.get_curve("LIN").to_numpy()[0])  # b starts at 1020
    np.testing.assert_array_equal(aa.depth, bb.depth)


def test_alignment_requires_clean_depth():
    a, _ = _wells()
    messy = Well("M", [1000.0, 1000.0, 1001.0], {"LIN": [1.0, 2.0, 3.0]})
    with pytest.raises(InvalidDepthError):
        align_wells([a, messy], 0.5)
    fixed = messy.resolve_duplicate_depths()
    assert align_wells([a, fixed], 0.5)[1].n_samples > 0


def test_alignment_history_is_recorded():
    a, b = _wells()
    aa, _ = align_wells([a, b], 1.0)
    assert aa.history[-1].operation == "resample"


def test_collection_align_and_align_to():
    a, b = _wells()
    wells = WellCollection([a, b])
    aligned = wells.align(1.0)
    assert aligned.names == ["A", "B"]
    np.testing.assert_array_equal(aligned["A"].depth, aligned["B"].depth)
    assert wells["A"].n_samples == 101  # original collection untouched

    to_b = wells.align_to("B")
    np.testing.assert_array_equal(to_b["A"].depth, b.depth)
    to_ref = wells.align_to(b)
    np.testing.assert_array_equal(to_ref["A"].depth, b.depth)
    with pytest.raises(KeyError):
        wells.align_to("nope")


def test_collection_align_then_stack_gives_one_table_with_common_depths():
    a, b = _wells()
    df = WellCollection([a, b]).align(1.0).to_dataframe(["LIN"])
    assert df.index.names == ["WELL", "DEPTH"]
    d_a = df.loc["A"].index.to_numpy()
    d_b = df.loc["B"].index.to_numpy()
    np.testing.assert_array_equal(d_a, d_b)

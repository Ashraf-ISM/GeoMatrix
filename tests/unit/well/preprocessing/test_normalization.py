"""Tests for curve normalisation."""

import json

import numpy as np
import pytest
from hypothesis import given
from hypothesis import strategies as st

from geomatrix.exceptions import CurveNotFoundError, DuplicateCurveError
from geomatrix.well import CurveInfo, Normalizer, Well, WellCollection
from geomatrix.well.preprocessing import normalize_curves

nan = np.nan


def _well(name="W", gr=(10.0, 20.0, 30.0, 40.0, 50.0), rhob=None):
    n = len(gr)
    rhob = list(np.linspace(2.0, 2.8, n)) if rhob is None else list(rhob)
    return Well(
        name,
        np.arange(float(n)),
        {"GR": list(gr), "RHOB": rhob},
        curve_info={
            "GR": CurveInfo("GR", "GAPI", "Gamma"),
            "RHOB": CurveInfo("RHOB", "G/CC"),
        },
    )


# --------------------------------------------------------------------- minmax


def test_minmax_known_values_and_feature_range():
    w = _well()
    out = Normalizer("minmax").fit(w).transform(w)
    np.testing.assert_allclose(out.get_curve("GR"), [0, 0.25, 0.5, 0.75, 1.0])
    out2 = Normalizer("minmax", feature_range=(-1.0, 1.0)).fit(w).transform(w)
    np.testing.assert_allclose(out2.get_curve("GR"), [-1, -0.5, 0, 0.5, 1.0])


# ------------------------------------------------------------------- standard


def test_standard_uses_population_std_and_gives_zero_mean_unit_variance():
    w = _well()
    out = Normalizer("standard").fit(w).transform(w)
    z = out.get_curve("GR").to_numpy()
    assert z.mean() == pytest.approx(0.0, abs=1e-12)
    assert z.std(ddof=0) == pytest.approx(1.0)
    # hand check: values 10..50, mean 30, population std = sqrt(200)
    assert z[0] == pytest.approx(-20.0 / np.sqrt(200.0))
    p = Normalizer("standard").fit(w).params["GR"]
    assert p["mean"] == 30.0
    assert p["scale"] == pytest.approx(np.sqrt(200.0))


# --------------------------------------------------------------------- robust


def test_robust_hand_computed_and_insensitive_to_an_outlier():
    w = Well("W", np.arange(9.0), {"X": [1, 2, 3, 4, 5, 6, 7, 8, 9.0]})
    n = Normalizer("robust").fit(w)
    p = n.params["X"]
    assert (p["center"], p["q_low"], p["q_high"], p["scale"]) == (5.0, 3.0, 7.0, 4.0)
    np.testing.assert_allclose(
        n.transform(w).get_curve("X")[[0, 4, 8]], [-1.0, 0.0, 1.0]
    )

    spiky = Well("S", np.arange(9.0), {"X": [1, 2, 3, 4, 5, 6, 7, 8, 9000.0]})
    mm = Normalizer("minmax").fit(spiky).transform(spiky).get_curve("X").to_numpy()
    rb = Normalizer("robust").fit(spiky).transform(spiky).get_curve("X").to_numpy()
    assert mm[:8].max() < 0.001  # minmax crushed by the outlier
    assert rb[0] == pytest.approx(-1.0, abs=0.01)  # robust keeps the bulk spread


def test_robust_quantile_range_is_configurable():
    w = Well("W", np.arange(11.0), {"X": np.arange(11.0)})
    p = Normalizer("robust", quantile_range=(10.0, 90.0)).fit(w).params["X"]
    assert (p["q_low"], p["q_high"]) == (1.0, 9.0)


# ------------------------------------------------------------------- quantile


def test_quantile_uniform_is_exact_when_quantiles_equal_the_data():
    v = np.arange(1.0, 101.0)
    w = Well("W", np.arange(100.0), {"X": v})
    n = Normalizer("quantile", n_quantiles=100).fit(w)
    out = n.transform(w).get_curve("X").to_numpy()
    np.testing.assert_allclose(out, (v - 1.0) / 99.0, atol=1e-12)
    back = n.inverse_transform(n.transform(w)).get_curve("X").to_numpy()
    np.testing.assert_allclose(back, v, atol=1e-9)


def test_quantile_normal_output_is_symmetric_and_finite():
    rng = np.random.default_rng(0)
    v = rng.lognormal(size=2000)  # strongly skewed
    w = Well("W", np.arange(2000.0), {"X": v})
    n = Normalizer("quantile", output_distribution="normal").fit(w)
    z = n.transform(w).get_curve("X").to_numpy()
    assert np.isfinite(z).all()
    assert z.mean() == pytest.approx(0.0, abs=0.02)
    assert z.std() == pytest.approx(1.0, abs=0.05)
    assert abs(np.corrcoef(v, z)[0, 1]) > 0.8
    assert (np.diff(z[np.argsort(v)]) >= 0).all()  # monotonic


def test_quantile_clips_values_outside_the_fitted_range():
    train = Well("T", np.arange(5.0), {"X": [1.0, 2.0, 3.0, 4.0, 5.0]})
    n = Normalizer("quantile", n_quantiles=5).fit(train)
    test = Well("Z", np.arange(3.0), {"X": [-100.0, 3.0, 100.0]})
    np.testing.assert_allclose(n.transform(test).get_curve("X"), [0.0, 0.5, 1.0])


def test_quantile_handles_ties():
    v = np.array([1.0] * 50 + [2.0] * 50)
    w = Well("W", np.arange(100.0), {"X": v})
    out = Normalizer("quantile", n_quantiles=100).fit(w).transform(w).get_curve("X")
    assert np.isfinite(out).all()
    assert out.iloc[0] < out.iloc[-1]


# -------------------------------------------------------------------- general


def test_missing_and_non_finite_samples_are_preserved_and_ignored_when_fitting():
    w = Well("W", np.arange(6.0), {"X": [nan, 10.0, 20.0, np.inf, 30.0, nan]})
    n = Normalizer("minmax").fit(w)
    assert n.params["X"]["min"] == 10.0
    assert n.params["X"]["max"] == 30.0
    out = n.transform(w).get_curve("X").to_numpy()
    assert np.isnan(out[[0, 5]]).all()
    assert out[3] == np.inf
    np.testing.assert_allclose(out[[1, 2, 4]], [0.0, 0.5, 1.0])


def test_constant_curve_gets_scale_one_instead_of_nan():
    w = Well("W", np.arange(4.0), {"X": [7.0] * 4})
    for method in ("minmax", "standard", "robust"):
        out = Normalizer(method).fit(w).transform(w).get_curve("X")
        assert np.isfinite(out).all()
        assert out.nunique() == 1


def test_fit_on_training_wells_only_applies_the_same_parameters_to_test_wells():
    train = _well("TRAIN", gr=(0.0, 50.0, 100.0))
    test = _well("TEST", gr=(100.0, 150.0, 200.0), rhob=(2.0, 2.0, 2.0))
    n = Normalizer("minmax").fit(train)
    out = n.transform(test).get_curve("GR").to_numpy()
    np.testing.assert_allclose(out, [1.0, 1.5, 2.0])  # NOT re-scaled to [0, 1]
    # fitting on the test well would have hidden the shift
    own = Normalizer("minmax").fit(test).transform(test).get_curve("GR").to_numpy()
    np.testing.assert_allclose(own, [0.0, 0.5, 1.0])


def test_fit_pools_several_wells_and_skips_wells_without_the_curve():
    a = _well("A", gr=(0.0, 10.0))
    b = Well("B", [0.0, 1.0], {"GR": [90.0, 100.0]})
    c = Well("C", [0.0, 1.0], {"NPHI": [0.1, 0.2]})
    n = Normalizer("minmax").fit(WellCollection([a, b, c]))
    assert n.params["GR"]["min"] == 0.0
    assert n.params["GR"]["max"] == 100.0
    assert set(n.fitted_curves) == {"GR", "RHOB", "NPHI"}
    assert n.params["GR"]["n_valid"] == 4


def test_transform_metadata_unit_description_and_history():
    w = _well()
    out = Normalizer("minmax").fit(w).transform(w)
    assert out.get_curve_info("GR").unit == ""
    assert "normalised: minmax" in out.get_curve_info("GR").description
    assert out.get_curve_info("GR").description.startswith("Gamma")
    step = out.history[-1]
    assert step.operation == "normalize"
    assert step.parameters["method"] == "minmax"
    assert step.parameters["params"]["GR"]["min"] == 10.0
    json.dumps(step.to_dict(), allow_nan=False)
    assert w.get_curve("GR").iloc[0] == 10.0  # original untouched
    assert w.get_curve_info("GR").unit == "GAPI"


def test_suffix_keeps_the_original_curves():
    w = _well()
    out = Normalizer("standard").fit(w).transform(w, suffix="_N")
    assert out.curves == ["GR", "RHOB", "GR_N", "RHOB_N"]
    np.testing.assert_array_equal(out.get_curve("GR"), w.get_curve("GR"))
    with pytest.raises(DuplicateCurveError):
        Normalizer("standard").fit(out).transform(out, ["GR"], suffix="_N")


def test_transform_curve_selection_and_missing_policy():
    w = _well()
    n = Normalizer("minmax").fit(w)
    out = n.transform(w, "GR")
    assert out.get_curve("RHOB").tolist() == w.get_curve("RHOB").tolist()
    with pytest.raises(ValueError, match="was not fitted"):
        n.transform(w, ["NPHI"])
    assert n.transform(w, ["NPHI"], missing="ignore").curves == w.curves
    other = Well("O", [0.0, 1.0], {"GR": [1.0, 2.0]})
    with pytest.raises(CurveNotFoundError):
        n.transform(other, ["GR", "RHOB"])
    assert (
        n.transform(other, ["GR", "RHOB"], missing="ignore")
        .get_curve("GR")
        .notna()
        .all()
    )
    with pytest.raises(ValueError, match="missing must be"):
        n.transform(w, missing="skip")  # type: ignore[arg-type]


def test_transform_default_uses_fitted_curves_present_in_the_well():
    train = _well()
    n = Normalizer("minmax").fit(train)
    well_only_gr = Well("G", [0.0, 1.0], {"GR": [10.0, 50.0]})
    out = n.transform(well_only_gr)
    assert out.get_curve("GR").tolist() == [0.0, 1.0]


def test_unfitted_normalizer_and_bad_inputs():
    n = Normalizer("minmax")
    assert not n.is_fitted
    assert "not fitted" in repr(n)
    with pytest.raises(ValueError, match="not been fitted"):
        n.transform(_well())
    with pytest.raises(CurveNotFoundError):
        Normalizer("minmax").fit(_well(), ["NOPE"])
    with pytest.raises(ValueError, match="too few valid"):
        Normalizer("minmax").fit(Well("E", [0.0], {"X": [nan]}))
    with pytest.raises(ValueError, match="too few valid"):
        Normalizer("quantile").fit(Well("E", [0.0], {"X": [1.0]}))


@pytest.mark.parametrize(
    "kwargs",
    [
        {"method": "zscore"},
        {"method": "minmax", "feature_range": (1.0, 1.0)},
        {"method": "robust", "quantile_range": (75.0, 25.0)},
        {"method": "robust", "quantile_range": (-1.0, 50.0)},
        {"method": "quantile", "n_quantiles": 1},
        {"method": "quantile", "output_distribution": "cauchy"},
    ],
)
def test_constructor_validation(kwargs):
    with pytest.raises(
        ValueError,
        match=r"method|feature_range|quantile_range|n_quantiles|output_distribution",
    ):
        Normalizer(**kwargs)


def test_params_property_is_a_copy():
    n = Normalizer("quantile", n_quantiles=5).fit(_well())
    p = n.params
    p["GR"]["quantiles"].append(999.0)
    p["GR"]["junk"] = 1
    assert 999.0 not in n.params["GR"]["quantiles"]
    assert "junk" not in n.params["GR"]


# ---------------------------------------------------------------------- inverse


@pytest.mark.parametrize("method", ["minmax", "standard", "robust"])
def test_inverse_restores_values_unit_and_marks_history(method):
    w = _well()
    n = Normalizer(method).fit(w)
    back = n.inverse_transform(n.transform(w))
    np.testing.assert_allclose(back.get_curve("GR"), w.get_curve("GR"), atol=1e-10)
    assert back.get_curve_info("GR").unit == "GAPI"
    assert back.history[-1].operation == "inverse_normalize"
    assert [s.operation for s in back.history] == ["normalize", "inverse_normalize"]


@given(
    seed=st.integers(0, 2**32 - 1),
    method=st.sampled_from(["minmax", "standard", "robust"]),
    scale=st.floats(1e-3, 1e4),
    shift=st.floats(-1e4, 1e4),
)
def test_property_inverse_roundtrip(seed, method, scale, shift):
    rng = np.random.default_rng(seed)
    x = rng.normal(size=40) * scale + shift
    x[rng.random(40) < 0.2] = nan
    if np.isfinite(x).sum() < 2:
        return
    w = Well("P", np.arange(40.0), {"X": x})
    n = Normalizer(method).fit(w)
    back = n.inverse_transform(n.transform(w)).get_curve("X").to_numpy()
    np.testing.assert_allclose(
        back, x, rtol=1e-9, atol=1e-9 * max(1.0, scale), equal_nan=True
    )


@given(seed=st.integers(0, 2**32 - 1))
def test_property_standard_output_has_zero_mean_unit_std(seed):
    rng = np.random.default_rng(seed)
    x = rng.normal(5, 3, 50)
    w = Well("P", np.arange(50.0), {"X": x})
    z = Normalizer("standard").fit(w).transform(w).get_curve("X").to_numpy()
    assert z.mean() == pytest.approx(0.0, abs=1e-9)
    assert z.std() == pytest.approx(1.0, abs=1e-9)


# ----------------------------------------------------------------- serialisation


@pytest.mark.parametrize("method", ["minmax", "standard", "robust", "quantile"])
def test_to_dict_from_dict_reproduces_the_transformation(method):
    w = _well()
    n = Normalizer(method, n_quantiles=5).fit(w)
    data = json.loads(json.dumps(n.to_dict(), allow_nan=False))
    clone = Normalizer.from_dict(data)
    assert clone.is_fitted
    np.testing.assert_allclose(
        clone.transform(w).get_curve("GR"), n.transform(w).get_curve("GR"), atol=1e-12
    )


def test_normalize_curves_convenience_and_well_untouched():
    w = _well()
    out = normalize_curves(w, "minmax", "GR", suffix="_N")
    assert out.get_curve("GR_N").tolist() == [0.0, 0.25, 0.5, 0.75, 1.0]
    out2 = normalize_curves(w, "quantile", n_quantiles=5, output_distribution="uniform")
    assert out2.get_curve("GR").iloc[0] == 0.0
    assert w.get_curve("GR").iloc[0] == 10.0


def test_fit_transform_chaining():
    w = _well()
    out = Normalizer("standard").fit_transform(w, ["GR"])
    assert out.get_curve("GR").mean() == pytest.approx(0.0, abs=1e-12)

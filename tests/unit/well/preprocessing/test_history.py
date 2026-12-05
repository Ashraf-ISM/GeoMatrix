"""Tests for the processing history recorded on wells."""

import json

import numpy as np
import pytest

from geomatrix.well import ProcessingStep, Well


def test_phase1_data_changing_operations_are_recorded(well):
    out = (
        well.sort_by_depth()
        .resolve_duplicate_depths("mean")
        .slice_depth(1000.0, 1040.0)
        .to_depth_unit("ft")
        .resample(1.0)
    )
    assert [s.operation for s in out.history] == [
        "sort_by_depth",
        "resolve_duplicate_depths",
        "slice_depth",
        "to_depth_unit",
        "resample",
    ]
    assert out.history[1].parameters == {"method": "mean"}
    assert out.history[2].parameters == {"top": 1000.0, "base": 1040.0}
    assert out.history[3].parameters == {"from": "m", "to": "ft"}
    assert out.history[4].parameters["step"] == 1.0
    assert "samples" in out.history[4].notes


def test_history_is_json_serialisable_and_immutable(well):
    out = well.resample(0.25, method={"GR": "nearest"})
    json.dumps([s.to_dict() for s in out.history], allow_nan=False)
    assert isinstance(out.history, tuple)
    with pytest.raises(AttributeError):
        out.history = ()  # type: ignore[misc]
    step = out.history[0]
    with pytest.raises(AttributeError):
        step.operation = "x"  # type: ignore[misc]


def test_original_well_history_is_not_changed_by_derived_wells(well):
    assert well.history == ()
    derived = well.resample(1.0)
    assert well.history == ()
    assert len(derived.history) == 1


def test_non_data_edits_keep_but_do_not_extend_history(well):
    out = well.resample(1.0)
    renamed = out.rename_curves({"GR": "GAMMA"}).add_curve("Z", np.zeros(out.n_samples))
    renamed = renamed.drop_curves(["LIN"]).with_name("X").update_metadata(COMP="A")
    assert renamed.history == out.history
    assert out.copy().history == out.history


def test_equals_ignores_history(well):
    a = well.sort_by_depth()  # already sorted: identical data, longer history
    assert a.equals(well)
    assert a.history != well.history


def test_chained_preprocessing_builds_a_readable_audit_trail(well):
    audited = well.fill_missing(max_gap=2.0).smooth("gaussian", sigma=1.0)
    assert [s.operation for s in audited.history] == ["fill_missing", "smooth_curves"]
    flags = well.detect_outliers("range", lower=0.0, upper=65.0)
    masked = well.mask_outliers(flags)
    assert [s.operation for s in masked.history] == ["mask_outliers"]


def test_processing_step_defaults():
    s = ProcessingStep("op", {"a": 1})
    assert s.curves == ()
    assert s.notes == ""
    assert s.to_dict() == {
        "operation": "op",
        "parameters": {"a": 1},
        "curves": [],
        "notes": "",
    }
    assert Well("W", [1.0], {}, history=[s]).history == (s,)

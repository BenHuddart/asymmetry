"""Stored fit curves point at their saved fit, or keep the only copy of its values."""

from copy import deepcopy

import pytest

from asymmetry.core.project.preparation import ProjectValidationError, prepare_project
from asymmetry.core.project.schema import CURRENT_SCHEMA_VERSION, migrate_to_current

VALUES = {"A": 20.0, "Lambda": 0.5}


def _metadata(values=VALUES, **extra):
    return {
        "chi_squared": 12.0,
        "reduced_chi_squared": 1.2,
        "parameters": [{"name": n, "value": v, "error": 0.1} for n, v in values.items()],
        "fit_function": "A*exp(-Lambda*t)",
        **extra,
    }


def _result(values):
    return {"parameters": values, "uncertainties": dict.fromkeys(values, 0.1), "chi_squared": 12.0}


def _slot(values, fit_id="fit-1"):
    return {
        "fit_id": fit_id,
        "model": {"component_names": ["Exponential"], "operators": []},
        "result": _result(values),
    }


def _fits(*slots, projection=""):
    return {"single_fits": {projection: {"open_id": slots[0]["fit_id"], "fits": list(slots)}}}


def _migrated(
    panel, *, representations=None, batches=(), frequency=True, version=47, combined=False
):
    curves = {
        key: {"t": [0.0], "y": [0.0], "label": "Fit"}
        for key in panel.get("fit_metadata_by_key", {})
    }
    panel = {"fit_curves_by_key": curves, **panel}
    data = {
        "schema_version": version,
        "datasets": [],
        "combined_datasets": [],
        "batches": list(batches),
        "plot_state": {"frequency_plot_state": panel} if frequency else panel,
    }
    rows, identity = (
        ("combined_datasets", "combined_run_number") if combined else ("datasets", "run_number")
    )
    data[rows].append({identity: 7, "representations": representations or {}})
    before = deepcopy(data)
    plot = migrate_to_current(data)["plot_state"]
    assert data == before
    plot = plot["frequency_plot_state"] if frequency else plot
    assert "fit_metadata" not in plot
    return plot["fit_metadata_by_key"]


@pytest.mark.parametrize("combined", [False, True])
def test_a_curve_is_attributed_to_the_saved_fit_with_its_values(combined):
    representations = {
        "freq_fft": _fits(_slot({"A": 1.0, "Lambda": 2.0})),
        "freq_maxent": _fits(_slot(VALUES)),
    }
    migrated = _migrated(
        {"fit_metadata_by_key": {"7||single": _metadata()}},
        representations=representations,
        combined=combined,
    )
    assert migrated == {"7||single": {"saved_in": "freq_maxent"}}


def test_a_curve_without_values_names_a_saved_fit_only_when_there_is_one():
    both = {"freq_fft": _fits(_slot(VALUES)), "freq_maxent": _fits(_slot(VALUES))}
    panel = {"fit_metadata_by_key": {"7||single": {"fit_function": "A"}}}
    assert _migrated(panel, representations=both) == {"7||single": {}}
    del both["freq_maxent"]
    assert _migrated(panel, representations=both) == {"7||single": {"saved_in": "freq_fft"}}


@pytest.mark.parametrize("saved", [None, {"A": 1.0, "Lambda": 2.0}])
def test_a_fit_held_only_by_the_plot_keeps_its_values(saved):
    representations = {"freq_fft": _fits(_slot(saved))} if saved else {}
    migrated = _migrated(
        {"fit_metadata_by_key": {"7||single": _metadata()}}, representations=representations
    )
    record = migrated["7||single"]["record"]
    assert record["model"] == "A*exp(-Lambda*t)" and record["fitted"]
    assert record["producing_version"] is None
    assert {p["name"]: p["value"] for p in record["parameters"]} == VALUES
    assert record["parameters"][0]["error"] == 0.1
    assert "1.2" in record["statistics"][1]


def test_a_series_curve_needs_no_copy_while_its_series_holds_the_member():
    series = {
        "batch_id": "batch-1",
        "rep_type": "freq_fft",
        "results_by_run": {"7": _result(VALUES)},
    }
    panel = {"fit_metadata_by_key": {"7||batch-1": _metadata(), "7||gone": _metadata()}}
    migrated = _migrated(panel, batches=[series])
    assert migrated["7||batch-1"] == {}
    assert migrated["7||gone"]["record"]["parameters"]
    panel = {"fit_metadata_by_key": {"7||batch-1": _metadata({"A": 1.0})}}
    kept = _migrated(panel, batches=[series])["7||batch-1"]["record"]
    assert [p["value"] for p in kept["parameters"]] == [1.0]


@pytest.mark.parametrize("saved", [(), ("freq_fft",), ("freq_fft", "freq_maxent")])
def test_marked_curves_never_take_a_saved_fit(saved):
    representations = {rep_type: _fits(_slot(VALUES)) for rep_type in saved}
    panel = {
        "fit_metadata_by_key": {
            "7||single": {"saved_in": "preview", "fit_function": "A"},
            "7|P_x|single": _metadata(saved_in=""),
        }
    }
    migrated = _migrated(panel, representations=representations, version=51)
    preview, unsaved = (migrated[key] for key in panel["fit_metadata_by_key"])
    assert set(preview) == set(unsaved) == {"record"}
    assert (preview["record"]["model"], preview["record"]["fitted"]) == ("A", False)
    assert unsaved["record"]["fitted"] and unsaved["record"]["parameters"]


def test_a_recorded_location_settles_equal_fits():
    representations = {kind: _fits(_slot(VALUES)) for kind in ("freq_fft", "freq_maxent")}
    panel = {"fit_metadata_by_key": {"7||single": _metadata(saved_in="freq_maxent")}}
    migrated = _migrated(panel, representations=representations, version=51)
    assert migrated == {"7||single": {"saved_in": "freq_maxent"}}


@pytest.mark.parametrize("other", [{}, {"freq_maxent": _fits(_slot(VALUES))}])
def test_a_curve_whose_recorded_fit_changed_keeps_its_own_values(other):
    representations = {"freq_fft": _fits(_slot({"A": 1.0, "Lambda": 2.0}))} | other
    panel = {"fit_metadata_by_key": {"7||single": _metadata(saved_in="freq_fft")}}
    migrated = _migrated(panel, representations=representations, version=51)
    assert set(migrated["7||single"]) == {"record"}


@pytest.mark.parametrize("changed", [{"chi_squared": 24.0}, {"uncertainties": {"A": 0.3}}])
def test_equal_values_with_another_statistic_or_error_are_another_fit(changed):
    slot = _slot(VALUES)
    slot["result"] |= changed
    migrated = _migrated(
        {"fit_metadata_by_key": {"7||single": _metadata()}},
        representations={"freq_fft": _fits(slot)},
    )
    assert set(migrated["7||single"]) == {"record"}


@pytest.mark.parametrize(
    "meta",
    [
        "text",
        {"saved_in": ["freq_fft"]},
        {"record": {}},
        {"record": "text"},
        {"record": {"statistics": "text", "parameters": []}},
        {"record": {"statistics": [], "parameters": [{"name": "A", "value": "bad"}]}},
    ],
)
def test_a_malformed_curve_description_is_refused_at_the_project_boundary(meta):
    state = {
        "schema_version": CURRENT_SCHEMA_VERSION,
        "datasets": [],
        "plot_state": {"fit_metadata_by_key": {"7||single": meta}},
    }
    with pytest.raises(ProjectValidationError, match="fit_metadata_by_key"):
        prepare_project(state)


def test_a_preview_is_marked_by_its_record_and_undrawn_copies_are_dropped():
    panel = {
        "fit_curves_by_key": {"7||single": {"t": [0.0], "y": [0.0], "label": "Preview"}},
        "fit_metadata_by_key": {"7||single": {"fit_function": "A"}, "8||single": _metadata()},
    }
    migrated = _migrated(panel, representations={"freq_fft": _fits(_slot(VALUES))})
    assert set(migrated) == {"7||single"}
    assert migrated["7||single"]["record"]["fitted"] is False


def test_the_earliest_keys_and_count_scaling_survive():
    """Releases before 0.3.3 stored time-domain curves, keyed by run or by run and axis."""
    curve = {"t": [0.0], "y": [0.0], "label": "Fit"}
    panel = {
        "fit_curves": {"-7001": curve},
        "fit_metadata": {"-7001": _metadata(grouped_bunch_factor=5)},
        "fit_curves_by_key": {"7|P_x": curve},
        "fit_metadata_by_key": {"7|P_x": _metadata()},
    }
    migrated = _migrated(panel, frequency=False)
    assert migrated["-7001||single"]["grouped_bunch_factor"] == 5
    assert migrated["-7001||single"]["record"]["parameters"]
    assert migrated["7|P_x|single"]["record"]["parameters"]

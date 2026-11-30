"""Saved combination definitions preserve conditions, diagnostics, and fit history."""

import json

import numpy as np
import pytest

from asymmetry.core.project import load_project, save_project
from asymmetry.core.representation import FitSeries, RepresentationType
from asymmetry.gui.mainwindow import MainWindow
from tests.gui.source_replay import sample_decoder
from tests.gui.test_data_browser_combine import _dataset

pytestmark = [pytest.mark.gui]


@pytest.mark.parametrize(
    ("conflict", "explicit_exclusions", "legacy_field"),
    [(False, False, False), (True, False, False), (False, True, False), (False, False, True)],
)
def test_project_restores_target_override_or_unavailable_definition_with_history(
    qapp, tmp_path, monkeypatch, conflict, explicit_exclusions, legacy_field
):
    window = MainWindow()
    for number in (401, 402):
        dataset = _dataset(number)
        path = tmp_path / f"run-{number}.nxs"
        path.touch()
        dataset.run.source_file = str(path)
        dataset.metadata["temperature"] = None if number == 401 else 20
        if legacy_field and number == 401:
            dataset.metadata.update(field=0.0, field_source="unrecorded")
            dataset.run.metadata.update(field=0.0, field_source="unrecorded")
        window._data_browser.add_dataset(dataset)
    browser = window._data_browser
    browser.add_combined_dataset([401, 402], combined_run_number=-1)
    if explicit_exclusions:
        browser.get_dataset(-1).run.grouping["excluded_detectors"] = []
    browser._table.item(0, 3).setText("42")
    window._project_model.add_batch(
        FitSeries(
            "history",
            RepresentationType.TIME_FB_ASYMMETRY,
            member_run_numbers=[-1],
            results_by_run={-1: {"field": 17.5, "temperature": 12, "parameters": {"A": 0.2}}},
        )
    )
    state = window.collect_project_state()
    overrides = state["combined_datasets"][0]["metadata_overrides"]
    assert overrides == {"field": 42, "field_source": "user"}
    if legacy_field:
        del overrides["field_source"]
    project = tmp_path / "combined.asymp"
    save_project(state, project)
    restored = MainWindow()

    def load_source(path):
        number = 401 if "401" in path else 402
        dataset = _dataset(number)
        dataset.run.source_file = path
        dataset.metadata["temperature"] = None if number == 401 else 20
        if legacy_field and number == 401:
            dataset.metadata.update(field=0.0, field_source="unrecorded")
            dataset.run.metadata.update(field=0.0, field_source="unrecorded")
        dataset.run.grouping["histogram_labels"] = (
            ["Backward", "Forward"] if conflict and number == 402 else ["Forward", "Backward"]
        )
        return dataset

    monkeypatch.setattr(restored, "_load_file", sample_decoder(load_source))
    restored.restore_project_state(load_project(project), str(project))
    result = restored._data_browser.get_dataset(-1)
    assert result is not None
    assert restored._project_model.batch("history").results_by_run[-1] == {
        "field": 17.5,
        "temperature": 12,
        "parameters": {"A": 0.2},
    }
    if conflict:
        assert "correspondence" in result.metadata["correction_error"]
        assert {401, 402, -1} <= set(restored._data_browser._datasets)
        assert result.run is None
        assert result.n_points == 0
        assert restored._data_browser.displayed_coordinate(-1)["field"] == 42
    else:
        assert result.metadata["temperature"] is None
        assert result.metadata["field"] == 42
        source = "saved_project" if legacy_field else "user"
        assert result.metadata["field_source"] == result.run.metadata["field_source"] == source
        assert result.metadata["condition_overrides"] == {"field": 42, "field_source": source}
        assert restored._data_browser.displayed_coordinate(-1)["temperature"] is None
        assert np.isfinite(result.asymmetry).all()
    historical = restored._project_model.representation(-1, RepresentationType.TIME_FB_ASYMMETRY)
    original = state["combined_datasets"][0]["representations"]["time_fb_asymmetry"][
        "result_metadata"
    ]
    assert historical.result_metadata == original
    saved = restored.collect_project_state()
    if conflict:
        assert json.loads(json.dumps(saved["combined_datasets"])) == json.loads(
            json.dumps(state["combined_datasets"])
        )
    else:
        current = saved["combined_datasets"][0]
        expected = json.loads(json.dumps(state["combined_datasets"][0]))
        expected["grouping_overrides"]["histogram_labels"] = ["Forward", "Backward"]
        expected["grouping_overrides"]["deadtime_file_us"] = []
        if legacy_field:
            expected["metadata_overrides"]["field_source"] = "saved_project"
        assert json.loads(
            json.dumps({key: value for key, value in current.items() if key != "representations"})
        ) == {key: value for key, value in expected.items() if key != "representations"}
        records = current["representations"]["time_fb_asymmetry"]["result_metadata"][
            "effective_recipes"
        ]
        assert records == original["effective_recipes"]


@pytest.mark.parametrize("logged_field", [0.0, 20.0])
@pytest.mark.parametrize("saved_condition", ["automatic", "legacy", "manual"])
def test_reopened_combination_keeps_log_field_for_seed_provenance(
    qapp, tmp_path, monkeypatch, logged_field, saved_condition
):
    from asymmetry.gui.panels.fit.carry_forward import CarrySource, carry_tag
    from asymmetry.gui.utils.run_metadata import recorded_field_gauss

    paths = {number: tmp_path / f"run-{number}.nxs" for number in (401, 402)}
    for source_file in paths.values():
        source_file.touch()

    def load_source(path):
        number = int(path.rsplit("-", 1)[1].split(".", 1)[0])
        dataset = _dataset(number)
        dataset.run.source_file = path
        if number == 401:
            dataset.metadata["nexus_time_series"] = {
                "entry/sample/magnetic_field": {
                    "time": [0, 10],
                    "values": [logged_field, logged_field],
                    "units": "G",
                },
            }
        return dataset

    window = MainWindow()
    browser = window._data_browser
    for path in paths.values():
        browser.add_dataset(load_source(str(path)))
    browser.set_dataset_field_from_log(401, True)
    browser.add_combined_dataset([401, 402], combined_run_number=-1)
    combined = browser.get_dataset(-1)
    assert recorded_field_gauss(combined) == logged_field
    combined.metadata["condition_overrides"] = {"temperature": 32.0}
    if saved_condition == "manual":
        browser._table.item(0, 3).setText("42")
    project = tmp_path / "combined-log.asymp"
    state = window.collect_project_state()
    if saved_condition == "legacy":
        state["combined_datasets"][0]["metadata_overrides"] = {"temperature": 32.0}
    save_project(state, project)

    reopened = MainWindow()
    monkeypatch.setattr(reopened, "_load_file", sample_decoder(load_source))
    reopened.restore_project_state(load_project(project), str(project))
    browser = reopened._data_browser
    restored = browser.get_dataset(-1)

    expected_field, expected_source = {
        "automatic": (logged_field, "log"),
        "legacy": (100.0, None),
        "manual": (42.0, "user"),
    }[saved_condition]
    assert restored.field == recorded_field_gauss(restored) == expected_field
    for metadata in (restored.metadata, restored.run.metadata):
        assert metadata.get("field_source") == expected_source
        if saved_condition == "automatic":
            assert metadata["combination"]["constituents"][0]["field"] == expected_field
    tag, _ = carry_tag(CarrySource(400, expected_field), None, restored)
    assert tag == "seeds from 400"

    master, _ = browser.get_combined_source_datasets(-1)
    series = master.metadata["nexus_time_series"]["entry/sample/magnetic_field"]
    series["values"] = [35.0, 35.0]
    browser.set_dataset_field_from_log(401, True)
    assert browser.rebuild_combined_dataset(-1) is restored
    assert restored.field == (42.0 if saved_condition == "manual" else 35.0)

    browser.set_dataset_field_from_log(401, False)
    assert browser.rebuild_combined_dataset(-1) is restored
    field, source = (42.0, "user") if saved_condition == "manual" else (100.0, None)
    for metadata in (restored.metadata, restored.run.metadata):
        assert metadata["field"] == field
        assert metadata.get("field_source") == source
        manual = {"field": field, "field_source": source} if saved_condition == "manual" else {}
        assert metadata["condition_overrides"] == {"temperature": 32.0, **manual}


@pytest.mark.parametrize("sign,scales", [(1, [1, 2]), (-1, [2, 0.5])])
def test_unavailable_weighted_definition_survives_rebuild(
    qapp, tmp_path, monkeypatch, sign, scales
):
    from asymmetry.core.data.acquisition import constituent_sources_for_project
    from asymmetry.core.data.combine import combine_runs, reduce_combined_run

    window = MainWindow()
    sources = []
    for number in (401, 402):
        dataset = _dataset(number, seed=number)
        path = tmp_path / f"run-{number}.nxs"
        path.touch()
        dataset.run.source_file = str(path)
        sources.append(dataset)
        window._data_browser.add_dataset(dataset)
    operation = "coadd" if sign == 1 else "subtract_signed"
    window._data_browser.add_combined_dataset(
        [401, 402], sign=sign, operation=operation, combined_run_number=-1
    )
    weighted = reduce_combined_run(
        combine_runs(
            [dataset.run for dataset in sources],
            scales=scales,
            sign=sign,
            subtract_method="signed",
            run_number=-1,
        )
    )
    window._data_browser._datasets[-1] = weighted
    window._project_model.add_batch(
        FitSeries(
            "history",
            RepresentationType.TIME_FB_ASYMMETRY,
            member_run_numbers=[-1],
            results_by_run={-1: {"parameters": {"A": 0.2}}},
        )
    )
    project = tmp_path / "weighted.asymp"
    state = window.collect_project_state()
    terms = state["combined_datasets"][0]["constituent_sources"]
    assert [row["coefficient"] for row in terms] == [scales[0], sign * scales[1]]
    save_project(state, project)
    restored = MainWindow()

    def load_source(path):
        number = 401 if "401" in path else 402
        dataset = _dataset(number, seed=number)
        dataset.run.source_file = path
        return dataset

    monkeypatch.setattr(restored, "_load_file", sample_decoder(load_source))
    restored.restore_project_state(load_project(project), str(project))
    browser = restored._data_browser
    unavailable = browser.get_dataset(-1)
    assert unavailable.run is None
    saved_terms = constituent_sources_for_project(unavailable)
    assert [row["coefficient"] for row in saved_terms] == [scales[0], sign * scales[1]]
    assert browser.rebuild_combined_dataset(-1) is None
    assert browser.get_dataset(-1) is unavailable
    assert unavailable.run is None
    assert unavailable.n_points == 0
    assert constituent_sources_for_project(unavailable) == saved_terms
    assert (
        "Saved combination terms cannot be reconstructed"
        in unavailable.metadata["correction_error"]
    )
    assert json.loads(
        json.dumps(restored.collect_project_state()["combined_datasets"])
    ) == json.loads(json.dumps(state["combined_datasets"]))
    assert restored._project_model.batch("history").results_by_run[-1] == {"parameters": {"A": 0.2}}


@pytest.mark.parametrize("operation", ["coadd", "subtract_signed", "subtract_reference"])
def test_supported_saved_terms_survive_rebuild(qapp, tmp_path, monkeypatch, operation):
    from copy import deepcopy

    window = MainWindow()
    for number in (401, 402):
        dataset = _dataset(number, expected=500 if number == 401 else 100, seed=number)
        path = tmp_path / f"run-{number}.nxs"
        path.touch()
        dataset.run.source_file = str(path)
        window._data_browser.add_dataset(dataset)
    window._data_browser.add_combined_dataset(
        [401, 402],
        sign=1 if operation == "coadd" else -1,
        operation=operation,
        combined_run_number=-1,
    )
    state = window.collect_project_state()
    project = tmp_path / "supported.asymp"
    save_project(state, project)
    restored = MainWindow()

    def load_source(path):
        number = 401 if "401" in path else 402
        dataset = _dataset(number, expected=500 if number == 401 else 100, seed=number)
        dataset.run.source_file = path
        return dataset

    monkeypatch.setattr(restored, "_load_file", sample_decoder(load_source))
    restored.restore_project_state(load_project(project), str(project))
    row = restored._data_browser.get_dataset(-1)
    before = tuple(array.copy() for array in (row.time, row.asymmetry, row.error))
    terms = deepcopy(row.metadata["constituent_source_expectations"])
    assert restored._data_browser.rebuild_combined_dataset(-1) is row
    for actual, expected in zip((row.time, row.asymmetry, row.error), before, strict=True):
        np.testing.assert_array_equal(actual, expected)
    assert row.metadata["constituent_source_expectations"] == terms
    expected = json.loads(json.dumps(state["combined_datasets"]))
    expected[0]["grouping_overrides"]["deadtime_file_us"] = []
    assert json.loads(json.dumps(restored.collect_project_state()["combined_datasets"])) == expected


def test_registered_core_weighted_result_cannot_rebuild_as_unit_sum(qapp):
    from asymmetry.core.data.combine import combine_runs, reduce_combined_run

    window = MainWindow()
    sources = [_dataset(number, seed=number) for number in (401, 402)]
    for dataset in sources:
        window._data_browser.add_dataset(dataset)
    window._data_browser.add_combined_dataset([401, 402], combined_run_number=-1)
    weighted = reduce_combined_run(
        combine_runs([dataset.run for dataset in sources], scales=[1, 2], run_number=-1)
    )
    window._data_browser.add_dataset(weighted)
    before = tuple(array.copy() for array in (weighted.time, weighted.asymmetry, weighted.error))
    assert window._data_browser.rebuild_combined_dataset(-1) is None
    assert window._data_browser.get_dataset(-1) is weighted
    for actual, expected in zip(
        (weighted.time, weighted.asymmetry, weighted.error), before, strict=True
    ):
        np.testing.assert_array_equal(actual, expected)
    assert [row["coefficient"] for row in weighted.metadata["combination"]["constituents"]] == [
        1,
        2,
    ]

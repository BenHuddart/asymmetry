"""Collect fitted Batch parameters through Fit Parameters and reopen the trend."""

from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QFileDialog,
    QListWidget,
    QMessageBox,
)

from asymmetry.core.data.dataset import Histogram, Run
from asymmetry.core.fitting.composite import CompositeModel
from asymmetry.core.io.nexus_writer import write_nexus_v1
from asymmetry.core.representation.base import RepresentationType
from asymmetry.gui.mainwindow import MainWindow
from tests._qt_helpers import wait_for

pytestmark = pytest.mark.gui

_FB = RepresentationType.TIME_FB_ASYMMETRY


def _write_triplet(
    directory: Path, first_run: int, setpoints: tuple[float | None, ...], rate: float
) -> list[Path]:
    h5py = pytest.importorskip("h5py")
    time = 0.05 * np.arange(120)
    paths = []
    for offset, setpoint in enumerate(setpoints):
        number = first_run + offset
        asymmetry = ((15.0 + offset) * np.exp(-rate * time) + 1.5) / 100.0
        counts = [np.rint(20000 * (1.0 + sign * asymmetry)) for sign in (1, -1)]
        run = Run(
            run_number=number,
            histograms=[Histogram(channel, 0.05, good_bin_end=time.size - 1) for channel in counts],
            metadata={"field": 5.0 * offset, "instrument": "EMU"},
            grouping={"groups": {1: [1], 2: [2]}},
        )
        path = directory / f"emu{number:08d}.nxs"
        write_nexus_v1(run, path)
        with h5py.File(path, "a") as handle:
            sample = handle["run/sample"]
            if setpoint is None:
                del sample["temperature"]
            else:
                sample["temperature"][()] = setpoint
            log = sample.create_group("Temp_Sample")
            log.create_dataset("time", data=[0.0, 1.0, 2.0])
            log.create_dataset("value", data=[279.0, 280.0, 281.0]).attrs["units"] = "K"
        paths.append(path)
    return paths


def _prepare_triplet(
    window: MainWindow, first_run: int, label: str, *, globals_: tuple[str, ...] = ("Lambda",)
) -> None:
    browser = window._data_browser
    runs = list(range(first_run, first_run + 3))
    window._plot_workspace.set_active_view("fb_asymmetry")
    fit_panel = window._fit_panel
    fit_panel.set_batch_fit_range(0.0, 5.0)
    group_id = browser.create_data_group(runs, name=label)
    window._on_fit_group_requested(group_id)
    tab = fit_panel._global_tab
    fit_panel._tabs.setCurrentWidget(tab)
    tab._set_composite_model(CompositeModel(["Exponential", "Constant"]))
    table = tab._param_table
    for row in range(table.rowCount()):
        name = table.item(row, 0).data(Qt.ItemDataRole.UserRole)
        table.item(row, 1).setText({"A_1": "15", "Lambda": "0.4", "A_bg": "1.5"}[name])
        table.cellWidget(row, 2).setCurrentText("Global" if name in globals_ else "Local")
    assert {dataset.run_number for dataset in fit_panel.batch_datasets()} == set(runs)
    assert all(dataset.n_points >= 80 for dataset in fit_panel.batch_datasets())
    assert {dataset.metadata["fit_range"] for dataset in fit_panel.batch_datasets()} == {(0.0, 5.0)}


def _fit_triplet(
    window: MainWindow, first_run: int, label: str, *, globals_: tuple[str, ...] = ("Lambda",)
) -> str:
    _prepare_triplet(window, first_run, label, globals_=globals_)
    tab = window._fit_panel._global_tab
    tab._fit_btn.click()
    assert tab.wait_for_fit()
    source_id = window._project_model.active_series_id(_FB)
    source = window._project_model.batch(source_id)
    assert source is not None and set(source.results_by_run) == set(
        range(first_run, first_run + 3)
    ), tab._results_card._content_html
    assert source.shared_parameters()["Lambda"]["error"] > 0.0
    window._on_series_rename_requested(source_id, label)
    return source_id


def _choose_shared_trend(
    window: MainWindow, monkeypatch, source_ids: list[str], parameter_name: str = "Lambda"
) -> None:
    original_exec = QDialog.exec

    def choose(dialog):
        if dialog.objectName() != "sharedParameterTrendDialog":
            return original_exec(dialog)
        series = dialog.findChild(QListWidget, "sharedTrendSeries")
        assert series is not None
        for row in range(series.count()):
            item = series.item(row)
            selected = item.data(Qt.ItemDataRole.UserRole) in source_ids
            item.setCheckState(Qt.CheckState.Checked if selected else Qt.CheckState.Unchecked)
        parameter = dialog.findChild(QComboBox, "sharedTrendParameter")
        assert parameter is not None
        index = parameter.findData(parameter_name)
        assert index >= 0
        parameter.setCurrentIndex(index)
        buttons = dialog.findChild(QDialogButtonBox)
        buttons.button(QDialogButtonBox.StandardButton.Ok).click()
        return dialog.result()

    with monkeypatch.context() as patch:
        patch.setattr(QDialog, "exec", choose)
        action = next(
            action
            for action in window._fit_parameters_panel._add_menu.actions()
            if action.text() == "Trend shared Batch parameter…"
        )
        action.trigger()


def _rows(window: MainWindow, series_id: str) -> list[tuple]:
    return [
        (row.trend_member_key, row.temperature, row.values["Lambda"], row.errors["Lambda"])
        for row in window._fit_parameters_panel._group_fit_results[series_id].rows
    ]


@pytest.mark.parametrize("missing_other_error", [False, True], ids=["rerun", "missing-error"])
def test_run_again_replaces_publication_with_optional_unrelated_error(
    qapp, tmp_path, monkeypatch, missing_other_error
):
    window = MainWindow()
    window._on_fit()
    paths = [
        *_write_triplet(tmp_path, 51001, (334.125,) * 3, 0.6),
        *_write_triplet(tmp_path, 51004, (264.375,) * 3, 0.3),
    ]
    window._load_files([str(path) for path in paths])
    wait_for(lambda: not window._bulk_load_active, qapp)
    tab = window._fit_panel._global_tab
    globals_ = ("Lambda", "A_bg") if missing_other_error else ("Lambda",)
    if missing_other_error:
        fit_global = tab._fit_engine.global_fit

        def fit_without_background_error(*args, **kwargs):
            results, shared = fit_global(*args, **kwargs)
            return {
                run: replace(
                    result,
                    uncertainties={k: v for k, v in result.uncertainties.items() if k != "A_bg"},
                )
                for run, result in results.items()
            }, shared

        monkeypatch.setattr(tab._fit_engine, "global_fit", fit_without_background_error)
    source_ids = [
        _fit_triplet(window, run, label, globals_=globals_)
        for run, label in ((51001, "Warm"), (51004, "Cold"))
    ]
    source = window._project_model.batch(source_ids[-1])
    assert source.fit_publication_id
    publication = source.fit_publication_id
    if missing_other_error:
        assert np.isnan(source.shared_parameters()["A_bg"]["error"])
    _choose_shared_trend(window, monkeypatch, source_ids)
    trend_id = window._project_model.active_series_id(_FB)
    assert trend_id not in source_ids
    trend_rows = _rows(window, trend_id)

    if missing_other_error:
        messages = []
        monkeypatch.setattr(
            QMessageBox, "warning", lambda _parent, _title, message: messages.append(message)
        )
        _choose_shared_trend(window, monkeypatch, source_ids, "A_bg")
        assert any("A_bg" in message and "standard error" in message for message in messages)
    assert window._fit_panel.open_series_id() == source.batch_id
    tab._fit_btn.click()
    assert tab.wait_for_fit()

    assert window._project_model.active_series_id(_FB) == source.batch_id
    assert window._project_model.batch(source.batch_id).fit_publication_id != publication
    assert _rows(window, trend_id) == trend_rows
    assert "Cold" in window._fit_parameters_panel._stale_series_reasons[trend_id]


def test_shared_trend_never_uses_an_unrelated_combined_run(qapp, tmp_path, monkeypatch):
    from tests.gui.test_data_browser_combine import _dataset

    window = MainWindow()
    window._on_fit()
    paths = [
        *_write_triplet(tmp_path, 51001, (334.125,) * 3, 0.6),
        *_write_triplet(tmp_path, 51004, (264.375,) * 3, 0.3),
    ]
    window._load_files([str(path) for path in paths])
    wait_for(lambda: not window._bulk_load_active, qapp)
    sources = [_fit_triplet(window, 51001, "Warm"), _fit_triplet(window, 51004, "Cold")]
    browser = window._data_browser
    for run in (7001, 7002):
        browser.add_dataset(_dataset(run))
    browser.add_combined_dataset([7001, 7002], combined_run_number=-1)
    combined = browser.get_dataset(-1)
    assert combined is not None
    combined.metadata["custom_fields"] = {"unrelated": "Foreign sample"}

    _choose_shared_trend(window, monkeypatch, sources)

    trend_key = window._project_model.active_series_id(_FB)
    trend = window._project_model.batch(trend_key)
    assert not any(row["custom_values"] for row in window._build_series_rows(trend))
    assert -1 not in browser._highlighted_runs
    output = tmp_path / "shared-trend.tsv"
    monkeypatch.setattr(QFileDialog, "getSaveFileName", lambda *args: (str(output), ""))
    window._fit_parameters_panel.exports.export_tsv()
    header, *rows = [
        line.split("\t")
        for line in output.read_text(encoding="utf-8").splitlines()
        if not line.startswith("#")
    ]
    assert header[0] == "Batch series"
    assert [row[0] for row in rows] == ["Cold", "Warm"]


def test_flat_shared_trend_preserves_the_ordinary_axis_and_is_only_offered_in_fb(
    qapp, tmp_path, monkeypatch
):
    window = MainWindow()
    window._on_fit()
    paths = [
        *_write_triplet(tmp_path, 51001, (334.125,) * 3, 0.4),
        *_write_triplet(tmp_path, 51004, (264.375,) * 3, 0.4),
    ]
    window._load_files([str(path) for path in paths])
    wait_for(lambda: not window._bulk_load_active, qapp)
    sources = [_fit_triplet(window, 51001, "Warm"), _fit_triplet(window, 51004, "Cold")]
    panel = window._fit_parameters_panel
    panel._x_combo.setCurrentText("𝐵 (G)")

    _choose_shared_trend(window, monkeypatch, sources)

    assert panel._effective_x_key() == "temperature"
    assert "Lambda" in panel._selected_y_parameters()
    panel.select_series([sources[0]])
    assert panel._effective_x_key() == "field"

    window._plot_workspace.set_active_view("groups")
    window._refresh_trend_panel()
    action = next(
        action
        for action in panel._add_menu.actions()
        if action.text() == "Trend shared Batch parameter…"
    )
    assert not action.isEnabled() or not action.isVisible()


def test_batch_publication_remembers_launch_when_another_saved_series_opens(qapp, tmp_path):
    window = MainWindow()
    window._on_fit()
    paths = [
        *_write_triplet(tmp_path, 51001, (334.125,) * 3, 0.6),
        *_write_triplet(tmp_path, 51004, (264.375,) * 3, 0.3),
    ]
    window._load_files([str(path) for path in paths])
    wait_for(lambda: not window._bulk_load_active, qapp)
    alternate = _fit_triplet(window, 51004, "Other series")
    other = window._project_model.batch(alternate)
    for recipe_row in other.recipe["parameters"]:
        recipe_row["type"] = "Local"
    _prepare_triplet(window, 51001, "Launching series")
    fit_panel = window._fit_panel
    expected_group = fit_panel.bound_group_id()

    def open_alternate(_context):
        window._on_series_open_requested(alternate)

    fit_panel.global_fit_started.connect(open_alternate)
    fit_panel._global_tab._fit_btn.click()
    assert fit_panel._global_tab.wait_for_fit()

    assert window._project_model.active_series_id(_FB) == alternate
    (published,) = [
        series for series in window._project_model.batches.values() if series.batch_id != alternate
    ]
    assert published.group_id == expected_group
    assert published.param_roles["Lambda"] == "global"
    assert published.fit_publication_id
    assert published.shared_parameters()["Lambda"]["value"] == pytest.approx(0.6, rel=0.01)


@pytest.mark.time_limit(60)
@pytest.mark.parametrize(
    ("last_setpoint", "diagnostic"),
    [
        (264.375, ""),
        (None, "missing"),
        (265.0, "ambiguous"),
        (264.375, "historical"),
        (264.375, "unavailable"),
    ],
    ids=[
        "same-setpoint",
        "missing-setpoint",
        "ambiguous-setpoint",
        "historical-source",
        "unavailable-source",
    ],
)
def test_selected_batch_triplets_round_trip_shared_parameter_trend(
    qapp, tmp_path, monkeypatch, last_setpoint, diagnostic
) -> None:
    window = MainWindow()
    window._on_fit()
    setpoints = (334.125, 264.375, 301.5)
    paths = [
        *_write_triplet(tmp_path, 51001, (setpoints[0],) * 3, 0.6),
        *_write_triplet(tmp_path, 51004, (setpoints[1], setpoints[1], last_setpoint), 0.3),
        *_write_triplet(tmp_path, 51007, (setpoints[2],) * 3, 0.45),
    ]
    window._load_files([str(path) for path in paths])
    wait_for(lambda: not window._bulk_load_active, qapp)
    assert len(window._data_browser.get_all_datasets()) == 9

    # The file setpoint remains distinct from the temperature shown in the Browser.
    window._data_browser.set_use_temperature_from_log(True)
    assert window._data_browser.displayed_coordinate(51001)["temperature"] == 280.0

    source_ids = [
        _fit_triplet(window, first_run, label)
        for first_run, label in (
            (51001, "Warm triplet"),
            (51004, "Cold triplet"),
            (51007, "Mid triplet"),
        )
    ]
    sources = [window._project_model.batch(source_id) for source_id in source_ids]
    if diagnostic == "historical":
        for row in sources[1].results_by_run.values():
            row["computation_revision"] = "previous-revision"
    if diagnostic == "unavailable":
        window._data_browser._remove_run_number(51004)
    published_series = set(window._project_model.batches)
    messages = []
    monkeypatch.setattr(
        QMessageBox, "warning", lambda _parent, _title, message: messages.append(message)
    )
    _choose_shared_trend(window, monkeypatch, source_ids)

    if diagnostic:
        assert any(
            diagnostic in message.lower() and "Cold triplet" in message for message in messages
        )
        assert set(window._project_model.batches) == published_series
        return

    assert messages == []
    (trend_id,) = set(window._project_model.batches) - published_series
    before = _rows(window, trend_id)
    assert len({key for key, *_ in before}) == 3
    assert [(x, value, error) for _, x, value, error in before] == sorted(
        (x, shared["value"], shared["error"])
        for x, source in zip(setpoints, sources, strict=True)
        for shared in [source.shared_parameters()["Lambda"]]
    )

    project = tmp_path / "shared-trend.asymp"
    monkeypatch.setattr(window, "_prompt_save_project_path", lambda: str(project))
    window._on_save_project()
    wait_for(lambda: not window._project_save_active, qapp)
    assert project.is_file()

    window._data_browser._remove_run_number(51004)
    window._refresh_trend_panel()
    assert _rows(window, trend_id) == before
    unavailable = window._fit_parameters_panel._stale_series_reasons[trend_id]
    assert "Cold triplet" in unavailable and "unavailable" in unavailable.lower()

    reopened = MainWindow()
    reopened._open_project_file(str(project))
    assert _rows(reopened, trend_id) == before
    assert trend_id not in reopened._fit_parameters_panel._stale_series_reasons

    publication_ids = {
        source_id: reopened._project_model.batch(source_id).fit_publication_id
        for source_id in source_ids
    }
    assert all(publication_ids.values())
    reopened._on_series_open_requested(source_ids[0])
    tab = reopened._fit_panel._global_tab
    tab._fit_btn.click()
    assert tab.wait_for_fit()
    assert reopened._project_model.active_series_id(_FB) == source_ids[0]
    assert (
        reopened._project_model.batch(source_ids[0]).fit_publication_id
        != publication_ids[source_ids[0]]
    )
    assert all(
        reopened._project_model.batch(source_id).fit_publication_id == publication_ids[source_id]
        for source_id in source_ids[1:]
    )
    assert _rows(reopened, trend_id) == before
    reason = reopened._fit_parameters_panel._stale_series_reasons[trend_id]
    assert "Warm triplet" in reason and "refit" in reason.lower()

    reopened._on_save_project()
    wait_for(lambda: not reopened._project_save_active, qapp)
    reopened._open_project_file(str(project))
    assert _rows(reopened, trend_id) == before
    assert reopened._fit_parameters_panel._stale_series_reasons[trend_id] == reason

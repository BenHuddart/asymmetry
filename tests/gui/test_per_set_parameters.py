"""Batch parameters with one value per set of runs, from the Type entry to the trend."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from asymmetry.core.data.dataset import Histogram, MuonDataset, Run
from asymmetry.core.fitting.composite import CompositeModel
from asymmetry.core.fitting.run_sets import fit_run_sets
from asymmetry.gui.mainwindow import MainWindow
from asymmetry.gui.panels.fit.global_tab import GlobalFitTab
from asymmetry.gui.utils.parameter_export_data import _FitRow
from asymmetry.gui.utils.run_set_trends import (
    plot_file_rows,
    set_comments,
    share_derived,
    trend_rows,
)
from tests._qt_helpers import wait_for
from tests.two_period_runs import two_period_run

pytestmark = [pytest.mark.gui, pytest.mark.usefixtures("qapp")]

MODEL = CompositeModel(["Exponential"])
AMPLITUDE, RATE = MODEL.param_names
#: ``{run: (temperature, field, amplitude, rate)}``: two temperatures, each drifting by 0.1 K.
RUNS = {
    10: (5.02, 100.0, 20.0, 0.3),
    11: (4.92, 500.0, 20.0, 0.9),
    12: (10.04, 100.0, 14.0, 0.4),
    13: (9.94, 500.0, 14.0, 1.1),
}


def _dataset(run_number: int, temperature: float | None = None) -> MuonDataset:
    recorded, field, amplitude, rate = RUNS[run_number]
    time = np.linspace(0.05, 8.0, 80)
    noise = np.random.default_rng(run_number).normal(0.0, 0.2, time.size)
    counts = np.linspace(1000.0, 100.0, time.size)
    metadata = {
        "run_number": run_number,
        "field": field,
        "temperature": recorded if temperature is None else temperature,
    }
    grouping = {
        "groups": {1: [1], 2: [2]},
        "forward_group": 1,
        "backward_group": 2,
        "alpha": 1.0,
        "first_good_bin": 0,
        "last_good_bin": time.size - 1,
    }
    histograms = [Histogram(counts, 0.1, 0), Histogram(counts * 0.9, 0.1, 0)]
    return MuonDataset(
        time,
        amplitude * np.exp(-rate * time) + noise,
        np.full(time.size, 0.2),
        dict(metadata),
        Run(run_number=run_number, histograms=histograms, metadata=metadata, grouping=grouping),
    )


def _set_types(tab: GlobalFitTab, amplitude: str, rate: str = "Local") -> None:
    for row, role in enumerate((amplitude, rate)):
        tab._param_table.cellWidget(row, 2).setCurrentText(role)


def _choose(tab: GlobalFitTab, label: str) -> None:
    combo = tab._run_set_row._axis_combo
    combo.setCurrentIndex(combo.findText(label))


@pytest.fixture
def tab():
    tab = GlobalFitTab()
    tab.set_datasets([_dataset(run) for run in RUNS])
    tab._set_composite_model(MODEL)
    yield tab
    tab.close()


def _summary(tab: GlobalFitTab) -> str:
    return tab._run_set_row._summary.text()


def test_the_set_line_shows_only_while_a_parameter_is_per_set(tab):
    assert tab._run_set_row.isHidden()
    _set_types(tab, "Per set")
    assert not tab._run_set_row.isHidden()
    _set_types(tab, "Global")
    assert tab._run_set_row.isHidden()
    assert tab.current_recipe()["sets"] is None


def test_the_set_line_previews_the_sets_the_choice_gives(tab):
    _set_types(tab, "Per set")
    assert _summary(tab) == "No two runs share a value."
    _choose(tab, "temperature")
    assert tab.current_recipe()["sets"] == {"by": "temperature", "tolerance": 0.5}
    assert _summary(tab) == "2 sets of 2 runs"
    assert tab._run_set_row._summary.toolTip() == "Set 1: 11, 10\nSet 2: 13, 12"
    tab._run_set_row._tolerance_spin.setValue(0.05)
    assert _summary(tab) == "No two runs share a value."
    _choose(tab, "field")
    assert tab.current_recipe()["sets"] == {"by": "field", "tolerance": 1.0}
    assert tab._run_set_row._tolerance_spin.suffix() == " G"


def test_a_run_without_a_temperature_stops_the_fit_and_is_named(tab):
    _set_types(tab, "Per set")
    _choose(tab, "temperature")
    tab.set_batch_providers(lambda: None, lambda ds: {"temperature": None, "field": 0.0})
    tab.set_datasets([_dataset(10), _dataset(11)])
    tab._run_global_fit()
    assert tab._fit_worker is None
    assert (
        "Runs 10, 11 have no recorded temperature to group by" in tab._results_card.content_html()
    )


def test_sets_survive_a_form_round_trip(tab):
    _set_types(tab, "Per set")
    _choose(tab, "temperature")
    tab._run_set_row._tolerance_spin.setValue(0.25)
    restored = GlobalFitTab()
    restored.set_datasets([_dataset(run) for run in RUNS])
    restored.restore_state(tab.get_state())
    assert restored.current_recipe() == tab.current_recipe()
    restored.close()


@pytest.fixture
def fitted(qapp):
    window = MainWindow()
    datasets = [_dataset(run) for run in RUNS]
    for dataset in datasets:
        window._data_browser.add_dataset(dataset)
    window._plot_workspace.set_active_view("fb_asymmetry")
    window._data_browser.select_runs([10])
    window._fit_panel.set_datasets(datasets)
    tab = window._fit_panel._global_tab
    tab._set_composite_model(MODEL)
    _set_types(tab, "Per set")
    _choose(tab, "temperature")
    tab._fit_btn.click()
    wait_for(lambda: tab._fit_worker is None, qapp, timeout_s=20)
    yield window
    window._clear_dirty()
    window.close()


def test_a_batch_records_its_sets_and_trends_each_shared_value_once(fitted):
    (series,) = fitted._project_model.batches.values()
    results = series.results_by_run
    assert {run: row["run_set"] for run, row in results.items()} == {10: 11, 11: 11, 12: 13, 13: 13}
    amplitude = {run: row["parameters"][AMPLITUDE] for run, row in results.items()}
    assert amplitude[10] == amplitude[11] != amplitude[12] == amplitude[13]
    assert series.param_roles == {AMPLITUDE: "per set", RATE: "local"}
    assert not series.is_global()

    panel = fitted._fit_parameters_panel
    shared = panel._included_trend_rows("temperature", AMPLITUDE)
    assert [row.temperature for row in shared] == pytest.approx([4.97, 9.99])
    assert [row.values[AMPLITUDE] for row in shared] == [amplitude[10], amplitude[12]]
    assert len(panel._included_trend_rows("temperature", RATE)) == 4


def test_right_click_excludes_and_restores_a_whole_set(fitted, monkeypatch):
    panel = fitted._fit_parameters_panel
    (series,) = fitted._project_model.batches.values()

    def toggle(label):
        """Right-click the coldest shared point and choose *label*."""
        scatter = next(
            points
            for axes in _figures_axes(panel)
            for points in axes.collections
            if any(row.set_members for row in panel._trend_point_rows.get(points, []))
        )
        scatter.figure.canvas.draw()  # Point positions are settled by a draw.
        rows = panel._trend_point_rows[scatter]
        index = min(range(len(rows)), key=lambda i: rows[i].temperature)
        x, y = scatter.get_offset_transform().transform(scatter.get_offsets())[index]
        event = SimpleNamespace(
            inaxes=scatter.axes, canvas=scatter.figure.canvas, x=x, y=y, button=3
        )
        monkeypatch.setattr(
            panel,
            "_exec_menu",
            lambda menu, _pos: next(a for a in menu.actions() if a.text() == label),
        )
        panel._on_plot_button_press(event)

    toggle("Exclude from trend")
    assert set(series.trend_excluded_runs) == {10, 11}
    toggle("Include in trend")
    assert not series.trend_excluded_runs


def _figures_axes(panel):
    return {points.axes for points in panel._trend_point_rows if points.axes is not None}


def test_a_rerun_without_an_edit_replaces_the_series(fitted, qapp):
    tab = fitted._fit_panel._global_tab
    assert not tab.is_series_edited()
    tab._fit_btn.click()
    wait_for(lambda: tab._fit_worker is None, qapp, timeout_s=20)
    assert len(fitted._project_model.batches) == 1
    tab._run_set_row._tolerance_spin.setValue(0.3)
    assert tab.is_series_edited()


def test_the_seeding_choice_reaches_a_per_set_fit(fitted, qapp, monkeypatch):
    from asymmetry.gui.panels.fit import global_tab

    used = []

    def record(*args, **kwargs):
        used.append((kwargs["seeding"], fit_run_sets(*args, **kwargs).seeding_used))
        return fit_run_sets(*args, **kwargs)

    monkeypatch.setattr(global_tab, "fit_run_sets", record)
    tab = fitted._fit_panel._global_tab
    for mode in ("chain", "as_provided"):
        tab.set_batch_seeding_mode(mode)
        tab._fit_btn.click()
        wait_for(lambda: tab._fit_worker is None, qapp, timeout_s=20)
    assert used == [("chain", "chain"), ("as_provided", "as_provided")]


def test_recorded_sets_survive_a_project_round_trip(fitted):
    from asymmetry.core.representation.series import FitSeries

    (series,) = fitted._project_model.batches.values()
    restored = FitSeries.from_dict(series.to_dict())
    assert restored.recipe["sets"] == {"by": "temperature", "tolerance": 0.5}
    assert restored.recipe_identity() == series.recipe_identity()
    assert restored.results_by_run[10]["run_set"] == 11
    rows = fitted._fit_parameters_panel._rows
    saved = [fitted._fit_parameters_panel._row_state(row) for row in rows]
    again = [fitted._fit_parameters_panel._restored_row(entry) for entry in saved]
    assert [(r.run_set, r.set_parameters) for r in again] == [
        (r.run_set, r.set_parameters) for r in rows
    ]


def test_sets_follow_the_displayed_temperature(fitted):
    """The Data Browser may show a logged temperature in place of the recorded one."""
    shown = {10: 1.0, 11: 9.0, 12: 1.0, 13: 9.0}
    fitted._data_browser.displayed_coordinate = lambda run: {"temperature": shown[run], "field": 0}
    tab = fitted._fit_panel._global_tab
    tab._refresh_run_sets()
    assert tab.batch_editor_identity().run_sets == {10: 10, 12: 10, 11: 11, 13: 11}


def test_red_and_green_rows_of_a_run_form_a_set(qapp):
    window = MainWindow()
    for run in (101, 102):
        window._data_browser.add_dataset(two_period_run(run))
    window._data_browser.select_periods([101, 102], (1, 2))
    tab = window._fit_panel._global_tab
    tab.set_datasets(
        [window._data_browser.get_dataset(r) for r in (101001, 101002, 102001, 102002)]
    )
    tab._set_composite_model(MODEL)
    _set_types(tab, "Per set")
    assert _summary(tab) == "2 sets of 2 runs"
    assert tab._run_set_row._summary.toolTip() == "Set 1: 101/1, 101/2\nSet 2: 102/1, 102/2"
    window._clear_dirty()
    window.close()


def _row(run, temperature, *, shared, own, included=True):
    return _FitRow(
        run_number=run,
        run_label=str(run),
        field=0.0,
        temperature=temperature,
        values={"A": shared, "L": own},
        errors={"A": 0.5, "L": 0.3},
        custom_values={"custom:1": str(run)},
        include_in_trend=included,
        run_set=run // 10,
        set_parameters=frozenset({"A"}),
    )


def _rows(**kwargs):
    return [
        _row(10, 5.0, shared=20.0, own=1.0),
        _row(11, 5.2, shared=20.0, own=3.0, **kwargs),
        _row(20, 9.0, shared=14.0, own=2.0),
    ]


def test_a_merged_point_sits_at_the_mean_and_keeps_its_uncertainty():
    merged, alone = sorted(trend_rows(_rows(), "A"), key=lambda row: row.temperature)
    assert merged.temperature == pytest.approx(5.1)
    assert merged.run_coordinate == 10.5
    assert float(merged.custom_values["custom:1"]) == 10.5
    assert (merged.values["A"], merged.errors["A"]) == (20.0, 0.5)
    # As an abscissa, the independent rates average with their error on the mean.
    assert (merged.values["L"], merged.errors["L"]) == (2.0, pytest.approx(0.3 / 2**0.5))
    assert alone.run_number == 20
    assert len(trend_rows(_rows(), "L")) == 3


def test_a_run_without_a_value_leaves_the_shared_point_at_the_others():
    rows = [
        _row(10, 5.0, shared=20.0, own=1.0),
        _row(11, float("nan"), shared=20.0, own=float("nan")),
        _row(12, 5.2, shared=20.0, own=3.0),
    ]
    rows[1].custom_values["custom:1"] = ""
    (merged,) = trend_rows(rows, "A")
    assert merged.temperature == pytest.approx(5.1)
    assert float(merged.custom_values["custom:1"]) == 11.0
    assert (merged.values["L"], merged.errors["L"]) == (2.0, pytest.approx(0.3 / 2**0.5))
    for row in rows:
        row.custom_values["custom:1"] = ""
    assert np.isnan(float(trend_rows(rows, "A")[0].custom_values["custom:1"]))


def test_an_excluded_run_leaves_the_mean_of_its_set():
    merged = trend_rows(_rows(included=False), "A")[0]
    assert merged.temperature == 5.0
    assert merged.include_in_trend


def test_a_derived_value_is_shared_only_when_its_inputs_are():
    rows = _rows()
    for row in rows:
        row.values |= {"twice": 2 * row.values["A"], "ratio": row.values["A"] / row.values["L"]}
        row.errors |= {"twice": float("nan"), "ratio": 1.0}
    share_derived(rows, "twice", {"A"})
    share_derived(rows, "ratio", {"A", "L"})
    assert len(trend_rows(rows, "twice")) == 2
    assert len(trend_rows(rows, "ratio")) == 3


def test_the_table_comment_names_only_the_shared_columns_it_has():
    rows = _rows()
    share_derived(rows, "removed", {"A"})
    assert list(set_comments(rows)) == ["# One value per set of runs for A: 10 + 11; 20\n"]


def test_a_plot_file_holds_each_shared_value_once():
    rows = plot_file_rows(_rows(), "temperature")
    assert [row.values.get("A") for row in rows] == [None, None, None, 20.0, 14.0]
    assert [row.values.get("L") for row in rows] == [1.0, 3.0, 2.0, None, None]
    assert [row.values.get("A") for row in plot_file_rows(_rows(), "param:A")][:3] == [20, 20, 14]

"""Overlaying retained integral scans and trending their fitted peaks."""

import pytest
from matplotlib.backend_bases import MouseEvent
from PySide6.QtCore import Qt
from PySide6.QtTest import QTest

from asymmetry.core.project.schema import save_project
from asymmetry.gui.scan.peak_table import NAME_COLUMN
from tests.gui.retained_scan_helpers import (
    COLD,
    WARM,
    build_scan,
    field_scan,
    fit_scan,
    reopen,
    scan_chips,
    scan_window,
    shown_state,
    two_fitted_scans,
)
from tests.gui.scan_fit_helpers import wait_for_fit

pytestmark = [pytest.mark.gui, pytest.mark.styled]


@pytest.fixture
def window(qapp, monkeypatch):
    return scan_window(monkeypatch)


@pytest.fixture
def two_scans(window):
    return two_fitted_scans(window)


def _click(window, scan_id, modifier=Qt.KeyboardModifier.NoModifier):
    QTest.mouseClick(scan_chips(window).buttons()[scan_id], Qt.MouseButton.LeftButton, modifier)


def _shift_click(window, scan_id):
    _click(window, scan_id, Qt.KeyboardModifier.ShiftModifier)


def _legend(window):
    legend = window._alc_scan_view._ax.get_legend()
    return [text.get_text() for text in legend.get_texts()]


def _trends(window):
    return [
        s
        for s in window._project_model.batches.values()
        if s.extra.get("kind") == "scan_peak_trend"
    ]


def _stale(window, trend):
    window._scan_trends.refresh()
    return window._fit_parameters_panel._stale_series_reasons.get(trend.batch_id, "")


def test_shift_click_overlays_a_scan_without_activating_it(two_scans):
    window, cold, warm = two_scans
    view = window._alc_scan_view
    _shift_click(window, "scan-1")
    assert window._scan.series_id == "scan-2"
    (overlay,) = view._overlays
    assert COLD[0] in cold["excluded"] and overlay.x.size == len(COLD) - 1
    assert overlay.curve[1].tolist() == cold["overlay"]
    assert view._fit_curve[1].tolist() == warm["overlay"]
    assert {"Integral scan 1", "Integral scan 2"} <= set(_legend(window))
    assert view._ax.get_xlim()[0] < overlay.x.min()

    _click(window, "scan-1")
    assert [o.name for o in view._overlays] == ["Integral scan 2"]
    _shift_click(window, "scan-2")
    assert view._overlays == [] and view._overlay_identity is None


def test_active_chip_shows_its_scan_alone(two_scans):
    window, _cold, _warm = two_scans
    _shift_click(window, "scan-1")
    _click(window, "scan-2")
    assert window._alc_scan_view._overlays == []
    assert window._scan.series_id == "scan-2"


def test_overlays_follow_axis_rename_and_deletion(two_scans):
    window, _cold, _warm = two_scans
    view = window._alc_scan_view
    _shift_click(window, "scan-1")
    window._on_series_rename_requested("scan-1", "10 K")
    assert view._overlays[0].name == "10 K"
    view._x_combo.setCurrentIndex(view._x_combo.findData("run"))
    assert view._overlays[0].x.tolist() == list(COLD[1:])
    assert view._overlays[0].curve is None
    view._derivative_check.setChecked(True)
    assert view._overlays == []
    view._derivative_check.setChecked(False)
    window._on_series_delete_requested("scan-1")
    assert view._overlays == [] and window._scan.overlaid == set()


def test_trend_has_one_row_per_scan_with_the_fitted_values(two_scans):
    window, _cold, _warm = two_scans
    window._scan_trends.collect_button.click()
    (trend,) = _trends(window)
    rows = list(trend.results_by_run.values())
    assert [row["temperature"] for row in rows] == [11.0, 31.0]
    assert [row["parameters"]["B0 (G)"] for row in rows] == pytest.approx([200, 250], abs=0.5)
    assert [row["parameters"]["FWHM (G)"] for row in rows] == pytest.approx([70.6] * 2, abs=1)
    assert all(error > 0 for row in rows for error in row["uncertainties"].values())
    assert window._parameters_stack.currentWidget() is window._fit_parameters_panel
    assert window._plot_workspace.active_view() == "integral_scan"
    assert _stale(window, trend) == ""

    window._scan_trends.analysis_button.click()
    assert window._parameters_stack.currentWidget() is window._alc_analysis_widget


def test_refit_exclusion_and_rename_mark_the_trend_until_collected_again(two_scans):
    window, _cold, _warm = two_scans
    trends = window._scan_trends
    trends.collect()
    (trend,) = _trends(window)
    window._on_series_rename_requested(trend.batch_id, "D1")

    window._scan.toggle_point(31)
    assert "Integral scan 2 has no current peak fit" in _stale(window, trend)
    fit_scan(window, 240.0)
    assert "Integral scan 2 changed" in _stale(window, trend)
    trends.collect()
    (again,) = _trends(window)
    assert (again.batch_id, again.label) == (trend.batch_id, "D1")
    assert _stale(window, again) == ""

    window._alc_scan_view._peaks_table.item(0, NAME_COLUMN).setText("R3")
    assert "Integral scan 2 no longer has a peak named Peak 1" in _stale(window, again)
    trends.collect()
    assert {t.extra["peak"]: len(t.results_by_run) for t in _trends(window)} == {
        "Peak 1": 1,
        "R3": 1,
    }


def test_trend_stays_current_after_reopening_and_changing_view(two_scans, tmp_path):
    window, _cold, _warm = two_scans
    window._scan_trends.collect()
    (trend,) = _trends(window)
    project = tmp_path / "trend.asymp"
    save_project(window.collect_project_state(), project)
    reopened = reopen(project)
    (saved,) = _trends(reopened)
    assert saved.to_dict() == trend.to_dict()
    assert "changed" not in _stale(reopened, saved)
    reopened._plot_workspace.set_active_view("fb_asymmetry")
    assert reopened._scan_trends._switch.isHidden()
    reasons = reopened._fit_parameters_panel._stale_series_reasons
    assert "changed" not in reasons.get(saved.batch_id, "")
    reopened._on_series_delete_requested("scan-1")
    assert (
        "Source scan Integral scan 1 was removed."
        in reopened._fit_parameters_panel._stale_series_reasons[saved.batch_id]
    )


def test_trend_uses_only_the_overlaid_scans_and_names_the_others(two_scans, monkeypatch):
    window, _cold, _warm = two_scans
    messages = []
    monkeypatch.setattr(window, "_alc_notify", lambda *args, **_kw: messages.append(args[1]))
    window._data_browser.add_dataset(next(field_scan([99], 200.0)))
    build_scan(window, COLD, new=True)
    window._scan_trends.collect()
    (trend,) = _trends(window)
    assert len(trend.results_by_run) == 2
    assert "left out Integral scan 3 has no current peak fit" in window._log_panel.to_plain_text()

    fit_scan(window, 210.0)
    window._scan_trends.collect()
    assert messages == ["Integral scan 1 and Integral scan 3 share run 11."]
    _shift_click(window, "scan-2")
    window._scan_trends.collect()
    (trend,) = _trends(window)
    assert [r["run_label"] for r in trend.results_by_run.values()] == [
        "Integral scan 3",
        "Integral scan 2",
    ]


def test_trend_needs_two_fitted_scans(window, monkeypatch):
    messages = []
    monkeypatch.setattr(window, "_alc_notify", lambda *args, **_kw: messages.append(args[1]))
    build_scan(window, COLD)
    window._scan_trends.collect()
    assert "at least two scans" in messages[0] and "no current peak fit" in messages[0]
    assert _trends(window) == []


@pytest.mark.parametrize("new", [True, False])
def test_building_with_an_overlay_replaces_the_fit_and_draws_the_new_scan(two_scans, new):
    window, _cold, _warm = two_scans
    window._scan_trends.collect()
    (trend,) = _trends(window)
    _shift_click(window, "scan-1")
    build_scan(window, WARM[:9], new=new, bounds=(0.0, 0.02))

    built = "scan-3" if new else "scan-2"
    assert window._scan.series_id == built
    assert set(scan_chips(window).buttons()) == {"scan-1", "scan-2", built}
    assert window._alc_scan_view._last_plot["run_numbers"] == list(WARM[:9])
    assert window._alc_scan_view.fit_history.active == {}
    assert window._project_model.batch(built).extra["fit_history"]["active"] == {}
    assert built in window._scan.overlaid
    assert ("Integral scan 2 has no current peak fit" in _stale(window, trend)) is not new


def test_a_fit_finishing_beside_the_trends_marks_them(two_scans):
    window, _cold, _warm = two_scans
    window._scan.toggle_point(31)
    fit_scan(window, 240.0)
    window._scan_trends.collect()
    (trend,) = _trends(window)
    window._alc_scan_view._baseline_model_combo.setCurrentText("Linear")
    window._on_fit_baseline()
    wait_for_fit(window)
    reason = window._fit_parameters_panel._stale_series_reasons[trend.batch_id]
    assert "Integral scan 2 has no current peak fit" in reason


@pytest.mark.parametrize("handle", [("region", 0, 1), ("peak", 0, 1)])
def test_dragging_a_handle_beside_the_trends_marks_them(two_scans, handle):
    window, _cold, _warm = two_scans
    window._scan_trends.collect()
    (trend,) = _trends(window)
    view = window._alc_scan_view
    x = view._handle_artists[handle].get_xdata()[0]
    pixel, _ = view._ax.transData.transform((x, 0.0))
    _left, y = view._ax.transAxes.transform((0.0, 0.5))
    canvas = view._canvas
    canvas.callbacks.process(
        "button_press_event", MouseEvent("button_press_event", canvas, pixel, y, 1)
    )
    canvas.callbacks.process(
        "motion_notify_event", MouseEvent("motion_notify_event", canvas, pixel + 9, y, 1)
    )
    canvas.callbacks.process(
        "button_release_event", MouseEvent("button_release_event", canvas, pixel + 9, y, 1)
    )
    reason = window._fit_parameters_panel._stale_series_reasons[trend.batch_id]
    assert "Integral scan 2 has no current peak fit" in reason


def test_restoring_a_scan_is_not_an_edit(two_scans):
    window, cold, _warm = two_scans
    view = window._alc_scan_view
    window._scan_trends.collect()
    # Every control restored here differs from the one on show.
    extra = window._project_model.batch("scan-1").extra
    extra |= {"rf_nu": 100.0, "rf_a_mu": 400.0, "rf_a_p": 50.0}
    view._baseline_model_combo.setCurrentText("Linear")
    edits = []
    view.fit_invalidated.connect(edits.append)
    view.baseline_invalidated.connect(lambda: edits.append("baseline"))
    window._scan.activate("scan-1")
    assert edits == []
    assert shown_state(window)["readout"] == cold["readout"]


def test_trend_of_a_peak_renamed_everywhere_asks_to_be_deleted(two_scans):
    window, _cold, _warm = two_scans
    window._scan_trends.collect()
    for scan_id in ("scan-1", "scan-2"):
        window._scan.activate(scan_id)
        window._alc_scan_view._peaks_table.item(0, NAME_COLUMN).setText("D1")
    window._scan_trends.collect()
    old, new = _trends(window)
    assert (old.extra["peak"], new.extra["peak"]) == ("Peak 1", "D1")
    assert "no longer has a peak named Peak 1. Delete this trend" in _stale(window, old)
    assert _stale(window, new) == ""


def test_replacing_a_trend_keeps_the_scans_excluded_from_it(two_scans):
    window, _cold, _warm = two_scans
    window._scan_trends.collect()
    (trend,) = _trends(window)
    row = next(k for k, ref in trend.shared_trend_sources.items() if ref.series_id == "scan-2")
    trend.trend_excluded_runs = [row]
    # The warm scan becomes the coldest, so its row moves.
    for result in window._project_model.batch("scan-2").results_by_run.values():
        result["coordinates"]["temperature"] = 5.0
    window._scan_trends.collect()
    (again,) = _trends(window)
    (excluded,) = again.trend_excluded_runs
    assert excluded != row and again.shared_trend_sources[excluded].series_id == "scan-2"

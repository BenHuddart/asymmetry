"""GUI-level coverage for the Phase 1 MaxEnt reconstruction overlay."""

from __future__ import annotations

import os
from threading import Event

import numpy as np
import pytest

pytestmark = [pytest.mark.gui]

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

pytest.importorskip("PySide6")
from PySide6.QtWidgets import QApplication, QWidget  # type: ignore

from asymmetry.core.data.dataset import Histogram, Run
from asymmetry.core.maxent import (
    MaxEntConfig,
    build_maxent_input,
    reconstruct_group_signals,
    run_cycles,
)
from asymmetry.core.representation import build_maxent_reconstruction_datasets
from asymmetry.core.utils.constants import MUON_LIFETIME_US
from asymmetry.gui.panels.maxent_panel import MaxEntPanel
from asymmetry.gui.panels.plot_panel import PlotPanel
from asymmetry.gui.panels.plot_workspace_panel import PlotWorkspacePanel


def _tf_run(
    run_number: int = 7,
    group_phases: dict[int, tuple[str, float]] | None = None,
) -> Run:
    if group_phases is None:
        group_phases = {1: ("F", 0.0), 2: ("B", 180.0)}
    group_ids = {name: gid for gid, (name, _) in group_phases.items()}
    rng = np.random.default_rng(11)
    bin_width = 0.04
    n = 256
    time = np.arange(n, dtype=float) * bin_width
    histograms = []
    for _, phase in group_phases.values():
        signal = 1.0 + 0.20 * np.cos(2.0 * np.pi * 1.5 * time + np.deg2rad(phase))
        counts = 3000.0 * np.exp(-time / MUON_LIFETIME_US) * signal
        histograms.append(
            Histogram(
                counts=rng.poisson(np.clip(counts, 1.0, None)).astype(float),
                bin_width=bin_width,
                t0_bin=0,
            )
        )
    return Run(
        run_number=run_number,
        histograms=histograms,
        metadata={"field": 110.0},
        grouping={
            "groups": {gid: [detector] for detector, gid in enumerate(group_phases, 1)},
            "group_names": {gid: name for gid, (name, _) in group_phases.items()},
            "forward_group": group_ids["F"],
            "backward_group": group_ids["B"],
            "first_good_bin": 0,
            "last_good_bin": n - 1,
            "deadtime_correction": False,
        },
    )


def _reconstruction_datasets(run=None):
    run = _tf_run() if run is None else run
    config = MaxEntConfig(
        n_spectrum_points=128,
        f_min_mhz=0.5,
        f_max_mhz=3.0,
        auto_window=False,
        outer_cycles=4,
        inner_iterations=4,
        fit_phases=False,
        group_phase_degrees={1: 0.0, 2: 180.0},
    )
    maxent_input = build_maxent_input(run, config)
    result = run_cycles(maxent_input, config)
    recon = reconstruct_group_signals(maxent_input, result.state)
    return build_maxent_reconstruction_datasets(recon, run)


@pytest.mark.parametrize("group_count", [1, 2])
def test_maxent_reconstruction_heading_tracks_run_groups_and_view(qapp, group_count):
    from PySide6.QtCore import Qt

    from asymmetry.core.simulate import reduce_run_to_dataset
    from asymmetry.gui.mainwindow import MainWindow
    from tests._qt_helpers import wait_for

    window = MainWindow()
    dataset = reduce_run_to_dataset(_tf_run())
    other = reduce_run_to_dataset(_tf_run(8))
    browser = window._data_browser
    browser.add_dataset(dataset)
    browser.add_dataset(other)
    browser.select_runs({dataset.run_number, other.run_number})
    window._on_dataset_selected(dataset.run_number)
    buttons = window._domain_buttons_by_token
    time_title = window._plot_panel._header_title_label
    frequency = window._frequency_plot_panel
    fft_heading = "Fourier spectrum — 2 runs overlaid"
    window._plot_panel.set_overlay_enabled(False)
    frequency.set_overlay_enabled(True)
    buttons["frequency"].click()
    wait_for(lambda: frequency._header_title_label.text() == fft_heading, qapp, timeout_s=20)

    buttons["maxent"].click()
    panel = window._maxent_panel
    panel._points_spin.setValue(64)
    if group_count == 1:
        panel._group_table.item(1, 0).setCheckState(Qt.CheckState.Unchecked)
    window._on_compute_maxent(1)
    wait_for(lambda: not window._maxent_active, qapp, timeout_s=20)

    panel._show_reconstruction_check.click()
    assert window._plot_workspace.active_view() == "reconstruction"
    group_word = "group" if group_count == 1 else "groups"
    reconstruction_heading = (
        f"MaxEnt reconstruction — run {dataset.run_number} · {group_count} detector {group_word}"
    )
    assert time_title.text() == reconstruction_heading
    assert len(window._plot_panel._figure.axes) == 2 * group_count
    panel._combine_reconstruction_check.click()
    assert time_title.text() == reconstruction_heading
    assert len(window._plot_panel._figure.axes) == 2

    buttons["frequency"].click()
    assert window._plot_workspace.active_view() == "frequency"
    assert frequency._header_title_label.text() == fft_heading

    buttons["fb_asymmetry"].click()
    window._plot_panel.set_overlay_enabled(True, emit_signal=True)
    assert time_title.text() == "Time-domain F-B asymmetry — 2 runs highlighted"


@pytest.mark.parametrize("target", ["cached run", "uncached run", "group header"])
def test_browser_selection_updates_maxent_reconstruction_source(qapp, target):
    from asymmetry.core.representation import RepresentationType
    from asymmetry.core.simulate import reduce_run_to_dataset
    from asymmetry.gui.mainwindow import MainWindow

    window = MainWindow()
    browser = window._data_browser
    for number in (7, 8, 9):
        run = _tf_run(number)
        browser.add_dataset(reduce_run_to_dataset(run))
        if number != 9:
            representation = window._project_model.ensure_dataset(number).ensure(
                RepresentationType.TIME_MAXENT_RECON
            )
            representation.cache_datasets(_reconstruction_datasets(run))
    group = browser.create_data_group([8, 9], name="Related runs")
    browser.select_runs({8})
    combine = window._maxent_panel._combine_reconstruction_check
    combine.setChecked(True)
    browser.select_runs({7})
    combine.setChecked(False)
    show = window._maxent_panel._show_reconstruction_check
    workspace = window._plot_workspace
    title = window._plot_panel._header_title_label
    show.click()
    assert workspace.active_view() == "reconstruction"
    assert title.text() == "MaxEnt reconstruction — run 7 · 2 detector groups"

    if target == "uncached run":
        browser.select_runs({9})
        assert not workspace.is_view_enabled("reconstruction")
        assert workspace.active_view() == "fb_asymmetry"
        assert not show.isChecked()
        assert title.text() == "Time-domain F-B asymmetry — 9"
    else:
        if target == "group header":
            browser._table.selectRow(0)
            assert browser.get_selected_group_ids() == [group]
        else:
            browser.select_runs({8})
        assert workspace.active_view() == "reconstruction"
        assert title.text() == "MaxEnt reconstruction — run 8 · 2 detector groups"
        assert window._current_dataset.run_number == 8
        assert show.isChecked()
        assert combine.isChecked()
        assert len(window._plot_panel._figure.axes) == 2


@pytest.mark.parametrize("overlay", [False, True], ids=["single-trace", "overlay"])
@pytest.mark.parametrize("group_first", [False, True], ids=["from-maxent", "from-group"])
def test_group_header_reconstruction_and_actions_use_same_run(
    qapp, monkeypatch, group_first, overlay
):
    from pathlib import Path
    from types import SimpleNamespace

    from PySide6.QtWidgets import QFileDialog

    from asymmetry.core.representation import RepresentationType
    from asymmetry.core.simulate import reduce_run_to_dataset
    from asymmetry.gui.mainwindow import MainWindow

    window = MainWindow()
    browser = window._data_browser
    panel = window._maxent_panel
    for number in (7, 8, 9):
        run = _tf_run(number)
        browser.add_dataset(reduce_run_to_dataset(run))
        if number != 9:
            representation = window._project_model.ensure_dataset(number).ensure(
                RepresentationType.TIME_MAXENT_RECON
            )
            representation.cache_datasets(_reconstruction_datasets(run))
            window._maxent_result_by_run[number] = (None, MaxEntConfig())
    group = browser.create_data_group([8, 9], name="Related runs")
    browser.select_runs({8})
    panel._combine_reconstruction_check.setChecked(True)
    panel._points_spin.setValue(64)
    browser.select_runs({7})
    panel._combine_reconstruction_check.setChecked(False)
    panel._points_spin.setValue(128)
    window._plot_panel.set_overlay_enabled(overlay, emit_signal=True)

    maxent = window._domain_buttons_by_token["maxent"]
    if group_first:
        browser._table.selectRow(0)
        maxent.click()
    else:
        maxent.click()
        assert window._current_dataset.run_number == 7
        browser._table.selectRow(0)
    assert window._plot_workspace.active_view() == "maxent"
    assert browser.get_selected_group_ids() == [group]

    panel._show_reconstruction_check.click()
    assert window._plot_workspace.active_view() == "reconstruction"
    assert (
        window._plot_panel._header_title_label.text()
        == "MaxEnt reconstruction — run 8 · 2 detector groups"
    )
    assert window._current_dataset.run_number == 8
    assert panel._show_reconstruction_check.isChecked()
    assert panel._combine_reconstruction_check.isChecked()
    assert panel._points_spin.value() == 64
    assert len(window._plot_panel._figure.axes) == 2

    exported = []
    monkeypatch.setattr(
        QFileDialog,
        "getSaveFileName",
        lambda _parent, _title, suggested, _filter: (
            exported.append(Path(suggested).name) or "",
            "",
        ),
    )
    panel._export_spectrum_btn.click()
    assert exported == ["maxent_8.txt"]

    phases = []
    monkeypatch.setattr(
        window,
        "_multi_group_fit_window",
        SimpleNamespace(grouped_simulate_seed_for_run=phases.append),
    )
    panel._use_fitted_phases_btn.click()
    assert phases == [8]

    launched = []
    monkeypatch.setattr(window, "_launch_maxent_worker", lambda **request: launched.append(request))
    panel._cycle_one_btn.click()
    (request,) = launched
    assert request["run_number"] == request["run"].run_number == 8
    assert request["config"].n_spectrum_points == 64


def test_non_overlay_maxent_follows_the_displayed_run_in_multi_selection(qapp):
    from asymmetry.core.representation import RepresentationType
    from asymmetry.core.simulate import reduce_run_to_dataset
    from asymmetry.gui.mainwindow import MainWindow

    window = MainWindow()
    browser = window._data_browser
    panel = window._maxent_panel
    for number in (7, 8, 9):
        run = _tf_run(number)
        browser.add_dataset(reduce_run_to_dataset(run))
        representation = window._project_model.ensure_dataset(number).ensure(
            RepresentationType.TIME_MAXENT_RECON
        )
        representation.cache_datasets(_reconstruction_datasets(run))
        browser.select_runs({number})
        panel._points_spin.setValue(64 if number == 8 else 128)
        panel._combine_reconstruction_check.setChecked(number == 8)
    window._plot_panel.set_overlay_enabled(False, emit_signal=True)
    browser.select_runs({7})
    window._domain_buttons_by_token["maxent"].click()
    panel._show_reconstruction_check.click()
    assert window._plot_workspace.active_view() == "reconstruction"
    assert window._current_dataset.run_number == 7

    row = next(
        row
        for row in range(browser._table.rowCount())
        if browser._table.item(row, 0).data(browser._GROUP_ROLE) == 8
    )
    browser._table.setCurrentCell(row, 0)
    browser.select_runs({7})
    browser.select_runs({8, 9})
    assert window._plot_workspace.active_view() == "reconstruction"
    assert window._current_dataset.run_number == 8
    assert (
        window._plot_panel._header_title_label.text()
        == "MaxEnt reconstruction — run 8 · 2 detector groups"
    )
    assert panel._points_spin.value() == 64
    assert panel._combine_reconstruction_check.isChecked()
    assert len(window._plot_panel._figure.axes) == 2

    window._domain_buttons_by_token["fb_asymmetry"].click()
    assert window._plot_panel._header_title_label.text() == "Time-domain F-B asymmetry — 8"


def test_plot_panel_renders_reconstruction_with_residual_strips(qapp: QApplication) -> None:
    panel = PlotPanel()
    try:
        if not getattr(panel, "_has_mpl", False):
            pytest.skip("matplotlib not available")
        datasets = _reconstruction_datasets()
        panel.plot_maxent_reconstruction(datasets)
        # One main axis + one residual strip per group.
        assert len(panel._figure.axes) == 2 * len(datasets)
    finally:
        panel.close()
        panel.deleteLater()


def test_plot_panel_renders_combined_reconstruction_on_one_axis(qapp: QApplication) -> None:
    panel = PlotPanel()
    try:
        if not getattr(panel, "_has_mpl", False):
            pytest.skip("matplotlib not available")
        datasets = _reconstruction_datasets()
        assert len(datasets) >= 2  # the combined layout only earns its keep here
        panel.plot_maxent_reconstruction(datasets, combined=True)
        # Combined: exactly one main axis + one shared residuals strip, whatever
        # the group count — distinct from the per-group stack (2·n axes).
        assert len(panel._figure.axes) == 2
    finally:
        panel.close()
        panel.deleteLater()


@pytest.mark.parametrize("combined", [False, True])
def test_reconstruction_survives_a_redraw(qapp: QApplication, combined: bool) -> None:
    """A reconstruction layout must be rebuilt, not replaced, by a redraw.

    Every limit change now re-renders through ``_redraw_current_view``, so the
    panel remembers which reconstruction layout is on screen and re-plots it;
    otherwise a typed limit or an Auto click would collapse the
    data+model+residual stack into a plain dataset plot.
    """
    panel = PlotPanel()
    try:
        if not getattr(panel, "_has_mpl", False):
            pytest.skip("matplotlib not available")
        datasets = _reconstruction_datasets()
        panel.plot_maxent_reconstruction(datasets, combined=combined)
        expected_axes = 2 if combined else 2 * len(datasets)
        assert len(panel._figure.axes) == expected_axes

        # Typing a limit re-renders; the layout must come back intact.
        panel._x_min.setValue(0.5)
        panel._x_max.setValue(4.0)
        panel._on_x_limit_field_edited()
        qapp.processEvents()
        assert len(panel._figure.axes) == expected_axes

        # As must clicking Auto X.
        panel._auto_x_btn.click()
        qapp.processEvents()
        assert len(panel._figure.axes) == expected_axes
    finally:
        panel.close()
        panel.deleteLater()


@pytest.mark.parametrize("combined", [False, True])
def test_reconstruction_axes_join_the_limit_policy(qapp: QApplication, combined: bool) -> None:
    """MaxEnt panes resolve x and one y each through the shared policy.

    The reconstruction views used to bypass the limit fields entirely; they now
    supply their own bounds from the plotted arrays and are held or auto'd like
    any other pane.
    """
    panel = PlotPanel()
    try:
        if not getattr(panel, "_has_mpl", False):
            pytest.skip("matplotlib not available")
        datasets = _reconstruction_datasets()
        panel.plot_maxent_reconstruction(datasets, combined=combined)

        # Every main reconstruction axis has a held y under its own id …
        for axis_key, ax in panel._subplot_axes_by_polarization.items():
            held = panel._limits.held(panel._y_axis_id(axis_key))
            assert held is not None
            assert ax.get_ylim() == pytest.approx(held)
        # … and the shared x is mirrored into the fields.
        held_x = panel._limits.held("x")
        assert held_x is not None
        assert panel._x_min.value() == pytest.approx(held_x[0], abs=1e-3)
        assert panel._x_max.value() == pytest.approx(held_x[1], abs=1e-3)

        # A typed x holds across a re-plot of the same reconstruction.
        panel._x_min.setValue(0.5)
        panel._x_max.setValue(4.0)
        panel._on_x_limit_field_edited()
        panel.plot_maxent_reconstruction(datasets, combined=combined)
        assert panel._x_min.value() == pytest.approx(0.5)
        assert panel._x_max.value() == pytest.approx(4.0)
    finally:
        panel.close()
        panel.deleteLater()


def test_maxent_panel_combined_reconstruction_toggle_round_trips_and_signals(
    qapp: QApplication,
) -> None:
    panel = MaxEntPanel()
    try:
        assert panel.reconstruction_combined() is False
        assert panel.get_state()["reconstruction_combined"] is False

        received: list[bool] = []
        panel.reconstruction_layout_changed.connect(received.append)
        panel._combine_reconstruction_check.setChecked(True)
        assert received == [True]
        assert panel.reconstruction_combined() is True
        assert panel.get_state()["reconstruction_combined"] is True

        # restore_state must not re-emit; a missing key defaults OFF.
        received.clear()
        panel.restore_state({"reconstruction_combined": False})
        assert panel.reconstruction_combined() is False
        panel.restore_state({})
        assert panel.reconstruction_combined() is False
        assert received == []
    finally:
        panel.close()
        panel.deleteLater()


def test_maxent_panel_reconstruction_toggle_round_trips_and_signals(qapp: QApplication) -> None:
    panel = MaxEntPanel()
    try:
        assert panel.get_state()["show_reconstruction"] is False
        assert panel.show_reconstruction_enabled() is False

        received: list[bool] = []
        panel.reconstruction_toggled.connect(received.append)
        panel._show_reconstruction_check.setChecked(True)
        assert received == [True]
        assert panel.get_state()["show_reconstruction"] is True

        # restore_state and set_show_reconstruction must not re-emit the signal.
        received.clear()
        panel.restore_state({"show_reconstruction": False})
        assert panel.show_reconstruction_enabled() is False
        # A state dict missing the key must default OFF (matches init/to_dict),
        # not silently flip the overlay on.
        panel.restore_state({})
        assert panel.show_reconstruction_enabled() is False
        panel.set_show_reconstruction(True)
        assert panel.show_reconstruction_enabled() is True
        assert received == []
    finally:
        panel.close()
        panel.deleteLater()


def test_maxent_panel_pulse_and_exclusion_controls_round_trip(qapp: QApplication) -> None:
    panel = MaxEntPanel()
    try:
        panel.restore_state(
            {
                "pulse_mode": "double",
                "pulse_half_width_us": 0.08,
                "pulse_separation_us": 0.324,
                "exclude_t_min_us": 1.5,
                "exclude_t_max_us": 2.5,
            }
        )
        state = panel.get_state()
        assert state["pulse_mode"] == "double"
        assert state["pulse_half_width_us"] == pytest.approx(0.08)
        assert state["pulse_separation_us"] == pytest.approx(0.324)
        assert state["exclude_t_min_us"] == pytest.approx(1.5)
        assert state["exclude_t_max_us"] == pytest.approx(2.5)
        # These flow straight into a MaxEntConfig.
        config = panel.maxent_config(cycles=1)
        assert config.pulse_mode == "double"
        assert config.exclude_t_min_us == pytest.approx(1.5)
    finally:
        panel.close()
        panel.deleteLater()


def test_maxent_panel_mode_specbg_and_phase_exchange(qapp: QApplication) -> None:
    panel = MaxEntPanel()
    try:
        # Mode + SpecBG round-trip; SpecBG only enabled in ZF/LF mode.
        assert panel.mode() == "general"
        assert panel._specbg_group.isEnabled() is False
        panel.restore_state(
            {
                "mode": "zf_lf",
                "specbg_enabled": True,
                "specbg_gaussian_width_mhz": 0.2,
                "specbg_lorentzian_fraction": 0.3,
            }
        )
        assert panel.mode() == "zf_lf"
        assert panel._specbg_group.isEnabled() is True
        state = panel.get_state()
        assert state["mode"] == "zf_lf"
        assert state["specbg_enabled"] is True
        assert state["specbg_gaussian_width_mhz"] == pytest.approx(0.2)
        assert state["specbg_lorentzian_fraction"] == pytest.approx(0.3)

        # apply_phase_table updates only matching rows.
        panel.set_group_definitions({1: "F", 2: "B"}, {1: 0.0, 2: 0.0}, {1: True, 2: True})
        updated = panel.apply_phase_table({1: 12.5, 2: 192.5})
        assert updated == 2
        assert panel.group_phase_table()[1] == pytest.approx(12.5)
        assert panel.group_phase_table()[2] == pytest.approx(192.5)

        # The exchange/export actions exist as signals the main window wires.
        for name in (
            "use_fitted_phases_requested",
            "send_phases_to_fit_requested",
            "fit_deadtime_requested",
            "apply_deadtime_requested",
            "export_spectrum_requested",
            "export_log_requested",
        ):
            assert hasattr(panel, name)
    finally:
        panel.close()
        panel.deleteLater()


def test_frequency_plot_panel_offers_tesla_axis(qapp: QApplication) -> None:
    panel = PlotPanel(domain="frequency")
    try:
        if not getattr(panel, "_has_mpl", False) or not hasattr(panel, "_frequency_x_unit_combo"):
            pytest.skip("frequency plot panel unavailable")
        units = [
            panel._frequency_x_unit_combo.itemData(i)
            for i in range(panel._frequency_x_unit_combo.count())
        ]
        assert units == ["frequency_mhz", "field_gauss", "field_tesla"]
        # In Tesla mode a 135.538817 MHz line maps to 1 T (γ_μ/2π).
        panel._current_frequency_x_unit = "field_tesla"
        converted = panel._convert_frequency_axis_for_display(np.array([135.538817]))
        assert float(converted[0]) == pytest.approx(1.0)
        assert panel._display_x_label() == "Field (T)"
    finally:
        panel.close()
        panel.deleteLater()


def test_plot_workspace_exposes_reconstruction_as_time_view(qapp: QApplication) -> None:
    workspace = PlotWorkspacePanel(time_panel=QWidget(), frequency_panel=QWidget())
    try:
        assert "reconstruction" in workspace._VIEW_TOKENS
        workspace.set_available_views(["fb_asymmetry", "groups", "reconstruction", "maxent"])
        assert workspace.is_view_enabled("reconstruction")
        workspace.set_active_view("groups")
        workspace.set_active_view("reconstruction")
        assert workspace.active_view() == "reconstruction"
        # It is a time-domain view (renders on the time panel), not a freq view.
        assert workspace.active_domain() == "time"
        # The diagnostic overlay must NOT become the time-view fallback: a switch
        # back to the time domain lands on real data (the last primary view).
        workspace.set_active_view("frequency")
        workspace.set_active_domain("time")
        assert workspace.active_view() == "groups"
    finally:
        workspace.close()
        workspace.deleteLater()


def test_multi_group_fit_window_exposes_phase_exchange_methods(qapp: QApplication) -> None:
    # Regression: the MaxEnt phase-exchange handlers target
    # self._multi_group_fit_window, so both methods must live there (they are
    # defined on the grouped tabs, not on FitPanel).
    from asymmetry.gui.windows.multi_group_fit_window import MultiGroupFitWindow

    window = MultiGroupFitWindow(None)
    try:
        assert hasattr(window, "grouped_simulate_seed_for_run")
        assert hasattr(window, "update_grouped_phase_seed")
        # No grouped fit cached → update returns False, not an exception.
        assert window.update_grouped_phase_seed(999, {1: 0.0}) is False
    finally:
        window.close()
        window.deleteLater()


@pytest.mark.parametrize("text", ["0", "", "nan", "-0.05"])
def test_panel_keeps_invalid_active_width_for_request_diagnosis(qapp, text):
    from asymmetry.core.maxent import build_maxent_input
    from asymmetry.core.maxent.pulse import PulseRequestError
    from asymmetry.gui.panels.maxent_panel import MaxEntPanel
    from tests.core.test_maxent_pulse import _single_line_run

    panel = MaxEntPanel()
    panel.set_group_definitions({1: "F", 2: "B"})
    panel._pulse_mode_combo.setCurrentIndex(1)
    panel._pulse_half_width_edit.setText(text)
    with pytest.raises(PulseRequestError, match="half.width"):
        build_maxent_input(_single_line_run(), panel.maxent_config(cycles=1))


@pytest.mark.parametrize(
    "state",
    [
        {"pulse_mode": "single", "pulse_half_width_us": None},
        {"pulse_mode": "single", "pulse_half_width_us": "bad"},
        {"pulse_mode": "unsupported"},
    ],
)
def test_restore_keeps_unresolved_pulse_request_editable(qapp, state):
    from asymmetry.core.maxent import PulseRequestError
    from tests.core.test_maxent_pulse import _single_line_run

    panel = MaxEntPanel()
    panel.set_group_definitions({1: "F", 2: "B"})
    panel.restore_state(state)
    with pytest.raises(PulseRequestError):
        build_maxent_input(_single_line_run(), panel.maxent_config(cycles=1))


def test_real_maxent_worker_reports_invalid_request_then_accepts_ignore(qapp):
    from asymmetry.core.simulate import reduce_run_to_dataset
    from asymmetry.gui.mainwindow import MainWindow
    from tests._qt_helpers import wait_for

    window = MainWindow()
    dataset = reduce_run_to_dataset(_tf_run())
    window._data_browser.add_dataset(dataset)
    window._on_dataset_selected(dataset.run_number)
    window._on_domain_button_clicked("maxent")
    panel = window._maxent_panel
    panel._pulse_mode_combo.setCurrentIndex(2)
    panel._pulse_half_width_edit.setText("0")
    window._on_compute_maxent(1)
    wait_for(lambda: not window._maxent_active, qapp, timeout_s=20)
    assert "half-width must be positive and finite" in panel._action_footer._status_label.text()
    assert dataset.run_number not in window._maxent_result_by_run
    panel._pulse_mode_combo.setCurrentIndex(0)
    window._on_compute_maxent(1)
    wait_for(lambda: not window._maxent_active, qapp, timeout_s=20)
    result, _config = window._maxent_result_by_run[dataset.run_number]
    assert result.metadata["pulse_response"] == {"mode": "ignore"}
    assert panel._pulse_half_width_edit.text() == "0"


def test_resumed_maxent_worker_reports_neutral_plateau(qapp, monkeypatch):
    from asymmetry.core.maxent import engine
    from asymmetry.core.representation import RepresentationType
    from asymmetry.core.simulate import reduce_run_to_dataset
    from asymmetry.gui.mainwindow import MainWindow
    from tests._qt_helpers import wait_for

    window = MainWindow()
    dataset = reduce_run_to_dataset(_tf_run())
    window._data_browser.add_dataset(dataset)
    window._on_dataset_selected(dataset.run_number)
    window._on_domain_button_clicked("maxent")
    panel = window._maxent_panel
    panel._points_spin.setValue(64)
    window._on_compute_maxent(6)
    wait_for(lambda: not window._maxent_active, qapp, timeout_s=20)
    previous, _ = window._maxent_result_by_run[dataset.run_number]
    residual_payload = engine._residual_payload

    def slight_rise(state, *args, **kwargs):
        predictions, objective, n_obs = residual_payload(state, *args, **kwargs)
        if state.cycle == 6:
            return predictions, previous.diagnostics.chi2[-1] * 1.002, n_obs
        return predictions, objective, n_obs

    monkeypatch.setattr(engine, "_residual_payload", slight_rise)
    window._on_compute_maxent(5)
    wait_for(lambda: not window._maxent_active, qapp, timeout_s=20)

    message = (
        f"MaxEnt for run {dataset.run_number} stopped at the χ² plateau (cycle 7). "
        "Retained cycle 6."
    )
    assert panel._action_footer._status_label.text() == message
    assert panel._diagnostics_label.text().startswith("Cycle 6;")
    assert window.statusBar().currentMessage() == message
    spectrum = window._project_model.representation(
        dataset.run_number, RepresentationType.FREQ_MAXENT
    )
    assert spectrum.result_metadata["cycles"] == 6
    assert spectrum.result_metadata["stopping_cycle"] == 7
    assert spectrum.result_metadata["stop_reason"] == "plateau"
    assert spectrum.result_metadata["stop_evidence"] == {
        "previous_chi2": previous.diagnostics.chi2[-1],
        "attempted_chi2": previous.diagnostics.chi2[-1] * 1.002,
    }
    assert spectrum.maxent_config()["outer_cycles"] == 6
    assert spectrum.maxent_config()["exact_cycles"] is True
    reconstruction = window._project_model.representation(
        dataset.run_number, RepresentationType.TIME_MAXENT_RECON
    )
    assert reconstruction.maxent_config()["outer_cycles"] == 6
    assert reconstruction.maxent_config()["exact_cycles"] is True
    assert reconstruction.result_metadata["maxent_chi2"] == previous.diagnostics.chi2[-1]
    assert previous.stop_reason == "max_cycles"


@pytest.mark.parametrize("fail", [False, True])
def test_new_maxent_result_replaces_only_reconstruction_payload(qapp, monkeypatch, fail):
    from asymmetry.core import computation
    from asymmetry.core.representation import RepresentationType
    from asymmetry.core.representation.base import FitSlot
    from asymmetry.core.simulate import reduce_run_to_dataset
    from asymmetry.gui import mainwindow
    from tests._qt_helpers import wait_for

    window = mainwindow.MainWindow()
    dataset = reduce_run_to_dataset(_tf_run())
    number = int(dataset.run_number)
    window._data_browser.add_dataset(dataset)
    window._on_dataset_selected(number)
    window._on_domain_button_clicked("maxent")
    panel = window._maxent_panel
    panel._points_spin.setValue(64)
    window._on_compute_maxent(1)
    wait_for(lambda: not window._maxent_active, qapp, timeout_s=20)
    panel._show_reconstruction_check.setChecked(True)
    assert window._plot_workspace.active_view() == "reconstruction"
    previous_payload = window._maxent_reconstruction_datasets(number)
    assert previous_payload
    representation = window._project_model.representation(
        number, RepresentationType.TIME_MAXENT_RECON
    )
    fit = FitSlot(result={"parameters": {"amplitude": 0.25}}, label="Saved fit")
    representation.fit = fit
    assert representation.fit is fit
    representation.trend_state["user_setting"] = "saved trend"

    def fail_overlay(*args, **kwargs):
        raise RuntimeError("unavailable overlay")

    if fail:
        monkeypatch.setattr(mainwindow, "reconstruct_group_signals", fail_overlay)
    window._on_compute_maxent(1)
    wait_for(lambda: not window._maxent_active, qapp, timeout_s=20)
    current, _ = window._maxent_result_by_run[number]
    assert current.state.cycle == 2
    assert (
        window._project_model.representation(number, RepresentationType.TIME_MAXENT_RECON)
        is representation
    )
    assert representation.fit is fit
    assert representation.trend_state == {"user_setting": "saved trend"}

    assert representation.maxent_config()["outer_cycles"] == 2
    assert representation.maxent_config()["exact_cycles"] is True
    if fail:
        assert representation.result_metadata == {}
        assert representation.datasets() == []
        assert window._plot_workspace.active_view() == "maxent"
        assert not window._plot_workspace.is_view_enabled("reconstruction")
        assert not panel.show_reconstruction_enabled()
        assert "Time-domain reconstruction unavailable." in window.statusBar().currentMessage()
        monkeypatch.setattr(computation, "COMPUTATION_REVISION", "overlay-retry")
        retry = representation.ensure_computed(dataset.run, replace_history=False)
        assert retry and retry[0] is not previous_payload[0]
        assert representation.result_metadata["computation_revision"] == "overlay-retry"
        assert retry[0].computation_revision == "overlay-retry"
        assert sum(curve.metadata["maxent_group_chi2"] for curve in retry) == pytest.approx(
            current.metadata["maxent_chi2"]
        )
    else:
        assert representation.datasets() and representation.primary is not previous_payload[0]
        assert window._plot_workspace.active_view() == "reconstruction"
        assert window._plot_workspace.is_view_enabled("reconstruction")
        assert panel.show_reconstruction_enabled()

    assert representation.result_metadata["cycles"] == 2
    assert representation.result_metadata["maxent_chi2"] == current.metadata["maxent_chi2"]


def test_phase_exchange_uses_the_active_run_reconstruction(qapp: QApplication) -> None:
    from asymmetry.core.simulate import reduce_run_to_dataset
    from asymmetry.gui.mainwindow import MainWindow
    from tests._qt_helpers import wait_for

    window = MainWindow()
    panel = window._maxent_panel
    fit_window = window._multi_group_fit_window
    groups = {2: ("F", 25.0), 5: ("R", 115.0), 9: ("B", 205.0), 12: ("L", 295.0)}
    fitted_degrees = {12: 10.0, 9: -20.0, 5: 35.0, 2: 50.0}
    fitted_radians = {gid: np.deg2rad(value) for gid, value in fitted_degrees.items()}
    for run_number in (7, 8):
        dataset = reduce_run_to_dataset(_tf_run(run_number, groups))
        window._data_browser.add_dataset(dataset)
        fit_window._single_fit_tab._grouped_simulate_seed[run_number] = {
            "specs": [
                {"group_id": gid, "relative_phase": value} for gid, value in fitted_radians.items()
            ]
        }

    def fit_phases(run_number: int) -> dict[int, float]:
        seed = fit_window.grouped_simulate_seed_for_run(run_number)
        return {spec["group_id"]: spec["relative_phase"] for spec in seed["specs"]}

    window._on_dataset_selected(7)
    window._on_domain_button_clicked("maxent")
    panel._points_spin.setValue(128)
    assert panel._auto_phase_seed_check.isChecked()
    panel._cycle_one_btn.click()
    wait_for(lambda: not window._maxent_active, qapp, timeout_s=20)
    state = window._maxent_state_by_run[7]
    assert state.phases.keys() == fitted_degrees.keys()
    reconstructed_radians = {gid: np.deg2rad(value) for gid, value in state.phases.items()}
    assert all(abs(value) > 0.1 for value in reconstructed_radians.values())
    assert panel.group_phase_table() == dict.fromkeys(fitted_degrees, 0.0)

    panel._send_phases_to_fit_btn.click()
    assert fit_phases(7) == pytest.approx(reconstructed_radians)
    assert panel._phase_provenance_label.text().startswith("Phases sent to grouped fit")

    assert fit_window.update_grouped_phase_seed(7, fitted_radians)
    panel._group_table.item(0, 2).setText("42")
    panel._send_phases_to_fit_btn.click()
    assert fit_phases(7) == pytest.approx(reconstructed_radians)
    assert panel.group_phase_table()[2] == 42.0
    panel._use_fitted_phases_btn.click()
    assert panel.group_phase_table() == pytest.approx(state.phases, abs=5e-4)

    window._on_dataset_selected(8)
    panel._use_fitted_phases_btn.click()
    assert panel.group_phase_table() == pytest.approx(fitted_degrees)
    assert not panel._auto_phase_seed_check.isChecked()
    assert fit_phases(8) == pytest.approx(fitted_radians)
    panel._group_table.item(0, 2).setText("42")
    panel._send_phases_to_fit_btn.click()
    message = "Reconstruct MaxEnt for this run before sending phases."
    assert panel._action_footer._status_label.text() == message
    assert window.statusBar().currentMessage() == message
    assert fit_phases(8) == pytest.approx(fitted_radians)
    assert fit_phases(7) == pytest.approx(reconstructed_radians)


def test_phase_exchange_retains_completed_phases_during_cancelled_resume(
    qapp: QApplication, monkeypatch: pytest.MonkeyPatch
) -> None:
    from asymmetry.core.simulate import reduce_run_to_dataset
    from asymmetry.gui import mainwindow
    from tests._qt_helpers import wait_for

    window = mainwindow.MainWindow()
    dataset = reduce_run_to_dataset(_tf_run())
    window._data_browser.add_dataset(dataset)
    window._on_dataset_selected(dataset.run_number)
    window._on_domain_button_clicked("maxent")
    panel = window._maxent_panel
    panel._points_spin.setValue(128)
    fit_tab = window._multi_group_fit_window._single_fit_tab
    spec = {"group_id": 1, "relative_phase": 0.0}
    fit_tab._grouped_simulate_seed[dataset.run_number] = {"specs": [spec]}

    panel._cycle_one_btn.click()
    wait_for(lambda: not window._maxent_active, qapp, timeout_s=20)
    original = window._maxent_state_by_run[dataset.run_number]
    original_phase = original.phases[1]

    mutated, release = Event(), Event()

    def interruptible_resume(*args, state, cancel_callback, **kwargs):
        state.phases[1] += 90.0
        mutated.set()
        assert release.wait(10)
        assert cancel_callback()
        raise mainwindow.MaxEntCancelledError("cancelled")

    with monkeypatch.context() as patch:
        patch.setattr(mainwindow, "maxent", interruptible_resume)
        panel._cycle_one_btn.click()
        try:
            wait_for(mutated.is_set, qapp)
            panel._send_phases_to_fit_btn.click()
            assert spec["relative_phase"] == pytest.approx(np.deg2rad(original_phase))
        finally:
            panel._cancel_btn.click()
            release.set()
            wait_for(lambda: not window._maxent_active, qapp)

    assert window.statusBar().currentMessage() == "MaxEnt calculation cancelled."
    panel._send_phases_to_fit_btn.click()
    assert spec["relative_phase"] == pytest.approx(np.deg2rad(original_phase))
    assert window._maxent_state_by_run[dataset.run_number] is original

    panel._cycle_one_btn.click()
    wait_for(lambda: not window._maxent_active, qapp, timeout_s=20)
    published = window._maxent_state_by_run[dataset.run_number]
    assert published.cycle == original.cycle + 1
    assert original.phases[1] == original_phase
    panel._send_phases_to_fit_btn.click()
    assert spec["relative_phase"] == pytest.approx(np.deg2rad(published.phases[1]))

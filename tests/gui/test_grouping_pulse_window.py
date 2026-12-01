"""Grouping publishes the selected pulse warning from the current preview."""

import threading
from dataclasses import replace

import numpy as np
import pytest

pytestmark = pytest.mark.gui
pytest.importorskip("PySide6")

from PySide6.QtCore import Qt  # noqa: E402
from PySide6.QtTest import QTest  # noqa: E402
from PySide6.QtWidgets import QMessageBox  # noqa: E402

from asymmetry.core.data.combine import combine_runs  # noqa: E402
from asymmetry.core.io.periods import combine_mapped_periods, select_period  # noqa: E402
from asymmetry.core.transform import grouping as grouping_module  # noqa: E402
from asymmetry.core.transform.t0 import find_t0_for_run  # noqa: E402
from asymmetry.gui.windows.grouping import preview_pane as preview_module  # noqa: E402
from asymmetry.gui.windows.grouping.dialog import GroupingDialog  # noqa: E402
from tests.gui.test_grouping_dialog import (  # noqa: E402
    _set_good_window_mode,
    _t0_line_dataset,
    _verdict_menu_entries,
    _wait_for_t0_detection,
    _wait_until,
)


def _pulse_dataset(*, anchors=(10, 10), peaks=(14, 14), scales=(1, 1), run_number=4700):
    dataset = _t0_line_dataset(
        run_number=run_number, t0_bins=anchors, peaks=peaks, n_bins=64, t_good_offset=6
    )
    dataset.run.metadata["source_pulsed"] = True
    dataset.metadata["source_pulsed"] = True
    for hist, peak, scale in zip(dataset.run.histograms, peaks, scales, strict=True):
        hist.counts[peak - 7 : peak + 1] = [20, 85, 170, 250, 315, 380, 450, 500]
        hist.counts[peak + 1 :] = np.linspace(470, 325, hist.n_bins - peak - 1)
        hist.counts *= scale
    return dataset


@pytest.fixture
def pulsed_grouping(qapp):
    dataset = _pulse_dataset()
    dialog = GroupingDialog([dataset])
    try:
        _wait_for_t0_detection(dialog)
        _wait_until(dialog._apply_btn.isEnabled)
        _set_good_window_mode(dialog, "manual")
        _wait_until(dialog._apply_btn.isEnabled)
        yield dialog
    finally:
        dialog._clear_dirty()
        dialog.close()


def _pulse_warnings(dialog: GroupingDialog) -> list[str]:
    return [
        message for message in _verdict_menu_entries(dialog) if "inside the muon pulse" in message
    ]


def test_edit_and_apply_sum_the_selected_pulse_on_the_preview_worker(
    pulsed_grouping: GroupingDialog, monkeypatch: pytest.MonkeyPatch
) -> None:
    real_sum = grouping_module.sum_aligned_counts
    gui_thread = threading.get_ident()
    union_sum_threads: list[int] = []

    def record_sum(histograms, indices, alignment, **options):
        if tuple(indices) == (0, 1):
            union_sum_threads.append(threading.get_ident())
        return real_sum(histograms, indices, alignment, **options)

    monkeypatch.setattr(grouping_module, "sum_aligned_counts", record_sum)
    dialog = pulsed_grouping
    dialog._t_good_offset_spin.setValue(1)
    _wait_until(dialog._apply_btn.isEnabled)
    expected = "First good bin 11 is inside the muon pulse (peak at bin 14)"
    assert _pulse_warnings(dialog) == [expected]

    dialog._apply_btn.click()

    assert dialog.result() == GroupingDialog.DialogCode.Accepted
    assert expected in dialog.t0_apply_warnings
    assert union_sum_threads and gui_thread not in union_sum_threads


def test_superseded_preview_cannot_publish_its_pulse_warning(
    pulsed_grouping: GroupingDialog, monkeypatch: pytest.MonkeyPatch
) -> None:
    dialog = pulsed_grouping
    pane = dialog._preview_pane
    real_reduce = preview_module._run_reduction
    old_finished, allow_old = threading.Event(), threading.Event()
    current_started, allow_current = threading.Event(), threading.Event()

    def hold_previews(worker, request):
        if not old_finished.is_set():
            result = real_reduce(worker, request)
            old_finished.set()
            assert allow_old.wait(10)
            return result
        current_started.set()
        assert allow_current.wait(10)
        return real_reduce(worker, request)

    monkeypatch.setattr(preview_module, "_run_reduction", hold_previews)
    try:
        dialog._t_good_offset_spin.setValue(1)
        pane.flush()
        _wait_until(old_finished.is_set)
        dialog._t_good_offset_spin.setValue(2)
        pane.flush()
        allow_old.set()
        _wait_until(current_started.is_set)

        assert not dialog._apply_btn.isEnabled()
        assert _pulse_warnings(dialog) == []

        allow_current.set()
        _wait_until(dialog._apply_btn.isEnabled)
        assert _pulse_warnings(dialog) == [
            "First good bin 12 is inside the muon pulse (peak at bin 14)"
        ]
    finally:
        allow_old.set()
        allow_current.set()


def test_pulse_alignment_error_uses_the_incomplete_preview(
    pulsed_grouping: GroupingDialog, monkeypatch: pytest.MonkeyPatch
) -> None:
    real_alignment = grouping_module.resolve_alignment
    message = "Selected channels have empty observed support."

    def fail_union_alignment(histograms, *groups, **options):
        if len(groups) == 1 and tuple(groups[0]) == (0, 1):
            raise ValueError(message)
        return real_alignment(histograms, *groups, **options)

    monkeypatch.setattr(grouping_module, "resolve_alignment", fail_union_alignment)
    dialog = pulsed_grouping
    pane = dialog._preview_pane
    dialog._t_good_offset_spin.setValue(1)
    pane.flush()
    _wait_until(lambda: not pane._in_flight and pane._pending is None)

    assert message in pane._incomplete_banner.text()
    assert _pulse_warnings(dialog) == []
    assert not dialog._apply_btn.isEnabled()


@pytest.mark.parametrize("held_green", [False, True])
def test_pulse_warning_uses_the_selected_acquisitions_effective_anchors(qapp, held_green):
    if held_green:
        red = _pulse_dataset()
        green = _pulse_dataset(anchors=(12, 12), peaks=(17, 27), scales=(20, 1), run_number=4701)
        red.run.grouping["period_histograms"] = [red.run.histograms, green.run.histograms]
        dataset, file_bin, peak = red, 12, 27
    else:
        dataset, file_bin, peak = _pulse_dataset(peaks=(14, 24), scales=(20, 1)), 10, 24
    dialog = GroupingDialog([dataset])
    try:
        if held_green:
            dialog._set_period_mode("green")
        dialog._t0_mode_combo.setCurrentIndex(dialog._t0_mode_combo.findData("auto_detect"))
        _wait_for_t0_detection(dialog)
        _set_good_window_mode(dialog, "manual")
        dialog._t_good_offset_spin.setValue(3)
        _wait_until(dialog._apply_btn.isEnabled)
        assert dialog._t0_detected_label.text().startswith(f"File: bin {file_bin} ·")
        assert dialog._t0_spin.value() == peak - 4
        expected = f"First good bin {peak - 1} is inside the muon pulse (peak at bin {peak})"
        assert _pulse_warnings(dialog) == [expected]
        dialog._apply_btn.click()
        assert expected in dialog.t0_apply_warnings
    finally:
        dialog._clear_dirty()
        dialog.close()


@pytest.mark.parametrize("mode", ["green", "green_minus_red", "green_plus_red", "cached"])
def test_pulse_warning_requires_one_acquired_clock(qapp, mode):
    if mode == "cached":
        dataset = _pulse_dataset()
        dataset.run.grouping["period_reduced"] = [(dataset.time, dataset.asymmetry, dataset.error)]
    else:
        periods = [_pulse_dataset(run_number=4700 + i) for i in range(3)]
        dataset = combine_mapped_periods(periods, {1: "red", 2: "green", 3: "green"})
    dialog = GroupingDialog([dataset])
    try:
        if mode != "cached":
            dialog._set_period_mode(mode)
            run = dialog._t0_preview_run()
            dialog._t0_search_cache[dialog._t0_cache_key()] = find_t0_for_run(
                run.histograms, pulsed=True
            )
        assert dialog._preview_pulse_check() is None
        dialog._t0_search_cache.clear()
        assert dialog._preview_timing_searches(automatic=False) == {}
        assert dialog._preview_timing_searches(automatic=True) is None
    finally:
        dialog._clear_dirty()
        dialog.close()


@pytest.mark.parametrize("period", [1, 2])
@pytest.mark.parametrize("matching_target", [True, False])
def test_extracted_unit_acquisition_requires_the_selected_target(qapp, period, matching_target):
    red = _pulse_dataset()
    green = _pulse_dataset(anchors=(14, 14), peaks=(18, 18), run_number=4701)
    dataset = select_period(combine_mapped_periods([red, green], {1: "red", 2: "green"}), period)
    dialog = GroupingDialog([dataset])
    try:
        dialog._set_period_mode(("red", "green")[period - 1 if matching_target else 2 - period])
        _wait_for_t0_detection(dialog)
        check = dialog._preview_pulse_check()
        if matching_target:
            assert check is not None
            assert np.argmax(check.histograms[0].counts) == (14, 18)[period - 1]
        else:
            assert check is None
            dialog._t0_search_cache.clear()
            assert dialog._preview_timing_searches(automatic=False) == {}
    finally:
        dialog._clear_dirty()
        dialog.close()


@pytest.mark.parametrize("coefficient", [0.5, -1.0])
def test_weighted_acquisition_has_no_pulse_grid(qapp, coefficient):
    red, green = _pulse_dataset(), _pulse_dataset(run_number=4701)
    dataset = combine_mapped_periods([red, green], {1: "red", 2: "green"})
    dataset.run.grouping["constituent_coefficients"] = (1.0, coefficient)
    dialog = GroupingDialog([dataset])
    try:
        dialog._set_period_mode("green")
        _wait_for_t0_detection(dialog)
        assert dialog._preview_pulse_check() is None
        dialog._t0_search_cache.clear()
        assert dialog._preview_timing_searches(automatic=False) == {}
    finally:
        dialog._clear_dirty()
        dialog.close()


def test_combined_run_with_one_active_acquisition_has_no_pulse_grid(qapp):
    first, second = _pulse_dataset(), _pulse_dataset(run_number=4701)
    run = combine_runs([first.run, second.run], scales=[0, 1], run_number=4702)
    dialog = GroupingDialog([replace(first, run=run, metadata=run.metadata)])
    try:
        _wait_for_t0_detection(dialog)
        assert dialog._preview_pulse_check() is None
        dialog._t0_search_cache.clear()
        assert dialog._preview_timing_searches(automatic=False) == {}
    finally:
        dialog._clear_dirty()
        dialog.close()


@pytest.mark.parametrize(("override", "typed"), [(True, False), (False, False), (False, True)])
def test_scope_switch_retains_valid_edits_after_invalid_exclusion_text(qapp, override, typed):
    first = _pulse_dataset(anchors=(10, 10, 20), peaks=(14, 14, 24), scales=(1, 1, 1))
    if not typed:
        first.run.grouping["excluded_detectors"] = [3]
    second = _pulse_dataset(
        anchors=(10, 10, 20), peaks=(14, 14, 24), scales=(1, 1, 1), run_number=4701
    )
    dialog = GroupingDialog(
        [first, second], selected_run_number=4700, overridden_run_numbers=[4700] if override else []
    )
    try:
        _wait_until(lambda: dialog._preview_pane.corrections_complete)
        if typed:
            assert dialog._exclude_edit.text() == ""
            QTest.keyClick(dialog._exclude_edit, Qt.Key.Key_3)
        assert dialog._exclude_edit.text() == "3"
        dialog._alpha_spin.setValue(1.2)
        dialog._bunch_spin.setValue(2)
        dialog._t0_mode_combo.setCurrentIndex(dialog._t0_mode_combo.findData("manual"))
        dialog._t0_spin.setValue(12)
        assert dialog._current_t0_policy().offset_bins == 2
        dialog._exclude_edit.end(False)
        QTest.keyClick(dialog._exclude_edit, Qt.Key.Key_X)
        assert not dialog._apply_btn.isEnabled()
        dialog._scope_panel.set_current_run(4701)
        _wait_until(dialog._apply_btn.isEnabled)
        dialog._apply_btn.click()
        assert dialog.result() == GroupingDialog.DialogCode.Accepted
        result = dialog.get_profile_result()
        if override:
            edited = result["override_edits"][4700]
            assert edited["alpha"] == 1.2
            assert edited["bunching_factor"] == 2
            assert edited["excluded_detectors"] == [3]
            assert edited["t0_policy"]["offset_bins"] == 2
        else:
            assert result["profile"].binning.factor == 2
            assert result["profile"].excluded_detectors == [3]
            assert result["profile"].t0_policy.offset_bins == 2
    finally:
        dialog._clear_dirty()
        dialog.close()


def test_invalid_exclusions_reject_an_inflight_pulse_preview_without_a_modal(
    pulsed_grouping: GroupingDialog, monkeypatch: pytest.MonkeyPatch
):
    dialog = pulsed_grouping
    pane = dialog._preview_pane
    real_reduce = preview_module._run_reduction
    computed, release = threading.Event(), threading.Event()
    modals: list[str] = []

    def hold_result(worker, request):
        result = real_reduce(worker, request)
        computed.set()
        assert release.wait(10)
        return result

    monkeypatch.setattr(preview_module, "_run_reduction", hold_result)
    monkeypatch.setattr(
        QMessageBox, "warning", lambda _owner, title, _message: modals.append(title)
    )
    try:
        dialog._t_good_offset_spin.setValue(1)
        pane.flush()
        _wait_until(computed.is_set)
        QTest.keyClick(dialog._exclude_edit, Qt.Key.Key_X)
        release.set()
        _wait_until(lambda: not pane._in_flight and pane._pending is None)
        assert modals == []
        assert pane._incomplete_banner.text()
        assert _pulse_warnings(dialog) == []
        assert not dialog._apply_btn.isEnabled()
    finally:
        release.set()

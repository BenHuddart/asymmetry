"""Tests for the Grouping dialog's always-on t0 summary line, verdicts, and manual offset."""

from __future__ import annotations

import pytest

pytestmark = [pytest.mark.gui, pytest.mark.styled]
pytest.importorskip("PySide6")

from PySide6.QtWidgets import QApplication  # noqa: E402

from asymmetry.core.transform.t0 import T0Assessment  # noqa: E402
from asymmetry.gui.styles import tokens  # noqa: E402
from asymmetry.gui.windows.grouping_dialog import GroupingDialog  # noqa: E402
from tests.gui.test_grouping_dialog import (  # noqa: E402
    _t0_line_dataset,
    _verdict_menu_entries,
    _wait_for_t0_detection,
    _wait_until,
)


def test_t0_line_is_identical_in_every_mode_on_the_same_run(qapp: QApplication) -> None:
    """The file/detected/median-Δ line says the same thing whatever the mode is."""
    dialog = GroupingDialog([_t0_line_dataset()])
    _wait_for_t0_detection(dialog)
    baseline = dialog._t0_detected_label.text()
    assert baseline == "File bin 10 · Detected bin 10 · Median Δ +0"
    assert "Method: prompt peak · spread 0 bins" in dialog._t0_detected_label.toolTip()

    texts = {}
    for mode in ("from_file", "manual", "auto_detect"):
        dialog._set_t0_mode_combo(mode)
        dialog._on_t0_mode_changed()
        texts[mode] = dialog._t0_detected_label.text()

    assert set(texts.values()) == {baseline}


def test_t0_line_carries_no_verdict_messages(qapp: QApplication) -> None:
    """The line carries file/detected/median-Δ only; verdict messages live in the button."""
    dialog = GroupingDialog([_t0_line_dataset(t0_bins=(10, 10), peaks=(2, 2))])
    _wait_for_t0_detection(dialog)

    text = dialog._t0_detected_label.text()
    assert text == "File bin 10 · Detected bin 2 · Median Δ -8"
    assert not dialog._t0_detected_label.wordWrap()


def test_t0_verdict_button_is_hidden_for_a_clean_run(qapp: QApplication) -> None:
    dialog = GroupingDialog([_t0_line_dataset()])
    dialog.show()
    _wait_for_t0_detection(dialog)

    assert dialog._current_t0_verdict().level == "ok"
    assert not dialog._t0_verdict_button.isVisible()
    assert _verdict_menu_entries(dialog) == []
    dialog.close()


def test_t0_verdict_button_carries_the_messages_as_tooltip_and_menu(
    qapp: QApplication,
) -> None:
    # File t0 = 10, prompt peak at bin 2: Δ = −8, well past the 2-bin continuous
    # tolerance, and the good window now opens before the detected t0.
    dialog = GroupingDialog([_t0_line_dataset(t0_bins=(10, 10), peaks=(2, 2))])
    dialog.show()
    _wait_for_t0_detection(dialog)

    assert dialog._t0_verdict_button.isVisible()
    assert dialog._t0_verdict_button.text() == "⚠"
    assert tokens.WARN in dialog._t0_verdict_button.styleSheet()
    entries = _verdict_menu_entries(dialog)
    assert (
        "Detected t0 is bin 2, file t0 is bin 10 — further apart than the 2-bin tolerance"
        in entries
    )
    assert dialog._t0_verdict_button.toolTip() == "\n".join(entries)
    # Statements, not commands: every entry reads but does nothing.
    assert all(not action.isEnabled() for action in dialog._t0_verdict_menu.actions())
    dialog.close()


def test_verdict_button_reserves_its_width_when_hidden(qapp: QApplication) -> None:
    """The button's size policy bakes its width into the construction-time floor.

    ``_grouping_scroll.setMinimumWidth`` is captured once at construction from
    ``minimumSizeHint()`` while the verdict button starts hidden. Qt excludes a
    hidden widget from a layout's minimum unless its size policy retains it, so
    without ``retainSizeWhenHidden`` a later warn/error verdict showing the
    button would grow the row's true minimum past that frozen floor.
    """
    dialog = GroupingDialog([_t0_line_dataset()])
    dialog.show()
    _wait_for_t0_detection(dialog)

    assert dialog._t0_verdict_button.sizePolicy().retainSizeWhenHidden()
    assert not dialog._t0_verdict_button.isVisible()
    hidden_width = dialog._grouping_scroll.widget().minimumSizeHint().width()

    dialog._refresh_t0_verdict_button(
        T0Assessment(level="warn", delta_bins=5, messages=("x",), outlier_detectors=())
    )

    assert dialog._t0_verdict_button.isVisible()
    shown_width = dialog._grouping_scroll.widget().minimumSizeHint().width()
    assert shown_width == hidden_width
    dialog.close()


def test_grouping_column_does_not_scroll_when_a_verdict_appears(qapp: QApplication) -> None:
    """The reserved footprint holds even at the dialog's own tightest width.

    Resizing to ``minimumSizeHint()`` is the width at which a construction-time
    minimum that excluded the hidden verdict button would first show up as a
    horizontal scrollbar once the button appears.
    """
    dialog = GroupingDialog([_t0_line_dataset(t0_bins=(10, 10), peaks=(2, 2))])
    dialog.resize(dialog.minimumSizeHint())
    dialog.show()
    _wait_for_t0_detection(dialog)
    QApplication.processEvents()

    assert dialog._current_t0_verdict().level == "warn"
    assert dialog._t0_verdict_button.isVisible()
    assert dialog._grouping_scroll.horizontalScrollBar().maximum() == 0
    dialog.close()


def test_t0_verdict_button_is_tinted_by_severity(qapp: QApplication) -> None:
    dialog = GroupingDialog([_t0_line_dataset(t0_source="missing")])
    dialog.show()
    _wait_for_t0_detection(dialog)

    assert dialog._t0_detected_label.text() == "File none · Detected bin 10"
    assert dialog._t0_verdict_button.isVisible()
    assert tokens.ERROR in dialog._t0_verdict_button.styleSheet()
    assert _verdict_menu_entries(dialog) == [
        "No time zero in the file header; selected channels require their own estimates"
    ]
    dialog.close()


def test_t0_line_reports_a_header_conflict_as_a_warning(qapp: QApplication) -> None:
    dialog = GroupingDialog([_t0_line_dataset(t0_source="conflict")])
    _wait_for_t0_detection(dialog)

    assert _verdict_menu_entries(dialog) == ["Header time_zero disagrees with t0_bin; using t0_bin"]
    assert dialog._t0_detected_label.pen_color().name() == tokens.WARN


def test_t0_line_warns_when_the_detected_t0_is_beyond_tolerance(qapp: QApplication) -> None:
    # File t0 = 10, prompt peak at bin 2: Δ = −8, well past the 2-bin continuous
    # tolerance, and both detectors are their own outliers.
    dialog = GroupingDialog([_t0_line_dataset(t0_bins=(10, 10), peaks=(2, 2))])
    _wait_for_t0_detection(dialog)

    text = dialog._t0_detected_label.text()
    assert text == "File bin 10 · Detected bin 2 · Median Δ -8"
    assert "Method: prompt peak · spread 0 bins" in dialog._t0_detected_label.toolTip()
    entries = _verdict_menu_entries(dialog)
    assert (
        "Detected t0 is bin 2, file t0 is bin 10 — further apart than the 2-bin tolerance"
        in entries
    )
    assert dialog._t0_detected_label.pen_color().name() == tokens.WARN


def test_t0_line_names_only_the_detector_that_disagrees_with_the_others(
    qapp: QApplication,
) -> None:
    # Detector 2's peak sits 8 bins from its own file t0 while 1 and 3 are clean,
    # so only detector 2 disagrees with the run's shift.
    dialog = GroupingDialog([_t0_line_dataset(t0_bins=(10, 10, 10), peaks=(10, 2, 10))])
    _wait_for_t0_detection(dialog)

    assert (
        "Detectors 2 disagree with the other detectors' t0 shift by more than 2 bins"
        in _verdict_menu_entries(dialog)
    )
    assert dialog._current_t0_verdict().outlier_detectors == (2,)


def test_t0_verdict_warns_when_the_good_window_opens_on_the_detected_t0(
    qapp: QApplication,
) -> None:
    """An analysis window that starts on t0 includes the prompt peak."""
    dialog = GroupingDialog([_t0_line_dataset(t_good_offset=0)])
    _wait_for_t0_detection(dialog)

    assert "First good bin 10 is at or before the detected t0 (bin 10)" in _verdict_menu_entries(
        dialog
    )


def test_apply_records_the_t0_warning_and_still_succeeds(qapp: QApplication) -> None:
    dialog = GroupingDialog([_t0_line_dataset(t0_bins=(10, 10), peaks=(2, 2))])
    _wait_for_t0_detection(dialog)
    _wait_until(lambda: dialog._preview_pane.corrections_complete)
    dialog._on_apply()

    assert dialog.result() == GroupingDialog.DialogCode.Accepted
    assert any("further apart than the 2-bin tolerance" in m for m in dialog.t0_apply_warnings)


def test_apply_records_no_t0_warning_for_a_clean_run(qapp: QApplication) -> None:
    dialog = GroupingDialog([_t0_line_dataset()])
    _wait_for_t0_detection(dialog)
    _wait_until(lambda: dialog._preview_pane.corrections_complete)
    dialog._on_apply()

    assert dialog.t0_apply_warnings == []


def test_manual_t0_offset_follows_the_preview_run_file_t0(qapp: QApplication) -> None:
    """The stored value is an offset; the spin shows each run's absolute bin."""
    ds_a = _t0_line_dataset(run_number=4701, t0_bins=(10, 10), peaks=(10, 10))
    ds_b = _t0_line_dataset(run_number=4702, t0_bins=(4, 4), peaks=(4, 4))
    dialog = GroupingDialog([ds_a, ds_b], selected_run_number=4701)
    dialog._set_t0_mode_combo("manual")
    dialog._on_t0_mode_changed()

    dialog._t0_spin.setValue(13)  # run 4701's file t0 is 10 → offset +3
    dialog._sync_draft_from_form()
    assert dialog._draft.t0_policy.offset_bins == 3

    dialog._scope_panel.set_current_run(4702)

    # Same offset, re-resolved against run 4702's file t0 of 4.
    assert dialog._draft.t0_policy.offset_bins == 3
    assert dialog._t0_spin.value() == 7


def test_find_t0_stores_the_offset_from_the_file_value(qapp: QApplication) -> None:
    # File t0 = 10, prompt peak at bin 6 → Find fills bin 6, i.e. offset −4.
    dialog = GroupingDialog([_t0_line_dataset(t0_bins=(10, 10), peaks=(6, 6))])
    dialog._set_t0_mode_combo("manual")
    dialog._on_t0_mode_changed()

    _wait_for_t0_detection(dialog)
    dialog._on_find_t0()

    assert dialog._t0_spin.value() == 6
    dialog._sync_draft_from_form()
    assert dialog._draft.t0_policy.offset_bins == -4


def test_t0_line_and_verdict_agree_on_the_index_base(qapp: QApplication) -> None:
    """A 1-based run must not read ``File bin 11 … file t0 is bin 10``.

    The line's ``File``/``Detected`` parts are written in the run's display
    base; the verdict messages come from core, so core has to use the same base
    (it reads ``bin_index_base`` off the grouping).
    """
    dialog = GroupingDialog([_t0_line_dataset(t0_bins=(10, 10), peaks=(2, 2), bin_index_base=1)])
    _wait_for_t0_detection(dialog)

    text = dialog._t0_detected_label.text()
    assert dialog._bin_index_base() == 1
    assert text == "File bin 11 · Detected bin 3 · Median Δ -8"
    assert "Method: prompt peak · spread 0 bins" in dialog._t0_detected_label.toolTip()
    assert (
        "Detected t0 is bin 3, file t0 is bin 11 — further apart than the 2-bin tolerance"
        in _verdict_menu_entries(dialog)
    )
    # The spin (also base-adjusted) shows the same file bin the sentence names.
    assert dialog._t0_spin.value() == 11

"""Tests for the unified selection-driven editing model in the grouping window.

The scope-panel selection is the selector: the run selected there is previewed
and edited, and the editing target follows the run's status. Selecting an
inheriting run edits the profile draft; selecting an overridden run edits that
run's own override draft (seeded once from its stored payload). Override drafts
accumulate — switching selection never prompts — and Apply commits everything
dirty: the profile plus each edited override. The only guard is closing the
window with uncommitted changes.
"""

from __future__ import annotations

import numpy as np
import pytest

from asymmetry.core.data.dataset import Histogram, MuonDataset, Run
from tests.gui.test_grouping_preview_pane import _wait_until

pytestmark = [pytest.mark.gui]

pytest.importorskip("PySide6")
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QMessageBox

from asymmetry.gui.mainwindow import MainWindow
from asymmetry.gui.windows.grouping_dialog import GroupingDialog


def _dataset(run_number: int, *, instrument: str = "MuSR", alpha: float = 1.0) -> MuonDataset:
    h1 = Histogram(counts=np.full(4, 100.0), bin_width=0.01)
    h2 = Histogram(counts=np.full(4, 50.0), bin_width=0.01)
    run = Run(
        run_number=run_number,
        histograms=[h1, h2],
        metadata={"run_number": run_number, "title": f"{instrument} {run_number}"},
        grouping={
            "groups": {1: [1], 2: [2]},
            "forward_group": 1,
            "backward_group": 2,
            "alpha": alpha,
            "first_good_bin": 0,
            "last_good_bin": 3,
            "instrument": instrument,
        },
    )
    t = np.array([0.0, 0.01, 0.02, 0.03])
    return MuonDataset(
        time=t,
        asymmetry=np.zeros_like(t),
        error=np.full_like(t, 0.01),
        metadata={"run_number": run_number},
        run=run,
    )


def _dialog(overridden: list[int], *, selected: int | None = None) -> GroupingDialog:
    ds_a = _dataset(1, alpha=1.0)
    ds_b = _dataset(2, alpha=2.0)
    return GroupingDialog(
        [ds_a, ds_b],
        overridden_run_numbers=overridden,
        selected_run_number=selected,
    )


def _select_run(dialog: GroupingDialog, run_number: int) -> None:
    """Select *run_number* in the scope panel (the window's selector)."""
    dialog._scope_panel.set_current_run(int(run_number))


def test_selecting_overridden_run_switches_editing_target(qapp: QApplication) -> None:
    """Selecting an overridden run makes it the editing target (no profile edit)."""
    dialog = _dialog(overridden=[2], selected=1)
    assert dialog._editing_target() == "profile"

    _select_run(dialog, 2)

    assert dialog._editing_target() == 2
    # The editing-target strip reflects the override (warning-tinted text).
    assert "override for run 2" in dialog._editing_strip.text()
    assert "this run only" in dialog._editing_strip.text()
    # No modal state: the profile + instrument switchers stay enabled.
    assert dialog._profile_combo.isEnabled() is True
    assert dialog._instrument_combo.isEnabled() is True


def test_override_form_seeds_from_run_grouping(qapp: QApplication) -> None:
    """The override form seeds from the run's own grouping payload (its alpha)."""
    dialog = _dialog(overridden=[2], selected=1)
    _select_run(dialog, 2)
    # Run 2 was built with alpha=2.0; the form reflects the override, not the profile.
    assert dialog._alpha_spin.value() == pytest.approx(2.0)


def test_edits_do_not_leak_into_profile_draft(qapp: QApplication) -> None:
    """Editing an overridden run leaves the profile draft's settings untouched."""
    dialog = _dialog(overridden=[2], selected=1)
    alpha_before = dialog._draft.alpha_policy.value

    _select_run(dialog, 2)
    dialog._alpha_spin.setValue(3.5)
    dialog._sync_draft_from_form()

    # The override edit (alpha=3.5) went to the override draft, not the profile.
    assert dialog._override_drafts[2]["alpha"] == pytest.approx(3.5)
    assert dialog._draft.alpha_policy.value == pytest.approx(alpha_before)
    assert dialog._draft.alpha_policy.value != pytest.approx(3.5)


def test_apply_writes_only_the_overridden_run(qapp: QApplication) -> None:
    """Apply returns override_edits for the edited run and no broadcast to it."""
    dialog = _dialog(overridden=[2], selected=1)
    _select_run(dialog, 2)
    dialog._alpha_spin.setValue(3.5)
    _wait_until(lambda: dialog._preview_pane.corrections_complete)
    dialog._on_apply()

    grouping_result = dialog.get_grouping_result()
    profile_result = dialog.get_profile_result()

    assert grouping_result["run_numbers"] == []
    assert set(profile_result["override_edits"].keys()) == {2}
    assert profile_result["override_edits"][2]["alpha"] == pytest.approx(3.5)
    assert 1 not in profile_result["override_edits"]


def test_switching_selection_never_prompts_and_accumulates(qapp: QApplication) -> None:
    """Switching selection keeps each target's draft — no prompt, edits accumulate."""
    dialog = _dialog(overridden=[1, 2], selected=1)

    _select_run(dialog, 1)
    dialog._alpha_spin.setValue(1.25)
    # Switching to run 2 must not prompt (monkeypatch would blow up if it did).
    _select_run(dialog, 2)
    dialog._alpha_spin.setValue(2.75)
    # Back to run 1: its in-progress override draft is restored, not the file.
    _select_run(dialog, 1)
    assert dialog._alpha_spin.value() == pytest.approx(1.25)
    _select_run(dialog, 2)
    assert dialog._alpha_spin.value() == pytest.approx(2.75)


def test_apply_commits_all_dirty_overrides(qapp: QApplication) -> None:
    """Apply commits every dirty override alongside the profile in one pass."""
    dialog = _dialog(overridden=[1, 2], selected=1)
    _select_run(dialog, 1)
    dialog._alpha_spin.setValue(1.25)
    _select_run(dialog, 2)
    dialog._alpha_spin.setValue(2.75)
    _wait_until(lambda: dialog._preview_pane.corrections_complete)
    dialog._on_apply()

    edits = dialog.get_profile_result()["override_edits"]
    assert set(edits.keys()) == {1, 2}
    assert edits[1]["alpha"] == pytest.approx(1.25)
    assert edits[2]["alpha"] == pytest.approx(2.75)


def test_apply_label_shows_override_blast_radius(qapp: QApplication) -> None:
    """The Apply button names the pending override count when overrides are dirty."""
    dialog = _dialog(overridden=[1, 2], selected=1)
    assert dialog._apply_btn.text() == "Apply"
    _select_run(dialog, 1)
    dialog._alpha_spin.setValue(1.25)
    assert dialog._apply_btn.text() == "Apply (1 override)"
    _select_run(dialog, 2)
    dialog._alpha_spin.setValue(2.75)
    assert dialog._apply_btn.text() == "Apply (2 overrides)"


def test_editing_strip_accent_for_inheriting_run(qapp: QApplication) -> None:
    """Selecting an inheriting run shows the accent profile strip."""
    dialog = _dialog(overridden=[2], selected=1)
    _select_run(dialog, 1)
    assert dialog._editing_target() == "profile"
    assert "Editing profile" in dialog._editing_strip.text()
    assert "applies to" in dialog._editing_strip.text()


def test_close_guard_lists_profile_and_overrides(qapp: QApplication, monkeypatch) -> None:
    """The close guard names the profile and every dirty override that would be lost."""
    dialog = _dialog(overridden=[2], selected=1)
    # Dirty the profile (inheriting run) and an override.
    _select_run(dialog, 1)
    dialog._alpha_spin.setValue(1.9)
    _select_run(dialog, 2)
    dialog._alpha_spin.setValue(3.5)

    captured = {}

    def _question(_parent, _title, text, *_a, **_k):
        captured["text"] = text
        return QMessageBox.StandardButton.Cancel

    monkeypatch.setattr(QMessageBox, "question", staticmethod(_question))
    dialog.reject()  # consults the guard; cancel keeps the window open
    assert "profile" in captured["text"]
    assert "run 2" in captured["text"] or "runs 2" in captured["text"]


def test_close_guard_clean_when_nothing_dirty(qapp: QApplication) -> None:
    """No prompt when neither the profile nor any override has edits."""
    dialog = _dialog(overridden=[2], selected=1)
    # Guard returns True immediately without a QMessageBox.
    assert dialog._guard_discard() is True


def test_release_selected_run_flips_to_fresh_override_draft(qapp: QApplication) -> None:
    """Releasing the selected run flips its target to an override seeded from effect."""
    dialog = _dialog(overridden=[], selected=1)
    _select_run(dialog, 1)
    assert dialog._editing_target() == "profile"

    # Release run 1 through the scope panel, then fire the change signal.
    dialog._scope_panel.set_released(1, True)
    dialog._on_scope_changed()

    assert dialog._editing_target() == 1
    # The override draft is seeded from run 1's current effective settings.
    assert dialog._alpha_spin.value() == pytest.approx(1.0)


def test_reattach_dirty_override_confirms_then_discards(qapp: QApplication, monkeypatch) -> None:
    """Reattaching a run with a dirty override draft confirms, then drops it."""
    dialog = _dialog(overridden=[2], selected=2)
    _select_run(dialog, 2)
    dialog._alpha_spin.setValue(3.5)
    assert 2 in dialog._override_dirty_runs

    # Cancel the discard: the reattach is undone, run 2 stays overridden + dirty.
    monkeypatch.setattr(
        QMessageBox,
        "question",
        staticmethod(lambda *a, **k: QMessageBox.StandardButton.Cancel),
    )
    dialog._scope_panel.set_released(2, False)
    dialog._on_scope_changed()
    assert 2 in dialog._scope_panel.released_run_numbers()
    assert 2 in dialog._override_dirty_runs

    # Accept the discard: the override draft is dropped, run 2 inherits again.
    monkeypatch.setattr(
        QMessageBox,
        "question",
        staticmethod(lambda *a, **k: QMessageBox.StandardButton.Discard),
    )
    dialog._scope_panel.set_released(2, False)
    dialog._on_scope_changed()
    assert 2 not in dialog._scope_panel.released_run_numbers()
    assert 2 not in dialog._override_drafts


def test_open_directly_on_overridden_run_edits_that_run(qapp: QApplication) -> None:
    """Opening on an already-overridden run edits that run's override from the start."""
    dialog = _dialog(overridden=[2], selected=2)
    assert dialog._editing_target() == 2
    assert dialog._alpha_spin.value() == pytest.approx(2.0)


def test_profile_change_on_overridden_run_selects_inheriting_first(qapp: QApplication) -> None:
    """Changing the profile while an overridden run is selected first picks inheriting."""
    dialog = _dialog(overridden=[2], selected=2)
    assert dialog._editing_target() == 2

    # The rule (invoked by the profile/instrument combos) switches selection to
    # the inheriting run 1 first, so a profile edit has a valid target.
    assert dialog._select_inheriting_run_before_profile_change() is True
    assert dialog._editing_target() == "profile"
    assert dialog._current_run == 1


def test_profile_change_blocked_when_all_released(qapp: QApplication) -> None:
    """With every run released there is no inheriting target, so the rule refuses."""
    dialog = _dialog(overridden=[1, 2], selected=2)
    assert dialog._select_inheriting_run_before_profile_change() is False


# --------------------------------------------------------------------------- #
# Multi-profile assignment model (schema v17, M2)
# --------------------------------------------------------------------------- #

from asymmetry.core.project.profiles import (
    T0Policy,  # noqa: E402
    profile_fingerprint_for_run,
    profile_from_payload,
)


def _two_profile_dialog(
    assigned: dict[int, str] | None = None,
    *,
    overridden: list[int] | None = None,
    selected: int | None = 1,
) -> GroupingDialog:
    """A dialog over two runs with stored profiles 'Sample A' (default) + 'Sample B'."""
    ds_a = _dataset(1, alpha=1.0)
    ds_b = _dataset(2, alpha=2.0)
    fingerprint = profile_fingerprint_for_run(ds_a.run)
    prof_a = profile_from_payload(dict(ds_a.run.grouping), "Sample A", fingerprint, active=True)
    prof_b = profile_from_payload(dict(ds_b.run.grouping), "Sample B", fingerprint, active=False)
    return GroupingDialog(
        [ds_a, ds_b],
        profiles=[prof_a, prof_b],
        overridden_run_numbers=list(overridden or []),
        assigned_profiles=dict(assigned or {}),
        selected_run_number=selected,
    )


def test_runs_without_assignment_follow_the_default_profile(qapp: QApplication) -> None:
    """Unassigned runs resolve to the default profile; Apply covers them all."""
    dialog = _two_profile_dialog()
    assert dialog._draft_name == "Sample A"  # editor opens on the default
    result = dialog.get_grouping_result()
    assert set(result["run_numbers"]) == {1, 2}
    profile_result = dialog.get_profile_result()
    assert profile_result["assignments"] == {1: "Sample A", 2: "Sample A"}
    assert profile_result["newly_assigned"] == {}
    assert profile_result["default_profile"] == "Sample A"


def test_editor_opens_on_the_selected_runs_profile(qapp: QApplication) -> None:
    """Opening on a run assigned off the default edits that run's profile."""
    dialog = _two_profile_dialog({2: "Sample B"}, selected=2)
    assert dialog._draft_name == "Sample B"
    assert dialog._profile_combo.currentData() == "Sample B"
    assert dialog._alpha_spin.value() == pytest.approx(2.0)
    result = dialog.get_grouping_result()
    assert set(result["run_numbers"]) == {2}
    # Opening on another profile never moves the ★ default.
    assert dialog.get_profile_result()["default_profile"] == "Sample A"


def test_run_assigned_elsewhere_is_excluded_from_profile_apply(qapp: QApplication) -> None:
    """A run assigned to another profile is not an Apply target of this one."""
    dialog = _two_profile_dialog({2: "Sample B"})
    result = dialog.get_grouping_result()
    assert set(result["run_numbers"]) == {1}
    profile_result = dialog.get_profile_result()
    assert profile_result["assignments"] == {1: "Sample A", 2: "Sample B"}
    # The editing strip counts only the followers of the edited profile.
    assert "applies to 1 run" in dialog._editing_strip.text()


def test_stale_assignment_falls_back_to_default(qapp: QApplication) -> None:
    """An assignment naming a missing profile resolves to the default."""
    dialog = _two_profile_dialog({2: "Ghost"})
    profile_result = dialog.get_profile_result()
    assert profile_result["assignments"][2] == "Sample A"


def test_assign_runs_moves_between_profiles(qapp: QApplication) -> None:
    """Assigning a run re-scopes Apply and reports the change."""
    dialog = _two_profile_dialog()
    dialog._scope_panel.assign_runs([2], "Sample B")

    assert set(dialog.get_grouping_result()["run_numbers"]) == {1}
    profile_result = dialog.get_profile_result()
    assert profile_result["newly_assigned"] == {2: "Sample B"}
    assert profile_result["assignments"][2] == "Sample B"


def test_assignments_survive_switching_the_edited_profile(qapp: QApplication) -> None:
    """Assign to B, then switch the combo to edit B: the assignment holds."""
    dialog = _two_profile_dialog()
    dialog._scope_panel.assign_runs([2], "Sample B")

    assert dialog._load_stored_profile_into_draft("Sample B")
    assert dialog._draft_name == "Sample B"
    # The session assignment survived the repopulate; Apply now targets run 2.
    assert set(dialog.get_grouping_result()["run_numbers"]) == {2}
    assert dialog.get_profile_result()["newly_assigned"] == {2: "Sample B"}


def test_preview_cue_names_the_governing_profile(qapp: QApplication) -> None:
    """Previewing a run that follows another profile is cued in the strip."""
    dialog = _two_profile_dialog({2: "Sample B"})
    dialog._scope_panel.set_current_run(2)
    assert "preview run follows Sample B" in dialog._editing_strip.text()


def test_default_checkbox_moves_the_default(qapp: QApplication) -> None:
    """Checking 'Default for new runs' on another profile moves the star."""
    dialog = _two_profile_dialog()
    assert dialog._default_check.isChecked()  # editing the default profile
    assert not dialog._default_check.isEnabled()  # locked while default

    dialog._load_stored_profile_into_draft("Sample B")
    assert not dialog._default_check.isChecked()
    assert dialog._default_check.isEnabled()

    dialog._default_check.setChecked(True)
    profile_result = dialog.get_profile_result()
    assert profile_result["default_profile"] == "Sample B"
    # The combo star follows the pending default.
    labels = [dialog._profile_combo.itemText(i) for i in range(dialog._profile_combo.count())]
    assert "★ Sample B" in labels


def test_rename_is_first_class_and_moves_references(
    qapp: QApplication, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Renaming a stored profile records renamed_from and rewrites the maps."""
    from PySide6.QtWidgets import QInputDialog

    dialog = _two_profile_dialog()
    monkeypatch.setattr(QInputDialog, "getText", staticmethod(lambda *a, **k: ("Sample A2", True)))
    dialog._on_rename_profile()

    assert dialog._draft_name == "Sample A2"
    profile_result = dialog.get_profile_result()
    assert profile_result["renamed_from"] == "Sample A"
    assert profile_result["profile"].name == "Sample A2"
    # Every run that followed the old name now names the new one.
    assert profile_result["assignments"] == {1: "Sample A2", 2: "Sample A2"}
    assert profile_result["newly_assigned"] == {}  # a rename is not a reassignment
    assert profile_result["default_profile"] == "Sample A2"


def test_rename_rejects_an_existing_name(
    qapp: QApplication, monkeypatch: pytest.MonkeyPatch
) -> None:
    from PySide6.QtWidgets import QInputDialog, QMessageBox

    dialog = _two_profile_dialog()
    monkeypatch.setattr(QInputDialog, "getText", staticmethod(lambda *a, **k: ("Sample B", True)))
    warnings: list[str] = []
    monkeypatch.setattr(QMessageBox, "warning", staticmethod(lambda *a, **k: warnings.append(a[2])))
    dialog._on_rename_profile()

    assert warnings and "already exists" in warnings[0]
    assert dialog._draft_name == "Sample A"
    assert dialog._renamed_from is None


def test_delete_profile_reassigns_runs_and_switches_draft(
    qapp: QApplication, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Deleting the edited profile moves its runs and the default to the target."""
    from PySide6.QtWidgets import QInputDialog

    dialog = _two_profile_dialog()
    monkeypatch.setattr(QInputDialog, "getItem", staticmethod(lambda *a, **k: ("Sample B", True)))
    dialog._on_delete_profile()

    assert dialog._draft_name == "Sample B"
    profile_result = dialog.get_profile_result()
    assert profile_result["deleted_profiles"] == {dialog._fingerprint: {"Sample A": "Sample B"}}
    assert profile_result["assignments"] == {1: "Sample B", 2: "Sample B"}
    assert profile_result["newly_assigned"] == {1: "Sample B", 2: "Sample B"}
    assert profile_result["default_profile"] == "Sample B"
    # The deleted profile is gone from the selector.
    labels = [dialog._profile_combo.itemText(i) for i in range(dialog._profile_combo.count())]
    assert all("Sample A" != label.removeprefix("★ ") for label in labels)


def test_delete_refuses_the_last_profile(
    qapp: QApplication, monkeypatch: pytest.MonkeyPatch
) -> None:
    from PySide6.QtWidgets import QMessageBox

    ds_a = _dataset(1, alpha=1.0)
    fingerprint = profile_fingerprint_for_run(ds_a.run)
    prof_a = profile_from_payload(dict(ds_a.run.grouping), "Only", fingerprint, active=True)
    dialog = GroupingDialog([ds_a], profiles=[prof_a], selected_run_number=1)

    warnings: list[str] = []
    monkeypatch.setattr(QMessageBox, "warning", staticmethod(lambda *a, **k: warnings.append(a[2])))
    dialog._on_delete_profile()

    assert warnings and "only profile" in warnings[0]
    assert dialog.get_profile_result()["deleted_profiles"] == {}


def test_released_run_chip_names_its_base_profile(qapp: QApplication) -> None:
    """A released run based on another profile shows that base in its chip."""
    dialog = _two_profile_dialog({2: "Sample B"}, overridden=[2])
    panel = dialog._scope_panel
    assert panel.runs_following("Sample A") == {1}
    # Chip text for run 2 names the base profile it would reattach to.
    texts = [panel._list.item(i).text() for i in range(panel._list.count())]
    assert any("override · Sample B" in t for t in texts)


def test_created_profile_persists_in_selector(
    qapp: QApplication, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A New… profile stays in the selector after switching away (the bug:
    it lived only in the draft and vanished on the next switch)."""
    from PySide6.QtWidgets import QInputDialog

    dialog = _two_profile_dialog()
    monkeypatch.setattr(QInputDialog, "getText", staticmethod(lambda *a, **k: ("Sample C", True)))
    dialog._create_new_profile(duplicate=False)
    assert dialog._draft_name == "Sample C"

    assert dialog._load_stored_profile_into_draft("Sample A")
    names = [dialog._profile_combo.itemData(i) for i in range(dialog._profile_combo.count())]
    assert "Sample C" in names
    # It is assignable and re-editable, and reported for Apply to commit.
    assert dialog._load_stored_profile_into_draft("Sample C")
    result = dialog.get_profile_result()
    assert [p.name for p in result["created_profiles"]] == ["Sample C"]
    assert result["deleted_profiles"] == {}


def test_created_profile_edits_are_reported_on_apply(
    qapp: QApplication, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Edits to a created profile reach created_profiles (not a stale copy)."""
    from PySide6.QtWidgets import QInputDialog

    dialog = _two_profile_dialog()
    monkeypatch.setattr(QInputDialog, "getText", staticmethod(lambda *a, **k: ("Sample C", True)))
    dialog._create_new_profile(duplicate=False)
    dialog._alpha_spin.setValue(2.5)

    result = dialog.get_profile_result()
    created = {p.name: p for p in result["created_profiles"]}
    assert created["Sample C"].alpha_policy.value == pytest.approx(2.5)


def test_created_profile_delete_leaves_no_deletion_record(
    qapp: QApplication, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Deleting a never-stored created profile records no project deletion."""
    from PySide6.QtWidgets import QInputDialog, QMessageBox

    dialog = _two_profile_dialog()
    monkeypatch.setattr(QInputDialog, "getText", staticmethod(lambda *a, **k: ("Sample C", True)))
    dialog._create_new_profile(duplicate=False)
    monkeypatch.setattr(
        QMessageBox,
        "question",
        staticmethod(lambda *a, **k: QMessageBox.StandardButton.Yes),
    )
    dialog._on_delete_profile()

    result = dialog.get_profile_result()
    assert result["deleted_profiles"] == {}
    assert result["created_profiles"] == []
    names = [dialog._profile_combo.itemData(i) for i in range(dialog._profile_combo.count())]
    assert "Sample C" not in names


def test_created_profile_rename_keeps_it_created(
    qapp: QApplication, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Renaming a created profile renames in place — no renamed_from record."""
    from PySide6.QtWidgets import QInputDialog

    dialog = _two_profile_dialog()
    answers = iter([("Sample C", True), ("Sample C2", True)])
    monkeypatch.setattr(QInputDialog, "getText", staticmethod(lambda *a, **k: next(answers)))
    dialog._create_new_profile(duplicate=False)
    dialog._on_rename_profile()

    result = dialog.get_profile_result()
    assert result["renamed_from"] is None
    assert [p.name for p in result["created_profiles"]] == ["Sample C2"]


def test_create_rejects_an_existing_profile_name(
    qapp: QApplication, monkeypatch: pytest.MonkeyPatch
) -> None:
    from PySide6.QtWidgets import QInputDialog, QMessageBox

    dialog = _two_profile_dialog()
    monkeypatch.setattr(QInputDialog, "getText", staticmethod(lambda *a, **k: ("Sample B", True)))
    warnings: list[str] = []
    monkeypatch.setattr(QMessageBox, "warning", staticmethod(lambda *a, **k: warnings.append(a[2])))
    dialog._create_new_profile(duplicate=False)

    assert warnings and "already exists" in warnings[0]
    assert dialog._draft_name == "Sample A"
    assert dialog.get_profile_result()["created_profiles"] == []


def test_creating_profile_preserves_the_synthesized_default(
    qapp: QApplication, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Creating a custom profile must not replace the initial default.

    On a profile-less fingerprint the "Default (<instrument>)" profile exists
    only as the draft; creating a custom profile used to move the draft and
    silently drop it (and Apply then crowned the new profile the default).
    It is now materialized as a session profile and keeps the ★.
    """
    from PySide6.QtWidgets import QInputDialog

    dialog = _dialog(overridden=[])
    original = dialog._draft_name
    monkeypatch.setattr(QInputDialog, "getText", staticmethod(lambda *a, **k: ("Custom", True)))
    dialog._create_new_profile(duplicate=False)

    names = [dialog._profile_combo.itemData(i) for i in range(dialog._profile_combo.count())]
    assert original in names and "Custom" in names
    assert dialog._current_default_name() == original

    result = dialog.get_profile_result()
    assert sorted(p.name for p in result["created_profiles"]) == sorted([original, "Custom"])
    assert result["default_profile"] == original
    # Every run keeps following the original default, not the new profile.
    assert result["assignments"] == {1: original, 2: original}


def test_editing_strip_follows_profile_switch(qapp: QApplication) -> None:
    """Switching the edited profile updates the strip (it went stale before)."""
    dialog = _two_profile_dialog()
    assert "Editing profile 'Sample A'" in dialog._editing_strip.text()

    dialog._load_stored_profile_into_draft("Sample B")

    assert "Editing profile 'Sample B'" in dialog._editing_strip.text()
    assert "'Sample A'" not in dialog._editing_strip.text()


@pytest.mark.styled
def test_scope_rows_wear_profile_identity_colors(qapp: QApplication) -> None:
    """Rows are coloured by their profile; the edited one is emphasised."""
    from PySide6.QtCore import Qt
    from PySide6.QtGui import QColor

    from asymmetry.gui.styles import tokens

    dialog = _two_profile_dialog({2: "Sample B"})
    panel = dialog._scope_panel
    items = {
        int(panel._list.item(i).data(Qt.ItemDataRole.UserRole)): panel._list.item(i)
        for i in range(panel._list.count())
    }
    # The edited ★ default profile has no identity colour: its rows get the
    # standard accent emphasis. The first non-default profile takes the first
    # palette colour (the colourless default occupies no slot).
    color_b = tokens.PROFILE_COLORS[0]
    assert items[1].font().bold()
    assert items[1].foreground().color() == QColor(tokens.ACCENT)
    assert items[1].background().color().alpha() not in (0, 255)  # soft tint
    # Run 2 follows Sample B: that profile's identity colour, unemphasised.
    assert not items[2].font().bold()
    assert items[2].foreground().color() == QColor(color_b)
    # The editing strip falls back to the accent while editing the default.
    assert tokens.ACCENT in dialog._editing_strip.styleSheet()

    # Switching to Sample B: the strip and its rows wear B's identity colour.
    dialog._load_stored_profile_into_draft("Sample B")
    assert color_b in dialog._editing_strip.styleSheet()


def test_created_profile_gets_a_fresh_identity_color(
    qapp: QApplication, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A duplicate takes the first unused palette colour, not its source's."""
    from PySide6.QtWidgets import QInputDialog

    from asymmetry.gui.styles import tokens

    dialog = _two_profile_dialog()
    monkeypatch.setattr(QInputDialog, "getText", staticmethod(lambda *a, **k: ("Sample C", True)))
    dialog._create_new_profile(duplicate=True)

    result = dialog.get_profile_result()
    created = {p.name: p for p in result["created_profiles"]}
    # The colourless default (Sample A) occupies no slot; Sample B occupies
    # the first palette colour, leaving the second as first unused.
    assert created["Sample C"].color == tokens.PROFILE_COLORS[1]


@pytest.mark.styled
@pytest.mark.parametrize(
    "operation",
    [
        "offset",
        "legacy-offset",
        "estimate-source",
        "estimate-legacy",
        "typed-last-bin",
        "deadtime",
        "profile",
        "mixed",
        "release",
        "reattach",
    ],
)
def test_apply_reduces_only_the_intended_runs(qapp, monkeypatch, operation):
    followers = [_dataset(number) for number in (1278, 1279)]
    overridden = _dataset(1277)
    datasets = [*followers, overridden]
    for dataset in datasets:
        for histogram in dataset.run.histograms:
            histogram.counts = np.resize(histogram.counts, 32)
            histogram.t0_bin = 3
        dataset.run.grouping.update(
            t0_bin=3, first_good_bin=9, last_good_bin=28, bin_index_base=1, good_frames=100
        )
    overridden.run.grouping.update(
        t0_bin=6,
        first_good_bin=12,
        t0_policy={"mode": "manual", "offset_bins": 3},
        deadtime_correction=True,
        deadtime_mode="manual",
        deadtime_method="maxent_fit",
        deadtime_reference_run=1277,
        dead_time_us=[0.001, 0.002],
        deadtime_errors_us=[0.0001, None],
    )

    estimated = operation in {"estimate-source", "estimate-legacy"}
    estimate_source = 1278 if operation == "estimate-source" else None
    if estimated:
        grouping = overridden.run.grouping
        grouping.update(
            deadtime_mode="estimate",
            deadtime_method="estimate",
            deadtime_estimated_us=0.001,
            dead_time_us=[0.001, 0.001],
        )
        grouping.pop("deadtime_errors_us")
        grouping.pop("deadtime_reference_run")
        if estimate_source is not None:
            grouping["deadtime_reference_run"] = estimate_source

    window = MainWindow()
    fingerprint = profile_fingerprint_for_run(followers[0].run)
    profile = profile_from_payload(followers[0].run.grouping, "Default", fingerprint, active=True)
    profile.t0_policy = T0Policy(mode="manual", offset_bins=1)
    window._grouping_profiles = [profile]
    apply = window._apply_grouping_settings_to_dataset
    for dataset in datasets:
        assert apply(dataset, dataset.run.grouping)[0]
        dataset.metadata["grouping_profile"] = profile.name
        window._data_browser.add_dataset(dataset)
    overridden.metadata["grouping_overrides"] = True
    if operation == "legacy-offset":
        overridden.run.grouping.pop("t0_policy")
    originals = {dataset.run_number: dataset.asymmetry for dataset in datasets}
    calls = []

    def record(dataset, request, **kwargs):
        calls.append(dataset.run_number)
        return apply(dataset, request, **kwargs)

    def accept(dialog):
        if operation in {"profile", "mixed"}:
            _select_run(dialog, 1278)
            dialog._alpha_spin.setValue(1.4)
        if estimated or operation in {"offset", "legacy-offset", "typed-last-bin", "mixed"}:
            _select_run(dialog, 1277)
            assert "this run only" in dialog._editing_strip.text()
            assert dialog._t0_spin.value() == 7
            assert dialog._t_good_offset_spin.value() == 6
            assert dialog._last_good_spin.value() == 29
        if estimated or operation in {"offset", "legacy-offset", "mixed"}:
            offset = dialog._t_good_offset_spin
            offset.lineEdit().selectAll()
            QTest.keyClicks(offset.lineEdit(), "7")
            offset.interpretText()
        if operation in {"typed-last-bin", "mixed"}:
            dialog._last_good_spin.setKeyboardTracking(False)
            editor = dialog._last_good_spin.lineEdit()
            editor.selectAll()
            QTest.keyClicks(editor, "28")
            dialog._last_good_spin.interpretText()
        if operation == "deadtime":
            dialog._deadtime_section._table.item(0, 1).setText("1.5")
        if operation in {"release", "reattach"}:
            number = 1278 if operation == "release" else 1277
            dialog._scope_panel.set_released(number, operation == "release")
            dialog._on_scope_changed()
        _wait_until(dialog._apply_btn.isEnabled)
        dialog._apply_btn.click()
        assert dialog.result() == dialog.DialogCode.Accepted
        return dialog.result()

    monkeypatch.setattr(window, "_apply_grouping_settings_to_dataset", record)
    monkeypatch.setattr(GroupingDialog, "exec", accept)
    selected = 1278 if operation in {"profile", "release"} else 1277
    window._open_shared_grouping_dialog(selected_run_number=selected)
    expected = {
        "offset": {1277},
        "legacy-offset": {1277},
        "estimate-source": {1277},
        "estimate-legacy": {1277},
        "typed-last-bin": {1277},
        "deadtime": {1277},
        "profile": {1278, 1279},
        "mixed": {1277, 1278, 1279},
        "release": set(),
        "reattach": {1277},
    }[operation]
    assert sorted(calls) == sorted(expected)
    for dataset in datasets:
        assert (dataset.asymmetry is originals[dataset.run_number]) == (
            dataset.run_number not in expected
        )
    if estimated or operation in {"offset", "legacy-offset", "typed-last-bin", "mixed"}:
        first = 12 if operation == "typed-last-bin" else 13
        last = 28 if estimated or operation in {"offset", "legacy-offset"} else 27
        grouping = overridden.run.grouping
        assert grouping["t0_bin"] == 6
        assert grouping["first_good_bin"] == first
        assert grouping["last_good_bin"] == last
        assert grouping["bin_index_base"] == 1
        assert overridden.time[0] == pytest.approx((first - 6) * 0.01)
        saved = window._grouping_persistence_for_dataset(overridden)["grouping_overrides"]
        assert saved["first_good_bin"] == first
        assert saved["last_good_bin"] == last
        if estimated:
            assert grouping["deadtime_method"] == saved["deadtime_method"] == "estimate"
            assert grouping.get("deadtime_reference_run") == estimate_source
            assert saved.get("deadtime_reference_run") == estimate_source
        else:
            assert saved["deadtime_method"] == "maxent_fit"
            assert saved["deadtime_reference_run"] == 1277
            assert saved["deadtime_errors_us"] == [0.0001, None]
        reopened = GroupingDialog(datasets, overridden_run_numbers=[1277], selected_run_number=1277)
        assert reopened._t_good_offset_spin.value() == first - 6
        assert reopened._last_good_spin.value() == last + 1
        log = window._log_panel.to_plain_text()
        assert "Updated grouping overrides on 1 run(s): 1277" in log
    if operation in {"offset", "legacy-offset", "typed-last-bin"}:
        assert "Applied grouping to" not in window._log_panel.to_plain_text()
        assert window._grouping_profiles == [profile]
    if operation in {"profile", "mixed"}:
        assert "Applied grouping to 2 dataset(s)" in window._log_panel.to_plain_text()
        assert all(dataset.run.grouping["alpha"] == pytest.approx(1.4) for dataset in followers)
    if operation == "deadtime":
        grouping = overridden.run.grouping
        assert grouping["dead_time_us"] == [0.0015, 0.002]
        assert grouping["deadtime_method"] == "manual"
        assert "deadtime_reference_run" not in grouping
        assert "deadtime_errors_us" not in grouping
    if operation == "release":
        assert followers[0].metadata["grouping_overrides"] is True
        table = window._data_browser._table
        assert any(
            table.item(row, 0).text().startswith("1278") and table.item(row, 0).text().endswith("⊗")
            for row in range(table.rowCount())
            if table.item(row, 0) is not None
        )
    if operation == "reattach":
        assert "grouping_overrides" not in overridden.metadata


@pytest.mark.parametrize("operation", ["rename", "default"])
def test_profile_identity_changes_refresh_the_browser_without_reduction(
    qapp, monkeypatch, operation
):
    from PySide6.QtWidgets import QInputDialog, QPushButton

    window = MainWindow()
    datasets = [_dataset(number) for number in (1278, 1279)]
    fingerprint = profile_fingerprint_for_run(datasets[0].run)
    window._grouping_profiles = [
        profile_from_payload(ds.run.grouping, name, fingerprint, active=(name == "Default"))
        for ds, name in zip(datasets, ("Default", "Sample"), strict=True)
    ]
    for ds, profile in zip(datasets, window._grouping_profiles, strict=True):
        assert window._apply_grouping_settings_to_dataset(ds, ds.run.grouping)[0]
        ds.metadata["grouping_profile"] = profile.name
        window._data_browser.add_dataset(ds)
    table = window._data_browser._table

    def row(number):
        return next(
            item
            for index in range(table.rowCount())
            if (item := table.item(index, 0)) is not None and item.text() == str(number)
        )

    assert "Grouping profile: Sample" in row(1279).toolTip()
    old_color = row(1279).foreground().color()

    def accept(dialog):
        if operation == "rename":
            monkeypatch.setattr(QInputDialog, "getText", lambda *_a, **_k: ("Renamed", True))
            next(b for b in dialog.findChildren(QPushButton) if b.text() == "Rename…").click()
        else:
            dialog._default_check.click()
        _wait_until(dialog._apply_btn.isEnabled)
        dialog._apply_btn.click()
        assert dialog.result() == dialog.DialogCode.Accepted
        return dialog.result()

    def unexpected(*_args, **_kwargs):
        pytest.fail("A profile identity change must preserve the run reductions")

    monkeypatch.setattr(GroupingDialog, "exec", accept)
    monkeypatch.setattr(window, "_apply_grouping_settings_to_dataset", unexpected)
    window._open_shared_grouping_dialog(selected_run_number=1279)
    if operation == "rename":
        assert "Grouping profile: Renamed" in row(1279).toolTip()
    else:
        assert row(1279).foreground().color() != old_color


@pytest.mark.parametrize("mode", ["manual", "from_file", "legacy-switch"])
def test_explicit_override_clock_and_preview_match_applied_reduction(
    qapp, monkeypatch, tmp_path, mode
):
    from copy import deepcopy

    from asymmetry.core.project.schema import save_project
    from tests.gui.source_replay import sample_decoder

    dataset = _dataset(1277)
    for index, histogram in enumerate(dataset.run.histograms):
        histogram.counts = np.arange(32, dtype=float) * (index + 1) + 50
        histogram.t0_bin = 3
    grouping = dataset.run.grouping
    grouping.update(t0_bin=3, first_good_bin=9, last_good_bin=28, bin_index_base=1)
    source = tmp_path / "run_1277.bin"
    source.write_bytes(b"synthetic acquisition")
    dataset.run.source_file = dataset.metadata["source_file"] = str(source)
    measured = deepcopy(dataset)
    clock = {
        "t0_bin": 6,
        "effective_detector_t0_bins": [4, 6],
        "effective_t0_sources": ["manual", "manual"],
        "t0_search_strategy": "prompt peak",
        "t0_search_spread_bins": 2,
    }
    legacy_switch = mode == "legacy-switch"
    policy = {"mode": "manual", "offset_bins": 3} if legacy_switch else {"mode": mode}
    if mode == "manual":
        policy["offset_bins"] = 3
    window = MainWindow()
    assert window._apply_grouping_settings_to_dataset(
        dataset,
        grouping
        | clock
        | {
            "t0_policy": policy,
            "first_good_bin": 12,
            "beta": 1.3,
            "binning_mode": "variable",
            "bin0_us": 0.02,
            "bin10_us": 0.02,
        },
    )[0]
    dataset.metadata["grouping_overrides"] = True
    if legacy_switch:
        dataset.run.grouping.pop("t0_policy")
    window._data_browser.add_dataset(dataset)
    preview = []

    def accept(dialog):
        assert dialog._t_good_offset_spin.value() == 6
        if legacy_switch:
            assert dialog._current_t0_mode() == "manual"
            combo = dialog._t0_mode_combo
            combo.setCurrentIndex(combo.findData("from_file"))
            assert dialog._t0_spin.value() == 4
        dialog._t_good_offset_spin.setValue(7)
        dialog._beta_section.set_value(1.0)
        dialog._set_binning_mode("fixed")
        _wait_until(dialog._apply_btn.isEnabled)
        result = dialog._preview_pane._last_result
        preview.append((result.time, result.asymmetry, result.error))
        assert result.beta == 1.0
        dialog._apply_btn.click()
        assert dialog.result() == dialog.DialogCode.Accepted
        return dialog.result()

    monkeypatch.setattr(GroupingDialog, "exec", accept)
    window._open_shared_grouping_dialog(selected_run_number=1277)

    for observed, applied in zip(
        preview[0], (dataset.time, dataset.asymmetry, dataset.error), strict=True
    ):
        np.testing.assert_allclose(observed, applied)

    def assert_clock(run):
        if legacy_switch:
            assert run.grouping["t0_bin"] == 3
            assert run.grouping["t0_policy"] == {"mode": "from_file"}
            assert "effective_detector_t0_bins" not in run.grouping
        else:
            for key, value in clock.items():
                assert run.grouping[key] == value
        assert run.grouping["first_good_bin"] == (10 if legacy_switch else 13)
        assert {"beta", "binning_mode", "bin0_us", "bin10_us"}.isdisjoint(run.grouping)

    assert_clock(dataset.run)
    saved = tmp_path / "clock.asymp"
    save_project(window.collect_project_state(), saved)
    reopened = MainWindow()
    monkeypatch.setattr(reopened, "_load_file", sample_decoder(lambda _: deepcopy(measured)))
    assert reopened._open_project_file(str(saved))
    restored = reopened._data_browser.get_dataset(1277)
    assert_clock(restored.run)
    np.testing.assert_array_equal(restored.asymmetry, dataset.asymmetry)

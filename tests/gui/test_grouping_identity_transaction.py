"""Identity confirmation and explicit detector edits remain one cancellable UI transaction."""

from copy import deepcopy

import numpy as np
import pytest
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QDialog, QMessageBox

from asymmetry.core.data.dataset import Histogram, MuonDataset, Run
from asymmetry.core.instruments.resolution import (
    InstrumentSelection,
    RecordedInstrumentChoice,
    accept_instrument_choice,
    resolve_instrument,
)
from asymmetry.core.project.calibration import PreparedGrouping
from asymmetry.core.project.profiles import (
    GroupingProfile,
    ProfileFingerprint,
    profile_fingerprint_for_run,
    profile_from_payload,
)
from asymmetry.core.transform.grouping import InvalidGroupingError
from asymmetry.gui.mainwindow import MainWindow
from asymmetry.gui.windows.detector_layout_dialog import DetectorLayoutDialog
from asymmetry.gui.windows.grouping_dialog import GroupingDialog
from asymmetry.gui.windows.instrument_identity_dialog import InstrumentIdentityDialog
from tests.gui.test_grouping_good_window import gps_pair_timing_dataset

pytestmark = pytest.mark.gui


@pytest.fixture
def editor(qapp):
    grouping = {
        "groups": {1: [1, 3], 2: [2, 4]},
        "group_names": {1: "Saved positive", 2: "Saved negative"},
        "forward_group": 1,
        "backward_group": 2,
        "alpha": 0.93,
        "t0_bin": 0,
        "first_good_bin": 0,
        "last_good_bin": 7,
    }
    run = Run(
        run_number=17,
        histograms=[Histogram(np.full(8, 100.0), 0.01, 0, 0, 7) for _ in range(8)],
        metadata={"facility": "PSI", "instrument": "FLAME"},
        grouping=deepcopy(grouping),
        instrument_choice=RecordedInstrumentChoice(
            InstrumentSelection("psi.gps", "bin_combined", "1", "legacy"), ()
        ),
    )
    dataset = MuonDataset(
        np.arange(8) * 0.01, np.zeros(8), np.ones(8), metadata={"run_number": 17}, run=run
    )
    profile = GroupingProfile(
        "Saved GPS",
        ProfileFingerprint("psi.gps", 8, "bin_combined"),
        groups=deepcopy(grouping["groups"]),
        group_names=deepcopy(grouping["group_names"]),
    )
    dialog = GroupingDialog([dataset], profiles=[profile], assigned_profiles={17: profile.name})
    yield dialog, run, profile
    dialog.done(QDialog.Rejected)


@pytest.fixture
def two_run_editor(editor):
    dialog, run, profile = editor
    other = deepcopy(dialog._datasets[0])
    other.run.run_number = 18
    other.run.metadata["run_number"] = other.metadata["run_number"] = 18
    other.run.instrument_choice = accept_instrument_choice(
        other.run, other.run.instrument_choice.selection
    )
    dialog._datasets.append(other)
    dialog._assigned_profiles[18] = profile.name
    dialog._refresh_scope_panel()
    return dialog, run, other, profile


@pytest.mark.parametrize("conflicting_identity", [True, False])
def test_prepared_grouping_failure_preserves_identity_and_groups(
    qapp, editor, conflicting_identity
):
    dialog, run, _ = editor
    foreign = run.instrument_choice
    run.instrument_choice = accept_instrument_choice(
        run, resolve_instrument(run).observed.selection
    )
    before = deepcopy((run.instrument_choice, run.grouping))
    payload = deepcopy(run.grouping)
    if conflicting_identity:
        request = PreparedGrouping(payload, foreign)
        message = "Instrument identity conflicts"
    else:
        payload["groups"][1] = [9]
        choice = RecordedInstrumentChoice(
            foreign.selection, resolve_instrument(run).observed.evidence
        )
        request = PreparedGrouping(payload, choice)
        message = r"Detector\(s\) 9 do not exist"
    window = MainWindow()
    with pytest.raises(InvalidGroupingError, match=message):
        window._apply_grouping_settings_to_dataset(dialog._datasets[0], request)
    assert (run.instrument_choice, run.grouping) == before


@pytest.mark.parametrize("apply_preset", [False, True])
def test_layout_choice_preserves_groups_and_explicit_preset_is_a_separate_authored_edit(
    editor, monkeypatch, apply_preset
):
    dialog, run, profile = editor
    before = deepcopy((run.grouping, run.instrument_choice, profile.to_dict()))

    def layout_exec(layout):
        layout._instrument_combo.setCurrentIndex(layout._instrument_combo.findData("FLAME"))
        assert layout.get_result()["groups"] == before[0]["groups"]
        if apply_preset:
            layout._preset_combo.setCurrentText("Longitudinal")
            layout._on_apply_preset()
        layout.accept()
        return QDialog.Accepted

    monkeypatch.setattr(DetectorLayoutDialog, "exec", layout_exec)
    monkeypatch.setattr(InstrumentIdentityDialog, "exec", lambda self: QDialog.Accepted)
    dialog._on_detector_layout()
    result = dialog.get_profile_result()
    assert result["instrument_choice"].selection.profile_key == "psi.flame"
    assert 17 in result["newly_released"]
    assert 17 not in dialog.get_grouping_result()["run_numbers"]
    assert result["profile"].groups == before[2]["groups"]
    request = result["override_edits"][17]
    expected = {1: [1], 2: [2]} if apply_preset else before[0]["groups"]
    assert request["groups"] == expected
    if apply_preset:
        assert (request["forward_group"], request["backward_group"]) == (2, 1)
    assert (run.grouping, run.instrument_choice, profile.to_dict()) == before


def test_cancel_identity_confirmation_discards_layout_and_preset_edits(editor, monkeypatch):
    dialog, run, profile = editor
    before = deepcopy((dialog._current_grouping_payload(), run.grouping, profile.to_dict()))

    def layout_exec(layout):
        layout._instrument_combo.setCurrentIndex(layout._instrument_combo.findData("FLAME"))
        layout._preset_combo.setCurrentText("Longitudinal")
        layout._on_apply_preset()
        return QDialog.Accepted

    monkeypatch.setattr(DetectorLayoutDialog, "exec", layout_exec)
    monkeypatch.setattr(InstrumentIdentityDialog, "exec", lambda self: QDialog.Rejected)
    dialog._on_detector_layout()
    assert dialog._instrument_edit is None
    assert (dialog._current_grouping_payload(), run.grouping, profile.to_dict()) == before


def test_confirmed_identity_with_incompatible_map_keeps_generic_drawing_and_no_presets(
    editor, monkeypatch
):
    dialog, run, _ = editor
    before = deepcopy(run.grouping)

    def layout_exec(layout):
        layout._instrument_combo.setCurrentIndex(layout._instrument_combo.findData("HiFi"))
        return QDialog.Accepted

    monkeypatch.setattr(DetectorLayoutDialog, "exec", layout_exec)
    monkeypatch.setattr(InstrumentIdentityDialog, "exec", lambda self: QDialog.Accepted)
    dialog._on_detector_layout()
    assert dialog._instrument_edit.choice.selection.profile_key == "isis.hifi"
    assert dialog._current_instrument_layout().name == "Generic"
    assert dialog._preset_combo.count() == 0
    assert dialog._current_grouping_payload()["groups"] == before["groups"]
    assert run.grouping == before


@pytest.mark.parametrize("entry", ["layout", "identity"])
@pytest.mark.parametrize("finish", ["cancel", "apply"])
def test_pending_identity_release_labels_and_edits_only_the_selected_run(
    two_run_editor, monkeypatch, finish, entry
):
    dialog, run, other, profile = two_run_editor
    before = deepcopy((run.grouping, other.run.grouping, profile.to_dict()))
    dialog._sync_draft_from_form()
    shared_draft = deepcopy(dialog._draft.to_dict())

    def layout_exec(layout):
        layout._instrument_combo.setCurrentIndex(layout._instrument_combo.findData("HiFi"))
        return QDialog.Accepted

    def identity_exec(identity):
        if entry == "identity":
            index = next(
                i
                for i in range(identity._choices.count())
                if isinstance(identity._choices.itemData(i), InstrumentSelection)
                and identity._choices.itemData(i).profile_key == "isis.hifi"
            )
            identity._choices.setCurrentIndex(index)
        return QDialog.Accepted

    monkeypatch.setattr(DetectorLayoutDialog, "exec", layout_exec)
    monkeypatch.setattr(InstrumentIdentityDialog, "exec", identity_exec)
    if entry == "identity":
        dialog._on_instrument_identity()
    else:
        dialog._on_detector_layout()
    assert dialog._editing_target() == 17
    assert dialog._editing_strip.text() == "Editing override for run 17 — this run only"
    assert dialog._scope_panel.released_run_numbers() == {17}
    assert dialog._scope_panel.runs_following(profile.name) == {18}
    dialog._alpha_spin.setValue(0.81)
    result = dialog.get_profile_result()
    assert result["override_edits"][17]["alpha"] == pytest.approx(0.81)
    assert result["newly_released"] == {17}
    assert result["profile"].to_dict() == shared_draft
    assert dialog.get_grouping_result()["run_numbers"] == [18]
    assert (run.grouping, other.run.grouping, profile.to_dict()) == before
    if finish == "apply":
        dialog.show()
        for _ in range(500):
            if dialog._apply_btn.isEnabled():
                break
            QTest.qWait(10)
        assert dialog._apply_btn.isEnabled(), dialog._preview_pane._status.text()
        dialog._apply_btn.click()
        assert dialog.result() == QDialog.Accepted
        assert dialog.get_profile_result()["override_edits"][17]["alpha"] == pytest.approx(0.81)
    else:
        monkeypatch.setattr(QMessageBox, "question", lambda *args: QMessageBox.Discard)
        dialog.reject()
        assert dialog.result() == QDialog.Rejected
    assert run.instrument_choice.selection.profile_key == "psi.gps"
    assert (run.grouping, other.run.grouping, profile.to_dict()) == before


@pytest.mark.parametrize("accepted", [False, True])
def test_identity_button_stages_only_the_selected_run(editor, monkeypatch, accepted):
    from PySide6.QtWidgets import QPushButton

    dialog, run, profile = editor
    before = deepcopy((run.grouping, run.instrument_choice, profile.to_dict()))
    dialog._sync_draft_from_form()
    request = deepcopy(dialog._current_grouping_payload())
    opened = []

    def review(identity):
        opened.append(identity)
        index = next(
            i
            for i in range(identity._choices.count())
            if isinstance(identity._choices.itemData(i), InstrumentSelection)
            and identity._choices.itemData(i).profile_key == "psi.flame"
        )
        identity._choices.setCurrentIndex(index)
        return QDialog.Accepted if accepted else QDialog.Rejected

    monkeypatch.setattr(InstrumentIdentityDialog, "exec", review)
    button = next(
        button
        for button in dialog.findChildren(QPushButton)
        if button.text() == "Instrument identity…"
    )
    button.click()
    assert len(opened) == 1
    if accepted:
        result = dialog.get_profile_result()
        assert result["instrument_choice"].selection.profile_key == "psi.flame"
        assert result["instrument_choice_run_number"] == 17
        assert result["override_edits"][17]["groups"] == request["groups"]
        assert result["override_edits"][17]["alpha"] == request["alpha"]
        assert result["newly_released"] == {17}
        assert dialog._editing_strip.text() == "Editing override for run 17 — this run only"
    else:
        assert dialog._instrument_edit is None
        assert dialog._current_grouping_payload() == request
    assert (run.grouping, run.instrument_choice, profile.to_dict()) == before


@pytest.mark.parametrize("entry", ["layout", "identity"])
@pytest.mark.parametrize("finish", ["cancel", "apply"])
def test_another_runs_identity_cannot_replace_the_pending_transaction(
    two_run_editor, monkeypatch, entry, finish
):
    dialog, run, other, profile = two_run_editor
    before = deepcopy((run.grouping, run.instrument_choice, other.run, profile.to_dict()))
    dialog._sync_draft_from_form()
    shared_draft = deepcopy(dialog._draft.to_dict())
    reviewed = []
    notices = []

    def identity_exec(identity):
        reviewed.append(int(identity._run.run_number))
        if entry == "identity":
            index = next(
                i
                for i in range(identity._choices.count())
                if isinstance(identity._choices.itemData(i), InstrumentSelection)
                and identity._choices.itemData(i).profile_key == "psi.flame"
            )
            identity._choices.setCurrentIndex(index)
        return QDialog.Accepted

    def layout_exec(layout):
        layout._instrument_combo.setCurrentIndex(layout._instrument_combo.findData("FLAME"))
        if int(dialog._run.run_number) == 18:
            layout._preset_combo.setCurrentText("Longitudinal")
            layout._on_apply_preset()
        return QDialog.Accepted

    monkeypatch.setattr(InstrumentIdentityDialog, "exec", identity_exec)
    monkeypatch.setattr(DetectorLayoutDialog, "exec", layout_exec)
    monkeypatch.setattr(QMessageBox, "information", lambda *args: notices.append(args[1:]))
    review = dialog._on_instrument_identity if entry == "identity" else dialog._on_detector_layout
    review()
    dialog._alpha_spin.setValue(0.81)
    pending = dialog._instrument_edit
    dialog._on_scope_run_selected(18)
    untouched = deepcopy(dialog._current_grouping_payload())
    review()
    assert notices == [
        (
            "Pending instrument identity",
            "An instrument identity change is pending for run 17. "
            "Apply or cancel the Grouping window before reviewing another run's identity.",
        )
    ]
    assert reviewed == [17]
    assert dialog._instrument_edit is pending
    assert dialog._current_grouping_payload() == untouched
    result = dialog.get_profile_result()
    assert result["instrument_choice_run_number"] == 17
    assert result["instrument_choice"].selection.profile_key == "psi.flame"
    assert result["newly_released"] == {17}
    assert result["override_edits"][17]["alpha"] == pytest.approx(0.81)
    assert result["override_edits"][17]["groups"] == before[0]["groups"]
    assert 18 not in result["override_edits"]
    assert result["profile"].to_dict() == shared_draft
    assert dialog.get_grouping_result()["run_numbers"] == [18]
    if finish == "apply":
        dialog.show()
        for _ in range(500):
            if dialog._apply_btn.isEnabled():
                break
            QTest.qWait(10)
        assert dialog._apply_btn.isEnabled(), dialog._preview_pane._status.text()
        dialog._apply_btn.click()
        assert dialog.result() == QDialog.Accepted
        assert dialog.get_profile_result()["instrument_choice_run_number"] == 17
    else:
        monkeypatch.setattr(QMessageBox, "question", lambda *args: QMessageBox.Discard)
        dialog.reject()
        assert dialog.result() == QDialog.Rejected
    assert (run.grouping, run.instrument_choice, profile.to_dict()) == (
        before[0],
        before[1],
        before[3],
    )
    assert other.run.grouping == before[2].grouping
    assert other.run.instrument_choice == before[2].instrument_choice


@pytest.mark.parametrize("accept_revision", [False, True])
def test_pending_runs_identity_remains_revisable(editor, monkeypatch, accept_revision):
    dialog, run, _ = editor
    original = deepcopy((run.grouping, run.instrument_choice))
    seen = []

    def review(identity):
        seen.append(identity._run.instrument_choice.selection.profile_key)
        target = "psi.flame" if len(seen) == 1 else "psi.gps"
        index = next(
            i
            for i in range(identity._choices.count())
            if isinstance(identity._choices.itemData(i), InstrumentSelection)
            and identity._choices.itemData(i).profile_key == target
        )
        identity._choices.setCurrentIndex(index)
        return QDialog.Accepted if len(seen) == 1 or accept_revision else QDialog.Rejected

    monkeypatch.setattr(InstrumentIdentityDialog, "exec", review)
    dialog._on_instrument_identity()
    dialog._alpha_spin.setValue(0.81)
    dialog._on_instrument_identity()
    assert seen == ["psi.gps", "psi.flame"]
    result = dialog.get_profile_result()
    expected = "psi.gps" if accept_revision else "psi.flame"
    assert result["instrument_choice"].selection.profile_key == expected
    assert result["instrument_choice_run_number"] == 17
    assert result["override_edits"][17]["alpha"] == pytest.approx(0.81)
    assert result["override_edits"][17]["groups"] == original[0]["groups"]
    assert (run.grouping, run.instrument_choice) == original


@pytest.mark.parametrize(
    ("mode", "t0", "offset", "detector_t0s"),
    [("from_file", 124, 6, None), ("auto_detect", 126, 5, [125, 126])],
)
def test_apply_pair_timing_ignores_stale_control_value(qapp, mode, t0, offset, detector_t0s):
    dataset = gps_pair_timing_dataset()
    window = MainWindow()
    payload = {
        **dataset.run.grouping,
        "forward_group": 3,
        "backward_group": 4,
        "good_window_policy": {"mode": "from_file"},
        "t0_policy": {"mode": mode},
    }
    assert window._apply_grouping_settings_to_dataset(dataset, payload)[0]
    grouping = dataset.run.grouping
    assert grouping["t0_bin"] == t0
    assert grouping["t_good_offset"] == offset
    assert dataset.time[0] == pytest.approx(offset * dataset.run.histograms[0].bin_width)
    if detector_t0s is None:
        assert "effective_detector_t0_bins" not in grouping
    else:
        assert grouping["effective_detector_t0_bins"][2:4] == detector_t0s


def test_apply_saved_timing_preserves_explicit_legacy_override(qapp):
    dataset = gps_pair_timing_dataset()
    window = MainWindow()
    detector_t0s = [136, 136, 130, 130, 128, 128]
    payload = {
        **dataset.run.grouping,
        "forward_group": 3,
        "backward_group": 4,
        "good_window_policy": {"mode": "from_file"},
        "t0_policy": {"mode": "from_file"},
        "effective_detector_t0_bins": detector_t0s,
    }
    assert window._apply_grouping_settings_to_dataset(dataset, PreparedGrouping(payload))[0]
    assert dataset.run.grouping["effective_detector_t0_bins"] == detector_t0s
    assert dataset.time[0] == pytest.approx(0)


def test_auto_timing_broadcast_uses_each_followers_acquisition(qapp):
    first, second, overridden = (
        gps_pair_timing_dataset(4700),
        gps_pair_timing_dataset(4701, bin_shift=4),
        gps_pair_timing_dataset(4702),
    )
    first.run.grouping["detector_t0_sources"] = ["file"] * 6
    for key in (
        "first_good_bin",
        "last_good_bin",
        "detector_first_good_bins",
        "detector_last_good_bins",
    ):
        second.run.grouping.pop(key)
    profile = profile_from_payload(
        {
            **first.run.grouping,
            "forward_group": 3,
            "backward_group": 4,
            "t0_policy": {"mode": "auto_detect"},
        },
        "GPS",
        profile_fingerprint_for_run(first.run),
        active=True,
    )
    dialog = GroupingDialog(
        [first, second, overridden],
        profiles=[profile],
        assigned_profiles={ds.run_number: profile.name for ds in (first, second, overridden)},
        overridden_run_numbers=[overridden.run_number],
        selected_run_number=overridden.run_number,
    )
    assert dialog._editing_target() == overridden.run_number
    payload = dialog.get_grouping_result()
    assert payload["run_numbers"] == [first.run_number, second.run_number]
    window = MainWindow()
    for dataset, expected in ((first, [125, 126]), (second, [129, 130])):
        assert window._apply_grouping_settings_to_dataset(dataset, payload)[0]
        assert dataset.run.grouping["effective_detector_t0_bins"][2:4] == expected
    assert first.run.grouping["detector_t0_sources"] == ["file"] * 6
    assert "detector_t0_sources" not in second.run.grouping
    assert second.run.grouping["first_good_bin"] == 135
    assert second.run.grouping["last_good_bin"] == 212


@pytest.mark.parametrize("during_broadcast", [False, True])
def test_grouping_timing_cancel_leaves_all_existing_state(qapp, monkeypatch, during_broadcast):
    import asymmetry.gui.mainwindow as mainwindow_module
    from asymmetry.core.project.grouping_timing import TimeZeroDetectionCancelledError

    first, second = gps_pair_timing_dataset(4700), gps_pair_timing_dataset(4701)
    window = MainWindow()
    for dataset in (first, second):
        window._data_browser.add_dataset(dataset)
    first.metadata["grouping_profile"] = "GPS"
    second.metadata.update(grouping_profile="GPS", grouping_overrides=True)
    request = {
        "run_numbers": [4700, 4701],
        "groups": first.run.grouping["groups"],
        "forward_group": 3,
        "backward_group": 4,
        "t0_policy": {"mode": "auto_detect"},
        "good_window_policy": {"mode": "from_file"},
    }
    profile = profile_from_payload(
        request, "GPS", profile_fingerprint_for_run(first.run), active=True
    )
    window._grouping_profiles = [profile]

    class AcceptedDialog:
        DialogCode = QDialog.DialogCode
        t0_apply_warnings = ()

        def __init__(self, *args, **kwargs):
            pass

        def exec(self):
            return self.DialogCode.Accepted

        def get_grouping_result(self):
            if during_broadcast:
                raise ValueError("Time-zero detection canceled.")
            return request

        def get_profile_result(self):
            return {
                "profile": deepcopy(profile),
                "assignments": {4700: "GPS", 4701: "GPS"},
                "newly_reattached": {4701},
            }

    from asymmetry.core.transform.t0 import find_t0_for_run

    calls = []

    def search(histograms, metadata, **kwargs):
        calls.append(metadata["run_number"])
        if len(calls) == 2:
            raise TimeZeroDetectionCancelledError("Time-zero detection canceled.")
        return find_t0_for_run(histograms, metadata)

    monkeypatch.setattr(mainwindow_module, "GroupingDialog", AcceptedDialog)
    monkeypatch.setattr(mainwindow_module, "search_t0_with_progress", search)
    before = [
        (
            deepcopy(ds.metadata),
            deepcopy(ds.run.grouping),
            (ds.time.copy(), ds.asymmetry.copy(), ds.error.copy()),
        )
        for ds in (first, second)
    ]
    window._open_shared_grouping_dialog(selected_run_number=4700)

    assert calls == ([] if during_broadcast else [4700, 4701])
    assert window._grouping_profiles[0] is profile
    for dataset, (metadata, grouping, arrays) in zip((first, second), before, strict=True):
        assert dataset.metadata == metadata
        assert dataset.run.grouping == grouping
        for applied, previous in zip(
            (dataset.time, dataset.asymmetry, dataset.error), arrays, strict=True
        ):
            np.testing.assert_array_equal(applied, previous)


def test_apply_saved_held_timing_preserves_explicit_legacy_override(qapp):
    dataset = gps_pair_timing_dataset()
    green = gps_pair_timing_dataset(bin_shift=4)
    dataset.run.grouping["period_histograms"] = [dataset.run.histograms, green.run.histograms]
    window = MainWindow()
    detector_t0s = [136, 136, 130, 130, 128, 128]
    payload = {
        **dataset.run.grouping,
        "forward_group": 3,
        "backward_group": 4,
        "period_mode": "red",
        "good_window_policy": {"mode": "from_file"},
        "t0_policy": {"mode": "from_file"},
        "effective_detector_t0_bins": detector_t0s,
    }
    assert window._apply_grouping_settings_to_dataset(dataset, PreparedGrouping(payload))[0]
    assert dataset.run.grouping["t0_bin"] == 130
    assert dataset.run.grouping["effective_detector_t0_bins"] == detector_t0s
    assert dataset.time[0] == pytest.approx(0)


@pytest.mark.parametrize(
    ("mode", "policy", "expected", "offset", "scanned"),
    [
        ("red", {"mode": "auto_detect"}, [125, 126], 5, [132]),
        ("green", {"mode": "auto_detect"}, [129, 130], 5, [136]),
        ("green_minus_red", {"mode": "auto_detect"}, [125, 126], 5, [132, 136]),
        ("green", {"mode": "manual", "offset_bins": 2}, [130, 130], 4, []),
    ],
)
def test_prepared_held_period_timing_uses_its_acquired_grid(
    qapp, mode, policy, expected, offset, scanned
):
    from asymmetry.core.project.grouping_timing import GroupingTimingSearches
    from asymmetry.core.transform.t0 import find_t0_for_run

    red, green = gps_pair_timing_dataset(), gps_pair_timing_dataset(bin_shift=4)
    red.run.grouping["period_histograms"] = [red.run.histograms, green.run.histograms]
    request = {
        **red.run.grouping,
        "forward_group": 3,
        "backward_group": 4,
        "period_mode": mode,
        "t0_policy": policy,
        "good_window_policy": {"mode": "from_file"},
    }
    calls = []

    def search(histograms, metadata):
        calls.append(int(np.argmax(histograms[0].counts)))
        return find_t0_for_run(histograms, metadata)

    timing = GroupingTimingSearches()
    timing.prepare(red.run, request, search)
    assert calls == scanned
    assert MainWindow()._apply_grouping_settings_to_dataset(red, request, timing_searches=timing)[0]
    assert red.run.grouping["effective_detector_t0_bins"][2:4] == expected
    assert red.run.grouping["t_good_offset"] == offset
    assert red.time[0] == pytest.approx(offset * red.run.histograms[0].bin_width)


@pytest.mark.parametrize(
    ("policy", "t0", "offset", "exact_t0", "narrow_window", "inherited", "authored"),
    [
        ({"mode": "from_file"}, 128, 6, None, False, None, None),
        ({"mode": "from_file"}, 128, 6, None, False, [6], None),
        ({"mode": "from_file"}, 128, 6, None, False, (), None),
        ({"mode": "from_file"}, 128, 6, None, False, [6], []),
        ({"mode": "from_file"}, 128, 6, 2.058, False, None, None),
        ({"mode": "from_file"}, 128, 6, 2.058, True, None, None),
        ({"mode": "auto_detect"}, 130, 5, None, False, None, None),
        ({"mode": "manual", "offset_bins": 2}, 130, 4, None, False, None, None),
    ],
)
def test_mapped_timing_uses_prepared_originals(
    qapp, policy, t0, offset, exact_t0, narrow_window, inherited, authored
):
    from asymmetry.core.io.periods import combine_mapped_periods
    from asymmetry.core.project.grouping_timing import prepare_mapped_grouping_timing
    from asymmetry.core.transform.preparation import wizard_observation_identity
    from asymmetry.core.transform.t0 import find_t0_for_run

    originals = [gps_pair_timing_dataset(4700 + index, bin_shift=index * 4) for index in range(3)]
    mapping = {1: "red", 2: "red", 3: "ignore"}
    for original in originals:
        run = original.run
        if inherited is not None:
            run.grouping["excluded_detectors"] = inherited
        for histogram in run.histograms:
            if exact_t0 is not None:
                histogram.t0_time_us = (histogram.t0_bin + 0.5) * histogram.bin_width + 0.002
        if narrow_window:
            for histogram in run.histograms[2:4]:
                histogram.good_bin_start = histogram.t0_bin + 6
                histogram.good_bin_end = histogram.t0_bin + 8
            run.grouping["detector_first_good_bins"] = [h.good_bin_start for h in run.histograms]
            run.grouping["detector_last_good_bins"] = [h.good_bin_end for h in run.histograms]
    request = {
        "groups": originals[0].run.grouping["groups"],
        "forward_group": 3,
        "backward_group": 4,
        "t0_policy": policy,
        "bunching_factor": 3,
        "good_window_policy": {"mode": "from_file"},
    }
    if authored is not None:
        request["excluded_detectors"] = authored
    calls = []

    def search(histograms, metadata):
        calls.append((metadata["run_number"], int(np.argmax(histograms[0].counts))))
        return find_t0_for_run(histograms, metadata)

    timing = prepare_mapped_grouping_timing(originals, mapping, request, search)
    assert calls == ([(4700, 132), (4701, 136)] if policy["mode"] == "auto_detect" else [])
    dataset = combine_mapped_periods(originals, mapping)
    if narrow_window:
        timing.prepare(dataset.run, request, search)
    assert MainWindow()._apply_grouping_settings_to_dataset(
        dataset, request, timing_searches=timing
    )[0]
    grouping = dataset.run.grouping
    expected_exclusions = authored if authored is not None else (inherited or None)
    captured = dataset.histogram_observation.source.grouping
    assert ("excluded_detectors" in grouping) == (authored is not None)
    assert ("excluded_detectors" in captured) == (expected_exclusions is not None)
    assert captured.get("excluded_detectors") == expected_exclusions
    assert grouping["t0_policy"] == request["t0_policy"]
    assert grouping["good_window_policy"] == request["good_window_policy"]
    assert grouping["t0_bin"] == t0
    assert grouping["t_good_offset"] == offset
    assert grouping["first_good_bin"] == t0 + offset
    assert grouping["last_good_bin"] == (136 if narrow_window else 212)
    if exact_t0 is None:
        assert "t0_time_us" not in grouping
    else:
        assert grouping["t0_time_us"] == pytest.approx(exact_t0)
    width = dataset.run.histograms[0].bin_width
    assert dataset.time[0] == pytest.approx((1 + offset) * width - (0.002 if exact_t0 else 0))
    for key in ("t0_bin", "first_good_bin", "last_good_bin", "t_good_offset", "t0_time_us"):
        assert dataset.histogram_observation.source.grouping.get(key) == grouping.get(key)
    saved = MainWindow()
    payload = saved._extract_grouping_overrides(dataset)
    recipe = dataset.effective_recipe
    replayed = combine_mapped_periods(originals, mapping)
    assert saved._apply_grouping_settings_to_dataset(
        replayed, PreparedGrouping(payload), timing_searches=timing
    )[0]
    assert replayed.effective_recipe == recipe
    assert wizard_observation_identity(replayed) == wizard_observation_identity(dataset)
    for actual, original in zip(
        (replayed.time, replayed.asymmetry, replayed.error),
        (dataset.time, dataset.asymmetry, dataset.error),
        strict=True,
    ):
        np.testing.assert_array_equal(actual, original)


@pytest.mark.parametrize(
    ("mode", "failure"),
    [
        ("auto_detect", "search"),
        ("auto_detect", "support"),
        ("auto_detect", "held_support"),
        ("from_file", None),
    ],
)
def test_grouping_checks_only_selected_timing_before_publishing(qapp, monkeypatch, mode, failure):
    import asymmetry.gui.mainwindow as mainwindow_module

    first, second = gps_pair_timing_dataset(4700), gps_pair_timing_dataset(4701)
    if failure == "search":
        second.run.histograms[2].counts[:] = 0
    elif failure == "support":
        for key in ("detector_first_good_bins", "detector_last_good_bins"):
            second.run.grouping[key][2:4] = [130, 130]
    elif failure == "held_support":
        for dataset in (first, second):
            green = gps_pair_timing_dataset()
            if dataset is second:
                for hist in green.run.histograms[2:4]:
                    hist.good_bin_start = hist.good_bin_end = 130
            dataset.run.grouping["period_histograms"] = [
                dataset.run.histograms,
                green.run.histograms,
            ]
    else:
        second.run.grouping["detector_t0_sources"] = ["file"] * 4 + ["missing", "file"]
    window = MainWindow()
    for dataset in (first, second):
        window._data_browser.add_dataset(dataset)
    profile = profile_from_payload(
        first.run.grouping, "GPS", profile_fingerprint_for_run(first.run), active=True
    )
    window._grouping_profiles = [profile]
    request = {
        "run_numbers": [4700, 4701],
        "groups": first.run.grouping["groups"],
        "forward_group": 3,
        "backward_group": 4,
        "t0_policy": {"mode": mode},
        "period_mode": "green_plus_red" if failure == "held_support" else "red",
        "good_window_policy": {"mode": "from_file"},
    }

    class AcceptedDialog:
        DialogCode = QDialog.DialogCode
        t0_apply_warnings = ()

        def __init__(self, *args, **kwargs):
            pass

        def exec(self):
            return self.DialogCode.Accepted

        def get_grouping_result(self):
            return request

        def get_profile_result(self):
            edited = profile_from_payload(request, profile.name, profile.fingerprint, active=True)
            return {"profile": edited, "assignments": {4700: "GPS", 4701: "GPS"}}

    monkeypatch.setattr(mainwindow_module, "GroupingDialog", AcceptedDialog)
    if mode == "from_file":

        def unexpected_search(*_args, **_kwargs):
            raise AssertionError("A missing spectator anchor must not trigger a timing scan.")

        monkeypatch.setattr(mainwindow_module, "search_t0_with_progress", unexpected_search)
    before = [
        (
            deepcopy(ds.metadata),
            ds.run.grouping,
            tuple(map(np.copy, (ds.time, ds.asymmetry, ds.error))),
        )
        for ds in (first, second)
    ]
    window._open_shared_grouping_dialog(selected_run_number=4700)
    if failure:
        assert window._grouping_profiles[0] is profile
        message = {
            "search": "Automatic t0 unavailable for selected channels 3",
            "support": "Selected channels have empty good-bin support",
            "held_support": "Selected channels have empty good-bin support",
        }
        assert message[failure] in window.statusBar().currentMessage()
        for ds, (metadata, grouping, arrays) in zip((first, second), before, strict=True):
            assert ds.metadata == metadata
            assert ds.run.grouping is grouping
            for actual, original in zip((ds.time, ds.asymmetry, ds.error), arrays, strict=True):
                np.testing.assert_array_equal(actual, original)
    else:
        assert second.run.grouping["t0_bin"] == 124
        assert second.time[0] == pytest.approx(0.096)


def test_held_followers_keep_distinct_peaks_when_editing_override(qapp, monkeypatch):
    first = gps_pair_timing_dataset(4700)
    second = gps_pair_timing_dataset(4701)
    overridden = gps_pair_timing_dataset(4702)
    for dataset in (first, second):
        green = gps_pair_timing_dataset(bin_shift=4)
        dataset.run.grouping["period_histograms"] = [dataset.run.histograms, green.run.histograms]
        dataset.run.grouping["period_mode"] = "red"
    for hist in second.run.histograms[2:4]:
        hist.counts[:] = 10
        hist.counts[138] = 500
    profile = profile_from_payload(
        {
            **first.run.grouping,
            "forward_group": 3,
            "backward_group": 4,
            "t0_policy": {"mode": "auto_detect"},
        },
        "GPS",
        profile_fingerprint_for_run(first.run),
        active=True,
    )
    window = MainWindow()
    window._grouping_profiles = [profile]
    for dataset in (first, second, overridden):
        dataset.metadata["grouping_profile"] = profile.name
        window._data_browser.add_dataset(dataset)
    overridden.metadata["grouping_overrides"] = True

    def accept(dialog):
        assert dialog._editing_target() == overridden.run_number
        assert "period_histograms" not in dialog.get_grouping_result()
        return dialog.DialogCode.Accepted

    monkeypatch.setattr(GroupingDialog, "exec", accept)
    window._open_shared_grouping_dialog(selected_run_number=overridden.run_number)
    assert first.run.grouping["effective_detector_t0_bins"][2:4] == [125, 126]
    assert second.run.grouping["effective_detector_t0_bins"][2:4] == [138, 138]


def test_reassigned_held_profile_alpha_uses_prepared_timing(qapp, monkeypatch):
    from PySide6.QtCore import QThread

    import asymmetry.core.transform.t0 as timing_module
    import asymmetry.gui.mainwindow as mainwindow_module

    dataset = gps_pair_timing_dataset(4700)
    green = gps_pair_timing_dataset(bin_shift=4)
    dataset.run.grouping["period_histograms"] = [dataset.run.histograms, green.run.histograms]
    fingerprint = profile_fingerprint_for_run(dataset.run)
    closed = profile_from_payload(dataset.run.grouping, "GPS", fingerprint, active=True)
    assigned = profile_from_payload(
        {
            **dataset.run.grouping,
            "forward_group": 3,
            "backward_group": 4,
            "period_mode": "green_minus_red",
            "t0_policy": {"mode": "auto_detect"},
            "alpha_policy": {"mode": "per_run_estimate"},
        },
        "Held",
        fingerprint,
    )
    window = MainWindow()
    window._grouping_profiles = [closed, assigned]
    window._data_browser.add_dataset(dataset)

    class AcceptedDialog:
        DialogCode = QDialog.DialogCode
        t0_apply_warnings = ()

        def __init__(self, *args, **kwargs):
            pass

        def exec(self):
            return self.DialogCode.Accepted

        def get_grouping_result(self):
            return {"run_numbers": [], "forward_group": 1, "backward_group": 2}

        def get_profile_result(self):
            return {
                "profile": closed,
                "assignments": {4700: "Held"},
                "newly_assigned": {4700: "Held"},
            }

    scans = []
    find = timing_module.find_t0_for_run

    def scan(histograms, metadata, **kwargs):
        assert QThread.currentThread() != qapp.thread()
        scans.append(int(np.argmax(histograms[0].counts)))
        return find(histograms, metadata, **kwargs)

    monkeypatch.setattr(mainwindow_module, "GroupingDialog", AcceptedDialog)
    monkeypatch.setattr(timing_module, "find_t0_for_run", scan)
    window._open_shared_grouping_dialog(selected_run_number=4700)
    assert scans == [132, 136]
    assert dataset.run.grouping["alpha_method"] == "per_run_estimate"
    assert dataset.run.grouping["effective_detector_t0_bins"][2:4] == [125, 126]

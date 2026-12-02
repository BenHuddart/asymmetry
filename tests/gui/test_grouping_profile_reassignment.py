"""Named profile moves preserve the acquisition and commit one run at a time."""

from copy import deepcopy

import numpy as np
import pytest

pytest.importorskip("PySide6")

from PySide6.QtWidgets import QDialog, QInputDialog

from asymmetry.core.project.grouping_timing import TimeZeroDetectionCancelledError
from asymmetry.core.project.profiles import (
    AlphaPolicy,
    profile_fingerprint_for_run,
    profile_from_payload,
)
from asymmetry.core.project.schema import save_project
from asymmetry.gui import mainwindow
from asymmetry.gui.mainwindow import MainWindow
from asymmetry.gui.windows.grouping_dialog import GroupingDialog
from tests.gui.source_replay import sample_decoder
from tests.gui.test_grouping_good_window import gps_pair_timing_dataset

pytestmark = pytest.mark.gui


@pytest.fixture
def profile_project(qapp):
    window = MainWindow()
    yield window
    window._clear_dirty()
    window.close()


def gps_profiles(window, *datasets, target_timing="from_file", target_pair=(3, 4)):
    projections = [
        {"label": "Longitudinal", "forward_group": 2, "backward_group": 1},
        {"label": "Vertical", "forward_group": 3, "backward_group": 4},
    ]
    run = datasets[0].run
    fingerprint = profile_fingerprint_for_run(run)
    request = dict(run.grouping, projections=projections, t0_policy={"mode": "from_file"})
    source = profile_from_payload(request, "Longitudinal", fingerprint, active=True)
    target = profile_from_payload(
        dict(
            request,
            forward_group=target_pair[0],
            backward_group=target_pair[1],
            t0_policy={"mode": target_timing},
        ),
        "Vertical",
        fingerprint,
        active=False,
    )
    window._grouping_profiles = [source, target]
    for dataset in datasets:
        grouping = dataset.run.grouping
        grouping.update(projections=projections, vector_axis=source.name)
        assert window._apply_grouping_settings_to_dataset(dataset, grouping)[0]
        dataset.metadata["grouping_profile"] = source.name
        window._data_browser.add_dataset(dataset)
    return source, target


def reassign(window, monkeypatch, entry, numbers, name):
    if entry == "browser":
        window._data_browser.select_runs(numbers)
        menu = window._data_browser._create_table_context_menu()
        action = next(a for a in menu.actions() if a.text() == "Assign Grouping Profile")
        next(a for a in action.menu().actions() if a.text() == name).trigger()
        return

    def accept(dialog):
        if entry.startswith("delete_source"):
            dialog._on_delete_profile()
        else:
            dialog._scope_panel.assign_runs(numbers, name)
            if entry == "edited_profile":
                dialog._draft_dirty = False
                assert dialog._load_stored_profile_into_draft(name)
        return QDialog.Accepted

    monkeypatch.setattr(GroupingDialog, "exec", accept)
    window._open_shared_grouping_dialog(selected_run_number=numbers[0])


def observations(dataset):
    return dataset.time, dataset.asymmetry, dataset.error


def assert_target_pair(dataset, name):
    assert dataset.metadata["grouping_profile"] == name
    grouping = dataset.run.grouping
    assert (grouping["forward_group"], grouping["backward_group"]) == (3, 4)
    assert grouping["vector_axis"] == "Vertical"
    assert grouping["t0_bin"] == 124
    assert grouping["first_good_bin"] == 130
    assert "effective_detector_t0_bins" not in grouping
    assert dataset.time[0] == pytest.approx(0.096)
    recipe = dataset.effective_recipe.to_dict()
    assert recipe["periods"]["red"]["groups"] == {"forward": [2], "backward": [3]}


@pytest.mark.parametrize("entry", ["browser", "grouping", "edited_profile"])
def test_profile_reassignment_reduces_the_authored_pair(profile_project, monkeypatch, entry):
    dataset = gps_pair_timing_dataset()
    _, target = gps_profiles(profile_project, dataset)
    reassign(profile_project, monkeypatch, entry, [dataset.run_number], target.name)
    assert_target_pair(dataset, target.name)


@pytest.mark.parametrize(
    "entry", ["browser", "grouping", "edited_profile", "delete_source", "delete_source_implicit"]
)
def test_failed_reassignment_keeps_reduction_and_moves_successful_peer(
    profile_project, monkeypatch, entry
):
    failed, passed = gps_pair_timing_dataset(4700), gps_pair_timing_dataset(4701)
    source, target = gps_profiles(profile_project, failed, passed)
    if entry == "delete_source_implicit":
        failed.metadata.pop("grouping_profile")
    for key in ("detector_first_good_bins", "detector_last_good_bins"):
        failed.run.grouping[key][2:4] = [140, 130]
    prior = failed.run.grouping, failed.effective_recipe, observations(failed)
    if entry == "browser":
        profile_project._plot_panel.set_overlay_enabled(True)
    monkeypatch.setattr(QInputDialog, "getItem", lambda *_: (target.name, True))

    reassign(
        profile_project, monkeypatch, entry, [failed.run_number, passed.run_number], target.name
    )

    assert failed.metadata["grouping_profile"] == source.name
    assert failed.run.grouping is prior[0]
    assert failed.effective_recipe is prior[1]
    for actual, original in zip(observations(failed), prior[2], strict=True):
        assert actual is original
    assert_target_pair(passed, target.name)
    assert "run 4700: Selected channels have empty good-bin support" in (
        profile_project.statusBar().currentMessage()
    )
    assert source.name in {profile.name for profile in profile_project._grouping_profiles}
    if entry == "browser":
        shown = profile_project._plot_panel._current_datasets
        assert not profile_project._plot_panel._vector_subplot_datasets
        assert {
            ds.run_number: ds.histogram_observation.source.grouping["forward_group"] for ds in shown
        } == {failed.run_number: 2, passed.run_number: 3}


@pytest.mark.parametrize("entry", ["browser", "grouping", "edited_profile"])
def test_canceled_reassignment_keeps_prior_pair_and_assignment(profile_project, monkeypatch, entry):
    dataset = gps_pair_timing_dataset()
    source, target = gps_profiles(profile_project, dataset, target_timing="auto_detect")
    grouping, recipe = dataset.run.grouping, dataset.effective_recipe
    arrays = observations(dataset)

    def cancel(*_args, **_kwargs):
        raise TimeZeroDetectionCancelledError("Time-zero detection canceled.")

    monkeypatch.setattr(mainwindow, "search_t0_with_progress", cancel)
    reassign(profile_project, monkeypatch, entry, [dataset.run_number], target.name)

    assert dataset.metadata["grouping_profile"] == source.name
    assert dataset.run.grouping is grouping
    assert dataset.effective_recipe is recipe
    for actual, original in zip(observations(dataset), arrays, strict=True):
        assert actual is original
    assert "Time-zero detection canceled." in profile_project.statusBar().currentMessage()


@pytest.mark.parametrize("target_pair", [(3, 4), (5, 6)])
def test_reassigned_profile_reopens_with_the_same_reduction(
    profile_project, monkeypatch, tmp_path, target_pair
):
    dataset = gps_pair_timing_dataset()
    source_path = tmp_path / "gps_4700.bin"
    source_path.write_bytes(b"synthetic GPS acquisition")
    dataset.run.source_file = dataset.metadata["source_file"] = str(source_path)
    _, target = gps_profiles(profile_project, dataset, target_pair=target_pair)
    original = deepcopy(dataset)
    reassign(profile_project, monkeypatch, "browser", [dataset.run_number], target.name)
    state = profile_project.collect_project_state()
    assert state["datasets"][0]["profile"] == target.name
    assert "grouping_overrides" not in state["datasets"][0]
    project_file = tmp_path / "grouping.asymp"
    save_project(state, project_file)

    reopened = MainWindow()
    try:
        monkeypatch.setattr(reopened, "_load_file", sample_decoder(lambda _: deepcopy(original)))
        assert reopened._open_project_file(str(project_file))
        restored = reopened._data_browser.get_dataset(dataset.run_number)
        assert restored.metadata["grouping_profile"] == target.name
        assert (
            tuple(restored.run.grouping[key] for key in ("forward_group", "backward_group"))
            == target_pair
        )
        assert restored.run.grouping["t0_bin"] == dataset.run.grouping["t0_bin"]
        assert restored.effective_recipe.identity == dataset.effective_recipe.identity
        for actual, expected in zip(observations(restored), observations(dataset), strict=True):
            np.testing.assert_array_equal(actual, expected)
    finally:
        reopened._clear_dirty()
        reopened.close()


@pytest.mark.parametrize("entry", ["browser", "edited_profile"])
def test_canceling_observation_snapshot_keeps_staged_reassignment_private(
    profile_project, monkeypatch, entry
):
    dataset = gps_pair_timing_dataset()
    source, target = gps_profiles(profile_project, dataset)
    grouping, recipe = dataset.run.grouping, dataset.effective_recipe
    arrays = observations(dataset)

    def cancel(candidate, **_options):
        assert candidate.grouping["t0_bin"] == 124
        assert candidate.grouping["forward_group"] == 3
        raise ValueError("Histogram observation snapshot cancelled")

    monkeypatch.setattr(mainwindow, "capture_histogram_observation", cancel)
    reassign(profile_project, monkeypatch, entry, [dataset.run_number], target.name)

    assert dataset.metadata["grouping_profile"] == source.name
    assert dataset.run.grouping is grouping
    assert dataset.effective_recipe is recipe
    for actual, original in zip(observations(dataset), arrays, strict=True):
        assert actual is original
    assert (
        "Histogram observation snapshot cancelled" in profile_project.statusBar().currentMessage()
    )


@pytest.mark.parametrize("entry", ["browser", "grouping"])
def test_retargeting_released_run_preserves_explicit_manual_timing(
    profile_project, monkeypatch, entry
):
    dataset = gps_pair_timing_dataset()
    _, target = gps_profiles(profile_project, dataset)
    request = dict(
        dataset.run.grouping,
        t0_policy={"mode": "manual", "offset_bins": 3},
    )
    assert profile_project._apply_grouping_settings_to_dataset(dataset, request)[0]
    dataset.metadata["grouping_overrides"] = True
    grouping, recipe = dataset.run.grouping, dataset.effective_recipe
    arrays = observations(dataset)

    reassign(profile_project, monkeypatch, entry, [dataset.run_number], target.name)

    assert dataset.metadata["grouping_profile"] == target.name
    assert dataset.metadata["grouping_overrides"] is True
    assert dataset.run.grouping is grouping
    assert grouping["effective_detector_t0_bins"][:2] == [133, 133]
    assert dataset.effective_recipe is recipe
    for actual, original in zip(observations(dataset), arrays, strict=True):
        assert actual is original


def test_reassignment_uses_authored_pair_without_matching_projection(profile_project, monkeypatch):
    dataset = gps_pair_timing_dataset()
    _, target = gps_profiles(profile_project, dataset, target_pair=(5, 6))

    reassign(profile_project, monkeypatch, "browser", [dataset.run_number], target.name)

    grouping = dataset.run.grouping
    assert dataset.metadata["grouping_profile"] == target.name
    assert (grouping["forward_group"], grouping["backward_group"]) == (5, 6)
    assert "vector_axis" not in grouping
    assert grouping["t0_bin"] == 122
    red = dataset.effective_recipe.to_dict()["periods"]["red"]
    assert red["groups"] == {"forward": [4], "backward": [5]}
    profile_project._render_current_selection_plot()
    profile_project._view_bunch_spin.setValue(2)
    profile_project._data_browser.select_runs([dataset.run_number])
    assert not profile_project._plot_panel._vector_subplot_datasets
    assert profile_project._current_single_fit_projection() is None
    for shown in (
        profile_project._plot_panel._current_dataset,
        profile_project._fit_panel.single_dataset(),
    ):
        assert shown.histogram_observation.source.grouping["forward_group"] == 5


def test_selecting_an_unselected_move_preserves_the_new_pair(profile_project, monkeypatch):
    first, moved = gps_pair_timing_dataset(4700), gps_pair_timing_dataset(4701)
    _, target = gps_profiles(profile_project, first, moved)
    profile_project._data_browser.select_runs([first.run_number])
    reassign(profile_project, monkeypatch, "grouping", [moved.run_number], target.name)

    profile_project._data_browser.select_runs([moved.run_number])
    profile_project._view_bunch_spin.setValue(2)

    assert_target_pair(moved, target.name)
    assert profile_project._current_single_fit_projection() == "Vertical"
    fitted = profile_project._fit_panel.single_dataset()
    assert fitted.histogram_observation.source.grouping["forward_group"] == 3


def test_target_must_disambiguate_duplicate_projection_balances(profile_project, monkeypatch):
    dataset = gps_pair_timing_dataset()
    source, target = gps_profiles(profile_project, dataset)
    target.forward_group, target.backward_group = 2, 1
    target.projections = [
        {"label": label, "forward_group": 2, "backward_group": 1, "alpha": alpha}
        for label, alpha in [("Longitudinal", 1.0), ("Alias", 2.0)]
    ]
    original = dataset.effective_recipe

    reassign(profile_project, monkeypatch, "browser", [dataset.run_number], target.name)
    assert dataset.metadata["grouping_profile"] == source.name
    assert dataset.effective_recipe is original
    assert "unambiguous projection alpha" in profile_project.statusBar().currentMessage()

    target.extra["vector_axis"] = "Alias"
    reassign(profile_project, monkeypatch, "browser", [dataset.run_number], target.name)
    assert dataset.run.grouping["vector_axis"] == "Alias"
    assert dataset.histogram_observation.source.grouping["alpha"] == pytest.approx(2.0)


def test_retarget_released_run_then_apply_on_another_instrument(profile_project, monkeypatch):
    released, other = gps_pair_timing_dataset(4700), gps_pair_timing_dataset(4701)
    source, target = gps_profiles(profile_project, released)
    released.metadata["grouping_overrides"] = True
    grouping, recipe = released.run.grouping, released.effective_recipe
    other.run.metadata["instrument"] = other.metadata["instrument"] = "DOLLY"
    assert not profile_fingerprint_for_run(other.run).matches(target.fingerprint)
    profile_project._data_browser.add_dataset(other)

    def accept(dialog):
        dialog._scope_panel.assign_runs([released.run_number], target.name)
        monkeypatch.setattr(dialog, "_confirm_discard_before_switch", lambda: True)
        dialog._on_instrument_combo_activated(1)
        assert other.run_number in dialog._scope_panel.inheriting_run_numbers()
        return QDialog.Accepted

    monkeypatch.setattr(GroupingDialog, "exec", accept)
    profile_project._open_shared_grouping_dialog(selected_run_number=released.run_number)

    assert released.metadata["grouping_profile"] == target.name
    assert released.metadata["grouping_overrides"] is True
    assert released.run.grouping is grouping
    assert released.effective_recipe is recipe
    assert source.name in {profile.name for profile in profile_project._grouping_profiles}


@pytest.mark.parametrize("entry", ["browser", "grouping", "edited_profile"])
def test_view_refresh_failure_does_not_report_committed_move_as_rejected(
    profile_project, monkeypatch, entry
):
    dataset = gps_pair_timing_dataset()
    _, target = gps_profiles(profile_project, dataset)
    profile_project._data_browser.select_runs([dataset.run_number])
    profile_project._clear_dirty()
    invalidated = []
    monkeypatch.setattr(profile_project, "_invalidate_fft_after_regroup", invalidated.extend)

    def cancel(_dataset):
        raise ValueError("Reference input check cancelled")

    monkeypatch.setattr(profile_project, "_single_fit_dataset", cancel)
    if entry == "browser":
        profile_project._on_assign_profile_requested([dataset.run_number], target.name)
    else:
        reassign(profile_project, monkeypatch, entry, [dataset.run_number], target.name)

    assert_target_pair(dataset, target.name)
    assert profile_project._dirty
    assert invalidated == [dataset.run_number]
    log = profile_project._log_panel.to_plain_text()
    assert "View refresh failed: Reference input check cancelled" in log
    assert "Grouping profile not assigned" not in log


def test_default_profile_import_uses_its_pair_and_balance_on_reopen(
    profile_project, monkeypatch, tmp_path
):
    template, imported = gps_pair_timing_dataset(4700), gps_pair_timing_dataset(4702)
    source, target = gps_profiles(profile_project, template)
    target.projections = [
        {"label": "P_z", "forward_group": 2, "backward_group": 1},
        {"label": "P_y", "forward_group": 3, "backward_group": 4},
    ]
    target.alpha_policy = AlphaPolicy(value=1.37)
    profile_project._grouping_profiles = [source.with_active(False), target.with_active(True)]
    path = tmp_path / "gps_4702.bin"
    path.write_bytes(b"synthetic GPS acquisition")
    imported.run.source_file = imported.metadata["source_file"] = str(path)
    imported.run.grouping.update(projections=target.projections, vector_axis="P_z", alpha_y=9.0)
    acquired = deepcopy(imported)
    monkeypatch.setattr(
        profile_project, "_load_paths_with_progress", lambda requests: {requests[0]: imported}
    )
    profile_project._load_files([str(path)])
    profile_project._data_browser.select_runs([template.run_number])

    def assert_default_reduction(dataset):
        grouping = dataset.run.grouping
        assert dataset.metadata["grouping_profile"] == target.name
        assert grouping["vector_axis"] == "P_y"
        assert grouping["alpha_y"] == pytest.approx(1.37)
        assert grouping["t0_bin"] == 124
        assert dataset.time[0] == pytest.approx(0.096)

    assert_default_reduction(imported)
    state = profile_project.collect_project_state()
    project = tmp_path / "inherited.asymp"
    save_project(state, project)
    reopened = MainWindow()
    try:
        monkeypatch.setattr(reopened, "_load_file", sample_decoder(lambda _: deepcopy(acquired)))
        assert reopened._open_project_file(str(project))
        restored = reopened._data_browser.get_dataset(imported.run_number)
        assert_default_reduction(restored)
        assert restored.effective_recipe.identity == imported.effective_recipe.identity
        for actual, expected in zip(observations(restored), observations(imported), strict=True):
            np.testing.assert_array_equal(actual, expected)
    finally:
        reopened._clear_dirty()
        reopened.close()


@pytest.mark.parametrize("hidden", [False, True])
def test_profile_deletion_considers_consumers_of_the_same_fingerprint_only(
    profile_project, monkeypatch, hidden
):
    dataset = gps_pair_timing_dataset()
    source, target = gps_profiles(profile_project, dataset)
    consumer = gps_pair_timing_dataset(4701)
    if hidden:
        profile_project._data_browser._combined_source_datasets[8000] = [consumer]
    else:
        consumer.run.metadata["instrument"] = consumer.metadata["instrument"] = "DOLLY"
        fingerprint = profile_fingerprint_for_run(consumer.run)
        assert not fingerprint.matches(source.fingerprint)
        other = profile_from_payload(consumer.run.grouping, source.name, fingerprint)
        profile_project._grouping_profiles.append(other)
        consumer.metadata["grouping_profile"] = other.name
        profile_project._data_browser.add_dataset(consumer)
    monkeypatch.setattr(QInputDialog, "getItem", lambda *_: (target.name, True))

    reassign(profile_project, monkeypatch, "delete_source", [dataset.run_number], target.name)

    assert_target_pair(dataset, target.name)
    assert consumer.metadata["grouping_profile"] == source.name
    (remaining,) = [p for p in profile_project._grouping_profiles if p.name == source.name]
    assert remaining.fingerprint.matches(source.fingerprint) == hidden

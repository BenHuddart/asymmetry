"""Named profile moves preserve the acquisition and commit one run at a time."""

from copy import deepcopy

import numpy as np
import pytest

pytest.importorskip("PySide6")

from PySide6.QtWidgets import QDialog, QInputDialog

from asymmetry.core.project.grouping_timing import TimeZeroDetectionCancelledError
from asymmetry.core.project.profiles import profile_fingerprint_for_run, profile_from_payload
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
        if entry == "delete_source":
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


@pytest.mark.parametrize("entry", ["browser", "grouping", "edited_profile", "delete_source"])
def test_failed_reassignment_keeps_reduction_and_moves_successful_peer(
    profile_project, monkeypatch, entry
):
    failed, passed = gps_pair_timing_dataset(4700), gps_pair_timing_dataset(4701)
    source, target = gps_profiles(profile_project, failed, passed)
    for key in ("detector_first_good_bins", "detector_last_good_bins"):
        failed.run.grouping[key][2:4] = [140, 130]
    prior = failed.run.grouping, failed.effective_recipe, observations(failed)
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


def test_reassigned_profile_reopens_with_the_same_reduction(profile_project, monkeypatch, tmp_path):
    dataset = gps_pair_timing_dataset()
    source_path = tmp_path / "gps_4700.bin"
    source_path.write_bytes(b"synthetic GPS acquisition")
    dataset.run.source_file = dataset.metadata["source_file"] = str(source_path)
    _, target = gps_profiles(profile_project, dataset)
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
        assert_target_pair(restored, target.name)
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

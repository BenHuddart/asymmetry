"""Import and reopen legacy NeXus grouping through the desktop project path."""

import warnings

import h5py
import numpy as np
import pytest

from asymmetry.core.instruments.resolution import resolve_instrument
from asymmetry.core.io.nexus_grouping import NexusGroupingWarning
from asymmetry.core.project import save_project
from asymmetry.core.project.calibration import PreparedGrouping
from asymmetry.core.workflow import apply_grouping_preset
from asymmetry.gui.mainwindow import MainWindow
from asymmetry.gui.windows.grouping.dialog import GroupingDialog
from asymmetry.gui.windows.grouping.profile_bridge import payload_matches_preset
from tests.io.test_nexus_grouping_declarations import grouping_file, legacy_zero_grouping_file

pytestmark = pytest.mark.gui


@pytest.mark.parametrize("edit_grouping", [False, True])
def test_legacy_grouping_import_and_project_reopen(qapp, tmp_path, edit_grouping):
    source = tmp_path / "synthetic.nxs"
    raw = legacy_zero_grouping_file(source, instrument="HiFi")
    window = MainWindow()
    try:
        with pytest.warns(NexusGroupingWarning):
            window._load_files([str(source)])
        dataset = window._data_browser.get_dataset(42)
        message = "The file’s detector-grouping table contains only zeros. Applied the standard HiFi forward/backward grouping."
        assert message in window._log_panel.to_plain_text()
        dialog = GroupingDialog([dataset], parent=window)
        assert dialog._preset_combo.currentText() == "Longitudinal"
        assert payload_matches_preset(
            dataset.run.grouping, dialog._current_instrument_layout(), "Longitudinal"
        )
        dialog.close()

        if edit_grouping:
            edited = apply_grouping_preset(dataset, "Transverse (Vector)")
            applied, _ = window._apply_grouping_settings_to_dataset(
                dataset, PreparedGrouping(edited.run.grouping)
            )
            assert applied

        grouping = dataset.run.grouping
        project = tmp_path / "legacy.asymp"
        state = window.collect_project_state()
        payload = state["datasets"][0]["grouping_overrides"]
        assert payload["nexus_grouping_declaration"] == {"values": [0] * 64, "available": 1}
        provenance = payload.get("grouping_provenance")
        if edit_grouping:
            assert provenance is None
        else:
            assert provenance["fallback_reason"] == "nexus_v1_all_zero"
            assert provenance["profile_revision"] == "2"
        save_project(state, project)
        window._clear_dirty()
        with warnings.catch_warnings():
            warnings.simplefilter("error", NexusGroupingWarning)
            window._open_project_file(str(project))
        reopened = window._data_browser.get_dataset(42)
        expected_preset = "Transverse (Vector)" if edit_grouping else "Longitudinal"
        assert reopened.run.grouping["grouping_preset"] == expected_preset
        assert reopened.run.grouping["groups"] == grouping["groups"]
        assert reopened.run.grouping["group_names"] == grouping["group_names"]
        assert reopened.run.grouping.get("grouping_provenance") == provenance
        assert (
            reopened.run.grouping["nexus_grouping_declaration"]
            == payload["nexus_grouping_declaration"]
        )
        recipe = reopened.effective_recipe.to_dict()
        if edit_grouping:
            assert recipe["operation"] == "red"
            assert "grouping_provenance" not in recipe["periods"]["red"]
        else:
            assert recipe["operation"] == "quick_fb_asymmetry"
            assert recipe["grouping_provenance"] == provenance
            assert reopened.effective_recipe == dataset.effective_recipe
            np.testing.assert_array_equal(reopened.time, dataset.time)
            np.testing.assert_array_equal(reopened.asymmetry, dataset.asymmetry)
            np.testing.assert_array_equal(reopened.error, dataset.error)
        np.testing.assert_array_equal([h.counts for h in reopened.run.histograms], raw)
    finally:
        window._clear_dirty()
        window.close()


@pytest.mark.parametrize("saved_override", [True, False])
def test_legacy_grouping_replay_respects_saved_names(qapp, tmp_path, saved_override):
    source = tmp_path / "synthetic.nxs"
    legacy_zero_grouping_file(source, instrument="HiFi")
    window = MainWindow()
    try:
        with pytest.warns(NexusGroupingWarning):
            window._load_files([str(source)])
        state = window.collect_project_state()
        entry = state["datasets"][0]
        if saved_override:
            entry["grouping_overrides"].pop("group_names")
        else:
            entry.pop("grouping_overrides")
        project = tmp_path / "legacy.asymp"
        save_project(state, project)
        window._clear_dirty()
        with warnings.catch_warnings():
            warnings.simplefilter("error", NexusGroupingWarning)
            window._open_project_file(str(project))
        dataset = window._data_browser.get_dataset(42)
        dialog = GroupingDialog([dataset], parent=window)
        if saved_override:
            assert dialog._preset_combo.currentIndex() == -1
            assert dialog._preset_combo.placeholderText() == "Custom"
            assert "group_names" not in dataset.run.grouping
        else:
            assert dialog._preset_combo.currentText() == "Longitudinal"
            assert dataset.run.grouping["group_names"] == {1: "Forward", 2: "Backward"}
        dialog.close()
    finally:
        window._clear_dirty()
        window.close()


def test_ad_hoc_grouping_template_does_not_transfer_legacy_file_provenance(qapp, tmp_path):
    legacy = tmp_path / "legacy.nxs"
    declared = tmp_path / "declared.nxs"
    legacy_zero_grouping_file(legacy, instrument="HiFi")
    grouping_file(declared, "v1", instrument="HiFi", table=[1] * 32 + [2] * 32)
    with h5py.File(declared, "r+") as handle:
        handle["run/number"][()] = 43
    window = MainWindow()
    try:
        with pytest.warns(NexusGroupingWarning):
            window._load_files([str(legacy)])
        window._load_files([str(declared)])
        first = window._data_browser.get_dataset(42)
        second = window._data_browser.get_dataset(43)
        assert first.run.grouping["grouping_provenance"]["fallback_reason"] == "nexus_v1_all_zero"
        assert "nexus_grouping_declaration" not in second.run.grouping
        assert "grouping_provenance" not in second.run.grouping
    finally:
        window._clear_dirty()
        window.close()


@pytest.mark.parametrize(
    ("instrument", "detectors", "matches_instrument"),
    [("MuSR", 64, False), ("Unknown", 96, False), ("EMU", 64, False), ("EMU", 96, True)],
)
def test_project_template_preserves_file_grouping_on_skip(
    qapp, tmp_path, instrument, detectors, matches_instrument
):
    template = tmp_path / "emu51343.nxs"
    incoming = tmp_path / f"{instrument.lower()}17294.nxs"
    grouping_file(template, "v1", instrument="EMU", count=96, table=[1] * 48 + [2] * 48)
    grouping_file(
        incoming,
        "v1",
        instrument=instrument,
        count=detectors,
        table=[1, 2] * (detectors // 2),
    )
    for path, run_number in [(template, 51343), (incoming, 17294)]:
        with h5py.File(path, "r+") as handle:
            handle["run/number"][()] = run_number

    window = MainWindow()
    expected = window._load_file(str(incoming))
    window._load_files([str(template)])
    panel = window._plot_panel
    assert panel._ax.get_legend_handles_labels()[1] == ["51343"]
    if matches_instrument:
        # A different authored payload on the same mapped instrument can still fail.
        window._data_browser.get_dataset(51343).run.grouping["groups"][2].append(97)
    window._load_files([str(incoming)])
    loaded = window._data_browser.get_dataset(17294)

    assert loaded.run.instrument_choice == expected.run.instrument_choice
    assert resolve_instrument(loaded.run).selection == resolve_instrument(expected.run).selection
    assert loaded.run.grouping == expected.run.grouping
    assert panel._header_title_label.text().endswith("17294")
    assert panel._ax.get_legend_handles_labels()[1] == ["17294"]
    log = window._log_panel.to_plain_text()
    assert "Auto-applied existing project grouping to 0 dataset(s); skipped 1." in log
    if not matches_instrument:
        assert "correction_error" not in loaded.metadata
        assert (
            "Run 17294: skipped project grouping because the instrument or detector configuration "
            "does not match the template." in log
        )
    else:
        assert "Detector(s) 97 do not exist" in loaded.metadata["correction_error"]

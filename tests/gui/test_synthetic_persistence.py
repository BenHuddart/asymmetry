"""A synthetic preset can acquire verified file backing without rewriting its fits."""

import threading
import time
from copy import deepcopy

import numpy as np
import pytest
from PySide6.QtCore import QSettings, QThread, QTimer
from PySide6.QtGui import QAction
from PySide6.QtWidgets import QFileDialog, QMessageBox

import asymmetry.core.io.persist_run as persistence
from asymmetry.core.data.acquisition import ContentIdentity
from asymmetry.core.io import load
from asymmetry.core.io.nexus_writer import write_nexus_v1
from asymmetry.core.project import save_project
from asymmetry.core.representation import RepresentationType
from asymmetry.core.simulate import reduce_run_to_dataset
from asymmetry.gui.mainwindow import MainWindow
from asymmetry.gui.utils.curve_records import SINGLE_FIT_ID
from asymmetry.gui.utils.scientific_input import ScientificInputDialog
from asymmetry.gui.windows.simulate_dialog import SimulateDialog
from tests._qt_helpers import wait_for
from tests.gui.test_project_save_synthetic_warning import _add_synthetic
from tests.gui.test_saved_single_fits import _EXP, _fit

pytestmark = pytest.mark.gui


@pytest.fixture
def window(qapp):
    window = MainWindow()
    window.show()
    qapp.processEvents()
    return window


def save_action(browser):
    browser.select_runs({90001})
    menu = browser._create_table_context_menu()
    assert menu is not None
    return next((action for action in menu.actions() if action.text() == "Save as NeXus…"), None)


@pytest.mark.parametrize("source", ["built-in", "filtered built-in", "file-backed"])
def test_generate_confirms_template_selects_plots_and_logs_the_new_run(
    window, qapp, monkeypatch, tmp_path, source
):
    browser = window._data_browser
    number = 90001
    template = "ideal_pulsed_fb"
    description = "the built-in template ‘Ideal pulsed F/B (ISIS-style)’"
    if source == "file-backed":
        from asymmetry.core.simulate import build_builtin_template, simulate_run

        template = 1276
        description = "run 1276"
        run = simulate_run(
            build_builtin_template("ideal_pulsed_fb", n_bins=256, bin_width_us=0.04),
            lambda time: np.zeros_like(time),
            total_events=1_000_000,
            run_number=template,
        )
        path = tmp_path / "MUSR00001276.nxs"
        write_nexus_v1(run, path)
        window._load_files([str(path)])
        wait_for(lambda: not window._bulk_load_active, qapp)
        assert browser.get_dataset(template).run.source_file == str(path)
    if source == "filtered built-in":
        _add_synthetic(window)
        browser.select_runs({90001})
        visible_label = browser._table.item(0, 0).text()
        browser._column_filters[0] = {visible_label}
        browser._apply_row_visibility()
        number = 90002

    def generate(dialog):
        dialog._template_combo.setCurrentIndex(dialog._template_combo.findData(template))
        dialog._events_spin.setValue(1.25)
        dialog._seed_spin.setValue(17)
        dialog._generate_button.click()
        wait_for(lambda: browser.get_dataset(number) is not None, qapp)
        confirmation.append(dialog._status_label.text())
        return 0

    confirmation = []
    monkeypatch.setattr(SimulateDialog, "exec", generate)
    action = next(
        action
        for action in window.findChildren(QAction)
        if action.text() == "Generate Synthetic Run…"
    )
    action.trigger()

    dataset = browser.get_dataset(number)
    log = window._log_panel._text.toPlainText()
    assert confirmation == [f"Generated SIM {number} from {description} (1.25 MEv, seed 17)."]
    assert f"Generated synthetic run SIM {number} from {description} (seed 17)." in log
    if source == "filtered built-in":
        assert browser._column_filters == {0: {visible_label}}
        assert browser._table.isRowHidden(1)
        assert browser.get_selected_datasets() == []
    else:
        assert browser.get_selected_datasets() == [dataset]
    assert window._current_dataset is dataset
    assert window._plot_panel._current_dataset is dataset


def test_preset_has_save_route(window, qapp):
    _add_synthetic(window)
    assert save_action(window._data_browser) is not None


def test_save_as_nexus_remembers_the_verified_export_folder(window, tmp_path, monkeypatch):
    _add_synthetic(window)
    browser = window._data_browser
    previous = tmp_path / "exports"
    previous.mkdir()
    settings = QSettings()
    settings.setValue("io/last_export_dir", str(previous))
    selected = tmp_path / "preset"
    suggestions = []

    def select_destination(parent, title, suggested, file_filter):
        suggestions.append(suggested)
        return str(selected), file_filter

    monkeypatch.setattr(QFileDialog, "getSaveFileName", select_destination)
    save_action(browser).trigger()

    assert suggestions == [str(previous / "SIM90001.nxs")]
    assert browser.get_dataset(90001).run.source_file == str(selected.with_suffix(".nxs"))
    assert selected.with_suffix(".nxs").is_file()
    assert settings.value("io/last_export_dir", "", str) == str(selected.parent)


def test_path_without_capture_stays_unsaved(window, qapp, tmp_path):
    _add_synthetic(window)
    window._data_browser.get_dataset(90001).run.source_file = str(tmp_path / "absent.nxs")
    assert window._unsaved_synthetic_run_labels()


@pytest.mark.parametrize("legacy_provenance", [False, True], ids=["current", "legacy"])
def test_verified_save_preserves_settings_history_and_actual_project_reopen(
    window, qapp, tmp_path, monkeypatch, legacy_provenance
):
    _add_synthetic(window)
    browser = window._data_browser
    ds = browser.get_dataset(90001)
    ds.run.grouping["alpha"] = 1.17
    if legacy_provenance:
        ds.run.metadata["simulation"].pop("template_label", None)
    ds = reduce_run_to_dataset(ds.run)
    browser.add_dataset(ds)
    window._on_dataset_selected(90001)
    _fit(window, _EXP)
    rep = window._project_model.representation(90001, RepresentationType.TIME_FB_ASYMMETRY)
    history = deepcopy(rep.fit_set(None).to_dict())
    old_recipe = ds.effective_recipe
    old_observation = ds.histogram_observation
    raw = [hist.counts.copy() for hist in ds.run.histograms]
    metadata = deepcopy(ds.run.metadata)
    grouping = deepcopy(ds.run.grouping)
    path = tmp_path / "preset.nxs"
    monkeypatch.setattr(QFileDialog, "getSaveFileName", lambda *a: (str(path), ""))
    save_action(browser).trigger()
    assert ds.run.source_file == str(path)
    identity = ContentIdentity.read(path)
    assert ds.run.source_binding.expected == ds.run.source_binding.observed == identity
    assert ds.run.metadata == metadata
    assert ds.run.grouping == grouping
    assert rep.fit_set(None).to_dict() == history
    assert old_recipe.sources()[0].expected is None
    assert old_observation.source.source_binding.observed is None
    assert ds.histogram_observation.source.source_binding.observed == identity
    assert ds.effective_recipe.sources()[0].expected == identity
    assert window._unsaved_synthetic_run_labels() == []
    assert save_action(browser) is None
    for expected, hist in zip(raw, load(str(path)).run.histograms, strict=True):
        np.testing.assert_array_equal(expected, hist.counts)
    project = tmp_path / "preset.asymp"
    save_project(window.collect_project_state(), project)
    restored = MainWindow()
    restored._open_project_file(str(project))
    reopened = restored._data_browser.get_dataset(90001)
    assert reopened is not None
    assert reopened.run.grouping["alpha"] == 1.17
    file_simulation = reopened.metadata["nexus_fields"]["simulation"]
    assert int(file_simulation["seed"]) == metadata["simulation"]["seed"]
    template_label = file_simulation.get("template_label")
    if isinstance(template_label, bytes):
        template_label = template_label.decode("utf-8")
    assert template_label == metadata["simulation"].get("template_label")
    assert reopened.run.source_binding == ds.run.source_binding
    reopened_rep = restored._project_model.representation(
        90001, RepresentationType.TIME_FB_ASYMMETRY
    )
    assert reopened_rep.fit_set(None).to_dict() == history
    restored._plot_workspace.set_active_view("fb_asymmetry")
    restored._on_dataset_selected(90001)
    restored._on_saved_fit_open_requested(reopened_rep.fit_set(None).open_id)
    assert SINGLE_FIT_ID in restored._plot_panel.stored_fit_ids(90001)
    for expected, hist in zip(raw, reopened.run.histograms, strict=True):
        np.testing.assert_array_equal(expected, hist.counts)
    restored._clear_dirty()
    restored.close()


def test_file_dialog_cancel_keeps_memory_owner(window, qapp, tmp_path, monkeypatch):
    _add_synthetic(window)
    ds = window._data_browser.get_dataset(90001)
    previous = tmp_path / "exports"
    settings = QSettings()
    settings.setValue("io/last_export_dir", str(previous))
    monkeypatch.setattr(QFileDialog, "getSaveFileName", lambda *a: ("", ""))
    save_action(window._data_browser).trigger()
    assert ds.run.source_file == ""
    assert ds.run.source_binding.observed is None
    assert settings.value("io/last_export_dir", "", str) == str(previous)


@pytest.mark.parametrize("failure", ["write", "verification"])
def test_failure_leaves_owner_and_existing_destination_intact(
    window, qapp, tmp_path, monkeypatch, failure
):
    _add_synthetic(window)
    ds = window._data_browser.get_dataset(90001)
    previous = tmp_path / "exports"
    settings = QSettings()
    settings.setValue("io/last_export_dir", str(previous))
    path = tmp_path / "existing.nxs"
    path.write_bytes(b"old destination")
    monkeypatch.setattr(QFileDialog, "getSaveFileName", lambda *a: (str(path), ""))
    messages = []
    monkeypatch.setattr(QMessageBox, "warning", lambda *a: messages.append(a[2]))
    if failure == "write":

        def fail(*args):
            raise OSError("disk full")

        monkeypatch.setattr(persistence, "write_nexus_v1", fail)
    else:
        real = persistence.load

        def corrupt(*args, **kwargs):
            result = real(*args, **kwargs)
            result.run.histograms[0].counts[0] += 1
            return result

        monkeypatch.setattr(persistence, "load", corrupt)
    save_action(window._data_browser).trigger()
    assert messages
    assert settings.value("io/last_export_dir", "", str) == str(previous)
    assert ds.run.source_file == ""
    assert ds.run.source_binding.observed is None
    assert all(hist.counts.flags.writeable for hist in ds.run.histograms)
    assert path.read_bytes() == b"old destination"
    assert list(tmp_path.glob("*.nxs")) == [path]
    assert not list(tmp_path.glob(".*.nxs"))


@pytest.mark.parametrize(
    "change", ["cancel", "remove", "replace", "project", "counts", "grouping", "source"]
)
def test_worker_io_keeps_heartbeat_and_discards_obsolete_completion(
    window, qapp, tmp_path, monkeypatch, change
):
    _add_synthetic(window)
    browser = window._data_browser
    ds = browser.get_dataset(90001)
    path = tmp_path / "captured.nxs"
    previous = tmp_path / "exports"
    settings = QSettings()
    settings.setValue("io/last_export_dir", str(previous))
    monkeypatch.setattr(QFileDialog, "getSaveFileName", lambda *a: (str(path), ""))
    entered = threading.Event()
    release = threading.Event()
    threads = []
    real = persistence.write_nexus_v1

    def write(*args):
        threads.append(QThread.currentThread())
        entered.set()
        assert release.wait(3)
        return real(*args)

    monkeypatch.setattr(persistence, "write_nexus_v1", write)
    beats = []
    timer = QTimer()
    timer.setInterval(1)

    def tick():
        beats.append(time.monotonic())
        if not entered.is_set():
            return
        if change == "cancel":
            browser.findChild(ScientificInputDialog).canceled.emit()
        elif change == "remove":
            browser.clear()
        elif change == "replace":
            browser.add_dataset(reduce_run_to_dataset(deepcopy(ds.run)))
        elif change == "grouping":
            window._apply_grouping_settings_to_dataset(ds, dict(ds.run.grouping, alpha=1.23))
        elif change == "source":
            ds.run.source_file = "different.nxs"
        elif change == "counts":
            ds.run.histograms[0].counts = ds.run.histograms[0].counts + 1
        else:
            from asymmetry.core.representation.project_model import ProjectModel

            browser.set_project_model(ProjectModel())
        release.set()
        timer.stop()

    timer.timeout.connect(tick)
    timer.start()
    save_action(browser).trigger()
    assert beats
    assert threads and all(thread != qapp.thread() for thread in threads)
    assert ds.run.source_file == ("different.nxs" if change == "source" else "")
    assert ds.run.source_binding.observed is None
    assert settings.value("io/last_export_dir", "", str) == str(previous)
    if change == "cancel":
        assert not path.exists()
    assert not list(tmp_path.glob(".*.nxs"))


@pytest.mark.parametrize("excluded", ["file", "combined"])
def test_save_route_excludes_other_owners(window, qapp, tmp_path, excluded):
    _add_synthetic(window)
    browser = window._data_browser
    dataset = browser.get_dataset(90001)
    if excluded == "file":
        dataset.run = persistence.persist_histogram_run(dataset.run, tmp_path / "source.nxs")
    else:
        browser._combined_datasets[90001] = [90001]
    assert save_action(browser) is None

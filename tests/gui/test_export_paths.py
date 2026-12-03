from __future__ import annotations

from pathlib import Path

import pytest
from PySide6.QtCore import QSettings
from PySide6.QtGui import QAction
from PySide6.QtWidgets import QFileDialog, QMessageBox

from asymmetry.core.project import save_project
from asymmetry.core.representation import FitSlot, RepresentationType
from asymmetry.gui import export_paths
from asymmetry.gui import mainwindow as mainwindow_module
from asymmetry.gui.export_paths import resolve_gle_export_paths
from tests._qt_helpers import wait_for
from tests.gui.test_reduction_cache import mainwindow as mainwindow


@pytest.mark.gui
def test_remembered_project_and_export_paths_are_independent(tmp_path: Path) -> None:
    settings = QSettings()
    data_dir = tmp_path / "data"
    project_dir = tmp_path / "projects"
    export_dir = tmp_path / "exports"

    assert export_paths.default_project_path() == str(Path.home())
    assert export_paths.default_export_path("table.tsv") == str(Path.home() / "table.tsv")
    settings.setValue("io/last_open_dir", str(data_dir))
    assert export_paths.default_project_path() == str(data_dir)
    assert export_paths.default_project_path("project.asymp") == str(data_dir / "project.asymp")
    assert export_paths.default_export_path("table.tsv") == str(data_dir / "table.tsv")

    export_paths.remember_project_path(str(project_dir / "project.asymp"))
    assert export_paths.default_project_path() == str(project_dir)
    assert export_paths.default_export_path("table.tsv") == str(data_dir / "table.tsv")

    export_paths.remember_export_path(str(export_dir / "table.tsv"))
    assert export_paths.default_export_path("table.tsv") == str(export_dir / "table.tsv")
    assert export_paths.default_project_path("project.asymp") == str(project_dir / "project.asymp")
    assert settings.value("io/last_open_dir", "", str) == str(data_dir)


def test_resolve_gle_export_paths_defaults_to_foldered_bundle(tmp_path: Path) -> None:
    selected_path = tmp_path / "example_plot.gle"

    output_path, export_dir = resolve_gle_export_paths(selected_path)

    assert export_dir == tmp_path / "example_plot.gleplot"
    assert output_path == export_dir / "example_plot.gle"


def test_resolve_gle_export_paths_can_leave_files_in_place(tmp_path: Path) -> None:
    selected_path = tmp_path / "example_plot.gle"

    output_path, export_dir = resolve_gle_export_paths(selected_path, folder=False)

    assert export_dir == tmp_path
    assert output_path == selected_path


def test_resolve_gle_export_paths_accepts_gleplot_bundle_names(tmp_path: Path) -> None:
    selected_path = tmp_path / "example_plot.gleplot"

    output_path, export_dir = resolve_gle_export_paths(selected_path)

    assert export_dir == selected_path
    assert output_path == selected_path / "example_plot.gle"


@pytest.mark.gui
@pytest.mark.parametrize(
    "action,filename,formatter",
    [
        ("_on_export_fit_report", "fit_report.txt", None),
        ("_on_maxent_export_spectrum", "maxent_8808.txt", "spectrum_to_text"),
        ("_on_maxent_export_log", "maxent_8808.log", "run_log_text"),
    ],
)
@pytest.mark.parametrize("outcome", ["save", "cancel", "failed-write"])
def test_text_exports_remember_only_successful_destinations(
    mainwindow, tmp_path, monkeypatch, action, filename, formatter, outcome
):
    settings = QSettings()
    previous = tmp_path / "exports"
    previous.mkdir()
    settings.setValue("io/last_export_dir", str(previous))
    destination = tmp_path / ("missing" if outcome == "failed-write" else "new")
    if outcome == "save":
        destination.mkdir()
    target = destination / filename
    suggestions = []
    if formatter is None:
        rep = mainwindow._project_model.ensure_dataset(8808).ensure(
            RepresentationType.TIME_FB_ASYMMETRY
        )
        rep.set_fit_for(None, FitSlot(provenance="single", result={"parameters": {"A": 0.1}}))
    else:
        monkeypatch.setattr(mainwindow, "_maxent_active_run_number_or_none", lambda: 8808)
        mainwindow._maxent_result_by_run[8808] = (None, None)
        monkeypatch.setattr(mainwindow_module, formatter, lambda *_: "MaxEnt output")

    def choose_file(parent, title, suggested, file_filter):
        suggestions.append(suggested)
        return ("" if outcome == "cancel" else str(target)), file_filter

    monkeypatch.setattr(QFileDialog, "getSaveFileName", choose_file)
    getattr(mainwindow, action)()

    if outcome == "save":
        assert target.is_file()
        assert settings.value("io/last_export_dir", "", str) == str(destination)
    else:
        assert not target.exists()
        assert settings.value("io/last_export_dir", "", str) == str(previous)
    assert suggestions == [str(previous / filename)]


@pytest.mark.gui
def test_open_project_defaults_to_all_files_and_diagnoses_measurement_file(
    mainwindow, tmp_path, monkeypatch
):
    settings = QSettings()
    projects = tmp_path / "projects"
    projects.mkdir()
    settings.setValue("io/last_project_dir", str(projects))
    measurement = tmp_path / "MUSR00001276.nxs"
    measurement.write_bytes(b"\x89HDF\r\n\x1a\n")
    chooser_calls = []
    errors = []

    def choose_measurement(parent, title, directory, file_filter):
        chooser_calls.append((title, directory, file_filter))
        return str(measurement), "All files (*)"

    monkeypatch.setattr(QFileDialog, "getOpenFileName", choose_measurement)
    monkeypatch.setattr(QMessageBox, "critical", lambda *args: errors.append(args[1:]))
    action = next(
        action for action in mainwindow.findChildren(QAction) if action.text() == "Open Project…"
    )
    action.trigger()

    assert chooser_calls == [
        ("Open Project", str(projects), "All files (*);;Asymmetry projects (*.asymp)")
    ]
    assert errors == [
        (
            "Could Not Open Project",
            "Failed to read project file:\nMUSR00001276.nxs is not an Asymmetry project "
            "(.asymp) file. To load measurement data, use File → Open Data File(s)…",
        )
    ]
    assert mainwindow._current_project_path is None
    assert settings.value("io/last_project_dir", "", str) == str(projects)


@pytest.mark.gui
def test_projects_keep_their_folder_across_data_open_and_recent_project(
    mainwindow, qapp, tmp_path, monkeypatch
):
    settings = QSettings()
    project_dir, data_dir, recent_dir = (tmp_path / name for name in ("projects", "data", "recent"))
    for folder in (project_dir, data_dir, recent_dir):
        folder.mkdir()
    active = project_dir / "sample.asymp"
    recent = recent_dir / "older.asymp"
    save_project(mainwindow.collect_project_state(), recent)
    mainwindow._add_recent_project(str(recent))
    opened_data = []
    suggestions = []

    def choose_save(parent, title, suggested, file_filter):
        assert file_filter == "Asymmetry projects (*.asymp);;All files (*)"
        suggestions.append(suggested)
        return (str(active.with_suffix("")) if len(suggestions) == 1 else ""), file_filter

    def cancel_open(parent, title, suggested, file_filter):
        suggestions.append(suggested)
        return "", file_filter

    monkeypatch.setattr(QFileDialog, "getSaveFileName", choose_save)
    monkeypatch.setattr(
        QFileDialog, "getOpenFileNames", lambda *_: ([str(data_dir / "run.nxs")], "")
    )
    monkeypatch.setattr(mainwindow, "_load_files", opened_data.extend)
    monkeypatch.setattr(QFileDialog, "getOpenFileName", cancel_open)
    mainwindow._on_save_project_as()
    assert mainwindow._project_save_active
    assert not settings.value("io/last_project_dir", "", str)
    wait_for(lambda: not mainwindow._project_save_active, qapp)
    assert active.is_file()
    mainwindow._on_open()
    mainwindow._on_open_project()

    assert opened_data == [str(data_dir / "run.nxs")]
    assert suggestions == [str(Path.home() / "project.asymp"), str(project_dir)]
    assert settings.value("io/last_project_dir", "", str) == str(project_dir)

    action = next(
        action for action in mainwindow._recent_menu.actions() if action.toolTip() == str(recent)
    )
    action.trigger()
    assert mainwindow._current_project_path == str(recent)
    assert settings.value("io/last_project_dir", "", str) == str(recent_dir)
    assert settings.value("io/last_open_dir", "", str) == str(data_dir)

    settings.setValue("io/last_project_dir", str(project_dir))
    mainwindow._on_save_project_as()
    assert suggestions[-1] == str(project_dir / recent.name)
    assert settings.value("io/last_project_dir", "", str) == str(project_dir)


@pytest.mark.gui
@pytest.mark.parametrize("action", ["open", "save"])
def test_failed_project_io_keeps_the_remembered_folder(
    mainwindow, qapp, tmp_path, monkeypatch, action
):
    settings = QSettings()
    previous = tmp_path / "projects"
    previous.mkdir()
    settings.setValue("io/last_project_dir", str(previous))
    missing = tmp_path / "missing" / "project.asymp"
    errors = []
    monkeypatch.setattr(QMessageBox, "critical", lambda *args: errors.append(args[1]))
    if action == "open":
        monkeypatch.setattr(QFileDialog, "getOpenFileName", lambda *_: (str(missing), ""))
        mainwindow._on_open_project()
        assert errors == ["Could Not Open Project"]
    else:

        def fail_save(state, path):
            raise OSError("Could not write project")

        monkeypatch.setattr(QFileDialog, "getSaveFileName", lambda *_: (str(missing), ""))
        monkeypatch.setattr(mainwindow_module, "save_project", fail_save)
        mainwindow._on_save_project_as()
        assert mainwindow._project_save_active
        wait_for(lambda: not mainwindow._project_save_active, qapp)
        assert errors == ["Save Failed"]

    assert settings.value("io/last_project_dir", "", str) == str(previous)

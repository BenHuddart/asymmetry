"""ProjectShell: several open projects hosted as tabs in one window.

Each tab is a whole ``MainWindow`` constructed as a plain child widget (see
``asymmetry.gui.shell``). These tests pin the behaviour the shell itself is
responsible for: per-tab isolation with a shared reduction-cache budget, tab
routing for new/open/close, the quit-time multi-project guard, tab-label and
menu-bar mirroring of the active project, the process-wide bulk-load /
recent-projects / UI-scale broadcasts reaching every tab, and floating-dock
visibility across a tab switch.
"""

from __future__ import annotations

import os

import numpy as np
import pytest

pytestmark = [pytest.mark.gui]

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
pytest.importorskip("PySide6")

from PySide6.QtCore import QEvent, QPoint, QSettings, Qt  # noqa: E402
from PySide6.QtGui import QKeySequence  # noqa: E402
from PySide6.QtTest import QTest  # noqa: E402
from PySide6.QtWidgets import QApplication, QDialog, QFileDialog, QMessageBox, QWidget  # noqa: E402

import asymmetry.gui.mainwindow as mw_module  # noqa: E402
from asymmetry.core.data.dataset import Histogram, MuonDataset, Run  # noqa: E402
from asymmetry.core.project import save_project  # noqa: E402
from asymmetry.gui.mainwindow import MainWindow  # noqa: E402
from asymmetry.gui.panels.model_fit_dialog import ModelFitDialog  # noqa: E402
from asymmetry.gui.shell import ProjectShell  # noqa: E402


@pytest.fixture
def shell(qapp: QApplication):
    s = ProjectShell()
    s.show()
    qapp.processEvents()
    yield s


def _ds(run_number: int = 11) -> MuonDataset:
    n = 8
    meta = {"run_number": run_number, "field": 100.0, "temperature": 10.0}
    run = Run(
        run_number=run_number,
        histograms=[
            Histogram(counts=np.full(n, 110.0), bin_width=0.01),
            Histogram(counts=np.full(n, 90.0), bin_width=0.01),
        ],
        metadata=dict(meta),
        grouping={
            "groups": {1: [1], 2: [2]},
            "forward_group": 1,
            "backward_group": 2,
            "alpha": 1.0,
            "first_good_bin": 0,
            "last_good_bin": n - 1,
            "bunching_factor": 1,
        },
    )
    t = np.arange(n) * 0.01
    return MuonDataset(
        time=t,
        asymmetry=np.zeros(n),
        error=np.full(n, 0.01),
        metadata=dict(meta),
        run=run,
    )


# ── per-tab isolation ────────────────────────────────────────────────────


def test_hosted_page_is_a_child_widget_with_no_window_of_its_own(
    shell: ProjectShell, qapp: QApplication, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A page must never own a window: on macOS the native menu bar would give a
    top-level page its own native window, which survives into the shell and
    offsets every mapToGlobal in the tab, so clicks land on the wrong widget.
    Offscreen has no native menu bar, so the guard that bites on every platform
    is the construction order: the page is already a plain widget by the time
    its menu bar is built.
    """
    is_window_at_menu_build: list[bool] = []
    setup_menus = MainWindow._setup_menus

    def spy(self: MainWindow) -> None:
        is_window_at_menu_build.append(self.isWindow())
        setup_menus(self)

    monkeypatch.setattr(MainWindow, "_setup_menus", spy)
    page = shell.add_project()
    qapp.processEvents()

    assert is_window_at_menu_build == [False]
    assert not page.isWindow()
    assert page.windowHandle() is None
    assert page.window() is shell
    origin = page.mapTo(shell, QPoint(0, 0))
    assert page.mapToGlobal(QPoint(0, 0)) == shell.mapToGlobal(origin)


def test_tabs_hold_independent_state(shell: ProjectShell, qapp: QApplication) -> None:
    page1 = shell.add_project()
    page2 = shell.add_project()
    page1._data_browser.add_dataset(_ds())
    qapp.processEvents()

    assert page1._data_browser.all_datasets()
    assert not page2._data_browser.all_datasets()
    assert page1._dirty is True
    assert page2._dirty is False
    assert page1._data_browser is not page2._data_browser
    assert page1._project_model is not page2._project_model
    assert page1._reduction_cache is page2._reduction_cache
    assert page1._grouped_display._cache is page2._grouped_display._cache is page1._reduction_cache


# ── open_project tab routing ─────────────────────────────────────────────


def test_open_project_into_untouched_tab_replaces_in_place(shell: ProjectShell, tmp_path) -> None:
    page = shell.add_project()
    path = str(tmp_path / "seed.asymp")
    save_project(page.collect_project_state(), path)

    shell.open_project(path)

    assert shell._tabs.count() == 1
    assert shell.current_page() is page
    assert page._current_project_path == path


def test_open_project_into_touched_tab_opens_new_tab(shell: ProjectShell, tmp_path) -> None:
    page = shell.add_project()
    path = str(tmp_path / "seed.asymp")
    save_project(page.collect_project_state(), path)
    page._data_browser.add_dataset(_ds())

    shell.open_project(path)

    assert shell._tabs.count() == 2
    new_page = shell.current_page()
    assert new_page is not page
    assert new_page._current_project_path == path
    assert page._data_browser.all_datasets()


def test_new_project_from_hosted_page_opens_new_tab(
    shell: ProjectShell, qapp: QApplication
) -> None:
    page = shell.add_project()
    page._data_browser.add_dataset(_ds())
    qapp.processEvents()

    page._on_new_project()

    assert shell._tabs.count() == 2
    assert shell.current_page() is not page
    assert page._data_browser.all_datasets()


# ── close-tab guard ───────────────────────────────────────────────────────


@pytest.mark.real_save_guard
def test_close_tab_cancel_keeps_tab(shell: ProjectShell, monkeypatch: pytest.MonkeyPatch) -> None:
    page1 = shell.add_project()
    shell.add_project()
    page1._mark_dirty()
    monkeypatch.setattr(
        QMessageBox, "warning", staticmethod(lambda *a, **k: QMessageBox.StandardButton.Cancel)
    )
    try:
        shell.close_page(page1)
        assert shell._tabs.count() == 2
        assert page1 in shell.pages()
    finally:
        # Force-clear so autouse teardown's shell.close() does not re-prompt
        # via the enabled quit guard and hang offscreen.
        for page in shell.pages():
            page._dirty = False


@pytest.mark.real_save_guard
def test_close_tab_discard_removes_tab(
    shell: ProjectShell, monkeypatch: pytest.MonkeyPatch
) -> None:
    page1 = shell.add_project()
    shell.add_project()
    page1._mark_dirty()
    monkeypatch.setattr(
        QMessageBox, "warning", staticmethod(lambda *a, **k: QMessageBox.StandardButton.Discard)
    )
    try:
        shell.close_page(page1)
        assert shell._tabs.count() == 1
        assert page1 not in shell.pages()
    finally:
        for page in shell.pages():
            page._dirty = False


@pytest.mark.real_save_guard
def test_closing_last_tab_leaves_fresh_untitled_tab(
    shell: ProjectShell, monkeypatch: pytest.MonkeyPatch
) -> None:
    page = shell.add_project()
    monkeypatch.setattr(
        QMessageBox, "warning", staticmethod(lambda *a, **k: QMessageBox.StandardButton.Discard)
    )
    try:
        shell.close_page(page)
        assert shell._tabs.count() == 1
        fresh = shell.current_page()
        assert not fresh._data_browser.all_datasets()
        assert fresh._dirty is False
    finally:
        for page in shell.pages():
            page._dirty = False


def test_close_page_hands_the_menu_bar_to_the_next_page(
    shell: ProjectShell, qapp: QApplication
) -> None:
    page1 = shell.add_project()
    page2 = shell.add_project()

    shell.close_page(page2)
    qapp.sendPostedEvents(None, QEvent.Type.DeferredDelete.value)

    assert shell._menu_bar.actions() == page1.menuBar().actions()


# ── tab label / window-modified mirroring ─────────────────────────────────


def test_tab_label_and_window_modified_mirror_page_state(
    shell: ProjectShell, qapp: QApplication
) -> None:
    page = shell.add_project()
    assert shell._tabs.tabText(0) == "Untitled"

    page._data_browser.add_dataset(_ds())
    qapp.processEvents()
    assert shell._tabs.tabText(0) == "Untitled*"
    assert shell.isWindowModified() is True
    assert shell.windowTitle() == page.windowTitle()

    page._clear_dirty()
    assert shell._tabs.tabText(0) == "Untitled"


def test_tab_label_shows_file_stem_after_open(shell: ProjectShell, tmp_path) -> None:
    page = shell.add_project()
    path = str(tmp_path / "myproj.asymp")
    save_project(page.collect_project_state(), path)

    shell.open_project(path)

    assert shell._tabs.tabText(0) == "myproj"


# ── the shell's one menu bar follows the active tab ───────────────────────


def test_menu_bar_follows_active_tab(shell: ProjectShell) -> None:
    page1 = shell.add_project()
    page2 = shell.add_project()

    shell._tabs.setCurrentIndex(0)

    assert shell._menu_bar.actions() == page1.menuBar().actions()
    assert shell._menu_bar.actions() != page2.menuBar().actions()
    assert shell._menu_bar.actions()[0].text() == "&File"


def test_hosted_page_menu_bar_is_hidden_and_never_native(shell: ProjectShell) -> None:
    # macOS shows only the last native bar attached to a window, so a native
    # page bar would displace the shell's and strand it on a closed page.
    page = shell.add_project()

    assert not page.menuBar().isNativeMenuBar()
    assert not page.menuBar().isVisibleTo(page)


# ── bulk-load gate is process-wide, not per-page ──────────────────────────


def test_bulk_load_gate_blocks_other_tab(
    shell: ProjectShell, monkeypatch: pytest.MonkeyPatch
) -> None:
    page1 = shell.add_project()
    page2 = shell.add_project()
    monkeypatch.setattr(mw_module, "_bulk_load_owner", page1)

    assert page2._load_paths_with_progress(["x.dat"]) == {}
    assert page2.statusBar().currentMessage() == mw_module._BULK_LOAD_BUSY_MESSAGE
    assert not page2._open_project_file("other.asymp")
    assert len(shell.pages()) == 2


# ── window() resolves the shell's UI manager for an embedded page ────────


def test_embedded_widget_window_resolves_shell_ui_manager(
    shell: ProjectShell, qapp: QApplication
) -> None:
    page1 = shell.add_project()
    shell.add_project()
    shell._tabs.setCurrentIndex(0)
    qapp.processEvents()

    widget = page1._fit_parameters_panel
    assert widget.window() is shell
    assert widget.window()._ui_manager is page1._ui_manager
    assert widget._ui_scale_sync_connected is True


# ── recent-projects broadcast reaches every tab ───────────────────────────


def test_recent_projects_broadcast_survives_menu_action_lookup(
    shell: ProjectShell, tmp_path
) -> None:
    page1 = shell.add_project()
    file_action = next(action for action in shell._menu_bar.actions() if action.text() == "&File")
    file_menu = file_action.menu()
    recent_action = next(
        action for action in file_menu.actions() if action.text() == "Recent Projects"
    )
    assert recent_action.menu().actions()[0].text() == "(No recent projects)"
    del recent_action, file_menu, file_action

    page2 = shell.add_project()
    page2._add_recent_project(str(tmp_path / "x.asymp"))

    for page in (page1, page2):
        assert page._recent_menu.actions()[0].text() == "x.asymp"

    page1._recent_menu.actions()[-1].trigger()
    for page in (page1, page2):
        (empty_action,) = page._recent_menu.actions()
        assert empty_action.text() == "(No recent projects)"
        assert not empty_action.isEnabled()


# ── UI-scale broadcast reaches every tab ──────────────────────────────────


def test_ui_scale_broadcast_reaches_other_tabs(shell: ProjectShell) -> None:
    settings = QSettings()
    previous = settings.value(mw_module._UI_SCALE_SETTINGS_KEY)
    page1 = shell.add_project()
    page2 = shell.add_project()
    try:
        page1._ui_manager.set_ui_scale(1.1)
        assert page2._ui_manager.ui_scale == 1.1
        assert page2._ui_scale_actions[1.1].isChecked()
    finally:
        if previous is None:
            settings.remove(mw_module._UI_SCALE_SETTINGS_KEY)
        else:
            settings.setValue(mw_module._UI_SCALE_SETTINGS_KEY, previous)


# ── floating docks follow the active tab ──────────────────────────────────


def test_floating_dock_hidden_on_tab_switch_and_restored_on_return(
    shell: ProjectShell, qapp: QApplication
) -> None:
    page1 = shell.add_project()
    shell.add_project()
    shell._tabs.setCurrentIndex(0)

    dock = page1._dock_log
    dock.setFloating(True)
    dock.show()
    qapp.processEvents()

    shell._tabs.setCurrentIndex(1)
    qapp.processEvents()
    assert dock.isVisible() is False

    shell._tabs.setCurrentIndex(0)
    qapp.processEvents()
    assert dock.isVisible() is True


# ── Ctrl+W / Ctrl+Q routing ────────────────────────────────────────────────


def test_close_project_routes_to_shell_close_page(shell: ProjectShell) -> None:
    page = shell.add_project()
    calls: list[MainWindow] = []
    shell.close_page = calls.append

    page._on_close_project()

    assert calls == [page]


def test_exit_routes_to_shell_close(shell: ProjectShell) -> None:
    shell.add_project()
    calls: list[bool] = []
    shell.close = lambda: calls.append(True)

    shell.current_page()._on_exit()

    assert calls == [True]


# ── standalone MainWindow (no shell) fallback ─────────────────────────────


@pytest.mark.parametrize("method_name", ["_on_close_project", "_on_exit"])
def test_standalone_mainwindow_closes_without_shell(qapp: QApplication, method_name: str) -> None:
    window = MainWindow()
    window.show()
    qapp.processEvents()

    getattr(window, method_name)()

    assert window.isVisible() is False


def _press_file_shortcut(window, key):
    assert QApplication.activeWindow() is window
    sequence = QKeySequence(key)
    assert not sequence.isEmpty()
    cleanup_receiver = QWidget()
    try:
        QTest.keySequence(window.focusWidget() or window, sequence)
    finally:
        for modifier in (Qt.Key.Key_Shift, Qt.Key.Key_Control, Qt.Key.Key_Meta):
            QTest.keyRelease(cleanup_receiver, modifier)
        assert QApplication.keyboardModifiers() == Qt.KeyboardModifier.NoModifier


def test_file_shortcut_new_from_fitted_parameters(qapp, shell):
    owner = shell.add_project()
    panel = owner._fit_parameters_panel
    panel._show_table_dialog()
    qapp.processEvents()

    _press_file_shortcut(panel._table_dialog, QKeySequence.StandardKey.New)

    assert shell.pages() == [owner, shell.current_page()]


@pytest.mark.real_save_guard
@pytest.mark.parametrize("command", ["save", "close"])
@pytest.mark.parametrize("dialog_kind", ["fitted_parameters", "model_fit"])
def test_file_shortcut_targets_modeless_dialog_owner(
    qapp, shell, monkeypatch, command, dialog_kind
):
    owner = shell.add_project()
    panel = owner._fit_parameters_panel
    if dialog_kind == "fitted_parameters":
        panel._show_table_dialog()
        dialog = panel._table_dialog
    else:
        values = np.arange(3.0)
        dialog = ModelFitDialog("A", "field", values, values, None, parent=panel)
        dialog.show()
    qapp.processEvents()
    other = shell.add_project()
    dialog.activateWindow()
    qapp.processEvents()
    assert shell.current_page() is other

    calls = []
    if command == "save":
        owner._current_project_path = "owner.asymp"

        def record_write(page, path):
            calls.append((page, path, shell.current_page()))

        monkeypatch.setattr(MainWindow, "_write_project", record_write)
        _press_file_shortcut(dialog, QKeySequence.StandardKey.Save)

        assert calls == [(owner, "owner.asymp", owner)]
        assert shell.current_page() is owner
        assert shell.pages() == [owner, other]
    else:

        def record_close(page, *_args):
            calls.append((page, shell.current_page()))
            return True

        monkeypatch.setattr(MainWindow, "_maybe_save", record_close)
        _press_file_shortcut(dialog, QKeySequence.StandardKey.Close)

        assert calls == [(owner, owner)]
        assert shell.pages() == [other]
        assert shell.current_page() is other
    assert other._current_project_path is None
    assert not other._dirty


def test_file_shortcuts_follow_active_tab_without_ambiguity(qapp, shell, monkeypatch, capfd):
    first = shell.add_project()
    second = shell.add_project()
    shell.activateWindow()
    qapp.processEvents()
    assert first._current_project_path is second._current_project_path is None

    calls = []

    def cancel_project(path_dialog):
        def cancel(page, *_args):
            calls.append((path_dialog, page))
            return ([] if path_dialog == "data" else ""), ""

        return cancel

    monkeypatch.setattr(QFileDialog, "getSaveFileName", cancel_project("save"))
    monkeypatch.setattr(QFileDialog, "getOpenFileName", cancel_project("open"))
    monkeypatch.setattr(QFileDialog, "getOpenFileNames", cancel_project("data"))

    key = QKeySequence.StandardKey
    _press_file_shortcut(shell, "Ctrl+Shift+S")
    assert calls == [("save", second)]
    assert shell.pages() == [first, second]
    assert shell.current_page() is second

    shell._tabs.setCurrentIndex(0)
    qapp.processEvents()
    _press_file_shortcut(shell, key.Open)
    _press_file_shortcut(shell, "Ctrl+Shift+O")
    assert calls == [("save", second), ("open", first), ("data", first)]

    for sequence in QKeySequence.keyBindings(key.Close):
        _press_file_shortcut(shell, key.New)
        assert shell.pages() == [first, second, shell.current_page()]
        _press_file_shortcut(shell, sequence)
        assert shell.pages() == [first, second]

    _press_file_shortcut(shell, "Ctrl+Q")
    assert not shell.isVisible()
    assert "ambiguous shortcut" not in capfd.readouterr().err.lower()


def test_file_menu_action_uses_current_project_without_an_active_window(shell, monkeypatch):
    shell.add_project()
    current = shell.add_project()
    calls = []

    def cancel_save(page, *_args):
        calls.append(page)
        return "", ""

    monkeypatch.setattr(QFileDialog, "getSaveFileName", cancel_save)
    monkeypatch.setattr(QApplication, "activeWindow", lambda: None)

    file_action = shell._menu_bar.actions()[0]
    file_menu = file_action.menu()
    save_action = next(action for action in file_menu.actions() if action.text() == "&Save Project")
    save_action.trigger()

    assert calls == [current]


def test_file_shortcuts_respect_modal_dialog(qapp, shell, monkeypatch):
    page = shell.add_project()
    calls = []

    def record_path_dialog(*_args):
        calls.append(True)
        return "", ""

    monkeypatch.setattr(QFileDialog, "getOpenFileName", record_path_dialog)
    monkeypatch.setattr(QFileDialog, "getSaveFileName", record_path_dialog)
    dialog = QDialog(page)
    dialog.setModal(True)
    dialog.show()
    dialog.activateWindow()
    qapp.processEvents()
    assert QApplication.activeModalWidget() is dialog

    key = QKeySequence.StandardKey
    for sequence in (key.New, key.Open, key.Save, "Ctrl+Shift+S", key.Close, "Ctrl+Q"):
        _press_file_shortcut(dialog, sequence)

    assert not calls
    assert shell.pages() == [page]
    assert shell.isVisible()
    assert dialog.isVisible()


def test_file_shortcuts_work_in_standalone_mainwindow(qapp, monkeypatch):
    window = MainWindow()
    window.show()
    window.activateWindow()
    qapp.processEvents()
    window._current_project_path = "standalone.asymp"

    calls = []

    def record_write(page, path):
        calls.append((page, path))

    monkeypatch.setattr(MainWindow, "_write_project", record_write)
    key = QKeySequence.StandardKey
    _press_file_shortcut(window, key.Save)
    assert calls == [(window, "standalone.asymp")]

    _press_file_shortcut(window, key.New)
    assert window._current_project_path is None

    _press_file_shortcut(window, key.Close)
    assert not window.isVisible()

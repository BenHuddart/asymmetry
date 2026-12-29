"""ProjectShell: several open projects hosted as tabs in one window.

Each tab is a whole ``MainWindow`` constructed as a plain child widget (see
``asymmetry.gui.shell``). These tests pin the behaviour the shell itself is
responsible for: per-tab isolation with a shared reduction-cache budget, tab
routing for new/open/close, the quit-time multi-project guard, tab-label and
menu-bar mirroring of the active project, the process-wide bulk-load /
recent-projects broadcasts reaching every tab, and floating-dock
visibility across a tab switch.
"""

from __future__ import annotations

import os

import numpy as np
import pytest

pytestmark = [pytest.mark.gui]

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
pytest.importorskip("PySide6")

from PySide6.QtCore import QEvent, QPoint, Qt  # noqa: E402
from PySide6.QtGui import QKeySequence  # noqa: E402
from PySide6.QtTest import QTest  # noqa: E402
from PySide6.QtWidgets import (  # noqa: E402
    QApplication,
    QDialog,
    QFileDialog,
    QMessageBox,
    QStyle,
    QStyleOptionViewItem,
    QWidget,
)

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


@pytest.mark.styled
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


def test_open_project_focuses_already_open_tab(shell: ProjectShell, tmp_path) -> None:
    first = shell.add_project()
    path_a = tmp_path / "a.asymp"
    path_b = tmp_path / "b.asymp"
    save_project(first.collect_project_state(), path_a)
    save_project(first.collect_project_state(), path_b)

    shell.open_project(str(path_a))
    shell.open_project(str(path_b))
    assert shell._tabs.count() == 2
    assert shell.current_page()._current_project_path == str(path_b)

    # Reopening via a non-canonical spelling focuses tab 0 instead of duplicating it.
    shell.open_project(str(tmp_path / "." / "a.asymp"))
    assert shell._tabs.count() == 2
    assert shell.current_page() is first
    assert shell._tabs.currentIndex() == 0


def test_open_project_rejection_closes_empty_added_tab(
    shell: ProjectShell, tmp_path, monkeypatch: pytest.MonkeyPatch
) -> None:
    first = shell.add_project()
    valid = tmp_path / "valid.asymp"
    save_project(first.collect_project_state(), valid)
    shell.open_project(str(valid))

    measurement = tmp_path / "SYNTH00000001.nxs"
    measurement.write_bytes(b"\x89HDF\r\n\x1a\n")
    errors = []
    monkeypatch.setattr(QMessageBox, "critical", lambda *args: errors.append(args[1:]))

    shell.open_project(str(measurement))

    assert len(errors) == 1
    assert errors[0][0] == "Could Not Open Project"
    assert shell.pages() == [first]
    assert first._current_project_path == str(valid)


@pytest.mark.real_save_guard
@pytest.mark.parametrize(
    ("dirty", "choice", "reopened", "saved"),
    [
        (False, None, True, False),
        (True, QMessageBox.StandardButton.Cancel, False, False),
        (True, QMessageBox.StandardButton.Discard, True, False),
        (True, QMessageBox.StandardButton.Save, False, True),
    ],
    ids=["clean-retry", "dirty-cancel", "dirty-discard", "dirty-save"],
)
def test_open_project_reopens_incomplete_tab_with_save_guard(
    shell: ProjectShell, tmp_path, monkeypatch: pytest.MonkeyPatch, dirty, choice, reopened, saved
) -> None:
    first = shell.add_project()
    path_a = tmp_path / "incomplete.asymp"
    path_b = tmp_path / "other.asymp"
    save_project(first.collect_project_state(), path_a)
    save_project(first.collect_project_state(), path_b)

    shell.open_project(str(path_a))
    shell.open_project(str(path_b))
    first._project_load_incomplete = True
    if dirty:
        first._mark_dirty()

    prompts = []
    if choice is not None:
        monkeypatch.setattr(
            QMessageBox,
            "warning",
            staticmethod(lambda _p, title, text, *_a: prompts.append((title, text)) or choice),
        )
    opened = []
    async_saves = []
    sync_saves = []
    real_open = MainWindow._open_project_file

    def spy_open(self_page, project):
        opened.append((self_page, project))
        return real_open(self_page, project)

    monkeypatch.setattr(MainWindow, "_open_project_file", spy_open)
    monkeypatch.setattr(
        MainWindow, "_write_project", lambda self_page, p: async_saves.append((self_page, p))
    )
    monkeypatch.setattr(
        MainWindow, "_save_project_now", lambda self_page, p: sync_saves.append((self_page, p))
    )
    try:
        shell.open_project(str(path_a))
        assert shell.current_page() is first
        assert shell._tabs.count() == 2
        if dirty:
            assert len(prompts) == 1
            assert prompts[0][0] == "Unsaved Changes"
            assert "reopening this project" in prompts[0][1]
        else:
            assert prompts == []
        assert opened == ([(first, str(path_a))] if reopened else [])
        assert async_saves == ([(first, str(path_a))] if saved else [])
        assert sync_saves == []
        assert first._project_load_incomplete is (not reopened)
    finally:
        for page in shell.pages():
            page._clear_dirty()


def test_open_project_matches_same_directory_case_alias_without_statting_other_tabs(
    shell: ProjectShell, tmp_path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import asymmetry.gui.shell as shell_module

    dir_a = tmp_path / "dir_a"
    dir_b = tmp_path / "dir_b"
    dir_a.mkdir()
    dir_b.mkdir()
    first = shell.add_project()
    path_upper = dir_a / "Sample.asymp"
    path_other = dir_b / "Other.asymp"
    save_project(first.collect_project_state(), path_upper)
    save_project(first.collect_project_state(), path_other)

    shell.open_project(str(path_upper))
    shell.open_project(str(path_other))
    assert shell._tabs.count() == 2
    assert shell._tabs.currentIndex() == 1

    upper_identity = shell._page_identities[first][1]
    assert upper_identity is not None

    # Simulate a case-insensitive filesystem alias in the same directory without
    # statting any already-open tab.
    queried = []
    alias_path = dir_a / "sample.asymp"
    cross_dir_path = dir_b / "sample.asymp"
    save_project(first.collect_project_state(), cross_dir_path)
    real_identity = shell_module._project_file_identity

    def spy_identity(path):
        queried.append(str(path))
        if str(path) == str(alias_path):
            return upper_identity
        if str(path) == str(cross_dir_path):
            # Different parent inode, same target file inode (cross-directory symlink).
            return (
                upper_identity[0],
                upper_identity[1] + 999,
                upper_identity[2],
                upper_identity[3],
            )
        return real_identity(path)

    monkeypatch.setattr(shell_module, "_project_file_identity", spy_identity)

    shell.open_project(str(alias_path))
    assert shell._tabs.count() == 2
    assert shell.current_page() is first
    assert queried == [str(alias_path)]

    # Different parent directory identity opens a distinct tab instead of aliasing.
    shell.open_project(str(cross_dir_path))
    assert shell._tabs.count() == 3
    assert shell.current_page()._current_project_path == str(cross_dir_path)


def test_open_projects_waits_for_nested_event_loop(shell: ProjectShell, tmp_path) -> None:
    from PySide6.QtCore import QEventLoop, QTimer

    first = shell.add_project()
    path_a = tmp_path / "nested.asymp"
    save_project(first.collect_project_state(), path_a)

    outer = QEventLoop()
    watchdog = QTimer(outer)
    watchdog.setSingleShot(True)
    watchdog.timeout.connect(outer.quit)
    watchdog.start(5000)

    observed = []
    poll = QTimer(outer)

    def check_done():
        if first._current_project_path == str(path_a):
            poll.stop()
            outer.quit()

    poll.timeout.connect(check_done)

    def start_nested():
        nested = QEventLoop()

        def finish_nested():
            observed.append(("during-nested", first._current_project_path))
            nested.quit()

        shell.open_projects([path_a])
        QTimer.singleShot(30, finish_nested)
        nested.exec()
        poll.start(10)

    QTimer.singleShot(0, shell, start_nested)
    try:
        outer.exec()
    finally:
        watchdog.stop()
        poll.stop()

    assert observed == [("during-nested", None)]
    assert shell.pages() == [first]
    assert first._current_project_path == str(path_a)


def test_defer_project_opens_orders_startup_before_early_forwarded_paths(
    shell: ProjectShell, qapp: QApplication, tmp_path
) -> None:
    first = shell.add_project()
    path_a = tmp_path / "startup.asymp"
    path_b = tmp_path / "forwarded.asymp"
    save_project(first.collect_project_state(), path_a)
    save_project(first.collect_project_state(), path_b)

    shell.defer_project_opens([path_a])
    shell.open_projects([path_b])
    for _ in range(5):
        qapp.processEvents()
    # Neither opens while deferred before first paint.
    assert [p._current_project_path for p in shell.pages()] == [None]

    shell.start_project_opens()
    for _ in range(10):
        qapp.processEvents()
    assert [p._current_project_path for p in shell.pages()] == [str(path_a), str(path_b)]
    assert shell._tabs.currentIndex() == 1


def test_open_projects_waits_for_active_save(shell: ProjectShell, tmp_path) -> None:
    from PySide6.QtCore import QEventLoop, QTimer

    first = shell.add_project()
    path_a = tmp_path / "saved.asymp"
    save_project(first.collect_project_state(), path_a)
    first._project_save_active = True

    loop = QEventLoop()
    watchdog = QTimer(loop)
    watchdog.setSingleShot(True)
    watchdog.timeout.connect(loop.quit)
    watchdog.start(5000)

    observed = []

    def finish_save():
        observed.append(("while-saving", first._current_project_path))
        first._project_save_active = False

    poll = QTimer(loop)

    def check_done():
        if first._current_project_path == str(path_a):
            poll.stop()
            loop.quit()

    poll.timeout.connect(check_done)

    def start():
        shell.open_projects([path_a])
        QTimer.singleShot(30, finish_save)
        poll.start(10)

    QTimer.singleShot(0, shell, start)
    try:
        loop.exec()
    finally:
        first._project_save_active = False
        watchdog.stop()
        poll.stop()

    assert observed == [("while-saving", None)]
    assert shell.pages() == [first]
    assert first._current_project_path == str(path_a)


def test_open_projects_waits_for_active_restore_without_clobbering(
    shell: ProjectShell, qapp: QApplication, tmp_path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from threading import Event

    from PySide6.QtCore import QEventLoop, QTimer

    from asymmetry.gui.utils import project_preparation

    first = shell.add_project()
    path_a = tmp_path / "a.asymp"
    path_b = tmp_path / "b.asymp"
    save_project(first.collect_project_state(), path_a)
    save_project(first.collect_project_state(), path_b)

    entered, release = Event(), Event()
    real_read = project_preparation._read_project

    def pause_first_read(worker, path):
        if path == str(path_a):
            entered.set()
            assert release.wait(5)
        return real_read(worker, path)

    monkeypatch.setattr(project_preparation, "_read_project", pause_first_read)
    loop = QEventLoop()
    watchdog = QTimer(loop)
    watchdog.setSingleShot(True)
    watchdog.timeout.connect(loop.quit)
    watchdog.start(5000)

    poll = QTimer(loop)

    def queue_warm_start_while_restoring():
        if entered.is_set():
            poll.stop()
            shell.open_projects([path_b])
            QTimer.singleShot(20, release.set)

    check_done = QTimer(loop)

    def stop_when_both_open():
        if [p._current_project_path for p in shell.pages()] == [str(path_a), str(path_b)]:
            check_done.stop()
            loop.quit()

    poll.timeout.connect(queue_warm_start_while_restoring)
    check_done.timeout.connect(stop_when_both_open)

    def start():
        poll.start(10)
        check_done.start(10)
        shell.open_project(str(path_a))

    QTimer.singleShot(0, shell, start)
    try:
        loop.exec()
    finally:
        release.set()
        watchdog.stop()
        poll.stop()
        check_done.stop()

    assert [p._current_project_path for p in shell.pages()] == [str(path_a), str(path_b)]


def test_open_projects_stops_when_shell_closes_mid_sequence(
    shell: ProjectShell, qapp: QApplication, tmp_path, monkeypatch: pytest.MonkeyPatch
) -> None:
    page = shell.add_project()
    path_a = tmp_path / "a.asymp"
    path_b = tmp_path / "b.asymp"
    save_project(page.collect_project_state(), path_a)
    save_project(page.collect_project_state(), path_b)

    opened = []
    real_open = MainWindow._open_project_file

    def close_after_first(self_page, project):
        opened.append(project)
        result = real_open(self_page, project)
        if project == str(path_a):
            shell.close()
        return result

    monkeypatch.setattr(MainWindow, "_open_project_file", close_after_first)
    shell.open_projects([path_a, path_b])
    for _ in range(5):
        qapp.processEvents()

    assert opened == [str(path_a)]
    assert not shell.isVisible()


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


@pytest.mark.styled
def test_distinct_six_digit_run_ids_fit_in_both_tabs(
    shell: ProjectShell, qapp: QApplication
) -> None:
    shell.resize(1280, 800)
    pages = (shell.add_project(), shell.add_project())
    for tab_index, page in enumerate(pages):
        shell._tabs.setCurrentIndex(tab_index)
        run_ids = (118401, 118402)
        browser = page._data_browser
        for run_id in run_ids:
            browser.add_dataset(_ds(run_id))
        qapp.processEvents()

        table = browser._table
        assert table.rowCount() == len(run_ids)
        for row, run_id in enumerate(run_ids):
            index = table.model().index(row, 0)
            option = QStyleOptionViewItem()
            option.initFrom(table)
            table.itemDelegate().initStyleOption(option, index)
            option.rect = table.visualRect(index)
            text_rect = table.style().subElementRect(
                QStyle.SubElement.SE_ItemViewItemText, option, table
            )
            assert option.text == str(run_id)
            assert option.fontMetrics.horizontalAdvance(option.text) <= text_rect.width()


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

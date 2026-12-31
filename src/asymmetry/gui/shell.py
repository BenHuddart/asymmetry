"""The application window: several open projects as tabs over one shell.

Each tab is a whole :class:`~asymmetry.gui.mainwindow.MainWindow`, constructed
as a plain child widget, so a project keeps its own docks, panels, and session
state and the two layers stay separable. The shell owns only what must be
shared: the tab strip, the window's one menu bar, the reduction-cache budget,
and the quit sequence.
"""

from __future__ import annotations

import os
from collections import deque
from collections.abc import Sequence
from datetime import datetime
from functools import partial
from pathlib import Path

from PySide6.QtCore import (
    QAbstractEventDispatcher,
    QObject,
    QProcessEnvironment,
    Qt,
    QThread,
    Slot,
)
from PySide6.QtGui import QResizeEvent
from PySide6.QtWidgets import (
    QAbstractButton,
    QApplication,
    QDockWidget,
    QHBoxLayout,
    QMenuBar,
    QMessageBox,
    QSizePolicy,
    QStackedWidget,
    QTabBar,
    QVBoxLayout,
    QWidget,
)

from asymmetry.gui.mainwindow import MainWindow, _load_window_icon
from asymmetry.gui.project_file_actions import ProjectFileCommand, project_file_actions
from asymmetry.gui.screen_guard import place_window_on_screen
from asymmetry.gui.single_instance import WAYLAND_ACTIVATION_TOKEN
from asymmetry.gui.styles import tokens
from asymmetry.gui.tasks import TaskRunner, check_task_cancelled
from asymmetry.gui.utils.call_soon import call_soon
from asymmetry.gui.utils.project_preparation import ProjectPreparation
from asymmetry.gui.utils.reduction_cache import ReductionCache
from asymmetry.gui.utils.untitled_autosave import (
    AutosaveBatch,
    RecoverableAutosave,
    act_on_autosaves,
    recoverable_autosaves,
    untitled_autosave_directory,
)
from asymmetry.gui.widgets.screen_sizing import WindowGeometry

_SHELL_WINDOW_GEOMETRY = "shell/window_geometry"
_AutosaveScan = tuple[list[RecoverableAutosave], list[str]]

# The row draws the single separator under the menu bar and tab strip, so the
# menu bar's own bottom border is suppressed rather than doubled up.
_TAB_ROW_QSS = f"""
#projectTabRow {{
    background: {tokens.SURFACE_ALT};
    border-bottom: 1px solid {tokens.BORDER};
}}
#projectTabRow QMenuBar {{
    border: none;
}}
QTabBar {{
    background: transparent;
}}
QTabBar::tab {{
    background: transparent;
    color: {tokens.TEXT_MUTED};
    border: none;
    border-bottom: 2px solid transparent;
    padding: 2px 8px 2px 10px;
    margin-right: 1px;
}}
QTabBar::tab:selected {{
    color: {tokens.TEXT};
    border-bottom: 2px solid {tokens.ACCENT};
}}
QTabBar::tab:hover:!selected {{
    color: {tokens.TEXT};
}}
"""


def quit_prompt(
    parent: QWidget | None, project_name: str, *, several_pending: bool
) -> tuple[QMessageBox, QAbstractButton | None]:
    """Build the save decision for one project and return its optional batch action."""
    buttons = QMessageBox.StandardButton
    box = QMessageBox(parent)
    box.setWindowTitle("Unsaved Changes")
    box.setIcon(QMessageBox.Icon.Warning)
    box.setTextFormat(Qt.TextFormat.PlainText)
    box.setText(f"{project_name} has unsaved changes.\n\nSave the project before quitting?")
    box.setStandardButtons(buttons.Save | buttons.Discard | buttons.Cancel)
    box.setDefaultButton(buttons.Save)
    box.setEscapeButton(buttons.Cancel)
    discard_all = (
        box.addButton("Discard All", QMessageBox.ButtonRole.DestructiveRole)
        if several_pending
        else None
    )
    return box, discard_all


_FileIdentity = tuple[int, int, int, int]


def _canonical_project_path(path: str | Path) -> str:
    """Return a lexically normalized path key without touching the filesystem."""
    return os.path.normcase(os.path.abspath(os.fspath(path)))


def _project_file_identity(path: str | Path) -> _FileIdentity | None:
    """Return ``(parent_dev, parent_ino, file_dev, file_ino)`` for same-directory matching."""
    target = Path(os.path.join(os.getcwd(), os.fspath(path)))
    try:
        parent_stat = target.parent.stat()
        file_stat = target.lstat()
    except OSError:
        return None
    if parent_stat.st_ino == 0 or file_stat.st_ino == 0:
        return None
    return (parent_stat.st_dev, parent_stat.st_ino, file_stat.st_dev, file_stat.st_ino)


class _DeferredAutosaveOffer(QObject):
    """Wait for the shell's startup loop to regain control of the window."""

    def __init__(self, shell: ProjectShell, scanned: _AutosaveScan, startup_level: int) -> None:
        super().__init__(shell)
        self._shell = shell
        self._scanned = scanned
        self._startup_level = startup_level
        self._dispatcher = QAbstractEventDispatcher.instance()
        self._dispatcher.aboutToBlock.connect(self._resume_when_idle)

    @Slot()
    def _resume_when_idle(self) -> None:
        visible = self._shell.isVisible()
        if visible and self._shell._autosave_offer_blocked(self._startup_level):
            return
        self._dispatcher.aboutToBlock.disconnect(self._resume_when_idle)
        self.deleteLater()
        if visible:
            call_soon(
                self._shell,
                partial(self._shell._offer_untitled_autosaves, self._scanned, self._startup_level),
            )


class _DeferredProjectOpen(QObject):
    """Wait for the shell to become idle before draining queued CLI project opens."""

    def __init__(self, shell: ProjectShell) -> None:
        super().__init__(shell)
        self._shell = shell
        self._dispatcher = QAbstractEventDispatcher.instance()
        self._dispatcher.aboutToBlock.connect(self._resume_when_idle)

    @Slot()
    def _resume_when_idle(self) -> None:
        visible = self._shell.isVisible()
        if visible and self._shell._project_open_blocked():
            return
        self._dispatcher.aboutToBlock.disconnect(self._resume_when_idle)
        self._shell._project_open_waiter = None
        self.deleteLater()
        if visible:
            call_soon(self._shell, self._shell._drain_pending_project_opens)
        else:
            self._shell._pending_project_opens.clear()


class ProjectShell(QWidget):
    """Hosts one :class:`~asymmetry.gui.mainwindow.MainWindow` per open project, switched by a tab bar."""

    def __init__(self) -> None:
        super().__init__()
        # The [*] placeholder mirrors the active page's title verbatim, so the
        # unsaved marker follows the tab the user is looking at.
        self.setWindowTitle("Asymmetry — μSR Data Analysis[*]")
        icon = _load_window_icon()
        if icon is not None:
            self.setWindowIcon(icon)
        place_window_on_screen(self)
        self._window_geometry = WindowGeometry(self, _SHELL_WINDOW_GEOMETRY)
        self._width_before_maximise: int | None = None

        # Cache entries are keyed on id(run) and released by finalizers, so
        # nothing crosses projects; sharing one cache shares its memory budget
        # rather than handing every tab a budget of its own.
        self._reduction_cache = ReductionCache()
        self._startup_tasks = TaskRunner(self)
        self._outer_loop_level = max(1, QThread.currentThread().loopLevel())
        self._pending_project_opens: deque[Path] = deque()
        self._project_opens_deferred = False
        self._project_open_waiter: _DeferredProjectOpen | None = None
        self._page_identities: dict[MainWindow, tuple[str, _FileIdentity | None, bool]] = {}
        self._closed = False
        # A floating dock is a child *window*: hiding its page does not hide
        # it, so the outgoing page's floating docks are hidden by hand and
        # restored when that page comes back.
        self._hidden_floating_docks: dict[MainWindow, list[QDockWidget]] = {}

        # macOS shows the last native bar attached to a window, not the visible
        # one, so the shell owns the window's only bar and lends it the active
        # page's menus; each page's own bar stays hidden and non-native.
        self._menu_bar = QMenuBar()
        self._menu_bar.setSizePolicy(QSizePolicy.Policy.Maximum, QSizePolicy.Policy.Preferred)
        self.file_actions = project_file_actions(
            self,
            MainWindow,
            self._dispatch_file_action,
            context=Qt.ShortcutContext.ApplicationShortcut,
        )
        for group in self.file_actions:
            self.addActions(group)

        self._tabs = QTabBar()
        self._tabs.setDocumentMode(True)
        self._tabs.setDrawBase(False)
        self._tabs.setExpanding(False)
        self._tabs.setUsesScrollButtons(True)
        self._tabs.setElideMode(Qt.TextElideMode.ElideRight)
        self._tabs.setTabsClosable(True)

        row = QWidget()
        row.setObjectName("projectTabRow")
        row.setAttribute(Qt.WidgetAttribute.WA_StyledBackground, True)
        row.setStyleSheet(_TAB_ROW_QSS)
        row_layout = QHBoxLayout(row)
        row_layout.setContentsMargins(0, 0, 0, 0)
        row_layout.setSpacing(0)
        row_layout.addWidget(self._menu_bar)
        row_layout.addSpacing(16)
        row_layout.addWidget(self._tabs, 1, Qt.AlignmentFlag.AlignBottom)

        self._pages = QStackedWidget()

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)
        layout.addWidget(row)
        layout.addWidget(self._pages, 1)

        self._tabs.currentChanged.connect(self._on_tab_changed)
        self._tabs.tabCloseRequested.connect(
            lambda index: self.close_page(self._pages.widget(index))
        )

    def pages(self) -> list[MainWindow]:
        """Return the open projects in tab order."""
        return [self._pages.widget(index) for index in range(self._pages.count())]

    def current_page(self) -> MainWindow:
        """Return the project shown in the active tab."""
        return self._pages.currentWidget()

    def activate_existing(self, token: bytes, project_paths: Sequence[Path] = ()) -> None:
        """Restore the shell and queue any forwarded projects without blocking activation."""
        if self.isMinimized():
            self.setWindowState(self.windowState() & ~Qt.WindowState.WindowMinimized)
            self.show()
        self.raise_()
        if not token or not QApplication.platformName().startswith("wayland"):
            self.activateWindow()
        else:
            # Qt consumes the token in the native environment inside requestActivate().
            environment = QProcessEnvironment.systemEnvironment()
            previous = (
                environment.value(WAYLAND_ACTIVATION_TOKEN)
                if environment.contains(WAYLAND_ACTIVATION_TOKEN)
                else None
            )
            os.environ[WAYLAND_ACTIVATION_TOKEN] = os.fsdecode(token)
            try:
                self.activateWindow()
            finally:
                if previous is None:
                    os.environ.pop(WAYLAND_ACTIVATION_TOKEN, None)
                else:
                    os.environ[WAYLAND_ACTIVATION_TOKEN] = previous
        if project_paths:
            self.open_projects(project_paths)

    def add_project(self) -> MainWindow:
        """Open an empty project in a new tab and make it current."""
        page = MainWindow(self._pages, reduction_cache=self._reduction_cache, shell=self)
        self._pages.addWidget(page)
        page.menuBar().hide()
        index = self._tabs.addTab("")
        page.windowTitleChanged.connect(lambda _title, page=page: self._refresh_tab(page))
        page.dirty_changed.connect(lambda _dirty, page=page: self._refresh_tab(page))
        self._tabs.setCurrentIndex(index)
        self._refresh_tab(page)
        return page

    def restore_window(self) -> None:
        """Reopen as last closed; call once the first page is added and styled, before showing."""
        # The hidden layout has not yet given the window its minimum size.
        self.layout().activate()
        self._window_geometry.restore(lambda _available: None)
        if self.isMaximized():
            self._width_before_maximise = self.width()

    def resizeEvent(self, event: QResizeEvent) -> None:  # noqa: N802 — Qt override
        """Fit the panels once to the maximised size, which can arrive after the first layout."""
        super().resizeEvent(event)
        opened_width = self._width_before_maximise
        if opened_width is None or not self.isVisible():
            return
        # Showing the window can first widen it to its final minimum.
        if event.size().width() in (opened_width, self.minimumWidth()):
            return
        self._width_before_maximise = None
        if self.isMaximized():
            page = self.current_page()
            call_soon(page, page._apply_default_dock_sizes)

    def _dispatch_file_action(self, command: ProjectFileCommand, targets_project: bool) -> None:
        if QApplication.activeModalWidget() is not None:
            return
        page = self.current_page()
        # Menu actions can fire while Qt is restoring window focus.
        window = QApplication.activeWindow() or self
        while window is not None and window is not self:
            if targets_project and isinstance(window, MainWindow) and window._shell is self:
                page = window
            window = window.parentWidget()
        if window is self and page is not None:
            # A removed page remains a QObject child until deferred deletion.
            index = self._pages.indexOf(page)
            if index >= 0:
                self._tabs.setCurrentIndex(index)
                command(page)

    @staticmethod
    def _page_is_touched(page: MainWindow) -> bool:
        return bool(
            page._dirty
            or page._current_project_path is not None
            or page._data_browser.all_datasets()
        )

    def _find_open_page_index(self, path: str | Path) -> int | None:
        target = _canonical_project_path(path)
        pages = self.pages()
        for index, page in enumerate(pages):
            if (
                page._current_project_path is not None
                and _canonical_project_path(page._current_project_path) == target
            ):
                return index
        if not self._page_identities:
            return None
        target_identity = _project_file_identity(path)
        if target_identity is None:
            return None
        for index, page in enumerate(pages):
            entry = self._page_identities.get(page)
            if entry is not None and entry[1] == target_identity:
                return index
        return None

    def _reopen_incomplete_page(self, page: MainWindow, path: str) -> None:
        if not page._dirty:
            page._open_project_file(path)
            return
        reply = QMessageBox.warning(
            page,
            "Unsaved Changes",
            "This session has unsaved changes that will be lost on reopening this project.\n\n"
            "Save the project first?",
            QMessageBox.StandardButton.Save
            | QMessageBox.StandardButton.Discard
            | QMessageBox.StandardButton.Cancel,
            QMessageBox.StandardButton.Save,
        )
        if reply == QMessageBox.StandardButton.Discard:
            page._open_project_file(path)
        elif reply == QMessageBox.StandardButton.Save and page._current_project_path is not None:
            page._write_project(page._current_project_path)

    def _open_project_in_tab(self, path: str) -> None:
        existing = self._find_open_page_index(path)
        if existing is not None:
            self._tabs.setCurrentIndex(existing)
            page = self._pages.widget(existing)
            if page._project_load_incomplete:
                self._reopen_incomplete_page(page, path)
            return
        page = self.current_page()
        added = False
        if self._page_is_touched(page):
            page = self.add_project()
            added = True
        opened = page._open_project_file(path)
        if (
            added
            and not opened
            and not self._closed
            and self._pages.indexOf(page) >= 0
            and page._replacement_project_path is None
            and not self._page_is_touched(page)
            and self._pages.count() > 1
        ):
            self.close_page(page)

    def open_project(self, path: str) -> None:
        """Open the project at *path*, in the current tab if it is still untouched."""
        page = self.current_page()
        if page._queue_project_replacement(path):
            return
        if any(project._bulk_load_active for project in self.pages()):
            page._report_project_open_busy()
            return
        self._open_project_in_tab(path)

    def defer_project_opens(self, paths: Sequence[str | Path] = ()) -> None:
        """Seed startup project paths and hold draining until first paint."""
        self._project_opens_deferred = True
        if not self._closed and paths:
            self._pending_project_opens.extend(Path(path) for path in paths)

    def start_project_opens(self) -> None:
        """Release deferred startup and early-forwarded opens once the shell has painted."""
        self._project_opens_deferred = False
        if not self._closed and self._pending_project_opens:
            call_soon(self, self._drain_pending_project_opens)

    def open_projects(self, paths: Sequence[str | Path]) -> None:
        """Queue one or more project paths to open sequentially once the shell is idle."""
        if self._closed or not paths:
            return
        self._pending_project_opens.extend(Path(path) for path in paths)
        if not self._project_opens_deferred:
            call_soon(self, self._drain_pending_project_opens)

    def _project_open_blocked(self) -> bool:
        return (
            QThread.currentThread().loopLevel() > self._outer_loop_level
            or QApplication.activeModalWidget() is not None
            or any(
                page._bulk_load_active
                or page._project_restore is not None
                or page._replacement_project_path is not None
                or page._project_save_active
                for page in self.pages()
            )
        )

    def _wait_for_idle_project_open(self) -> None:
        if self._project_open_waiter is None:
            self._project_open_waiter = _DeferredProjectOpen(self)

    def _drain_pending_project_opens(self) -> None:
        if self._closed or self._project_opens_deferred or not self._pending_project_opens:
            return
        if not self.isVisible():
            self._pending_project_opens.clear()
            return
        if self._project_open_blocked():
            self._wait_for_idle_project_open()
            return
        path = str(self._pending_project_opens.popleft())
        self._open_project_in_tab(path)
        if not self._closed and self._pending_project_opens and self.isVisible():
            call_soon(self, self._drain_pending_project_opens)

    def recover_untitled_autosaves(self) -> None:
        """Discover unclaimed snapshots without holding a project open."""
        directory = untitled_autosave_directory()
        startup_level = QThread.currentThread().loopLevel()

        def scan(worker):
            errors = []
            candidates = recoverable_autosaves(
                directory, checkpoint=partial(check_task_cancelled, worker), on_error=errors.append
            )
            check_task_cancelled(worker)
            return candidates, errors

        self._startup_tasks.start(
            scan,
            on_finished=partial(self._offer_untitled_autosaves, startup_level=startup_level),
            on_error=self._log_autosave_scan_error,
        )

    def _log_autosave_scan_error(self, message: str) -> None:
        if self.isVisible():
            self.current_page()._log_panel.log(f"Could not check untitled autosaves: {message}")

    def _autosave_offer_blocked(self, startup_level: int) -> bool:
        # A project preparation loop can run before its progress dialog is shown.
        return (
            QThread.currentThread().loopLevel() > startup_level
            or QApplication.activeModalWidget() is not None
            or any(page._bulk_load_active for page in self.pages())
            or bool(self._pending_project_opens)
        )

    def _offer_untitled_autosaves(self, scanned: _AutosaveScan, startup_level: int) -> None:
        if not self.isVisible():
            return
        if self._autosave_offer_blocked(startup_level):
            _DeferredAutosaveOffer(self, scanned, startup_level)
            return
        candidates, errors = scanned
        log = self.current_page()._log_panel.log
        for message in errors:
            log(message)
        if not candidates:
            return
        dialog = QMessageBox(self)
        dialog.setWindowTitle("Recover Untitled Projects")
        dialog.setIcon(QMessageBox.Icon.Question)
        dialog.setText("Asymmetry found autosaves for untitled projects.")
        dialog.setInformativeText(
            "\n".join(
                datetime.fromtimestamp(candidate.modified_ns / 1_000_000_000).strftime(
                    "%Y-%m-%d %H:%M:%S"
                )
                for candidate in candidates
            )
        )
        recover = dialog.addButton("Recover", QMessageBox.ButtonRole.AcceptRole)
        discard = dialog.addButton("Discard", QMessageBox.ButtonRole.DestructiveRole)
        later = dialog.addButton("Later", QMessageBox.ButtonRole.RejectRole)
        dialog.setDefaultButton(later)
        dialog.setEscapeButton(later)
        dialog.exec()
        choice = dialog.clickedButton()
        if choice not in (recover, discard):
            return

        batch = self._run_autosave_task(
            "Discarding untitled autosaves…"
            if choice is discard
            else "Claiming untitled autosaves…",
            partial(act_on_autosaves, candidates=candidates, discard=choice is discard),
            on_abandoned=AutosaveBatch.release,
        )
        if batch is None:
            return
        try:
            for message in batch.errors:
                log(message)
            while batch.claims:
                page = self.add_project()
                snapshot = batch.claims.popleft()
                opened = False
                try:
                    opened = page._open_project_file(snapshot)
                except (ValueError, TypeError, KeyError, IndexError, OverflowError) as exc:
                    log(f"Could not restore untitled autosave {snapshot.path.name}: {exc}")
                finally:
                    if not opened:
                        snapshot.release()
                        if page._replacement_project_path is not None:
                            page._open_project_replacement()
                        else:
                            self.close_page(page)
        finally:
            batch.release()

    def _run_autosave_task(self, label, operation, *, on_abandoned=None):
        page = self.current_page()
        dialog = ProjectPreparation(self, on_abandoned=on_abandoned)
        dialog.setWindowTitle("Untitled Project Autosaves")
        dialog.setLabelText(label)
        page._bulk_load_active = True
        page._bulk_load_cancel = dialog.cancel_preparation
        try:
            return dialog.run(page._tasks, operation=operation)
        except (OSError, ValueError) as exc:
            page._log_panel.log(f"{label} {exc}")
            return None
        finally:
            page._bulk_load_active = False
            page._bulk_load_cancel = None
            dialog.hide()
            # Keep a cancelled dialog alive so a late worker result reaches on_abandoned.
            if not dialog.wasCanceled():
                dialog.deleteLater()

    def close_page(self, page: MainWindow) -> None:
        """Close one project's tab, after its own unsaved-work guard agrees."""
        # A child widget's close() still delivers a QCloseEvent, so this runs
        # the page's Save/Discard/Cancel prompt and worker shutdown.
        if not page.close():
            return
        index = self._pages.indexOf(page)
        self._hidden_floating_docks.pop(page, None)
        self._page_identities.pop(page, None)
        # The page stack shrinks before the tab does, so the currentChanged the
        # removal emits already sees matching indices.
        self._pages.removeWidget(page)
        self._tabs.removeTab(index)
        page.deleteLater()
        if self._pages.count() == 0:
            self.add_project()
        # Earlier settles froze the closed page out of the collector's reach. The page that
        # stays open schedules the next one, because a deleted page's timer never fires.
        self.current_page()._schedule_memory_settle()

    def _refresh_tab(self, page: MainWindow) -> None:
        index = self._pages.indexOf(page)
        path = page._current_project_path
        if path is None:
            self._page_identities.pop(page, None)
        else:
            previous = self._page_identities.get(page)
            if previous is None or previous[0] != path or (previous[2] and not page._dirty):
                self._page_identities[page] = (path, _project_file_identity(path), page._dirty)
            elif previous[2] != page._dirty:
                self._page_identities[page] = (previous[0], previous[1], page._dirty)
        name = Path(path).stem if path else "Untitled"
        self._tabs.setTabText(index, f"{name}*" if page._dirty else name)
        self._tabs.setTabToolTip(index, path or "")
        if page is self.current_page():
            self.setWindowTitle(page.windowTitle())
            self.setWindowModified(page.isWindowModified())

    def _on_tab_changed(self, index: int) -> None:
        if index < 0:
            # The last tab was just removed; close_page adds a fresh one.
            return
        outgoing = self._pages.currentWidget()
        page = self._pages.widget(index)
        if outgoing is not page:
            floating = [
                dock
                for dock in outgoing.findChildren(QDockWidget)
                if dock.isFloating() and dock.isVisible()
            ]
            self._hidden_floating_docks[outgoing] = floating
            for dock in floating:
                dock.hide()
        self._menu_bar.clear()
        self._menu_bar.addActions(page.menuBar().actions())
        self._pages.setCurrentIndex(index)
        for dock in self._hidden_floating_docks.pop(page, []):
            dock.show()
        self.setWindowTitle(page.windowTitle())
        self.setWindowModified(page.isWindowModified())

    def _confirm_quit(self, pages: list[MainWindow]) -> bool:
        """Resolve unsaved work in tab order before tearing down any project."""
        buttons = QMessageBox.StandardButton
        discarded_generations: dict[MainWindow, int] = {}
        # A modal prompt can deliver a background result to any open project.
        while pending := [
            (index, page)
            for index, page in enumerate(pages)
            if page._dirty and discarded_generations.get(page) != page._dirty_generation
        ]:
            index, page = pending[0]
            self._tabs.setCurrentIndex(index)
            name = (
                self._tabs.tabText(index).removesuffix("*")
                if page._current_project_path is not None
                else f"Untitled (tab {index + 1})"
            )
            box, discard_all = quit_prompt(page, name, several_pending=len(pending) > 1)
            box.exec()
            choice = box.clickedButton()
            discard_remaining = discard_all is not None and choice is discard_all
            reply = box.standardButton(choice) if choice is not None else buttons.NoButton
            box.deleteLater()
            if discard_remaining:
                return True
            if reply == buttons.Discard:
                discarded_generations[page] = page._dirty_generation
            elif reply != buttons.Save or not page._save_before_project_change():
                return False
        return True

    def closeEvent(self, event) -> None:
        """Quit: every project gets its guard before anything is torn down."""
        pages = self.pages()
        # A bulk load's nested event loop is on the stack; kick off the same
        # cooperative-cancel-then-abandon escape its Cancel button uses so the
        # next quit attempt succeeds.
        for page in pages:
            if page._bulk_load_active:
                if page._bulk_load_cancel is not None:
                    page._bulk_load_cancel()
                page.statusBar().showMessage("Stopping file load — try closing again in a moment.")
                event.ignore()
                return
        if not self._confirm_quit(pages):
            event.ignore()
            return
        for page in pages:
            if page._defer_project_change_while_saving():
                event.ignore()
                return
        self._window_geometry.save()
        self._closed = True
        self._pending_project_opens.clear()
        self._startup_tasks.shutdown()
        for page in pages:
            page._autosave.close()
            page._shutdown_workers()
        super().closeEvent(event)

"""Project commands shared by the File menu and its keyboard shortcuts."""

from __future__ import annotations

from collections.abc import Callable
from typing import TYPE_CHECKING

from PySide6.QtCore import Qt
from PySide6.QtGui import QAction, QKeySequence
from PySide6.QtWidgets import QWidget

if TYPE_CHECKING:
    from asymmetry.gui.mainwindow import MainWindow

ProjectFileCommand = Callable[["MainWindow"], None]


def project_file_actions(
    parent: QWidget,
    window_type: type[MainWindow],
    dispatch: Callable[[ProjectFileCommand, bool], None],
    *,
    context: Qt.ShortcutContext = Qt.ShortcutContext.WindowShortcut,
) -> tuple[list[QAction], list[QAction]]:
    """Build the document and closing groups of the File menu."""
    key = QKeySequence.StandardKey
    # Qt's standard Save As and Quit bindings vary across versions and platforms.
    save_as_bindings = [QKeySequence("Ctrl+Shift+S")]
    quit_bindings = [QKeySequence("Ctrl+Q")]

    def actions(
        *entries: tuple[
            str, QKeySequence.StandardKey | list[QKeySequence], ProjectFileCommand, bool
        ],
    ) -> list[QAction]:
        group = []
        for label, binding, command, targets_project in entries:
            action = QAction(label, parent)
            action.setShortcuts(binding)
            action.setShortcutContext(context)
            action.triggered.connect(
                lambda _checked=False, command=command, targets_project=targets_project: dispatch(
                    command, targets_project
                )
            )
            group.append(action)
        return group

    return (
        actions(
            ("&New Project", key.New, window_type._on_new_project, False),
            ("Open Project…", key.Open, window_type._on_open_project, True),
            ("&Save Project", key.Save, window_type._on_save_project, True),
            ("Save Project &As…", save_as_bindings, window_type._on_save_project_as, True),
        ),
        actions(
            ("Close Project", key.Close, window_type._on_close_project, True),
            ("E&xit", quit_bindings, window_type._on_exit, False),
        ),
    )

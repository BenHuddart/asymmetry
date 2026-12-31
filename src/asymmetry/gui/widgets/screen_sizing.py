"""Open top-level windows at a comfortable, screen-aware default size.

Several auxiliary windows and dialogs hard-coded generous default sizes
(``resize(1280, 920)`` etc.) that exceed a 13-inch laptop's ~800 px-high work
area, so they opened with the title bar clipped above the menu bar. This helper
caps the *initial* size to a fraction of the available geometry (excluding the
taskbar/dock) while preferring the spacious size on larger displays, mirroring
the screen-aware sizing the main window already uses.
"""

from __future__ import annotations

from collections.abc import Callable

from PySide6.QtCore import (
    QDeadlineTimer,
    QEvent,
    QMargins,
    QObject,
    QPoint,
    QRect,
    QSettings,
    QSize,
    Qt,
    QTimer,
    Slot,
)
from PySide6.QtGui import QGuiApplication, QWindowStateChangeEvent
from PySide6.QtWidgets import QWidget

from asymmetry.gui.screen_guard import screen_for

_NON_NORMAL = (
    Qt.WindowState.WindowMinimized
    | Qt.WindowState.WindowMaximized
    | Qt.WindowState.WindowFullScreen
)


def resize_to_available(
    window: QWidget,
    preferred_width: int,
    preferred_height: int,
    *,
    width_fraction: float = 0.92,
    height_fraction: float = 0.9,
    min_width: int = 640,
    min_height: int = 480,
    center: bool = False,
) -> None:
    """Resize ``window`` to ``preferred`` size, capped to the available screen.

    The width/height are each capped at the given fraction of the screen's
    available geometry (work area), so the window never opens taller or wider
    than fits on the current display, then floored at ``min_*`` so it stays
    usable on a tiny screen. Positioning is left to Qt by default (a parented
    dialog keeps its parent-relative placement); pass ``center=True`` to centre
    the window in the available geometry instead. Falls back to the preferred
    size verbatim when no screen can be resolved (e.g. some headless contexts).
    """
    # Never QWidget.screen(): callers here are transient dialogs, and PySide's
    # .screen() binding ties the shared QScreen wrapper's lifetime to the
    # receiver's wrapper (see gui/screen_guard.py — the FB↔FFT crash).
    screen = screen_for(window)
    if screen is None:
        window.resize(preferred_width, preferred_height)
        return

    available = screen.availableGeometry()
    width = max(min_width, min(preferred_width, round(available.width() * width_fraction)))
    height = max(min_height, min(preferred_height, round(available.height() * height_fraction)))
    window.resize(width, height)

    if center:
        frame = window.frameGeometry()
        frame.moveCenter(available.center())
        window.move(frame.topLeft())


class WindowGeometry(QObject):
    """Remember a top-level window's last settled normal client rectangle."""

    def __init__(self, window: QWidget, settings_key: str) -> None:
        super().__init__(window)
        self._window = window
        self._settings_key = settings_key
        self._normal = window.geometry()
        self._non_normal: QRect | None = None
        self._record_timer = QTimer(self)
        self._record_timer.setSingleShot(True)
        self._record_timer.timeout.connect(self._record_geometry)
        window.installEventFilter(self)

    def restore(self, adapt_layout: Callable[[QSize], None]) -> bool:
        """Restore the saved client rectangle in the screen's logical pixels."""
        saved = QSettings().value(self._settings_key)
        normal = saved.get("normal") if isinstance(saved, dict) else None
        if not isinstance(normal, QRect) or not normal.isValid():
            return False

        window = self._window
        _clamp_client_geometry(window, normal, QMargins(), adapt_layout)
        self._normal = window.geometry()
        if saved.get("maximised") is True:
            window.setWindowState(window.windowState() | Qt.WindowState.WindowMaximized)
        _ClampDecoratedWindow(window, adapt_layout)
        return True

    def save(self) -> None:
        """Store normal geometry and the maximise state under one key."""
        window = self._window
        self._record_geometry()
        normal = self._normal
        if window.isMaximized():
            normal = _on_screen_of(window, normal)
        QSettings().setValue(
            self._settings_key, {"normal": normal, "maximised": window.isMaximized()}
        )

    def eventFilter(self, watched: QObject, event: QEvent) -> bool:  # noqa: N802
        if event.type() in (
            QEvent.Type.Move,
            QEvent.Type.Resize,
            QEvent.Type.Show,
            QEvent.Type.WindowStateChange,
        ):
            if self._window.windowState() & _NON_NORMAL:
                self._record_geometry()
            else:
                # A native maximise can resize the widget before its state changes.
                self._record_timer.start()
        return False

    @Slot()
    def _record_geometry(self) -> None:
        rectangle = self._window.geometry()
        if self._window.windowState() & _NON_NORMAL:
            self._non_normal = rectangle
        elif rectangle != self._non_normal:
            # Until the native configure arrives, showNormal still returns the maximised rect.
            self._normal = rectangle
            self._non_normal = None


def _on_screen_of(window: QWidget, normal: QRect) -> QRect:
    """Carry *normal* to the monitor a maximised window was moved to, at the same offset."""
    current = screen_for(window, position=window.geometry().center())
    previous = screen_for(window, position=normal.center())
    if current is None or previous is None:
        return normal
    return normal.translated(
        current.availableGeometry().topLeft() - previous.availableGeometry().topLeft()
    )


def _clamp_client_geometry(
    window: QWidget,
    normal: QRect,
    margins: QMargins,
    adapt_layout: Callable[[QSize], None],
) -> None:
    screen = screen_for(window, position=normal.center())
    if screen is None:
        window.setGeometry(normal)
        return
    available = screen.availableGeometry().marginsRemoved(margins)
    adapt_layout(available.size())
    size = normal.size().boundedTo(available.size()).expandedTo(window.minimumSize())
    position = QPoint(
        max(available.left(), min(normal.left(), available.right() - size.width() + 1)),
        max(available.top(), min(normal.top(), available.bottom() - size.height() + 1)),
    )
    window.setGeometry(QRect(position, size))


class _ClampDecoratedWindow(QObject):
    """Recheck the restore when the normal window has its native frame."""

    def __init__(self, window: QWidget, adapt_layout: Callable[[QSize], None]) -> None:
        super().__init__(window)
        self._window = window
        self._adapt_layout = adapt_layout
        self._previous_margins = QMargins()
        self._undelivered: QRect | None = None
        self._frame_deadline = QDeadlineTimer()
        self._timer = QTimer(self)
        self._timer.setInterval(16)
        self._timer.timeout.connect(self._finish_placement)
        window.installEventFilter(self)

    def eventFilter(self, watched: QObject, event: QEvent) -> bool:  # noqa: N802
        window = self._window
        if event.type() == QEvent.Type.Show:
            if window.testAttribute(Qt.WidgetAttribute.WA_DontShowOnScreen):
                window.removeEventFilter(self)
                self.deleteLater()
                return False
        elif isinstance(event, QWindowStateChangeEvent) and event.oldState() & _NON_NORMAL:
            handle = window.windowHandle()
            if handle is not None:
                self._previous_margins = handle.frameMargins()
            self._undelivered = window.geometry()
        else:
            return False
        if not window.windowState() & _NON_NORMAL:
            self._frame_deadline.setRemainingTime(250)
            self._timer.start()
        return False

    @Slot()
    def _finish_placement(self) -> None:
        window = self._window
        if not window.isVisible() or window.windowState() & _NON_NORMAL:
            self._timer.stop()
            return
        # Until the native configure arrives this is still the maximised rectangle, and
        # clamping it would replace the normal size on its way.
        if window.geometry() == self._undelivered and not self._frame_deadline.hasExpired():
            return
        margins = window.windowHandle().frameMargins()
        # X11's window manager may publish frame extents after the first event pass.
        # A display with no window manager may legitimately stay undecorated.
        if (
            QGuiApplication.platformName() == "xcb"
            and (margins.isNull() or margins == self._previous_margins)
            and not self._frame_deadline.hasExpired()
        ):
            return
        self._timer.stop()
        window.removeEventFilter(self)
        _clamp_client_geometry(window, window.geometry(), margins, self._adapt_layout)
        self.deleteLater()

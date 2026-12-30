"""Deferred callbacks that end with the object they belong to."""

from __future__ import annotations

from collections.abc import Callable

from PySide6.QtCore import QObject, QTimer


def call_soon(context: QObject, callback: Callable[[], object]) -> None:
    """Run *callback* on the next event-loop turn unless *context* is destroyed first."""
    # A timer owned by the context is the only form that does both jobs. Before 6.12,
    # PySide does not report an exception from singleShot(0, context, slot), and
    # singleShot(0, slot) still calls a bound method whose receiver is destroyed.
    timer = QTimer(context)
    timer.setSingleShot(True)
    timer.timeout.connect(callback)
    timer.timeout.connect(timer.deleteLater)
    timer.start(0)

"""Deferred callbacks report errors at once and end with their context."""

import sys

import pytest
import shiboken6
from PySide6.QtCore import QObject, QTimer

from asymmetry.gui.utils.call_soon import call_soon
from tests._qt_helpers import flush_deferred_deletes

pytestmark = pytest.mark.gui


def test_callback_waits_for_the_event_loop_and_runs_once(qapp):
    context = QObject()
    calls = []
    call_soon(context, lambda: calls.append("run"))
    assert calls == []
    qapp.processEvents()
    flush_deferred_deletes(qapp)
    assert calls == ["run"]
    assert context.findChildren(QTimer) == []


def test_callback_is_dropped_when_its_context_is_destroyed(qapp):
    calls = []

    class Receiver(QObject):
        def run(self):
            calls.append("bound method")

    context = Receiver()
    call_soon(context, context.run)
    call_soon(context, lambda: calls.append("closure"))
    shiboken6.delete(context)
    qapp.processEvents()
    assert calls == []


def test_error_is_reported_before_the_next_callback(qapp, monkeypatch):
    context = QObject()
    events = []
    monkeypatch.setattr(sys, "excepthook", lambda _type, error, _tb: events.append(str(error)))

    def fail():
        raise ValueError("injected")

    call_soon(context, fail)
    call_soon(context, lambda: events.append("next"))
    qapp.processEvents()
    assert events == ["injected", "next"]

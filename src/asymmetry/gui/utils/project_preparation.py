"""Cancellable project preparation, before any active session is replaced."""

from enum import Enum, auto
from typing import override

from PySide6.QtCore import QEventLoop, Qt, QTimer, Slot
from PySide6.QtWidgets import QProgressDialog

from asymmetry.core.project.preparation import load_prepared_project
from asymmetry.gui.tasks import check_task_cancelled


def _read_project(worker, path):
    try:
        return load_prepared_project(path, checkpoint=lambda: check_task_cancelled(worker))
    except (ValueError, OSError) as exc:
        return exc


class RestorePhase(Enum):
    PREPARING = auto()
    APPLYING = auto()
    FINALIZING = auto()


class ProjectPreparation(QProgressDialog):
    """One modal request; cancellation discards any late result."""

    def __init__(self, parent, *, on_abandoned=None):
        super().__init__("Checking project…", "Cancel", 0, 0, parent)
        self.setWindowTitle("Opening Project")
        self.setWindowModality(Qt.WindowModality.WindowModal)
        self.setMinimumDuration(400)
        self.setAutoClose(False)
        self.setAutoReset(False)
        self._loop = QEventLoop(self)
        self._result = None
        self._worker = None
        self._phase = RestorePhase.PREPARING
        self._on_abandoned = on_abandoned
        self.canceled.connect(self.cancel_preparation)
        self.rejected.connect(self.cancel_preparation)

    def run(self, tasks, path=None, *, operation=None, keep_open=False):
        """Await one detached phase, optionally keeping progress for the next phase."""
        self.setValue(0)
        if keep_open:
            self.show()
        if self.wasCanceled():
            return None
        self._worker = tasks.start(
            lambda worker: _read_project(worker, path) if operation is None else operation(worker),
            on_finished=self._finished,
            on_error=self._error,
            on_cancelled=self._loop.quit,
            on_progress=self._progress,
        )
        self._loop.exec()
        self._worker = None
        result = self._result
        self._result = None
        cancelled = self.wasCanceled()
        if not keep_open or cancelled:
            self.hide()
        if cancelled:
            self._abandon(result)
            return None
        if isinstance(result, (ValueError, OSError)):
            raise result
        return result

    @Slot()
    def cancel_preparation(self):
        if self._phase is RestorePhase.FINALIZING:
            return
        if self._worker is not None:
            self._worker.cancel()
            self._loop.quit()
        self.cancel()

    def prepare_phase(self, label):
        self.setLabelText(label)
        self.setRange(0, 0)

    def apply_phases(self, phases):
        """Apply one GUI phase per turn through the same progress dialog."""
        error = None

        def advance():
            nonlocal error
            try:
                label = next(phases)
            except StopIteration:
                self._loop.quit()
                return
            except BaseException as exc:  # Re-raise to the synchronous application caller.
                error = exc
                self._loop.quit()
                return
            self.setLabelText(label)
            QTimer.singleShot(0, self, advance)

        self._phase = RestorePhase.APPLYING
        self.prepare_phase("Restoring project…")
        QTimer.singleShot(0, self, advance)
        self._loop.exec()
        if error is not None:
            raise error

    def finalize_publication(self):
        """Finish view publication for the surviving runs after an application cancel."""
        self._phase = RestorePhase.FINALIZING
        if self.wasCanceled():
            self.reset()
            self.show()
        self.setCancelButton(None)

    @override
    def closeEvent(self, event):
        if self._phase is RestorePhase.FINALIZING:
            event.ignore()
            return
        super().closeEvent(event)

    @override
    def reject(self):
        if self._phase is not RestorePhase.FINALIZING:
            super().reject()

    @Slot(object)
    def _finished(self, result):
        if self._worker is not None and self._loop.isRunning():
            self._result = result
            self._loop.quit()
        else:
            self._abandon(result)

    def _abandon(self, result):
        if self._on_abandoned is not None and result is not None:
            self._on_abandoned(result)

    @Slot(str)
    def _error(self, message):
        if self._worker is not None and self._loop.isRunning():
            self._result = ValueError(message)
            self._loop.quit()

    @Slot(int, int, str)
    def _progress(self, done, total, label):
        if self._worker is not None and self._loop.isRunning():
            self.setRange(0, total)
            self.setLabelText(label)
            self.setValue(done)

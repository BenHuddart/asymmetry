"""Cancellable project preparation, before any active session is replaced."""

from enum import Enum, auto

from PySide6.QtCore import QEventLoop, QSignalBlocker, Qt, QTimer, Slot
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
        # QProgressDialog arms its delayed-show timer on construction.
        self.reset()
        self._loop = QEventLoop(self)
        self._result = None
        self._worker = None
        self._phase = RestorePhase.PREPARING
        self._on_abandoned = on_abandoned
        self.canceled.connect(self.cancel_preparation)
        self.rejected.connect(self.cancel_preparation)

    def run(self, tasks, path=None, *, operation=None, keep_open=False):
        """Await one detached phase, optionally keeping progress for the next phase."""
        if self.wasCanceled():
            return None
        if self._worker is not None:
            raise RuntimeError("Project preparation already owns a worker")
        self.setValue(0)
        if keep_open:
            self.show()
        if self.wasCanceled():
            self.hide()
            return None
        self._worker = tasks.start(
            lambda worker: _read_project(worker, path) if operation is None else operation(worker),
            on_finished=self._finished,
            on_error=self._error,
            on_cancelled=self._cancelled,
            on_progress=self._progress,
        )
        self._loop.exec()
        self._worker = None
        result = self._result
        self._result = None
        cancelled = self.wasCanceled()
        failed = isinstance(result, (ValueError, OSError))
        if not keep_open or cancelled or failed:
            self.hide()
        if cancelled:
            self._abandon(result)
            return None
        if failed:
            raise result
        return result

    @Slot()
    def hide(self):
        """Hide progress and disarm any delayed show without altering cancellation."""
        if not self.wasCanceled():
            with QSignalBlocker(self):
                self.reset()
        super().hide()

    @Slot()
    def cancel_preparation(self):
        if self._worker is not None:
            self._worker.cancel()
            self._loop.quit()
        self.cancel()

    def prepare_phase(self, label):
        self.setLabelText(label)
        self.setRange(0, 0)

    def apply_phases(self, phases):
        """Apply one GUI phase per turn through the same progress dialog."""
        application_loop = QEventLoop(self)
        error = None
        completed = False

        def advance():
            nonlocal error, completed
            if self._phase is RestorePhase.FINALIZING and self.wasCanceled():
                application_loop.quit()
                return
            try:
                label = next(phases)
            except StopIteration:
                completed = True
                application_loop.quit()
                return
            except BaseException as exc:  # Re-raise to the synchronous application caller.
                error = exc
                application_loop.quit()
                return
            self.setLabelText(label)
            QTimer.singleShot(0, self, advance)

        self._phase = RestorePhase.APPLYING
        self.prepare_phase("Restoring project…")
        QTimer.singleShot(0, self, advance)
        application_loop.exec()
        if error is not None:
            raise error
        return completed

    def resume_after_item_cancel(self):
        """Keep progress on the surviving run set after stopping item application."""
        with QSignalBlocker(self):
            self.reset()
        self.show()

    def begin_workspace_publication(self):
        """Permit cancellation once the browser and model own the applied runs."""
        self._phase = RestorePhase.FINALIZING

    @Slot()
    def _cancelled(self):
        if self._worker is not None and self._loop.isRunning():
            self._loop.quit()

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

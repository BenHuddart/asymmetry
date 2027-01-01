"""Crash-recovery snapshots owned by one project window."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

from PySide6.QtCore import QTimer

from asymmetry.core.project.schema import save_project
from asymmetry.gui.fit_settings import autosave_interval_minutes
from asymmetry.gui.tasks import check_task_cancelled
from asymmetry.gui.utils.untitled_autosave import (
    LEGACY_AUTOSAVE_NAME,
    UntitledAutosave,
    is_managed_autosave,
    new_untitled_autosave_path,
)

if TYPE_CHECKING:
    from asymmetry.core.project.sources import ProjectSourceApplication
    from asymmetry.gui.mainwindow import MainWindow

_FIRST_UNTITLED_AUTOSAVE_MS = 60_000


def saved_autosave_path(path: str) -> Path:
    """Locate the autosave sibling of a named project."""
    current = Path(path)
    return current.with_name(f"{current.stem}.autosave.asymp")


def validate_named_project_path(path: str) -> None:
    """Protect managed snapshots from a named save and its future autosaves."""
    if is_managed_autosave(Path(path)) or is_managed_autosave(saved_autosave_path(path)):
        raise ValueError("Choose a project name outside the untitled autosave namespace.")


class ProjectAutosave:
    """Keep a tab's snapshots and their locks until a matching save or close."""

    def __init__(self, window: MainWindow) -> None:
        self._window = window
        self._new_snapshot_path = new_untitled_autosave_path()
        self._snapshot: UntitledAutosave | None = None
        self._recovery_original: UntitledAutosave | None = None
        self.timer = QTimer(window)
        self.timer.setSingleShot(True)
        self.timer.timeout.connect(self.write)

    def path(self) -> Path:
        """Locate the snapshot for the next autosave."""
        current = self._window._current_project_path
        if current is not None:
            return saved_autosave_path(current)
        return self._snapshot.path if self._snapshot is not None else self._new_snapshot_path

    def arm(self, *, recurring: bool = False) -> None:
        """Schedule a first untitled snapshot or the regular autosave interval."""
        if self.timer.isActive() or self._window._project_save_active:
            return
        minutes = autosave_interval_minutes()
        if minutes <= 0:
            return
        first = self._window._current_project_path is None and self._snapshot is None
        interval = _FIRST_UNTITLED_AUTOSAVE_MS if first and not recurring else minutes * 60_000
        self.timer.start(interval)

    def write(self) -> None:
        """Capture widget state before dispatching the atomic write."""
        window = self._window
        if not window._dirty or autosave_interval_minutes() <= 0:
            return
        if window._project_load_incomplete and window._current_project_path is not None:
            return
        if window._project_save_active or window._restoring_project:
            self.timer.start(self.timer.interval() or _FIRST_UNTITLED_AUTOSAVE_MS)
            return
        try:
            state = window.collect_project_state()
        except Exception as exc:
            window._log_panel.error(f"Autosave skipped: {exc}")
            self.arm(recurring=True)
            return
        path = self.path()
        untitled = window._current_project_path is None
        owned = self._snapshot if untitled else None
        window._project_save_active = True

        def write_snapshot(worker):
            check_task_cancelled(worker)
            path.parent.mkdir(parents=True, exist_ok=True)
            snapshot = owned
            if untitled and snapshot is None:
                snapshot = UntitledAutosave.claim(path)
                if snapshot is None:
                    raise OSError(f"Another project owns {path.name}")
            elif not untitled and is_managed_autosave(path):
                raise ValueError("The project's autosave name is reserved for untitled projects.")
            save_project(state, path, backup=False)
            return snapshot

        window._tasks.start(
            write_snapshot,
            on_finished=lambda snapshot: self._written(path, snapshot),
            on_error=self._write_failed,
            on_cancelled=self._write_ended,
        )

    def _written(self, path: Path, snapshot: UntitledAutosave | None) -> None:
        if snapshot is not None:
            self._snapshot = snapshot
        self._window._log_panel.log(f"Autosaved to {path.name}")
        self._write_ended()

    def _write_failed(self, message: str) -> None:
        self._window._log_panel.error(f"Autosave failed: {message}")
        self._write_ended()

    def _write_ended(self) -> None:
        self._window._project_save_active = False
        if self._window._dirty:
            self.arm(recurring=True)

    def adopt(self, snapshot: UntitledAutosave, application: ProjectSourceApplication) -> None:
        """Own the original bytes until the restored state can replace them."""
        window = self._window
        state = application.prepared.state
        expected = {entry["run_number"] for entry in state.get("datasets", [])}
        expected.update(
            entry["combined_run_number"] for entry in state.get("combined_datasets", [])
        )
        browser = window._data_browser
        loaded = set()
        for dataset in browser.all_datasets():
            if dataset.run is not None:
                loaded.add(dataset.run_number)
            loaded.update(
                source.run_number
                for source in browser.get_combined_source_datasets(dataset.run_number)
                if source.run is not None
            )
        if (
            window._project_load_incomplete
            or not expected <= loaded
            or any(
                fact.source.owner.active and not application.available(index)
                for index, fact in enumerate(application.verification)
            )
        ):
            self._recovery_original = snapshot
            return
        if snapshot.path.name == LEGACY_AUTOSAVE_NAME:
            self._move_legacy_snapshot(snapshot)
        else:
            self._snapshot = snapshot

    def _move_legacy_snapshot(self, snapshot: UntitledAutosave) -> None:
        self._recovery_original = snapshot
        self._window._project_save_active = True
        destination = self._new_snapshot_path

        def move(worker):
            check_task_cancelled(worker)
            # A committed rename consumes the old lease and must deliver the new one.
            return snapshot.move_to(destination)

        self._window._tasks.start(
            move,
            on_finished=self._legacy_moved,
            on_error=self._legacy_move_failed,
            on_cancelled=self._write_ended,
        )

    def _legacy_moved(self, snapshot: UntitledAutosave) -> None:
        self._snapshot = snapshot
        self._recovery_original = None
        self._write_ended()

    def _legacy_move_failed(self, message: str) -> None:
        self._window._log_panel.warning(f"Could not move untitled autosave: {message}")
        self._write_ended()

    def saved(self, previous_path: str | None, path: str) -> None:
        """Remove snapshots replaced by a save of the current project generation."""
        self._release_snapshot(self._snapshot, discard=True)
        self._snapshot = None
        self._release_snapshot(self._recovery_original, discard=True)
        self._recovery_original = None
        for saved_path in {previous_path, path} - {None}:
            self._remove_saved_snapshot(saved_path, committed=Path(path))

    def close(self, *, remove_saved: bool = False) -> None:
        """Release the tab's locks and preserve unsaved work for recovery."""
        self.timer.stop()
        self._release_snapshot(self._snapshot, discard=not self._window._dirty)
        self._snapshot = None
        self._release_snapshot(self._recovery_original, discard=False)
        self._recovery_original = None
        current = self._window._current_project_path
        if (
            remove_saved
            and not self._window._dirty
            and not self._window._project_load_incomplete
            and current is not None
        ):
            self._remove_saved_snapshot(current)

    def reset(self) -> None:
        """Release the outgoing project before reusing its standalone window."""
        self.close()
        self._new_snapshot_path = new_untitled_autosave_path()

    def _release_snapshot(self, snapshot: UntitledAutosave | None, *, discard: bool) -> None:
        if snapshot is None:
            return
        try:
            if discard:
                snapshot.discard()
        except OSError as exc:
            self._window._log_panel.warning(f"Could not remove autosave: {exc}")
        finally:
            snapshot.release()

    def _remove_saved_snapshot(self, path: str, *, committed: Path | None = None) -> None:
        try:
            snapshot = saved_autosave_path(path)
            if is_managed_autosave(snapshot):
                return
            if (
                committed is not None
                and committed.exists()
                and snapshot.exists()
                and snapshot.samefile(committed)
            ):
                return
            snapshot.unlink(missing_ok=True)
        except OSError as exc:
            self._window._log_panel.warning(f"Could not remove autosave: {exc}")

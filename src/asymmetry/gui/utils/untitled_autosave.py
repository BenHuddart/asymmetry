"""Paths and exclusive ownership for untitled project snapshots."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from fnmatch import fnmatchcase
from pathlib import Path
from stat import S_ISREG
from uuid import uuid4

from PySide6.QtCore import QLockFile

from asymmetry.gui.utils import app_data

LEGACY_AUTOSAVE_NAME = "untitled.autosave.asymp"
_UNTITLED_PATTERN = "untitled-?*.autosave.asymp"


def untitled_autosave_directory() -> Path:
    """Locate the snapshot directory without creating it."""
    return app_data.app_data_dir() / "autosave"


def new_untitled_autosave_path() -> Path:
    """Allocate a project snapshot name without creating any files."""
    return untitled_autosave_directory() / f"untitled-{uuid4().hex}.autosave.asymp"


def is_managed_autosave(path: Path) -> bool:
    """Recognise the reserved snapshot namespace through filesystem aliases."""
    directory = untitled_autosave_directory().resolve()
    for candidate in (path.parent.resolve() / path.name, path.resolve()):
        name = candidate.name.casefold()
        if name == LEGACY_AUTOSAVE_NAME or fnmatchcase(name, _UNTITLED_PATTERN):
            if candidate.parent == directory:
                return True
            try:
                if candidate.parent.samefile(directory):
                    return True
            except FileNotFoundError:
                continue
    return False


class UntitledAutosave:
    """Exclusive access to a snapshot for as long as the acquired lock is held."""

    def __init__(self, path: Path, lock: QLockFile) -> None:
        if not lock.isLocked():
            raise ValueError("An untitled autosave requires an acquired lock")
        self.path = path
        self._lock = lock

    @classmethod
    def claim(cls, path: Path) -> UntitledAutosave | None:
        """Claim a snapshot without waiting for other owners."""
        lock = QLockFile(f"{path}.lock")
        lock.setStaleLockTime(0)
        if lock.tryLock(0):
            return cls(path, lock)
        if lock.error() == QLockFile.LockError.LockFailedError:
            return None
        raise OSError(f"Could not lock {path.name}: {lock.error().name}")

    def discard(self) -> None:
        """Remove the snapshot while holding its lock."""
        if not self._lock.isLocked():
            raise RuntimeError("Removing an untitled autosave requires its lock")
        self.path.unlink(missing_ok=True)

    def release(self) -> None:
        """Release the lock and leave the snapshot in place."""
        self._lock.unlock()

    def move_to(self, path: Path) -> UntitledAutosave:
        """Rename a legacy snapshot while holding both source and destination locks."""
        if not self._lock.isLocked() or path.parent != self.path.parent:
            raise ValueError(
                "Moving an untitled autosave requires a locked source in the same directory"
            )
        destination = self.claim(path)
        if destination is None:
            raise FileExistsError(f"An untitled autosave already owns {path.name}")
        try:
            if path.exists():
                raise FileExistsError(f"An untitled autosave already exists at {path.name}")
            self.path.replace(path)
        except OSError:
            destination.release()
            raise
        self.release()
        return destination


@dataclass(frozen=True)
class RecoverableAutosave:
    """Identity and last modification time of a snapshot offered for recovery."""

    path: Path
    modified_ns: int
    device: int
    inode: int
    size: int

    @classmethod
    def read(cls, path: Path) -> RecoverableAutosave | None:
        try:
            stat = path.lstat()
        except FileNotFoundError:
            return None
        if not S_ISREG(stat.st_mode):
            return None
        return cls(path, stat.st_mtime_ns, stat.st_dev, stat.st_ino, stat.st_size)

    def claim(self) -> UntitledAutosave | None:
        """Acquire the lock again and confirm the offered file is still present."""
        snapshot = UntitledAutosave.claim(self.path)
        if snapshot is None:
            return None
        keep = False
        try:
            keep = self == self.read(self.path)
            return snapshot if keep else None
        finally:
            if not keep:
                snapshot.release()


def recoverable_autosaves(
    directory: Path, *, checkpoint=None, on_error=None
) -> list[RecoverableAutosave]:
    """List untitled snapshots that are not in use, most recent first."""
    paths = directory.iterdir() if directory.is_dir() else ()
    candidates = []
    for path in paths:
        if checkpoint is not None:
            checkpoint()
        if path.name != LEGACY_AUTOSAVE_NAME and not fnmatchcase(path.name, _UNTITLED_PATTERN):
            continue
        try:
            if RecoverableAutosave.read(path) is None:
                continue
            snapshot = UntitledAutosave.claim(path)
            if snapshot is None:
                continue
            try:
                candidate = RecoverableAutosave.read(path)
                if candidate is not None:
                    candidates.append(candidate)
            finally:
                snapshot.release()
        except OSError as exc:
            if on_error is None:
                raise
            on_error(f"Could not check untitled autosave {path.name}: {exc}")
    return sorted(candidates, key=lambda candidate: (-candidate.modified_ns, candidate.path.name))


@dataclass
class AutosaveBatch:
    """Results of a recovery choice, including leases awaiting adoption."""

    claims: deque[UntitledAutosave] = field(default_factory=deque)
    errors: list[str] = field(default_factory=list)

    def release(self) -> None:
        """Release all snapshots that have not transferred to a tab."""
        while self.claims:
            self.claims.popleft().release()


def act_on_autosaves(worker, candidates, *, discard: bool) -> AutosaveBatch:
    """Claim each offered file again and perform the chosen action off-thread."""
    from asymmetry.gui.tasks import check_task_cancelled

    batch = AutosaveBatch()
    try:
        for candidate in candidates:
            check_task_cancelled(worker)
            try:
                snapshot = candidate.claim()
                if snapshot is None:
                    continue
                if discard:
                    try:
                        snapshot.discard()
                    finally:
                        snapshot.release()
                else:
                    batch.claims.append(snapshot)
            except OSError as exc:
                batch.errors.append(f"Could not use untitled autosave {candidate.path.name}: {exc}")
        check_task_cancelled(worker)
    except BaseException:
        batch.release()
        raise
    return batch

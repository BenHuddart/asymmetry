"""Elect one desktop process and route local launches to its project window."""

from __future__ import annotations

import os
import sys
from collections.abc import Callable
from hashlib import blake2s
from pathlib import Path
from stat import S_ISDIR
from time import sleep

from PySide6.QtCore import QDeadlineTimer, QLockFile, QTimer, Signal, Slot
from PySide6.QtNetwork import QLocalServer, QLocalSocket

_ACKNOWLEDGEMENT = b"\x01"
_ACTIVATION_TIMEOUT_MS = 5000
_RETRY_MS = 50


class PrimaryInstance(QLocalServer):
    """Own the endpoint and its lock until the desktop process exits."""

    _activation_requested = Signal()

    def __init__(self, lock: QLockFile) -> None:
        super().__init__()
        if not lock.isLocked():
            raise ValueError("The Asymmetry activation endpoint requires its instance lock")
        self._lock = lock
        self._pending_activations = 0
        self.setSocketOptions(QLocalServer.SocketOption.UserAccessOption)
        self.newConnection.connect(self._accept_activation)
        self._activation_requested.connect(self._remember_activation)

    @Slot()
    def _remember_activation(self) -> None:
        self._pending_activations += 1

    def route_activation_to(self, activate: Callable[[], None]) -> None:
        """Deliver startup requests and route future requests to the visible shell."""
        self._activation_requested.disconnect(self._remember_activation)
        self._activation_requested.connect(activate)
        pending, self._pending_activations = self._pending_activations, 0
        for _ in range(pending):
            self._activation_requested.emit()

    @Slot()
    def _accept_activation(self) -> None:
        while (client := self.nextPendingConnection()) is not None:
            if client.state() != QLocalSocket.LocalSocketState.ConnectedState:
                client.deleteLater()
                continue
            client.disconnected.connect(client.deleteLater)
            # Connecting is the request. Acknowledgment distinguishes a live
            # event loop from a connection queued just as its owner exits.
            self._activation_requested.emit()
            client.write(_ACKNOWLEDGEMENT)
            QTimer.singleShot(_ACTIVATION_TIMEOUT_MS, client, client.abort)

    def release(self) -> None:
        """Stop accepting connections before another process can acquire the lock."""
        self.close()
        self._lock.unlock()


def _endpoint_name(directory: Path) -> str:
    digest = blake2s(os.fsencode(os.path.normcase(directory)), digest_size=12).hexdigest()
    if os.name != "posix":
        return f"asymmetry-{digest}"

    # macOS ignores Unix socket permission bits. Use a private parent in a
    # short path shared by desktop and command-line launches.
    user = os.geteuid()
    runtime = Path("/tmp") / f"asymmetry-{user}"
    runtime.mkdir(mode=0o700, exist_ok=True)
    info = runtime.lstat()
    if not S_ISDIR(info.st_mode) or info.st_uid != user or info.st_mode & 0o077:
        raise PermissionError("The Asymmetry activation socket needs a private runtime directory")
    return str(runtime / digest)


def _grant_foreground_activation(lock: QLockFile) -> None:
    """Transfer a Windows launcher's foreground permission when Windows grants it."""
    if sys.platform == "win32":
        from ctypes import WinDLL, wintypes

        pid, host, _ = lock.getLockInfo()
        if 0 < pid < 0xFFFFFFFF and host and host == os.environ.get("COMPUTERNAME"):
            allow_foreground = WinDLL("user32").AllowSetForegroundWindow
            allow_foreground.argtypes = (wintypes.DWORD,)
            allow_foreground.restype = wintypes.BOOL
            allow_foreground(pid)


def claim_primary(directory: Path) -> PrimaryInstance | None:
    """Start the primary listener or acknowledge activation by the present primary."""
    directory = directory.resolve()
    directory.mkdir(parents=True, exist_ok=True)
    name = _endpoint_name(directory)
    lock = QLockFile(str(directory / "gui-instance.lock"))
    lock.setStaleLockTime(0)
    socket = QLocalSocket()
    deadline = QDeadlineTimer(_ACTIVATION_TIMEOUT_MS)
    connected = QLocalSocket.LocalSocketState.ConnectedState

    while not deadline.hasExpired():
        if lock.tryLock(0):
            instance = PrimaryInstance(lock)
            # Only the lock owner may remove an endpoint left by a crash.
            QLocalServer.removeServer(name)
            if instance.listen(name):
                return instance
            error = instance.errorString()
            instance.release()
            raise OSError(f"Could not listen for Asymmetry launches: {error}")
        if lock.error() != QLockFile.LockError.LockFailedError:
            raise OSError(f"Could not lock the Asymmetry GUI instance: {lock.error().name}")

        _grant_foreground_activation(lock)
        socket.connectToServer(name)
        if socket.state() == connected or socket.waitForConnected(_RETRY_MS):
            if not socket.bytesAvailable():
                socket.waitForReadyRead(max(0, deadline.remainingTime()))
            if socket.bytesAvailable():
                if bytes(socket.read(1)) != _ACKNOWLEDGEMENT:
                    raise OSError("Invalid acknowledgment from the running Asymmetry instance")
                return None
        socket.abort()
        # The lock can precede listening or outlive a closing endpoint.
        sleep(_RETRY_MS / 1000)

    raise TimeoutError("The running Asymmetry instance did not respond to activation")

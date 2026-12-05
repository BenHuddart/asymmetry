"""Elect one desktop process and route local launches to its project window."""

from __future__ import annotations

import os
from collections.abc import Callable, Sequence
from hashlib import blake2s
from pathlib import Path
from stat import S_ISDIR
from struct import Struct
from time import sleep

from PySide6.QtCore import QDeadlineTimer, QLockFile, QTimer, Slot
from PySide6.QtNetwork import QLocalServer, QLocalSocket

from asymmetry.gui.utils import app_data

WAYLAND_ACTIVATION_TOKEN = "XDG_ACTIVATION_TOKEN"

_ACTIVATE_HEADER = Struct("!cH")
_PATHS_HEADER = Struct("!cHI")
_PATH_LENGTH = Struct("!I")
_ACTIVATE = b"A"
_ACTIVATE_PATHS = b"P"
_ACKNOWLEDGEMENT = b"\x01"
_MAX_TOKEN_BYTES = 4096
_MAX_PATHS_BYTES = 262_144
_MAX_PATH_COUNT = 256
_ACTIVATION_TIMEOUT_MS = 15000
_RETRY_MS = 50
_CONNECTED = QLocalSocket.LocalSocketState.ConnectedState


class UnsupportedInstanceProtocolError(OSError):
    """Raised when an older running Asymmetry instance rejects project-path forwarding."""


def _encode_activation_request(token: bytes, project_paths: Sequence[Path]) -> bytes:
    """Pack an activation token and optional project paths into one length-checked frame."""
    if len(token) > _MAX_TOKEN_BYTES or b"\x00" in token:
        token = b""
    if not project_paths:
        return _ACTIVATE_HEADER.pack(_ACTIVATE, len(token)) + token
    if len(project_paths) > _MAX_PATH_COUNT:
        raise ValueError(
            "Too many project files to forward to the running Asymmetry instance "
            f"(maximum {_MAX_PATH_COUNT})"
        )
    parts: list[bytes] = []
    paths_size = 0
    for path in project_paths:
        encoded = os.fsencode(path)
        if not encoded or b"\x00" in encoded:
            raise ValueError(f"Invalid project path for single-instance handoff: {path!r}")
        chunk = _PATH_LENGTH.pack(len(encoded)) + encoded
        paths_size += len(chunk)
        if paths_size > _MAX_PATHS_BYTES:
            raise ValueError("Project path list exceeds the single-instance handoff size limit")
        parts.append(chunk)
    paths_payload = b"".join(parts)
    return (
        _PATHS_HEADER.pack(_ACTIVATE_PATHS, len(token), len(paths_payload)) + token + paths_payload
    )


def _decode_paths_payload(payload: bytes) -> tuple[Path, ...] | None:
    """Unpack length-prefixed filesystem paths, returning ``None`` on malformed frames."""
    paths: list[Path] = []
    offset = 0
    total = len(payload)
    while offset < total:
        if len(paths) >= _MAX_PATH_COUNT or offset + _PATH_LENGTH.size > total:
            return None
        (length,) = _PATH_LENGTH.unpack_from(payload, offset)
        offset += _PATH_LENGTH.size
        if length == 0 or offset + length > total:
            return None
        encoded = payload[offset : offset + length]
        offset += length
        if b"\x00" in encoded:
            return None
        paths.append(Path(os.fsdecode(encoded)))
    return tuple(paths)


class PrimaryInstance(QLocalServer):
    """Own the endpoint and its lock until the desktop process exits."""

    def __init__(self, lock: QLockFile) -> None:
        super().__init__()
        if not lock.isLocked():
            raise ValueError("The Asymmetry activation endpoint requires its instance lock")
        self._lock = lock
        self._activate: Callable[[bytes, tuple[Path, ...]], None] | None = None
        self.setSocketOptions(QLocalServer.SocketOption.UserAccessOption)
        self.newConnection.connect(self._accept_connections)

    def route_activation_to(self, activate: Callable[[bytes, tuple[Path, ...]], None]) -> None:
        """Deliver queued requests once the project window is visible."""
        self._activate = activate
        for client in self.findChildren(QLocalSocket):
            self._deliver_activation(client)

    @Slot()
    def _accept_connections(self) -> None:
        while (client := self.nextPendingConnection()) is not None:
            client.disconnected.connect(client.deleteLater)
            if client.state() != _CONNECTED:
                client.deleteLater()
                continue
            client.setReadBufferSize(_PATHS_HEADER.size + _MAX_TOKEN_BYTES + _MAX_PATHS_BYTES + 1)
            client.readyRead.connect(self._deliver_ready_activation)
            QTimer.singleShot(_ACTIVATION_TIMEOUT_MS, client, client.abort)
            self._deliver_activation(client)

    @Slot()
    def _deliver_ready_activation(self) -> None:
        self._deliver_activation(self.sender())

    def _deliver_activation(self, client: QLocalSocket) -> None:
        activate = self._activate
        if activate is None or client.state() != _CONNECTED:
            return
        available = client.bytesAvailable()
        if available < 1:
            return
        command = bytes(client.peek(1))
        if command == _ACTIVATE:
            if available < _ACTIVATE_HEADER.size:
                return
            _, token_size = _ACTIVATE_HEADER.unpack(bytes(client.peek(_ACTIVATE_HEADER.size)))
            header_size, paths_size = _ACTIVATE_HEADER.size, 0
        elif command == _ACTIVATE_PATHS:
            if available < _PATHS_HEADER.size:
                return
            _, token_size, paths_size = _PATHS_HEADER.unpack(bytes(client.peek(_PATHS_HEADER.size)))
            header_size = _PATHS_HEADER.size
        else:
            client.abort()
            return
        if token_size > _MAX_TOKEN_BYTES or paths_size > _MAX_PATHS_BYTES:
            client.abort()
            return
        request_size = header_size + token_size + paths_size
        if available > request_size:
            client.abort()
            return
        if available < request_size:
            return
        payload = bytes(client.read(request_size))
        token = payload[header_size : header_size + token_size]
        paths_blob = payload[header_size + token_size :]
        if b"\x00" in token:
            client.abort()
            return
        project_paths = _decode_paths_payload(paths_blob) if paths_blob else ()
        if project_paths is None:
            client.abort()
            return

        client.readyRead.disconnect(self._deliver_ready_activation)
        activate(token, project_paths)
        # Keep the connection open while the launcher reads the acknowledgment.
        client.write(_ACKNOWLEDGEMENT)

    @Slot()
    def stop_accepting(self) -> None:
        """Close the endpoint and fail any requests that have yet to reach a window."""
        self.close()
        self._activate = None
        for client in self.findChildren(QLocalSocket):
            client.abort()

    def release(self) -> None:
        """Stop accepting connections before another process can acquire the lock."""
        self.stop_accepting()
        self._lock.unlock()


def _runtime_directory() -> Path:
    if os.name == "nt":
        # AppDataLocation can roam across hosts. Named pipes are host-local.
        runtime = app_data.app_data_dir(local=True) / "runtime"
        runtime.mkdir(parents=True, exist_ok=True)
        return runtime

    # macOS ignores Unix socket permission bits. Use a private parent in a
    # short path shared by desktop and command-line launches.
    user = os.geteuid()
    runtime = Path("/tmp") / f"asymmetry-{user}"
    runtime.mkdir(mode=0o700, exist_ok=True)
    info = runtime.lstat()
    if not S_ISDIR(info.st_mode) or info.st_uid != user or info.st_mode & 0o077:
        raise PermissionError("The Asymmetry activation socket needs a private runtime directory")
    return runtime


def _authorize_windows_pipe(socket: QLocalSocket, lock: QLockFile) -> bool:
    """Validate the named-pipe process and offer it the launcher's focus permission."""
    from ctypes import byref, windll, wintypes

    lock_info = lock.getLockInfo()
    if len(lock_info) == 4 and not lock_info[0]:
        return False
    pid, _, _ = lock_info[-3:]
    if not 0 < pid < 0xFFFFFFFF:
        return False

    server_pid = wintypes.ULONG()
    get_peer = windll.kernel32.GetNamedPipeServerProcessId
    get_peer.argtypes = (wintypes.HANDLE, wintypes.PULONG)
    get_peer.restype = wintypes.BOOL
    if not get_peer(socket.socketDescriptor(), byref(server_pid)) or server_pid.value != pid:
        return False

    allow_foreground = windll.user32.AllowSetForegroundWindow
    allow_foreground.argtypes = (wintypes.DWORD,)
    allow_foreground.restype = wintypes.BOOL
    allow_foreground(pid)
    return True


def _request_activation(
    socket: QLocalSocket,
    deadline: QDeadlineTimer,
    project_paths: Sequence[Path] = (),
) -> str:
    token = os.fsencode(os.environ.get(WAYLAND_ACTIVATION_TOKEN, ""))
    request = _encode_activation_request(token, project_paths)
    if socket.write(request) != len(request):
        return "retry"
    while socket.bytesToWrite():
        if not socket.waitForBytesWritten(max(0, deadline.remainingTime())):
            return "retry"
    if not socket.bytesAvailable():
        socket.waitForReadyRead(max(0, deadline.remainingTime()))
    if not socket.bytesAvailable():
        if project_paths and socket.state() != _CONNECTED:
            return "rejected"
        return "retry"
    if bytes(socket.read(1)) != _ACKNOWLEDGEMENT:
        raise OSError("Invalid acknowledgment from the running Asymmetry instance")
    return "acknowledged"


def claim_primary(directory: Path, project_paths: Sequence[Path] = ()) -> PrimaryInstance | None:
    """Start the primary listener or acknowledge activation by the present primary."""
    digest = blake2s(os.fsencode(os.path.normcase(directory.resolve())), digest_size=12).hexdigest()
    runtime = _runtime_directory()
    name = f"asymmetry-{digest}" if os.name == "nt" else str(runtime / digest)
    lock = QLockFile(str(runtime / f"{digest}.lock"))
    lock.setStaleLockTime(0)
    socket = QLocalSocket()
    deadline = QDeadlineTimer(_ACTIVATION_TIMEOUT_MS)
    rejected_handoffs = 0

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

        socket.connectToServer(name)
        if socket.state() == _CONNECTED or socket.waitForConnected(_RETRY_MS):
            if os.name == "nt" and not _authorize_windows_pipe(socket, lock):
                rejected_handoffs = 0
            else:
                outcome = _request_activation(socket, deadline, project_paths)
                if outcome == "acknowledged":
                    return None
                if outcome == "rejected":
                    rejected_handoffs += 1
                    if rejected_handoffs >= 2:
                        socket.abort()
                        raise UnsupportedInstanceProtocolError(
                            "The running Asymmetry instance is an older version that cannot open "
                            "project files from the command line. Close it and try again."
                        )
                else:
                    rejected_handoffs = 0
        else:
            rejected_handoffs = 0
        socket.abort()
        # The lock can precede listening or outlive a closing endpoint.
        sleep(_RETRY_MS / 1000)

    raise TimeoutError("The running Asymmetry instance did not respond to activation")

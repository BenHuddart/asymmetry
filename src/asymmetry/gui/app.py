"""Application entry point for the Asymmetry GUI.

Launch with::

    python -m asymmetry.gui.app [project.asymp ...]
    # or via the installed console script:
    asymmetry-gui [project.asymp ...]
"""

from __future__ import annotations

import multiprocessing as mp
import os
import stat
import sys
from collections.abc import Iterator, Sequence
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass
from importlib import import_module
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from asymmetry.gui.single_instance import PrimaryInstance

_SMOKE_QT_PREVIOUS_HANDLER = None
_SMOKE_QT_MESSAGE_HANDLER = None

#: Loaded in this order, after h5py, once the first project has painted.
NUMERICAL_MODULES = (
    "scipy.special",
    "iminuit",
    "scipy.sparse",
    "scipy.optimize",
    "scipy.fft",
)

# Qt options that consume the following argv token as their value when written
# without an inline ``=value``. Unknown flag-like tokens stay in ``qt_argv`` so
# Qt plugins and platform launchers (such as macOS ``-psn_...``) still see them.
_QT_VALUE_OPTIONS = frozenset(
    {
        "-bg",
        "-background",
        "--background",
        "-btn",
        "-button",
        "--button",
        "-display",
        "--display",
        "-fg",
        "-foreground",
        "--foreground",
        "-fn",
        "-font",
        "--font",
        "-geometry",
        "--geometry",
        "-im",
        "--im",
        "-inputstyle",
        "--inputstyle",
        "-name",
        "--name",
        "-ncols",
        "--ncols",
        "-platform",
        "--platform",
        "-platformpluginpath",
        "--platformpluginpath",
        "-platformtheme",
        "--platformtheme",
        "-plugin",
        "--plugin",
        "-qmljsdebugger",
        "--qmljsdebugger",
        "-qwindowgeometry",
        "--qwindowgeometry",
        "-qwindowicon",
        "--qwindowicon",
        "-qwindowtitle",
        "--qwindowtitle",
        "-session",
        "--session",
        "-style",
        "--style",
        "-stylesheet",
        "--stylesheet",
        "-title",
        "--title",
        "-visual",
        "--visual",
    }
)

_USAGE = (
    "Usage: asymmetry-gui [Qt options] [--] [PROJECT ...]\n"
    "\n"
    "Launch the Asymmetry desktop application and optionally open one or more\n"
    "saved .asymp project files."
)


@dataclass(frozen=True)
class _GuiCliArgs:
    qt_argv: list[str]
    raw_project_paths: tuple[str, ...]
    smoke_test: bool
    root_smoke_test: bool
    show_help: bool


def _write_cli_message(stream, message: str) -> None:
    """Write a CLI message when a console stream is attached."""
    if stream is not None:
        print(message, file=stream)


def _parse_cli_args(argv: Sequence[str]) -> _GuiCliArgs:
    """Split launcher flags, Qt options, and positional project paths."""
    program = argv[0] if argv else "asymmetry-gui"
    qt_argv = [program]
    raw_project_paths: list[str] = []
    smoke_test = False
    root_smoke_test = False
    show_help = False
    end_of_options = False

    index = 1
    while index < len(argv):
        arg = argv[index]
        if end_of_options:
            raw_project_paths.append(arg)
            index += 1
            continue
        if arg == "--":
            end_of_options = True
            index += 1
            continue
        if arg in ("-h", "--help"):
            show_help = True
            index += 1
            continue
        if arg == "--smoke-test":
            smoke_test = True
            index += 1
            continue
        if arg == "--smoke-test-root":
            root_smoke_test = True
            index += 1
            continue
        if arg in _QT_VALUE_OPTIONS:
            qt_argv.append(arg)
            if index + 1 < len(argv):
                qt_argv.append(argv[index + 1])
                index += 2
            else:
                index += 1
            continue
        if len(arg) > 1 and arg.startswith("-"):
            qt_argv.append(arg)
            index += 1
            continue
        raw_project_paths.append(arg)
        index += 1

    return _GuiCliArgs(
        qt_argv=qt_argv,
        raw_project_paths=tuple(raw_project_paths),
        smoke_test=smoke_test,
        root_smoke_test=root_smoke_test,
        show_help=show_help,
    )


def _validate_project_paths(raw_paths: Sequence[str]) -> tuple[Path, ...]:
    """Validate CLI project paths using OS traversal while preserving the final filename."""
    validated_paths: list[Path] = []
    seen: set[str] = set()
    cwd = os.getcwd()
    for raw in raw_paths:
        if not raw or "\x00" in raw:
            raise ValueError(f"asymmetry-gui: invalid project path: {raw!r}")
        joined = Path(os.path.join(cwd, raw))
        try:
            info = joined.stat()
        except FileNotFoundError as exc:
            raise ValueError(f"asymmetry-gui: project file not found: {raw}") from exc
        except PermissionError as exc:
            raise ValueError(
                f"asymmetry-gui: cannot read project file (permission denied): {raw}"
            ) from exc
        except OSError as exc:
            detail = exc.strerror or str(exc)
            raise ValueError(
                f"asymmetry-gui: cannot access project file '{raw}': {detail}"
            ) from exc

        if stat.S_ISDIR(info.st_mode):
            raise ValueError(f"asymmetry-gui: cannot open directory as project file: {raw}")
        if not stat.S_ISREG(info.st_mode):
            raise ValueError(f"asymmetry-gui: project path is not a regular file: {raw}")

        try:
            with joined.open("rb"):
                pass
            normalized = joined.parent.resolve() / joined.name
        except PermissionError as exc:
            raise ValueError(
                f"asymmetry-gui: cannot read project file (permission denied): {raw}"
            ) from exc
        except (OSError, RuntimeError) as exc:
            detail = exc.strerror if isinstance(exc, OSError) and exc.strerror else str(exc)
            raise ValueError(f"asymmetry-gui: cannot read project file '{raw}': {detail}") from exc

        key = os.path.normcase(str(normalized))
        if key not in seen:
            seen.add(key)
            validated_paths.append(normalized)

    return tuple(validated_paths)


def _install_smoke_qt_message_filter() -> None:
    global _SMOKE_QT_PREVIOUS_HANDLER, _SMOKE_QT_MESSAGE_HANDLER

    if _SMOKE_QT_MESSAGE_HANDLER is not None:
        return

    from PySide6.QtCore import qInstallMessageHandler

    def _handler(msg_type, context, message):
        text = str(message)
        if "Populating font family aliases took" in text and '"Sans Serif"' in text:
            return
        if "This plugin does not support propagateSizeHints()" in text:
            return
        if _SMOKE_QT_PREVIOUS_HANDLER is not None:
            _SMOKE_QT_PREVIOUS_HANDLER(msg_type, context, message)

    _SMOKE_QT_MESSAGE_HANDLER = _handler
    _SMOKE_QT_PREVIOUS_HANDLER = qInstallMessageHandler(_handler)


def _resource_file_path(filename: str) -> str:
    """Return a direct filesystem path for an installed package resource."""
    package_root = __file__.replace("\\", "/").rsplit("/", 2)[0]
    return f"{package_root}/resources/{filename}"


def _load_bench_stylesheet() -> str:
    """Return the BENCH stylesheet with shared style values substituted in.

    ``bench.qss`` is a template whose colours are ``@TOKEN@`` placeholders;
    :func:`~asymmetry.gui.styles.stylesheet.render_bench_stylesheet` loads it
    (on-disk first, then ``importlib.resources`` for frozen builds) and fills the
    tokens. The resources fallback matters in a frozen (PyInstaller) build, where
    ``app.py`` is the entry script and its ``__file__`` is relocated to the
    archive root rather than the ``asymmetry/gui/`` package tree.
    """
    from asymmetry.gui.styles.stylesheet import render_bench_stylesheet

    return render_bench_stylesheet()


def _load_startup_pixmap(filename: str):
    """Load a startup image without importing resource helpers."""
    from PySide6.QtGui import QPixmap

    pixmap = QPixmap(_resource_file_path(filename))
    if not pixmap.isNull():
        return pixmap
    return None


def _load_resource_pixmap(filename: str):
    """Load a packaged resource image into a ``QPixmap``.

    This helper intentionally imports only QtGui and importlib.resources so it
    can be used before the heavier main-window module is imported.
    """
    from PySide6.QtGui import QPixmap

    pixmap = _load_startup_pixmap(filename)
    if pixmap is not None:
        return pixmap

    try:
        from importlib.resources import files

        image = files("asymmetry.resources").joinpath(filename)
        if image.is_file():
            pixmap = QPixmap()
            if pixmap.loadFromData(image.read_bytes(), "PNG") and not pixmap.isNull():
                return pixmap
    except (ImportError, ModuleNotFoundError, TypeError, AttributeError, OSError):
        pass

    return None


def _load_app_icon():
    """Load every pre-rendered size, shared with the native installer icons."""
    from PySide6.QtGui import QIcon

    from asymmetry.resources import ICON_SIZES

    platform = "macos" if sys.platform == "darwin" else "windows"
    icon = QIcon()
    for size in ICON_SIZES:
        filename = f"icon_{platform}_{size}.png"
        pixmap = _load_resource_pixmap(filename)
        if pixmap is None:
            raise ValueError(f"packaged application icon cannot be decoded: {filename}")
        icon.addPixmap(pixmap)
    return icon


def _create_splash_screen(app, logo=None):
    """Create and show the startup splash screen.

    Keep this dependency-light: it runs before importing ``MainWindow`` and the
    rest of the plotting/fitting stack.
    """
    from PySide6.QtCore import QEvent, Qt
    from PySide6.QtGui import QColor, QPainter, QPixmap
    from PySide6.QtWidgets import QWidget

    from asymmetry.gui.styles import tokens
    from asymmetry.gui.utils.call_soon import call_soon

    class SplashWindow(QWidget):
        def __init__(self, pixmap):
            super().__init__(None, Qt.WindowType.SplashScreen | Qt.WindowType.FramelessWindowHint)
            self.pixmap = pixmap
            self._after_paint = None
            self.resize(pixmap.deviceIndependentSize().toSize())

        def paintEvent(self, _event):  # noqa: N802 — Qt override
            with QPainter(self) as painter:
                painter.drawPixmap(0, 0, self.pixmap)

        def mousePressEvent(self, _event):  # noqa: N802 — Qt override
            self.hide()

        def finish_when_painted(self, window, after_paint=None):
            self._after_paint = after_paint
            window.installEventFilter(self)

        def eventFilter(self, window, event):  # noqa: N802 — Qt override
            if event.type() in (QEvent.Type.Paint, QEvent.Type.Close):
                window.removeEventFilter(self)
                after_paint, self._after_paint = self._after_paint, None
                call_soon(self, self.close)
                if event.type() == QEvent.Type.Paint and after_paint is not None:

                    def continue_startup():
                        if window.isVisible():
                            after_paint()

                    call_soon(window, continue_startup)
            return False

    # The splash uses logical pixels and paints at the display pixel ratio.
    width, height = 420, 300
    dpr = max(2.0, app.devicePixelRatio())
    canvas = QPixmap(round(width * dpr), round(height * dpr))
    canvas.setDevicePixelRatio(dpr)
    canvas.fill(QColor(tokens.BG))

    painter = QPainter(canvas)
    painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
    painter.setPen(QColor(tokens.BORDER))
    painter.drawRect(0, 0, width - 1, height - 1)

    if logo is not None:
        scaled_logo = logo.scaled(
            round(156 * dpr),
            round(156 * dpr),
            Qt.AspectRatioMode.KeepAspectRatio,
            Qt.TransformationMode.SmoothTransformation,
        )
        scaled_logo.setDevicePixelRatio(dpr)
        x = round((width - scaled_logo.deviceIndependentSize().width()) / 2)
        painter.drawPixmap(x, 32, scaled_logo)

    font = painter.font()
    font.setPointSize(24)
    font.setBold(True)
    painter.setFont(font)
    painter.setPen(QColor(tokens.TEXT))
    painter.drawText(0, 205, width, 34, Qt.AlignmentFlag.AlignHCenter, "Asymmetry")

    font.setPointSize(10)
    font.setBold(False)
    painter.setFont(font)
    painter.setPen(QColor(tokens.TEXT_MUTED))
    painter.drawText(
        0,
        246,
        width,
        24,
        Qt.AlignmentFlag.AlignHCenter,
        "Loading analysis tools...",
    )
    painter.end()

    # A plain widget publishes its first frame on Cocoa without waiting for
    # the native window to be mapped inside Qt's splash Show handler.
    splash = SplashWindow(canvas)
    screen = app.primaryScreen()
    if screen is not None:
        splash.move(screen.geometry().center() - splash.rect().center())
    splash.show()
    app.processEvents()
    return splash


def _prepare_startup(worker):
    """Load definitions and prepare plot fonts before building the project window."""
    from asymmetry.gui.styles.fonts import configure_plot_fonts
    from asymmetry.gui.tasks import check_task_cancelled

    configure_plot_fonts()
    check_task_cancelled(worker)
    from asymmetry.gui.shell import ProjectShell

    check_task_cancelled(worker)
    return ProjectShell, _load_bench_stylesheet()


@contextmanager
def _smoke_settings() -> Iterator[None]:
    """Let a smoke test save its window and preferences without touching the user's."""
    from asymmetry.gui.utils.app_data import redirect_settings

    # Windows can still hold the settings file open when the test ends.
    with TemporaryDirectory(prefix="asymmetry-smoke-", ignore_cleanup_errors=True) as directory:
        redirect_settings(Path(directory))
        yield


def _start_project_window(
    app,
    splash,
    *,
    smoke_test: bool,
    instance: PrimaryInstance | None = None,
    project_paths: Sequence[Path] = (),
) -> int:
    """Keep the event loop running while startup dependencies load."""
    from PySide6.QtCore import Qt

    from asymmetry.gui.crash_log import session_log
    from asymmetry.gui.tasks import TaskCancelledError, TaskRunner, check_task_cancelled
    from asymmetry.gui.utils.call_soon import call_soon

    startup = TaskRunner(app)
    shell = None
    failure = None

    def fail(error: BaseException) -> None:
        nonlocal failure
        failure = error
        app.exit(1)

    def prepare(worker):
        try:
            return _prepare_startup(worker)
        except TaskCancelledError:
            raise
        except BaseException as error:
            return error

    def prepare_numerics(worker):
        # Opening and fitting a run need h5py and the first modules listed.
        check_task_cancelled(worker)
        try:
            import h5py  # noqa: F401
        except ImportError:
            pass  # An optional extra: opening a file that needs it reports this.
        for name in NUMERICAL_MODULES:
            check_task_cancelled(worker)
            import_module(name)

    def show_project(prepared) -> None:
        nonlocal shell
        if isinstance(prepared, BaseException):
            fail(prepared)
            return
        # Exceptions crossing a Qt slot boundary do not unwind app.exec().
        try:
            # Plugins register before the first model picker is constructed.
            try:
                from asymmetry.core.plugins import load_user_functions

                load_user_functions()
            except Exception:
                pass
            shell_type, stylesheet = prepared
            shell = shell_type()
            shell.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)
            shell.add_project()
            # Applying the stylesheet after building the first page avoids
            # polishing each subtree as it is attached to the window.
            app.setStyleSheet(stylesheet)
            shell.restore_window()
            open_projects = not smoke_test and (bool(project_paths) or instance is not None)
            if open_projects:
                shell.defer_project_opens(project_paths)

            def after_paint() -> None:
                # Trend result labels can request roots synchronously on the GUI thread.
                startup.start(prepare_numerics, on_error=session_log.warning)
                if open_projects:
                    shell.start_project_opens()
                shell.recover_untitled_autosaves()

            splash.finish_when_painted(shell, None if smoke_test else after_paint)
            shell.show()
            if instance is not None:
                shell.destroyed.connect(instance.stop_accepting)
                instance.route_activation_to(shell.activate_existing)
            if smoke_test:
                call_soon(shell, shell.close)
        except BaseException as error:
            fail(error)

    call_soon(app, lambda: startup.start(prepare, on_finished=show_project))
    try:
        exit_code = app.exec()
    finally:
        startup.shutdown()
    if failure is not None:
        raise failure
    return exit_code


def main() -> None:
    """Launch the Asymmetry PySide6 desktop application."""
    mp.freeze_support()

    args_after_prog = sys.argv[1:]
    sep_index = args_after_prog.index("--") if "--" in args_after_prog else len(args_after_prog)
    if "--scientific-acceptance" in args_after_prog[:sep_index]:
        from asymmetry.gui.scientific_acceptance import main as acceptance_main

        sys.exit(
            acceptance_main([arg for arg in args_after_prog if arg != "--scientific-acceptance"])
        )

    parsed = _parse_cli_args(sys.argv)
    if parsed.show_help:
        _write_cli_message(sys.stdout, _USAGE)
        sys.exit(0)

    try:
        project_paths = _validate_project_paths(parsed.raw_project_paths)
    except ValueError as exc:
        _write_cli_message(sys.stderr, str(exc))
        sys.exit(1)

    smoke_test = parsed.smoke_test
    root_smoke_test = parsed.root_smoke_test
    if smoke_test:
        # Force a headless backend so this check can run on CI runners.
        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    if root_smoke_test:
        import awkward  # noqa: F401
        import awkward_cpp  # noqa: F401
        import uproot  # noqa: F401

        from asymmetry.core.io.root import RootLoader

        RootLoader

        # Verify the bundled HDF4 runtime loads in the frozen app (pyhdf + its
        # HDF4 C library DLLs/dylibs). Raises ImportError if the runtime is not
        # bundled/findable, failing the packaging smoke test.
        from asymmetry.core.io.hdf4 import _require_pyhdf

        _require_pyhdf()

    from PySide6.QtWidgets import QApplication

    from asymmetry.gui.utils.pyside_features import skip_known_source_scans

    # Every module imported after this point would otherwise have its source read.
    skip_known_source_scans()

    from asymmetry.gui.crash_log import CrashLog
    from asymmetry.gui.single_instance import UnsupportedInstanceProtocolError, claim_primary
    from asymmetry.gui.utils.app_data import app_data_dir
    from asymmetry.gui.utils.memory import GuiThreadCollector

    if smoke_test:
        _install_smoke_qt_message_filter()

    app = QApplication(parsed.qt_argv)
    GuiThreadCollector(app)
    app.setApplicationName("Asymmetry")
    app.setOrganizationName("Asymmetry")
    if smoke_test:
        instance = None
    else:
        try:
            instance = claim_primary(app_data_dir(), project_paths=project_paths)
        except (ValueError, UnsupportedInstanceProtocolError) as exc:
            _write_cli_message(sys.stderr, f"asymmetry-gui: {exc}")
            sys.exit(1)
    if instance is None and not smoke_test:
        sys.exit(0)
    if instance is not None:
        app.aboutToQuit.connect(instance.stop_accepting)

    if getattr(sys, "frozen", False):
        # PyInstaller's Matplotlib hook assigns an empty directory at every start,
        # which would rebuild the font list on each launch.
        os.environ["MPLCONFIGDIR"] = str(app_data_dir(local=True) / "matplotlib")

    try:
        CrashLog(app)

        # Guard the QScreen wrappers' lifetime: PySide's .screen() bindings can
        # let the Python GC delete the live C++ QScreen (the FB↔FFT crash). Pins
        # every screen wrapper, arms a destruction tripwire, and re-anchors
        # windows on real display removal (docs/GUI_GUIDELINES.md).
        from asymmetry.gui.screen_guard import install_screen_change_guard

        install_screen_change_guard(app)

        splash = _create_splash_screen(app, _load_resource_pixmap("logo.png"))

        from asymmetry.gui.styles.palette import apply_bench_style

        apply_bench_style(app)
        app.setWindowIcon(_load_app_icon())

        from asymmetry.gui.styles.fonts import register_bundled_fonts

        register_bundled_fonts()
        with _smoke_settings() if smoke_test else nullcontext():
            exit_code = _start_project_window(
                app,
                splash,
                smoke_test=smoke_test,
                instance=instance,
                project_paths=project_paths,
            )
    finally:
        if instance is not None:
            instance.release()
    sys.exit(exit_code)


if __name__ == "__main__":
    mp.freeze_support()
    main()

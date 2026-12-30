"""Headless smoke tests for GUI shell modules."""

from __future__ import annotations

import os
import subprocess
import sys
from types import SimpleNamespace

import numpy as np
import pytest

pytestmark = [pytest.mark.gui]

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

pytest.importorskip("PySide6")
from PySide6.QtCore import QEvent, Qt, QTimer, Signal
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QFileDialog, QMessageBox, QSplashScreen, QWidget

import asymmetry.gui.app as app_module
import asymmetry.gui.mainwindow as mw_module
from asymmetry.core.data.dataset import MuonDataset
from asymmetry.gui.panels.data_browser import DataBrowserPanel
from asymmetry.gui.shell import ProjectShell


class _DummySignal:
    def __init__(self) -> None:
        self._callbacks = []

    def connect(self, callback):
        self._callbacks.append(callback)

    def emit(self, *args, **kwargs):
        for callback in self._callbacks:
            callback(*args, **kwargs)


class _StubDataBrowser(QWidget):
    def __init__(self):
        super().__init__()
        # MainWindow connects every browser signal without asking whether it exists.
        for name, member in vars(DataBrowserPanel).items():
            if isinstance(member, Signal):
                setattr(self, name, _DummySignal())
        self._datasets = {}

    def set_grouping_profile_provider(self, _provider):
        return

    def set_period_entry_builder(self, _builder):
        return

    def add_dataset(self, dataset):
        self._datasets[dataset.run_number] = dataset

    def get_all_datasets(self):
        return list(self._datasets.values())

    def get_dataset(self, run_number):
        return self._datasets.get(run_number)

    def get_selected_datasets(self):
        return list(self._datasets.values())

    def get_group_id_for_run(self, run_number):
        if run_number in self._datasets:
            return "g1"
        return None

    def get_group_member_run_numbers(self, group_id):
        if group_id == "g1":
            return [42, 43]
        return []

    def get_group_name(self, group_id):
        if group_id == "g1":
            return "Group 1"
        return None


class _StubFitPanel(QWidget):
    def __init__(self):
        super().__init__()
        self._domain = "time"
        self.fit_completed = _DummySignal()
        self.members_changed = _DummySignal()
        self.global_fit_started = _DummySignal()
        self.global_fit_completed = _DummySignal()
        self.apply_wizard_phases_requested = _DummySignal()
        self.series_group_requested = _DummySignal()
        self.field_direction_answered = _DummySignal()
        self.grouped_fit_completed = _DummySignal()
        self.grouped_time_domain_mode_changed = _DummySignal()
        self.trends_requested = _DummySignal()
        # The tab asks and the window answers. This stub edits no series, so it is a
        # draft over the selection and the window's series wiring is inert.
        self.series_open_requested = _DummySignal()
        self.series_new_from_selection_requested = _DummySignal()
        self.series_new_from_group_requested = _DummySignal()
        self.series_rename_requested = _DummySignal()
        self.series_delete_requested = _DummySignal()
        self.batch_fit_range_changed = _DummySignal()
        # Saved-fit request signals are inert on this stub.
        self.saved_fit_open_requested = _DummySignal()
        self.saved_fit_rename_requested = _DummySignal()
        self.saved_fit_delete_requested = _DummySignal()
        self.saved_fit_compare_requested = _DummySignal()
        self.saved_fit_statistic_changed = _DummySignal()
        self.single_dataset_bound = _DummySignal()
        self.set_trends_available = lambda _available: None
        self.last_dataset = None
        self.last_datasets = None
        self.last_global_results = None
        self.last_fit_range = None
        self._grouped_mode = False

    def set_series_catalogue_provider(self, _provider):
        return

    def set_saved_fit_catalogue_provider(self, _provider):
        return

    def refresh_saved_fits(self):
        return

    def set_fit_range_display(self, x_min, x_max):
        self.last_fit_range = (x_min, x_max)

    def open_series_id(self):
        return None

    def saved_open_series_id(self):
        return None

    def batch_tab_visible(self):
        return False

    def batch_fit_range(self):
        return (None, None)

    def set_batch_fit_range(self, _x_min, _x_max):
        return

    def clear_bound_group(self):
        return

    def set_datasets(self, datasets, unavailable=None):
        self.last_datasets = datasets
        return

    def domain(self):
        return self._domain

    def set_domain(self, domain):
        self._domain = domain

    def set_dataset(self, dataset):
        self.last_dataset = dataset
        return

    def update_single_dataset(self, dataset):
        self.set_dataset(dataset)

    def is_grouped_time_domain_mode(self):
        return bool(self._grouped_mode)

    def register_global_fit_results(self, results_by_run, _member_fields_gauss, **_recipe):
        self.last_global_results = results_by_run


class _StubPlotPanel(QWidget):
    def __init__(self):
        super().__init__()
        self.connect_points_changed = _DummySignal()
        self._connect_points = False

        self._fit_curve = None
        self._fit_curves = {}
        self._current_dataset = None
        self._vector_subplot_datasets = {}
        self.bunch_factor_changed = _DummySignal()
        self.view_limits_edited = _DummySignal()
        self._axis_limits = {"axes": {}}
        self.fit_range_changed = _DummySignal()
        # D8: a drag on the range guides while they show the Batch tab's own
        # window reports it here rather than moving the project range.
        self.fit_range_guide_changed = _DummySignal()
        self.time_view_changed = _DummySignal()
        self.frame_changed = _DummySignal()
        self.frame_bar = SimpleNamespace(
            field_edited=_DummySignal(), auto_detect_requested=_DummySignal()
        )
        self.factor = 1
        self.last_plotted_dataset = None
        self.last_grouped_datasets = None
        self.active_label_group = None
        self._fit_range = (None, None)
        self._time_view_mode = "fb_asymmetry"
        self._time_view_modes = ["fb_asymmetry"]

    def set_decimation_enabled(self, enabled, *, redraw=True):
        self.decimation = bool(enabled)

    def connect_points_enabled(self):
        return self._connect_points

    def set_connect_points_enabled(self, enabled):
        self._connect_points = bool(enabled)
        self.connect_points_changed.emit(self._connect_points)

    def set_fit_range_guide(self, _x_min, _x_max):
        return

    def frame_rotating(self):
        return False

    def set_fit_labels(self, _labels):
        return

    def set_active_label_group(self, group_id):
        self.active_label_group = group_id

    def plot_dataset(self, dataset):
        self.last_plotted_dataset = dataset
        return

    def plot_datasets(self, datasets):
        self.last_plotted_dataset = datasets[-1] if datasets else None
        return

    def plot_grouped_time_domain_subplots(self, datasets):
        self.last_grouped_datasets = list(datasets)
        return

    def set_projections(self, projections, selected=None, *, memory_key=None):
        assert not projections

    def get_current_polarization_axis(self):
        return None

    def current_time_view_mode(self):
        return self._time_view_mode

    def set_time_view_modes(self, modes, current_mode=None):
        self._time_view_modes = list(modes)
        if current_mode is not None:
            self._time_view_mode = current_mode
        elif self._time_view_mode not in self._time_view_modes:
            self._time_view_mode = self._time_view_modes[0]

    def set_current_time_view_mode(self, mode, *, emit_signal=False):
        self._time_view_mode = mode
        if emit_signal:
            self.time_view_changed.emit(mode)

    def plot_fit(self, *_args, **_kwargs):
        return

    def set_global_fits(self, _curves, *, fit_id="single"):
        return

    def set_shown_fits(self, _run_number, _fit_ids):
        return

    def set_active_fit_id(self, _fit_id):
        return

    def has_fits_for_series(self, _fit_id):
        return False

    def clear_fits_for_series(self, _fit_id):
        return 0

    def get_bunch_factor(self):
        return self.factor

    def set_bunch_factor(self, value, *, emit_signal=True):
        self.factor = value
        if emit_signal:
            self.bunch_factor_changed.emit(value)

    def axis_limit_state(self, *, fb_only=False):
        return self._axis_limits

    def restore_axis_limits(self, state, *, fb_only=False):
        self._axis_limits = state

    def get_analysis_dataset(self, dataset):
        if dataset is None or self.factor <= 1:
            return dataset
        return MuonDataset(
            time=dataset.time[:: self.factor],
            asymmetry=dataset.asymmetry[:: self.factor],
            error=dataset.error[:: self.factor],
            metadata=dataset.metadata.copy(),
            run=dataset.run,
        )

    def get_fit_dataset(self, dataset, fit_range=None):
        return dataset

    def get_fit_range(self):
        return self._fit_range

    def set_fit_range(self, x_min, x_max):
        self._fit_range = (x_min, x_max)

    def clear(self, *, message=None):
        self.last_plotted_dataset = None
        self.last_clear_message = message
        return

    def reset_view_limits(self):
        return

    def set_grouping_hint(self, text: str | None) -> None:
        self.grouping_hint = text


class _StubLogPanel(QWidget):
    entry_count_changed = Signal(int)

    def __init__(self):
        super().__init__()
        self.messages = []

    def log(self, message: str, *, tag: str = "") -> None:
        self.messages.append(message)


class _StubFourier(QWidget):
    def restore_group_phase_state(self, *_args, **_kwargs):
        return

    def clear_group_phase_state(self):
        return

    def set_group_definitions(self, *_args, **_kwargs):
        return

    def set_fft_status(self, message: str, *, success: bool = False) -> None:
        return

    def set_phase_fit_summary(self, metadata: dict) -> None:
        return

    def set_background_hint(self, text: str | None) -> None:
        return


class _StubFitParams(QWidget):
    def __init__(self):
        super().__init__()
        self.series_open_requested = _DummySignal()
        self.series_duplicate_requested = _DummySignal()
        self.shared_parameter_trend_requested = _DummySignal()

    def set_shared_parameter_trend_available(self, _available):
        pass

    def set_fit_results(self, *_args, **_kwargs):
        return


class _StubMultiGroupFitWindow(QWidget):
    def __init__(self, *_args, **_kwargs):
        super().__init__()
        self.grouped_fit_completed = _DummySignal()
        self.grouped_preview_requested = _DummySignal()
        self.count_fit_completed = _DummySignal()
        self.count_grouping_promoted = _DummySignal()
        self.trends_requested = _DummySignal()
        self.set_trends_available = lambda _available: None
        self.last_dataset = None
        self.last_block_state = None
        self.last_fit_range = None
        self._title = "Multi-Group Fit"

    def set_dataset(self, dataset):
        self.last_dataset = dataset
        if dataset is None:
            self._title = "Multi-Group Fit"
            return
        self._title = f"Multi-Group Fit — {getattr(dataset, 'run_label', dataset.run_number)}"

    def set_fit_blocked(self, blocked, reason=""):
        self.last_block_state = (blocked, reason)

    def set_fit_range_display(self, x_min, x_max):
        self.last_fit_range = (x_min, x_max)

    def dock_title(self):
        return self._title

    def grouped_fit_formula_string(self):
        return "A(t)"


def test_mainwindow_smoke_paths(
    monkeypatch: pytest.MonkeyPatch, qapp: QApplication, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(mw_module, "DataBrowserPanel", _StubDataBrowser)
    monkeypatch.setattr(mw_module, "FitPanel", _StubFitPanel)
    monkeypatch.setattr(mw_module, "PlotPanel", _StubPlotPanel)
    monkeypatch.setattr(mw_module, "LogPanel", _StubLogPanel)
    monkeypatch.setattr(mw_module, "FourierPanel", _StubFourier)
    monkeypatch.setattr(mw_module, "FitParametersPanel", _StubFitParams)
    monkeypatch.setattr(mw_module, "MultiGroupFitWindow", _StubMultiGroupFitWindow)

    window = mw_module.MainWindow()

    # Exercise simple actions and status/log flows.
    window._on_fit()
    window._on_fourier()
    window._on_fit_parameters()
    # Time-domain fits display the range owned by the time plot in µs.
    window._plot_panel.set_fit_range(0.1, 0.9)
    window._plot_workspace.set_active_domain("time")
    assert window._fit_panel.last_fit_range == (0.1, 0.9)
    assert window._multi_group_fit_window.last_fit_range == (0.1, 0.9)

    ds = MuonDataset(
        time=np.array([0.0, 1.0]),
        asymmetry=np.array([0.2, 0.1]),
        error=np.array([0.01, 0.01]),
        metadata={"run_number": 42, "field_comment_candidate": 150.0, "field_header": 0.0},
    )
    window._data_browser.add_dataset(ds)
    window._on_group_selected("g1")
    assert window._plot_panel.active_label_group == "g1"
    window._on_dataset_selected(42)
    assert window._fit_panel.last_dataset is ds
    assert window._plot_panel.active_label_group is None

    choice = window._maybe_apply_comment_field(ds, "dummy.nxs", apply_to_all=True)
    assert choice == "yes_to_all"
    assert ds.metadata["field"] == pytest.approx(150.0)

    window._plot_panel.factor = 2
    window._plot_panel.bunch_factor_changed.emit(2)
    assert window._fit_panel.last_dataset is not ds
    np.testing.assert_array_equal(window._fit_panel.last_dataset.time, ds.time[::2])
    assert all(d.n_points == 1 for d in window._fit_panel.last_datasets)

    monkeypatch.setattr(window, "_grouped_time_domain_available", lambda dataset=None: True)
    monkeypatch.setattr(
        window,
        "_grouped_time_domain_display_datasets",
        lambda dataset=None, **_kwargs: [
            MuonDataset(
                time=np.array([0.0, 1.0]),
                asymmetry=np.array([1.0, 0.9]),
                error=np.array([0.0, 0.0]),
                metadata={"run_number": -4201},
            )
        ],
    )
    window._sync_available_views()
    window._plot_workspace.set_active_view("groups")
    assert window._plot_panel.last_grouped_datasets is not None
    window._on_fit()
    assert isinstance(window._multi_group_fit_window, _StubMultiGroupFitWindow)
    assert window._fit_stack.currentWidget() is window._multi_group_fit_window
    assert not window._dock_fit.isHidden()

    results_dict = {
        42: (
            SimpleNamespace(success=True, reduced_chi_squared=1.2),
            (np.array([0.0, 1.0]), np.array([0.1, 0.1])),
        )
    }
    window._on_global_fit_completed(results_dict, SimpleNamespace())
    assert "Batch fit completed" in window.statusBar().currentMessage()
    assert "Traceback (most recent call last):" not in capsys.readouterr().err


@pytest.mark.styled
@pytest.mark.parametrize("platform", ["win32", "darwin"])
def test_app_icon_uses_packaged_small_renditions(monkeypatch, qapp, platform):
    from PySide6.QtCore import QSize

    from asymmetry.resources import ICON_SIZES

    monkeypatch.setattr(app_module.sys, "platform", platform)
    icon = app_module._load_app_icon()
    assert {size.width() for size in icon.availableSizes()} == set(ICON_SIZES)
    name = "macos" if platform == "darwin" else "windows"
    expected = app_module._load_resource_pixmap(f"icon_{name}_16.png").toImage()
    actual = icon.pixmap(QSize(16, 16)).toImage()
    for y in range(16):
        for x in range(16):
            assert actual.pixelColor(x, y) == expected.pixelColor(x, y)


def test_missing_icon_rendition_names_the_broken_resource(monkeypatch, qapp):
    monkeypatch.setattr(app_module, "_load_resource_pixmap", lambda filename: None)
    with pytest.raises(ValueError, match="packaged application icon cannot be decoded"):
        app_module._load_app_icon()


@pytest.mark.styled
def test_startup_artwork_is_sharp_at_double_density(qapp):
    splash = app_module._create_splash_screen(qapp, app_module._load_resource_pixmap("logo.png"))
    assert not isinstance(splash, QSplashScreen)
    assert splash.isVisible()
    assert splash.size().width() == 420
    assert splash.size().height() == 300
    assert splash.pixmap.devicePixelRatio() >= 2
    assert splash.pixmap.width() >= 840
    QTest.mouseClick(splash, Qt.MouseButton.LeftButton)
    assert not splash.isVisible()


def test_startup_splash_survives_until_the_window_paints(qapp):
    splash = app_module._create_splash_screen(qapp)
    splash_visibility_at_paint = []

    class Window(QWidget):
        def paintEvent(self, event):  # noqa: N802 — Qt override
            splash_visibility_at_paint.append(splash.isVisible())
            super().paintEvent(event)

    window = Window()
    splash.finish_when_painted(window)
    assert splash.isVisible()
    window.show()
    qapp.processEvents()
    qapp.processEvents()

    assert splash_visibility_at_paint[0]
    assert not splash.isVisible()
    window.close()


@pytest.mark.parametrize("smoke", [False, True])
def test_startup_recovery_runs_once_after_first_paint(qapp, monkeypatch, smoke):
    splash = app_module._create_splash_screen(qapp)
    observed = []

    class Window(QWidget):
        def add_project(self):
            observed.append("project")

        def paintEvent(self, event):  # noqa: N802 — Qt override
            observed.append("paint")
            super().paintEvent(event)

        def recover_untitled_autosaves(self):
            observed.append("recovery while splash visible" if splash.isVisible() else "recovery")
            self.close()

    monkeypatch.setattr(app_module, "_prepare_startup", lambda worker: (Window, ""))
    timeout = QTimer(splash)
    timeout.setSingleShot(True)
    timeout.timeout.connect(lambda: qapp.exit(2))
    timeout.start(5000)
    try:
        assert app_module._start_project_window(qapp, splash, smoke_test=smoke) == 0
    finally:
        timeout.stop()
    assert observed[0] == "project"
    if smoke:
        assert "recovery" not in observed
        assert "recovery while splash visible" not in observed
    else:
        assert observed.count("recovery") == 1
        assert observed.index("paint") < observed.index("recovery")


def _run_startup_script(tmp_path, script, *, timeout=30):
    isolated_app_data = """
import sys
from pathlib import Path
from asymmetry.gui.utils import app_data

data_dir = Path(sys.argv[1])
app_data.app_data_dir = lambda: data_dir
"""
    return subprocess.run(
        [sys.executable, "-c", isolated_app_data + script, str(tmp_path)],
        capture_output=True,
        text=True,
        timeout=timeout,
    )


def test_startup_splash_precedes_analysis_imports(tmp_path):
    script = """
import faulthandler
import sys
import threading

from asymmetry.gui import app
from asymmetry.gui.crash_log import CrashLog

original_exception_hook = sys.excepthook
original_thread_hook = threading.excepthook

show_splash = app._create_splash_screen

def check_splash(qapp, logo):
    assert qapp.findChild(CrashLog) is not None
    assert sys.excepthook is not original_exception_hook
    assert threading.excepthook is not original_thread_hook
    assert faulthandler.is_enabled()
    assert (data_dir / "logs" / "asymmetry.log").is_file()
    assert show_splash(qapp, logo).isVisible()
    imported = {"matplotlib", "scipy", "asymmetry.gui.mainwindow"} & sys.modules.keys()
    assert not imported, f"Already imported at splash: {sorted(imported)}"
    print("Splash shown")
    raise SystemExit(0)

app._create_splash_screen = check_splash
sys.argv = ["asymmetry-gui", "--smoke-test"]
app.main()
"""
    result = _run_startup_script(tmp_path, script)
    assert result.returncode == 0, result.stderr
    assert "Splash shown" in result.stdout


def test_startup_splash_accepts_input_while_dependencies_load(tmp_path):
    script = """
import sys
from threading import Event, current_thread, main_thread

from PySide6.QtCore import Qt, QTimer
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication
from asymmetry.core import plugins
from asymmetry.gui import app
from asymmetry.gui.styles import fonts

entered = Event()
clicked = Event()
plugins_loaded = Event()
show_splash = app._create_splash_screen
prepare_startup = app._prepare_startup

def wait_for_click():
    assert current_thread() is not main_thread()
    entered.set()
    assert clicked.wait(5), "The splash did not handle input during loading"

def watch_splash(qapp, logo):
    splash = show_splash(qapp, logo)
    timer = QTimer(splash)

    def click():
        if entered.is_set():
            timer.stop()
            assert splash.isVisible()
            QTest.mouseClick(splash, Qt.MouseButton.LeftButton)
            assert not splash.isVisible()
            clicked.set()
            print("Splash handled input during loading", flush=True)

    timer.timeout.connect(click)
    timer.start(20)
    return splash

def load_plugins():
    assert current_thread() is main_thread()
    assert clicked.is_set()
    plugins_loaded.set()

def check_project(worker):
    shell, stylesheet = prepare_startup(worker)

    class CheckedShell(shell):
        def add_project(self):
            from asymmetry.gui.recent_projects import recent_projects_broadcast

            assert current_thread() is main_thread()
            assert plugins_loaded.is_set()
            project = super().add_project()
            broadcast = recent_projects_broadcast()
            assert broadcast.thread() is self.thread()
            assert broadcast.parent() is QApplication.instance()
            print("Initial project created", flush=True)
            return project

    return CheckedShell, stylesheet

fonts.configure_plot_fonts = wait_for_click
plugins.load_user_functions = load_plugins
app._create_splash_screen = watch_splash
app._prepare_startup = check_project
sys.argv = ["asymmetry-gui", "--smoke-test"]
app.main()
"""
    result = _run_startup_script(tmp_path, script)
    assert result.returncode == 0, result.stderr
    assert "Splash handled input during loading" in result.stdout
    assert "Initial project created" in result.stdout


def test_empty_project_paints_before_numerical_imports(tmp_path):
    pytest.importorskip("h5py")
    script = """
from threading import current_thread, main_thread
from PySide6.QtCore import QTimer
from PySide6.QtWidgets import QApplication
from asymmetry.gui import app
from asymmetry.gui.scientific_acceptance import establish_state

establish_state(data_dir)
from asymmetry.core import plugins

plugins.importlib.metadata.entry_points = lambda **kwargs: ()
qapp = QApplication([])
splash = app._create_splash_screen(qapp)
prepare = app._prepare_startup
deferred = {"h5py", "iminuit", "scipy.fft", "scipy.optimize", "scipy.sparse", "scipy.special"}
observed = []
threads = {}

class ImportObserver:
    def find_spec(self, fullname, path, target=None):
        if fullname in deferred:
            threads[fullname] = current_thread()

sys.meta_path.insert(0, ImportObserver())

def watch(worker):
    shell, style = prepare(worker)

    class Window(shell):
        def paintEvent(self, event):
            super().paintEvent(event)
            if not observed:
                observed.append(deferred & sys.modules.keys())
                QTimer.singleShot(0, self, self.close_after_import)

        def close_after_import(self):
            if deferred <= sys.modules.keys():
                self.close()
            else:
                QTimer.singleShot(10, self, self.close_after_import)

    return Window, style

app._prepare_startup = watch
assert app._start_project_window(qapp, splash, smoke_test=False) == 0
assert observed == [set()], observed
assert list(threads)[0] == "h5py", "Opening a file needs h5py first"
assert threads.keys() == deferred
assert all(thread is not main_thread() for thread in threads.values())
"""
    result = _run_startup_script(tmp_path, script, timeout=90)
    assert result.returncode == 0, result.stderr


def test_closing_during_solver_import_shuts_startup_down(tmp_path):
    script = """
from threading import Event
from PySide6.QtCore import QTimer
from PySide6.QtWidgets import QApplication
from asymmetry.gui import app
from asymmetry.gui.scientific_acceptance import establish_state

establish_state(data_dir)
from asymmetry.core import plugins

plugins.importlib.metadata.entry_points = lambda **kwargs: ()
qapp = QApplication([])
splash = app._create_splash_screen(qapp)
prepare = app._prepare_startup
importing = Event()
release = Event()

class HoldImport:
    def find_spec(self, fullname, path, target=None):
        if fullname == "h5py":
            raise ImportError("A broken h5py must not stop the other imports")
        if fullname == "scipy.optimize":
            importing.set()
            assert release.wait(30), "The window never closed"

sys.meta_path.insert(0, HoldImport())

def watch(worker):
    shell, style = prepare(worker)

    class Window(shell):
        def paintEvent(self, event):
            super().paintEvent(event)
            QTimer.singleShot(0, self, self.close_while_importing)

        def close_while_importing(self):
            if importing.is_set() and not release.is_set():
                assert "scipy.optimize" not in sys.modules
                self.close()
                release.set()
            elif not release.is_set():
                QTimer.singleShot(10, self, self.close_while_importing)

    return Window, style

app._prepare_startup = watch
assert app._start_project_window(qapp, splash, smoke_test=False) == 0
assert release.is_set()
print("Startup shut down")
"""
    result = _run_startup_script(tmp_path, script, timeout=90)
    assert result.returncode == 0, result.stderr
    assert "Startup shut down" in result.stdout


def test_startup_dependency_failure_exits_without_a_project(tmp_path):
    script = """
import sys
from traceback import extract_tb
from asymmetry.gui import app

def fail_startup(worker):
    raise RuntimeError("injected startup failure")

app._prepare_startup = fail_startup
sys.argv = ["asymmetry-gui", "--smoke-test"]
sys.stderr = None
try:
    app.main()
except RuntimeError as error:
    assert str(error) == "injected startup failure"
    assert any(frame.name == "fail_startup" for frame in extract_tb(error.__traceback__))
    print("Original startup error reached the caller")
else:
    raise AssertionError("Startup did not raise the original error")
"""
    result = _run_startup_script(tmp_path, script)
    assert result.returncode == 0, result.stderr
    assert "Original startup error reached the caller" in result.stdout


def test_startup_logo_falls_back_to_package_resources(monkeypatch, qapp):
    monkeypatch.setattr(app_module, "_load_startup_pixmap", lambda _filename: None)

    logo = app_module._load_resource_pixmap("logo.png")

    assert logo is not None
    assert not logo.isNull()


@pytest.mark.real_save_guard
@pytest.mark.parametrize(
    ("first_name", "answers", "quits"),
    [
        ("Beamtime", ("Discard", "Discard"), True),
        (None, ("Discard", "Discard"), True),
        ("Beamtime", ("Discard All",), True),
        ("Beamtime", ("Cancel",), False),
        ("Beamtime", ("Discard", "Cancel"), False),
        ("Beamtime", ("Discard", "Save"), False),
        ("Beamtime", ("Save", "Cancel"), False),
    ],
    ids=[
        "named",
        "two-untitled",
        "discard-all",
        "cancel-first",
        "cancel-late",
        "cancel-save-as",
        "save-then-cancel",
    ],
)
def test_quit_unsaved_projects(qapp, monkeypatch, tmp_path, first_name, answers, quits):
    shell = ProjectShell()
    pages = [shell.add_project() for _ in range(3)]
    first, clean, last = pages
    if first_name is not None:
        first._current_project_path = str(tmp_path / f"{first_name}.asymp")
        first._update_window_title()
    first._mark_dirty()
    last._mark_dirty()
    shell._tabs.setCurrentIndex(1)
    shell.show()
    assert shell.current_page() is clean

    standard = QMessageBox.StandardButton
    prompts = []
    save_dialogs = []
    shutdown = []

    def answer(title, text, buttons):
        index = len(prompts)
        prompts.append((shell.current_page(), title, text, buttons))
        return answers[index] if index < len(answers) else "Discard"

    def exec_prompt(box):
        buttons = {
            box.standardButton(button).name
            if box.standardButton(button) != standard.NoButton
            else button.text(): button
            for button in box.buttons()
        }
        buttons[answer(box.windowTitle(), box.text(), set(buttons))].click()

    def previous_prompt(parent, title, text, buttons, default):
        names = {
            button.name
            for button in (standard.Save, standard.Discard, standard.Cancel)
            if buttons & button
        }
        choice = answer(title, text, names)
        return standard.Discard if choice == "Discard All" else standard[choice]

    def cancel_save_as(parent, caption, *_args):
        save_dialogs.append((shell.current_page(), parent, caption))
        return "", ""

    def record_shutdown(page):
        shutdown.append(page)
        shutdown_workers(page)

    shutdown_workers = mw_module.MainWindow._shutdown_workers
    monkeypatch.setattr(mw_module.MainWindow, "_shutdown_workers", record_shutdown)
    monkeypatch.setattr(QMessageBox, "warning", previous_prompt)
    monkeypatch.setattr(QMessageBox, "exec", exec_prompt)
    monkeypatch.setattr(QFileDialog, "getSaveFileName", cancel_save_as)
    try:
        assert shell.close() is quits
        assert shell.isVisible() is not quits
        assert shell.pages() == pages
        choices = {"Save", "Discard", "Cancel"}
        expected = [
            (
                first,
                "Unsaved Changes",
                f"{first_name or 'Untitled (tab 1)'} has unsaved changes.\n\n"
                "Save the project before quitting?",
                choices | {"Discard All"},
            ),
            (
                last,
                "Unsaved Changes",
                "Untitled (tab 3) has unsaved changes.\n\nSave the project before quitting?",
                choices,
            ),
        ]
        assert prompts == expected[: len(answers)]
        assert shutdown == (pages if quits else [])
        assert save_dialogs == ([(last, last, "Save Project As")] if answers[-1] == "Save" else [])
        if first_name is not None:
            assert (tmp_path / f"{first_name}.asymp").is_file() is (answers[0] == "Save")
    finally:
        if shell.isVisible():
            first._clear_dirty()
            last._clear_dirty()
            shell.close()


@pytest.mark.real_save_guard
@pytest.mark.parametrize("already_discarded", [False, True], ids=["clean", "discarded"])
def test_quit_rechecks_projects_edited_during_prompts(qapp, monkeypatch, already_discarded):
    shell = ProjectShell()
    first = shell.add_project()
    shell.add_project()
    last = shell.add_project()
    if already_discarded:
        first._mark_dirty()
    last._mark_dirty()
    shell.show()
    prompts = []

    def finish_fit_and_discard(box):
        page = shell.current_page()
        prompts.append(page)
        if page is last:
            first._mark_dirty()
        box.button(QMessageBox.StandardButton.Discard).click()

    monkeypatch.setattr(QMessageBox, "exec", finish_fit_and_discard)
    assert shell.close()
    assert prompts == ([first, last, first] if already_discarded else [last, first])


@pytest.mark.real_save_guard
def test_cancelled_quit_releases_each_dialog(qapp, monkeypatch):
    shell = ProjectShell()
    page = shell.add_project()
    page._mark_dirty()
    shell.show()

    def cancel(box):
        box.button(QMessageBox.StandardButton.Cancel).click()

    monkeypatch.setattr(QMessageBox, "exec", cancel)
    try:
        for _ in range(3):
            assert not shell.close()
            qapp.sendPostedEvents(None, QEvent.Type.DeferredDelete.value)
        assert not page.findChildren(QMessageBox)
    finally:
        page._clear_dirty()
        shell.close()

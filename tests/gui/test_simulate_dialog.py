"""GUI tests for the simulate dialog and the Data Browser degrade action.

Generate runs on a :class:`~asymmetry.gui.tasks.TaskRunner` worker thread (see
the module docstring of ``simulate_dialog.py``), so ``_on_generate()`` only
*starts* the work — tests that need the result pump a real nested event loop
with ``_wait_until`` until the worker's queued callback lands, the same
pattern ``test_grouping_preview_pane.py`` uses for its TaskRunner-based pane.
"""

from __future__ import annotations

import os
import threading

import numpy as np
import pytest

pytestmark = [pytest.mark.gui]

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
pytest.importorskip("PySide6")
pytest.importorskip("h5py")
from PySide6.QtCore import QEventLoop, QSettings, QTimer
from PySide6.QtWidgets import QFileDialog, QMessageBox

from asymmetry.core.data.dataset import Histogram, MuonDataset, Run
from asymmetry.core.fitting.composite import CompositeModel
from asymmetry.core.io import load
from asymmetry.core.simulate import reduce_run_to_dataset, simulate_run
from asymmetry.gui.panels.data_browser import DataBrowserPanel
from asymmetry.gui.windows import simulate_dialog
from asymmetry.gui.windows.simulate_dialog import (
    DegradeStatisticsDialog,
    MultiGroupSimulateDialog,
    SimulateDialog,
)


def _wait_until(predicate, timeout_ms: int = 30_000) -> None:
    """Pump a real nested event loop until *predicate* holds (queued signals)."""
    if predicate():
        return
    loop = QEventLoop()
    check = QTimer()
    check.timeout.connect(lambda: loop.quit() if predicate() else None)
    check.start(10)
    guard = QTimer()
    guard.setSingleShot(True)
    guard.timeout.connect(loop.quit)
    guard.start(timeout_ms)
    loop.exec()
    check.stop()
    guard.stop()
    assert predicate(), "timed out waiting for Generate to finish"


def _generate_and_wait(dialog) -> None:
    """Click Generate and pump the event loop until its worker completes."""
    dialog._on_generate()
    _wait_until(lambda: dialog._tasks.active_count == 0)


N_BINS = 600
BIN_WIDTH = 0.016
T0_BIN = 30


def _template_run(run_number: int = 1234) -> Run:
    histograms = [
        Histogram(
            counts=np.zeros(N_BINS),
            bin_width=BIN_WIDTH,
            t0_bin=T0_BIN,
            good_bin_start=T0_BIN + 5,
            good_bin_end=N_BINS - 5,
        )
        for _ in range(2)
    ]
    grouping = {
        "groups": {1: [1], 2: [2]},
        "forward_group": 1,
        "backward_group": 2,
        "alpha": 1.0,
        "t0_bin": T0_BIN,
        "first_good_bin": T0_BIN + 5,
        "last_good_bin": N_BINS - 5,
        "good_frames": 1000.0,
    }
    return Run(
        run_number=run_number,
        histograms=histograms,
        metadata={"title": "Template", "temperature": 5.0, "field": 0.0},
        grouping=grouping,
    )


def _template_dataset(run_number: int = 1234) -> MuonDataset:
    run = _template_run(run_number)
    t = np.arange(50) * BIN_WIDTH
    return MuonDataset(
        time=t,
        asymmetry=np.zeros_like(t),
        error=np.ones_like(t),
        metadata={"run_number": run_number, "title": "Template"},
        run=run,
    )


class TestSimulateDialog:
    def test_generate_emits_badged_synthetic_run(self, qapp) -> None:
        dataset = _template_dataset()
        dialog = SimulateDialog([dataset], preselected_run=1234)
        generated: list[Run] = []
        dialog.run_generated.connect(generated.append)

        dialog._events_spin.setValue(1.0)
        dialog._seed_spin.setValue(7)
        _generate_and_wait(dialog)

        assert len(generated) == 1
        run = generated[0]
        assert run.metadata["synthetic"] is True
        assert run.metadata["simulation"]["seed"] == 7
        assert run.metadata["simulation"]["template_run_number"] == 1234
        assert run.run_number >= 90001
        assert dialog._save_button.isEnabled()

    def test_seeds_model_and_values_from_fit_state(self, qapp) -> None:
        model = CompositeModel(["Exponential"])
        fitted_values = dict(model.param_defaults)
        first = next(iter(fitted_values))
        fitted_values[first] = 17.25
        state = {
            "composite_model": model.to_dict(),
            "parameters": [{"name": name, "value": value} for name, value in fitted_values.items()],
        }

        dialog = SimulateDialog(
            [_template_dataset()],
            preselected_run=1234,
            fit_state_provider=lambda rn: state if rn == 1234 else None,
        )
        assert dialog._model.formula_string() == model.formula_string()
        assert dialog._table_parameters()[first] == pytest.approx(17.25)

    def test_run_number_allocator_used(self, qapp) -> None:
        dialog = SimulateDialog(
            [_template_dataset()],
            preselected_run=1234,
            run_number_allocator=lambda: 90555,
        )
        generated: list[Run] = []
        dialog.run_generated.connect(generated.append)
        dialog._events_spin.setValue(0.5)
        _generate_and_wait(dialog)
        assert generated[0].run_number == 90555

    def test_edit_model_preserves_typed_values(self, qapp, monkeypatch) -> None:
        """Values typed into the table survive Edit Model… (cancel and accept)."""
        from asymmetry.gui.panels.fit_function_builder import FitFunctionBuilderDialog

        dialog = SimulateDialog([_template_dataset()], preselected_run=1234)
        name = dialog._param_table.item(0, 0).text()
        dialog._param_table.item(0, 1).setText("33.5")

        monkeypatch.setattr(FitFunctionBuilderDialog, "exec", lambda self: 0)
        dialog._on_edit_model()  # cancelled builder
        assert dialog._table_parameters()[name] == pytest.approx(33.5)

        monkeypatch.setattr(FitFunctionBuilderDialog, "exec", lambda self: 1)
        monkeypatch.setattr(
            FitFunctionBuilderDialog,
            "get_composite_model",
            lambda self, _model=dialog._model: _model,
        )
        dialog._on_edit_model()  # accepted builder, same model
        assert dialog._table_parameters()[name] == pytest.approx(33.5)

    def test_edit_model_appending_component_carries_by_identity(self, qapp, monkeypatch) -> None:
        """Appending a second Exponential renames the first's "Lambda" to
        "Lambda_1" (a name the old model never had) — the collision-driven
        renaming from Design §"Problem" that name-keying loses. Carrying by
        component identity instead keeps A_1/Lambda_1 at the values typed for
        the surviving first component and seeds the new second component's
        A_2/Lambda_2 fresh, rather than reusing unrelated old values by
        coincidence of name."""
        from asymmetry.gui.panels.fit_function_builder import FitFunctionBuilderDialog

        model = CompositeModel(["Exponential"])
        fitted_values = {"A_1": 17.25, "Lambda": 3.3}
        state = {
            "composite_model": model.to_dict(),
            "parameters": [{"name": name, "value": value} for name, value in fitted_values.items()],
        }
        dialog = SimulateDialog(
            [_template_dataset()],
            preselected_run=1234,
            fit_state_provider=lambda rn: state if rn == 1234 else None,
        )
        assert dialog._table_parameters()["A_1"] == pytest.approx(17.25)
        assert dialog._table_parameters()["Lambda"] == pytest.approx(3.3)

        new_model = CompositeModel(["Exponential", "Exponential"], ["+"])
        monkeypatch.setattr(FitFunctionBuilderDialog, "exec", lambda self: 1)
        monkeypatch.setattr(FitFunctionBuilderDialog, "get_composite_model", lambda self: new_model)
        # Component 0 (the surviving Exponential) continues the old model's
        # sole component; component 1 is new.
        monkeypatch.setattr(FitFunctionBuilderDialog, "component_origins", lambda self: (0, None))
        dialog._on_edit_model()

        values = dialog._table_parameters()
        assert values["A_1"] == pytest.approx(17.25)
        assert values["Lambda_1"] == pytest.approx(3.3)
        assert values["A_2"] == pytest.approx(new_model.param_defaults["A_2"])
        assert values["Lambda_2"] == pytest.approx(new_model.param_defaults["Lambda_2"])

    def test_save_as_nexus_round_trips(self, qapp, tmp_path, monkeypatch) -> None:
        dialog = SimulateDialog([_template_dataset()], preselected_run=1234)
        dialog._events_spin.setValue(1.0)
        _generate_and_wait(dialog)

        previous = tmp_path / "exports"
        previous.mkdir()
        settings = QSettings()
        settings.setValue("io/last_export_dir", str(previous))
        target = tmp_path / "sim.nxs"
        suggestions = []

        def select_destination(parent, title, suggested, file_filter):
            suggestions.append(suggested)
            return str(target), file_filter

        monkeypatch.setattr(QFileDialog, "getSaveFileName", select_destination)
        dialog._save_button.click()

        assert suggestions == [str(previous / f"SIM{dialog._last_run.run_number}.nxs")]
        assert target.exists()
        assert settings.value("io/last_export_dir", "", str) == str(target.parent)
        reloaded = load(target)
        assert reloaded.run is not None
        for original, again in zip(
            dialog._last_run.histograms, reloaded.run.histograms, strict=True
        ):
            assert np.array_equal(again.counts, original.counts)

    @pytest.mark.parametrize("failed_write", [False, True], ids=["cancel", "failed-write"])
    def test_unsaved_simulation_keeps_export_folder(
        self, qapp, tmp_path, monkeypatch, failed_write
    ):
        dialog = SimulateDialog([_template_dataset()], preselected_run=1234)
        dialog._last_run = _template_run(90001)
        previous = tmp_path / "exports"
        previous.mkdir()
        settings = QSettings()
        settings.setValue("io/last_export_dir", str(previous))
        selected = str(tmp_path / "sim.nxs") if failed_write else ""
        monkeypatch.setattr(QFileDialog, "getSaveFileName", lambda *args: (selected, ""))
        writes = []
        warnings = []

        def fail(run, path):
            writes.append(path)
            raise OSError("disk full")

        monkeypatch.setattr(simulate_dialog, "write_nexus_v1", fail)
        monkeypatch.setattr(QMessageBox, "warning", lambda *args: warnings.append(args[2]))
        dialog._on_save_nexus()

        assert writes == ([selected] if failed_write else [])
        assert warnings == (["disk full"] if failed_write else [])
        assert settings.value("io/last_export_dir", "", str) == str(previous)


class TestBuiltinTemplateDialog:
    """The dialog offers built-in instruments and works with no run loaded."""

    def test_builtins_present_with_no_loaded_run(self, qapp) -> None:
        from asymmetry.core.simulate import BUILTIN_TEMPLATES

        dialog = SimulateDialog([])
        # Every built-in is offered even though no run was loaded.
        offered = {
            dialog._template_combo.itemData(i) for i in range(dialog._template_combo.count())
        }
        for key in BUILTIN_TEMPLATES:
            assert key in offered
        # Generate is not blocked by the absence of a loaded run.
        assert dialog._generate_button.isEnabled()

    def test_generate_from_builtin(self, qapp) -> None:
        dialog = SimulateDialog([], run_number_allocator=lambda: 90001)
        index = dialog._template_combo.findData("ideal_pulsed_fb")
        assert index >= 0
        dialog._template_combo.setCurrentIndex(index)
        generated: list[Run] = []
        dialog.run_generated.connect(generated.append)
        _generate_and_wait(dialog)

        assert len(generated) == 1
        run = generated[0]
        assert run.metadata["synthetic"] is True
        assert len(run.histograms) == 64

    def test_continuous_seeds_background_default(self, qapp) -> None:
        dialog = SimulateDialog([])
        index = dialog._template_combo.findData("ideal_continuous_fb")
        dialog._template_combo.setCurrentIndex(index)
        # The continuous template seeds a non-zero flat background.
        assert dialog._background_spin.value() > 0.0

    # One dialog per test: a dialog dropped mid-test is left to the cyclic
    # garbage collector, which can run on the next dialog's worker thread and
    # destroy Qt widgets off the GUI thread.
    @pytest.mark.parametrize(
        ("mode", "key"), [("count", "count_mode"), ("two_period", "two_period")]
    )
    def test_generation_modes_tag_provenance(self, qapp, mode, key) -> None:
        dialog = SimulateDialog([], run_number_allocator=lambda: 90001)
        dialog._template_combo.setCurrentIndex(dialog._template_combo.findData("ideal_pulsed_fb"))
        dialog._mode_combo.setCurrentIndex(dialog._mode_combo.findData(mode))
        generated: list[Run] = []
        dialog.run_generated.connect(generated.append)
        _generate_and_wait(dialog)
        assert len(generated) == 1
        sim = generated[0].metadata["simulation"]
        assert sim.get(key) is True
        if mode == "two_period":
            # The green period records the real model formula, not an opaque
            # wrapper name (scale carries the green-amplitude factor instead).
            green = sim["periods"][1]
            assert green["model"] == dialog._model.formula_string()
            assert "scale" in green


def _ring_template_run(n_groups: int = 4) -> Run:
    histograms = [
        Histogram(
            counts=np.zeros(N_BINS),
            bin_width=BIN_WIDTH,
            t0_bin=T0_BIN,
            good_bin_start=T0_BIN,
            good_bin_end=N_BINS - 5,
        )
        for _ in range(n_groups)
    ]
    grouping = {
        "groups": {gid: [gid] for gid in range(1, n_groups + 1)},
        "forward_group": 1,
        "backward_group": 3,
        "alpha": 1.0,
        "t0_bin": T0_BIN,
        "first_good_bin": T0_BIN,
        "last_good_bin": N_BINS - 5,
    }
    return Run(
        run_number=2200,
        histograms=histograms,
        metadata={"title": "Ring", "field": 200.0},
        grouping=grouping,
    )


class TestMultiGroupSimulateDialog:
    def test_default_table_one_row_per_group(self, qapp) -> None:
        dialog = MultiGroupSimulateDialog(_ring_template_run(4))
        assert dialog._group_table.rowCount() == 4

    def test_generate_emits_multi_group_run(self, qapp) -> None:
        dialog = MultiGroupSimulateDialog(_ring_template_run(4), run_number_allocator=lambda: 90010)
        generated: list[Run] = []
        dialog.run_generated.connect(generated.append)
        dialog._events_spin.setValue(5.0)
        _generate_and_wait(dialog)
        assert len(generated) == 1
        run = generated[0]
        assert run.run_number == 90010
        assert len(run.histograms) == 4
        assert run.metadata["simulation"]["multi_group"] is True

    def test_seeded_from_grouped_fit(self, qapp) -> None:
        model = CompositeModel(["Oscillatory"])
        seed = {
            "model": model.to_dict(),
            "base_parameters": dict(model.param_defaults),
            "specs": [
                {"group_id": 1, "amplitude": 0.21, "relative_phase": 0.0, "n0_weight": 1.0},
                {"group_id": 2, "amplitude": 0.19, "relative_phase": 1.57, "n0_weight": 1.2},
                {"group_id": 3, "amplitude": 0.20, "relative_phase": 3.14, "n0_weight": 0.9},
                {"group_id": 4, "amplitude": 0.18, "relative_phase": 4.71, "n0_weight": 1.0},
            ],
        }
        dialog = MultiGroupSimulateDialog(_ring_template_run(4), seed=seed)
        specs = dialog._specs_from_table()
        by_id = {s.group_id: s for s in specs}
        assert by_id[2].amplitude == pytest.approx(0.19)
        assert by_id[2].relative_phase == pytest.approx(1.57)
        assert by_id[2].n0_weight == pytest.approx(1.2)


class TestGenerateIsAsync:
    """Generate runs on a TaskRunner worker, not the GUI thread (E2).

    A large multi-detector template at a high event budget can take seconds;
    these tests pin that the call is threaded, that the button reflects
    in-flight state, and that closing mid-flight does not crash.
    """

    def test_generate_runs_off_gui_thread(self, qapp, monkeypatch) -> None:
        import asymmetry.gui.windows.simulate_dialog as simulate_dialog_module

        gui_thread = threading.get_ident()
        call_threads: list[int] = []
        real_simulate_run = simulate_dialog_module.simulate_run

        def spy(*args, **kwargs):
            call_threads.append(threading.get_ident())
            return real_simulate_run(*args, **kwargs)

        monkeypatch.setattr(simulate_dialog_module, "simulate_run", spy)

        dialog = SimulateDialog(
            [_template_dataset()], preselected_run=1234, run_number_allocator=lambda: 90001
        )
        generated: list[Run] = []
        dialog.run_generated.connect(generated.append)
        dialog._events_spin.setValue(0.5)

        dialog._on_generate()
        # Nothing is delivered until the GUI event loop is pumped — the
        # TaskRunner relay only fires via a queued connection.
        assert generated == []

        _wait_until(lambda: len(generated) == 1)
        assert call_threads, "simulate_run was never called"
        assert call_threads[0] != gui_thread, "simulate_run ran on the GUI thread"
        assert generated[0].run_number == 90001

    def test_multi_group_generate_runs_off_gui_thread(self, qapp, monkeypatch) -> None:
        import asymmetry.gui.windows.simulate_dialog as simulate_dialog_module

        gui_thread = threading.get_ident()
        call_threads: list[int] = []
        real_fn = simulate_dialog_module.simulate_multi_group_run

        def spy(*args, **kwargs):
            call_threads.append(threading.get_ident())
            return real_fn(*args, **kwargs)

        monkeypatch.setattr(simulate_dialog_module, "simulate_multi_group_run", spy)

        dialog = MultiGroupSimulateDialog(_ring_template_run(4), run_number_allocator=lambda: 90010)
        generated: list[Run] = []
        dialog.run_generated.connect(generated.append)
        dialog._events_spin.setValue(1.0)

        dialog._on_generate()
        assert generated == []

        _wait_until(lambda: len(generated) == 1)
        assert call_threads and call_threads[0] != gui_thread
        assert generated[0].run_number == 90010

    def test_generate_button_busy_during_flight(self, qapp) -> None:
        dialog = SimulateDialog([_template_dataset()], preselected_run=1234)
        assert dialog._generate_button.isEnabled()
        assert dialog._generate_button.text() == "Generate"

        dialog._on_generate()
        assert not dialog._generate_button.isEnabled()
        assert dialog._generate_button.text() == "Generating…"

        _wait_until(lambda: dialog._tasks.active_count == 0)
        assert dialog._generate_button.isEnabled()
        assert dialog._generate_button.text() == "Generate"

    def test_multi_group_generate_button_busy_during_flight(self, qapp) -> None:
        dialog = MultiGroupSimulateDialog(_ring_template_run(4))
        dialog._on_generate()
        assert not dialog._generate_button.isEnabled()
        assert dialog._generate_button.text() == "Generating…"

        _wait_until(lambda: dialog._tasks.active_count == 0)
        assert dialog._generate_button.isEnabled()
        assert dialog._generate_button.text() == "Generate"

    def test_error_surfaces_as_warning_and_releases_run_number(self, qapp, monkeypatch) -> None:
        """A validation error from the core function still shows the same warning."""
        import asymmetry.gui.windows.simulate_dialog as simulate_dialog_module

        def raising(*args, **kwargs):
            raise ValueError("alpha must be positive and finite.")

        monkeypatch.setattr(simulate_dialog_module, "simulate_run", raising)
        warnings: list[tuple[str, str]] = []
        monkeypatch.setattr(
            simulate_dialog_module.QMessageBox,
            "warning",
            staticmethod(lambda _parent, title, text, *a, **k: warnings.append((title, text))),
        )
        released: list[int] = []
        dialog = SimulateDialog(
            [_template_dataset()],
            preselected_run=1234,
            run_number_allocator=lambda: 90042,
            run_number_releaser=released.append,
        )
        generated: list[Run] = []
        dialog.run_generated.connect(generated.append)

        dialog._on_generate()
        _wait_until(lambda: dialog._tasks.active_count == 0)

        assert generated == []
        assert warnings == [("Generate Synthetic Run", "alpha must be positive and finite.")]
        assert released == [90042]
        assert dialog._generate_button.isEnabled()
        assert dialog._generate_button.text() == "Generate"
        assert not dialog._save_button.isEnabled()

    def test_close_mid_flight_does_not_crash(self, qapp, monkeypatch) -> None:
        import time

        import asymmetry.gui.windows.simulate_dialog as simulate_dialog_module

        real_simulate_run = simulate_dialog_module.simulate_run

        def slow_simulate_run(*args, **kwargs):
            time.sleep(0.05)
            return real_simulate_run(*args, **kwargs)

        monkeypatch.setattr(simulate_dialog_module, "simulate_run", slow_simulate_run)

        dialog = SimulateDialog([_template_dataset()], preselected_run=1234)
        generated: list[Run] = []
        dialog.run_generated.connect(generated.append)
        dialog._on_generate()
        assert dialog._tasks.active_count == 1

        # Closing while Generate is in flight must join the worker (bounded
        # wait in TaskRunner.shutdown), not crash the process.
        dialog.reject()
        assert dialog._tasks.active_count == 0

        # Any queued callback the worker posted before shutdown drains here;
        # touching the (still-alive, just hidden) dialog widgets must not raise.
        qapp.processEvents()
        # Decision (pinned, not accidental): a run started before the dialog
        # was dismissed still completes and still delivers — closing only
        # blocks starting a *new* Generate, it does not discard one in flight.
        assert len(generated) == 1

    def test_close_via_window_x_mid_flight_does_not_crash(self, qapp, monkeypatch) -> None:
        import time

        import asymmetry.gui.windows.simulate_dialog as simulate_dialog_module

        real_fn = simulate_dialog_module.simulate_multi_group_run

        def slow(*args, **kwargs):
            time.sleep(0.05)
            return real_fn(*args, **kwargs)

        monkeypatch.setattr(simulate_dialog_module, "simulate_multi_group_run", slow)

        dialog = MultiGroupSimulateDialog(_ring_template_run(4))
        generated: list[Run] = []
        dialog.run_generated.connect(generated.append)
        dialog._on_generate()
        assert dialog._tasks.active_count == 1

        dialog.close()  # QWidget close (window ✕) — goes through closeEvent
        assert dialog._tasks.active_count == 0
        qapp.processEvents()
        assert len(generated) == 1  # same pinned decision as the reject() path


class TestDegradeAction:
    def test_apply_degrade_adds_derived_run(self, qapp) -> None:
        browser = DataBrowserPanel()
        source = simulate_run(
            _template_run(),
            lambda t: np.zeros_like(t),
            total_events=2.0e6,
            seed=1,
            run_number=2000,
        )
        browser.add_dataset(reduce_run_to_dataset(source))
        before = [h.counts.copy() for h in source.histograms]

        derived = browser.apply_degrade_statistics(2000, 0.5, seed=3)
        assert derived is not None
        assert derived.run_number >= 90001
        assert derived.metadata["degraded"]["factor"] == 0.5
        assert derived.run_number in {ds.run_number for ds in browser.all_datasets()}
        # Source untouched.
        for hist, original in zip(source.histograms, before, strict=True):
            assert np.array_equal(hist.counts, original)
        browser.deleteLater()

    def test_apply_degrade_without_histograms_returns_none(self, qapp, monkeypatch) -> None:
        warnings: list[str] = []
        monkeypatch.setattr(
            "asymmetry.gui.panels.data_browser.QMessageBox.warning",
            staticmethod(lambda _parent, _title, text, *a, **k: warnings.append(text)),
        )
        browser = DataBrowserPanel()
        t = np.arange(10, dtype=float)
        browser.add_dataset(
            MuonDataset(
                time=t,
                asymmetry=np.zeros_like(t),
                error=np.ones_like(t),
                metadata={"run_number": 3000, "title": "curve only"},
            )
        )
        assert browser.apply_degrade_statistics(3000, 0.5, seed=1) is None
        assert warnings and "histograms" in warnings[0]
        browser.deleteLater()

    def test_badge_tooltip_for_synthetic_and_degraded(self, qapp) -> None:
        browser = DataBrowserPanel()
        synthetic = simulate_run(
            _template_run(),
            lambda t: np.zeros_like(t),
            total_events=1.0e6,
            seed=2,
            run_number=90010,
        )
        browser.add_dataset(reduce_run_to_dataset(synthetic))

        row_texts = {}
        for row in range(browser._table.rowCount()):
            item = browser._table.item(row, 0)
            row_texts[item.text().strip()] = item

        sim_item = row_texts["SIM 90010"]
        assert "Synthetic run" in sim_item.toolTip()
        assert "seed 2" in sim_item.toolTip()
        browser.deleteLater()

    def test_reloaded_synthetic_nexus_stays_badged(self, qapp, tmp_path) -> None:
        """A saved-and-reopened synthetic run keeps its provenance badge."""
        from asymmetry.core.io.nexus_writer import write_nexus_v1

        run = simulate_run(
            _template_run(),
            lambda t: np.zeros_like(t),
            total_events=1.0e6,
            seed=5,
            run_number=90020,
        )
        path = tmp_path / "sim.nxs"
        write_nexus_v1(run, path)
        reloaded = load(path)

        browser = DataBrowserPanel()
        browser.add_dataset(reloaded)
        item = next(
            browser._table.item(row, 0)
            for row in range(browser._table.rowCount())
            if browser._table.item(row, 0).text().strip() == "90020"
        )
        assert "Synthetic run" in item.toolTip()
        assert "reloaded from file" in item.toolTip()
        browser.deleteLater()

    def test_degrade_dialog_defaults(self, qapp) -> None:
        dialog = DegradeStatisticsDialog()
        assert dialog.factor() == pytest.approx(0.5)
        assert dialog.seed() == 0
        dialog.deleteLater()

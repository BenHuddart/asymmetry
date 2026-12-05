"""Shared calibration controls on owned count-domain synthetic acquisitions."""

from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import QEventLoop, Qt, QTimer
from PySide6.QtWidgets import QApplication

from ..data.calibration import calibration_control
from ._base import CaptureContext, Scenario, register


class AlphaCalibrationDialogScenario(Scenario):
    name = "alpha_calibration_dialog"
    description = (
        "Completed calibration in the draft spinboxes with its model, errors and updated preview."
    )
    size = (1220, 780)
    fit_beta = False
    vector = False
    method = "tf_calibration_fit"

    def capture(self, ctx: CaptureContext) -> Path:  # noqa: D401
        from asymmetry.gui.windows.grouping.dialog import GroupingDialog

        dataset = calibration_control(
            beta=0.8 if self.fit_beta else 1.0,
            vector=self.vector,
            relaxing=self.method == "general",
            pulse_separation_us=0.324 if self.method == "tf_calibration_fit" else None,
        )

        dialog = GroupingDialog([dataset], selected_run_number=int(dataset.run_number))
        dialog.resize(*self.size)
        dialog.setAttribute(Qt.WidgetAttribute.WA_DontShowOnScreen, True)
        dialog.show()
        _pump_until(lambda: dialog._t0_search_cache.get(dialog._t0_cache_key()) is not None)

        section = dialog._alpha_section
        section._method_combo.setCurrentIndex(section._method_combo.findData(self.method))
        section._fit_beta.setChecked(self.fit_beta)
        if self.method == "tf_calibration_fit":
            section._time_response.mode.setCurrentIndex(1)
            section._time_response.separation.setText("0.324")
        dialog._alpha_card.set_expanded(True)
        section._on_estimate()
        _pump_until(lambda: section._tasks.active_count == 0)
        if section._stop_btn.isEnabled() or not section._estimate_btn.isEnabled():
            raise RuntimeError("Completed calibration must restore Estimate and disable Stop")
        expected = set(dialog._vector_alpha_spins) if self.vector else {"single"}
        if set(section.pending()) != expected:
            raise RuntimeError(section._result_label.text())
        for outcome in section.pending().values():
            if outcome.source.excluded_indices is None:
                raise RuntimeError("Fresh calibration must capture source exclusions")
            if outcome.record is None:
                if outcome.result.forward_indices is None:
                    raise RuntimeError("Fresh quick calibration must capture source members")
                unit = "packed bins used" if outcome.method == "diamagnetic" else "bins used"
                note = f"{outcome.selected.n_bins_used} {unit}"
                if note not in section._note_label.text():
                    raise RuntimeError(f"Quick calibration must show {note!r}")
        preview = dialog._preview_pane
        preview.flush()
        _pump_until(
            lambda: (
                preview._state is not None
                and preview._tasks.active_count == 0
                and not preview._debounce.isActive()
            )
        )
        corr_scroll = dialog._corrections_scroll
        corr_scroll.ensureWidgetVisible(section)
        if not self.vector and self.method == "tf_calibration_fit":
            corr_scroll.ensureWidgetVisible(dialog._beta_section)
        corr_scroll.horizontalScrollBar().setValue(0)
        _pump_events(80)

        pix = dialog.grab()
        out_path = ctx.output_dir / f"{self.name}.png"
        out_path.parent.mkdir(parents=True, exist_ok=True)
        if not pix.save(str(out_path), "PNG"):
            raise RuntimeError(f"Failed to save screenshot to {out_path}")

        # Estimating α leaves the correction draft dirty, so ``close()`` would
        # otherwise hit the dialog's "Discard changes" guard. Nothing here is
        # ever saved and the grab is already on disk, so discard the draft
        # explicitly. (The capture harness also auto-dismisses modals — see
        # ``_base.auto_dismiss_modals`` — but stating the intent here keeps the
        # scenario readable and lets the dialog actually close.)
        dialog._clear_dirty()
        dialog.close()
        dialog.deleteLater()
        _pump_events(40)
        return out_path


def _pump_events(milliseconds: int) -> None:
    loop = QEventLoop()
    QTimer.singleShot(int(milliseconds), loop.quit)
    loop.exec()
    QApplication.processEvents()


def _pump_until(predicate, timeout_ms: int = 10_000) -> None:
    """Pump a nested event loop until *predicate* holds (or the timeout lapses).

    The estimate lands via a queued cross-thread signal, so the loop must be
    entered for the callback to run; the timeout is only a backstop.
    """
    if predicate():
        return
    loop = QEventLoop()
    check = QTimer()
    check.timeout.connect(lambda: loop.quit() if predicate() else None)
    check.start(10)
    guard = QTimer()
    guard.setSingleShot(True)
    guard.timeout.connect(loop.quit)
    guard.start(int(timeout_ms))
    loop.exec()
    check.stop()
    guard.stop()


class FreeBetaScenario(AlphaCalibrationDialogScenario):
    name = "calibration_free_beta"
    fit_beta = True
    size = (1220, 920)


class DecayBalanceScenario(AlphaCalibrationDialogScenario):
    name = "calibration_decay_balance"
    method = "general"


class VectorCalibrationScenario(AlphaCalibrationDialogScenario):
    name = "calibration_vector"
    vector = True


for scenario in (
    AlphaCalibrationDialogScenario(),
    FreeBetaScenario(),
    DecayBalanceScenario(),
    VectorCalibrationScenario(),
):
    register(scenario)

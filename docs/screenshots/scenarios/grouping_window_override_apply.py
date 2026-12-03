"""Show the Apply scope while editing an individual run's good window."""

from pathlib import Path

from PySide6.QtCore import Qt

from ._base import CaptureContext, Scenario, register
from .grouping_window_good_window_row import _make_two_detector_run, _pump_until


class GroupingWindowOverrideApplyScenario(Scenario):
    name = "grouping_window_override_apply"
    description = "A run override with a pending good-window edit and a single-run Apply scope."
    size = (1240, 820)

    def capture(self, ctx: CaptureContext) -> Path:
        from asymmetry.gui.windows.grouping.dialog import GroupingDialog

        override = _make_two_detector_run()
        follower = _make_two_detector_run(seed=2027, run_number=9003)
        number = int(override.run_number)
        dialog = GroupingDialog(
            [override, follower],
            overridden_run_numbers=[number],
            selected_run_number=number,
        )
        dialog.resize(*self.size)
        dialog.setAttribute(Qt.WidgetAttribute.WA_DontShowOnScreen, True)
        dialog.show()
        try:
            offset = dialog._t_good_offset_spin
            offset.setValue(offset.value() + 1)
            _pump_until(dialog._apply_btn.isEnabled)
            if (
                not dialog._apply_btn.isEnabled()
                or dialog._apply_btn.text() != "Apply (1 override)"
            ):
                raise RuntimeError("Apply must identify the edited run override")
            out_path = ctx.output_dir / f"{self.name}.png"
            out_path.parent.mkdir(parents=True, exist_ok=True)
            if not dialog.grab().save(str(out_path), "PNG"):
                raise RuntimeError(f"Failed to save screenshot to {out_path}")
            return out_path
        finally:
            dialog._clear_dirty()
            dialog.close()
            dialog.deleteLater()


register(GroupingWindowOverrideApplyScenario())

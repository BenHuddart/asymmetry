"""GLE exports of a Global Parameter Fit."""

from __future__ import annotations

from collections.abc import Callable
from copy import deepcopy
from typing import TYPE_CHECKING

from PySide6.QtWidgets import QMessageBox

from asymmetry.core.fitting.parameter_models import ParameterGroupData
from asymmetry.gui.utils.gle_export import GleExportBuild, run_gle_export

if TYPE_CHECKING:
    from asymmetry.gui.windows.global_parameter_fit_window import GlobalParameterFitWindow


class GlobalFitExports:
    """Capture and export the fits and local parameters one window shows."""

    def __init__(self, window: GlobalParameterFitWindow) -> None:
        self._window = window

    def gle_snapshot(self, groups: list[ParameterGroupData] | None = None):
        from asymmetry.gui.utils.global_gle import GlobalGleSnapshot

        return GlobalGleSnapshot(
            _groups=deepcopy(self._window._groups if groups is None else groups),
            _width_contexts=[group.width_context for group in self._window._groups],
            _result=deepcopy(self._window._result),
            _model=deepcopy(self._window._model),
            _curve_cache=deepcopy(self._window._curve_cache),
            _parameter_name=self._window._parameter_name,
            _x_key=self._window._x_key,
            _x_label_override=self._window._x_label_override,
            _group_variable_label_override=self._window._group_variable_label_override,
            _local_model_fits=deepcopy(self._window._local_model_fits),
            _fit_x_min=self._window._fit_x_min,
            _fit_x_max=self._window._fit_x_max,
            _fit_windows=self._window._fit_windows,
            share_x=self._window._fit_share_x_check.isChecked(),
            aspect=self._window._fit_subplot_aspect_spin.value(),
            show_components=self._window._show_components_check.isChecked(),
            fit_log_x=self._window._fit_log_x_check.isChecked(),
            fit_log_y=self._window._fit_log_y_check.isChecked(),
            local_log_x=self._window._local_log_x_check.isChecked(),
            local_plot_mode=self._window._local_plot_mode_combo.currentText(),
            selected_local=tuple(self._window._selected_local_y_parameters()),
            _local_param_log_y=frozenset(self._window._local_param_log_y),
            _plot_annotations=tuple(
                {k: deepcopy(v) for k, v in a.items() if k != "artist"}
                for a in self._window._plot_annotations
            ),
            _local_plot_annotations=tuple(
                {k: deepcopy(v) for k, v in a.items() if k != "artist"}
                for a in self._window._local_plot_annotations
            ),
            _suppressed_group_label_tags=frozenset(self._window._suppressed_group_label_tags),
        )

    def export_fits(self) -> None:
        window = self._window
        if window._groups and not window._shown_groups():
            QMessageBox.information(window, "No groups shown", "Show at least one group to export.")
            return
        self._export_gle(
            title="Export Fit Subplots to GLE",
            default_name="global_parameter_fit_subplots.gleplot",
            output_format=window._fit_gle_format_combo.currentText().lower(),
            prepare=lambda: self.gle_snapshot(window._shown_groups()).build_fits,
        )

    def export_local_parameters(self) -> None:
        self._export_gle(
            title="Export Local Parameters Plot to GLE",
            default_name="global_parameter_fit_local_parameters.gleplot",
            output_format=self._window._local_gle_format_combo.currentText().lower(),
            prepare=lambda: self.gle_snapshot().build_local,
        )

    def _export_gle(
        self,
        *,
        title: str,
        default_name: str,
        output_format: str,
        prepare: Callable[[], Callable[..., GleExportBuild | None]],
    ) -> None:
        if self._window._result is None or self._window._parameter_name is None:
            QMessageBox.information(self._window, "No result", "Run a cross-group fit first.")
            return
        run_gle_export(
            self._window,
            dialog_title=title,
            default_name=default_name,
            output_format=output_format,
            prepare=prepare,
        )

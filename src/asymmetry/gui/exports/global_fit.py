"""Figure and GLE exports of a Global Parameter Fit."""

from __future__ import annotations

from collections.abc import Callable
from copy import deepcopy
from typing import TYPE_CHECKING, TypeVar

from PySide6.QtWidgets import QMessageBox

from asymmetry.core.fitting.parameter_models import ParameterGroupData
from asymmetry.gui.utils.figure_export import run_figure_export
from asymmetry.gui.utils.gle_export import GleExportBuild, run_gle_export
from asymmetry.gui.utils.global_figure import GlobalFigure
from asymmetry.gui.utils.global_snapshot import GlobalSnapshot

_Snapshot = TypeVar("_Snapshot", bound=GlobalSnapshot)

if TYPE_CHECKING:
    from asymmetry.gui.windows.global_parameter_fit_window import GlobalParameterFitWindow


class GlobalFitExports:
    """Capture and export the fits and local parameters one window shows."""

    def __init__(self, window: GlobalParameterFitWindow) -> None:
        self._window = window

    def gle_snapshot(self, groups: list[ParameterGroupData] | None = None):
        from asymmetry.gui.utils.global_gle import GlobalGleSnapshot

        return self._snapshot(GlobalGleSnapshot, groups)

    def figure(self, groups: list[ParameterGroupData] | None = None) -> GlobalFigure:
        """Capture the window's plots, with the labels and group names they show."""
        window = self._window
        parameters = {p for local in window._result.local_parameters.values() for p in local.names}
        return self._snapshot(
            GlobalFigure,
            groups,
            fit_x_label=window._x_label(),
            fit_y_label=window._parameter_label(window._parameter_name, model_param=False),
            local_x_label=window._local_group_axis_label(),
            local_labels={name: window._parameter_label(name) for name in parameters},
            group_labels=self._group_labels(),
        )

    def _group_labels(self) -> dict[str, tuple[float, float, str]]:
        """Place each group label as on screen, as fractions of its axes.

        One that is not drawn yet, or whose axes show residuals or other limits, goes to the
        top left.
        """
        window = self._window
        labels = {
            group.group_id: (0.02, 0.95, group.group_name)
            for group in window._groups
            if group.group_id not in window._suppressed_group_label_tags
        }
        for note in window._plot_annotations:
            if not note.get("is_group_label"):
                continue
            x, y = 0.02, 0.95
            ax = window._axis_for_tag(note["axis_tag"], local=False)
            if ax is not None and not window._fit_residuals_check.isChecked():
                shown = (ax.transData - ax.transAxes).transform((note["x"], note["y"]))
                if 0 <= shown[0] < 1 and 0 < shown[1] <= 1:
                    x, y = shown
            labels[note["axis_tag"]] = (round(x, 4), round(y, 4), note["text"])
        return labels

    def _snapshot(
        self, kind: type[_Snapshot], groups: list[ParameterGroupData] | None, **labels
    ) -> _Snapshot:
        return kind(
            **labels,
            _groups=deepcopy(self._window._groups if groups is None else groups),
            _width_contexts=[group.width_context for group in self._window._groups],
            _result=deepcopy(self._window._result),
            _model=deepcopy(self._window._model),
            _curve_cache=deepcopy(self._window._curve_cache),
            _parameter_name=self._window._parameter_name,
            _x_key=self._window._x_key,
            _x_label_override=self._window._x_label_override,
            _axis_transforms=self._window._axis_transforms,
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
            _local_param_log_y=frozenset(
                name for name, is_log in self._window._local_param_log_y.items() if is_log
            ),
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

    def export_fits_figure(self) -> None:
        """Export the fits of the shown groups as a matplotlib script and its data."""
        if self._has_result() and self._has_shown_groups():
            figure = self.figure(self._window._shown_groups())
            run_figure_export(
                self._window, default_name="global_fit_groups", build=figure.build_fits
            )

    def export_local_figure(self) -> None:
        """Export the plotted local parameters as a matplotlib script and its data."""
        if not self._has_result():
            return
        figure = self.figure()
        if not figure.local_labels:
            QMessageBox.information(
                self._window, "No local parameters", "This fit has no local parameters to export."
            )
            return
        run_figure_export(self._window, default_name="global_fit_trends", build=figure.build_local)

    def _has_shown_groups(self) -> bool:
        window = self._window
        if window._groups and not window._shown_groups():
            QMessageBox.information(window, "No groups shown", "Show at least one group to export.")
            return False
        return True

    def _has_result(self) -> bool:
        if self._window._result is None or self._window._parameter_name is None:
            QMessageBox.information(self._window, "No result", "Run a cross-group fit first.")
            return False
        return True

    def export_fits(self) -> None:
        window = self._window
        if not self._has_shown_groups():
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
        if not self._has_result():
            return
        run_gle_export(
            self._window,
            dialog_title=title,
            default_name=default_name,
            output_format=output_format,
            prepare=prepare,
        )

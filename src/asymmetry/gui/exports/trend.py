"""Table, figure and GLE exports of fitted parameter trends."""

from __future__ import annotations

import csv
from copy import deepcopy
from typing import TYPE_CHECKING, TypeVar

import numpy as np
from PySide6.QtWidgets import QFileDialog

from asymmetry.gui.export_paths import default_export_path, remember_export_path
from asymmetry.gui.utils.figure_export import run_figure_export
from asymmetry.gui.utils.gle_export import run_gle_export
from asymmetry.gui.utils.parameter_export_data import (
    ParameterExportData,
    execution_revision_comments,
    fit_parameter_columns,
    format_x_label_gle,
    recorded_fit_comments,
)
from asymmetry.gui.utils.parameter_figure import TrendFigure
from asymmetry.gui.utils.plot_export import show_warning
from asymmetry.gui.utils.run_set_trends import plot_file_rows, set_comments
from asymmetry.gui.utils.trend_snapshot import TrendSnapshot

_Snapshot = TypeVar("_Snapshot", bound=TrendSnapshot)

if TYPE_CHECKING:
    from asymmetry.gui.panels.fit_parameters_panel import FitParametersPanel


class TrendExports:
    """Capture and export the trends one Fit Parameters panel shows."""

    def __init__(self, panel: FitParametersPanel) -> None:
        self._panel = panel

    def export_tsv(self) -> None:
        series = self._panel._series_to_plot()
        if not series:
            return

        path, _ = QFileDialog.getSaveFileName(
            self._panel,
            "Export Fit Parameter Table",
            default_export_path("fit_parameters.tsv"),
            "TSV files (*.tsv);;All files (*)",
        )
        if not path:
            return
        remember_export_path(path)

        x_key = self._panel._effective_x_key()
        multi = len(series) > 1
        y_params = self._panel._display_y_parameters()
        abscissa = self._panel._export_abscissa_column()
        abscissa_key = abscissa[0] if abscissa is not None else None
        x_active = not self._panel._x_transform.is_identity
        transformed_y = self._panel._transformed_y_params()

        file_names = {s.group_id: self._panel._file_params_for_series(s.group_id) for s in series}
        sources = [(file_names[s.group_id], s.rows) for s in series]
        parameter_columns = fit_parameter_columns(y_params, sources)
        transformed_columns = [
            col for name in transformed_y for col in parameter_columns if col.name == name
        ]

        headers: list[str] = ["Series"] if multi else []
        acquisition_rows = {row.is_acquisition for group in series for row in group.rows}
        identity_header = (
            "Run or Batch series"
            if len(acquisition_rows) > 1
            else "Run"
            if True in acquisition_rows
            else "Batch series"
        )
        headers += [identity_header, "B (G)", "T (K)"]
        headers.extend(col.header(tsv=True) for col in parameter_columns)
        if abscissa is not None:
            headers.append(abscissa[1])
        headers.extend(["reduced_chi2", "chi2"])
        if x_active:
            headers.append(self._panel._transformed_x_export_header(x_key))
        headers.extend(
            col.header(
                tsv=True, transformed_label=self._panel._transformed_y_export_header(col.name)
            )
            for col in transformed_columns
        )
        model_label = self._model_label()

        with open(path, "w", newline="", encoding="utf-8") as tsvfile:
            if model_label:
                tsvfile.write(f"# Model: {model_label}\n")
            for plot_series in series:
                tsvfile.writelines(recorded_fit_comments(plot_series.rows, "#"))
                for comment in execution_revision_comments(plot_series.name, plot_series.rows):
                    tsvfile.write(f"# {comment}\n")
            if x_active:
                tsvfile.write(f"# X transform: {self._panel._x_transform.expression_text}\n")
            for name in transformed_y:
                expression = self._panel._y_transform_for(name).expression_text
                tsvfile.write(f"# Y transform [{name}]: {expression}\n")
            if self._panel._global_params is not None:
                tsvfile.write("# Global fitting parameters:\n")
                for param in self._panel._global_params:
                    unit = self._panel._param_info(param.name).unit
                    label = f"{param.name} ({unit})" if unit else param.name
                    err = self._panel._global_param_uncertainties.get(param.name)
                    if err is not None:
                        tsvfile.write(f"#   {label} = {param.value:.6g} +/- {err:.6g}\n")
                    else:
                        tsvfile.write(f"#   {label} = {param.value:.6g}\n")

            active_series = next((group.name for group in series if group.is_active), "")
            tsvfile.writelines(
                ParameterExportData.trend_fit_tsv_comments(
                    self._panel,
                    x_key,
                    y_params,
                    self._panel._x_axis_display_label(x_key),
                    active_series,
                )
            )
            for plot_series in series:
                tsvfile.writelines(set_comments(plot_series.rows))
            writer = csv.writer(tsvfile, delimiter="\t")
            writer.writerow(headers)
            fmt = self._float_text
            for plot_series in series:
                rows = sorted(plot_series.rows, key=lambda r: self._panel._x_value(r, x_key))
                x_transformed = (
                    self._panel._apply_x_transform(
                        np.array([self._panel._x_value(r, x_key) for r in rows], dtype=float), None
                    )[0]
                    if x_active
                    else None
                )
                y_transformed = {
                    name: self._panel._series_y_arrays(rows, name) for name in transformed_y
                }
                roles = file_names[plot_series.group_id]
                for i, src in enumerate(rows):
                    record: list[str] = [plot_series.name] if multi else []
                    record += [src.identity, fmt(src.field), fmt(src.temperature)]
                    record.extend(
                        fmt(col.value(src)) if col.applies_to(roles) else ""
                        for col in parameter_columns
                    )
                    if abscissa_key is not None:
                        record.append(fmt(self._panel._x_value(src, abscissa_key)))
                    record += [fmt(src.reduced_chi_squared), fmt(src.chi_squared)]
                    if x_active:
                        record.append(fmt(x_transformed[i]))
                    for col in transformed_columns:
                        values, errors = y_transformed[col.name]
                        value = (errors if col.uncertainty else values)[i]
                        record.append(fmt(value) if col.applies_to(roles) else "")
                    writer.writerow(record)

    @staticmethod
    def _float_text(value: object) -> str:
        if value is None:
            return ""
        num = float(value)
        return "" if not np.isfinite(num) else f"{num:.6g}"

    def _model_label(self) -> str:
        """Return the first recorded model label, or empty for model-less rows."""
        for row in self._panel._rows:
            if row.model_name:
                return row.model_name
        return ""

    def _gle_x_label(self, x_key: str) -> str:
        if self._panel._x_transform.is_identity:
            return format_x_label_gle(x_key, self._panel._custom_x_labels(), self._panel._rows)
        return self._panel._transformed_x_export_header(x_key)

    def _gle_y_label(self, name: str) -> str:
        if self._panel._y_transform_for(name).is_identity:
            return self._panel._param_info(name).gle_label()
        return self._panel._transformed_y_export_header(name)

    def _warn_of_overlaid_series(self, export: str) -> None:
        series = self._panel._series_to_plot()
        if len(series) > 1:
            active = next((s.name for s in series if s.is_active), series[0].name)
            show_warning(
                self._panel,
                f"{export} — active series only",
                f"{export} currently writes only the active series ('{active}'). "
                "Overlaid series are not included — export each series separately, "
                "or use Export TSV, which includes all selected series.",
            )

    def export_figure(self) -> None:
        """Export the active series' trends as a matplotlib script, its data and the figure."""
        figure = self.trend_figure()
        if not figure.selected_params:
            show_warning(
                self._panel,
                "Export unavailable",
                "No trend is shown. Select a parameter and expand its plot to export it.",
            )
            return
        self._warn_of_overlaid_series("Figure export")
        run_figure_export(self._panel, default_name="fit_parameters", build=figure.build)

    def export_gle(self, output_format: str) -> None:
        if not self._panel._rows:
            return
        self._warn_of_overlaid_series("GLE export")
        run_gle_export(
            self._panel,
            dialog_title="Export to GLE",
            default_name="fit_parameters.gleplot",
            output_format=output_format,
            prepare=lambda: self.gle_snapshot().build,
        )

    def gle_snapshot(self):
        from asymmetry.gui.utils.parameter_gle import ParameterGleSnapshot

        names = set(self._panel._display_y_parameters()) | set(self._panel._model_fits)
        return self._snapshot(
            ParameterGleSnapshot,
            selected_params=tuple(self._panel._selected_y_parameters()),
            x_label=self._gle_x_label(self._panel._effective_x_key()),
            y_labels={n: self._gle_y_label(n) for n in self._panel._display_y_parameters()},
            legend_labels={n: self._panel._legend_param_label(n, gle=True) for n in names},
        )

    def trend_figure(self) -> TrendFigure:
        """Capture the plot of the active series. A collapsed plot is left out."""
        panel = self._panel
        if panel._plot_mode() == "Subplots":
            shown = [card.name for card in panel._card_stack.cards() if card.is_expanded()]
        else:
            shown = panel._selected_y_parameters()
        phase = panel._active_series_phase()
        return self._snapshot(
            TrendFigure,
            selected_params=tuple(shown),
            x_label=panel._transformed_x_axis_label(panel._effective_x_key()),
            y_labels={name: panel._transformed_y_axis_label(name) for name in shown},
            legend_labels={
                name: panel._param_info(name).latex_label(include_unit=False)
                if panel._y_transform_for(name).is_identity
                else panel._transformed_y_export_header(name)
                for name in shown
            },
            phase_color=phase.color if phase is not None else None,
        )

    def _snapshot(self, kind: type[_Snapshot], **shown) -> _Snapshot:
        """Copy the active series and plot options, adding an exporter's labels and parameters."""
        display = self._panel._display_y_parameters()
        x_key = self._panel._effective_x_key()
        active_group = self._panel._group_fit_results.get(self._panel._active_group_id)
        return kind(
            **shown,
            _rows=plot_file_rows(deepcopy(self._panel._rows), x_key),
            _model_fits=deepcopy(self._panel._model_fits),
            _x_transform=self._panel._x_transform,
            _y_transforms=dict(self._panel._y_transforms),
            _global_params=deepcopy(self._panel._global_params),
            _global_param_uncertainties=dict(self._panel._global_param_uncertainties),
            _angle_x_field=self._panel._angle_x_field,
            _angle_wrap_period=self._panel._angle_wrap_period,
            display_params=tuple(display),
            derived_params={p.name for p in self._panel._composite_parameters}
            | set(self._panel._knight_shift_names),
            x_key=x_key,
            x_unit=ParameterExportData._trend_x_axis_terms(
                self._panel, x_key, self._panel._x_axis_display_label(x_key)
            )[1],
            abscissa=self._panel._export_abscissa_column(),
            model_label=self._model_label(),
            series_name=active_group.group_name if active_group is not None else "",
            overlaid=len(self._panel._series_to_plot()) > 1,
            x_header=self._panel._transformed_x_export_header(x_key),
            y_headers={name: self._panel._transformed_y_export_header(name) for name in display},
            phase=self._panel._active_phase_decoration_for_axis(x_key),
            log_x=self._panel._log_x_check.isChecked(),
            log_y=frozenset(self._panel._log_y_params),
            show_components=self._panel._show_components_action.isChecked(),
            plot_mode=self._panel._plot_mode(),
            _plot_annotations=tuple(
                {k: deepcopy(v) for k, v in a.items() if k != "artist"}
                for a in self._panel._plot_annotations
            ),
        )

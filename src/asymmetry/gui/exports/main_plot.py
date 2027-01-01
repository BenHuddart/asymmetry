"""Figure, text and GLE exports of the main plot."""

from __future__ import annotations

from copy import deepcopy
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QFileDialog,
    QLabel,
    QMessageBox,
    QVBoxLayout,
)

from asymmetry.core.data.dataset import MuonDataset
from asymmetry.core.fourier.spectrum import reference_field_gauss
from asymmetry.core.transform.grouping import good_event_count
from asymmetry.gui.export_paths import default_export_path, remember_export_path
from asymmetry.gui.utils.curve_records import SINGLE_FIT_ID, displayed_curve_record
from asymmetry.gui.utils.figure_export import run_figure_export
from asymmetry.gui.utils.gle_export import run_gle_export
from asymmetry.gui.utils.plot_export import (
    dedup_export_token,
    safe_file_token,
    show_export_result_dialog,
)
from asymmetry.gui.utils.plot_export_data import PROJECTION_SUFFIXES, PlotExportData
from asymmetry.gui.utils.plot_figure import PlotFigure, PlotFigurePanel
from asymmetry.gui.widgets.rrf_controls import rrf_display_dataset, rrf_display_fit_curve

if TYPE_CHECKING:
    from asymmetry.gui.panels.plot_panel import PlotPanel


class MainPlotExports:
    """Capture and export what one plot panel shows."""

    def __init__(self, panel: PlotPanel) -> None:
        self._panel = panel

    def dataset_payloads(self, datasets: list[MuonDataset] | None = None) -> list[dict] | None:
        """Capture displayed results and resolved display metadata for export."""
        target_datasets = (
            list(datasets) if datasets is not None else list(self._panel._current_datasets)
        )
        if not target_datasets:
            return None

        payloads: list[dict] = []
        styles = self._panel._trace_styles(target_datasets)
        for dataset, style in zip(target_datasets, styles, strict=True):
            analysis = rrf_display_dataset(self._panel, self._panel.get_analysis_dataset(dataset))
            if analysis is None:
                continue

            grouping = None
            run = dataset.run
            if run is not None:
                grouping = dict(run.grouping)
            elif isinstance(dataset.metadata.get("grouping"), dict):
                grouping = dict(dataset.metadata["grouping"])

            run_metadata: dict[str, object] = {}
            if run is not None:
                run_metadata.update(run.metadata)
            run_metadata.update(dataset.metadata)
            if analysis.metadata.get("rrf_frame"):
                run_metadata.update(
                    {
                        key: value
                        for key, value in analysis.metadata.items()
                        if key.startswith("rrf_")
                    }
                )

            histogram_info: dict[str, object] | None = None
            if run is not None and run.histograms:
                histograms = list(run.histograms)
                h0 = histograms[0]
                total_events = float(np.sum([np.sum(h.counts) for h in histograms]))
                histogram_info = {
                    "count": len(histograms),
                    "n_bins": int(h0.n_bins),
                    "bin_width_us": float(h0.bin_width),
                    "t0_bins": [int(h.t0_bin) for h in histograms],
                    "events_total": total_events,
                }

                grouped_total = good_event_count(histograms, grouping)
                if grouped_total is not None and grouped_total > 0:
                    histogram_info["events_grouped"] = grouped_total

            is_frequency = (
                self._panel._is_frequency_plot_panel()
                or self._panel._is_frequency_domain_dataset(dataset)
            )
            fits = []
            for key, curve in self._panel._shown_fit_curves_for_dataset(dataset):
                t_fit, y_fit, fit_label = rrf_display_fit_curve(self._panel, curve, analysis)
                run_number, axis_key, fit_id = key
                components = self._panel._fit_components_by_key.get(key)
                if components is None and axis_key is None and fit_id == SINGLE_FIT_ID:
                    components = self._panel._fit_components_by_run.get(run_number)
                    if components is None and self._panel._fit_curve_run_number == run_number:
                        components = self._panel._fit_components
                fit = {
                    "id": fit_id,
                    "t": t_fit,
                    "y": self._panel._convert_frequency_values_for_display(y_fit, dataset),
                    "label": fit_label,
                    "metadata": (metadata := self._panel._fit_metadata_for_key(key)),
                    "record": displayed_curve_record(key, metadata, self._panel.saved_fit_record),
                    "components": [
                        {
                            "name": name,
                            "y": self._panel._convert_frequency_values_for_display(
                                rrf_display_fit_curve(self._panel, (t_fit, values, name), analysis)[
                                    1
                                ],
                                dataset,
                            ),
                        }
                        for name, values in components or ()
                    ],
                }
                if is_frequency:
                    fit["x_display"] = self._panel._convert_frequency_axis_for_display(
                        t_fit, dataset
                    )
                fits.append(fit)

            payload = {
                "run_number": dataset.run_number,
                "computation_revision": analysis.computation_revision,
                "effective_recipe": analysis.effective_recipe.publishable()
                if analysis.effective_recipe is not None
                else None,
                "label": self._panel._dataset_label_for(dataset),
                "style": style,
                "domain": "frequency" if is_frequency else "time",
                "data": {
                    "t": analysis.time,
                    "y": analysis.asymmetry,
                    "err": analysis.error,
                },
                "fits": fits,
                "grouping": grouping,
                "run_metadata": run_metadata,
                "histogram_info": histogram_info,
            }
            if analysis.metadata.get("grouped_time_domain"):
                group = analysis.metadata
                payload.update(
                    run_number=group["source_run_number"],
                    label=group["group_name"],
                    group_id=group["group_id"],
                    y_label=group["y_label"],
                    display_bunch_factor=group["grouped_time_domain_bunch_factor"],
                )
            if not is_frequency:
                payload["low_count"] = self._panel._low_count_mask_for_dataset(
                    analysis, source_dataset=dataset
                )

            # Frequency payloads mirror the on-screen spectrum: display-unit x
            # data and window, real axis labels, and the Fourier provenance the
            # sidecar header records. Read x_display, x_unit, and the
            # correlation flag from the same panel state the on-screen render
            # uses so the recorded unit can never disagree with the plotted x.
            if is_frequency:
                x_label, y_label = self._panel._axis_labels_for_dataset(dataset, None)
                # Per-dataset x transform: a shift-mode overlay exports each trace
                # shifted about its OWN reference, mirroring the on-screen render.
                payload["x_display"] = self._panel._convert_frequency_axis_for_display(
                    analysis.time, dataset
                )
                payload["x_label"] = x_label
                payload["y_label"] = y_label
                payload["x_unit"] = self._panel._current_frequency_x_unit
                payload["axis_mode"] = self._panel._frequency_axis_mode
                # A unit-area density exports on its displayed footing: y values,
                # errors, and fit/component curves all carry the same dν/dB
                # Jacobian the on-screen render applies, and the sidecar names
                # the column per the displayed unit (density_per_G etc.).
                if self._panel._is_unit_area_dataset(dataset):
                    payload["data"] = {
                        "t": analysis.time,
                        "y": self._panel._convert_frequency_values_for_display(
                            analysis.asymmetry, dataset
                        ),
                        "err": self._panel._convert_frequency_values_for_display(
                            analysis.error, dataset
                        ),
                    }
                    effective_unit = (
                        "mhz"
                        if self._panel._frequency_axis_is_correlation
                        else self._panel._frequency_field_unit()
                    )
                    payload["density_unit"] = effective_unit
                payload["is_correlation"] = bool(self._panel._frequency_axis_is_correlation)
                reference_gauss = reference_field_gauss(run, dataset)
                if self._panel.is_frequency_axis_relative_to_reference():
                    reference_mhz = self._panel._resolve_reference_mhz_for_dataset(dataset)
                    if reference_mhz is not None:
                        reference_gauss = reference_mhz / self._panel._mhz_per_gauss()
                if reference_gauss is not None:
                    payload["reference_field_gauss"] = float(reference_gauss)
                payload["fourier_metadata"] = {
                    key: dataset.metadata[key]
                    for key in sorted(dataset.metadata)
                    if key.startswith("fourier_")
                    and isinstance(dataset.metadata[key], (str, int, float, bool))
                }
            # Mirror the waterfall stack the current render actually drew: the
            # offset comes from the per-dataset draw record, never from the
            # checkbox, so a non-stacked view (single run, grouped subplots,
            # MaxEnt, vector "ALL") exports plain values even while the
            # Waterfall box is checked.
            if self._panel._waterfall_stacked:
                drawn_offset = self._panel._waterfall_drawn_offsets.get(id(dataset))
                if drawn_offset is not None:
                    payload["waterfall_offset"] = float(drawn_offset)
            payloads.append(payload)

        if not payloads:
            return None

        # Append annotations (shared across all datasets in this view)
        annotations = [
            {"x": ann["x"], "y": ann["y"], "text": ann["text"]} for ann in self._panel._annotations
        ]
        for p in payloads:
            p["annotations"] = annotations

        return payloads

    @staticmethod
    def _figure_size(series_count: int) -> tuple[float, float]:
        """Return a figure size that grows taller for crowded multi-series exports."""
        width = 6.0
        if series_count <= 1:
            return width, 4.2

        # Increase height with number of overlaid spectra while capping growth.
        # This keeps multi-series plots closer to square for readability.
        height = 4.2 + min(3.0, 0.55 * float(series_count - 1))
        height = max(height, width * 0.85)
        height = min(height, 7.2)
        return width, height

    def view_payloads(self) -> list[dict] | None:
        """Collect the shared GLE/text payloads, including vector projections."""
        payloads = self.dataset_payloads()
        if (
            payloads is None
            and self._panel._current_polarization_axis == "ALL"
            and self._panel._vector_subplot_datasets
        ):
            order = self._panel._projection_subplot_order(self._panel._vector_subplot_datasets)
            first_axis = order[0] if order else None
            payloads = self.dataset_payloads(
                self._panel._vector_subplot_datasets.get(first_axis, [])
            )
        return payloads

    def axis_groups(self) -> list[tuple[str | None, list[dict]]]:
        """Return ``(axis_key, payloads)`` groups covering every series in view.

        Projection subplots yield one entry each, because ``_current_datasets``
        holds only the first. Every other view yields one entry, keyed by its
        projection if it shows one.
        """
        if self._panel._vector_subplot_datasets:
            order = self._panel._projection_subplot_order(self._panel._vector_subplot_datasets)
            groups: list[tuple[str | None, list[dict]]] = []
            for axis_key in order:
                payloads = self.dataset_payloads(self._panel._vector_subplot_datasets[axis_key])
                if payloads:
                    groups.append((axis_key, payloads))
            if groups:
                return groups
        payloads = self.view_payloads()
        axis = self._panel._current_polarization_axis
        key = axis if axis in self._panel._displayed_projection_labels() else None
        return [(key, payloads)] if payloads else []

    def _prompt_text_options(self) -> tuple[str, bool] | None:
        """Ask for the data-only export content and x-range option.

        Returns ``(content, limit_to_range)`` where content is one of
        ``"data"`` / ``"data_fit"`` / ``"fit"``, or ``None`` if cancelled.
        """
        dialog = QDialog(self._panel)
        dialog.setWindowTitle("Export plotted data (text)")
        dialog.setModal(True)
        layout = QVBoxLayout(dialog)
        layout.addWidget(QLabel("Content to export:"))
        content_combo = QComboBox(dialog)
        content_combo.addItem("Data only", "data")
        content_combo.addItem("Data + fit", "data_fit")
        content_combo.addItem("Fit only", "fit")
        layout.addWidget(content_combo)
        range_box = QCheckBox("Limit to current x-range", dialog)
        range_box.setChecked(False)
        layout.addWidget(range_box)
        buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel,
            parent=dialog,
        )
        buttons.accepted.connect(dialog.accept)
        buttons.rejected.connect(dialog.reject)
        layout.addWidget(buttons)
        if dialog.exec() != QDialog.DialogCode.Accepted:
            return None
        return str(content_combo.currentData()), bool(range_box.isChecked())

    def _corrections_ready(self) -> bool:
        if not self._panel._has_mpl:
            return True
        datasets = (
            self._panel._current_datasets
            + self._panel._grouped_time_subplot_datasets
            + [
                dataset
                for group in self._panel._vector_subplot_datasets.values()
                for dataset in group
            ]
        )
        errors = {
            dataset.run_number: dataset.metadata["correction_error"]
            for dataset in datasets
            if dataset.metadata.get("correction_error") is not None
        }
        if not errors:
            return True
        QMessageBox.warning(
            self._panel,
            "Corrections incomplete",
            "\n".join(f"Run {run}: {reason}" for run, reason in errors.items()),
        )
        return False

    def export_text(self) -> None:
        """Export the visible data and fit curves as plain text."""
        if not self._corrections_ready():
            return
        axis_groups = self.axis_groups()
        if not axis_groups:
            QMessageBox.warning(
                self._panel,
                "Export unavailable",
                "No plotted data is available to export.",
            )
            return

        options = self._prompt_text_options()
        if options is None:
            return
        content, limit_to_range = options
        x_range = None
        if limit_to_range:
            x0 = float(self._panel._x_min.value())
            x1 = float(self._panel._x_max.value())
            if self._panel._is_frequency_plot_panel():
                x0 = self._panel._convert_frequency_control_value_to_axis_limit(x0)
                x1 = self._panel._convert_frequency_control_value_to_axis_limit(x1)
            x_range = (x0, x1)

        if content == "fit" and not any(p["fits"] for _, payloads in axis_groups for p in payloads):
            QMessageBox.warning(
                self._panel,
                "Nothing written",
                "No files were written because no fit is shown on the plot.",
            )
            return

        total_series = sum(len(payloads) for _, payloads in axis_groups)
        writer = self.context()

        if total_series == 1:
            axis_key, payloads = axis_groups[0]
            payload = payloads[0]
            token = safe_file_token(str(payload.get("label", "dataset")))
            path, _ = QFileDialog.getSaveFileName(
                self._panel,
                "Export plotted data (text)",
                default_export_path(f"{token}.dat"),
                "Data files (*.dat);;Text files (*.txt);;All files (*)",
            )
            if not path:
                return
            remember_export_path(path)
            base = Path(path).with_suffix("")
            written = writer.write_text_files(base, payload, content, x_range, axis_key=axis_key)
        else:
            directory = QFileDialog.getExistingDirectory(
                self._panel,
                "Export plotted data (text) — choose a folder",
                default_export_path(""),
            )
            if not directory:
                return
            remember_export_path(directory)
            export_dir = Path(directory)
            written = []
            used_tokens: set[str] = set()
            for axis_key, payloads in axis_groups:
                suffix = PROJECTION_SUFFIXES.get(axis_key)
                for i, payload in enumerate(payloads):
                    label = str(payload.get("label", f"dataset_{i}"))
                    name = f"{label}_{suffix}" if suffix else label
                    token = dedup_export_token(safe_file_token(name), used_tokens)
                    written.extend(
                        writer.write_text_files(
                            export_dir / token,
                            payload,
                            content,
                            x_range,
                            axis_key=axis_key,
                        )
                    )

        files_text = "\n".join(str(p) for p in written)
        show_export_result_dialog(
            self._panel,
            "Export Successful",
            f"Wrote {len(written)} text file(s).",
            files_text,
        )

    def _ready_payloads(self) -> list[dict] | None:
        """Return the payloads in view, or ``None`` after saying why there are none."""
        if not self._corrections_ready():
            return None
        payloads = self.view_payloads()
        if not payloads:
            QMessageBox.warning(
                self._panel,
                "Export unavailable",
                "No plotted data is available to export.",
            )
        return payloads or None

    def export_figure(self) -> None:
        """Export the visible plot as a matplotlib script, its data and the figure."""
        payloads = self._ready_payloads()
        if payloads is not None:
            # Captured before the dialogs, which let a queued update change the plot.
            run_figure_export(
                self._panel,
                default_name="asymmetry_plot",
                build=self.plot_figure(payloads).build,
            )

    def export_gle(self) -> None:
        """Export the visible curves as GLE with their plotted errors and bands."""
        payloads = self._ready_payloads()
        if payloads is None:
            return
        run_gle_export(
            self._panel,
            dialog_title="Export Plot(s) to GLE",
            default_name="asymmetry_plot.gleplot",
            output_format=self._panel._gle_format_combo.currentText().lower(),
            prepare=lambda: self.gle_snapshot(payloads).build,
        )

    def context(self) -> PlotExportData:
        return PlotExportData(
            self._panel._current_frequency_x_unit,
            self._panel._frequency_axis_mode,
            self._panel._frequency_axis_is_correlation,
            self._panel._is_frequency_plot_panel(),
            self._panel._active_reference_mhz(),
            self._panel._display_x_label(),
        )

    def _subplots(self, payloads: list[dict]) -> list[tuple[str | None, list[dict], str]]:
        """Return the key, payloads and title of each subplot in view."""
        if self._panel._grouped_time_subplot_datasets:
            return [
                (self._panel._grouped_subplot_axis_key(dataset), [payload], dataset.run_label)
                for dataset, payload in zip(
                    self._panel._grouped_time_subplot_datasets, payloads, strict=True
                )
            ]
        return [(key, group, "") for key, group in self.axis_groups()]

    def _view_size(self, subplots: int, payloads: list[dict]) -> tuple[float, float]:
        return (6.4, 2.8 * subplots) if subplots > 1 else self._figure_size(len(payloads))

    def _connected(self) -> bool:
        view = self._panel._time_view
        return bool(self._panel._connect_points and view and view.traces)

    def plot_figure(self, payloads: list[dict]) -> PlotFigure:
        """Capture the drawn axes: their limits, scales and text, with the data they show."""
        panels = []
        for key, group, title in self._subplots(payloads):
            ax = self._panel._subplot_axes_by_polarization.get(key, self._panel._ax)
            panels.append(
                PlotFigurePanel(
                    key,
                    deepcopy(group),
                    ax.get_xlim(),
                    ax.get_ylim(),
                    ax.get_yscale(),
                    ax.get_xlabel(),
                    ax.get_ylabel(),
                    title,
                    [
                        {name: note[name] for name in ("x", "y", "text")}
                        for note in self._panel._annotations
                        if note["text"].strip() and note.get("artist") in ax.texts
                    ],
                )
            )
        width, height = self._view_size(len(panels), payloads)
        return PlotFigure(
            **vars(self.context()),
            panels=tuple(panels),
            size=(width, round(height, 2)),
            connect_points=self._connected(),
        )

    def gle_snapshot(self, payloads):
        from asymmetry.gui.utils.plot_gle import PlotGleSnapshot

        axes = self._subplots(payloads)
        grouped_limits = {
            key: tuple(self._panel._subplot_axes_by_polarization[key].get_ylim())
            for key, _, title in axes
            if self._panel._grouped_time_subplot_datasets
        }
        context = self.context()
        return PlotGleSnapshot(
            context.frequency_unit,
            context.axis_mode,
            context.correlation,
            context.frequency_panel,
            context.reference_mhz,
            context.x_label,
            tuple(deepcopy(axes)),
            (float(self._panel._x_min.value()), float(self._panel._x_max.value())),
            grouped_limits
            or {
                key: self._panel._limits.held(self._panel._y_axis_id(key))
                or (float(self._panel._y_min.value()), float(self._panel._y_max.value()))
                for key, _, _ in axes
            },
            self._view_size(len(axes), payloads),
            len(axes) > 1,
            connect_points=self._connected(),
        )

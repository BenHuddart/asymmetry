"""What a parameter trend plot shows, captured for an exporter to draw on a worker."""

from __future__ import annotations

from dataclasses import dataclass
from functools import cached_property
from typing import Any

from asymmetry.core.fitting.component_stack import ComponentBand, stack_components
from asymmetry.gui.utils.parameter_export_data import (
    _PARAMETER_FIT_CURVE_SAMPLE_COUNT,
    ParameterExportData,
)


def series_color(index: int, override: str | None = None) -> str:
    """Named colour for exported curve *index*, or *override* when given.

    *override* is the active series' phase colour when the curve being
    coloured is that whole series' identity colour (a lone y-parameter, or one
    subplot per parameter) — mirroring the on-screen substitution in
    :meth:`FitParametersPanel._single_series_color`.
    """
    if override is not None:
        return override
    primary = ["black", "blue", "red"]
    fallback = ["green", "orange", "purple", "brown", "magenta", "cyan", "olive"]
    if index < len(primary):
        return primary[index]
    return fallback[(index - len(primary)) % len(fallback)]


def fit_overlay_color(index: int) -> str:
    colors = ["red", "green", "orange", "purple", "brown", "magenta", "cyan"]
    return colors[index % len(colors)]


def fit_overlay_label(base: str, index: int, total: int) -> str:
    suffix = "" if index == 0 else f" #{index + 1}"
    if total <= 1:
        suffix = ""
    return f"fit {base}{suffix}"


@dataclass(frozen=True)
class TrendSnapshot(ParameterExportData):
    phase: Any
    x_label: str
    y_labels: Any
    legend_labels: Any
    log_x: bool
    log_y: frozenset[str]
    show_components: bool
    plot_mode: str
    _plot_annotations: Any

    @property
    def plotted_params(self) -> tuple[str, ...]:
        """The parameters drawn: those selected, or else the first."""
        return self.selected_params or self.display_params[:1]

    @cached_property
    def sampled_ranges(self):
        curves = {}
        for name, fit in self._model_fits.items():
            if (
                not fit.active
                or fit.x_key != self.x_key
                or self._overlay_suppressed_for_transform(name)
            ):
                continue
            for fit_range in fit.ranges:
                self.check_cancelled()
                curves[id(fit_range)] = ParameterExportData._sample_fit_range_curve(
                    self, fit_range, fit.x_key
                )
        return curves

    def _sample_fit_range_curve(
        self, fit_range, x_key, num_points=_PARAMETER_FIT_CURVE_SAMPLE_COUNT
    ):
        return self.sampled_ranges[id(fit_range)]

    def component_bands(self, name: str, range_index: int, xs) -> list[ComponentBand]:
        """Return the stacked components of one sampled fit range."""
        fit_range = self._model_fits[name].ranges[range_index]
        coefficients = {p.name: p.value for p in fit_range.result.parameters}
        return stack_components(
            fit_range.model.evaluate_components(xs, additive_only=True, **coefficients)
        )

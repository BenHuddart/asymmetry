"""Parameter-trending panel: two-field σ(T) multi-series overlay.

Captures the real :class:`~asymmetry.gui.panels.fit_parameters_panel.
FitParametersPanel` with two synthetic σ(T) series at 400 G and 200 G.
Colour identifies the series, and the legend flags the active series.

No fit runs at capture time (``requires_fit = False``): the point is the overlay
itself, driven through the public :meth:`FitParametersPanel.select_series` API.
Referenced from ``parameter_trending.rst``.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence

import numpy as np
from PySide6.QtWidgets import QWidget

from ._base import Scenario, _process_events_for, register


def _sigma_of_t(plateau: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Deterministic σ(T): a low-T plateau collapsing to ~0 at Tc ≈ 107 K."""
    temperature = np.array([10.0, 30.0, 50.0, 70.0, 85.0, 95.0, 100.0, 105.0, 110.0, 120.0])
    tc = 107.0
    reduced = np.clip(1.0 - (temperature / tc) ** 2, 0.0, None)
    sigma = plateau * np.sqrt(reduced) + 0.06 * (temperature < tc)
    sigma_err = 0.02 * sigma + 0.005
    return temperature, sigma, sigma_err


class ParameterTrendingOverlayScenario(Scenario):
    name = "parameter_trending_overlay"
    description = (
        "Fit Parameters trending panel: σ(T) at 400 G and 200 G overlaid as two "
        "colour-coded series with a legend."
    )
    size = (1240, 760)
    requires_fit = False

    def build(self) -> QWidget:
        from asymmetry.gui.panels.fit_parameters_panel import FitParametersPanel

        series_specs = [
            ("bscco-400", "σ(T) — 400 G", 400.0, 1.16),
            ("bscco-200", "σ(T) — 200 G", 200.0, 0.91),
        ]
        series_payload = []
        for batch_id, name, field, plateau in series_specs:
            temperature, sigma, sigma_err = _sigma_of_t(plateau)
            row_dicts = [
                {
                    "run_number": 1200 + int(field) + i,
                    "run_label": f"{temp:.0f} K",
                    "field": field,
                    "temperature": float(temp),
                    "values": {"sigma": float(sigma[i])},
                    "errors": {"sigma": float(sigma_err[i])},
                }
                for i, temp in enumerate(temperature)
            ]
            series_payload.append((batch_id, name, row_dicts))

        panel = FitParametersPanel()
        panel.load_representation_series(series_payload, select_id="bscco-400")
        # Public overlay API — the equivalent of Shift-clicking the second pill.
        panel.select_series(["bscco-400", "bscco-200"])
        _process_events_for(milliseconds=80)
        return panel

    def settle(self, widget: QWidget) -> None:
        _process_events_for(milliseconds=200)
        widget._refresh_plot()
        _process_events_for(milliseconds=200)


def _build_narrow_scan_inspector(
    *,
    series_count: int,
    temp_step: int,
    runs_per_series: int,
    field_step: float,
    id_prefix: str,
    model_name: str,
    row_values: Callable[[int, int], tuple[dict[str, float], dict[str, float]]],
    overlay_params: Sequence[str] = (),
) -> QWidget:
    """Build a default-width Parameters inspector populated with synthetic temperature scans."""
    from asymmetry.gui.panels.fit_parameters_panel import FitParametersPanel
    from asymmetry.gui.styles import tokens
    from asymmetry.gui.widgets.inspector_page import inspector_scroll_area

    entries = []
    shorts = {}
    models = {}
    ranges = {}
    run_ranges = {}
    sections = []
    series_ids: list[str] = []
    for idx in range(series_count):
        temp = 100 + idx * temp_step
        first_run = 2001 + idx * runs_per_series
        bid = f"{id_prefix}-{idx}"
        series_ids.append(bid)
        rows = []
        for offset in range(runs_per_series):
            values, errors = row_values(idx, offset)
            rows.append(
                {
                    "run_number": first_run + offset,
                    "run_label": str(first_run + offset),
                    "field": float(offset * field_step),
                    "temperature": float(temp),
                    "values": values,
                    "errors": errors,
                }
            )
        scan_name = f"Scan {temp} K"
        entries.append((bid, f"{model_name} · 0–10 µs · {scan_name}", rows))
        shorts[bid] = scan_name
        models[bid] = model_name
        ranges[bid] = "0–10 µs"
        run_ranges[bid] = f"{first_run}–{first_run + runs_per_series - 1}"
        sections.append((scan_name, tokens.GROUP_HEADER_BG, [bid], None))

    panel = FitParametersPanel()
    panel.load_representation_series(
        entries,
        short_names_by_id=shorts,
        model_names_by_id=models,
        fit_ranges_by_id=ranges,
        run_ranges_by_id=run_ranges,
        sections=sections,
        select_id=series_ids[0],
    )
    if overlay_params:
        panel._overlay_button.setChecked(True)
        for name in overlay_params:
            panel._y_chips[name].setChecked(True)
        panel.select_series(series_ids)
    _process_events_for(milliseconds=80)
    return inspector_scroll_area(panel)


class ParameterTrendingNarrowStripScenario(Scenario):
    name = "parameter_trending_narrow_strip"
    description = (
        "Default-width Parameters inspector showing 13 series in a single "
        "horizontally scrollable chip row, and y choices wrapping above the actions and plot."
    )
    size = (340, 560)
    requires_fit = False

    def build(self) -> QWidget:
        return _build_narrow_scan_inspector(
            series_count=13,
            temp_step=20,
            runs_per_series=3,
            field_step=10.0,
            id_prefix="scan",
            model_name="Oscillatory * Exponential + Constant",
            row_values=lambda idx, offset: (
                {
                    "Lambda": 0.15 + 0.05 * offset + 0.02 * idx,
                    "A_1": 18.2 - 0.1 * offset,
                    "frequency": 5.5 - 0.1 * offset - 0.2 * idx,
                    "phase": 0.02 * offset,
                    "A_bg": 0.3 + 0.01 * offset,
                },
                {"Lambda": 0.01, "A_1": 0.1, "frequency": 0.02, "phase": 0.01, "A_bg": 0.02},
            ),
        )

    def settle(self, widget: QWidget) -> None:
        _process_events_for(milliseconds=200)
        panel = widget.widget()
        panel._refresh_plot()
        _process_events_for(milliseconds=200)


class ParameterTrendingOverlayFactoredScenario(Scenario):
    name = "parameter_trending_overlay_factored"
    description = (
        "Default-width Parameters inspector in Overlay mode with four long-named "
        "series and two parameters showing the factored colour-and-shape legend strip."
    )
    size = (340, 560)
    requires_fit = False

    def build(self) -> QWidget:
        return _build_narrow_scan_inspector(
            series_count=4,
            temp_step=60,
            runs_per_series=4,
            field_step=15.0,
            id_prefix="overlay-scan",
            model_name="Stretched Exponential + Constant",
            row_values=lambda idx, offset: (
                {
                    "Lambda": 0.25 + 0.08 * idx + 0.05 * offset,
                    "beta": 0.85 + 0.14 * idx + 0.06 * offset,
                },
                {"Lambda": 0.015, "beta": 0.025},
            ),
            overlay_params=("Lambda", "beta"),
        )

    def settle(self, widget: QWidget) -> None:
        _process_events_for(milliseconds=200)
        panel = widget.widget()
        panel._refresh_plot()
        _process_events_for(milliseconds=200)


register(ParameterTrendingOverlayScenario())
register(ParameterTrendingNarrowStripScenario())
register(ParameterTrendingOverlayFactoredScenario())

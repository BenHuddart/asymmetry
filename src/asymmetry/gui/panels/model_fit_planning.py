"""Measurement-planning and model-comparison helpers for ``ModelFitDialog``.

Builds the optional **Suggest next point** and **Compare against** controls
and formats their display outputs without coupling them to the core fit-range
editor or parameter-table workflow.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass

import numpy as np
from PySide6.QtCore import Qt
from PySide6.QtGui import QDoubleValidator
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPushButton,
    QWidget,
)

from asymmetry.core.fitting.experiment_design import (
    NextPointSuggestion,
    SuggestionCalibration,
    aic_weights,
    cost_weighted_utility,
)
from asymmetry.core.fitting.parameter_models import ParameterCompositeModel
from asymmetry.core.fitting.parameters import ParameterSet
from asymmetry.gui.styles import tokens
from asymmetry.gui.styles.typography import footer_font
from asymmetry.gui.styles.widgets import info_html, make_section, warning_html
from asymmetry.gui.widgets.axis_limits import FloatLimitField


@dataclass(frozen=True)
class SuggestSectionWidgets:
    """Widgets created for the optional Suggest next point / Compare against block."""

    section: QWidget
    disabled_hint: QLabel
    target_combo: QComboBox
    goal_edit: QLineEdit
    min_field: FloatLimitField
    max_field: FloatLimitField
    typical_run_edit: QLineEdit
    rate_edit: QLineEdit
    cost_weight_check: QCheckBox
    cost_count_time_edit: QLineEdit
    cost_up_rate_edit: QLineEdit
    cost_down_rate_edit: QLineEdit
    cost_current_x_edit: QLineEdit
    suggest_btn: QPushButton
    result_label: QLabel
    warning_label: QLabel
    compare_model_combo: QComboBox
    compare_edit_btn: QPushButton
    compare_fit_btn: QPushButton
    compare_candidates_label: QLabel
    discrimination_result_label: QLabel


def build_suggest_section(
    parent: QWidget,
    *,
    x_min_data: float,
    x_max_data: float,
    on_target_changed: Callable[..., None],
    on_conversion_changed: Callable[..., None],
    on_cost_weight_toggled: Callable[[bool], None],
    on_cost_field_changed: Callable[..., None],
    on_suggest_clicked: Callable[[], None],
    on_compare_model_changed: Callable[..., None],
    on_compare_edit_clicked: Callable[[], None],
    on_compare_fit_clicked: Callable[[], None],
) -> SuggestSectionWidgets:
    """Build the "Suggest next point" and "Compare against" controls."""
    section, layout = make_section("Suggest next point")

    disabled_hint = QLabel("")
    disabled_hint.setFont(footer_font())
    disabled_hint.setWordWrap(True)
    disabled_hint.setStyleSheet(f"color: {tokens.TEXT_MUTED};")
    layout.addWidget(disabled_hint)

    target_row = QHBoxLayout()
    target_row.addWidget(QLabel("Target:"))
    target_combo = QComboBox()
    target_combo.setToolTip(
        "The parameter to minimise the posterior uncertainty of (c-optimal), "
        "or the whole covariance ellipsoid (D-optimal, all parameters)."
    )
    target_combo.currentIndexChanged.connect(on_target_changed)
    target_row.addWidget(target_combo, 1)
    layout.addLayout(target_row)

    goal_row = QHBoxLayout()
    goal_row.addWidget(QLabel("Precision goal:"))
    goal_edit = QLineEdit()
    goal_edit.setPlaceholderText("e.g. 0.1")
    goal_edit.setValidator(QDoubleValidator(0.0, 1.0e12, 12, parent))
    goal_edit.setToolTip(
        "Optional target sigma for the selected parameter (same units). "
        "Solves for the event-count factor needed at the suggested x; "
        "only meaningful for a single-parameter (c-optimal) target."
    )
    goal_row.addWidget(goal_edit, 1)
    layout.addLayout(goal_row)

    range_row = QHBoxLayout()
    range_row.addWidget(QLabel("Candidate range:"))
    # Seeded from the measured x span, which is fixed for the dialog's
    # lifetime (the series is passed at construction) — users widen it to
    # allow extrapolated suggestions.
    min_field = FloatLimitField(x_min_data, value_range=(-1e12, 1e12), decimals=6)
    max_field = FloatLimitField(x_max_data, value_range=(-1e12, 1e12), decimals=6)
    range_row.addWidget(min_field)
    range_row.addWidget(QLabel("–"))
    range_row.addWidget(max_field)
    range_row.addStretch()
    layout.addLayout(range_row)

    rate_row = QHBoxLayout()
    rate_row.addWidget(QLabel("Typical run (Mevents):"))
    typical_run_edit = QLineEdit()
    typical_run_edit.setPlaceholderText("optional")
    typical_run_edit.setValidator(QDoubleValidator(0.0, 1.0e12, 6, parent))
    typical_run_edit.setToolTip(
        "Display-only: your instrument's typical run size, used to convert "
        "the events factor into an approximate Mevents figure."
    )
    typical_run_edit.textChanged.connect(on_conversion_changed)
    rate_row.addWidget(typical_run_edit)
    rate_row.addWidget(QLabel("Rate (Mevents/h):"))
    rate_edit = QLineEdit()
    rate_edit.setPlaceholderText("optional")
    rate_edit.setValidator(QDoubleValidator(0.0, 1.0e12, 6, parent))
    rate_edit.setToolTip(
        "Display-only: your instrument's count rate, used to additionally "
        "show an equivalent counting time. Never affects the computation."
    )
    rate_edit.textChanged.connect(on_conversion_changed)
    rate_row.addWidget(rate_edit)
    layout.addLayout(rate_row)

    cost_weight_check = QCheckBox("Weight by measurement cost")
    cost_weight_check.setToolTip(
        "Weight the displayed utility curve(s) by a crude movement/counting "
        "cost model (TAS-AI's IG^0.7 / time): utility**0.7 / (count_time + "
        "move_time(x)). Recomputes best_x as the argmax of the weighted "
        "curve; the analytic post-sigma/events figures still refer to the "
        "unweighted point, so they are dropped from the result line when "
        "the weighted peak differs."
    )
    cost_weight_check.toggled.connect(on_cost_weight_toggled)
    layout.addWidget(cost_weight_check)

    cost_row = QHBoxLayout()
    cost_row.addWidget(QLabel("Count time/pt (h):"))
    cost_count_time_edit = QLineEdit()
    cost_count_time_edit.setValidator(QDoubleValidator(0.0, 1.0e12, 6, parent))
    cost_count_time_edit.setPlaceholderText("e.g. 2")
    cost_row.addWidget(cost_count_time_edit)
    cost_row.addWidget(QLabel("Move up (h/+1x):"))
    cost_up_rate_edit = QLineEdit()
    cost_up_rate_edit.setValidator(QDoubleValidator(0.0, 1.0e12, 6, parent))
    cost_up_rate_edit.setPlaceholderText("e.g. 0.1")
    cost_row.addWidget(cost_up_rate_edit)
    cost_row.addWidget(QLabel("Move down (h/-1x):"))
    cost_down_rate_edit = QLineEdit()
    cost_down_rate_edit.setValidator(QDoubleValidator(0.0, 1.0e12, 6, parent))
    cost_down_rate_edit.setPlaceholderText("e.g. 0.1")
    cost_row.addWidget(cost_down_rate_edit)
    cost_row.addWidget(QLabel("Current x:"))
    cost_current_x_edit = QLineEdit()
    cost_current_x_edit.setValidator(QDoubleValidator(-1.0e12, 1.0e12, 6, parent))
    cost_row.addWidget(cost_current_x_edit)
    layout.addLayout(cost_row)
    for edit in (
        cost_count_time_edit,
        cost_up_rate_edit,
        cost_down_rate_edit,
        cost_current_x_edit,
    ):
        edit.textChanged.connect(on_cost_field_changed)

    button_row = QHBoxLayout()
    suggest_btn = QPushButton("Suggest")
    suggest_btn.clicked.connect(on_suggest_clicked)
    button_row.addWidget(suggest_btn)
    button_row.addStretch()
    layout.addLayout(button_row)

    result_label = QLabel("")
    result_label.setTextFormat(Qt.TextFormat.RichText)
    result_label.setWordWrap(True)
    layout.addWidget(result_label)

    warning_label = QLabel("")
    warning_label.setTextFormat(Qt.TextFormat.RichText)
    warning_label.setWordWrap(True)
    warning_label.setVisible(False)
    layout.addWidget(warning_label)

    compare_section, compare_layout = make_section("Compare against")
    layout.addWidget(compare_section)

    compare_row = QHBoxLayout()
    compare_row.addWidget(QLabel("Model:"))
    compare_model_combo = QComboBox()
    compare_model_combo.setToolTip(
        "Quick-pick a single alternative component, or use Edit… to build a "
        "composite model the same way the primary model is built."
    )
    compare_model_combo.currentIndexChanged.connect(on_compare_model_changed)
    compare_row.addWidget(compare_model_combo, 1)
    compare_edit_btn = QPushButton("Edit…")
    compare_edit_btn.setToolTip(
        "Open the same model-builder dialog used for the primary model to "
        "compose the alternative candidate."
    )
    compare_edit_btn.clicked.connect(on_compare_edit_clicked)
    compare_row.addWidget(compare_edit_btn)
    compare_layout.addLayout(compare_row)

    compare_button_row = QHBoxLayout()
    compare_fit_btn = QPushButton("Fit && compare")
    compare_fit_btn.setToolTip(
        "Fit the alternative model over the same masked data as the active "
        "range's fit, off-thread, and add it to the candidate list below."
    )
    compare_fit_btn.clicked.connect(on_compare_fit_clicked)
    compare_button_row.addWidget(compare_fit_btn)
    compare_button_row.addStretch()
    compare_layout.addLayout(compare_button_row)

    compare_candidates_label = QLabel("")
    compare_candidates_label.setTextFormat(Qt.TextFormat.RichText)
    compare_candidates_label.setWordWrap(True)
    compare_layout.addWidget(compare_candidates_label)

    discrimination_result_label = QLabel("")
    discrimination_result_label.setTextFormat(Qt.TextFormat.RichText)
    discrimination_result_label.setWordWrap(True)
    compare_layout.addWidget(discrimination_result_label)

    return SuggestSectionWidgets(
        section=section,
        disabled_hint=disabled_hint,
        target_combo=target_combo,
        goal_edit=goal_edit,
        min_field=min_field,
        max_field=max_field,
        typical_run_edit=typical_run_edit,
        rate_edit=rate_edit,
        cost_weight_check=cost_weight_check,
        cost_count_time_edit=cost_count_time_edit,
        cost_up_rate_edit=cost_up_rate_edit,
        cost_down_rate_edit=cost_down_rate_edit,
        cost_current_x_edit=cost_current_x_edit,
        suggest_btn=suggest_btn,
        result_label=result_label,
        warning_label=warning_label,
        compare_model_combo=compare_model_combo,
        compare_edit_btn=compare_edit_btn,
        compare_fit_btn=compare_fit_btn,
        compare_candidates_label=compare_candidates_label,
        discrimination_result_label=discrimination_result_label,
    )


def parse_cost_model(
    *,
    enabled: bool,
    count_time_text: str,
    up_rate_text: str,
    down_rate_text: str,
    current_x_text: str,
) -> tuple[float, float, float, float] | None:
    """Return ``(count_time, up_rate, down_rate, x_current)`` when valid and enabled.

    Validation stays at this UI boundary: ``count_time > 0``, ``rates >= 0``,
    ``x_current`` finite. Incomplete or invalid text returns ``None`` so the
    caller leaves the utility curve unweighted.
    """
    if not enabled:
        return None
    try:
        count_time = float(count_time_text)
        up_rate = float(up_rate_text)
        down_rate = float(down_rate_text)
        x_current = float(current_x_text)
    except ValueError:
        return None
    if not (
        np.isfinite(count_time)
        and np.isfinite(up_rate)
        and np.isfinite(down_rate)
        and np.isfinite(x_current)
    ):
        return None
    if count_time <= 0.0 or up_rate < 0.0 or down_rate < 0.0:
        return None
    return count_time, up_rate, down_rate, x_current


def weighted_display_curve(
    suggestion: NextPointSuggestion,
    cost: tuple[float, float, float, float] | None,
) -> tuple[np.ndarray, float, bool]:
    """Return ``(utility_for_display, best_x_for_display, cost_weighted)``."""
    if cost is None or suggestion.x_candidates.size == 0:
        return suggestion.utility, suggestion.best_x, False
    count_time, up_rate, down_rate, x_current = cost
    weighted = cost_weighted_utility(
        suggestion.x_candidates,
        suggestion.utility,
        x_current,
        count_time=count_time,
        up_rate=up_rate,
        down_rate=down_rate,
    )
    if not np.any(np.isfinite(weighted)):
        return suggestion.utility, suggestion.best_x, False
    best_idx = int(np.nanargmax(weighted))
    return weighted, float(suggestion.x_candidates[best_idx]), True


def format_suggest_conversion_line(
    events_factor: float | None,
    typical_text: str,
    rate_text: str,
) -> str:
    """Format the display-only ``≈ N Mevents`` / ``≈ N h`` tail."""
    if events_factor is None:
        return ""
    typical_stripped = typical_text.strip()
    if not typical_stripped:
        return ""
    try:
        typical = float(typical_stripped)
    except ValueError:
        return ""
    if not np.isfinite(typical) or typical <= 0.0:
        return ""
    mevents = events_factor * typical
    line = f"≈ {mevents:.3g} Mevents"
    rate_stripped = rate_text.strip()
    if rate_stripped:
        try:
            rate = float(rate_stripped)
        except ValueError:
            rate = float("nan")
        if np.isfinite(rate) and rate > 0.0:
            line += f" ≈ {mevents / rate:.3g} h"
    return line


def format_suggest_result(
    suggestion: NextPointSuggestion,
    *,
    display_x: float,
    weighted: bool,
    calibration: SuggestionCalibration | None,
    calibrating: bool,
    conversion: str,
) -> tuple[str, list[str]]:
    """Return ``(result_html, warnings)`` for the current suggestion state."""
    if not np.isfinite(suggestion.best_x):
        return (
            info_html("No informative candidate found in this range."),
            list(suggestion.warnings),
        )

    # Analytic post-sigma/events figures describe suggestion.best_x; drop them
    # whenever cost-weighting moves the peak elsewhere.
    moved = weighted and not np.isclose(display_x, suggestion.best_x)
    parts = [f"Measure at x = {display_x:.4g}"]

    if suggestion.target is not None and not moved:
        if suggestion.target_unreachable:
            floor = suggestion.floor_sigma
            floor_text = f" (floor sigma({suggestion.target}) ~ {floor:.3g})" if floor else ""
            parts.append(
                f"the precision goal cannot be reached with a single new point{floor_text}"
            )
        elif suggestion.events_factor_to_target is not None:
            parts.append(
                f"× {suggestion.events_factor_to_target:.2g} of a typical run's statistics"
            )

        if calibrating:
            parts.append("calibrating…")
        elif calibration is not None and np.isfinite(calibration.realized_post_sigma):
            parts.append(
                f"→ σ({suggestion.target}) ≈ {calibration.realized_post_sigma:.3g} (MC-calibrated)"
            )
        elif suggestion.predicted_post_sigma is not None:
            parts.append(
                f"→ σ({suggestion.target}) ≈ {suggestion.predicted_post_sigma:.3g} (approximate)"
            )

    if not moved and conversion:
        parts.append(conversion)

    if weighted:
        parts.append("(cost-weighted)")

    warnings = list(suggestion.warnings)
    if calibration is not None:
        warnings.extend(calibration.warnings)
    return " ".join(parts), warnings


def format_compare_candidates(
    leader_expr: str,
    leader_chi2: float,
    leader_n_free: int,
    candidates: Sequence[tuple[ParameterCompositeModel, ParameterSet, float, int]],
) -> str:
    """Format the AIC-weighted comparison lines for the fitted alternatives."""
    if not candidates:
        return ""
    chi2s = [leader_chi2] + [c[2] for c in candidates]
    n_frees = [leader_n_free] + [c[3] for c in candidates]
    weights = aic_weights(chi2s, n_frees)
    leader_weight = weights[0] if weights else 0.0

    lines = [f"Leader ({leader_expr}): weight {leader_weight:.3g}"]
    for (model, _params, _chi2, _n_free), weight in zip(candidates, weights[1:], strict=True):
        ratio = leader_weight / weight if weight > 0.0 else float("inf")
        decisive = " — decisive" if ratio > 100.0 else ""
        lines.append(
            f"{model.component_expression_string()}: weight {weight:.3g} "
            f"/ ratio {ratio:.3g} vs leader{decisive}"
        )
    return "<br>".join(lines)


def format_discrimination_result(
    suggestion: NextPointSuggestion,
    *,
    display_x: float,
    weighted: bool,
) -> str:
    """Format the model-discrimination result line (plus any warnings)."""
    if not np.isfinite(suggestion.best_x):
        text = "; ".join(suggestion.warnings) or "No discriminating point found in this range."
        return info_html(text)

    parts = [f"Best discriminating point: x = {display_x:.4g}"]
    if weighted:
        parts.append("(cost-weighted)")
    text = " ".join(parts)
    if suggestion.warnings:
        text += "<br>" + warning_html(" ".join(suggestion.warnings))
    return text

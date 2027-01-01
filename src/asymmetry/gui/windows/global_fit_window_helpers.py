"""Pure helpers for the Global Parameter Fit results window.

Split out of ``global_parameter_fit_window.py`` to keep the (large) window
module focused on Qt wiring. Everything here is widget-free except
:class:`CorrelationMatrixDialog`, a small self-contained dialog, so the value
formatting and table-export builders can be unit-tested without a window.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
from PySide6.QtCore import Qt
from PySide6.QtGui import QColor
from PySide6.QtWidgets import (
    QDialog,
    QHeaderView,
    QPushButton,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
)

from asymmetry.core.fitting.parameter_models import CrossGroupFitResult
from asymmetry.core.fitting.parameters import get_param_info
from asymmetry.gui.styles import tokens
from asymmetry.gui.utils.formatting import format_fit_statistic, resolve_model_param_info

__all__ = [
    "format_value_with_error",
    "uncertainty_trust_flag",
    "build_global_table_rows",
    "global_table_tsv",
    "global_table_csv",
    "global_table_latex",
    "fit_quality_html",
    "CorrelationMatrixDialog",
]

#: Absolute floor for the uncertainty trust flag — guards ``err > 3×|value|``
#: when ``value`` is ~0. Mirrors the window's live-table threshold so the export
#: "flag" column and the on-screen warning colour use one definition.
_UNCERTAINTY_FLAG_ABS_FLOOR = 1e-300


def uncertainty_trust_flag(value: float, err: float | None) -> str:
    """Return ``"degenerate"`` when *err* signals an unconstrained parameter, else ``""``.

    Flagged when the uncertainty is present but non-finite, or exceeds
    ``max(3×|value|, _UNCERTAINTY_FLAG_ABS_FLOOR)`` — the error bar is bigger than
    (three times) the value, so the fit did not pin the parameter down. ``None``
    (fixed / no covariance) is not flagged.
    """
    if err is None:
        return ""
    try:
        e = float(err)
        v = float(value)
    except (TypeError, ValueError):
        return ""
    if not math.isfinite(e):
        return "degenerate"
    threshold = max(3.0 * abs(v), _UNCERTAINTY_FLAG_ABS_FLOOR)
    return "degenerate" if e > threshold else ""


def format_value_with_error(value: float, err: float | None) -> str:
    """Format ``value(err)`` with the uncertainty rounded to 1–2 sig figs.

    The convention (matching Wu et al. Table I, and the wider μSR literature):
    the value is rounded to the same decimal place as the last significant
    digit of the uncertainty, and the uncertainty is written in parentheses as
    that many digits *in units of the last decimal place*. Examples::

        (63.4, 2.1)      -> "63(2)"
        (0.0674, 0.0031) -> "0.067(3)"      (leading digit ≥ 2 → one sig fig)
        (1.23, 0.012)    -> "1.230(12)"     (leading digit 1 → two sig figs)
        (5.0, 0.0)       -> "5"             (no/degenerate error → plain value)
        (5.0, nan)       -> "5"

    The uncertainty is rounded to one significant figure, except when its
    leading digit is 1 (two significant figures) — the standard PDG rule.
    When *err* is non-finite or non-positive the plain value is returned
    (formatted with a compact ``%g``). When *value* is non-finite it is
    rendered as ``"nan"``/``"inf"`` verbatim.
    """
    try:
        v = float(value)
    except (TypeError, ValueError):
        return "nan"
    if not math.isfinite(v):
        return f"{v:g}"

    if err is None:
        return f"{v:g}"
    try:
        e = float(err)
    except (TypeError, ValueError):
        return f"{v:g}"
    if not math.isfinite(e) or e <= 0.0:
        return f"{v:g}"

    # Determine the exponent of the leading digit of the error.
    exp = math.floor(math.log10(e))
    # Two significant figures when the leading digit is 1 (e.g. 1.2 -> "12"),
    # else one significant figure — the standard PDG rounding rule.
    lead = e / (10.0**exp)
    sig = 2 if lead < 2.0 else 1
    # Decimal place of the last kept error digit.
    last_place = exp - (sig - 1)

    # Round the error to that place and express its digits.
    factor = 10.0**last_place
    err_rounded = round(e / factor) * factor
    # Rounding can bump the leading digit up an order (e.g. 9.6 -> 10); recompute.
    if err_rounded > 0:
        exp2 = math.floor(math.log10(err_rounded))
        lead2 = err_rounded / (10.0**exp2)
        sig2 = 2 if lead2 < 2.0 else 1
        last_place = exp2 - (sig2 - 1)
        factor = 10.0**last_place

    err_digits = int(round(err_rounded / factor))
    value_rounded = round(v / factor) * factor

    if last_place >= 0:
        # Integer-scale uncertainty: no decimals in the value.
        value_text = f"{value_rounded:.0f}"
    else:
        decimals = -last_place
        value_text = f"{value_rounded:.{decimals}f}"

    return f"{value_text}({err_digits})"


def build_global_table_rows(result, model: Any = None) -> list[dict[str, object]]:
    """Return the ordered rows backing the global-params table & exports.

    Each row is ``{name, symbol, unit, value, err, fixed}``: ``symbol`` is the
    unicode label (unit stripped — the unit lives in its own column), ``value``
    a float, ``err`` a float or ``None`` (``None`` for fixed params). Shared
    global parameters come first, then fixed ones (flagged ``fixed=True``).
    """
    rows: list[dict[str, object]] = []
    if result is None:
        return rows
    for p in result.global_parameters:
        info = resolve_model_param_info(model, p.name)
        unit = "" if info.unit in (None, "dimensionless") else info.unit
        err = result.global_uncertainties.get(p.name)
        rows.append(
            {
                "name": p.name,
                "symbol": info.unicode_label(include_unit=False),
                "unit": unit,
                "value": float(p.value),
                "err": (float(err) if err is not None and np.isfinite(err) and err >= 0 else None),
                "fixed": False,
            }
        )
    for p in result.fixed_parameters:
        info = resolve_model_param_info(model, p.name)
        unit = "" if info.unit in (None, "dimensionless") else info.unit
        rows.append(
            {
                "name": p.name,
                "symbol": info.unicode_label(include_unit=False),
                "unit": unit,
                "value": float(p.value),
                "err": None,
                "fixed": True,
            }
        )
    return rows


def global_table_tsv(result, model: Any = None) -> str:
    """Tab-separated global-parameter table (with header) for the clipboard.

    Alongside the raw ``Value``/``Uncertainty`` columns the export carries a
    combined ``Value(err)`` column (:func:`format_value_with_error`, paper-style)
    and a ``Flag`` column (:func:`uncertainty_trust_flag`) so a degenerate error
    bar is visible in a copied/pasted table, not just on screen.
    """
    lines = ["Parameter\tValue\tUncertainty\tValue(err)\tFlag\tUnits"]
    for row in build_global_table_rows(result, model=model):
        name = str(row["symbol"])
        if row["fixed"]:
            name = f"{name} (fixed)"
        value = f"{float(row['value']):.6g}"
        err = row["err"]
        err_text = "" if err is None else f"{float(err):.3g}"
        combined = format_value_with_error(float(row["value"]), err)
        flag = uncertainty_trust_flag(float(row["value"]), err)
        unit = str(row["unit"])
        lines.append(f"{name}\t{value}\t{err_text}\t{combined}\t{flag}\t{unit}")
    return "\n".join(lines) + "\n"


def global_table_csv(result, model: Any = None) -> str:
    """Comma-separated global-parameter table (with header) for CSV export.

    Adds a combined ``Value(err)`` column (:func:`format_value_with_error`) and a
    ``Flag`` column (:func:`uncertainty_trust_flag`) alongside the raw
    ``Value``/``Uncertainty`` columns.
    """
    import csv
    import io

    buf = io.StringIO()
    writer = csv.writer(buf)
    writer.writerow(["Parameter", "Value", "Uncertainty", "Value(err)", "Flag", "Units"])
    for row in build_global_table_rows(result, model=model):
        name = str(row["name"])
        if row["fixed"]:
            name = f"{name} (fixed)"
        err = row["err"]
        combined = format_value_with_error(float(row["value"]), err)
        flag = uncertainty_trust_flag(float(row["value"]), err)
        writer.writerow(
            [
                name,
                f"{float(row['value']):.8g}",
                "" if err is None else f"{float(err):.6g}",
                combined,
                flag,
                str(row["unit"]),
            ]
        )
    return buf.getvalue()


def global_table_latex(result, *, parameter_name: str | None = None, model: Any = None) -> str:
    """Return a booktabs-style LaTeX ``tabular`` of the global parameters.

    Values are formatted ``value(err)`` via :func:`format_value_with_error`
    (matching the paper's Table I), fixed parameters get a ``[fixed]`` marker,
    and the parameter symbol is the resolved model ``ParamInfo`` LaTeX label
    (unit split into its own column).
    """
    caption = parameter_name or "global parameter fit"
    lines: list[str] = []
    lines.append("\\begin{tabular}{lll}")
    lines.append("\\toprule")
    lines.append("Parameter & Value & Units \\\\")
    lines.append("\\midrule")
    for row in build_global_table_rows(result, model=model):
        info = resolve_model_param_info(model, str(row["name"]))
        symbol = info.latex_label(include_unit=False)
        # Wrap in math mode if the symbol is not already delimited.
        if "$" not in symbol:
            symbol = f"${symbol}$"
        unit = str(row["unit"])
        if row["fixed"]:
            value_text = f"{float(row['value']):g} [fixed]"
        else:
            value_text = format_value_with_error(float(row["value"]), row["err"])
        lines.append(f"{symbol} & {value_text} & {unit} \\\\")
    lines.append("\\bottomrule")
    lines.append("\\end{tabular}")
    lines.append(f"% global parameter fit: {caption}")
    return "\n".join(lines) + "\n"


def fit_quality_html(result: CrossGroupFitResult, *, transforms_recorded: bool) -> str:
    """Return a fit's statistics, error mode and any missing provenance as rich text."""
    parts: list[str] = []
    if np.isfinite(result.chi_squared):
        parts.append(f"χ²={result.chi_squared:.4g}")

    reason = result.quality_reason
    chi_r = f"χ²ᵣ={format_fit_statistic(result.reduced_chi_squared)}"
    parts.append(f"<span style='color:{tokens.TEXT_DIM}'>{chi_r}</span>" if reason else chi_r)
    if result.n_points:
        parts.append(f"n={int(result.n_points)}")
    # Error-mode chip.
    mode_text = {
        "column": "column σ",
        "column_stabilized": "stabilised column σ",
        "percent": "percent σ",
        "absolute": "absolute σ",
        "none": "no errors",
        "scatter": "scatter σ",
    }.get(str(result.error_mode).lower(), str(result.error_mode))
    parts.append(
        f"<span style='background:{tokens.SURFACE_HI};padding:1px 5px;"
        f"border-radius:3px'>{mode_text}</span>"
    )

    if not transforms_recorded:
        parts.append(f"<span style='color:{tokens.TEXT_DIM}'>axis transforms not recorded</span>")
    text = " &nbsp; ".join(parts)
    if not result.success and result.message:
        text += (
            f" &nbsp; <span style='color:{tokens.ERROR};font-weight:bold'>{result.message}</span>"
        )
    return text


class CorrelationMatrixDialog(QDialog):
    """A small dialog showing the free-global-parameter correlation matrix.

    Cells are coloured by ``|ρ|`` (light → saturated red) and labelled to two
    decimal places, mirroring the way correlation matrices are read in fitting
    reports. Built from ``result.global_correlations`` = ``(names, matrix)``.
    """

    def __init__(self, names: list[str], matrix: list[list[float]], parent=None) -> None:
        super().__init__(parent)
        self.setWindowTitle("Global parameter correlations")
        layout = QVBoxLayout(self)

        n = len(names)
        symbols = [get_param_info(name).unicode_label(include_unit=False) for name in names]

        table = QTableWidget(n, n, self)
        table.setHorizontalHeaderLabels(symbols)
        table.setVerticalHeaderLabels(symbols)
        table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        for i in range(n):
            row = matrix[i] if i < len(matrix) else []
            for j in range(n):
                value = float(row[j]) if j < len(row) else float("nan")
                item = QTableWidgetItem("" if not np.isfinite(value) else f"{value:.2f}")
                item.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
                if np.isfinite(value):
                    item.setBackground(_correlation_color(value))
                table.setItem(i, j, item)
        header = table.horizontalHeader()
        header.setSectionResizeMode(QHeaderView.ResizeMode.ResizeToContents)
        table.verticalHeader().setSectionResizeMode(QHeaderView.ResizeMode.ResizeToContents)
        layout.addWidget(table)
        self._table = table

        close_btn = QPushButton("Close")
        close_btn.clicked.connect(self.accept)
        layout.addWidget(close_btn)

        # Size to the content but keep it modest.
        self.resize(min(120 + 90 * n, 720), min(120 + 40 * n, 560))


def _correlation_color(value: float) -> QColor:
    """Map ``ρ`` to a background colour: white at 0, saturated red at |ρ|=1.

    The diagonal (|ρ|=1) reads strongly; near-zero off-diagonal cells stay
    near-white so a glance surfaces the strongly-correlated pairs.
    """
    mag = min(1.0, abs(float(value)))
    # Interpolate white → a warm red as |ρ| grows.
    r = 255
    g = int(round(255 * (1.0 - mag) + 90 * mag))
    b = int(round(255 * (1.0 - mag) + 70 * mag))
    return QColor(r, g, b)

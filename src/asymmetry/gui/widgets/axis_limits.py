"""Shared numeric text field for axis/fit-range limits.

Converges the two ``_FloatLimitField`` implementations that grew up
independently in ``fit_panel.py`` (fit-range min/max) and ``plot_panel.py``
(plot axis min/max, later reused by ``alc_panel.py``): a plain ``QLineEdit``
with no spin arrows, in the design's compact limit-field style, exposing the
small spinbox-compatible surface (``value``/``setValue``/``decimals``/
``setDecimals``/``setRange``) that callers already depend on.

The fit_panel variant was the featured one — it clamps out-of-range values
(programmatic ``setValue``/``setRange`` and focus-out of "Intermediate"
input, which ``QDoubleValidator`` alone does not reject) and forces a commit
on Return/Enter and on focus-out, so a value the validator only rates
Intermediate (not yet Acceptable) still reaches ``editingFinished`` instead of
silently reverting on the next external refresh. :class:`FloatLimitField`
adopts that behavior for every call site.

Per-call-site validator ranges are preserved rather than converged: fit-range
fields keep their historical ±1000 (later widened to ±1e6 for the frequency
domain via ``setRange``), while plot/ALC axis-limit fields keep their
historical ±1e6 so a legitimate axis limit (e.g. a frequency axis in
thousands of MHz) is never silently clamped. The one exception is the
frequency plot panel's Y pair (``AxisLimitControls(y_value_range=...)``): a
grouped-count FFT magnitude scales with the event count and legitimately
exceeds 1e6 on a high-statistics run, so clamping there hid the spectrum
above the top of the axis.

The module also owns :class:`AxisLimitPolicy`, the Qt-free per-axis Auto/Hold
resolver that decides *when* a plot reframes. It lives beside the widgets
because the fields and the Auto buttons are a view of it: every limit a
panel applies to its axes is a value returned by :meth:`AxisLimitPolicy.resolve`
(a render resolves x, then each y axis inside that window), and the fields
display what came back, so the fields, the axes and the policy cannot disagree.
"""

from __future__ import annotations

import math
from collections import defaultdict
from collections.abc import Callable, Mapping
from dataclasses import dataclass

import numpy as np
from PySide6.QtCore import QEvent, QSize, Qt
from PySide6.QtGui import QDoubleValidator, QKeyEvent
from PySide6.QtWidgets import (
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPushButton,
    QSizePolicy,
    QStyle,
    QStyleOptionFrame,
    QWidget,
)

from asymmetry.gui.styles.fonts import mono_font
from asymmetry.gui.styles.metrics import field_width_for
from asymmetry.gui.styles.widgets import build_nav_button_qss


class FloatLimitField(QLineEdit):
    """Compact text field for a numeric axis/fit-range limit (min/max).

    Replaces ``QDoubleSpinBox`` for axis and fit-range limits: a plain typed
    field (the design's limit-field style) with no spin arrows and no
    reserved arrow padding, so a min/max pair stays narrow in a dock or
    toolbar. A ``QDoubleValidator`` keeps entries numeric and in range, and
    out-of-range values are clamped the way a spin box would clamp them
    (``QDoubleValidator`` on its own only rejects out-of-range *keystrokes*,
    not a programmatic ``setValue``/``setRange`` or an "Intermediate" value
    committed on focus-out).

    Exposes the small spinbox-compatible surface (``value``/``setValue``/
    ``decimals``/``setDecimals``/``setRange``/``set_unset``) that the shared
    fit-range and axis-limit plumbing relies on, and keeps ``editingFinished``
    (a built-in ``QLineEdit`` signal) as the commit signal external handlers
    already connect to.

    Parameters
    ----------
    value:
        Initial value.
    decimals:
        Display precision. Defaults to 3 (fit_panel's default).
    minimum_width, maximum_width:
        Pixel width bounds. The default minimum fits a sign, four integer digits,
        and the configured decimal places in the configured font. It also raises
        a smaller maximum to preserve that text budget. ``maximum_width=None``
        leaves the field unbounded above.
    value_range:
        ``(minimum, maximum)`` passed to the ``QDoubleValidator`` and used to
        clamp ``setValue``/typed input. Defaults to fit_panel's historical
        ±1000; plot_panel/alc_panel call sites pass ``(-1e6, 1e6)`` to
        preserve their historical, much wider axis range.
    commit_on_set_value:
        When true, a programmatic ``setValue`` also fires ``editingFinished``
        (still suppressed by ``QSignalBlocker`` like any other signal), so a
        driven value change reaches the same commit plumbing as a typed entry.
        The fit-range fields opt in: their value is *state owned elsewhere*
        (the plot panel's fit range), so a silent ``setValue`` leaves the fit
        running over the old range while the field displays the new one. The
        display-mirror path (``_apply_fit_range_display``) wraps its
        ``setValue`` in ``QSignalBlocker``, so mirroring the owner's value back
        into the field stays silent and there is no feedback loop. Axis-limit
        fields keep the default (off): their many mirror call sites write
        ``setValue`` unblocked and must not re-trigger an axis commit.
    """

    def __init__(
        self,
        value: float = 0.0,
        *,
        decimals: int = 3,
        minimum_width: int | None = None,
        maximum_width: int | None = 88,
        value_range: tuple[float, float] = (-1000.0, 1000.0),
        commit_on_set_value: bool = False,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._minimum_width = minimum_width
        self._maximum_width = maximum_width
        self._commit_on_set_value = bool(commit_on_set_value)
        self._decimals = max(0, int(decimals))
        self._value = float(value)
        self._validator = QDoubleValidator(value_range[0], value_range[1], self._decimals, self)
        self._validator.setNotation(QDoubleValidator.Notation.StandardNotation)
        self.setValidator(self._validator)
        self.setAlignment(Qt.AlignmentFlag.AlignRight)
        self.setClearButtonEnabled(False)
        self.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Fixed)
        self._refresh_font()
        # Unset support (see set_unset): once a field has been given an unset
        # placeholder it is "unset-capable", and blank text on it means "no
        # value" rather than a half-finished edit — _normalise_text must then
        # leave the blank alone instead of rewriting the stored value back,
        # or clearing the field could never stick (it would visibly snap back
        # after any earlier setValue, e.g. a project restore).
        self._unset_capable = False
        self._unset = False
        self._value = self._clamp(self._value)
        self.setText(self._format(self._value))
        # Normalise the display after a manual edit (e.g. "1" -> "1.000"). This
        # connects first, so an external editingFinished handler reads the
        # already-normalised text via value().
        self.editingFinished.connect(self._normalise_text)

    def _refresh_font(self) -> None:
        """Reserve the compact numeric budget in the field's current mono font."""
        self.setFont(mono_font())
        minimum = self._minimum_width
        if minimum is None:
            option = QStyleOptionFrame()
            self.initStyleOption(option)
            sample = self._format(-1000.0)
            text = QSize(self.fontMetrics().horizontalAdvance(sample) + 4, 0)
            styled = self.style().sizeFromContents(
                QStyle.ContentsType.CT_LineEdit, option, text, self
            )
            minimum = max(field_width_for(len(sample), self), styled.width())
        self.setMinimumWidth(minimum)
        if self._maximum_width is not None:
            self.setMaximumWidth(max(minimum, self._maximum_width))

    def changeEvent(self, event) -> None:  # noqa: N802 — Qt override
        super().changeEvent(event)
        if event.type() in (QEvent.Type.FontChange, QEvent.Type.StyleChange):
            self._refresh_font()

    def _format(self, value: float) -> str:
        return f"{float(value):.{self._decimals}f}"

    def _clamp(self, value: float) -> float:
        """Clamp to the validator's range, matching QDoubleSpinBox.

        ``QDoubleValidator`` only rejects out-of-range *keystrokes*; it does
        not bound a programmatic ``setValue``/``setRange`` or an Intermediate
        entry committed on focus-out. The spin boxes this field replaces
        clamped both, so do the same here — otherwise an out-of-range limit
        could reach the engine or the plot.

        NaN needs its own guard: ``min``/``max`` pass it straight through
        (every comparison is False), so without one a programmatic
        ``setValue(nan)`` would take residence in the field, round-trip
        through QSettings at shutdown, and crash the next startup when the
        restored limit reaches ``Axes.set_ylim``. Fall back to the last good
        value instead. ±Inf already clamps to the range ends.
        """
        value = float(value)
        if math.isnan(value):
            value = self._value if math.isfinite(self._value) else 0.0
        return min(max(value, self._validator.bottom()), self._validator.top())

    def _normalise_text(self) -> None:
        if self._unset_capable and not self.text().strip():
            # A committed blank on an unset-capable field is the unset state
            # (placeholder shows); rewriting the stored value here would make
            # clearing the field impossible.
            self._unset = True
            return
        self._unset = False
        if self.isModified() or self.text() != self._format(self._value):
            self._value = self.value()
        self.setText(self._format(self._value))

    def _commit(self) -> None:
        """Normalise the text and fire ``editingFinished`` unconditionally.

        ``QLineEdit`` only emits ``editingFinished`` when ``hasAcceptableInput()``
        is true, so a value the ``QDoubleValidator`` rates *Intermediate* (e.g.
        a digit just over the soft range, or a half-typed entry committed with
        Return) never reaches external plumbing and the field silently reverts
        on the next external refresh. Driving the signal ourselves makes a
        commit land reliably regardless of how the text was entered.
        """
        self._normalise_text()
        self.editingFinished.emit()

    def keyPressEvent(self, event: QKeyEvent) -> None:  # noqa: N802 — Qt override
        """Commit on Return/Enter, consuming the key.

        Returning early (rather than calling super) both guarantees the
        commit and stops the key bubbling to any default button that would
        push the pre-edit value back into the field.
        """
        if event.key() in (Qt.Key.Key_Return, Qt.Key.Key_Enter):
            self._commit()
            event.accept()
            return
        super().keyPressEvent(event)

    def focusOutEvent(self, event) -> None:  # noqa: N802 — Qt override
        """Guarantee a commit on focus-out even for Intermediate input.

        For Acceptable input the base class already emits ``editingFinished``;
        only force our own commit when it would otherwise be suppressed, so
        the commit fires exactly once either way.
        """
        forced = not self.hasAcceptableInput()
        super().focusOutEvent(event)
        if forced:
            self._commit()

    def value(self) -> float:
        """Current value (clamped to range), or the last set value if blank."""
        try:
            return self._clamp(float(self.text()))
        except ValueError:
            return self._value

    def committed_value(self) -> float:
        """Return the precise value underlying the rounded display."""
        return self._clamp(self._value)

    def setValue(self, value: float) -> None:  # noqa: N802 — spinbox-API shim
        self._value = self._clamp(value)
        self._unset = False
        self.setText(self._format(self._value))
        # Opt-in two-way binding: a driven value change commits like a typed
        # one so it reaches the owner of the underlying state. Callers that
        # only want to mirror external state blank the signal with
        # ``QSignalBlocker`` (as the fit-range display path does).
        if self._commit_on_set_value:
            self.editingFinished.emit()

    def set_unset(self, placeholder: str) -> None:
        """Blank the field and show *placeholder* text (no value has been set)."""
        self.clear()
        self.setPlaceholderText(placeholder)
        self._unset_capable = True
        self._unset = True

    def is_unset(self) -> bool:
        """True when the field is blank in its explicit unset state.

        Only meaningful on unset-capable fields (those given a placeholder via
        :meth:`set_unset`); plain limit fields always return False.
        """
        return self._unset_capable and self._unset and not self.text().strip()

    def decimals(self) -> int:
        return self._decimals

    def setDecimals(self, decimals: int) -> None:  # noqa: N802 — spinbox-API shim
        self._decimals = int(decimals)
        self._validator.setDecimals(self._decimals)
        self._refresh_font()
        self.setText(self._format(self.value()))

    def setRange(self, minimum: float, maximum: float) -> None:  # noqa: N802 — spinbox-API shim
        self._validator.setRange(minimum, maximum, self._decimals)


def finite_bounds(xs, lows, highs) -> tuple[float, float, float, float] | None:
    """``(xmin, xmax, ymin, ymax)`` over the finite values of parallel lists of arrays."""
    x, lo, hi = (values[np.isfinite(values)] for values in map(np.concatenate, (xs, lows, highs)))
    if x.size == 0 or lo.size == 0 or hi.size == 0:
        return None
    return float(x.min()), float(x.max()), float(lo.min()), float(hi.max())


def padded_range(lo: float, hi: float, frac: float = 0.05) -> tuple[float, float]:
    """Return ``(lo, hi)`` widened by *frac* of the span (both sides).

    A degenerate range (``hi <= lo``, e.g. a single point or a manual
    min==max) is expanded to a small window around the value so the axis is
    valid and the point/line is visible rather than collapsed to a hairline.
    """
    if hi <= lo:
        pad = max(abs(lo), 1.0) * frac  # unit-scale floor for lo≈0
        return lo - pad, hi + pad
    pad = (hi - lo) * frac
    return lo - pad, hi + pad


class AxisLimitControls(QWidget):
    """Builds and owns the standard X/Y axis-limit row (fields + Auto buttons).

    Converges the ``row0``/``row`` assembly duplicated in
    ``PlotPanel._create_limit_controls`` and ``ALCPanel._build_limit_controls``:
    an ``X:`` label, min/max :class:`FloatLimitField` pair, a ``Y:`` label,
    min/max pair, and checkable "Auto X"/"Auto Y" buttons in the nav-button
    style, all in one row.

    This is a pure builder/holder — it constructs the widgets, exposes them as
    attributes, and lays them out on itself, but does **not** wire any
    ``editingFinished``/``clicked``/``toggled`` handlers. The two call sites
    connect their own handlers to the exposed widgets, which is deliberate:
    ``PlotPanel`` reacts to the Auto buttons' ``clicked`` signal while
    ``ALCPanel`` reacts to ``toggled`` (different semantics, both preserved by
    leaving the wiring to the caller).

    Parameters
    ----------
    field_width:
        ``minimum_width`` passed to each :class:`FloatLimitField` (fields are
        otherwise unbounded above, i.e. ``maximum_width=None``).
    show_units:
        When true, also builds ``.x_unit_label``/``.y_unit_label`` (empty
        ``QLabel``s placed after the x/y max fields) for the caller to set
        text on. When false, those attributes are ``None`` and no unit label
        appears in the row.
    auto_checked:
        Initial ``setChecked`` state for both Auto buttons.
    value_range:
        ``(minimum, maximum)`` forwarded to every :class:`FloatLimitField`.
    initial_values:
        ``(x_min, x_max, y_min, y_max)`` seed values for the four fields.
        Defaults to ``PlotPanel``'s historical defaults; ``ALCPanel`` passes
        its own historical ``(0.0, 1.0, 0.0, 1.0)`` to preserve its distinct
        initial display.
    """

    def __init__(
        self,
        *,
        field_width: int = 76,
        show_units: bool = False,
        auto_checked: bool = False,
        value_range: tuple[float, float] = (-1e6, 1e6),
        y_value_range: tuple[float, float] | None = None,
        initial_values: tuple[float, float, float, float] = (0.0, 10.0, -30.0, 30.0),
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)

        # The Y pair can carry a wider range than X: the frequency plot
        # panel's spectrum magnitude scales with the event count, while its
        # x-axis (MHz) never approaches the historical ±1e6 guard.
        y_range = y_value_range if y_value_range is not None else value_range
        x_min_v, x_max_v, y_min_v, y_max_v = initial_values
        self.x_min = FloatLimitField(
            x_min_v, minimum_width=field_width, maximum_width=None, value_range=value_range
        )
        self.x_max = FloatLimitField(
            x_max_v, minimum_width=field_width, maximum_width=None, value_range=value_range
        )
        self.y_min = FloatLimitField(
            y_min_v, minimum_width=field_width, maximum_width=None, value_range=y_range
        )
        self.y_max = FloatLimitField(
            y_max_v, minimum_width=field_width, maximum_width=None, value_range=y_range
        )

        self.x_unit_label: QLabel | None = QLabel("") if show_units else None
        self.y_unit_label: QLabel | None = QLabel("") if show_units else None

        nav_qss = build_nav_button_qss()
        self.auto_x_btn = QPushButton("Auto X")
        self.auto_x_btn.setCheckable(True)
        self.auto_x_btn.setStyleSheet(nav_qss)
        self.auto_x_btn.setMaximumWidth(65)
        self.auto_x_btn.setChecked(auto_checked)

        self.auto_y_btn = QPushButton("Auto Y")
        self.auto_y_btn.setCheckable(True)
        self.auto_y_btn.setStyleSheet(nav_qss)
        self.auto_y_btn.setMaximumWidth(65)
        self.auto_y_btn.setChecked(auto_checked)

        row = QHBoxLayout(self)
        row.setSpacing(4)
        row.setContentsMargins(0, 0, 0, 0)
        row.addWidget(QLabel("X:"))
        row.addWidget(self.x_min)
        row.addWidget(QLabel("–"))
        row.addWidget(self.x_max)
        if self.x_unit_label is not None:
            row.addWidget(self.x_unit_label)
        row.addWidget(QLabel("Y:"))
        row.addWidget(self.y_min)
        row.addWidget(QLabel("–"))
        row.addWidget(self.y_max)
        if self.y_unit_label is not None:
            row.addWidget(self.y_unit_label)
        row.addWidget(self.auto_x_btn)
        row.addWidget(self.auto_y_btn)
        row.addStretch()


def _ordered(lo: float, hi: float) -> tuple[float, float]:
    """The pair as ``(low, high)``, floats, whichever way round it arrived."""
    low, high = sorted((float(lo), float(hi)))
    return (low, high)


@dataclass
class AxisLimitState:
    """One axis's state: is it following the data, and what is it holding."""

    auto: bool = True
    held: tuple[float, float] | None = None
    quantity: str | None = None


class AxisLimitPolicy:
    """Per-axis Auto/Hold resolver shared by every plot panel.

    An axis is either **Auto** — it follows the bounds it is given on every
    render — or **Held**, in which case it keeps its value across run
    switches, view changes and redraws. An axis with no held value has
    nothing to hold and takes the bounds instead; that, and not a latch, is
    what makes the first frame frame.

    Axes are keyed by string id (``"x"``, ``"y"``, and one y per subplot in
    stacked views: ``"y:P_x"``, ``"y:group:2"``, …). Unknown ids spring into
    existence Auto, so a panel never has to register an axis before using it.
    The policy stores what it is given (as a sorted pair) and does not pad,
    clamp or otherwise second-guess it: producing sane bounds is the caller's
    job.
    """

    def __init__(self) -> None:
        self._axes: dict[str, AxisLimitState] = defaultdict(AxisLimitState)

    def axis(self, axis_id: str) -> AxisLimitState:
        """The axis's state, created Auto if this id is new."""
        return self._axes[axis_id]

    def is_auto(self, axis_id: str) -> bool:
        return self.axis(axis_id).auto

    def held(self, axis_id: str) -> tuple[float, float] | None:
        return self.axis(axis_id).held

    def set_auto(self, axis_id: str, on: bool) -> None:
        self.axis(axis_id).auto = bool(on)

    def set_manual(self, axis_id: str, lo: float, hi: float) -> None:
        """Hold *axis_id* at ``(lo, hi)`` — a typed field or a view-mode limit."""
        state = self.axis(axis_id)
        state.held = _ordered(lo, hi)
        state.auto = False

    def record_gesture(
        self,
        before: Mapping[str, tuple[float, float]],
        after: Mapping[str, tuple[float, float]],
    ) -> None:
        """Hold every axis a zoom/pan actually moved, leaving the rest alone.

        A horizontal zoom therefore does not turn off Auto Y.
        """
        for axis_id, limits in after.items():
            if before.get(axis_id) != tuple(limits):
                self.set_manual(axis_id, *limits)

    def convert(self, axis_id: str, fn: Callable[[float], float], quantity: str) -> None:
        """Map a held value through *fn* and stamp *quantity* (a unit switch).

        Converting rather than refitting is what keeps the user's window when
        the same axis is redrawn in different units (MHz ↔ field): the new
        quantity is already stamped, so the next :meth:`resolve` sees no
        change and holds. The auto flag is untouched.
        """
        state = self.axis(axis_id)
        if state.held is not None:
            state.held = _ordered(fn(state.held[0]), fn(state.held[1]))
        state.quantity = quantity

    def resolve(
        self,
        bounds: Mapping[str, tuple[float, float] | None | Callable[[], tuple[float, float] | None]],
        quantities: Mapping[str, str] | None = None,
    ) -> dict[str, tuple[float, float]]:
        """Decide the limits for every axis in *bounds*; called once per render.

        An axis takes the supplied bounds when it is Auto, when it has
        nothing held yet (the first frame), or when its *quantity* changed —
        a new view mode or domain refits a held axis exactly once. Otherwise
        it keeps its held value. ``None`` bounds mean "no data": a held axis
        keeps its range and defers any quantity change until bounds arrive.
        An axis with no range is left out of the result. Every value returned
        becomes the new held value, so the fields and axes agree with the policy.

        Bounds may be zero-argument callables. They are evaluated synchronously,
        once per axis, only when that axis needs bounds; held axes skip preparation.
        """
        resolved: dict[str, tuple[float, float]] = {}
        for axis_id, limits in bounds.items():
            state = self.axis(axis_id)
            quantity = None if quantities is None else quantities.get(axis_id)
            quantity_changed = (
                quantity is not None and state.quantity is not None and quantity != state.quantity
            )
            take_bounds = state.auto or state.held is None or quantity_changed
            if take_bounds:
                if callable(limits):
                    limits = limits()
                if limits is not None:
                    state.held = _ordered(*limits)
            if quantity is not None and (not quantity_changed or limits is not None):
                state.quantity = quantity
            if state.held is not None:
                resolved[axis_id] = state.held
        return resolved

    def reset(self) -> None:
        """Forget every held value, keeping the toggles — project teardown only."""
        for state in self._axes.values():
            state.held = None

    def state(self) -> dict:
        """JSON-serialisable snapshot for project files."""
        return {
            "axes": {
                axis_id: {
                    "auto": state.auto,
                    "held": None if state.held is None else [state.held[0], state.held[1]],
                    "quantity": state.quantity,
                }
                for axis_id, state in self._axes.items()
            }
        }

    def restore(self, state: Mapping) -> None:
        """Replace every axis with the snapshot from :meth:`state`."""
        self._axes.clear()
        for axis_id, entry in state["axes"].items():
            held = entry["held"]
            self._axes[axis_id] = AxisLimitState(
                auto=bool(entry["auto"]),
                held=None if held is None else _ordered(*held),
                quantity=entry["quantity"],
            )

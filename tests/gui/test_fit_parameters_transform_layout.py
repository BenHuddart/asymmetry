"""Layout and entry points for the Fit Parameters transform buttons."""

from __future__ import annotations

import pytest

pytestmark = [pytest.mark.gui]

pytest.importorskip("PySide6")
from PySide6.QtCore import Qt, QTimer
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QDialog, QToolButton, QWidget

from asymmetry.core.fitting.axis_transforms import AxisTransform
from asymmetry.gui.app import _load_bench_stylesheet
from asymmetry.gui.mainwindow import MainWindow
from asymmetry.gui.panels.axis_transform_dialog import AxisTransformDialog
from asymmetry.gui.styles.fonts import mono_font
from asymmetry.gui.styles.palette import apply_bench_style
from asymmetry.gui.ui_manager import _APP_BASE_STYLESHEET_PROP, set_base_stylesheet
from asymmetry.gui.widgets.elided_tool_button import ElidedToolButton
from tests.gui._trend_panel import card


def _assert_matches_native_button(button, caption):
    reference = QToolButton(button.parentWidget())
    reference.setFont(button.font())
    reference.setPalette(button.palette())
    reference.setStyleSheet(button.styleSheet())
    reference.setToolButtonStyle(button.toolButtonStyle())
    reference.setText(caption)
    reference.resize(button.size())
    assert button.grab().toImage() == reference.grab().toImage()
    reference.deleteLater()


def test_custom_caption_uses_the_button_content_width(qapp):
    parent = QWidget()
    button = ElidedToolButton(parent)
    button.setFont(mono_font())
    button.setStyleSheet("QToolButton { padding: 4px 12px; border: 3px solid palette(mid); }")
    button.setText("abcdefghijklmno")
    caption = "abcdefgh…"
    font = button.fontMetrics()
    width = font.horizontalAdvance(caption) + font.horizontalAdvance("0") // 2
    button.resize(width + 2 * (12 + 3), button.sizeHint().height())
    assert button._elided_text() == caption
    _assert_matches_native_button(button, caption)


@pytest.mark.parametrize("ui_scale", [1.0, 1.2])
@pytest.mark.parametrize(
    ("axis", "expression"),
    [
        ("x", "log(1 + x**2 / 123456.789) + sqrt(1 + x / 98765.4321)"),
        ("y", "8.9*((x-(0.0))/0.2123456789012345)**(1/0.8765432109876543)"),
    ],
)
def test_long_custom_transform_keeps_inspector_actions_reachable(
    qapp, monkeypatch, request, ui_scale, axis, expression
) -> None:
    """The silicon rate-to-density form and a long X expression fit the narrow dock."""
    request.addfinalizer(
        lambda previous=qapp.property(_APP_BASE_STYLESHEET_PROP): qapp.setProperty(
            _APP_BASE_STYLESHEET_PROP, previous
        )
    )
    request.addfinalizer(lambda previous=qapp.palette(): qapp.setPalette(previous))
    request.addfinalizer(lambda previous=qapp.style().objectName(): qapp.setStyle(previous))
    apply_bench_style(qapp)
    set_base_stylesheet(qapp, _load_bench_stylesheet())
    window = MainWindow()
    window._ui_manager.set_ui_scale(ui_scale)
    panel = window._fit_parameters_panel
    panel.load_representation_series(
        [
            (
                "delay",
                "Silicon delay",
                [
                    {
                        "run_number": i + 1,
                        "field": 100.0,
                        "custom_values": {"custom:delay": str(delay)},
                        "values": {"Lambda": rate},
                        "errors": {"Lambda": 0.01},
                    }
                    for i, (delay, rate) in enumerate([(1, 0.3), (5, 0.2), (10, 0.1)])
                ],
            )
        ],
        select_id="delay",
    )
    panel.set_custom_x_fields([("Laser delay (µs)", "custom:delay")])
    panel._x_combo.setCurrentText("Laser delay (µs)")
    assert panel._effective_x_key() == "custom:delay"
    dock = window._dock_fit_parameters
    area = dock.widget()
    window.resize(1440, 800)
    window.show()
    dock.raise_()
    QApplication.processEvents()
    default_width = window._inspector_default_width()
    window.resizeDocks([dock], [default_width], Qt.Orientation.Horizontal)
    QApplication.processEvents()

    parameter_card = card(panel, "Lambda")
    x_button = panel._x_transform_button
    y_button = parameter_card.transform_button
    transform_button = {"x": x_button, "y": y_button}[axis]
    other_button = {"x": y_button, "y": x_button}[axis]
    assert x_button.text() == y_button.text() == "ƒ"
    minimum_width = panel.minimumSizeHint().width()
    button_minimum_width = transform_button.minimumSizeHint().width()

    selected = "custom"
    menu_calls = []

    def choose(menu, _position):
        menu_calls.append(menu.actions()[1].text())
        return next((action for action in menu.actions() if action.data() == selected), None)

    seen_expressions = []

    def edit(dialog):
        seen_expressions.append(dialog.expression())
        dialog._edit.setText(expression)
        assert dialog._buttons.button(dialog._buttons.StandardButton.Ok).isEnabled()
        return QDialog.DialogCode.Accepted

    monkeypatch.setattr(panel, "_exec_menu", choose)
    monkeypatch.setattr(AxisTransformDialog, "exec", edit)
    QTest.mouseClick(transform_button, Qt.MouseButton.LeftButton)
    QApplication.processEvents()
    assert seen_expressions == [""]
    viewport = area.viewport()

    def assert_header_in_view():
        assert area.horizontalScrollBar().maximum() == area.horizontalScrollBar().value() == 0
        for button in (panel._more_button, x_button, y_button):
            assert button.isVisibleTo(viewport)
            for point in (button.rect().topLeft(), button.rect().bottomRight()):
                assert viewport.rect().contains(button.mapTo(viewport, point))
        assert parameter_card._name_label._elided_text().startswith("λ")

    assert_header_in_view()
    assert panel.minimumSizeHint().width() == minimum_width
    assert transform_button.minimumSizeHint().width() == button_minimum_width
    assert transform_button._elided_text().endswith("…")

    assert AxisTransform.custom(expression).describe(axis) in transform_button.toolTip()
    QTest.mouseClick(transform_button, Qt.MouseButton.LeftButton)
    assert seen_expressions == ["", expression]
    selected = None
    QTest.mouseClick(other_button, Qt.MouseButton.LeftButton)
    assert menu_calls == [f"1/{axis}  (reciprocal)"] * 2 + [
        f"1/{'y' if axis == 'x' else 'x'}  (reciprocal)"
    ]

    export_options = []

    def inspect_export_menu():
        export_options.extend(action.text() for action in panel._more_menu.actions())
        QTimer.singleShot(0, panel._more_menu.close)

    panel._more_menu.aboutToShow.connect(inspect_export_menu)
    QTest.mouseClick(panel._more_button, Qt.MouseButton.LeftButton)
    assert "Export TSV…" in export_options

    dock_width = dock.width()
    window.resizeDocks([dock], [default_width - 10], Qt.Orientation.Horizontal)
    QApplication.processEvents()
    assert dock.width() < dock_width
    assert_header_in_view()
    for choice, labels in (("reciprocal", ("1/x", "1/y")), ("identity", ("ƒ", "ƒ"))):
        selected = choice
        for button in (x_button, y_button):
            QTest.mouseClick(button, Qt.MouseButton.LeftButton)
        QApplication.processEvents()
        assert_header_in_view()
        assert (x_button._elided_text(), y_button._elided_text()) == labels
        if choice == "reciprocal":
            QTest.mouseMove(viewport, viewport.rect().bottomLeft())
            for button, label in zip((x_button, y_button), labels, strict=True):
                button.clearFocus()
                _assert_matches_native_button(button, label)

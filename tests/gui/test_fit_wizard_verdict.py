"""Candidate eligibility displayed by the single-run Fit Wizard."""

import dataclasses

import numpy as np
import pytest
from PySide6.QtCore import QPoint, Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QLabel

import asymmetry.gui.windows.fit_wizard_window as wizard_window_module
from asymmetry.core.data.dataset import MuonDataset
from asymmetry.core.fitting.fit_wizard import (
    SelectionMetric,
    deserialize_fit_wizard_recommendation,
    serialize_fit_wizard_recommendation,
)
from asymmetry.gui.styles import tokens
from asymmetry.gui.windows.fit_wizard_window import FitWizardWindow
from tests._qt_helpers import wait_for
from tests.gui.test_fit_wizard_window import _analysis_complete, _fake_recommendation

pytestmark = [pytest.mark.gui, pytest.mark.styled]


@pytest.mark.parametrize("reopened", [False, True], ids=["analysed", "reopened"])
def test_fit_wizard_keeps_better_scoring_disqualified_candidates_below_recommendation(
    qapp: QApplication,
    monkeypatch: pytest.MonkeyPatch,
    reopened: bool,
) -> None:
    time = np.linspace(0.0, 8.0, 120)
    dataset = MuonDataset(
        time=time,
        asymmetry=0.2 * np.exp(-0.4 * time) + 0.01,
        error=np.full_like(time, 0.01),
        metadata={"run_number": 101},
    )
    base = _fake_recommendation(dataset)
    exp, gauss = base.assessments
    reason = "oscillation amplitude consistent with zero"
    exp = dataclasses.replace(exp, is_null_baseline=True)
    gauss = dataclasses.replace(
        gauss,
        fit_result=dataclasses.replace(gauss.fit_result, chi_squared=1.0),
        residual_gate_passed=True,
        residual_gate_reasons=(),
        disqualification_reasons=(reason,),
    )
    reference = dataclasses.replace(
        exp,
        template=dataclasses.replace(
            exp.template, key="another_baseline", title="Alternative baseline"
        ),
        fit_result=dataclasses.replace(exp.fit_result, chi_squared=9.0),
    )
    rec = dataclasses.replace(
        base,
        templates=(*base.templates, reference.template),
        assessments=(exp, gauss, reference),
    )
    assert rec.sorted_assessments()[0] is gauss

    window = FitWizardWindow()
    window.set_analysis_context(dataset)
    if reopened:
        saved = serialize_fit_wizard_recommendation(rec, compact=True)
        restored = deserialize_fit_wizard_recommendation(saved)
        assert restored is not None
        window.set_cached_recommendation(restored)
    else:
        monkeypatch.setattr(
            wizard_window_module,
            "build_fit_wizard_recommendation",
            lambda *_args, **_kwargs: rec,
        )
        window._start_analysis()
        wait_for(lambda: _analysis_complete(window), qapp)

    panel = window._model_compare
    table = window._compare_table
    assert panel.a_key() == "exp_constant"
    default_order = ["exp_constant", "another_baseline", "gaussian_constant"]
    assert list(panel._rows) == default_order
    rejected = panel._rows["gaussian_constant"]
    assert rejected.gate.text() == "Residuals: Pass"
    assert rejected.delta_bar.toolTip().endswith(": 0.0")
    (reason_label,) = [label for label in rejected.findChildren(QLabel) if reason in label.text()]
    assert reason_label.isVisibleTo(rejected)
    assert tokens.TEXT_MUTED in reason_label.styleSheet()
    assert table.horizontalHeaderItem(5).text() == "Residual gate"
    assert table.item(0, 0).text().endswith("(baseline)")
    rejected_row = 2
    assert table.item(rejected_row, 0).data(Qt.ItemDataRole.UserRole) == "gaussian_constant"
    assert reason in table.item(rejected_row, 0).text()
    assert table.item(rejected_row, 5).text() == "Pass"
    assert table.item(rejected_row, 1).data(Qt.ItemDataRole.DisplayRole) == gauss.aicc
    assert all(
        table.item(rejected_row, column).foreground().color().name() == tokens.TEXT_MUTED
        for column in range(table.columnCount())
    )

    window._result_trail.set_step_expanded("candidates", True)
    window._result_scroll.ensureWidgetVisible(table)
    qapp.processEvents()
    header = table.horizontalHeader()

    table.selectRow(0)
    for column, order, expected in (
        (
            1,
            Qt.SortOrder.DescendingOrder,
            ["another_baseline", "exp_constant", "gaussian_constant"],
        ),
        (1, Qt.SortOrder.AscendingOrder, default_order),
        (0, Qt.SortOrder.AscendingOrder, ["another_baseline", "exp_constant", "gaussian_constant"]),
        (0, Qt.SortOrder.DescendingOrder, default_order),
    ):
        x = header.sectionViewportPosition(column) + header.sectionSize(column) // 2
        QTest.mouseClick(
            header.viewport(),
            Qt.MouseButton.LeftButton,
            pos=QPoint(x, header.height() // 2),
        )
        assert header.sortIndicatorSection() == column
        assert header.sortIndicatorOrder() == order
        assert [
            table.item(row, 0).data(Qt.ItemDataRole.UserRole) for row in range(table.rowCount())
        ] == expected
        assert panel.a_key() == "exp_constant"
        assert panel.a_key() == table.selectedItems()[0].data(Qt.ItemDataRole.UserRole)

    table.selectRow(rejected_row)
    window._metric_combo.setCurrentText(SelectionMetric.BIC.value)
    assert panel.a_key() == "gaussian_constant"
    assert panel.a_key() == table.selectedItems()[0].data(Qt.ItemDataRole.UserRole)
    assert window.current_recommendation().recommended_key == "exp_constant"
    assert list(panel._rows) == default_order
    assert header.sortIndicatorSection() == 1
    assert header.sortIndicatorOrder() == Qt.SortOrder.AscendingOrder
    assert table.item(rejected_row, 1).data(Qt.ItemDataRole.DisplayRole) == gauss.bic

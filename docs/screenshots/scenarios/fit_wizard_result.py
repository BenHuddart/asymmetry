"""Fit Wizard Result with a resolved two-rate fit and a rejected third rate."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
from PySide6.QtCore import QPoint, QRect, Qt
from PySide6.QtWidgets import QLabel

from ._base import Scenario, _process_events_for, register

if TYPE_CHECKING:
    from asymmetry.gui.windows.fit_wizard_window import FitWizardWindow


class FitWizardResultScenario(Scenario):
    name = "fit_wizard_result"
    description = "Fit Wizard Result with candidate A, a pinned B, and a disqualification reason."
    size = (1180, 1100)
    requires_fit = True

    def build(self) -> FitWizardWindow:
        from asymmetry.core.data.dataset import MuonDataset
        from asymmetry.core.fitting.component_tags import PhysicsClass
        from asymmetry.core.fitting.fit_wizard import (
            SelectionMetric,
            build_fit_wizard_recommendation,
        )
        from asymmetry.core.fitting.model_comparison import (
            SHORTLIST_MAX_DELTA,
            summarise_single_candidates,
        )
        from asymmetry.core.fitting.wizard_scope import WizardScope
        from asymmetry.gui.windows.fit_wizard_window import FitWizardWindow

        time = np.linspace(0.0, 8.0, 800)
        truth = 0.075 * np.exp(-3.2 * time) + 0.025 * np.exp(-0.42 * time) + 0.012
        noise = 0.0016
        dataset = MuonDataset(
            time=time,
            asymmetry=truth + np.random.default_rng(3).normal(0.0, noise, time.size),
            error=np.full_like(time, noise),
            metadata={"run_number": 4101, "title": "Synthetic two-rate relaxation", "field": 0.0},
        )
        window = FitWizardWindow()
        window.set_analysis_context(dataset)
        recommendation = build_fit_wizard_recommendation(
            dataset,
            metric=SelectionMetric.AICC,
            scope=WizardScope(physics=frozenset({PhysicsClass.MAGNETISM})),
            max_workers=1,
        )
        assert recommendation.recommended_key == "biexp_constant"
        rejected = recommendation.assessment_for_key("triple_exp_constant")
        assert rejected is not None
        assert rejected.disqualification_reasons
        window.set_cached_recommendation(recommendation)

        summaries = summarise_single_candidates(recommendation, dataset, recommendation.metric)
        panel = window._model_compare
        table = window._compare_table
        assert panel.a_key() == recommendation.recommended_key
        assert list(panel._rows) == [summary.key for summary in summaries]
        assert table.horizontalHeaderItem(5).text() == "Residual gate"
        for row, summary in enumerate(summaries):
            cell = table.item(row, 0)
            assert cell.data(Qt.ItemDataRole.UserRole) == summary.key
            assert all(reason in cell.text() for reason in summary.disqualification_reasons)
            if summary.key == recommendation.recommended_key:
                assert table.item(row, 1).data(Qt.ItemDataRole.DisplayRole) == summary.metric_value

        b = min(
            (
                summary
                for summary in summaries
                if not summary.disqualification_reasons and summary.delta >= SHORTLIST_MAX_DELTA
            ),
            key=lambda summary: summary.delta,
        )
        panel.set_b(b.key)
        for _ in range(100):
            if not window._tasks.active_count:
                break
            _process_events_for(milliseconds=50)
        assert not window._tasks.active_count
        return window

    def settle(self, widget: FitWizardWindow) -> None:
        panel = widget._model_compare
        row = panel._rows["triple_exp_constant"]
        assessment = widget.current_recommendation().assessment_for_key(row.key)
        (label,) = [
            label
            for label in row.findChildren(QLabel)
            if all(reason in label.text() for reason in assessment.disqualification_reasons)
        ]
        board_scroll = panel._scroll
        board_minimum = board_scroll.minimumWidth()
        for width, height in ((1000, 800), self.size):
            board_scroll.setMinimumWidth(board_minimum)
            widget.resize(width, height)
            super().settle(widget)
            board_width = board_scroll.widget().minimumSizeHint().width()
            if board_scroll.viewport().width() < board_width:
                # Reserve the board's minimum content width plus the scrollbar.
                viewport_inset = board_scroll.width() - board_scroll.viewport().width()
                board_scroll.setMinimumWidth(board_width + viewport_inset)
                super().settle(widget)
            board_scroll.ensureWidgetVisible(row, 0, 25)
            widget._result_scroll.ensureWidgetVisible(label, 0, 10)
            super().settle(widget)
            actual_width, actual_height = widget.width(), widget.height()
            if (actual_width, actual_height) != (width, height):
                raise RuntimeError(
                    f"Fit Wizard window size: requested {width} × {height}, "
                    f"got {actual_width} × {actual_height}"
                )
            for name, scroll in (
                ("candidate board", board_scroll),
                ("Results", widget._result_scroll),
            ):
                viewport = scroll.viewport()
                bounds = QRect(label.mapTo(viewport, QPoint()), label.size())
                geometry = (
                    f"reason {bounds} in {name} viewport {viewport.rect()} "
                    f"at {actual_width} × {actual_height}"
                )
                print(f"[screenshots] Fit Wizard {geometry}", flush=True)
                if not viewport.rect().contains(bounds):
                    raise RuntimeError(f"Fit Wizard reason is clipped: {geometry}")


register(FitWizardResultScenario())

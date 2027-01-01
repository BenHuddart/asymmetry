"""Preview of a parameter trend exported as a matplotlib figure folder."""

import numpy as np

from asymmetry.core.fitting.parameter_models import (
    ModelFitRange,
    ParameterCompositeModel,
    ParameterModelFit,
    ParameterModelFitResult,
)
from asymmetry.core.fitting.parameters import Parameter, ParameterSet
from asymmetry.gui.panels.fit_parameters_panel import FitParametersPanel

from ._base import Scenario, register
from .figure_preview import preview_of


class TrendFigurePreviewScenario(Scenario):
    name = "trend_figure_preview"
    description = "Two parameters of synthetic runs on separate axes, one with a fitted line"
    size = (900, 760)

    def build(self):
        rng = np.random.default_rng(3)
        rows = [
            {
                "run_number": 6101 + index,
                "field": 100.0,
                "temperature": temperature,
                "values": {
                    "A_1": 21 - 0.25 * temperature + rng.normal(0, 0.15),
                    "Lambda": 0.1 + 0.04 * temperature + rng.normal(0, 0.02),
                },
                "errors": {"A_1": 0.15, "Lambda": 0.02},
            }
            for index, temperature in enumerate(np.linspace(2, 24, 12))
        ]
        line = ParameterSet([Parameter("m", value=0.04), Parameter("b", value=0.1)])
        panel = FitParametersPanel()
        panel.load_representation_series([("series", "Temperature scan", rows)])
        panel._y_chips["Lambda"].setChecked(True)
        panel._overlay_button.setChecked(True)
        fitted = ModelFitRange(
            2.0,
            24.0,
            ParameterCompositeModel(["Linear"]),
            line,
            result=ParameterModelFitResult(success=True, parameters=line),
        )
        panel._model_fits["Lambda"] = ParameterModelFit("Lambda", "temperature", ranges=[fitted])
        preview = preview_of(panel.exports.trend_figure().build, "lambda_vs_t")
        panel.deleteLater()
        return preview


register(TrendFigurePreviewScenario())

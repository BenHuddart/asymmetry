"""Preview of a global fit's groups exported as a matplotlib figure folder."""

import numpy as np

from asymmetry.core.fitting.parameter_models import (
    CrossGroupFitResult,
    ParameterCompositeModel,
    ParameterGroupData,
)
from asymmetry.core.fitting.parameters import Parameter, ParameterSet
from asymmetry.gui.windows.global_parameter_fit_window import GlobalParameterFitWindow

from ._base import Scenario, _process_events_for, register
from .figure_preview import preview_of


class GlobalFigurePreviewScenario(Scenario):
    name = "global_figure_preview"
    description = "Three synthetic groups with one shared slope, drawn with stacked components"
    size = (900, 940)

    def build(self):
        rng = np.random.default_rng(5)
        field = np.linspace(100, 1000, 10)
        groups, local = [], {}
        for index, temperature in enumerate((5.0, 10.0, 20.0)):
            group = f"group{index}"
            intercept, background = 0.05 * (index + 1), 0.2
            rate = 5e-4 * field + intercept + background + rng.normal(0, 0.015, field.size)
            groups.append(
                ParameterGroupData(
                    group, f"{temperature:g} K", field, rate, np.full(10, 0.015), temperature
                )
            )
            local[group] = ParameterSet(
                [Parameter("b", value=intercept), Parameter("c", value=background)]
            )
        window = GlobalParameterFitWindow()
        window.set_results(
            parameter_name="Lambda",
            x_key="field",
            groups=groups,
            model=ParameterCompositeModel.from_expression("Linear + Constant"),
            result=CrossGroupFitResult(
                success=True,
                chi_squared=23.0,
                reduced_chi_squared=1.0,
                global_parameters=ParameterSet([Parameter("m", value=5e-4)]),
                local_parameters=local,
            ),
        )
        window._show_components_check.setChecked(True)
        window._fit_share_x_check.setChecked(True)
        while window._fit_curve_compute_active:
            _process_events_for(milliseconds=50)
        preview = preview_of(window.exports.figure().build_fits, "global_fit_groups")
        window.close()
        window.deleteLater()
        return preview


register(GlobalFigurePreviewScenario())

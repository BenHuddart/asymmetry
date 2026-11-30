"""The Single fit form after carrying seeds from 20 G to measured zero field."""

from PySide6.QtWidgets import QWidget

from ..data.archetypes import make_generic_lf_decoupling
from ._base import Scenario, register


class SingleFitCrossFieldCarryScenario(Scenario):
    name = "single_fit_cross_field_carry"
    description = "The Single fit form with starting values carried from a run at 20 G onto 0 G."
    size = (450, 90)
    requires_fit = True

    def build(self) -> QWidget:
        from asymmetry.core.fitting.composite import CompositeModel
        from asymmetry.gui.panels.fit.panel import FitPanel

        source, target = make_generic_lf_decoupling(fields_g=(20.0, 0.0))
        panel = FitPanel()
        panel.set_dataset(source)
        tab = panel._single_tab
        tab._set_composite_model(
            CompositeModel(["LongitudinalFieldKT", "Constant"], operators=["+"])
        )
        tab._run_fit()
        tab.wait_for_fit()
        if tab._last_fit_result is None or not tab._last_fit_result.success:
            raise RuntimeError("The source run must have a converged single fit")
        panel.set_dataset(target)
        card = tab._results_card
        card.setParent(None)
        panel.deleteLater()
        return card


register(SingleFitCrossFieldCarryScenario())

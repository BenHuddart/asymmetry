"""The quit prompt with several unsaved projects pending."""

from asymmetry.gui.shell import quit_prompt

from ._base import Scenario, register


class ProjectQuitPromptScenario(Scenario):
    name = "project_quit_prompt"
    description = "Unsaved Changes for one untitled tab, with Discard All available."
    size = (440, 140)

    def build(self):
        box, _ = quit_prompt(None, "Untitled (tab 3)", several_pending=True)
        return box


register(ProjectQuitPromptScenario())

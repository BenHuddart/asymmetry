"""The help that says what each Batch parameter type means."""

import pytest
from PySide6.QtWidgets import QLabel

from asymmetry.gui.panels.fit.global_tab import PARAMETER_ROLE_ROWS, GlobalFitTab

pytestmark = [pytest.mark.gui, pytest.mark.usefixtures("qapp")]


def test_parameter_roles_are_explained_by_the_header_popover() -> None:
    """The ⓘ beside the title explains the roles — no "?" message box, and no
    hint line spending two rows of a narrow dock on text read once."""
    tab = GlobalFitTab()
    assert tab._role_help_btn.text() == "ⓘ"
    assert tab._role_help_btn.toolTip() == "What Global, Per set, Local, Fixed and File mean"
    assert [name for name, _text in PARAMETER_ROLE_ROWS] == [
        "Global",
        "Per set",
        "Local",
        "Fixed",
        "File",
    ]

    tab._show_parameter_role_help()
    shown = [label.text() for label in tab._role_popover.findChildren(QLabel) if label.text()]
    for name, text in PARAMETER_ROLE_ROWS:
        assert name in shown
        assert text in shown
    # The section carries no hint line of its own.
    assert not [
        label
        for label in tab._param_group.findChildren(QLabel)
        if label.text() and label.isVisibleTo(tab._param_group) and "Global" in label.text()
    ]

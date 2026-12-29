"""Keep the Single Fit action in place when the saved-fit hint appears."""

import pytest
from PySide6.QtCore import QEvent, QEventLoop, QPoint, Qt
from PySide6.QtWidgets import QCheckBox

from tests.gui.test_saved_single_fits import _EXP, _fit, _fit_set, _hint, _tab
from tests.gui.test_saved_single_fits import mw as mw

pytestmark = [pytest.mark.gui, pytest.mark.styled]

_EVENT_DRAIN_LIMIT_MS = 1000


def _fit_button_y(tab, qapp, *, settle_layout=False) -> int:
    qapp.processEvents()
    qapp.sendPostedEvents(None, QEvent.Type.LayoutRequest)
    qapp.processEvents()
    if settle_layout:
        tab.layout().invalidate()
        tab.layout().activate()
        # Tab activation can queue further layout work in the enclosing scroll area.
        qapp.processEvents(QEventLoop.ProcessEventsFlag.AllEvents, _EVENT_DRAIN_LIMIT_MS)
    return tab._fit_btn.mapTo(tab, QPoint()).y()


def test_the_fit_button_stays_in_place_when_the_save_hint_appears(mw, qapp) -> None:
    mw.resize(1280, 800)
    mw.show()
    tab = _tab(mw)
    tab._set_composite_model(_EXP)
    table = tab._param_table
    table.cellWidget(0, table.COL_FIX).findChild(QCheckBox).setChecked(True)
    _fit(mw)
    y_before = _fit_button_y(tab, qapp)
    assert tab._fit_btn.isVisible()
    assert not _hint(mw)

    table.item(0, table.COL_VALUE).setText("2.5")

    assert _hint(mw) == "Edited: the next Fit is saved as a new fit."
    assert _fit_button_y(tab, qapp) == y_before


@pytest.mark.parametrize(
    ("family", "window_size"),
    [(None, None), ("DejaVu Sans", (1100, 650)), ("IBM Plex Mono", None), ("Ubuntu", None)],
)
def test_a_long_saved_fit_name_keeps_the_fit_button_in_place_in_a_narrow_dock(
    qapp, request, family, window_size
):
    if family is not None:
        font = qapp.font()
        font.setFamily(family)
        qapp.setFont(font)
    mw = request.getfixturevalue("mw")
    if window_size is not None:
        mw.resize(*window_size)
    mw.show()
    mw._on_fit()
    # Finish the deferred startup sizing before requesting the narrow dock width.
    qapp.processEvents(QEventLoop.ProcessEventsFlag.AllEvents, _EVENT_DRAIN_LIMIT_MS)
    mw.resizeDocks([mw._dock_fit], [290], Qt.Orientation.Horizontal)
    tab = _tab(mw)
    tab._set_composite_model(_EXP)
    table = tab._param_table
    table.cellWidget(0, table.COL_FIX).findChild(QCheckBox).setChecked(True)
    value = table.item(0, table.COL_VALUE)
    value.setText("10")
    _fit(mw)
    _, fit_set = _fit_set(mw)
    name = "Exponential fit over the full window with all detector groups and the same reduction"
    mw._on_saved_fit_rename_requested(fit_set.open_id, name)
    value.setText("20")
    _fit(mw)
    # Settle the fitted layout while the saved-fit hint is still hidden.
    y_before = _fit_button_y(tab, qapp, settle_layout=True)
    width_before = tab.width()
    assert len(fit_set.fits) == 2
    assert tab._fit_btn.isVisible()
    assert not _hint(mw)

    value.setText("10")

    expected = f"Edited: the next Fit replaces “{name}”."
    assert _hint(mw) == expected
    assert _fit_button_y(tab, qapp) == y_before, (
        f"Fit tab width was {width_before} px before the edit and {tab.width()} px after it"
    )
    assert tab.width() == width_before
    label = tab._saved_fit_hint
    assert label.fontMetrics().horizontalAdvance(expected) > label.width()
    assert label.toolTip() == expected

"""The Fit dock's pages scroll above a footer that keeps the run controls in view."""

from __future__ import annotations

import numpy as np
import pytest
from PySide6.QtCore import QPoint, QRect, QSettings, Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QScrollArea, QWidget

from asymmetry.core.data.dataset import MuonDataset
from asymmetry.core.fitting.likelihood import Objective
from asymmetry.core.fitting.parameters import Parameter, ParameterSet
from asymmetry.core.fitting.results import FitResult
from asymmetry.gui.mainwindow import MainWindow
from asymmetry.gui.panels.fit.global_tab import GlobalFitTab
from asymmetry.gui.panels.fit.single_tab import SingleFitTab
from asymmetry.gui.styles import tokens

pytestmark = [pytest.mark.gui, pytest.mark.styled, pytest.mark.usefixtures("qapp")]

_PAGES = ("fb single", "fb batch", "grouped single", "grouped batch", "scan")


@pytest.fixture
def settings(tmp_path) -> QSettings:
    return QSettings(str(tmp_path / "settings.ini"), QSettings.Format.IniFormat)


def _open_page(window: MainWindow, page: str) -> tuple[QWidget, QWidget]:
    """Show one page of the Fit dock; return what scrolls and its run button."""
    if page == "scan":
        panel = window._alc_fit_panel
        window._fit_stack.setCurrentWidget(panel)
        return panel, panel._build_btn
    grouped, tab_name = page.split(" ")
    owner = window._multi_group_fit_window if grouped == "grouped" else window._fit_panel
    window._fit_stack.setCurrentWidget(owner)
    owner._tabs.setCurrentIndex(("single", "batch").index(tab_name))
    return owner._tabs.currentWidget(), owner._tabs.currentWidget()._fit_btn


def _page_scroll(page: QWidget) -> QScrollArea:
    return page.findChild(QScrollArea, "inspectorScroll")


def _wholly_visible(widget: QWidget) -> bool:
    return QRect(widget.visibleRegion().boundingRect()) == widget.rect()


@pytest.mark.parametrize("size", [(1280, 720), (1440, 815)])
def test_the_run_controls_stay_in_view_at_every_scroll_position(size) -> None:
    window = MainWindow()
    try:
        window.resize(*size)
        window.show()
        window._dock_fit.raise_()
        assert not isinstance(window._dock_fit.widget(), QScrollArea)
        for name in _PAGES:
            page, run_button = _open_page(window, name)
            QTest.qWait(30)
            assert (window.width(), window.height()) == size, name
            bar = _page_scroll(page).verticalScrollBar()
            for position in (0, bar.maximum()):
                bar.setValue(position)
                QTest.qWait(1)
                assert _wholly_visible(run_button), (name, position)
    finally:
        window.close()
        window.deleteLater()


def test_the_grouped_target_scrolls_with_the_open_page() -> None:
    window = MainWindow()
    try:
        grouped = window._multi_group_fit_window
        for name in ("grouped batch", "grouped single"):
            page, _ = _open_page(window, name)
            assert _page_scroll(page).widget().isAncestorOf(grouped._target_combo), name
    finally:
        window.close()
        window.deleteLater()


def test_the_footer_stays_at_the_foot_of_a_dock_that_grows() -> None:
    window = MainWindow()
    try:
        window.show()
        window._dock_fit.raise_()
        for name in _PAGES:
            window.resize(1280, 600)
            page, _ = _open_page(window, name)
            QTest.qWait(30)
            window.resize(1280, 960)
            QTest.qWait(30)
            dock = window._dock_fit
            foot = page.mapTo(dock, page.rect().bottomLeft()).y()
            assert dock.height() - foot <= 4, name
    finally:
        window.close()
        window.deleteLater()


def test_the_grouped_target_survives_a_tab_switch_behind_another_page() -> None:
    window = MainWindow()
    try:
        window.show()
        window._dock_fit.raise_()
        grouped = window._multi_group_fit_window
        window._fit_stack.setCurrentWidget(window._fit_panel)
        for index in (1, 0):
            grouped._tabs.setCurrentIndex(index)
            window._fit_stack.setCurrentWidget(grouped)
            QTest.qWait(30)
            assert grouped._target_combo.isVisible(), index
            window._fit_stack.setCurrentWidget(window._fit_panel)
    finally:
        window.close()
        window.deleteLater()


@pytest.mark.parametrize("name", _PAGES[:4])
def test_tab_reaches_the_target_then_the_page_then_the_footer(name) -> None:
    window = MainWindow()
    try:
        # A round trip moves the grouped target away and back.
        for visited in ("grouped batch", "grouped single", name):
            page, run_button = _open_page(window, visited)
        chain, widget = [], page.nextInFocusChain()
        while widget is not page:
            chain.append(widget)
            widget = widget.nextInFocusChain()
        stops = [page._edit_model_btn, page._minos_checkbox, run_button]
        if "grouped" in name:
            grouped = window._multi_group_fit_window
            stops = [grouped._target_combo, grouped._promote_bg_btn, *stops]
        positions = [chain.index(stop) for stop in stops]
        assert positions == sorted(positions)
    finally:
        window.close()
        window.deleteLater()


def test_the_scan_page_sums_up_the_active_scan_under_its_buttons() -> None:
    window = MainWindow()
    try:
        status = window._alc_fit_panel._footer._status_label
        assert status.isHidden()
        window._alc_scan_view.set_provenance("12 runs in scan", "Run 7: no field")
        assert (status.text(), status.toolTip()) == ("12 runs in scan", "Run 7: no field")
        assert not status.isHidden()
        window._alc_scan_view.set_provenance("")
        assert status.isHidden()
    finally:
        window.close()
        window.deleteLater()


@pytest.fixture(params=["single", "batch", "grouped single", "grouped batch"])
def tab(request, settings):
    if request.param == "single":
        made = SingleFitTab(settings=settings)
    else:
        kind = "groups" if "grouped" in request.param else "runs"
        made = GlobalFitTab(
            member_kind=kind, grouped_single=request.param == "grouped single", settings=settings
        )
    made.resize(330, 260)
    made.show()
    yield made
    made.close()
    made.deleteLater()


def test_a_running_fit_shows_stop_and_progress_in_the_footer(tab) -> None:
    controls = tab._run_controls
    assert controls.progress_bar.isHidden() and controls.progress_label.isHidden()

    tab._toggle_fit_stop_buttons(True)
    QTest.qWait(1)
    assert controls.progress_label.text() == "Fitting…"
    for widget in (controls.button, controls.progress_bar, controls.progress_label):
        assert _wholly_visible(widget)
        assert not _page_scroll(tab).isAncestorOf(widget)

    controls.set_progress(3, 20, "Fitting run 3 of 20")
    assert (controls.progress_bar.value(), controls.progress_bar.maximum()) == (3, 20)

    tab._toggle_fit_stop_buttons(False)
    assert controls.progress_bar.isHidden() and controls.progress_label.isHidden()


@pytest.mark.parametrize("tag", ["Error", "Stale", "Cancelled", "Preview"])
def test_the_footer_repeats_what_the_results_card_has_to_say(tab, tag) -> None:
    status = tab._footer.card_status
    assert status.isHidden()

    tab._results_card.set_message("The reason", tag=tag)
    assert status.text() == tag
    assert status.toolTip() == "The reason"
    assert not status.isHidden()

    tab._results_card.set_message("Fitting…", tag="Fitting")
    assert status.isHidden()
    tab._results_card.set_message("No fit performed yet")
    assert status.isHidden()


def _result(reduced: float, *, success: bool = True) -> FitResult:
    return FitResult(
        objective=Objective.GAUSSIAN,
        success=success,
        chi_squared=reduced * 10,
        reduced_chi_squared=reduced,
        parameters=ParameterSet([Parameter("A_1", value=0.2)]),
    )


def test_another_fits_statistic_does_not_hide_a_warning(settings) -> None:
    """A fit that ends after a run switch warns beside the new run's own chip."""
    tab = SingleFitTab(settings=settings)
    try:
        tab._footer.set_verdict_visible(True)
        tab._results_card.set_message("Not applied", tag="Fit ⚠", tone="warn")
        assert not tab._footer.card_status.isHidden()
    finally:
        tab.close()
        tab.deleteLater()


def test_a_flagged_fit_is_also_marked_as_historical(settings) -> None:
    tab = SingleFitTab(settings=settings)
    try:
        tab._results_card.set_message("At a bound", tag="Fit ⚠", tone="warn")
        tab._footer.set_setup_status("Historical", "The data have changed")
        assert not tab._footer.card_status.isHidden()
        assert not tab._footer.setup_status.isHidden()
    finally:
        tab.close()
        tab.deleteLater()


def test_an_edited_setup_replaces_the_statistic_and_still_opens_its_results(settings) -> None:
    tab = SingleFitTab(settings=settings)
    try:
        opened = []
        tab._chi2_chip.clicked.connect(lambda: opened.append(True))
        tab._results_card.set_message("converged", tag="Fit ✓", tone="ok")
        tab._footer.set_verdict_visible(True)
        tab._footer.set_setup_status("Edited", "The form has changed")
        assert tab._chi2_chip.isHidden() and tab._footer.card_status.isHidden()
        assert not tab._footer.setup_status.isHidden()

        tab._footer.setup_status.click()
        assert opened

        tab._footer.set_setup_status("", "")
        assert not tab._chi2_chip.isHidden() and tab._footer.setup_status.isHidden()
    finally:
        tab.close()
        tab.deleteLater()


def test_a_batch_verdict_goes_when_the_card_shows_something_else(settings) -> None:
    tab = GlobalFitTab(member_kind="runs", settings=settings)
    try:
        tab._render_fit_summary(
            {1: _result(1.0), 2: _result(1.0, success=False)}, tag_prefix="Batch", detail_html=""
        )
        assert not tab._outcome_chip.isHidden()
        assert tab._footer.card_status.isHidden()

        tab._results_card.set_message("No fit performed yet")
        assert tab._outcome_chip.isHidden()
    finally:
        tab.close()
        tab.deleteLater()


def test_spare_height_collects_below_the_batch_results(settings) -> None:
    tab = GlobalFitTab(member_kind="runs", settings=settings)
    try:
        tab.set_datasets(
            [
                MuonDataset(
                    time=np.linspace(0, 10, 50),
                    asymmetry=np.zeros(50),
                    error=np.ones(50),
                    metadata={"run_number": run},
                )
                for run in (1, 2)
            ]
        )
        tab.resize(500, 1600)
        tab.show()
        QTest.qWait(1)
        assert tab._members_section.height() == tab._members_section.sizeHint().height()
    finally:
        tab.close()
        tab.deleteLater()


def test_the_footer_is_reached_by_keyboard_after_the_page(settings) -> None:
    tab = SingleFitTab(settings=settings)
    try:
        for button in (tab._fit_btn, tab._reset_btn, tab._preview_btn, tab._chi2_chip):
            assert button.focusPolicy() & Qt.FocusPolicy.TabFocus
            assert tab._footer.isAncestorOf(button)
    finally:
        tab.close()
        tab.deleteLater()


def test_every_page_has_one_background_above_and_below_the_divider() -> None:
    window = MainWindow()
    try:
        window.show()
        window._dock_fit.raise_()
        for name in _PAGES:
            page, _ = _open_page(window, name)
            QTest.qWait(30)
            top = page.mapTo(window._dock_fit, QPoint(3, 3))
            image = window._dock_fit.grab().toImage()
            colours = {
                image.pixelColor(top + QPoint(0, dy)).name() for dy in (0, page.height() - 6)
            }
            assert colours == {tokens.SURFACE.lower()}, name
    finally:
        window.close()
        window.deleteLater()

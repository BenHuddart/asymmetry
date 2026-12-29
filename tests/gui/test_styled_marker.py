"""The application stylesheet follows the ``styled`` marker and never leaks between tests."""

import pytest

from asymmetry.gui.styles.stylesheet import render_bench_stylesheet
from tests._qt_helpers import dispose_qt_widgets

pytestmark = pytest.mark.gui


@pytest.mark.styled
def test_styled_tests_run_under_the_application_stylesheet(qapp) -> None:
    assert qapp.styleSheet() == render_bench_stylesheet()


@pytest.mark.styled
def test_teardown_clears_the_stylesheet_for_the_next_test(qapp) -> None:
    dispose_qt_widgets(qapp)
    assert qapp.styleSheet() == ""

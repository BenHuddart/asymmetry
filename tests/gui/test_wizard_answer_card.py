"""Standalone unit tests for the window-agnostic WizardAnswerCard widget."""

from __future__ import annotations

import os

import numpy as np
import pytest

pytestmark = [pytest.mark.gui, pytest.mark.styled]

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

pytest.importorskip("PySide6")
from PySide6.QtWidgets import QApplication, QPushButton

from asymmetry.core import computation
from asymmetry.core.fitting.composite import CompositeModel
from asymmetry.core.fitting.engine import FitResult
from asymmetry.core.fitting.fit_wizard import (
    CandidateAssessment,
    CandidateTemplate,
    ConfidenceTier,
    FitWizardRecommendation,
    RecommendationVerdict,
    SelectionMetric,
    SpectrumFingerprint,
)
from asymmetry.core.fitting.likelihood import Objective
from asymmetry.core.fitting.parameters import Parameter, ParameterSet
from asymmetry.gui.styles import tokens
from asymmetry.gui.widgets.wizard_answer_card import WizardAnswerCard


def _fingerprint() -> SpectrumFingerprint:
    return SpectrumFingerprint(
        tail_estimate=0.01,
        initial_amplitude_estimate=0.2,
        zero_crossings=0,
        smoothed_zero_crossings=0,
        smoothed_turning_points=0,
        dominant_fft_frequency_mhz=0.0,
        dominant_fft_snr=0.0,
        dominant_fft_cycles_in_window=0.0,
        monotonic_decay_fraction=1.0,
        early_time_curvature=-0.1,
        semilog_slope_ratio=1.0,
        late_time_dip_recovery_score=0.0,
        oscillatory_hint=False,
        kt_like_hint=False,
        multi_rate_hint=False,
    )


def _assessment(
    key: str,
    title: str,
    *,
    params: int,
    curve: np.ndarray,
    aic: float = 8.0,
    aicc: float = 8.2,
    bic: float = 10.0,
) -> CandidateAssessment:
    names = ["A_1", "Lambda", "A_bg", "sigma"][:params]
    pset = ParameterSet([Parameter(n, value=0.1, min=0.0, max=5.0) for n in names])
    model = CompositeModel(["Exponential", "Constant"], operators=["+"])
    result = FitResult(
        objective=Objective.GAUSSIAN,
        success=True,
        chi_squared=5.0,
        reduced_chi_squared=0.05,
        parameters=pset,
        uncertainties={n: 0.01 for n in names},
        residuals=np.zeros_like(curve),
        message="ok",
    )
    template = CandidateTemplate(
        key=key, title=title, category="General", rationale="r", model=model
    )
    return CandidateAssessment(
        template=template,
        fit_result=result,
        sample_count=1000,
        residual_rms=0.9,
        runs_z_score=0.2,
        max_abs_autocorrelation=0.1,
        residual_fft_peak_snr=1.2,
        residual_gate_passed=True,
        residual_gate_reasons=(),
        bound_hits=(),
        fitted_time=np.linspace(0, 8, curve.size),
        fitted_curve=curve,
        component_curves=(),
    )


def _recommendation(
    *,
    verdict=RecommendationVerdict.STRUCTURED,
    confidence=ConfidenceTier.HIGH,
    comparable=(),
    caveat="",
) -> FitWizardRecommendation:
    t = np.linspace(0, 8, 60)
    exp_curve = 0.2 * np.exp(-0.4 * t) + 0.01
    gauss_curve = 0.18 * np.exp(-0.5 * t * t) + 0.02
    exp = _assessment("exp_constant", "Exponential + Constant", params=3, curve=exp_curve)
    gauss = _assessment(
        "gaussian_constant",
        "Gaussian + Constant",
        params=2,
        curve=gauss_curve,
    )
    return FitWizardRecommendation(
        fingerprint=_fingerprint(),
        templates=(exp.template, gauss.template),
        assessments=(exp, gauss),
        metric=SelectionMetric.AICC,
        recommended_key="exp_constant",
        comparable_keys=comparable,
        summary="Recommended: Exponential + Constant by AICc.",
        confidence=confidence,
        verdict=verdict,
        caveat=caveat,
        computation_revision=computation.COMPUTATION_REVISION,
    )


class _Selection:
    """The owner's selection, which the card reads and never writes."""

    def __init__(self, key: str | None = "exp_constant") -> None:
        self.key = key

    def __call__(self) -> str | None:
        return self.key


def _card(selection: _Selection | None = None) -> WizardAnswerCard:
    return WizardAnswerCard(selection if selection is not None else _Selection())


def _plot_arrays():
    t = np.linspace(0, 8, 60)
    y = 0.2 * np.exp(-0.4 * t) + 0.01
    e = np.full_like(t, 0.01)
    return t, y, e


def test_high_confidence_reads_as_confident(qapp: QApplication) -> None:
    card = _card()
    card.set_recommendation(_recommendation())
    assert "Exponential + Constant" in card._verdict_label.text()
    assert "High confidence" in card._confidence_label.text()
    # No "failed" language.
    assert "failed" not in card._verdict_label.text().lower()


def test_medium_confidence_caveat_on_card(qapp: QApplication) -> None:
    card = _card()
    card.set_recommendation(
        _recommendation(
            confidence=ConfidenceTier.MEDIUM,
            caveat="Structured residuals remain: review before publishing.",
        )
    )
    text = card._confidence_label.text()
    assert "Medium confidence" in text
    assert "Structured residuals remain" in text


def test_no_structure_is_framed_as_result(qapp: QApplication) -> None:
    card = _card()
    card.set_recommendation(
        _recommendation(
            verdict=RecommendationVerdict.NO_SIGNIFICANT_STRUCTURE,
            confidence=ConfidenceTier.NONE,
        )
    )
    verdict = card._verdict_label.text().lower()
    confidence = card._confidence_label.text().lower()
    # Result-framing present; failure language absent.
    assert "simple decay" in verdict
    assert "no oscillation" in verdict
    assert "failed" not in verdict
    assert "failed" not in confidence
    assert "simple decay" in confidence


def test_apply_emits_the_selected_key(qapp: QApplication) -> None:
    selection = _Selection()
    card = _card(selection)
    card.set_recommendation(_recommendation())
    emitted: list[str] = []
    card.apply_requested.connect(emitted.append)
    card._apply_btn.click()
    selection.key = "gaussian_constant"
    card.redraw()
    card._apply_btn.click()
    assert emitted == ["exp_constant", "gaussian_constant"]


def test_the_card_offers_no_alternatives_of_its_own(qapp: QApplication) -> None:
    """Choosing another candidate is the Compare panel's job; the card only draws it."""
    card = _card()
    card.set_recommendation(_recommendation(comparable=("gaussian_constant",)))
    assert [button.text() for button in card.findChildren(QPushButton)] == ["Apply this fit"]


def test_data_errorbar_point_count_is_bounded(qapp: QApplication) -> None:
    from asymmetry.gui.widgets.wizard_answer_card import _MAX_ANSWER_PLOT_POINTS

    n = 50_000
    t = np.linspace(0, 8, n)
    y = 0.2 * np.exp(-0.4 * t) + 0.01
    e = np.full_like(t, 0.01)
    card = _card()
    card.set_plot_data(t, y, e)
    # Stored arrays stay full-resolution (the residuals panel slices them to
    # pair with fit-length residuals); only the drawn errorbar is decimated.
    assert card._time.size == n
    axes = card._plot_widget._figure.axes
    assert axes, "redraw should have produced a data axis"
    line_sizes = [ln.get_xdata().size for ln in axes[0].lines]
    assert line_sizes, "redraw should have drawn the data errorbar"
    assert max(line_sizes) <= _MAX_ANSWER_PLOT_POINTS
    assert max(line_sizes) > 0


def test_residuals_toggle_redraws_without_error(qapp: QApplication) -> None:
    card = _card()
    card.set_plot_data(*_plot_arrays())
    card.set_recommendation(_recommendation())
    card._residuals_toggle.setChecked(True)
    card._residuals_toggle.setChecked(False)
    # No exception is success; the figure has at least one axis after a draw.
    figure = card._plot_widget._figure
    assert figure is not None


def test_high_confidence_winner_gets_success_frame(qapp: QApplication) -> None:
    card = _card()
    card.set_recommendation(_recommendation(confidence=ConfidenceTier.HIGH))
    assert tokens.SUCCESS_BG in card._card_frame.styleSheet()


def test_non_high_confidence_gets_neutral_frame(qapp: QApplication) -> None:
    card = _card()
    card.set_recommendation(_recommendation(confidence=ConfidenceTier.MEDIUM))
    style = card._card_frame.styleSheet()
    assert tokens.SUCCESS_BG not in style
    assert tokens.SURFACE in style


def test_no_recommendation_gets_neutral_frame(qapp: QApplication) -> None:
    card = _card()
    card.set_recommendation(None)
    style = card._card_frame.styleSheet()
    assert tokens.SUCCESS_BG not in style
    assert tokens.SURFACE in style


def test_confidence_chip_text_per_tier(qapp: QApplication) -> None:
    card = _card()

    card.set_recommendation(_recommendation(confidence=ConfidenceTier.HIGH))
    assert card._confidence_chip is not None
    assert card._confidence_chip.text() == "High confidence"

    card.set_recommendation(_recommendation(confidence=ConfidenceTier.MEDIUM))
    assert card._confidence_chip is not None
    assert card._confidence_chip.text() == "Medium confidence"

    card.set_recommendation(
        _recommendation(
            verdict=RecommendationVerdict.NO_SIGNIFICANT_STRUCTURE,
            confidence=ConfidenceTier.NONE,
        )
    )
    assert card._confidence_chip is not None
    assert card._confidence_chip.text() == "No structure to fit"


def test_confidence_chip_hidden_for_none_tier_with_winner(qapp: QApplication) -> None:
    card = _card()
    card.set_recommendation(_recommendation(confidence=ConfidenceTier.NONE))
    assert card._confidence_chip is None


def test_apply_button_uses_primary_qss(qapp: QApplication) -> None:
    card = _card()
    assert tokens.ACCENT_SOFT in card._apply_btn.styleSheet()


# ── Overlay plot title (recommended vs alternative selection) ───────────────


def test_plot_title_hidden_when_recommended_selected(qapp: QApplication) -> None:
    card = _card()
    card.set_plot_data(*_plot_arrays())
    card.set_recommendation(_recommendation())
    figure = card._plot_widget._figure
    assert figure.axes[0].get_title() == ""


def test_plot_title_shown_when_another_candidate_is_selected(qapp: QApplication) -> None:
    card = _card(_Selection("gaussian_constant"))
    card.set_plot_data(*_plot_arrays())
    card.set_recommendation(_recommendation())
    figure = card._plot_widget._figure
    assert figure.axes[0].get_title() == "Gaussian + Constant"


def test_residual_panel_says_so_when_a_cached_result_has_no_residuals(
    qapp: QApplication,
) -> None:
    """A project-restored recommendation carries no residual series — say why.

    The series is dropped at the persistence boundary (see
    docs/reference/project_files.rst); an empty axes would read as "the fit has
    no residuals" rather than "they were not stored".
    """
    from dataclasses import replace

    recommendation = _recommendation()
    winner = recommendation.recommended_assessment
    assert winner is not None
    recommendation = replace(
        recommendation,
        assessments=(
            replace(winner, fit_result=replace(winner.fit_result, residuals=None)),
            recommendation.assessments[1],
        ),
    )
    time = np.linspace(0.0, 8.0, 60)

    card = _card()
    card.set_plot_data(time, 0.2 * np.exp(-0.4 * time), np.full_like(time, 0.01))
    card.set_recommendation(recommendation)
    card._residuals_toggle.setChecked(True)

    figure = card._plot_widget._figure
    notes = [
        text.get_text()
        for axes in figure.axes
        if axes.get_title() == "Residuals"
        for text in axes.texts
    ]
    assert any("re-run the wizard" in note for note in notes)


def test_residual_axis_follows_the_recommendation_rebin_factor(qapp: QApplication) -> None:
    """A rebinned fit's residuals must be drawn against the rebinned axis.

    The wizard fits a value-rebinned copy of a large record, so one residual is
    one MERGED bin. Pairing them with the leading slice of the full time axis
    would squeeze the whole residual series into the first 1/factor of the
    record — the plot would read as a fit that stopped early.
    """
    from dataclasses import replace

    recommendation = _recommendation()
    winner = recommendation.recommended_assessment
    assert winner is not None
    time = np.linspace(0.0, 8.0, 60)
    rebinned_residuals = np.zeros(12)
    recommendation = replace(
        recommendation,
        rebin_factor=5,
        analysed_points=12,
        assessments=(
            replace(
                winner,
                fit_result=replace(winner.fit_result, residuals=rebinned_residuals),
            ),
            recommendation.assessments[1],
        ),
    )

    card = _card()
    card.set_plot_data(time, 0.2 * np.exp(-0.4 * time), np.full_like(time, 0.01))
    card.set_recommendation(recommendation)
    card._residuals_toggle.setChecked(True)

    figure = card._plot_widget._figure
    lines = [
        line
        for axes in figure.axes
        if axes.get_title() == "Residuals"
        for line in axes.get_lines()
        if len(line.get_xdata()) == rebinned_residuals.size
    ]
    assert lines, "the residual series must be drawn"
    x = np.asarray(lines[0].get_xdata(), dtype=float)
    # The full record's span, not its first fifth.
    assert x[-1] == pytest.approx(time[-1], abs=0.5)


# --------------------------------------------------------------------------- #
# On-demand dense curves. A build materialises curves only for the rows it
# exposes as its answer, so the card asks its owner for any other row it is
# pointed at rather than drawing a fit line it does not have.
# --------------------------------------------------------------------------- #


def _bare(assessment: CandidateAssessment) -> CandidateAssessment:
    """The same assessment as a build leaves a row it does not answer with."""
    from dataclasses import replace

    empty = np.array([], dtype=float)
    return replace(assessment, fitted_time=empty, fitted_curve=empty, component_curves=())


def test_recommended_row_draws_its_fit_line_immediately(qapp: QApplication) -> None:
    """The answer itself is materialised by the build, so it costs nothing here."""
    time, asym, error = _plot_arrays()
    requested: list[str] = []

    card = _card()
    card.curves_required.connect(requested.append)
    card.set_plot_data(time, asym, error)
    card.set_recommendation(_recommendation())

    assert requested == []
    labels = [line.get_label() for axes in card._plot_widget._figure.axes for line in axes.lines]
    assert "Fit" in labels


def test_selecting_a_row_without_curves_asks_the_owner_for_them(qapp: QApplication) -> None:
    """The card never builds a dense curve itself — it is far too expensive to draw.

    Selecting a row the build left bare emits ``curves_required`` with
    that row's key and draws the data alone; the owner is expected to build the
    curves off the GUI thread and hand them back via ``refresh_curves``.
    """
    from dataclasses import replace

    time, asym, error = _plot_arrays()
    recommendation = _recommendation(comparable=("gaussian_constant",))
    winner, alternative = recommendation.assessments
    recommendation = replace(recommendation, assessments=(winner, _bare(alternative)))
    requested: list[str] = []
    selection = _Selection()

    card = _card(selection)
    card.curves_required.connect(requested.append)
    card.set_plot_data(time, asym, error)
    card.set_recommendation(recommendation)
    assert requested == []

    selection.key = "gaussian_constant"
    card.redraw()

    assert requested == ["gaussian_constant"]
    labels = [line.get_label() for axes in card._plot_widget._figure.axes for line in axes.lines]
    assert "Fit" not in labels


def test_refresh_curves_draws_the_row_without_disturbing_the_selection(
    qapp: QApplication,
) -> None:
    """The answer to ``curves_required``: same ranking, one row filled in."""
    from dataclasses import replace

    time, asym, error = _plot_arrays()
    recommendation = _recommendation(comparable=("gaussian_constant",))
    winner, alternative = recommendation.assessments
    bare = replace(recommendation, assessments=(winner, _bare(alternative)))

    card = _card(_Selection("gaussian_constant"))
    card.set_plot_data(time, asym, error)
    card.set_recommendation(bare)

    requested: list[str] = []
    card.curves_required.connect(requested.append)
    card.refresh_curves(recommendation)

    assert card.selected_assessment().template.key == "gaussian_constant"
    assert requested == [], "a row that now has curves must not be requested again"
    fit_lines = [
        line
        for axes in card._plot_widget._figure.axes
        for line in axes.lines
        if line.get_label() == "Fit"
    ]
    assert fit_lines
    assert np.array_equal(
        np.asarray(fit_lines[0].get_ydata(), dtype=float), alternative.fitted_curve
    )


def test_residual_axis_uses_core_selected_times_with_middle_omissions(qapp):
    from dataclasses import replace

    recommendation = _recommendation()
    winner = recommendation.recommended_assessment
    selected_time = np.array([0.0, 0.8, 3.2, 7.2])
    result = replace(
        winner.fit_result,
        residuals=np.array([1.0, -1.0, 2.0, -2.0]),
        residual_time=selected_time,
        residual_sigma=np.ones(4),
    )
    recommendation = replace(recommendation, assessments=(replace(winner, fit_result=result),))
    card = _card()
    card.set_plot_data(np.linspace(0, 8, 41), np.zeros(41), np.ones(41))
    card.set_recommendation(recommendation)
    card._residuals_toggle.setChecked(True)
    lines = [
        line
        for axes in card._plot_widget._figure.axes
        if axes.get_title() == "Residuals"
        for line in axes.get_lines()
        if len(line.get_xdata()) == 4
    ]
    np.testing.assert_array_equal(lines[0].get_xdata(), selected_time)


@pytest.mark.parametrize("stored_curve", [False, True])
def test_failed_assessment_never_requests_or_labels_a_fit(qapp, stored_curve):
    from dataclasses import replace

    time, asym, error = _plot_arrays()
    recommendation = _recommendation(comparable=("gaussian_constant",))
    winner, alternative = recommendation.assessments
    failed = replace(
        alternative if stored_curve else _bare(alternative),
        fit_result=replace(
            alternative.fit_result, success=False, residuals=None, message="Work budget exceeded."
        ),
    )
    recommendation = replace(recommendation, assessments=(winner, failed))
    card = _card(_Selection("gaussian_constant"))
    requested = []
    card.curves_required.connect(requested.append)
    card.set_plot_data(time, asym, error)
    card.set_recommendation(recommendation)
    card._residuals_toggle.setChecked(True)
    card.redraw()
    assert requested == []
    axes = card._plot_widget._figure.axes
    assert len(axes) == 1
    assert "Fit" not in [line.get_label() for line in axes[0].lines]
    assert "work budget" in failed.fit_result.message.lower()

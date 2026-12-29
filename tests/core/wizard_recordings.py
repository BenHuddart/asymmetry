"""Recorded Global Fit Wizard recommendations, for GUI tests that only show or apply one.

Each recording is what the real search returns for a simulated series, stored as a
project stores it but without its curves, which :meth:`WizardRecording.load` rebuilds.
``test_global_fit_wizard_trend.py`` runs the same searches and checks the recordings
against them. When the wizard's answer changes on purpose, record it again with
``python -m tests.core.wizard_recordings``.
"""

from __future__ import annotations

import gzip
import json
from collections.abc import Callable
from dataclasses import dataclass, replace
from pathlib import Path

import pytest

from asymmetry.core.fitting.global_fit_wizard import (
    GlobalCandidateAssessment,
    GlobalFitWizardRecommendation,
    _with_dense_curves,
    build_global_fit_wizard_recommendation,
    deserialize_global_fit_wizard_recommendation,
    serialize_global_fit_wizard_recommendation,
)
from tests.core.sharing_series import TRANSITION, SimulatedSeries, hopping_series, two_line_series

_DIRECTORY = Path(__file__).resolve().parents[1] / "fixtures" / "wizard_recordings"


@dataclass(frozen=True)
class WizardRecording:
    """One simulated series, the search run on it, and the file holding the answer."""

    name: str
    series: Callable[[], SimulatedSeries]
    search: Callable[[SimulatedSeries], GlobalFitWizardRecommendation]

    @property
    def path(self) -> Path:
        return _DIRECTORY / f"{self.name}.json.gz"

    def load(self) -> tuple[SimulatedSeries, GlobalFitWizardRecommendation]:
        """The series and its recorded recommendation, with curves and residuals."""
        series = self.series()
        recorded = self._read()
        return series, replace(
            recorded,
            assessments=tuple(
                _with_dense_curves(assessment, series.datasets, base_by_run={})
                for assessment in recorded.assessments
            ),
        )

    def record(self) -> None:
        """Run the search and store its answer."""
        found = self.search(self.series())
        without_curves = replace(
            found,
            assessments=tuple(
                replace(assessment, fitted_curves_by_run={}, component_curves_by_run={})
                for assessment in found.assessments
            ),
        )
        payload = json.dumps(serialize_global_fit_wizard_recommendation(without_curves))
        # No timestamp, so recording the same answer again leaves the file as it was.
        self.path.write_bytes(gzip.compress(payload.encode(), mtime=0))

    def assert_matches(self, found: GlobalFitWizardRecommendation) -> None:
        """Fail when the search no longer gives the recorded answer.

        Every rung is compared by its roles and verdict. Numbers are compared on the
        recommended rung only: a rejected sharing pattern may stop at its call limit
        before it converges, so its values are not reproducible between platforms.
        """
        recorded = self._read()
        remedy = "run `python -m tests.core.wizard_recordings` if the new answer is right"
        assert _verdicts(found) == _verdicts(recorded), remedy
        ours, theirs = found.recommended_assessment, recorded.recommended_assessment
        assert _measures(ours) == pytest.approx(_measures(theirs), abs=0.01), remedy
        for run, result in theirs.fit_results_by_run.items():
            for name, error in result.uncertainties.items():
                assert ours.fit_results_by_run[run].parameters[name].value == pytest.approx(
                    result.parameters[name].value, abs=0.1 * error
                ), f"{name} on run {run}: {remedy}"

    def _read(self) -> GlobalFitWizardRecommendation:
        return deserialize_global_fit_wizard_recommendation(
            json.loads(gzip.decompress(self.path.read_bytes()))
        )


def _measures(assessment: GlobalCandidateAssessment) -> dict[str, float | bool]:
    """What the GUI shows for a rung: costs in σ, χ²ᵣ, trend qualities and residual gates."""
    rung = assessment.rung
    return {
        "series cost": rung.series_cost,
        "all-local χ²ᵣ": rung.all_local_chi2r,
        **{f"cost of run {run}": cost for run, cost in rung.run_costs.items()},
        **{f"trend of {name}": trace.quality for name, trace in rung.trend.parameters.items()},
        **{f"gate of run {run.run_number}": run.gate_passed for run in assessment.run_diagnostics},
    }


def _verdicts(recommendation: GlobalFitWizardRecommendation) -> dict[str, object]:
    def verdict(assessment: GlobalCandidateAssessment) -> tuple[object, ...]:
        rung = assessment.rung
        return (
            assessment.template.model.to_dict(),
            assessment.applied_roles,
            rung.exempt_runs,
            rung.preselected,
            rung.within_tolerance,
            rung.amplitude_unshareable_runs,
        )

    return {
        "computation_revision": recommendation.computation_revision,
        "recommended_key": recommendation.recommended_key,
        "comparable_keys": recommendation.comparable_keys,
        "summary": recommendation.summary,
        "rungs": {
            assessment.selection_key: verdict(assessment)
            for assessment in recommendation.sorted_rungs()
        },
    }


#: Copper-like hopping: amplitude, background and Δ shared, runs 3 and 8 keeping their
#: own amplitude (10 % more asymmetry), and an exponential that fits far worse.
OUTLIER_HOPPING = WizardRecording(
    "outlier_hopping",
    lambda: hopping_series(runs=12, amplitude_scale={3: 1.1, 8: 1.1}),
    lambda series: build_global_fit_wizard_recommendation(
        series.datasets, selected_template_keys=("dynamic_gkt_constant", "exp_constant")
    ),
)

#: Two lines whose fraction changes through a transition: only their total is shared.
SHARED_TOTAL = WizardRecording(
    "shared_total",
    lambda: two_line_series(TRANSITION, fixed=()),
    lambda series: build_global_fit_wizard_recommendation(
        series.datasets,
        series.model,
        current_values={parameter.name: parameter.value for parameter in series.base_by_run[1]},
        current_parameter_types={"phase_1": "Fixed", "phase_3": "Fixed"},
        selected_template_keys=("current_model",),
    ),
)


if __name__ == "__main__":
    for recording in (OUTLIER_HOPPING, SHARED_TOTAL):
        recording.record()

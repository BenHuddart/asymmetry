"""Preserve historical Batch results without inferring acquisition setpoints."""

import pytest

from asymmetry.core import computation
from asymmetry.core.data.acquisition import ContentIdentity
from asymmetry.core.fitting.composite import CompositeModel
from asymmetry.core.project import CURRENT_SCHEMA_VERSION, load_prepared_project, save_project
from asymmetry.core.project.preparation import ProjectValidationError, prepare_project
from asymmetry.core.representation.base import RepresentationType
from asymmetry.core.representation.series import FitSeries
from asymmetry.core.workflow.global_fit import shared_parameter_series


def _published_batch(key: str, members: list[int]) -> FitSeries:
    return FitSeries(
        key,
        RepresentationType.TIME_FB_ASYMMETRY,
        member_run_numbers=members,
        canonical_model=CompositeModel(["Exponential"]).to_dict(),
        param_roles={"Lambda": "global"},
        results_by_run={
            member: {
                "success": True,
                "computation_revision": computation.COMPUTATION_REVISION,
                "temperature_setpoint_k": 264.375,
                "parameters": {"Lambda": 0.4},
                "uncertainties": {"Lambda": 0.02},
                "params_at_bound": [],
                "quality_flags": [],
            }
            for member in members
        },
        fit_publication_id=f"{key}-publication",
    )


def test_shared_trend_rows_survive_lost_combination_and_second_open(tmp_path):
    sources = [_published_batch("warm", [10, 11]), _published_batch("cold", [12, 13])]
    names = {source.batch_id: source.batch_id for source in sources}
    trend = shared_parameter_series("shared-trend", sources, names, "Lambda")
    assert isinstance(trend, FitSeries)
    captured = trend.to_dict()
    path = tmp_path / "shared-trend.asymp"
    state = {"schema_version": CURRENT_SCHEMA_VERSION, "datasets": [], "batches": [captured]}
    save_project(state, path)
    reopened = load_prepared_project(path)
    reopened.model.forget_runs({-1, -2})
    reopened.model.write_to_project_state(reopened.state)
    save_project(reopened.state, path)

    twice_opened = load_prepared_project(path).model.batch("shared-trend")
    assert twice_opened.to_dict() == captured
    assert twice_opened.source_runs() == []


@pytest.mark.parametrize("alias", [False, True], ids=["same-run", "same-file-under-another-row"])
def test_shared_trend_refuses_shared_acquisition_membership(alias):
    cold_member = 12 if alias else 11
    sources = [_published_batch("warm", [10, 11]), _published_batch("cold", [cold_member, 13])]
    if alias:
        identity = ContentIdentity("a" * 64).to_dict()
        for source, member in zip(sources, (11, cold_member), strict=True):
            source.results_by_run[member]["input_attribution"] = {
                "effective_recipe": {
                    "source": {
                        "source_file": f"alias-{member}.nxs",
                        "run_number": 11,
                        "content_identity": identity,
                    }
                }
            }
    names = {source.batch_id: source.batch_id for source in sources}

    refusal = shared_parameter_series("shared-trend", sources, names, "Lambda")

    assert isinstance(refusal, str)
    assert str(cold_member) in refusal and "warm" in refusal and "cold" in refusal


def test_v45_batch_keeps_display_temperature_without_inventing_file_setpoint(tmp_path):
    batches = [
        FitSeries(
            f"batch-{member}",
            RepresentationType.TIME_FB_ASYMMETRY,
            member_run_numbers=[member],
            canonical_model=CompositeModel(["Exponential"]).to_dict(),
            param_roles={"Lambda": "global"},
            results_by_run={
                member: {
                    "success": True,
                    "temperature": 280.0,
                    "parameters": {"Lambda": 0.4},
                    "uncertainties": {"Lambda": 0.02},
                },
            },
        ).to_dict()
        for member in (1, 2)
    ]
    project = tmp_path / "legacy.asymp"
    save_project({"schema_version": 45, "datasets": [], "batches": batches}, project)
    prepared = load_prepared_project(project)

    assert prepared.state["schema_version"] == CURRENT_SCHEMA_VERSION
    sources = list(prepared.model.batches.values())
    labels = {source.batch_id: source.batch_id for source in sources}
    for (member, source), payload in zip(enumerate(sources, start=1), batches, strict=True):
        assert source.fit_publication_id is None
        assert not source.shared_trend_sources
        assert source.results_by_run[member]["temperature"] == 280.0
        assert prepared.state["batches"][member - 1]["fit_publication_id"] is None
        assert "fit_publication_id" not in payload
    refusal = shared_parameter_series("batch-derived", sources, labels, "Lambda")
    assert (
        refusal
        == "batch-1 is missing recorded file setpoints. Run the Batch series again to capture them."
    )


def test_project_rejects_a_shared_trend_row_without_its_source_publication():
    state = {
        "schema_version": CURRENT_SCHEMA_VERSION,
        "datasets": [],
        "batches": [
            {
                "batch_id": "batch-trend",
                "rep_type": "time_fb_asymmetry",
                "member_run_numbers": [-1, -2],
                "shared_trend_sources": {"-1": {"series_id": "batch-1", "publication_id": "p1"}},
            }
        ],
    }
    with pytest.raises(ProjectValidationError, match=r"shared_trend_sources: .*each row"):
        prepare_project(state)

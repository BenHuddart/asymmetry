"""Saved MaxEnt stop reasons survive loading and saving a project."""

from dataclasses import replace

import numpy as np
import pytest

from asymmetry.core import computation
from asymmetry.core.maxent import MaxEntConfig, engine, maxent, reconstruct_group_signals
from asymmetry.core.project.schema import CURRENT_SCHEMA_VERSION, load_project, save_project
from asymmetry.core.representation import RepresentationType
from asymmetry.core.representation.project_model import ProjectModel
from tests.core.test_maxent import _synthetic_run


@pytest.mark.parametrize("reason", ["converged", "diverged", None])
def test_maxent_history_preserves_recorded_stop_reason(tmp_path, reason):
    recorded = {
        "computation_revision": "22",
        "cycles": 7,
        "diagnostics": {"cycles": [6, 7], "chi2": [123.0, 123.1]},
    }
    if reason is not None:
        recorded["stop_reason"] = reason
    state = {
        "schema_version": 45,
        "datasets": [
            {
                "run_number": 77,
                "representations": {
                    "freq_maxent": {
                        "recipe": {"maxent_config": {"outer_cycles": 2, "n_spectrum_points": 64}},
                        "result_metadata": recorded,
                    }
                },
            }
        ],
    }
    path = tmp_path / "maxent.asymp"
    save_project(state, path)
    restored = load_project(path)
    assert restored["schema_version"] == CURRENT_SCHEMA_VERSION
    model = ProjectModel.from_project_state(restored)
    spectrum = model.representation(77, RepresentationType.FREQ_MAXENT)
    assert not computation.is_current(spectrum.result_metadata["computation_revision"])
    assert spectrum.result_metadata == recorded
    assert spectrum.datasets() == []
    run = replace(_synthetic_run(), run_number=77)
    (curve,) = spectrum.ensure_computed(run, replace_history=False)
    assert curve.metadata["maxent_cycles"] == curve.metadata["maxent_stopping_cycle"] == 2
    assert curve.metadata["maxent_stop_reason"] == "max_cycles"
    assert "maxent_stop_evidence" not in curve.metadata
    archive = {"cycles": 7, "chi2": 123.1}
    if reason is not None:
        archive["stop_reason"] = reason
    assert curve.metadata["maxent_recorded_stop"] == archive
    assert spectrum.result_metadata == recorded
    model.write_to_project_state(restored)
    save_project(restored, path)
    assert (
        load_project(path)["datasets"][0]["representations"]["freq_maxent"]["result_metadata"]
        == recorded
    )


def test_saved_replay_recovers_later_accepted_plateau(tmp_path, monkeypatch):
    run = _synthetic_run()
    config = MaxEntConfig(
        n_spectrum_points=128,
        f_min_mhz=0.2,
        f_max_mhz=3.0,
        auto_window=False,
        inner_iterations=4,
        fit_phases=False,
    )
    first = maxent(run, config, cycles=60)
    assert first.stop_reason == "plateau"
    assert first.state.cycle == first.stopping_cycle
    retained = maxent(run, config, state=first.state, cycles=1)
    assert retained.state.cycle > first.state.cycle
    residual_payload = engine._residual_payload

    def rise_on_continuation(state, *args, **kwargs):
        predictions, chi2, n_obs = residual_payload(state, *args, **kwargs)
        if state.cycle == retained.state.cycle:
            chi2 = retained.diagnostics.chi2[-1] * 1.002
        return predictions, chi2, n_obs

    with monkeypatch.context() as patch:
        patch.setattr(engine, "_residual_payload", rise_on_continuation)
        stopped = maxent(run, config, state=retained.state, cycles=1)
    assert stopped.stop_reason == "plateau"
    assert stopped.stopping_cycle == stopped.state.cycle + 1

    state = {"schema_version": CURRENT_SCHEMA_VERSION, "datasets": [{"run_number": run.run_number}]}
    model = ProjectModel.from_project_state(state)
    owner = model.ensure_dataset(run.run_number)
    metadata = {
        "computation_revision": stopped.computation_revision,
        "cycles": stopped.state.cycle,
        "diagnostics": stopped.diagnostics.to_dict(),
        "stop_reason": stopped.stop_reason,
        "stopping_cycle": stopped.stopping_cycle,
        "stop_evidence": stopped.metadata["maxent_stop_evidence"],
    }
    for rep_type in (RepresentationType.FREQ_MAXENT, RepresentationType.TIME_MAXENT_RECON):
        rep = owner.ensure(rep_type)
        rep.recipe = {"maxent_config": config.replay_recipe(retained.state.cycle)}
        rep.result_metadata = metadata.copy()
    model.write_to_project_state(state)
    path = tmp_path / "accepted-plateau.asymp"
    save_project(state, path)
    reopened = ProjectModel.from_project_state(load_project(path))
    frequency = reopened.representation(run.run_number, RepresentationType.FREQ_MAXENT)
    reconstruction = reopened.representation(run.run_number, RepresentationType.TIME_MAXENT_RECON)

    native_replay = maxent(run, frequency.maxent_config())
    assert native_replay.state.cycle == retained.state.cycle
    assert native_replay.state.phases == retained.state.phases
    assert native_replay.state.amplitudes == retained.state.amplitudes
    assert native_replay.state.backgrounds == retained.state.backgrounds
    assert native_replay.metadata["maxent_chi2"] == retained.metadata["maxent_chi2"]
    (restored_spectrum,) = frequency.ensure_computed(run, replace_history=False)
    np.testing.assert_array_equal(restored_spectrum.asymmetry, retained.spectrum)
    assert restored_spectrum.computation_revision == computation.COMPUTATION_REVISION
    for key in ("cycles", "stop_reason", "stopping_cycle", "stop_evidence"):
        assert restored_spectrum.metadata[f"maxent_{key}"] == metadata[key]
    assert "maxent_recorded_stop" not in restored_spectrum.metadata
    assert not restored_spectrum.metadata["maxent_diverged"]
    assert not restored_spectrum.metadata["maxent_converged"]
    expected_groups = reconstruct_group_signals(retained.maxent_input, retained.state)
    restored_groups = reconstruction.ensure_computed(run, replace_history=False)
    assert {curve.metadata["group_id"] for curve in restored_groups} == expected_groups.keys()
    for curve in restored_groups:
        expected = expected_groups[curve.metadata["group_id"]]
        np.testing.assert_array_equal(curve.metadata["maxent_model"], expected.model)
        np.testing.assert_array_equal(curve.metadata["maxent_residual"], expected.residual)
        assert curve.metadata["maxent_group_chi2"] == expected.chi2
    assert frequency.result_metadata == reconstruction.result_metadata
    assert all(
        frequency.result_metadata[key] == metadata[key]
        for key in ("cycles", "stop_reason", "stopping_cycle", "stop_evidence")
    )
    frequency.result_metadata.pop("stop_evidence")
    frequency.cache_datasets([restored_spectrum], replace_history=False)
    assert "maxent_stop_evidence" not in restored_spectrum.metadata

    frequency.result_metadata["diagnostics"]["chi2"][-1] += 1.0
    frequency.invalidate()
    (mismatched,) = frequency.ensure_computed(run, replace_history=False)
    assert mismatched.metadata["maxent_stop_reason"] == "max_cycles"
    assert mismatched.metadata["maxent_chi2"] == retained.metadata["maxent_chi2"]
    assert "maxent_stop_evidence" not in mismatched.metadata
    assert mismatched.metadata["maxent_recorded_stop"] == {
        "cycles": stopped.state.cycle,
        "stopping_cycle": stopped.stopping_cycle,
        "stop_reason": "plateau",
        "chi2": retained.metadata["maxent_chi2"] + 1.0,
    }

    exact_config = config.replay_recipe(2)
    expected = maxent(run, exact_config)
    for rep in (frequency, reconstruction):
        rep.recipe["maxent_config"] = exact_config
        rep.invalidate()
        rep.ensure_computed(run, replace_history=True)
        assert rep.result_metadata["cycles"] == rep.result_metadata["stopping_cycle"] == 2
        assert rep.result_metadata["stop_reason"] == "max_cycles"
        assert rep.result_metadata["stop_evidence"] is None
        assert rep.result_metadata["computation_revision"] == computation.COMPUTATION_REVISION
    spectrum = frequency.primary
    np.testing.assert_array_equal(spectrum.asymmetry, expected.spectrum)
    assert spectrum.metadata["maxent_stop_reason"] == "max_cycles"
    assert spectrum.metadata["maxent_cycles"] == spectrum.metadata["maxent_stopping_cycle"] == 2
    assert spectrum.metadata["maxent_chi2"] == expected.metadata["maxent_chi2"]
    assert reconstruction.result_metadata["maxent_chi2"] == expected.metadata["maxent_chi2"]

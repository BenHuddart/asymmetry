"""Poisson count fits that carry an applied deadtime table as a fixed live fraction."""

import json
import pickle

import numpy as np
import pytest

from asymmetry.core.data.combine import combine_runs, reduce_combined_run
from asymmetry.core.data.dataset import Histogram, MuonDataset, Run
from asymmetry.core.fitting import process_pool
from asymmetry.core.fitting.count_domain import (
    fb_overlay_curves,
    fit_fb_alpha,
    fit_single_histogram,
    single_histogram_overlay,
)
from asymmetry.core.fitting.count_inputs import build_count_groups, group_observations
from asymmetry.core.fitting.grouped_time_domain import fit_grouped_series, fit_grouped_time_domain
from asymmetry.core.fitting.likelihood import FitInputError, Objective, PoissonCounts
from asymmetry.core.fitting.parameters import Parameter, ParameterSet
from asymmetry.core.fitting.result_payload import _deserialize_fit_result, _serialize_fit_result
from asymmetry.core.fitting.result_summary import fit_result_summary
from asymmetry.core.project.schema import CURRENT_SCHEMA_VERSION, migrate_to_current
from asymmetry.core.representation import FitSeries, RepresentationType
from asymmetry.core.utils.constants import MUON_LIFETIME_US

WIDTH_US = 0.016
TAU_US = (0.012, 0.045, 0.02, 0.05)
SHARES = (0.35, 0.65, 0.6, 0.4)
#: Large enough that rounding the means to integers is far below 1e-4.
FRAMES = 1e9
TRUTH = {"N0": 4e9, "background": 4e6, "A": 22.0, "frequency": 0.35, "rate": 0.15}


def _percent(t, A, frequency, rate):  # noqa: N803
    return A * np.exp(-rate * t) * np.cos(2 * np.pi * frequency * t)


def _polarization(t, frequency, rate, phase=0.0):
    return np.exp(-rate * t) * np.cos(2 * np.pi * frequency * t + phase)


def _dataset(counts, *, tau=TAU_US, bunch=1, frames=FRAMES, run=7, correct=True, excluded=()):
    """Detectors 1-2 form the forward group and 3-4 the backward group."""
    grouping = {
        "groups": {1: [1, 2], 2: [3, 4]},
        "group_names": {1: "Forward", 2: "Backward"},
        "excluded_detectors": list(excluded),
        "good_frames": frames,
        "bunching_factor": bunch,
        "deadtime_correction": correct,
        "deadtime_mode": "manual" if correct else "off",
        "dead_time_us": list(tau),
    }
    histograms = [
        Histogram(np.asarray(trace, dtype=float), bin_width=WIDTH_US, t0_bin=0) for trace in counts
    ]
    source = Run(run_number=run, histograms=histograms, grouping=grouping, metadata={})
    empty = np.array([])
    return MuonDataset(empty, empty, empty, metadata={"run_number": run}, run=source)


def _recorded(true_counts, tau, frames):
    """Non-paralysable mean n = N/(1 + Nτ/(Δt·F)), rounded to whole counts."""
    tau = np.asarray(tau)[:, None]
    return np.round(true_counts / (1 + true_counts * tau / (WIDTH_US * frames)))


def _noiseless(*, bunch=1, tau=TAU_US, frames=FRAMES, truth=TRUTH, bins=800, **settings):
    """Unequal detector means whose corrected sum is exactly the model at each merged-bin centre.

    Counts are flat inside each merged bin. The model is evaluated at the merged
    centre, so any curvature inside the bin would shift the amplitude and phase
    by the same amount with or without deadtime.
    """
    centres = np.arange(bins).reshape(-1, bunch).mean(axis=1) * WIDTH_US
    traces = []
    for sign, shares in ((1, SHARES[:2]), (-1, SHARES[2:])):
        signal = _percent(centres, truth["A"], truth["frequency"], truth["rate"]) / 100
        packed = truth["N0"] * np.exp(-centres / MUON_LIFETIME_US) * (1 + sign * signal)
        per_bin = np.repeat((packed + truth["background"]) / bunch, bunch)
        traces += [share * per_bin for share in shares]
    return _dataset(
        _recorded(np.array(traces), tau, frames), tau=tau, bunch=bunch, frames=frames, **settings
    )


def _params(truth=TRUTH, *extra):
    return ParameterSet(
        [
            Parameter("N0", truth["N0"] * 1.02, min=0),
            Parameter("background", truth["background"] * 1.05, min=0),
            Parameter("A", truth["A"] * 0.97),
            Parameter("frequency", truth["frequency"] * 1.005),
            Parameter("rate", truth["rate"] * 1.04, min=0),
            *extra,
        ]
    )


def _assert_recovers(parameters, truth, names=tuple(TRUTH), rel=1e-4):
    for name in names:
        assert parameters[name].value == pytest.approx(truth[name], rel=rel), name


def _group(dataset, group_id=1, **settings):
    return next(
        g
        for g in build_count_groups(dataset, [1, 2], lifetime_corrected=False, **settings)
        if g.group_id == group_id
    )


@pytest.mark.parametrize("bunch", [1, 4])
def test_single_histogram_recovers_generating_parameters(bunch):
    dataset = _noiseless(bunch=bunch)
    observations = group_observations(_group(dataset), Objective.POISSON)
    assert observations.live_fraction.min() < 0.9
    result = fit_single_histogram(dataset, 1, _percent, _params())
    assert result.success
    _assert_recovers(result.parameters, TRUTH)


@pytest.mark.parametrize("bunch", [1, 4])
def test_forward_backward_recovers_generating_parameters(bunch):
    params = _params(
        TRUTH,
        Parameter("alpha", 1.05, min=0.1, max=10),
        Parameter("background_b", TRUTH["background"] * 0.95, min=0),
    )
    result = fit_fb_alpha(_noiseless(bunch=bunch), 1, 2, _percent, params)
    assert result.success, result.message
    _assert_recovers(result.shared_parameters, TRUTH, ("N0", "A", "frequency", "rate"))
    assert result.shared_parameters["alpha"].value == pytest.approx(1.0, rel=1e-4)


def _grouped_initial(truth):
    return {
        gid: ParameterSet(
            [
                Parameter("N0", truth["N0"] * 1.02, min=0),
                Parameter("background", truth["background"] * 1.05, min=0),
                Parameter("amplitude", 0.21 * sign, min=-1, max=1),
                Parameter("relative_phase", 0.0, fixed=True),
                Parameter("frequency", truth["frequency"] * 1.005),
                Parameter("rate", truth["rate"] * 1.04, min=0),
            ]
        )
        for gid, sign in ((1, 1), (2, -1))
    }


_NUISANCES = ["N0", "background", "amplitude", "relative_phase"]


def _assert_grouped(member, group_id, truth):
    _assert_recovers(member.parameters, truth, ("N0", "background", "frequency", "rate"))
    sign = 1 if group_id == 1 else -1
    assert member.parameters["amplitude"].value == pytest.approx(sign * 0.22, rel=1e-4)


def test_grouped_fit_recovers_generating_parameters():
    groups = build_count_groups(_noiseless(bunch=4), [1, 2], lifetime_corrected=False)
    result = fit_grouped_time_domain(
        groups,
        _polarization,
        global_params=["frequency", "rate"],
        local_params=_NUISANCES,
        initial_params=_grouped_initial(TRUTH),
        cost="poisson",
    )
    assert result.success, result.message
    for group_id, member in result.group_results.items():
        _assert_grouped(member, group_id, TRUTH)


@pytest.mark.parametrize("path", ["sequential", "workers", "joint", "blocks", "block-workers"])
def test_every_series_solver_carries_each_member_live_fraction(path, monkeypatch):
    """Runs with different losses share a frequency only when each uses its own fraction."""
    from asymmetry.core.fitting import grouped_time_domain

    monkeypatch.setattr(process_pool, "_startup_estimate_s", 0.0)
    monkeypatch.setattr(grouped_time_domain, "_grouped_global_is_large", lambda *_, **__: True)
    truths = {
        run: {**TRUTH, "N0": level * TRUTH["N0"], "rate": rate}
        for run, level, rate in ((11, 0.1, 0.12), (12, 0.5, 0.18), (13, 1.0, 0.25))
    }
    members = {
        run: build_count_groups(_noiseless(truth=t, run=run), [1, 2], lifetime_corrected=False)
        for run, t in truths.items()
    }
    is_global = path in ("joint", "blocks", "block-workers")
    result = fit_grouped_series(
        "global" if is_global else "batch",
        members,
        _polarization,
        global_params=["frequency", "rate"],
        local_params=_NUISANCES,
        initial_params={run: _grouped_initial(t) for run, t in truths.items()},
        seeding="as_provided",
        cost="poisson",
        max_workers=3 if "workers" in path else 1,
        block_separable=path.startswith("block"),
        **({"cross_run_local_params": ["rate"]} if is_global else {}),
    )
    assert result.success, result.message
    assert len(result.member_results) == 6
    for key, member in result.member_results.items():
        truth = truths[result.member_source_run[key]]
        _assert_grouped(member, result.member_group_id[key], truth)
        assert member.chi_squared < 1e-3


@pytest.mark.parametrize("bunch", [1, 4])
def test_objective_and_gradient_match_independent_calculation(bunch):
    from asymmetry.core.fitting.likelihood import poisson_deviance

    rng = np.random.default_rng(466)
    truth = {**TRUTH, "N0": 900.0, "background": 2.0}
    base = _noiseless(truth={**truth, "N0": 9e5, "background": 2e3}, frames=20000 * 1e3)
    counts = np.array([rng.poisson(h.counts / 1e3) for h in base.run.histograms])
    dataset = _dataset(counts, bunch=bunch, frames=20000)
    observations = group_observations(_group(dataset), Objective.POISSON)

    # Written from the definitions, one detector and one raw bin at a time.
    raw, corrected = [], []
    for start in range(0, counts.shape[1] - bunch + 1, bunch):
        n = c = 0.0
        for detector in (0, 1):
            for j in range(start, start + bunch):
                value = float(counts[detector, j])
                n += value
                c += value / (1 - value * TAU_US[detector] / (WIDTH_US * 20000))
        raw.append(n)
        corrected.append(c)
    raw, corrected = np.array(raw), np.array(corrected)
    live = np.array([n / c if n else 1.0 for n, c in zip(raw, corrected)])
    np.testing.assert_array_equal(observations.counts, raw)
    np.testing.assert_allclose(observations.live_fraction, live, rtol=1e-13)

    t = observations.time

    def mean(n0, a):
        return n0 * np.exp(-t / MUON_LIFETIME_US) * (1 + _percent(t, a, 0.35, 0.15) / 100) + 2.0

    def deviance(n0, a):
        return poisson_deviance(observations.counts, observations.expected(mean(n0, a)))

    n0, a = 1.03 * 900 * bunch, 20.0
    mu = live * mean(n0, a)
    log_term = np.array([n * np.log(n / m) if n else 0.0 for n, m in zip(raw, mu)])
    assert deviance(n0, a) == pytest.approx(2 * np.sum(mu - raw + log_term), rel=1e-10)
    slope = {
        "n0": np.exp(-t / MUON_LIFETIME_US) * (1 + _percent(t, a, 0.35, 0.15) / 100),
        "a": n0 * np.exp(-t / MUON_LIFETIME_US) * _percent(t, 1.0, 0.35, 0.15) / 100,
    }
    expected = {name: 2 * np.sum((1 - raw / mu) * live * d) for name, d in slope.items()}
    numeric = {
        "n0": (deviance(n0 + 0.01, a) - deviance(n0 - 0.01, a)) / 0.02,
        "a": (deviance(n0, a + 1e-3) - deviance(n0, a - 1e-3)) / 2e-3,
    }
    for name, value in expected.items():
        assert numeric[name] == pytest.approx(value, rel=1e-6)


@pytest.mark.parametrize("tau", [(0.0,) * 4, None])
def test_zero_table_and_correction_off_fit_identically(tau):
    dataset = _noiseless(bunch=4)
    table = _dataset(
        [h.counts for h in dataset.run.histograms], tau=tau or TAU_US, correct=bool(tau)
    )
    reference = _dataset([h.counts for h in dataset.run.histograms], bunch=1, correct=False)
    first = fit_single_histogram(table, 1, _percent, _params())
    second = fit_single_histogram(reference, 1, _percent, _params())
    assert first.chi_squared == second.chi_squared
    np.testing.assert_array_equal(first.residuals, second.residuals)
    assert first.uncertainties == second.uncertainties


def test_correction_off_keeps_the_raw_observation_unscaled():
    dataset = _noiseless()
    dataset.run.grouping["deadtime_correction"] = False
    observations = group_observations(_group(dataset), Objective.POISSON)
    assert observations.live_fraction is None
    model = np.arange(observations.counts.size, dtype=float)
    assert observations.expected(model) is model


def test_signed_coefficients_recover_generating_parameters():
    tau = (-0.03, 0.05, 0.02, -0.01)
    dataset = _noiseless(bunch=4, tau=tau)
    observations = group_observations(_group(dataset, 2), Objective.POISSON)
    assert np.all(observations.live_fraction > 0)
    result = fit_single_histogram(dataset, 1, _percent, _params())
    assert result.success
    _assert_recovers(result.parameters, TRUTH)


@pytest.mark.parametrize("bunch", [1, 4])
def test_empty_bins_and_silent_detectors(bunch):
    """Bins 0-3 are empty, 4-7 mix empty and occupied, and detector 2 never counts."""
    counts = np.zeros((4, 12))
    counts[0, 5:] = 6
    counts[2:] = 3
    observations = group_observations(
        _group(_dataset(counts, bunch=bunch, frames=100)), Objective.POISSON
    )
    live = 1 - 6 * TAU_US[0] / (WIDTH_US * 100)
    occupied = observations.counts > 0
    np.testing.assert_array_equal(observations.counts[~occupied], 0)
    np.testing.assert_array_equal(observations.live_fraction[~occupied], 1)
    np.testing.assert_allclose(observations.live_fraction[occupied], live, rtol=1e-14)
    np.testing.assert_array_equal(observations.counts, counts[0].reshape(-1, bunch).sum(axis=1))


def test_excluded_detector_contributes_to_neither_total():
    rng = np.random.default_rng(3)
    counts = rng.poisson(50, (4, 40))
    observations = group_observations(
        _group(_dataset(counts, frames=20000, excluded=[2])), Objective.POISSON
    )
    np.testing.assert_array_equal(observations.counts, counts[0])
    np.testing.assert_allclose(
        observations.live_fraction, 1 - counts[0] * TAU_US[0] / (WIDTH_US * 20000), rtol=1e-14
    )


def test_plain_sum_corrects_each_acquisition_with_its_own_frames():
    runs = [
        _noiseless(frames=frames, truth={**TRUTH, "N0": n0, "background": bg}, run=run).run
        for run, frames, n0, bg in ((21, 1e9, 4e9, 3e6), (22, 2.5e8, 2e9, 1e6))
    ]
    dataset = reduce_combined_run(combine_runs(runs))
    observations = group_observations(_group(dataset), Objective.POISSON)
    np.testing.assert_array_equal(
        observations.counts, sum(h.counts for run in runs for h in run.histograms[:2])
    )
    truth = {**TRUTH, "N0": 6e9, "background": 4e6}
    result = fit_single_histogram(dataset, 1, _percent, _params(truth))
    assert result.success
    _assert_recovers(result.parameters, truth)


@pytest.mark.parametrize("scales", [[1, 2], [1, -1]])
def test_weighted_and_subtracted_runs_stay_rejected(scales):
    runs = [_noiseless(run=run).run for run in (21, 22)]
    dataset = reduce_combined_run(combine_runs(runs, scales=scales))
    with pytest.raises(FitInputError, match="retained-variance arithmetic"):
        group_observations(_group(dataset), Objective.POISSON)


def test_lifetime_corrected_counts_stay_rejected():
    group = build_count_groups(_noiseless(), [1], lifetime_corrected=True)[0]
    with pytest.raises(FitInputError, match="lifetime-corrected"):
        group_observations(group, Objective.POISSON)


@pytest.mark.parametrize("dt0", [Parameter("DT0", 0.0), Parameter("DT0", 0.01, fixed=True)])
@pytest.mark.parametrize("entry", ["single", "fb"])
def test_table_and_fitted_deadtime_are_rejected_together(entry, dt0):
    params = _params(TRUTH, dt0)
    with pytest.raises(FitInputError, match="already applied as a live fraction"):
        if entry == "single":
            fit_single_histogram(_noiseless(), 1, _percent, params)
        else:
            params.add(Parameter("alpha", 1.0, min=0.1, max=10))
            params.add(Parameter("background_b", TRUTH["background"], min=0))
            fit_fb_alpha(_noiseless(), 1, 2, _percent, params)


def test_table_with_deadtime_parameter_fixed_at_zero_is_accepted():
    params = _params(TRUTH, Parameter("DT0", 0.0, fixed=True))
    result = fit_single_histogram(_noiseless(), 1, _percent, params)
    assert result.success
    _assert_recovers(result.parameters, TRUTH)


def test_observation_window_and_pickle_keep_fraction_aligned():
    group = _group(_noiseless())
    full = group_observations(group, Objective.POISSON)
    window = group_observations(group, Objective.POISSON, t_min=1.0, t_max=5.0)
    mask = (full.time >= 1.0) & (full.time <= 5.0)
    np.testing.assert_array_equal(window.live_fraction, full.live_fraction[mask])
    restored = pickle.loads(pickle.dumps(window))
    assert isinstance(restored, PoissonCounts)
    np.testing.assert_array_equal(restored.live_fraction, window.live_fraction)
    assert not restored.live_fraction.flags.writeable


def test_fit_identity_follows_the_live_fraction():
    from asymmetry.core.fitting.input_attribution import fit_input_attribution

    counts = [h.counts for h in _noiseless().run.histograms]
    identities = {
        fit_input_attribution(group_observations(_group(dataset), Objective.POISSON))["identity"]
        for dataset in (
            _dataset(counts),
            _dataset(counts, tau=[0.5 * tau for tau in TAU_US]),
            _dataset(counts, correct=False),
        )
    }
    assert len(identities) == 3


@pytest.mark.parametrize("bad", [0.0, -0.1, np.nan, np.inf])
def test_live_fraction_must_be_finite_and_positive(bad):
    with pytest.raises(FitInputError, match="live fraction"):
        PoissonCounts([0.0, 0.1], [1, 2], "raw", live_fraction=[1.0, bad])


@pytest.mark.parametrize("cost", ["poisson", "gaussian"])
def test_overlays_land_on_the_displayed_corrected_counts(cost):
    """Noiseless, so the fitted curve must coincide with the plotted trace."""
    dataset = _noiseless(bunch=4)
    displayed = build_count_groups(dataset, [1, 2], lifetime_corrected=True)
    single = fit_single_histogram(dataset, 1, _percent, _params(), cost=cost)
    _, curve = single_histogram_overlay(dataset, 1, single)[1]
    np.testing.assert_allclose(curve, displayed[0].counts, rtol=1e-4)
    params = _params(
        TRUTH, Parameter("alpha", 1.0, min=0.1), Parameter("background_b", TRUTH["background"])
    )
    joint = fit_fb_alpha(dataset, 1, 2, _percent, params, cost=cost)
    curves = fb_overlay_curves(dataset, 1, 2, joint)
    for group in displayed:
        np.testing.assert_allclose(curves[group.group_id][1], group.counts, rtol=1e-4)


def _all_results(cost):
    dataset = _noiseless(bunch=4)
    single = fit_single_histogram(dataset, 1, _percent, _params(), cost=cost)
    params = _params(
        TRUTH, Parameter("alpha", 1.0, min=0.1), Parameter("background_b", TRUTH["background"])
    )
    joint = fit_fb_alpha(dataset, 1, 2, _percent, params, cost=cost)
    grouped = fit_grouped_time_domain(
        build_count_groups(dataset, [1, 2], lifetime_corrected=cost == "gaussian"),
        _polarization,
        global_params=["frequency", "rate"],
        local_params=_NUISANCES,
        initial_params=_grouped_initial(TRUTH),
        cost=cost,
    )
    return [single, *joint.group_results.values(), *grouped.group_results.values()]


def test_results_record_the_table_that_entered_as_a_live_fraction():
    """The record survives the fit payload and a project's saved series."""
    results = _all_results("poisson")
    series = FitSeries(
        batch_id="count",
        rep_type=RepresentationType.TIME_GROUPS,
        member_kind="groups",
        results_by_run={run: fit_result_summary(result) for run, result in enumerate(results)},
    )
    project = {
        "schema_version": CURRENT_SCHEMA_VERSION,
        "datasets": [],
        "batches": [series.to_dict()],
    }
    loaded = migrate_to_current(json.loads(json.dumps(project)))
    saved = FitSeries.from_dict(loaded["batches"][0]).results_by_run
    for run, result in enumerate(results):
        payload = json.loads(json.dumps(_serialize_fit_result(result)))
        for metadata in (
            _deserialize_fit_result(payload).correction_metadata,
            saved[run]["correction_metadata"],
        ):
            assert metadata["live_fraction"]["status"] == "applied"
            assert metadata["live_fraction"]["effective"]["tau_us"] == list(TAU_US)
    for result in _all_results("gaussian"):
        assert "live_fraction" not in result.correction_metadata


def _event_counts(seed, *, detectors, frames, bins=600, rate=3.0):
    """Record events one by one, each accepted event blinding its detector for τ."""
    rng = np.random.default_rng(seed)
    span = bins * WIDTH_US
    tau = np.linspace(0.01, 0.05, detectors)
    share = np.linspace(0.6, 1.4, detectors)
    counts = np.empty((detectors, bins))
    for d in range(detectors):
        peak = rate * share[d]
        signal = rng.poisson(peak * 1.2 * MUON_LIFETIME_US, frames)
        flat = rng.poisson(peak * 0.002 * span, frames)
        time = rng.exponential(MUON_LIFETIME_US, signal.sum())
        shape = (1 + 0.2 * _polarization(time, 0.32, 0.1)) / 1.2
        keep = rng.random(time.size) < shape
        frame = np.r_[
            np.repeat(np.arange(frames), signal)[keep], np.repeat(np.arange(frames), flat)
        ]
        time = np.r_[time[keep], rng.random(flat.sum()) * span]
        order = np.lexsort((time, frame))
        frame, time = frame[order], time[order]
        size = np.bincount(frame, minlength=frames)
        start = np.r_[0, np.cumsum(size)[:-1]]
        last = np.full(frames, -np.inf)
        accepted = np.zeros(time.size, bool)
        for j in range(size.max()):
            live = np.flatnonzero(size > j)
            events = start[live] + j
            ok = time[events] - last[live] >= tau[d]
            accepted[events[ok]] = True
            last[live[ok]] = time[events[ok]]
        counts[d] = np.histogram(time[accepted], bins, (0, span))[0]
    return counts, tau, rate * share.sum() * WIDTH_US * frames


def _assert_unbiased(runs, *, detectors, frames, mean_bound, spread):
    pulls = []
    for seed in range(runs):
        counts, tau, n0 = _event_counts(466_000 + seed, detectors=detectors, frames=frames)
        truth = {"N0": n0, "background": 0.002 * n0, "A": 20.0, "frequency": 0.32, "rate": 0.1}
        dataset = _dataset(counts, tau=tau, frames=frames)
        dataset.run.grouping["groups"] = {1: list(range(1, detectors + 1)), 2: []}
        # Bin centres sit half a bin after the pulse, and the first bins precede
        # the steady state that the correction assumes.
        t0 = Parameter("t0", WIDTH_US / 2, fixed=True)
        result = fit_single_histogram(dataset, 1, _percent, _params(truth, t0), t_min=0.06)
        assert result.success, result.message
        pulls.append(
            [(result.parameters[k].value - v) / result.uncertainties[k] for k, v in truth.items()]
        )
    pulls = np.array(pulls)
    assert np.all(np.abs(pulls.mean(axis=0)) < mean_bound), pulls.mean(axis=0)
    scatter = pulls.std(axis=0, ddof=1)
    assert np.all((scatter > spread[0]) & (scatter < spread[1])), scatter


def test_event_level_deadtime_gives_unbiased_values_and_errors():
    """Four standard errors of a 24-run mean and scatter, about 20% peak loss."""
    _assert_unbiased(24, detectors=3, frames=4000, mean_bound=0.85, spread=(0.45, 1.6))


@pytest.mark.slow
def test_event_level_deadtime_large_ensemble():
    _assert_unbiased(120, detectors=8, frames=5000, mean_bound=0.5, spread=(0.75, 1.28))

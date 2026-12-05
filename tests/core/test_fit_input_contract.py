"""Likelihood boundaries and independent limiting values for fit objectives."""

from decimal import Decimal, localcontext

import numpy as np
import pytest

from asymmetry.core.fitting.likelihood import (
    CountSource,
    FitInputError,
    GaussianObservations,
    PoissonCounts,
    poisson_deviance,
)


@pytest.mark.parametrize("sigma", [0.0, -1.0, float("nan"), float("inf")])
def test_gaussian_boundary_names_run_point_and_time(sigma):
    errors = np.ones(5)
    errors[3] = sigma
    with pytest.raises(FitInputError) as error:
        GaussianObservations(np.arange(5) / 10, np.ones(5), errors, run_number=7)
    assert str(error.value) == (
        f"run 7, point 3 (t = 0.300 µs): uncertainty {sigma:g} is not finite and positive; "
        "Gaussian fits need finite positive errors"
    )


@pytest.mark.parametrize("counts", [[1, -1], [1, 0.5], [1, float("nan")]])
def test_poisson_rejects_ineligible_counts(counts):
    with pytest.raises(FitInputError):
        PoissonCounts([0, 1], counts, CountSource.RAW, run_number=7)


@pytest.mark.parametrize("source", [CountSource.DEADTIME_CORRECTED, CountSource.LIFETIME_CORRECTED])
def test_poisson_rejects_corrected_counts_even_when_integral(source):
    with pytest.raises(FitInputError, match="Poisson likelihood needs raw counts"):
        PoissonCounts([0, 1], [1, 2], source, run_number=7)


def test_observations_own_read_only_buffers():
    values = np.ones(3)
    gaussian = GaussianObservations(np.arange(3), values, values)
    poisson = PoissonCounts(np.arange(3), values, CountSource.RAW)
    values[:] = 0
    assert np.array_equal(gaussian.values, np.ones(3))
    assert np.array_equal(poisson.counts, np.ones(3))
    for array in [gaussian.time, gaussian.values, gaussian.sigma, poisson.time, poisson.counts]:
        assert not array.flags.writeable


@pytest.mark.parametrize("n,mu,expected", [(0, 0, 0), (0, 2.5, 5), (3, 3, 0)])
def test_poisson_deviance_exact_limits(n, mu, expected):
    assert poisson_deviance(np.array([n]), np.array([mu])) == expected


@pytest.mark.parametrize("n,mu", [(0, -1), (1, 0), (1, -1), (1, float("nan")), (1, float("inf"))])
def test_poisson_deviance_has_no_finite_value_outside_its_domain(n, mu):
    assert poisson_deviance(np.array([n]), np.array([mu])) == float("inf")


@pytest.mark.parametrize(
    "n,mu",
    [
        (1, 1e-12),
        (1, np.finfo(float).smallest_subnormal),
        (3, 2e-6),
        (3, 4e-6),
        (100_000_000, np.nextafter(1e8, 0.0)),
        (100_000_000, np.nextafter(1e8, np.inf)),
        (1.6e308, 5e307),
    ],
)
def test_poisson_deviance_matches_high_precision_formula(n, mu):
    with localcontext() as context:
        context.prec = 80
        count, mean = Decimal(n), Decimal(float(mu))
        expected = 2 * (mean - count + count * (count.ln() - mean.ln()))
    assert poisson_deviance(np.array([n], dtype=float), np.array([mu])) == pytest.approx(
        float(expected), rel=1e-12, abs=0.0
    )


def test_poisson_constant_rate_deviance_matches_analytic_value():
    assert poisson_deviance(np.array([0, 0, 3, 1, 0, 2]), np.ones(6)) == pytest.approx(
        9.36426245424844, abs=1e-12
    )


@pytest.mark.parametrize(
    "entry", ["fit", "arrays", "joint", "profiled", "least_squares", "wrapper", "joint_blocks"]
)
@pytest.mark.parametrize("defect", [0.0, -1.0, float("nan"), float("inf")])
def test_gaussian_entries_share_the_boundary(entry, defect):
    from asymmetry.core.data.dataset import MuonDataset
    from asymmetry.core.fitting.engine import FitEngine
    from asymmetry.core.fitting.parameters import Parameter, ParameterSet

    time = np.arange(5) / 10
    errors = np.ones(5)
    errors[3] = defect
    dataset = MuonDataset(time=time, asymmetry=np.ones(5), error=errors, metadata={"run_number": 7})
    parameters = ParameterSet([Parameter("c", 1.0)])

    def model(t, c):
        return np.full_like(t, c)

    engine = FitEngine()
    with pytest.raises(FitInputError) as error:
        if entry == "fit":
            engine.fit(dataset, model, parameters)
        elif entry == "arrays":
            engine.fit_arrays(time, dataset.asymmetry, errors, model, parameters, run_number=7)
        elif entry == "wrapper":
            from asymmetry.core.fitting.asymmetry_global import fit_global

            fit_global(
                [dataset], model, global_params=["c"], local_params=[], initial_params=parameters
            )
        elif entry == "joint_blocks":
            from asymmetry.core.fitting.engine import CoupledBlock

            block = CoupledBlock(
                key="test",
                datasets=[dataset],
                model_fn=model,
                global_params=["c"],
                local_params=[],
                initial_params={7: parameters},
                free_global_params=["c"],
                local_group_key=lambda name, run: run,
                t_min=None,
                t_max=None,
            )
            engine.joint_fit([block], [])
        else:
            engine.global_fit(
                [dataset],
                model,
                global_params=["c"],
                local_params=[],
                initial_params={7: parameters},
                strategy=entry,
            )
    assert str(error.value) == (
        f"run 7, point 3 (t = 0.300 µs): uncertainty {defect:g} is not finite and positive; "
        "Gaussian fits need finite positive errors"
    )


def test_poisson_constant_rate_mle_and_objective():
    from asymmetry.core.fitting.engine import FitEngine
    from asymmetry.core.fitting.likelihood import Objective
    from asymmetry.core.fitting.parameters import Parameter, ParameterSet

    data = PoissonCounts(np.arange(6), [0, 0, 3, 1, 0, 2], CountSource.RAW)

    def constant(t, c):
        return np.full_like(t, c, dtype=float)

    result = FitEngine().fit_observations(data, constant, ParameterSet([Parameter("c", 2.0)]))
    assert result.success
    assert result.objective is Objective.POISSON
    assert result.minimum_expected_count == pytest.approx(1.0, abs=1e-3)
    assert result.parameters["c"].value == pytest.approx(1.0, abs=1e-3)
    assert result.uncertainties["c"] == pytest.approx(np.sqrt(1 / 6), rel=1e-3)
    assert result.chi_squared == pytest.approx(9.36426245424844, abs=1e-5)


@pytest.mark.parametrize("counts,expectation", [([1, 2], 0.0), ([0, 0], -1.0)])
def test_poisson_invalid_optimum_fails_with_bin_context(counts, expectation):
    from asymmetry.core.fitting.engine import FitEngine
    from asymmetry.core.fitting.parameters import Parameter, ParameterSet

    data = PoissonCounts([0.0, 0.1], counts, CountSource.RAW, run_number=7)

    def constant(t, c):
        return np.full_like(t, c, dtype=float)

    result = FitEngine().fit_observations(
        data, constant, ParameterSet([Parameter("c", expectation, fixed=True)])
    )
    assert not result.success
    assert "run 7, point 0" in result.message
    assert "bins [0, 1]" in result.message
    assert result.minimum_expected_count is None
    assert result.chi_squared == float("inf")


@pytest.mark.parametrize("strategy", ["joint", "profiled", "least_squares"])
def test_shared_constant_matches_analytic_weighted_mean(strategy):
    from asymmetry.core.data.dataset import MuonDataset
    from asymmetry.core.fitting.engine import FitEngine
    from asymmetry.core.fitting.parameters import Parameter, ParameterSet

    time = np.arange(4.0)
    values = [np.array([1.0, 2.0, 3.0, 4.0]), np.array([2.0, 2.0, 2.0, 2.0])]
    errors = [np.array([1.0, 1.0, 2.0, 2.0]), np.ones(4)]
    datasets = [
        MuonDataset(time, y, sigma, {"run_number": run})
        for run, (y, sigma) in enumerate(zip(values, errors, strict=True), start=1)
    ]
    initial = {run: ParameterSet([Parameter("c", 1.8)]) for run in [1, 2]}

    def constant(t, c):
        return np.full_like(t, c)

    results, shared = FitEngine().global_fit(
        datasets, constant, ["c"], [], initial, strategy=strategy
    )
    assert all(result.success for result in results.values())
    assert shared["c"].value == pytest.approx(1.9615384615384615, abs=1e-3 * 0.3922322702763681)
    assert results[1].uncertainties["c"] == pytest.approx(0.3922322702763681, rel=1e-6)
    assert sum(result.chi_squared for result in results.values()) == pytest.approx(
        2.2403846153846145, rel=1e-9
    )


@pytest.mark.parametrize("entry", ["single", "fb", "grouped"])
@pytest.mark.parametrize("defect", ["negative", "fractional", "deadtime"])
def test_count_entries_reject_ineligible_poisson_data(entry, defect):
    from asymmetry.core.fitting.count_domain import fit_fb_alpha, fit_single_histogram
    from asymmetry.core.fitting.grouped_time_domain import (
        build_grouped_time_domain_groups,
        fit_grouped_time_domain,
    )
    from tests.core.test_count_domain_fits import _fb_seed_params, _pulsed_tf_run, _tf
    from tests.core.test_grouped_time_domain_fitting import (
        _cosine_polarization,
        _initial_group_params,
    )

    dataset = _pulsed_tf_run()
    run = dataset.run
    if defect == "deadtime":
        run.grouping.update(
            deadtime_correction=True,
            deadtime_mode="manual",
            dead_time_us=[0.01] * len(run.histograms),
            good_frames=1e5,
        )
    else:
        for histogram in run.histograms:
            histogram.counts[:] = -1.0 if defect == "negative" else 0.1234567
    with pytest.raises(FitInputError) as error:
        if entry == "single":
            fit_single_histogram(dataset, 1, _tf, _fb_seed_params(n0=1e5), cost="poisson")
        elif entry == "fb":
            fit_fb_alpha(dataset, 1, 2, _tf, _fb_seed_params(n0=1e5), cost="poisson")
        else:
            groups = build_grouped_time_domain_groups(dataset, lifetime_corrected=False)
            fit_grouped_time_domain(
                groups,
                _cosine_polarization,
                global_params=["frequency"],
                local_params=["N0", "background", "amplitude", "relative_phase"],
                initial_params={group.group_id: _initial_group_params() for group in groups},
                cost="poisson",
            )
    if defect == "deadtime":
        assert "deadtime-corrected" in str(error.value)
        assert "DT₀ count-domain model or the Gaussian cost" in str(error.value)


@pytest.mark.parametrize("entry", ["single", "fb", "grouped"])
def test_count_entries_recover_when_only_one_starting_expectation_is_invalid(entry):
    from asymmetry.core.data.dataset import Histogram
    from asymmetry.core.fitting.count_domain import fit_fb_alpha, fit_single_histogram
    from asymmetry.core.fitting.grouped_time_domain import (
        build_grouped_time_domain_groups,
        fit_grouped_time_domain,
    )
    from asymmetry.core.fitting.parameters import Parameter, ParameterSet
    from asymmetry.core.utils.constants import MUON_LIFETIME_US
    from tests.core.test_grouped_time_domain_fitting import _grouped_source_dataset

    dataset = _grouped_source_dataset()
    dataset.run.histograms = [
        Histogram(np.array(counts, dtype=float), bin_width=0.1, t0_bin=0)
        for counts in ([1, 10], [0, 0])
    ]
    dataset.run.grouping["last_good_bin"] = 1
    seed = ParameterSet(
        [
            Parameter("c", -1.0),
            Parameter("N0", 2.0, fixed=True),
            Parameter("background", 0.0, fixed=True),
        ]
    )

    def polarization(t, c):
        expected = np.where(t == 0, c, 1 - c)
        return np.exp(t / MUON_LIFETIME_US) * expected / 2 - 1

    def percent_polarization(t, c):
        return 100 * polarization(t, c)

    if entry == "single":
        member = fit_single_histogram(dataset, 1, percent_polarization, seed)
    elif entry == "fb":
        seed.add(Parameter("alpha", 1.0, fixed=True))
        seed.add(Parameter("background_b", 0.0, fixed=True))
        result = fit_fb_alpha(dataset, 1, 2, percent_polarization, seed)
        member = result.group_results[1]
    else:
        seed.add(Parameter("amplitude", 1.0, fixed=True))
        seed.add(Parameter("relative_phase", 0.0, fixed=True))
        groups = build_grouped_time_domain_groups(dataset, lifetime_corrected=False)
        result = fit_grouped_time_domain(groups, polarization, ["c"], [], {1: seed, 2: seed})
        member = result.group_results[1]
    assert member.success, member.message
    assert member.parameters["c"].value == pytest.approx(1 / 11, abs=0.01)


def test_grouped_blockwise_poisson_reports_deviance_at_returned_parameters():
    from asymmetry.core.fitting.grouped_time_domain import (
        GroupedTimeDomainGroup,
        fit_grouped_series,
    )
    from asymmetry.core.fitting.parameters import Parameter, ParameterSet
    from asymmetry.core.utils.constants import MUON_LIFETIME_US

    time = np.array([0.0, 1.0])
    counts = np.array([10.0, 15.0])
    members = {
        run: [
            GroupedTimeDomainGroup(group, str(group), time, counts, np.sqrt(counts), run)
            for group in (1, 2)
        ]
        for run in range(1, 33)
    }
    seed = ParameterSet(
        [
            Parameter("c", 1.0),
            Parameter("N0", 1.0, fixed=True),
            Parameter("background", 2.0),
            Parameter("amplitude", 1.0, fixed=True),
            Parameter("relative_phase", 0.0, fixed=True),
        ]
    )

    def model(t, c):
        return np.exp(t / MUON_LIFETIME_US) * (1 + c * (1 + t)) - 1

    result = fit_grouped_series(
        "global",
        members,
        model,
        ["c"],
        ["background"],
        {run: {1: seed, 2: seed} for run in members},
        block_separable=True,
        max_workers=1,
    )
    assert result.success, result.message
    assert "block-separable solver" in result.message
    shared = result.shared_parameters["c"].value
    minimum = float("inf")
    for member in result.member_results.values():
        expected = 1 + shared * (1 + time) + member.parameters["background"].value
        minimum = min(minimum, float(np.min(expected)))
        deviance = 2 * np.sum(expected - counts + counts * (np.log(counts) - np.log(expected)))
        assert member.chi_squared == pytest.approx(deviance, abs=1e-10)
        assert member.residuals == pytest.approx(counts - expected, abs=1e-10)
        assert member.dof == 0
        assert np.isnan(member.reduced_chi_squared)
    assert all(
        member.minimum_expected_count == pytest.approx(minimum)
        for member in result.member_results.values()
    )


def test_global_result_uses_checked_observations_when_caller_buffers_change():
    from asymmetry.core.data.dataset import MuonDataset
    from asymmetry.core.fitting.engine import FitEngine
    from asymmetry.core.fitting.parameters import Parameter, ParameterSet

    time = np.arange(4.0)
    datasets = [
        MuonDataset(time.copy(), time + intercept, np.ones(4), {"run_number": run})
        for run, intercept in [(1, 2.0), (2, 4.0)]
    ]
    initial = {run: ParameterSet([Parameter("c", 1.0)]) for run in [1, 2]}
    calls = 0

    def model(t, c):
        nonlocal calls
        if calls == 0:
            for dataset in datasets:
                dataset.time[:] += 1000
                dataset.asymmetry[:] = 100
                dataset.error[:] = 0
        calls += 1
        return t + c

    results, shared = FitEngine().global_fit(datasets, model, ["c"], [], initial)
    assert all(result.success for result in results.values())
    assert shared["c"].value == pytest.approx(3.0, abs=1e-5)
    assert sum(result.chi_squared for result in results.values()) == pytest.approx(8.0, abs=1e-8)
    assert results[1].residuals == pytest.approx(np.full(4, -1.0), abs=1e-5)


def test_grouped_time_domain_poisson_rejects_lifetime_corrected_provenance():
    from asymmetry.core.fitting.composite import CompositeModel
    from asymmetry.core.fitting.grouped_time_domain import (
        GROUP_NUISANCE_PARAMS,
        build_grouped_time_domain_groups,
        fit_grouped_time_domain,
        validate_grouped_model_contract,
    )
    from asymmetry.core.fitting.parameters import Parameter, ParameterSet
    from tests.core.test_count_domain_fits import _pulsed_tf_run

    dataset = _pulsed_tf_run(seed=7, total_events=2e6)
    model = CompositeModel.from_expression("Oscillatory * Exponential")
    validate_grouped_model_contract(model, model_values={"A_1": 1.0}, fixed_params={"A_1"})

    def make_seed(groups):
        return {
            g.group_id: ParameterSet(
                [
                    Parameter("N0", 5000.0, min=0.0),
                    Parameter("background", 0.0),
                    Parameter("amplitude", 0.2, min=0.0),
                    Parameter("relative_phase", 0.3 if g.group_id == 1 else 0.3 + np.pi),
                    Parameter("A_1", 1.0, fixed=True),
                    Parameter("phase", 0.0, fixed=True),
                    Parameter("frequency", 1.5, min=0.0),
                    Parameter("Lambda", 0.05, min=0.0),
                ]
            )
            for g in groups
        }

    # Builder default lifetime_corrected=True is rejected by Poisson provenance check
    # and accepted by Gaussian weighting.
    lc_groups = build_grouped_time_domain_groups(dataset, t_min=0.1, t_max=6.0)
    with pytest.raises(FitInputError, match="lifetime-corrected"):
        fit_grouped_time_domain(
            lc_groups,
            model.function,
            global_params=["frequency", "Lambda"],
            local_params=list(GROUP_NUISANCE_PARAMS),
            initial_params=make_seed(lc_groups),
            cost="poisson",
        )
    gauss_res = fit_grouped_time_domain(
        lc_groups,
        model.function,
        global_params=["frequency", "Lambda"],
        local_params=list(GROUP_NUISANCE_PARAMS),
        initial_params=make_seed(lc_groups),
        cost="gaussian",
    )
    assert gauss_res.success, gauss_res.message

    # lifetime_corrected=False works with default cost="poisson".
    raw_groups = build_grouped_time_domain_groups(
        dataset, t_min=0.1, t_max=6.0, lifetime_corrected=False
    )
    poisson_res = fit_grouped_time_domain(
        raw_groups,
        model.function,
        global_params=["frequency", "Lambda"],
        local_params=list(GROUP_NUISANCE_PARAMS),
        initial_params=make_seed(raw_groups),
    )
    assert poisson_res.success, poisson_res.message
    assert poisson_res.shared_parameters["frequency"].value == pytest.approx(1.5, abs=0.02)

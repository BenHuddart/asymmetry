"""Tests for FitEngine single and global fitting flows."""

from __future__ import annotations

import sys
from math import log
from types import ModuleType, SimpleNamespace

import numpy as np
import pytest

from asymmetry.core.data.dataset import MuonDataset
from asymmetry.core.fitting.engine import FitEngine, FitResult
from asymmetry.core.fitting.parameters import Parameter, ParameterSet


@pytest.mark.parametrize("observed, objective", [(5.0, 1600.0), (0.5, 0.0)])
def test_single_point_fit_has_no_reduced_statistic(observed, objective):
    result = FitEngine().fit_arrays(
        [0.0],
        [observed],
        [0.1],
        lambda t, c: np.full_like(t, c),
        ParameterSet([Parameter("c", 0.5, min=0, max=1)]),
    )

    assert result.success
    assert result.parameters["c"].value == pytest.approx(min(observed, 1.0), abs=1e-6)
    assert result.chi_squared == pytest.approx(objective, abs=1e-3)
    assert result.dof == 0
    assert np.isnan(result.reduced_chi_squared)


class _FakeMinuit:
    def __init__(self, _cost, *initial_values, name):
        self.values = list(initial_values)
        self.errors = [0.1 for _ in initial_values]
        self.valid = True
        self.fval = 1.23
        self.covariance = np.eye(len(initial_values)) if initial_values else np.empty((0, 0))
        self.limits = [(-float("inf"), float("inf")) for _ in initial_values]
        self.method_called: str | None = None
        self.last_ncall: int | None = None

    def migrad(self, ncall=None):
        self.method_called = "migrad"
        self.last_ncall = ncall

    def simplex(self, ncall=None):
        self.method_called = "simplex"
        self.last_ncall = ncall


@pytest.fixture
def dataset() -> MuonDataset:
    t = np.linspace(0.0, 5.0, 80)
    a = 0.2 * np.exp(-0.4 * t)
    e = np.full_like(t, 0.01)
    return MuonDataset(time=t, asymmetry=a, error=e, metadata={"run_number": 1})


def _install_fake_iminuit(monkeypatch: pytest.MonkeyPatch) -> None:
    fake_iminuit = ModuleType("iminuit")
    fake_iminuit.Minuit = _FakeMinuit

    fake_cost = ModuleType("iminuit.cost")
    fake_cost.LeastSquares = lambda x, y, err, fn: SimpleNamespace(x=x, y=y, err=err, fn=fn)

    monkeypatch.setitem(sys.modules, "iminuit", fake_iminuit)
    monkeypatch.setitem(sys.modules, "iminuit.cost", fake_cost)


def _install_broken_iminuit(monkeypatch: pytest.MonkeyPatch) -> None:
    fake_iminuit = ModuleType("iminuit")
    # Deliberately omit Minuit attribute to trigger ImportError in "from iminuit import Minuit".
    monkeypatch.setitem(sys.modules, "iminuit", fake_iminuit)
    monkeypatch.setitem(sys.modules, "iminuit.cost", ModuleType("iminuit.cost"))


def _exp_model(t: np.ndarray, A0: float, Lambda: float, baseline: float = 0.0) -> np.ndarray:
    return A0 * np.exp(-Lambda * t) + baseline


def test_fit_success_with_fixed_and_free_parameters(
    dataset: MuonDataset, monkeypatch: pytest.MonkeyPatch
) -> None:
    _install_fake_iminuit(monkeypatch)

    params = ParameterSet(
        [
            Parameter("A0", value=0.2, min=0.0, max=1.0),
            Parameter("Lambda", value=0.4, min=0.0, max=5.0, fixed=True),
            Parameter("baseline", value=0.0, fixed=True),
        ]
    )

    result = FitEngine().fit(dataset, _exp_model, params)

    assert result.success is True
    assert result.parameters["A0"].value == pytest.approx(0.2)
    assert result.parameters["Lambda"].value == pytest.approx(0.4)
    assert "A0" in result.uncertainties
    assert "Lambda" not in result.uncertainties
    assert result.reduced_chi_squared == pytest.approx(1.23 / (len(dataset.time) - 1))


def test_single_fit_result_keeps_the_fixed_flag_and_bounds(
    dataset: MuonDataset, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A pinned parameter must come back pinned.

    Returning it as a plain value made ``free_parameters`` over-count it — so
    every k-penalised information criterion was wrong by 2 per pinned
    parameter — unticked the GUI's fix box when the result was applied, and
    un-pinned it for anything that re-fits from the result.
    """
    _install_fake_iminuit(monkeypatch)

    params = ParameterSet(
        [
            Parameter("A0", value=0.2, min=0.0, max=1.0),
            Parameter("Lambda", value=0.4, min=0.1, max=5.0, fixed=True),
            Parameter("baseline", value=0.0, fixed=True),
        ]
    )

    result = FitEngine().fit(dataset, _exp_model, params)

    fitted = result.parameters["Lambda"]
    assert fitted.fixed is True
    assert (fitted.min, fitted.max) == (0.1, 5.0)
    assert result.parameters["baseline"].fixed is True
    assert [p.name for p in result.parameters.free_parameters] == ["A0"]


def test_fit_import_error_returns_failure(
    dataset: MuonDataset, monkeypatch: pytest.MonkeyPatch
) -> None:
    _install_broken_iminuit(monkeypatch)

    params = ParameterSet([Parameter("A0", value=0.2), Parameter("Lambda", value=0.4)])
    result = FitEngine().fit(dataset, _exp_model, params)

    assert result.success is False
    assert "iminuit import error" in result.message


def test_fit_numba_import_error_advises_on_numba(
    dataset: MuonDataset, monkeypatch: pytest.MonkeyPatch
) -> None:
    numba = ModuleType("numba")

    def reject_numpy(name: str) -> None:
        raise ImportError("Numba needs NumPy 2.2 or less. Got NumPy 2.5.")

    numba.__getattr__ = reject_numpy
    monkeypatch.setitem(sys.modules, "numba", numba)
    monkeypatch.delitem(sys.modules, "iminuit.cost", raising=False)

    params = ParameterSet([Parameter("A0", value=0.2), Parameter("Lambda", value=0.4)])
    result = FitEngine().fit(dataset, _exp_model, params)

    assert result.success is False
    assert "Numba needs NumPy 2.2 or less" in result.message
    assert "pip uninstall numba" in result.message
    assert "numpy<" not in result.message


def test_fit_migrad_kwargs_caps_iterations_without_raising(dataset: MuonDataset) -> None:
    # A real (non-faked) drive: an aggressively low ncall may not converge, but
    # migrad_kwargs must reach drive_minuit and never raise — a wizard screening
    # fit that hits the cap should come back as a (possibly unsuccessful) FitResult.
    params = ParameterSet(
        [
            Parameter("A0", value=0.2, min=0.0, max=1.0),
            Parameter("Lambda", value=0.4, min=0.0),
            Parameter("baseline", value=0.0, fixed=True),
        ]
    )

    result = FitEngine().fit(dataset, _exp_model, params, migrad_kwargs={"ncall": 5})

    assert isinstance(result, FitResult)


def test_fit_omitting_migrad_kwargs_is_unchanged(
    dataset: MuonDataset, monkeypatch: pytest.MonkeyPatch
) -> None:
    _install_fake_iminuit(monkeypatch)

    params = ParameterSet([Parameter("A0", value=0.2), Parameter("Lambda", value=0.4)])
    result = FitEngine().fit(dataset, _exp_model, params)

    assert result.success is True


def test_global_fit_requires_non_empty_dataset_list() -> None:
    with pytest.raises(ValueError, match="No datasets provided"):
        FitEngine().global_fit([], _exp_model, ["A0"], ["Lambda"], {})


def test_global_fit_requires_initial_params_for_each_dataset() -> None:
    t = np.linspace(0.0, 1.0, 10)
    ds1 = MuonDataset(t, _exp_model(t, 0.2, 0.3), np.full_like(t, 0.01), {"run_number": 1})
    ds2 = MuonDataset(t, _exp_model(t, 0.2, 0.4), np.full_like(t, 0.01), {"run_number": 2})

    init = {
        1: ParameterSet([Parameter("A0", 0.2), Parameter("Lambda", 0.3)]),
    }

    with pytest.raises(
        KeyError, match=r"initial parameter sets missing for dataset run numbers \[2\]"
    ):
        FitEngine().global_fit([ds1, ds2], _exp_model, ["A0"], ["Lambda"], init)


def test_global_fit_rejects_duplicate_dataset_run_numbers() -> None:
    t = np.linspace(0.0, 1.0, 10)
    ds1 = MuonDataset(t, _exp_model(t, 0.2, 0.3), np.full_like(t, 0.01), {"run_number": 1})
    ds2 = MuonDataset(t, _exp_model(t, 0.2, 0.4), np.full_like(t, 0.01), {"run_number": 1})

    init = {
        1: ParameterSet([Parameter("A0", 0.2), Parameter("Lambda", 0.3)]),
    }

    with pytest.raises(ValueError, match="Global fitting requires unique dataset run numbers"):
        FitEngine().global_fit([ds1, ds2], _exp_model, ["A0"], ["Lambda"], init)


def test_global_fit_import_error_returns_failed_results(monkeypatch: pytest.MonkeyPatch) -> None:
    _install_broken_iminuit(monkeypatch)

    ds1 = MuonDataset(
        time=np.array([0.0, 1.0]),
        asymmetry=np.array([0.2, 0.1]),
        error=np.array([0.01, 0.01]),
        metadata={"run_number": 1},
    )
    ds2 = MuonDataset(
        time=np.array([0.0, 1.0]),
        asymmetry=np.array([0.3, 0.2]),
        error=np.array([0.01, 0.01]),
        metadata={"run_number": 2},
    )

    init = {
        1: ParameterSet([Parameter("A0", 0.2), Parameter("Lambda", 0.4)]),
        2: ParameterSet([Parameter("A0", 0.2), Parameter("Lambda", 0.5)]),
    }

    results, fitted_global = FitEngine().global_fit(
        [ds1, ds2], _exp_model, ["A0"], ["Lambda"], init
    )

    assert set(results) == {1, 2}
    assert all(not r.success for r in results.values())
    assert len(fitted_global) == 0


def test_global_fit_success_with_fake_iminuit(monkeypatch: pytest.MonkeyPatch) -> None:
    _install_fake_iminuit(monkeypatch)

    t = np.linspace(0.0, 3.0, 30)
    ds1 = MuonDataset(t, _exp_model(t, 0.2, 0.3), np.full_like(t, 0.01), {"run_number": 1})
    ds2 = MuonDataset(t, _exp_model(t, 0.2, 0.5), np.full_like(t, 0.01), {"run_number": 2})

    init = {
        1: ParameterSet(
            [
                Parameter("A0", 0.2, min=0.0, max=1.0),
                Parameter("Lambda", 0.3, min=0.0, max=2.0),
                Parameter("baseline", 0.0, fixed=True),
            ]
        ),
        2: ParameterSet(
            [
                Parameter("A0", 0.2, min=0.0, max=1.0),
                Parameter("Lambda", 0.5, min=0.0, max=2.0),
                Parameter("baseline", 0.0, fixed=True),
            ]
        ),
    }

    results, fitted_global = FitEngine().global_fit(
        [ds1, ds2],
        _exp_model,
        global_params=["A0"],
        local_params=["Lambda", "baseline"],
        initial_params=init,
        method="simplex",
        max_calls=123,
    )

    assert set(results) == {1, 2}
    assert fitted_global["A0"].value == pytest.approx(0.2)
    assert results[1].parameters["Lambda"].value == pytest.approx(0.3)
    assert results[2].parameters["Lambda"].value == pytest.approx(0.5)
    assert results[1].parameters["baseline"].fixed is True
    assert results[1].success is True


def test_global_fit_result_keeps_fixed_flag_and_bounds(monkeypatch: pytest.MonkeyPatch) -> None:
    """The joint path carries a pinned *global* through with its bounds too."""
    _install_fake_iminuit(monkeypatch)

    t = np.linspace(0.0, 3.0, 30)
    ds1 = MuonDataset(t, _exp_model(t, 0.2, 0.3), np.full_like(t, 0.01), {"run_number": 1})
    ds2 = MuonDataset(t, _exp_model(t, 0.2, 0.5), np.full_like(t, 0.01), {"run_number": 2})

    def _params() -> ParameterSet:
        return ParameterSet(
            [
                Parameter("A0", 0.2, min=0.0, max=1.0),
                Parameter("Lambda", 0.3, min=0.0, max=2.0),
                Parameter("baseline", 0.05, min=-0.5, max=0.5, fixed=True),
            ]
        )

    results, fitted_global = FitEngine().global_fit(
        [ds1, ds2],
        _exp_model,
        # A free global keeps this on the joint path rather than the
        # block-separable shortcut.
        global_params=["A0", "baseline"],
        local_params=["Lambda"],
        initial_params={1: _params(), 2: _params()},
        method="simplex",
    )

    assert fitted_global["baseline"].fixed is True
    assert (fitted_global["baseline"].min, fitted_global["baseline"].max) == (-0.5, 0.5)
    for run in (1, 2):
        pinned = results[run].parameters["baseline"]
        assert pinned.fixed is True
        assert (pinned.min, pinned.max) == (-0.5, 0.5)
        assert "baseline" not in {p.name for p in results[run].parameters.free_parameters}


def test_global_fit_free_global_pinned_only_on_first_dataset(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A "global" name pinned on the first dataset only must still be fit.

    Regression: ``global_fit`` decided whether a global parameter was free,
    and what value a fixed one held, by reading only
    ``initial_params[datasets[0].run_number]``. That was safe as long as
    every dataset agreed on a global parameter's fixed status -- true before
    the fit wizard started pinning per-run metadata (e.g. a longitudinal
    field pinned at 0 on a zero-field run but left free on the other runs in
    the same global-fit series). When the pinned dataset happened to be
    first, the parameter was silently dropped from Minuit's free-parameter
    list and force-applied, at the *first* dataset's pinned value, to every
    dataset -- corrupting the objective for every dataset that actually left
    it free.
    """
    _install_fake_iminuit(monkeypatch)

    t = np.linspace(0.0, 3.0, 30)
    ds1 = MuonDataset(t, _exp_model(t, 0.2, 0.3), np.full_like(t, 0.01), {"run_number": 1})
    ds2 = MuonDataset(t, _exp_model(t, 0.2, 0.5), np.full_like(t, 0.01), {"run_number": 2})
    ds3 = MuonDataset(t, _exp_model(t, 0.2, 0.7), np.full_like(t, 0.01), {"run_number": 3})

    init = {
        1: ParameterSet(
            [
                Parameter("A0", 0.2, min=0.0, max=1.0),
                Parameter("Lambda", 0.3, min=0.0, max=2.0),
                Parameter("baseline", 0.0, min=-1.0, max=1.0, fixed=True),
            ]
        ),
        2: ParameterSet(
            [
                Parameter("A0", 0.2, min=0.0, max=1.0),
                Parameter("Lambda", 0.5, min=0.0, max=2.0),
                Parameter("baseline", 0.4, min=-1.0, max=1.0),
            ]
        ),
        3: ParameterSet(
            [
                Parameter("A0", 0.2, min=0.0, max=1.0),
                Parameter("Lambda", 0.7, min=0.0, max=2.0),
                Parameter("baseline", 0.4, min=-1.0, max=1.0),
            ]
        ),
    }

    results, fitted_global = FitEngine().global_fit(
        [ds1, ds2, ds3],
        _exp_model,
        # "baseline" is Global (one shared, fitted value) even though this
        # particular series pins it on run 1 only -- exactly the shape the
        # global fit wizard hands the engine for a metadata-pinned field.
        global_params=["A0", "baseline"],
        local_params=["Lambda"],
        initial_params=init,
        method="simplex",
    )

    # "baseline" is free on datasets 2 and 3, so it must still be a real,
    # fitted Minuit parameter -- not silently fixed because dataset 1 pins it.
    assert fitted_global["baseline"].fixed is False
    assert fitted_global["baseline"].value == pytest.approx(0.4)

    # Dataset 1's own pin wins for its own result...
    pinned = results[1].parameters["baseline"]
    assert pinned.fixed is True
    assert pinned.value == pytest.approx(0.0)

    # ...but datasets 2 and 3 report the shared fitted value, not dataset 1's.
    for run in (2, 3):
        free = results[run].parameters["baseline"]
        assert free.fixed is False
        assert free.value == pytest.approx(0.4)


def test_global_fit_rejects_non_finite_initial_values(monkeypatch: pytest.MonkeyPatch) -> None:
    _install_fake_iminuit(monkeypatch)

    t = np.linspace(0.0, 1.0, 10)
    ds = MuonDataset(t, _exp_model(t, 0.2, 0.3), np.full_like(t, 0.01), {"run_number": 1})

    init = {
        1: ParameterSet(
            [
                Parameter("A0", 0.2),
                Parameter("Lambda", np.nan),
            ]
        )
    }

    with pytest.raises(ValueError, match="non-finite initial value"):
        FitEngine().global_fit([ds], _exp_model, ["A0"], ["Lambda"], init)


def test_all_local_global_fit_matches_independent_single_fits():
    t = np.linspace(0.0, 2.0, 20)
    datasets = [
        MuonDataset(t, _exp_model(t, amp, rate), np.full_like(t, 0.01), {"run_number": run})
        for run, amp, rate in [(1, 0.2, 0.3), (2, 0.3, 0.5)]
    ]
    initial = {
        ds.run_number: ParameterSet([Parameter("A0", 0.25), Parameter("Lambda", 0.4)])
        for ds in datasets
    }
    engine = FitEngine()
    results, shared = engine.global_fit(datasets, _exp_model, [], ["A0", "Lambda"], initial)
    assert not len(shared)
    for dataset in datasets:
        single = engine.fit(dataset, _exp_model, initial[dataset.run_number])
        result = results[dataset.run_number]
        assert result.success and single.success
        assert result.chi_squared == pytest.approx(single.chi_squared)
        assert [p.value for p in result.parameters] == pytest.approx(
            [p.value for p in single.parameters]
        )


# --- selectable fit cost (Gaussian √N vs Poisson Cash) ----------------------


def _count_dataset(counts: np.ndarray, times: np.ndarray) -> MuonDataset:
    """A raw-count dataset: ``asymmetry`` holds the counts, error = √N (Cash ignores it)."""
    return MuonDataset(
        time=times,
        asymmetry=counts.astype(float),
        error=np.sqrt(np.clip(counts, 1.0, None)),
        metadata={},
    )


def _decay_count_model(t, N0, tau):  # noqa: N803 — physics names
    """Expected counts N0·e^(−t/τ) — a positive count expectation for Cash."""
    return N0 * np.exp(-t / tau)


def test_cost_factory_gaussian_matches_default_least_squares():
    """GAUSSIAN_COST must reproduce the no-factory least-squares fit exactly."""
    from asymmetry.core.fitting.engine import GAUSSIAN_COST

    t = np.linspace(0.05, 6.0, 120)
    rng = np.random.default_rng(7)
    counts = rng.poisson(800.0 * np.exp(-t / 2.2)).astype(float)
    ds = _count_dataset(counts, t)
    params = ParameterSet([Parameter("N0", 700.0, min=1.0), Parameter("tau", 2.0, min=0.1)])
    engine = FitEngine()

    base = engine.fit(ds, _decay_count_model, params)
    via_factory = engine.fit(ds, _decay_count_model, params, cost_factory=GAUSSIAN_COST)
    assert base.success and via_factory.success
    assert via_factory.chi_squared == pytest.approx(base.chi_squared, rel=1e-12)
    assert via_factory.parameters["N0"].value == pytest.approx(
        base.parameters["N0"].value, rel=1e-9
    )
    assert via_factory.parameters["tau"].value == pytest.approx(
        base.parameters["tau"].value, rel=1e-9
    )


def test_cost_factory_poisson_and_gaussian_agree_at_high_counts():
    """At high counts the Poisson and Gaussian fits converge to the same answer."""
    from asymmetry.core.fitting.engine import GAUSSIAN_COST
    from asymmetry.core.fitting.likelihood import CountSource, PoissonCounts

    t = np.linspace(0.05, 6.0, 200)
    rng = np.random.default_rng(11)
    counts = rng.poisson(5000.0 * np.exp(-t / 2.2)).astype(float)
    ds = _count_dataset(counts, t)
    params = ParameterSet([Parameter("N0", 4000.0, min=1.0), Parameter("tau", 2.0, min=0.1)])
    engine = FitEngine()

    gauss = engine.fit(ds, _decay_count_model, params, cost_factory=GAUSSIAN_COST)
    pois = engine.fit_observations(
        PoissonCounts(t, counts, CountSource.RAW), _decay_count_model, params
    )
    assert gauss.success and pois.success
    # √N weighting and Cash agree to <0.5% when every bin is well-populated.
    assert pois.parameters["N0"].value == pytest.approx(gauss.parameters["N0"].value, rel=5e-3)
    assert pois.parameters["tau"].value == pytest.approx(gauss.parameters["tau"].value, rel=5e-3)


def test_cost_factory_poisson_less_biased_than_gaussian_at_low_counts():
    """√N weighting biases the fitted normalisation low at low counts; Cash does not.

    A small Monte-Carlo over independent low-count realisations: the mean Poisson
    estimate of N0 sits closer to the truth than the mean Gaussian estimate, and
    the Gaussian mean is biased *low* (the known √N-weighting pathology). This is
    the bias the fgAll→Poisson migration removes by default.
    """
    from asymmetry.core.fitting.engine import GAUSSIAN_COST
    from asymmetry.core.fitting.likelihood import CountSource, PoissonCounts

    t = np.linspace(0.05, 6.0, 60)
    n0_true, tau_true = 12.0, 2.2
    mean_counts = n0_true * np.exp(-t / tau_true)
    rng = np.random.default_rng(2024)
    engine = FitEngine()

    gauss_n0: list[float] = []
    pois_n0: list[float] = []
    for _ in range(120):
        counts = rng.poisson(mean_counts).astype(float)
        ds = _count_dataset(counts, t)
        seed = ParameterSet([Parameter("N0", 12.0, min=0.1), Parameter("tau", 2.2, min=0.1)])
        g = engine.fit(ds, _decay_count_model, seed, cost_factory=GAUSSIAN_COST)
        p = engine.fit_observations(
            PoissonCounts(t, counts, CountSource.RAW), _decay_count_model, seed
        )
        if g.success:
            gauss_n0.append(g.parameters["N0"].value)
        if p.success:
            pois_n0.append(p.parameters["N0"].value)

    gauss_mean = float(np.mean(gauss_n0))
    pois_mean = float(np.mean(pois_n0))
    # Gaussian √N is biased low; Poisson Cash recovers the truth far better.
    assert gauss_mean < n0_true
    assert abs(pois_mean - n0_true) < abs(gauss_mean - n0_true)


def test_poisson_deviance_primitive_matches_definition():
    """engine.poisson_deviance == 2·Σ(μ − n + n·ln(n/μ)), with n=0 → 2μ."""
    from asymmetry.core.fitting.likelihood import poisson_deviance

    n = np.array([0.0, 5.0, 10.0])
    mu = np.array([3.0, 5.0, 8.0])
    expected = 2.0 * np.sum(mu - n + np.where(n > 0, n * np.log(np.where(n > 0, n, 1.0) / mu), 0.0))
    assert poisson_deviance(n, mu) == pytest.approx(expected)
    # Exact minimum at μ = n (for n > 0): Cash → 0.
    assert poisson_deviance(np.array([7.0]), np.array([7.0])) == pytest.approx(0.0, abs=1e-12)


@pytest.fixture
def tight_minuit_tolerance(monkeypatch):
    from asymmetry.core.fitting import engine

    drive = engine.drive_minuit

    def drive_with_tight_tolerance(m, **kwargs):
        m.tol = 1e-6
        return drive(m, **kwargs)

    monkeypatch.setattr(engine, "drive_minuit", drive_with_tight_tolerance)


def _fit_poisson_strategy(data, model, seed, strategy):
    if strategy == "single":
        return FitEngine().fit_observations(data, model, seed)
    run = data.run_number
    dataset = MuonDataset(data.time, data.counts, np.ones_like(data.time), {"run_number": run})
    results, _ = FitEngine().global_fit(
        [dataset],
        model,
        ["c"],
        [],
        {run: seed},
        observations={run: data},
        strategy=strategy,
        minuit_tol=1e-6,
    )
    return results[run]


@pytest.mark.parametrize("strategy", ["single", "joint", "profiled"])
@pytest.mark.usefixtures("tight_minuit_tolerance")
def test_poisson_fit_uses_exact_deviance_for_nearly_empty_expected_bin(strategy):
    from asymmetry.core import computation
    from asymmetry.core.fitting.likelihood import CountSource, PoissonCounts

    times = np.array([0.0, 1.0])
    counts = np.array([1.0, 10.0])
    data = PoissonCounts(times, counts, CountSource.RAW, run_number=7)
    seed = ParameterSet([Parameter("c", 9.0, min=0.0)])
    exposure = 1e-9

    def model(t, c):
        return np.where(t == 0, exposure * c, c)

    result = _fit_poisson_strategy(data, model, seed, strategy)
    assert result.success, result.message
    assert computation.is_current(result.computation_revision)
    rate = result.parameters["c"].value
    assert rate == pytest.approx(11 / (1 + exposure), abs=0.01)
    expected = 2 * sum(
        mu - n + n * (log(n) - log(mu))
        for n, mu in zip(counts, (exposure * rate, rate), strict=True)
    )
    assert result.chi_squared == pytest.approx(expected, abs=1e-8, rel=0.0)


@pytest.mark.parametrize("start", [-1.0, 0.0])
@pytest.mark.parametrize("method", ["migrad", "simplex"])
def test_poisson_fit_recovers_from_invalid_starting_expectations(start, method):
    from asymmetry.core.fitting.likelihood import CountSource, PoissonCounts

    data = PoissonCounts([0.0, 1.0], [1, 3], CountSource.RAW)

    def model(t, c):
        return np.full_like(t, c)

    result = FitEngine().fit_observations(
        data, model, ParameterSet([Parameter("c", start)]), method=method
    )
    assert result.success, result.message
    assert result.parameters["c"].value == pytest.approx(2.0, abs=0.15)


@pytest.mark.parametrize("strategy", ["single", "joint", "profiled"])
@pytest.mark.parametrize("start", [-1.0, 1.2])
@pytest.mark.usefixtures("tight_minuit_tolerance")
def test_poisson_fit_recovers_when_only_one_starting_expectation_is_invalid(strategy, start):
    from asymmetry.core.fitting.likelihood import CountSource, PoissonCounts

    data = PoissonCounts([0.0, 1.0], [1, 10], CountSource.RAW, run_number=7)

    def model(t, c):
        return np.where(t == 0, c, 1.0 - c)

    seed = ParameterSet([Parameter("c", start)])
    result = _fit_poisson_strategy(data, model, seed, strategy)
    assert result.success, result.message
    assert result.parameters["c"].value == pytest.approx(1 / 11, abs=1e-4)


@pytest.mark.parametrize("strategy", ["single", "joint", "profiled"])
@pytest.mark.parametrize("start", [-1.0, 0.0])
@pytest.mark.usefixtures("tight_minuit_tolerance")
def test_poisson_fit_recovers_with_large_deviance_in_valid_companion_bin(strategy, start):
    from asymmetry.core.fitting.likelihood import CountSource, PoissonCounts

    data = PoissonCounts([0.0, 1.0], [1, 0], CountSource.RAW, run_number=7)

    def model(t, c):
        return np.where(t == 0, c, 2000.0)

    result = _fit_poisson_strategy(data, model, ParameterSet([Parameter("c", start)]), strategy)
    assert result.success, result.message
    assert result.parameters["c"].value == pytest.approx(1.0, abs=1e-3)
    assert result.chi_squared == pytest.approx(4000.0, abs=1e-6, rel=0.0)


@pytest.mark.parametrize("strategy", ["joint", "profiled"])
def test_poisson_global_fit_fails_when_one_member_finishes_outside_domain(strategy):
    from asymmetry.core.fitting.likelihood import CountSource, PoissonCounts

    times = np.array([0.0, 0.1])
    counts = np.array([1.0, 2.0])
    datasets = [MuonDataset(times, counts, np.ones(2), {"run_number": run}) for run in (7, 8)]
    data = {run: PoissonCounts(times, counts, CountSource.RAW, run_number=run) for run in (7, 8)}
    seeds = {
        run: ParameterSet([Parameter("c", 2.0, min=0.0), Parameter("scale", scale, fixed=True)])
        for run, scale in [(7, 0.0), (8, 1.0)]
    }

    def model(t, c, scale):
        return np.full_like(t, c * scale)

    results, _ = FitEngine().global_fit(
        datasets, model, ["c"], ["scale"], seeds, observations=data, strategy=strategy
    )
    assert all(not result.success for result in results.values())
    assert all(result.minimum_expected_count is None for result in results.values())
    assert "run 7, point 0" in results[7].message
    assert "bins [0, 1]" in results[7].message
    assert results[7].chi_squared == float("inf")

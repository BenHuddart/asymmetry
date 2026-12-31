"""Fit and replay the school silicon example.

Usage: python silicon_lifetime.py school-rates.tsv [--data-dir DATA] [--plots DIRECTORY]
With --data-dir, fit one amplitude shared by the dark periods, hold it in each illuminated
period's fit, and write the rates TSV before replaying it.
Columns: run, lambda_per_us, sigma_lambda_per_us (with a header).
Method: Yokoyama et al., Phys. Rev. Lett. 119, 226601 (2017), Fig. 1(d,e).
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

from asymmetry.core.fitting import CompositeModel, FitEngine
from asymmetry.core.fitting.asymmetry_global import fit_global
from asymmetry.core.fitting.parameter_models import (
    ParameterCompositeModel,
    ParameterModelFitResult,
    fit_parameter_model,
)
from asymmetry.core.fitting.parameters import Parameter, ParameterSet
from asymmetry.core.io import load, select_period

if TYPE_CHECKING:
    from matplotlib.figure import Figure

    from asymmetry.core.data.dataset import MuonDataset

# Run coordinates from the Rigi school Carrier Recombination in Silicon guide.
CALIBRATION_RUNS = {
    103277: 8.9e13,
    103278: 7.9e13,
    103279: 7.1e13,
    103280: 6.3e13,
    103281: 5.6e13,
    103282: 4.7e13,
    103283: 3.7e13,
    103284: 2.7e13,
    103285: 1.8e13,
    103286: 9.3e12,
}
DELAY_RUNS = {
    103287: 0.1,
    103288: 3.0,
    103289: 5.0,
    103290: 10.0,
    103291: 15.0,
    103292: 20.0,
    103293: 25.0,
    103294: 30.0,
    103295: 40.0,
    103296: 50.0,
    103297: 60.0,
    103298: 70.0,
}

EXAMPLE_RUN = 103277
REFERENCE_DENSITY_CM3 = CALIBRATION_RUNS[EXAMPLE_RUN]
DENSITY_UNIT_CM3 = 1e13
RATE_FIT_END_US = 1.0
MAX_DELAY_US = 20.0
RATE_MODEL = CompositeModel(["Exponential"])
CALIBRATION_MODEL = ParameterCompositeModel(["PowerLaw"])
DECAY_MODEL = ParameterCompositeModel(["ExponentialDecay"])


@dataclass(frozen=True)
class CarrierDecay:
    """Densities and rate-only errors in 10¹³ cm⁻³, with the fitted lifetime."""

    density: np.ndarray
    error: np.ndarray
    fit: ParameterModelFitResult
    calibration_tau_error: float


def load_periods(data_dir: Path, run: int) -> tuple[MuonDataset, MuonDataset]:
    """Return the dark (Green) and illuminated (Red) file reductions."""
    combined = load(str(data_dir / f"HIFI00{run}.nxs"))
    return select_period(combined, "green"), select_period(combined, "red")


def fit_dark_amplitude(dark: Sequence[MuonDataset]) -> tuple[float, float]:
    """Fit one amplitude shared by the dark periods, each with its own rate."""
    result = fit_global(
        dark,
        RATE_MODEL.function,
        global_params=["A_1"],
        local_params=["Lambda"],
        initial_params=ParameterSet(
            [Parameter("A_1", 15.0, min=0.0), Parameter("Lambda", 0.3, min=0.0)]
        ),
        t_min=0.0,
        t_max=RATE_FIT_END_US,
    )
    if not result.success:
        raise RuntimeError(f"The shared dark-amplitude fit failed ({result.message})")
    return result.global_parameters["A_1"].value, result.global_uncertainties["A_1"]


def fit_illuminated_rate(light: MuonDataset, amplitude: float) -> tuple[float, float]:
    """Fit the first microsecond with the amplitude held, returning the rate and its error."""
    params = ParameterSet(
        [Parameter("A_1", amplitude, fixed=True), Parameter("Lambda", 0.3, min=0.0)]
    )
    result = FitEngine().fit(light, RATE_MODEL.function, params, t_min=0.0, t_max=RATE_FIT_END_US)
    if not result.success:
        raise RuntimeError(f"Run {light.run_label} exponential fit failed ({result.message})")
    error = result.uncertainties.get("Lambda", np.nan)
    if not np.isfinite(error) or error <= 0:
        raise RuntimeError(f"Run {light.run_label} rate standard error is unavailable")
    return result.parameters["Lambda"].value, error


def fit_school_rates(
    data_dir: Path,
) -> tuple[tuple[float, float], dict[int, tuple[float, float]]]:
    """Return the shared dark amplitude, and each run's illuminated rate at that amplitude."""
    periods = {run: load_periods(data_dir, run) for run in (*CALIBRATION_RUNS, *DELAY_RUNS)}
    dark_amplitude = fit_dark_amplitude([dark for dark, _ in periods.values()])
    rates = {
        run: fit_illuminated_rate(light, dark_amplitude[0]) for run, (_, light) in periods.items()
    }
    return dark_amplitude, rates


def _require_rate_errors(rate_error: np.ndarray) -> None:
    if np.any(~np.isfinite(rate_error) | (rate_error <= 0)):
        raise ValueError("The silicon analysis requires positive finite rate standard errors")


def fit_calibration(
    density_cm3: np.ndarray, rate: np.ndarray, rate_error: np.ndarray
) -> ParameterModelFitResult:
    """Fit lambda = a * (density / reference density)**n with c fixed at zero."""
    _require_rate_errors(rate_error)
    result = fit_parameter_model(
        density_cm3 / REFERENCE_DENSITY_CM3,
        rate,
        rate_error,
        CALIBRATION_MODEL,
        ParameterSet(
            [
                Parameter("a", 1.4, min=0.0),
                Parameter("n", 0.68, min=0.0),
                Parameter("c", 0.0, fixed=True),
            ]
        ),
    )
    if not result.success or result.covariance is None:
        raise RuntimeError(
            f"Silicon calibration needs a converged fit with covariance ({result.message})"
        )
    return result


def fit_carrier_decay(
    calibration: ParameterModelFitResult,
    delay_us: np.ndarray,
    rate: np.ndarray,
    rate_error: np.ndarray,
    *,
    min_delay_us: float = 0.0,
    max_delay_us: float = MAX_DELAY_US,
) -> CarrierDecay:
    """Invert the calibration and refit after shifts along its covariance axes."""
    _require_rate_errors(rate_error)
    names, covariance = calibration.covariance
    coefficients = np.array([calibration.parameters[name].value for name in names])
    offset = calibration.parameters["c"].value
    excess_rate = rate - offset
    if np.any(~np.isfinite(excess_rate) | (excess_rate <= 0)):
        raise ValueError("All delay rates must be finite and exceed the calibration offset")

    def invert_and_fit(
        values: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, ParameterModelFitResult]:
        beta, exponent = (values[names.index(name)] for name in ("a", "n"))
        if beta <= 0 or exponent <= 0:
            raise ValueError("Calibration prefactor and exponent must be positive")
        density = (REFERENCE_DENSITY_CM3 / DENSITY_UNIT_CM3) * (excess_rate / beta) ** (
            1 / exponent
        )
        # d(density)/d(rate) from the inversion; calibration held fixed.
        error = density * rate_error / (exponent * excess_rate)
        result = fit_parameter_model(
            delay_us,
            density,
            error,
            DECAY_MODEL,
            ParameterSet(
                [
                    Parameter("a", float(density.max()), min=0.0),
                    Parameter("tau", 11.0, min=0.0),
                    Parameter("c", 0.0, fixed=True),
                ]
            ),
            x_min=min_delay_us,
            x_max=max_delay_us,
            error_mode="column_stabilized",
        )
        if not result.success or result.covariance is None:
            raise RuntimeError(
                f"Silicon decay needs a converged fit with covariance ({result.message})"
            )
        return density, error, result

    density, error, fit = invert_and_fit(coefficients)
    variances, axes = np.linalg.eigh(covariance)
    if np.any(variances <= 0):
        raise RuntimeError("Silicon calibration covariance must be positive definite")
    tau_shifts = []
    for shift in (axes * np.sqrt(variances)).T:
        # Each shift applies the same calibration to every delay.
        lower, upper = (
            invert_and_fit(coefficients + sign * shift)[2].parameters["tau"].value
            for sign in (-1, 1)
        )
        tau_shifts.append((upper - lower) / 2)
    return CarrierDecay(density, error, fit, float(np.linalg.norm(tau_shifts)))


def analyze_rates(
    by_run: dict[int, tuple[float, float]],
) -> tuple[ParameterModelFitResult, CarrierDecay]:
    """Fit the density calibration and carrier lifetime from run-keyed rates."""
    cal_rate, cal_error = np.array([by_run[run] for run in CALIBRATION_RUNS]).T
    delay_us = np.array(list(DELAY_RUNS.values()))
    delay_rate, delay_error = np.array([by_run[run] for run in DELAY_RUNS]).T
    calibration = fit_calibration(np.array(list(CALIBRATION_RUNS.values())), cal_rate, cal_error)
    decay = fit_carrier_decay(calibration, delay_us, delay_rate, delay_error)
    return calibration, decay


def _new_figure() -> Figure:
    from matplotlib.figure import Figure

    return Figure(figsize=(8, 5), layout="constrained")


def plot_period_overlay(dark: MuonDataset, light: MuonDataset) -> Figure:
    """Show the independently reduced periods on the same time axis."""
    figure = _new_figure()
    ax = figure.subplots()
    for dataset, colour, label in (
        (dark, "tab:green", "Green · laser OFF"),
        (light, "tab:red", "Red · laser ON"),
    ):
        visible = (dataset.time >= 0.0) & (dataset.time <= 6.0)
        ax.errorbar(
            dataset.time[visible],
            dataset.asymmetry[visible],
            yerr=dataset.error[visible],
            fmt=".",
            color=colour,
            label=label,
        )
    ax.set(xlabel="Time (µs)", ylabel="Asymmetry (%)", xlim=(0, 6))
    ax.legend()
    return figure


def plot_calibration(rates: dict[int, tuple[float, float]], fit: ParameterModelFitResult) -> Figure:
    """Show the weighted calibration and the conditional rate errors."""
    x = np.array(list(CALIBRATION_RUNS.values())) / REFERENCE_DENSITY_CM3
    rate, error = np.array([rates[run] for run in CALIBRATION_RUNS]).T
    figure = _new_figure()
    ax = figure.subplots()
    ax.errorbar(x, rate, yerr=error, fmt="o", label="Illuminated rate")
    grid = np.geomspace(x.min(), x.max(), 200)
    params = {parameter.name: parameter.value for parameter in fit.parameters}
    ax.plot(
        grid,
        CALIBRATION_MODEL.function(grid, **params),
        label=f"Power law · a = {params['a']:.3f} µs⁻¹, n = {params['n']:.3f}",
    )
    ax.set(xlabel="Injected density ratio Δn/Δn₀", ylabel="λ (µs⁻¹)", xscale="log", yscale="log")
    ax.legend()
    return figure


def plot_decay(decay: CarrierDecay) -> Figure:
    """Show all inferred densities, with the lifetime curve only over the fit range."""
    delay = np.array(list(DELAY_RUNS.values()))
    early = delay <= MAX_DELAY_US
    figure = _new_figure()
    ax = figure.subplots()
    for mask, label in ((early, "Fit points"), (~early, "Late-delay extrapolations")):
        ax.errorbar(delay[mask], decay.density[mask], yerr=decay.error[mask], fmt="o", label=label)
    grid = np.linspace(delay.min(), MAX_DELAY_US, 200)
    params = {parameter.name: parameter.value for parameter in decay.fit.parameters}
    ax.plot(
        grid,
        DECAY_MODEL.function(grid, **params),
        label=f"Exponential · τ = {params['tau']:.2f} µs",
    )
    ax.set(xlabel="Laser-to-muon delay ΔT (µs)", ylabel="Inferred Δn (10¹³ cm⁻³)")
    ax.legend()
    return figure


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("rates_tsv", type=Path)
    parser.add_argument("--data-dir", type=Path, help="NeXus input directory. Writes rates_tsv.")
    parser.add_argument("--plots", type=Path, help="Directory for PNG figures.")
    args = parser.parse_args()
    if args.data_dir is not None:
        dark_amplitude, rates = fit_school_rates(args.data_dir)
        print("Shared dark amplitude and standard error (%):")
        print(*dark_amplitude)
        np.savetxt(
            args.rates_tsv,
            [(run, *rates[run]) for run in sorted(rates)],
            delimiter="\t",
            fmt=("%d", "%.17g", "%.17g"),
            header="run\tlambda_per_us\tsigma_lambda_per_us",
            comments="",
        )
    runs, rates, errors = np.loadtxt(
        args.rates_tsv, delimiter="\t", skiprows=1, unpack=True, ndmin=2
    )
    by_run = dict(zip(runs, zip(rates, errors, strict=True), strict=True))
    if len(by_run) != len(runs) or by_run.keys() != CALIBRATION_RUNS.keys() | DELAY_RUNS.keys():
        parser.error("supply one illuminated rate and standard error for each run 103277–103298")
    calibration, decay = analyze_rates(by_run)
    without_first = fit_carrier_decay(
        calibration,
        np.array(list(DELAY_RUNS.values())),
        *np.array([by_run[run] for run in DELAY_RUNS]).T,
        min_delay_us=3.0,
    )
    print(f"Run {EXAMPLE_RUN} illuminated rate and conditional standard error (µs⁻¹):")
    print(*by_run[EXAMPLE_RUN])
    print("Calibration prefactor (µs⁻¹), exponent, offset (µs⁻¹):")
    a, n, c = (calibration.parameters[name].value for name in ("a", "n", "c"))
    print(a, n, c)
    print("Calibration covariance (names, matrix):", calibration.covariance)
    scale = REFERENCE_DENSITY_CM3 / DENSITY_UNIT_CM3
    print(f"Custom Y transform (density in 10¹³ cm⁻³): {scale}*((x-({c}))/{a})**(1/{n})")
    print("Delay (µs), density and rate-only standard error (10¹³ cm⁻³):")
    print(np.column_stack((list(DELAY_RUNS.values()), decay.density, decay.error)))
    print("Delay at most", MAX_DELAY_US, "µs enters the lifetime fit.")
    print("Initial density (10¹³ cm⁻³):", decay.fit.parameters["a"].value)
    print("Lifetime (µs):", decay.fit.parameters["tau"].value)
    print("Rate-only lifetime standard error (µs):", decay.fit.uncertainties["tau"])
    print("Shared calibration lifetime sensitivity (µs):", decay.calibration_tau_error)
    print("Lifetime for delays of 3–20 µs (µs):", without_first.fit.parameters["tau"].value)

    if args.plots is not None:
        args.plots.mkdir(parents=True, exist_ok=True)
        for name, plot, inputs in (
            ("silicon-calibration", plot_calibration, (by_run, calibration)),
            ("silicon-decay", plot_decay, (decay,)),
        ):
            figure = plot(*inputs)
            figure.savefig(args.plots / f"{name}.png", dpi=150)
        if args.data_dir is not None:
            figure = plot_period_overlay(*load_periods(args.data_dir, EXAMPLE_RUN))
            figure.savefig(args.plots / "silicon-periods.png", dpi=150)


if __name__ == "__main__":
    main()

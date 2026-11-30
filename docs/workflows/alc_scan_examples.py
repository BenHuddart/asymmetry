"""Reproduce the field-scan figures in the TCNQ and corannulene walkthrough."""

from __future__ import annotations

import argparse
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np

from asymmetry.core.fitting.field_scan import (
    as_composite_model,
    fit_scan_baseline,
    fit_scan_model,
    fit_scan_peaks,
)
from asymmetry.core.io import load
from asymmetry.core.transform.integral import FieldScan, build_field_scan
from asymmetry.core.transform.units import ASYMMETRY_PERCENT, to_percent
from asymmetry.core.utils.constants import GAUSS_TO_TESLA

TCNQ_RUNS = {
    350: range(19489, 19520),
    100: range(19520, 19551),
    50: range(19582, 19613),
    10: range(19551, 19582),
}
TCNQ_BASELINE_MODEL = "Cubic"
TCNQ_BASELINE_REGIONS = [(2000, 2600), (3400, 5000)]

CORANNULENE_WIDE_RUNS = {40: range(118259, 118417), 410: range(118417, 118516)}
CORANNULENE_LOW_RUNS = {40: range(118242, 118260), 410: range(118204, 118222)}
CORANNULENE_BASELINE_REGIONS = {
    40: [(5000, 6200), (9000, 13500), (20200, 22800), (26500, 30000)],
    410: [(5000, 6200), (9000, 13500), (20000, 22600)],
}
CORANNULENE_PEAK_FITS = {
    (6000, 9000): {"R4": (7000, 500, -0.5)},
    (13000, 20000): {"R3": (15300, 600, -1.8), "R2": (18000, 800, -0.8)},
    (22800, 26500): {"R1": (24400, 1000, -0.8)},
}
# Gaboardi et al., Carbon 155, 432 (2019), Table 1 and Fig. 4.
CORANNULENE_PAPER = {"R4": (192, 0.70), "R3": (419, 1.53), "R2": (484, 1.80), "R1": (665, 2.44)}
CORANNULENE_OVERLAY_MAX_G = 24600
CORANNULENE_OVERLAY_OFFSET_PERCENT = 2.4


@dataclass(frozen=True)
class TcnqFit:
    scan: FieldScan
    field_grid: np.ndarray
    curve: np.ndarray
    centre: float
    fwhm: float
    amplitude: float

    @property
    def a_mu(self) -> float:
        # Rigi school TCNQ guide, D1 resonance condition.
        return self.centre / 36.71

    @property
    def d_mu(self) -> float:
        # Rigi school TCNQ guide, D1 width for axial dipolar symmetry.
        return self.fwhm / 68.0


@dataclass(frozen=True)
class CorannuleneFit:
    corrected: FieldScan
    field_grid: np.ndarray
    curve: np.ndarray
    centres: dict[str, float]

    @staticmethod
    def a_mu(centre: float) -> float:
        # Gaboardi et al., Carbon 155, 432 (2019), Eq. 2.
        return centre / 36.713


def build_example_scan(data: Path, prefix: str, runs: range) -> FieldScan:
    """Reduce independent acquisitions one at a time to bound memory use."""
    points = []
    for run in runs:
        path = data / f"{prefix}{run}.nxs"
        dataset = load(str(path), period=1)
        scan = build_field_scan([dataset.run], method="integral", order_key="field")
        if scan.n_points != 1:
            raise ValueError(f"Cannot include {path.name} in the scan ({scan.excluded})")
        points.append((scan.x[0], run, scan.value[0], scan.error[0], scan.observations[0]))

    # Each point comes from a distinct source file with no shared corrections.
    field, run_numbers, values, errors, observations = zip(*sorted(points), strict=True)
    return FieldScan(
        x=np.asarray(field),
        value=to_percent(values),
        error=to_percent(errors),
        run_numbers=list(run_numbers),
        order_key="field",
        method="integral",
        x_label="B (G)",
        units=ASYMMETRY_PERCENT,
        observations=tuple(observations),
    )


def fit_tcnq(scan: FieldScan) -> TcnqFit:
    """Apply the cubic baseline and one Lorentzian to a TCNQ scan."""
    baseline = fit_scan_baseline(scan, TCNQ_BASELINE_REGIONS, model=TCNQ_BASELINE_MODEL)
    if not baseline.success:
        raise RuntimeError(f"TCNQ baseline fit failed ({baseline.fit.message})")
    model = as_composite_model("LorentzianLCR")
    peaks = fit_scan_peaks(baseline, model, initial={"f": -5.0, "B0": 3050.0, "Bwid": 140.0})
    result = peaks.fit
    if not result.success:
        raise RuntimeError(f"TCNQ Lorentzian fit failed ({result.message})")
    params = {name: result.parameters[name].value for name in model.param_names}
    grid = np.linspace(scan.x[0], scan.x[-1], 600)
    curve = np.interp(grid, scan.x, baseline.baseline) + model.function(grid, **params)
    return TcnqFit(scan, grid, curve, params["B0"], 2 * abs(params["Bwid"]), params["f"])


def subtract_corannulene_baseline(
    scan: FieldScan, temperature: int, *, max_field: int | None = None
) -> FieldScan:
    """Subtract the quartic with the figure's original counting errors."""
    if max_field is not None:
        scan = scan.select(scan.x <= max_field)
    baseline = fit_scan_baseline(scan, CORANNULENE_BASELINE_REGIONS[temperature], model="Quartic")
    if not baseline.success:
        raise RuntimeError(
            f"Corannulene {temperature} K baseline fit failed ({baseline.fit.message})"
        )
    return replace(scan, value=scan.value - baseline.baseline)


def fit_corannulene_resonances(scan: FieldScan) -> CorannuleneFit:
    """Fit R4 and R1 separately and the overlapping R3/R2 in a joint window."""
    corrected = subtract_corannulene_baseline(scan, 40)
    grid = np.linspace(corrected.x[0], corrected.x[-1], 800)
    curve = np.zeros_like(grid)
    centres = {}
    for (low, high), peaks in CORANNULENE_PEAK_FITS.items():
        model = as_composite_model(["GaussianLCR"] * len(peaks))
        seeds = {}
        centre_names = {}
        for index, (label, (centre, width, amplitude)) in enumerate(peaks.items(), start=1):
            suffix = "" if len(peaks) == 1 else f"_{index}"
            centre_names[label] = f"B0{suffix}"
            seeds.update({f"B0{suffix}": centre, f"Bwid{suffix}": width, f"f{suffix}": amplitude})
        result = fit_scan_model(corrected, model, initial=seeds, x_min=low, x_max=high)
        if not result.success:
            raise RuntimeError(f"Corannulene {'/'.join(peaks)} fit failed ({result.message})")
        params = {name: result.parameters[name].value for name in model.param_names}
        curve += model.function(grid, **params)
        centres.update({label: params[key] for label, key in centre_names.items()})
    return CorannuleneFit(corrected, grid, curve, centres)


def normalised_recovery(
    field: np.ndarray, asymmetry: np.ndarray, *, high_field: float | None = None
) -> tuple[np.ndarray, float]:
    """Normalise between empirical reference means and interpolate the rising half height."""
    low = np.flatnonzero((0 <= field) & (field <= 3))
    high = np.flatnonzero((1000 <= field) & (field <= 2500))
    if low.size == 0 or high.size == 0:
        raise ValueError("Half recovery requires observations in both reference intervals")
    reference_indices = high if high_field is None else np.flatnonzero(field == high_field)
    if reference_indices.size == 0:
        raise ValueError(f"Half recovery needs the {high_field} G high-field reference")
    low_mean = float(asymmetry[low].mean())
    step = float(asymmetry[reference_indices].mean()) - low_mean
    if step <= 0:
        raise ValueError("The high-field reference must exceed the low-field reference")
    recovery = (asymmetry - low_mean) / step

    start, stop = low[-1], high[0]
    rise = recovery[start : stop + 1]
    crossings = np.flatnonzero((rise[:-1] <= 0.5) & (rise[1:] > 0.5))
    if crossings.size != 1:
        raise ValueError("Half recovery requires one rising bracket between the references")
    left = start + crossings[0]
    bracket = slice(left, left + 2)
    return recovery, float(np.interp(0.5, recovery[bracket], field[bracket]))


def render_tcnq(data: Path, output: Path) -> None:
    """Save the four-scan overlay and both coupling trends."""
    import matplotlib.pyplot as plt

    overlay, axes = plt.subplots(layout="tight")
    fits = {}
    for temperature, runs in TCNQ_RUNS.items():
        fit = fit_tcnq(build_example_scan(data, "emu000", runs))
        fits[temperature] = fit
        (curve,) = axes.plot(fit.field_grid, fit.curve, label=f"{temperature} K")
        axes.errorbar(
            fit.scan.x, fit.scan.value, yerr=fit.scan.error, fmt=".", color=curve.get_color()
        )
        print(
            f"{temperature} K: B0 = {fit.centre:.1f} G, FWHM = {fit.fwhm:.1f} G, "
            f"depth = {abs(fit.amplitude):.2f} %, A_mu = {fit.a_mu:.2f} MHz, "
            f"D_mu = {fit.d_mu:.2f} MHz"
        )
    axes.set(xlabel="Longitudinal field B (G)", ylabel="Integral asymmetry (%)")
    axes.legend()
    overlay.savefig(output / "tcnq_temperature.png")

    trend, (upper, lower) = plt.subplots(2, 1, sharex=True, layout="tight")
    temperatures = sorted(fits)
    upper.plot(temperatures, [fits[t].a_mu for t in temperatures], "o-")
    upper.axhline(80, linestyle="--", label="Guide target")
    upper.set_ylabel("Aµ (MHz)")
    upper.legend()
    lower.plot(temperatures, [fits[t].d_mu for t in temperatures], "o-")
    lower.set(xlabel="Setpoint (K)", ylabel="Dµ (MHz)", xscale="log")
    lower.set_xticks(temperatures, labels=[str(t) for t in temperatures])
    trend.savefig(output / "tcnq_couplings.png")
    plt.close(overlay)
    plt.close(trend)


def render_corannulene_resonances(data: Path, output: Path) -> None:
    """Save the full 40 K background-subtracted scan and summed fitted lines."""
    import matplotlib.pyplot as plt

    fit = fit_corannulene_resonances(build_example_scan(data, "HIFI00", CORANNULENE_WIDE_RUNS[40]))
    figure, axes = plt.subplots(layout="tight")
    axes.errorbar(
        fit.corrected.x * GAUSS_TO_TESLA, fit.corrected.value, yerr=fit.corrected.error, fmt="."
    )
    axes.plot(fit.field_grid * GAUSS_TO_TESLA, fit.curve)
    axes.axhline(0, color="0.5", linewidth=0.8)
    for label, centre in fit.centres.items():
        coupling = fit.a_mu(centre)
        print(f"{label}: B0 = {centre:.1f} G, A_mu = {coupling:.1f} MHz")
        axes.axvline(centre * GAUSS_TO_TESLA, linestyle=":", label=f"{label}: {coupling:.0f} MHz")
    axes.set(xlabel="Longitudinal field B (T)", ylabel="Baseline-subtracted integral asymmetry (%)")
    axes.legend()
    figure.savefig(output / "corannulene_resonances.png")
    plt.close(figure)


def render_corannulene_overlay(data: Path, output: Path) -> None:
    """Save the two wide scans, cropped to common field support before baseline fitting."""
    import matplotlib.pyplot as plt

    figure, axes = plt.subplots(layout="tight")
    for temperature, runs in CORANNULENE_WIDE_RUNS.items():
        scan = build_example_scan(data, "HIFI00", runs)
        corrected = subtract_corannulene_baseline(
            scan, temperature, max_field=CORANNULENE_OVERLAY_MAX_G
        )
        offset = CORANNULENE_OVERLAY_OFFSET_PERCENT if temperature == 40 else 0
        axes.errorbar(
            corrected.x * GAUSS_TO_TESLA,
            corrected.value + offset,
            yerr=corrected.error,
            fmt=".-",
            label=f"{temperature} K ({offset:+.1f} % offset)",
        )
    for label, (_, field_tesla) in CORANNULENE_PAPER.items():
        axes.axvline(field_tesla, color="0.5", linestyle=":")
        axes.text(field_tesla, CORANNULENE_OVERLAY_OFFSET_PERCENT + 0.25, label, ha="center")
    axes.set(xlabel="Longitudinal field B (T)", ylabel="Baseline-subtracted integral asymmetry (%)")
    axes.legend()
    figure.savefig(output / "corannulene_overlay.png")
    plt.close(figure)


def render_corannulene_recovery(data: Path, output: Path) -> None:
    """Save the low-field recovery and print counting and reference sensitivity."""
    import matplotlib.pyplot as plt

    figure, axes = plt.subplots(layout="tight")
    rng = np.random.default_rng(777)
    for temperature, runs in CORANNULENE_LOW_RUNS.items():
        scan = build_example_scan(data, "HIFI00", runs)
        recovery, midpoint = normalised_recovery(scan.x, scan.value)
        sensitivity = [
            normalised_recovery(scan.x, scan.value, high_field=field)[1]
            for field in (1000, 1800, 2500)
        ]
        replicas = rng.normal(scan.value, scan.error, size=(10_000, scan.n_points))
        fields = [normalised_recovery(scan.x, replica)[1] for replica in replicas]
        lower, upper = np.percentile(fields, [16, 84])
        print(
            f"{temperature} K: B_half = {midpoint:.1f} G, "
            f"central 68 % counting interval = {lower:.1f}–{upper:.1f} G, "
            f"high-reference span = {np.ptp(sensitivity):.1f} G"
        )

        visible = scan.x > 0
        (points,) = axes.plot(
            scan.x[visible], recovery[visible], "o", label=f"{temperature} K ({midpoint:.0f} G)"
        )
        axes.vlines(midpoint, 0, 0.5, color=points.get_color(), linestyles=":")
    axes.axhline(0.5, color="0.5", linestyle="--")
    axes.set(
        xlabel="Longitudinal field B (G)", ylabel="Normalised integral asymmetry", xscale="log"
    )
    axes.legend()
    figure.savefig(output / "corannulene_recovery.png")
    plt.close(figure)


def main() -> None:
    import matplotlib

    renderers = {
        "tcnq": render_tcnq,
        "corannulene-resonances": render_corannulene_resonances,
        "corannulene-overlay": render_corannulene_overlay,
        "corannulene-recovery": render_corannulene_recovery,
    }
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("example", choices=renderers)
    parser.add_argument("data", type=Path, help="Directory containing the NeXus files")
    parser.add_argument("--output", type=Path, default=Path("alc-figures"), help="Figure directory")
    args = parser.parse_args()

    matplotlib.use("Agg")
    args.output.mkdir(parents=True, exist_ok=True)
    renderers[args.example](args.data, args.output)


if __name__ == "__main__":
    main()

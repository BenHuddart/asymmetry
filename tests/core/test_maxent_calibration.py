"""Phase 3: ZF/LF mode, SpecBG, spectrum/log export."""

from __future__ import annotations

import numpy as np
import pytest

from asymmetry.core.data.dataset import Histogram, Run
from asymmetry.core.maxent import (
    MaxEntConfig,
    build_maxent_input,
    build_maxent_input_from_counts,
    initialize_state,
    maxent_from_counts,
    run_cycles,
    run_log_text,
    spectrum_to_text,
    subtract_zero_frequency,
)
from asymmetry.core.transform.deadtime import calibrate_deadtime_from_histograms
from asymmetry.core.utils.constants import MUON_LIFETIME_US


def _fb_run_from_polarisation(
    polarisation: np.ndarray | object,
    *,
    alpha: float = 1.2,
    asymmetry: float = 0.25,
    n0_total: float = 8000.0,
    bin_width: float = 0.04,
    noisy: bool = True,
    seed: int = 4,
    t0_bins: tuple[int, int] = (0, 0),
    n_bins: int | None = None,
) -> Run:
    """Build a synthetic F/B run with ``s_F = α N_{0,B}(1 + A P)``, ``s_B = N_{0,B}(1 - A P)``."""
    rng = np.random.default_rng(seed)
    n = int(n_bins) if callable(polarisation) else int(np.asarray(polarisation).size)
    n0_b = float(n0_total) / (1.0 + float(alpha))
    n0_f = float(alpha) * n0_b
    histograms: list[Histogram] = []
    for phase, n0_g, t0_bin in ((0.0, n0_f, t0_bins[0]), (180.0, n0_b, t0_bins[1])):
        time = (np.arange(n, dtype=float) - float(t0_bin)) * bin_width
        pol = np.asarray(
            polarisation(time) if callable(polarisation) else polarisation, dtype=float
        )
        decay = np.exp(-time / MUON_LIFETIME_US)
        expected = n0_g * decay * (1.0 + asymmetry * pol * np.cos(np.deg2rad(phase)))
        counts = (
            rng.poisson(np.clip(expected, 1.0, None)).astype(float)
            if noisy
            else np.asarray(expected, dtype=float)
        )
        histograms.append(Histogram(counts=counts, bin_width=bin_width, t0_bin=t0_bin))
    return Run(
        run_number=1,
        histograms=histograms,
        metadata={"field": 0.0},
        grouping={
            "groups": {1: [1], 2: [2]},
            "group_names": {1: "F", 2: "B"},
            "alpha": float(alpha),
            "first_good_bin": 0,
            "last_good_bin": n - 1,
            "deadtime_correction": False,
        },
    )


def _kubo_toyabe_polarisation(time: np.ndarray, *, delta: float = 0.3) -> np.ndarray:
    """Static Gaussian Kubo–Toyabe polarisation with 1/3 static tail."""
    dt2 = (delta * time) ** 2
    return (1.0 / 3.0) + (2.0 / 3.0) * (1.0 - dt2) * np.exp(-0.5 * dt2)


def _kubo_toyabe_fb_run(
    *,
    delta: float = 0.3,
    alpha: float = 1.2,
    noisy: bool = True,
    n0_total: float = 8000.0,
    seed: int = 4,
) -> Run:
    """Two F/B groups carrying a static Gaussian Kubo–Toyabe relaxation."""
    bin_width = 0.04
    n = 300
    time = np.arange(n, dtype=float) * bin_width
    kubo_toyabe = _kubo_toyabe_polarisation(time, delta=delta)
    return _fb_run_from_polarisation(
        kubo_toyabe,
        alpha=alpha,
        n0_total=n0_total,
        bin_width=bin_width,
        noisy=noisy,
        seed=seed,
    )


def test_zf_lf_mode_pins_phases_ties_amplitudes_and_peaks_near_zero() -> None:
    alpha = 1.2
    run = _kubo_toyabe_fb_run(alpha=alpha)
    config = MaxEntConfig(
        n_spectrum_points=128,
        f_min_mhz=0.0,
        f_max_mhz=3.0,
        auto_window=False,
        outer_cycles=8,
        inner_iterations=6,
        mode="zf_lf",
        selected_group_ids=[1, 2],
    )
    maxent_input = build_maxent_input(run, config)
    assert [g.phase_degrees for g in maxent_input.groups] == [0.0, 180.0]
    assert maxent_input.zf_lf_alpha == pytest.approx(alpha)

    result = run_cycles(maxent_input, config)
    # Phases stay pinned; in fractional-residual space F and B share 1:1 amplitude/background.
    assert result.state.phases == {1: 0.0, 2: 180.0}
    assert result.state.amplitudes[1] == pytest.approx(result.state.amplitudes[2], rel=1e-12)
    assert result.state.backgrounds[1] == pytest.approx(result.state.backgrounds[2], rel=1e-12)
    n_obs = sum(int(np.count_nonzero(g.mask)) for g in maxent_input.groups)
    assert result.diagnostics.chi2[-1] / n_obs < 1.5

    # A Kubo–Toyabe field distribution is broad and centred near zero — most of
    # the spectral weight sits below the line, not in a sharp high-frequency peak.
    frequencies = result.frequencies_mhz
    spectrum = result.spectrum
    near_zero = float(np.trapezoid(spectrum[frequencies < 0.5], frequencies[frequencies < 0.5]))
    away = float(np.trapezoid(spectrum[frequencies > 1.5], frequencies[frequencies > 1.5]))
    assert near_zero > away
    assert frequencies[int(np.argmax(spectrum))] < 0.5


def test_zf_lf_mode_requires_exactly_two_groups() -> None:
    run = _kubo_toyabe_fb_run()
    with pytest.raises(ValueError, match="two selected groups"):
        build_maxent_input(run, MaxEntConfig(mode="zf_lf", selected_group_ids=[1]))


def test_zf_lf_mode_raises_when_a_group_has_no_in_window_data() -> None:
    # An exclusion/time window that empties one group must fail loudly rather
    # than silently degrade to an untied single-group fit.
    run = _kubo_toyabe_fb_run()
    config = MaxEntConfig(
        mode="zf_lf",
        selected_group_ids=[1, 2],
        f_min_mhz=0.0,
        f_max_mhz=3.0,
        auto_window=False,
        t_min_us=1000.0,  # past the end of the data → empties both groups
        t_max_us=2000.0,
    )
    with pytest.raises(ValueError, match="usable data|no valid grouped"):
        build_maxent_input(run, config)


def test_zf_lf_orders_pair_by_forward_backward_designation() -> None:
    # Backward group has the LOWER id: ordering by sorted id would pin the wrong
    # group at 0°.  The forward/backward designation must win.
    run = _kubo_toyabe_fb_run()
    run.grouping["forward_group"] = 2
    run.grouping["backward_group"] = 1
    config = MaxEntConfig(
        mode="zf_lf",
        selected_group_ids=[1, 2],
        f_min_mhz=0.0,
        f_max_mhz=3.0,
        auto_window=False,
    )
    maxent_input = build_maxent_input(run, config)
    # groups[0] is forward (group 2, pinned 0°); groups[1] is backward (group 1, 180°).
    assert maxent_input.groups[0].group_id == 2
    assert maxent_input.groups[0].phase_degrees == 0.0
    assert maxent_input.groups[1].group_id == 1
    assert maxent_input.groups[1].phase_degrees == 180.0


def test_zf_lf_tie_respects_disabled_amplitude_fit() -> None:
    run = _kubo_toyabe_fb_run(alpha=1.5)
    config = MaxEntConfig(
        n_spectrum_points=64,
        f_min_mhz=0.0,
        f_max_mhz=3.0,
        auto_window=False,
        outer_cycles=3,
        inner_iterations=3,
        mode="zf_lf",
        selected_group_ids=[1, 2],
        fit_amplitudes=False,
        fit_backgrounds=False,
        fit_constant_background=False,
    )
    result = run_cycles(build_maxent_input(run, config), config)
    # With amplitude/background fitting off, frozen defaults are never rewritten.
    assert result.state.amplitudes[1] == pytest.approx(1.0)
    assert result.state.amplitudes[2] == pytest.approx(1.0)
    assert result.state.backgrounds[1] == pytest.approx(0.0)
    assert result.state.backgrounds[2] == pytest.approx(0.0)


@pytest.mark.parametrize("alpha", [0.5, 1.2, 2.0])
@pytest.mark.parametrize("kind", ["oscillatory", "kubo_toyabe", "static"])
def test_zf_lf_joint_baseline_recovers_exact_polarisation(alpha: float, kind: str) -> None:
    bin_width = 0.04
    n = 256
    time = np.arange(n, dtype=float) * bin_width
    asymmetry = 0.25
    if kind == "oscillatory":
        polarisation = np.exp(-0.2 * time) * np.cos(2.0 * np.pi * 2.0 * time)
    elif kind == "kubo_toyabe":
        polarisation = _kubo_toyabe_polarisation(time, delta=0.3)
    else:
        polarisation = np.ones_like(time)

    run = _fb_run_from_polarisation(
        polarisation,
        alpha=alpha,
        asymmetry=asymmetry,
        n0_total=10000.0,
        bin_width=bin_width,
        noisy=False,
    )
    config = MaxEntConfig(
        n_spectrum_points=128,
        f_min_mhz=0.0,
        f_max_mhz=5.0,
        auto_window=False,
        mode="zf_lf",
        selected_group_ids=[1, 2],
    )
    from_run = build_maxent_input(run, config)
    counts = {
        1: np.asarray(run.histograms[0].counts, dtype=float),
        2: np.asarray(run.histograms[1].counts, dtype=float),
    }
    from_counts = build_maxent_input_from_counts(
        counts,
        config,
        bin_width_us=bin_width,
        t0_bin=0.0,
        group_names={1: "F", 2: "B"},
        field_gauss=0.0,
        alpha=alpha,
        run_number=1,
    )

    for prepared in (from_run, from_counts):
        forward, backward = prepared.groups
        assert forward.amplitude == pytest.approx(1.0)
        assert backward.amplitude == pytest.approx(1.0)
        assert forward.background == pytest.approx(0.0)
        assert backward.background == pytest.approx(0.0)
        np.testing.assert_allclose(forward.signal, asymmetry * polarisation, rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(
            backward.signal, -asymmetry * polarisation, rtol=1e-12, atol=1e-12
        )

    for expected, actual in zip(from_run.groups, from_counts.groups, strict=True):
        np.testing.assert_allclose(actual.time_us, expected.time_us, rtol=0.0, atol=1e-15)
        np.testing.assert_allclose(actual.signal, expected.signal, rtol=1e-14, atol=1e-14)
        np.testing.assert_allclose(actual.sigma, expected.sigma, rtol=1e-14, atol=1e-14)


@pytest.mark.parametrize("kind", ["kubo_toyabe", "damped_cosine"])
def test_zf_lf_joint_baseline_matches_physical_times_for_relaxing_signal(kind: str) -> None:
    bin_width = 0.04
    n = 160
    asymmetry = 0.25
    alpha = 1.5

    def polarisation_fn(t: np.ndarray) -> np.ndarray:
        if kind == "kubo_toyabe":
            return _kubo_toyabe_polarisation(t, delta=0.3)
        return np.exp(-0.25 * np.abs(t)) * np.cos(2.0 * np.pi * 1.8 * t)

    # Shifted integer t0_bins: the two arrays are not elementwise aligned, yet
    # they share almost their entire physical time range.
    run_shifted = _fb_run_from_polarisation(
        polarisation_fn,
        alpha=alpha,
        asymmetry=asymmetry,
        n0_total=10000.0,
        bin_width=bin_width,
        noisy=False,
        t0_bins=(0, 5),
        n_bins=n,
    )
    config = MaxEntConfig(
        n_spectrum_points=64,
        f_min_mhz=0.0,
        f_max_mhz=3.0,
        auto_window=False,
        mode="zf_lf",
        selected_group_ids=[1, 2],
    )
    shifted_input = build_maxent_input(run_shifted, config)
    f_grp, b_grp = shifted_input.groups
    assert not np.allclose(f_grp.time_us, b_grp.time_us)
    # Matching physical times cancels ±A_0 P(t) identically on the overlap, so
    # both traces recover exact ±A_0 P(t) without mean_F(P) - mean_B(P) bias.
    np.testing.assert_allclose(
        f_grp.signal[f_grp.mask],
        asymmetry * polarisation_fn(f_grp.time_us[f_grp.mask]),
        rtol=1e-12,
        atol=1e-12,
    )
    np.testing.assert_allclose(
        b_grp.signal[b_grp.mask],
        -asymmetry * polarisation_fn(b_grp.time_us[b_grp.mask]),
        rtol=1e-12,
        atol=1e-12,
    )


def test_zf_lf_joint_baseline_rejects_disjoint_or_all_excluded_grids() -> None:
    from asymmetry.core.maxent.zf_lf import estimate_zf_lf_baselines

    bin_width = 0.04
    n = 100
    time = np.arange(n, dtype=float) * bin_width
    s_f = 1.2 * 5000.0 * np.ones(n, dtype=float)
    s_b = 5000.0 * np.ones(n, dtype=float)

    # Disjoint valid masks on an aligned grid must raise (never fall back silently).
    mask_f = np.arange(n) < (n // 2)
    mask_b = ~mask_f
    with pytest.raises(ValueError, match="overlapping non-excluded valid time bins"):
        estimate_zf_lf_baselines(
            forward_time_us=time,
            forward_signal=s_f,
            forward_mask=mask_f,
            backward_time_us=time,
            backward_signal=s_b,
            backward_mask=mask_b,
            alpha=1.2,
            exclude_t_min_us=None,
            exclude_t_max_us=None,
            min_positive=1.0e-15,
        )

    # Disjoint physical time grids (half-bin offset) must also raise.
    with pytest.raises(ValueError, match="overlapping non-excluded valid time bins"):
        estimate_zf_lf_baselines(
            forward_time_us=time,
            forward_signal=s_f,
            forward_mask=np.ones(n, dtype=bool),
            backward_time_us=time + 0.5 * bin_width,
            backward_signal=s_b,
            backward_mask=np.ones(n, dtype=bool),
            alpha=1.2,
            exclude_t_min_us=None,
            exclude_t_max_us=None,
            min_positive=1.0e-15,
        )

    # Exclusion window covering all overlapping bins must raise.
    run = _fb_run_from_polarisation(np.ones(n), alpha=1.2, noisy=False, bin_width=bin_width)
    config = MaxEntConfig(
        n_spectrum_points=64,
        f_min_mhz=0.0,
        f_max_mhz=3.0,
        auto_window=False,
        mode="zf_lf",
        selected_group_ids=[1, 2],
        exclude_t_min_us=-1.0,
        exclude_t_max_us=100.0,
    )
    with pytest.raises(ValueError, match="overlapping non-excluded valid time bins"):
        build_maxent_input(run, config)


def test_zf_lf_rejects_non_unit_beta() -> None:
    run = _kubo_toyabe_fb_run(alpha=1.2, noisy=False)
    run.grouping["beta"] = 1.25
    config = MaxEntConfig(
        n_spectrum_points=64,
        f_min_mhz=0.0,
        f_max_mhz=3.0,
        auto_window=False,
        mode="zf_lf",
        selected_group_ids=[1, 2],
    )
    with pytest.raises(ValueError, match="beta"):
        build_maxent_input(run, config)

    # Unit beta succeeds normally.
    run.grouping["beta"] = 1.0
    prepared = build_maxent_input(run, config)
    assert prepared.zf_lf_alpha == pytest.approx(1.2)


@pytest.mark.parametrize("alpha", [0.5, 1.0, 2.0])
def test_zf_lf_baseline_unbiased_for_sparse_poisson(alpha: float) -> None:
    from asymmetry.core.maxent.zf_lf import estimate_zf_lf_baselines

    bin_width = 0.04
    n = 150
    time = np.arange(n, dtype=float) * bin_width
    decay = np.exp(-time / MUON_LIFETIME_US)
    polarisation = _kubo_toyabe_polarisation(time, delta=0.3)
    n0_b_true = 5.0
    asymmetry = 0.25
    expected_f = alpha * n0_b_true * decay * (1.0 + asymmetry * polarisation)
    expected_b = n0_b_true * decay * (1.0 - asymmetry * polarisation)
    mask = np.ones(n, dtype=bool)

    rng = np.random.default_rng(12345 + int(round(alpha * 100)))
    n_trials = 200
    estimates = np.empty(n_trials, dtype=float)
    for trial in range(n_trials):
        counts_f = rng.poisson(expected_f).astype(float)
        counts_b = rng.poisson(expected_b).astype(float)
        _, est_n0_b = estimate_zf_lf_baselines(
            forward_time_us=time,
            forward_signal=counts_f / decay,
            forward_mask=mask,
            backward_time_us=time,
            backward_signal=counts_b / decay,
            backward_mask=mask,
            alpha=alpha,
            exclude_t_min_us=None,
            exclude_t_max_us=None,
            min_positive=1.0e-15,
        )
        estimates[trial] = est_n0_b

    sample_mean = float(np.mean(estimates))
    stderr = float(np.std(estimates, ddof=1) / np.sqrt(n_trials))
    assert abs(sample_mean - n0_b_true) < 3.0 * stderr
    assert abs(sample_mean - n0_b_true) / n0_b_true < 0.02


def test_zf_lf_rejects_zero_or_non_positive_baseline() -> None:
    from asymmetry.core.maxent.zf_lf import estimate_zf_lf_baselines

    n = 64
    config = MaxEntConfig(
        n_spectrum_points=32,
        f_min_mhz=0.0,
        f_max_mhz=3.0,
        auto_window=False,
        mode="zf_lf",
        selected_group_ids=[1, 2],
    )
    with pytest.raises(ValueError, match="strictly positive unpolarised baseline"):
        build_maxent_input_from_counts(
            {1: np.zeros(n), 2: np.zeros(n)},
            config,
            bin_width_us=0.04,
            alpha=1.2,
        )

    time = np.arange(n, dtype=float) * 0.04
    with pytest.raises(ValueError, match="strictly positive unpolarised baseline"):
        estimate_zf_lf_baselines(
            forward_time_us=time,
            forward_signal=-10.0 * np.ones(n),
            forward_mask=np.ones(n, dtype=bool),
            backward_time_us=time,
            backward_signal=-5.0 * np.ones(n),
            backward_mask=np.ones(n, dtype=bool),
            alpha=1.2,
            exclude_t_min_us=None,
            exclude_t_max_us=None,
            min_positive=1.0e-15,
        )


@pytest.mark.parametrize(
    ("true_amp", "expected_bound"),
    [(-0.5, 1.0e-6), (250.0, 100.0)],
    ids=["floor_bound", "cap_bound"],
)
def test_zf_lf_nuisance_clamped_amplitude_refits_offset_and_surfaces_failure(
    true_amp: float,
    expected_bound: float,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from asymmetry.core.maxent.engine import MaxEntGroupInput, MaxEntInput
    from asymmetry.core.maxent.zf_lf import fit_zf_lf_nuisance

    n = 60
    time = np.arange(n, dtype=float) * 0.04
    # Asymmetric bare projection (non-zero weighted mean) + true constant offset
    # so clamping the amplitude shifts the optimal intercept significantly.
    base_f = 1.0 + 0.5 * np.cos(2.0 * np.pi * 1.2 * time)
    base_b = -0.3 + 0.5 * np.cos(2.0 * np.pi * 1.2 * time + np.pi)
    sigma_f = np.full(n, 0.05)
    sigma_b = np.full(n, 0.08)
    true_bg = 0.25
    y_f = true_amp * base_f + true_bg
    y_b = true_amp * base_b + true_bg

    maxent_input = MaxEntInput(
        run_number=1,
        groups=(
            MaxEntGroupInput(
                group_id=1,
                group_name="F",
                time_us=time,
                signal=y_f,
                sigma=sigma_f,
                phase_degrees=0.0,
                mask=np.ones(n, dtype=bool),
            ),
            MaxEntGroupInput(
                group_id=2,
                group_name="B",
                time_us=time,
                signal=y_b,
                sigma=sigma_b,
                phase_degrees=180.0,
                mask=np.ones(n, dtype=bool),
            ),
        ),
        n_spectrum_points=32,
        f_min_mhz=0.0,
        f_max_mhz=3.0,
        default_level=0.01,
        mode="zf_lf",
        zf_lf_alpha=1.0,
    )
    config = MaxEntConfig(
        n_spectrum_points=32,
        f_min_mhz=0.0,
        f_max_mhz=3.0,
        auto_window=False,
        mode="zf_lf",
        fit_amplitudes=True,
        fit_backgrounds=True,
        fit_constant_background=True,
    )
    state = initialize_state(maxent_input, config)
    predictions = {1: base_f.copy(), 2: base_b.copy()}

    fit_zf_lf_nuisance(
        state,
        maxent_input,
        config,
        predictions=predictions,
        amplitude_floor=1.0e-6,
        amplitude_cap=100.0,
        min_positive=1.0e-15,
    )
    a_fit = state.amplitudes[1]
    b_fit = state.backgrounds[1]
    assert a_fit == pytest.approx(expected_bound, rel=1e-12)
    assert state.amplitudes[2] == pytest.approx(a_fit, rel=1e-12)
    assert state.backgrounds[2] == pytest.approx(b_fit, rel=1e-12)

    # Exact first-order optimality ∂χ²/∂b = 0 at the clamped amplitude.
    grad_b = float(
        np.sum((y_f - a_fit * base_f - b_fit) / sigma_f**2)
        + np.sum((y_b - a_fit * base_b - b_fit) / sigma_b**2)
    )
    assert grad_b == pytest.approx(0.0, abs=1e-10)

    # Strictly lower χ² than retaining the unconstrained intercept true_bg.
    chi2_refit = float(
        np.sum(((y_f - a_fit * base_f - b_fit) / sigma_f) ** 2)
        + np.sum(((y_b - a_fit * base_b - b_fit) / sigma_b) ** 2)
    )
    chi2_unconstrained_bg = float(
        np.sum(((y_f - a_fit * base_f - true_bg) / sigma_f) ** 2)
        + np.sum(((y_b - a_fit * base_b - true_bg) / sigma_b) ** 2)
    )
    assert chi2_refit < chi2_unconstrained_bg

    # Non-finite predictions or LinAlgError must raise without mutating state.
    saved_amps = dict(state.amplitudes)
    saved_bgs = dict(state.backgrounds)
    bad_predictions = {1: np.full(n, np.nan), 2: base_b.copy()}
    with pytest.raises(ValueError, match="failed to produce finite parameters"):
        fit_zf_lf_nuisance(
            state,
            maxent_input,
            config,
            predictions=bad_predictions,
            amplitude_floor=1.0e-6,
            amplitude_cap=100.0,
            min_positive=1.0e-15,
        )
    assert state.amplitudes == saved_amps
    assert state.backgrounds == saved_bgs

    def _raise_linalg(*_args, **_kwargs):
        raise np.linalg.LinAlgError("SVD did not converge")

    monkeypatch.setattr(np.linalg, "lstsq", _raise_linalg)
    with pytest.raises(ValueError, match="failed to produce finite parameters"):
        fit_zf_lf_nuisance(
            state,
            maxent_input,
            config,
            predictions=predictions,
            amplitude_floor=1.0e-6,
            amplitude_cap=100.0,
            min_positive=1.0e-15,
        )
    assert state.amplitudes == saved_amps
    assert state.backgrounds == saved_bgs


@pytest.mark.parametrize("t0_bins", [(0, 0), (0, 2)], ids=["aligned", "non_aligned"])
def test_zf_lf_joint_baseline_ignores_spike_in_exclusion_window(t0_bins: tuple[int, int]) -> None:
    bin_width = 0.04
    n = 200
    asymmetry = 0.25
    alpha = 1.4
    polarisation = np.ones(n, dtype=float)
    run = _fb_run_from_polarisation(
        polarisation,
        alpha=alpha,
        asymmetry=asymmetry,
        n0_total=10000.0,
        bin_width=bin_width,
        noisy=False,
        t0_bins=t0_bins,
    )
    # Inject a massive glitch inside [1.0, 2.0] µs (bins 25..50).
    glitch_counts = np.asarray(run.histograms[0].counts, dtype=float).copy()
    glitch_counts[35] = 1.0e7
    run.histograms[0] = Histogram(counts=glitch_counts, bin_width=bin_width, t0_bin=t0_bins[0])

    config = MaxEntConfig(
        n_spectrum_points=64,
        f_min_mhz=0.0,
        f_max_mhz=3.0,
        auto_window=False,
        mode="zf_lf",
        selected_group_ids=[1, 2],
        exclude_t_min_us=1.0,
        exclude_t_max_us=2.0,
    )
    prepared = build_maxent_input(run, config)
    f_grp, b_grp = prepared.groups
    outside_f = f_grp.mask & ((f_grp.time_us < 1.0) | (f_grp.time_us > 2.0))
    outside_b = b_grp.mask & ((b_grp.time_us < 1.0) | (b_grp.time_us > 2.0))
    np.testing.assert_allclose(f_grp.signal[outside_f], asymmetry, rtol=1e-6, atol=1e-6)
    np.testing.assert_allclose(b_grp.signal[outside_b], -asymmetry, rtol=1e-6, atol=1e-6)
    inside_f = (f_grp.time_us >= 1.0) & (f_grp.time_us <= 2.0)
    assert float(np.min(f_grp.sigma[inside_f])) > 1.0e5 * float(np.median(f_grp.sigma[outside_f]))


def test_zf_lf_noiseless_damped_cosine_is_invariant_across_alpha() -> None:
    bin_width = 0.04
    n = 300
    time = np.arange(n, dtype=float) * bin_width
    polarisation = np.exp(-0.2 * time) * np.cos(2.0 * np.pi * 2.0 * time)
    config = MaxEntConfig(
        n_spectrum_points=256,
        f_min_mhz=0.0,
        f_max_mhz=5.0,
        auto_window=False,
        outer_cycles=10,
        inner_iterations=12,
        mode="zf_lf",
        selected_group_ids=[1, 2],
    )
    areas: list[float] = []
    for alpha in (0.5, 1.0, 2.0):
        run = _fb_run_from_polarisation(
            polarisation,
            alpha=alpha,
            asymmetry=0.25,
            n0_total=10000.0,
            bin_width=bin_width,
            noisy=False,
        )
        counts = {
            1: np.asarray(run.histograms[0].counts, dtype=float),
            2: np.asarray(run.histograms[1].counts, dtype=float),
        }
        result = maxent_from_counts(
            counts,
            config,
            bin_width_us=bin_width,
            alpha=alpha,
            early_stop=False,
        )
        n_obs = 2 * n
        assert result.diagnostics.chi2[-1] / n_obs < 0.1
        assert result.state.phases == {1: 0.0, 2: 180.0}
        assert result.state.amplitudes[1] == pytest.approx(result.state.amplitudes[2], rel=1e-12)
        assert result.state.backgrounds[1] == pytest.approx(result.state.backgrounds[2], rel=1e-12)
        peak_freq = float(result.frequencies_mhz[int(np.argmax(result.spectrum))])
        assert peak_freq == pytest.approx(2.0, abs=0.05)
        band = (result.frequencies_mhz >= 1.5) & (result.frequencies_mhz <= 2.5)
        areas.append(float(np.trapezoid(result.spectrum[band], result.frequencies_mhz[band])))

    assert max(areas) - min(areas) < 0.05 * float(np.mean(areas))


@pytest.mark.parametrize("noisy", [False, True], ids=["noiseless", "poisson"])
def test_zf_lf_kubo_toyabe_consistent_across_alpha_and_specbg(noisy: bool) -> None:
    config = MaxEntConfig(
        n_spectrum_points=128,
        f_min_mhz=0.0,
        f_max_mhz=3.0,
        auto_window=False,
        outer_cycles=10,
        inner_iterations=12,
        mode="zf_lf",
        selected_group_ids=[1, 2],
        specbg_enabled=True,
        specbg_gaussian_width_mhz=0.03,
        specbg_lorentzian_width_mhz=0.03,
        specbg_lorentzian_fraction=0.0,
    )
    near_zero_weights: list[float] = []
    for alpha in (0.5, 1.0, 1.2, 2.0):
        run = _kubo_toyabe_fb_run(alpha=alpha, noisy=noisy, n0_total=10000.0, seed=11)
        prepared = build_maxent_input(run, config)
        result = run_cycles(prepared, config, early_stop=False)
        n_obs = sum(int(np.count_nonzero(g.mask)) for g in prepared.groups)
        chi2_red = result.diagnostics.chi2[-1] / n_obs
        assert chi2_red < (0.15 if not noisy else 1.5)
        assert result.state.phases == {1: 0.0, 2: 180.0}
        assert result.state.amplitudes[1] == pytest.approx(result.state.amplitudes[2], rel=1e-12)
        assert result.state.backgrounds[1] == pytest.approx(result.state.backgrounds[2], rel=1e-12)

        freqs = result.frequencies_mhz
        spec = result.spectrum
        assert freqs[int(np.argmax(spec))] < (0.1 if not noisy else 0.5)
        near0 = float(np.trapezoid(spec[freqs < 0.5], freqs[freqs < 0.5]))
        away = float(np.trapezoid(spec[freqs > 1.5], freqs[freqs > 1.5]))
        assert near0 > away
        near_zero_weights.append(near0)

        # SpecBG suppresses the ν = 0 static tail peak while retaining the dipolar shoulder
        # around √2·δ/(2π) ≈ 0.07–0.12 MHz.
        raw_ds = result.as_dataset(run)
        sub_ds = result.as_dataset(run, config)
        assert abs(sub_ds.asymmetry[0]) < 0.2 * abs(raw_ds.asymmetry[0])
        shoulder = (freqs >= 0.06) & (freqs <= 0.15)
        assert float(np.trapezoid(sub_ds.asymmetry[shoulder], freqs[shoulder])) > 0.2

    spread_limit = 0.08 if not noisy else 0.25
    assert max(near_zero_weights) - min(near_zero_weights) < spread_limit * float(
        np.mean(near_zero_weights)
    )


@pytest.mark.parametrize(
    ("fit_amp", "fit_bg", "fit_const_bg"),
    [
        (False, False, False),
        (True, False, False),
        (False, True, False),
        (False, False, True),
        (True, True, True),
    ],
)
def test_zf_lf_nuisance_toggle_combinations(
    fit_amp: bool, fit_bg: bool, fit_const_bg: bool
) -> None:
    run = _kubo_toyabe_fb_run(alpha=1.6, noisy=False)
    config = MaxEntConfig(
        n_spectrum_points=64,
        f_min_mhz=0.0,
        f_max_mhz=3.0,
        auto_window=False,
        outer_cycles=3,
        inner_iterations=4,
        mode="zf_lf",
        selected_group_ids=[1, 2],
        fit_phases=True,
        fit_amplitudes=fit_amp,
        fit_backgrounds=fit_bg,
        fit_constant_background=fit_const_bg,
    )
    prepared = build_maxent_input(run, config)
    state = initialize_state(prepared, config)
    # Seed distinct non-default starting values to prove disabled parameters stay frozen.
    state.amplitudes = {1: 0.7, 2: 1.3}
    state.backgrounds = {1: 0.02, 2: -0.03}

    result = run_cycles(prepared, config, state=state, early_stop=False)
    # Phases stay pinned even with fit_phases=True.
    assert result.state.phases == {1: 0.0, 2: 180.0}
    if fit_amp:
        assert result.state.amplitudes[1] == pytest.approx(result.state.amplitudes[2], rel=1e-12)
        assert result.state.amplitudes[1] != pytest.approx(0.7)
    else:
        assert result.state.amplitudes[1] == pytest.approx(0.7)
        assert result.state.amplitudes[2] == pytest.approx(1.3)
    if fit_bg or fit_const_bg:
        assert result.state.backgrounds[1] == pytest.approx(result.state.backgrounds[2], rel=1e-12)
        assert result.state.backgrounds[1] != pytest.approx(0.02)
    else:
        assert result.state.backgrounds[1] == pytest.approx(0.02)
        assert result.state.backgrounds[2] == pytest.approx(-0.03)


def test_zf_lf_alpha_change_invalidates_state_signature() -> None:
    run_a = _kubo_toyabe_fb_run(alpha=1.0, noisy=False)
    run_b = _kubo_toyabe_fb_run(alpha=1.4, noisy=False)
    config = MaxEntConfig(
        n_spectrum_points=64,
        f_min_mhz=0.0,
        f_max_mhz=3.0,
        auto_window=False,
        mode="zf_lf",
        selected_group_ids=[1, 2],
    )
    state = initialize_state(build_maxent_input(run_a, config), config)
    with pytest.raises(ValueError, match="restart"):
        run_cycles(build_maxent_input(run_b, config), config, state=state, cycles=1)


def test_mode_round_trips_and_change_forces_restart() -> None:
    assert MaxEntConfig().mode == "general"
    assert MaxEntConfig.from_dict({"mode": "zf_lf"}).mode == "zf_lf"
    assert MaxEntConfig.from_dict({"mode": "nonsense"}).mode == "general"

    run = _kubo_toyabe_fb_run()
    base = MaxEntConfig(
        n_spectrum_points=64,
        f_min_mhz=0.0,
        f_max_mhz=3.0,
        auto_window=False,
        selected_group_ids=[1, 2],
    )
    prepared = build_maxent_input(run, base)
    state = initialize_state(prepared, base)
    zf = MaxEntConfig(
        n_spectrum_points=64,
        f_min_mhz=0.0,
        f_max_mhz=3.0,
        auto_window=False,
        selected_group_ids=[1, 2],
        mode="zf_lf",
    )
    with pytest.raises(ValueError, match="restart"):
        run_cycles(build_maxent_input(run, zf), zf, state=state, cycles=1)


def test_specbg_subtracts_central_peak_on_a_copy() -> None:
    frequencies = np.linspace(0.0, 3.0, 256)
    # A strong central peak plus a weak satellite at 1.5 MHz.
    central = np.exp(-((frequencies / 0.2) ** 2))
    satellite = 0.1 * np.exp(-(((frequencies - 1.5) / 0.1) ** 2))
    spectrum = central + satellite

    result = subtract_zero_frequency(
        frequencies,
        spectrum,
        gaussian_width=0.2,
        lorentzian_width=0.2,
        lorentzian_fraction=0.0,
    )
    # The central feature is strongly suppressed; the satellite survives.
    assert abs(result[0]) < 0.2 * spectrum[0]
    satellite_idx = int(np.argmin(np.abs(frequencies - 1.5)))
    assert result[satellite_idx] == pytest.approx(spectrum[satellite_idx], abs=0.02)
    # Display-only: the input array is untouched.
    assert spectrum[0] == pytest.approx(central[0] + satellite[0])


def test_apply_maxent_specbg_skips_when_window_excludes_zero() -> None:
    # SpecBG subtracts a zero-centred peak, so it must be a no-op for an LF-style
    # window that does not reach zero frequency (peak is at the Larmor line).
    import numpy as np

    from asymmetry.core.data.dataset import MuonDataset
    from asymmetry.core.representation.frequency import apply_maxent_specbg

    freqs = np.linspace(20.0, 24.0, 128)  # window far from zero
    values = 1.0 + 0.1 * np.exp(-(((freqs - 22.0) / 0.2) ** 2))
    dataset = MuonDataset(
        time=freqs, asymmetry=values.copy(), error=np.zeros_like(freqs), metadata={}
    )
    config = MaxEntConfig(
        mode="zf_lf",
        specbg_enabled=True,
        specbg_gaussian_width_mhz=0.2,
        specbg_lorentzian_width_mhz=0.2,
    )
    result = apply_maxent_specbg(dataset, config)
    np.testing.assert_allclose(result.asymmetry, values)


def test_as_dataset_is_the_single_specbg_application_point() -> None:
    # SpecBG now flows through MaxEntResult.as_dataset(config) — one place both
    # the on-demand representation and the live worker reach.  Passing the config
    # applies the zero-frequency subtraction; omitting it leaves the spectrum raw.
    run = _kubo_toyabe_fb_run()
    config = MaxEntConfig(
        n_spectrum_points=128,
        f_min_mhz=0.0,
        f_max_mhz=3.0,
        auto_window=False,
        outer_cycles=4,
        inner_iterations=4,
        mode="zf_lf",
        selected_group_ids=[1, 2],
        specbg_enabled=True,
        specbg_gaussian_width_mhz=0.2,
        specbg_lorentzian_width_mhz=0.2,
    )
    result = run_cycles(build_maxent_input(run, config), config)

    raw = result.as_dataset(run)
    subtracted = result.as_dataset(run, config)
    # The zero-frequency central peak is suppressed only on the config path.
    assert abs(subtracted.asymmetry[0]) < abs(raw.asymmetry[0])
    # as_dataset(config) and the re-exported helper agree (one implementation).
    from asymmetry.core.representation.frequency import apply_maxent_specbg

    direct = apply_maxent_specbg(result.as_dataset(run), config)
    np.testing.assert_allclose(subtracted.asymmetry, direct.asymmetry)


def test_spectrum_and_log_export_are_well_formed() -> None:
    run = _kubo_toyabe_fb_run()
    config = MaxEntConfig(
        n_spectrum_points=64,
        f_min_mhz=0.0,
        f_max_mhz=3.0,
        auto_window=False,
        outer_cycles=3,
        inner_iterations=3,
        selected_group_ids=[1, 2],
    )
    result = run_cycles(build_maxent_input(run, config), config)

    spectrum_text = spectrum_to_text(result, config)
    assert spectrum_text.startswith("# MaxEnt spectrum")
    assert "frequency_MHz" in spectrum_text
    data_lines = [ln for ln in spectrum_text.splitlines() if not ln.startswith("#")]
    assert len(data_lines) == result.frequencies_mhz.size
    assert len(data_lines[0].split("\t")) == 3

    log_text = run_log_text(result, config)
    assert "per-cycle convergence" in log_text
    assert "final group phases" in log_text


# ── deadtime fit: recover a known injected non-paralysable deadtime ──────────


def _decay_histogram(
    *,
    amplitude: float,
    bin_width: float,
    n_bins: int,
    tau_inj_us: float,
    num_good_frames: float,
) -> Histogram:
    """A muon exponential with rational non-paralysable count loss; units are µs."""
    k = np.arange(n_bins, dtype=np.float64)
    times_us = (k + 1.0) * bin_width
    true_counts = amplitude * np.exp(-times_us / MUON_LIFETIME_US)
    frame_window = float(num_good_frames) * float(bin_width)
    observed = true_counts / (1 + true_counts * float(tau_inj_us) / frame_window)
    return Histogram(counts=observed, bin_width=bin_width, t0_bin=0)


def test_fit_deadtime_recovers_known_injected_value() -> None:
    # At t0, N d/(F Δt) = 0.05 with d and Δt both in µs.
    bin_width = 0.016
    frames = 2.0e5
    amplitude = 3200.0
    tau_inj = 0.05  # µs (50 ns)
    histograms = [
        _decay_histogram(
            amplitude=amplitude,
            bin_width=bin_width,
            n_bins=400,
            tau_inj_us=tau_inj,
            num_good_frames=frames,
        )
        for _ in range(2)
    ]
    recovered = calibrate_deadtime_from_histograms(histograms, num_good_frames=frames)
    assert recovered is not None
    assert len(recovered) == 2
    for tau_fit in recovered:
        assert tau_fit == pytest.approx(tau_inj, abs=1e-9)


def test_fit_deadtime_returns_near_zero_for_a_clean_run() -> None:
    bin_width = 0.016
    frames = 2.0e5
    histograms = [
        _decay_histogram(
            amplitude=3200.0,
            bin_width=bin_width,
            n_bins=400,
            tau_inj_us=0.0,
            num_good_frames=frames,
        )
    ]
    recovered = calibrate_deadtime_from_histograms(histograms, num_good_frames=frames)
    assert recovered is not None
    # No injected loss → the fitted deadtime collapses to ≈0 (a few ps at most).
    assert recovered[0] == pytest.approx(0.0, abs=1.0e-3)

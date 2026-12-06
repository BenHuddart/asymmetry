"""Regression tests for ZF/LF MaxEnt baseline normalisation and tied nuisance fitting."""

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
)
from asymmetry.core.utils.constants import MUON_LIFETIME_US
from tests.core.test_maxent_calibration import (
    _fb_run_from_polarisation,
    _kubo_toyabe_fb_run,
    _kubo_toyabe_polarisation,
)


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
    from dataclasses import replace

    run = _kubo_toyabe_fb_run(alpha=1.0, noisy=False)
    config = MaxEntConfig(
        n_spectrum_points=64,
        f_min_mhz=0.0,
        f_max_mhz=3.0,
        auto_window=False,
        mode="zf_lf",
        selected_group_ids=[1, 2],
    )
    prepared = build_maxent_input(run, config)
    state = initialize_state(prepared, config)
    altered = replace(prepared, zf_lf_alpha=1.4)
    with pytest.raises(ValueError, match="restart"):
        run_cycles(altered, config, state=state, cycles=1)


def test_zf_lf_rejects_mismatched_bin_widths() -> None:
    n = 120
    t_f = np.arange(n, dtype=float) * 0.04
    t_b = np.arange(n, dtype=float) * 0.08
    # Unpolarised counts with 2x different bin exposures (0.04 vs 0.08 µs).
    hist_f = Histogram(counts=4000.0 * np.exp(-t_f / MUON_LIFETIME_US), bin_width=0.04, t0_bin=0)
    hist_b = Histogram(counts=8000.0 * np.exp(-t_b / MUON_LIFETIME_US), bin_width=0.08, t0_bin=0)
    run = Run(
        run_number=10,
        histograms=[hist_f, hist_b],
        metadata={"field": 0.0},
        grouping={
            "groups": {1: [1], 2: [2]},
            "group_names": {1: "F", 2: "B"},
            "alpha": 1.0,
            "first_good_bin": 0,
            "last_good_bin": n - 1,
            "deadtime_correction": False,
        },
    )
    config = MaxEntConfig(
        n_spectrum_points=64,
        f_min_mhz=0.0,
        f_max_mhz=3.0,
        auto_window=False,
        mode="zf_lf",
        selected_group_ids=[1, 2],
    )
    with pytest.raises(ValueError, match="matching time-bin widths"):
        build_maxent_input(run, config)


def test_zf_lf_bunched_shifted_grid_recovers_exact_polarisation() -> None:
    bin_width = 0.04
    n = 160
    asymmetry = 0.25
    alpha = 1.4

    # 1. Constant static P(t) = 1 with t0_bins=(0, 1) and bunching_factor=2:
    # bunched bin centres are staggered by 0.04 µs, so raw fallback applies exact
    # analytic sinh(K dt / 2tau) / sinh(dt / 2tau) scaling.
    run_static = _fb_run_from_polarisation(
        lambda t: np.ones_like(t),
        alpha=alpha,
        asymmetry=asymmetry,
        n0_total=10000.0,
        bin_width=bin_width,
        noisy=False,
        t0_bins=(0, 1),
        n_bins=n,
    )
    config = MaxEntConfig(
        n_spectrum_points=64,
        f_min_mhz=0.0,
        f_max_mhz=3.0,
        auto_window=False,
        mode="zf_lf",
        selected_group_ids=[1, 2],
        time_binning_factor=2,
    )
    prepared_static = build_maxent_input(run_static, config)
    f_grp, b_grp = prepared_static.groups
    assert not np.allclose(f_grp.time_us, b_grp.time_us)
    np.testing.assert_allclose(f_grp.signal[f_grp.mask], asymmetry, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(b_grp.signal[b_grp.mask], -asymmetry, rtol=1e-12, atol=1e-12)

    # 2. Relaxing Kubo–Toyabe with t0_bins=(0, 1) and time_binning_factor=2:
    run_kt = _fb_run_from_polarisation(
        lambda t: _kubo_toyabe_polarisation(t, delta=0.3),
        alpha=alpha,
        asymmetry=asymmetry,
        n0_total=10000.0,
        bin_width=bin_width,
        noisy=False,
        t0_bins=(0, 1),
        n_bins=n,
    )
    prepared_kt = build_maxent_input(run_kt, config)
    f_kt, b_kt = prepared_kt.groups
    np.testing.assert_allclose(
        f_kt.signal[f_kt.mask],
        asymmetry * _kubo_toyabe_polarisation(f_kt.time_us[f_kt.mask], delta=0.3),
        rtol=1e-3,
        atol=1e-3,
    )
    np.testing.assert_allclose(
        b_kt.signal[b_kt.mask],
        -asymmetry * _kubo_toyabe_polarisation(b_kt.time_us[b_kt.mask], delta=0.3),
        rtol=1e-3,
        atol=1e-3,
    )

    # 3. Half-bin non-overlapping raw offsets must still raise even with bunching.
    from asymmetry.core.maxent.engine import GroupCountSignal
    from asymmetry.core.maxent.zf_lf import estimate_zf_lf_baselines

    t_raw = np.arange(n, dtype=float) * bin_width
    raw_f = GroupCountSignal(1, "F", t_raw, 5000.0 * np.ones(n), np.ones(n))
    raw_b = GroupCountSignal(2, "B", t_raw + 0.5 * bin_width, 5000.0 * np.ones(n), np.ones(n))
    t_bunched = np.arange(n // 2, dtype=float) * (2.0 * bin_width)
    with pytest.raises(ValueError, match="overlapping non-excluded valid time bins"):
        estimate_zf_lf_baselines(
            forward_time_us=t_bunched,
            forward_signal=10000.0 * np.ones(n // 2),
            forward_mask=np.ones(n // 2, dtype=bool),
            backward_time_us=t_bunched + 0.5 * bin_width,
            backward_signal=10000.0 * np.ones(n // 2),
            backward_mask=np.ones(n // 2, dtype=bool),
            alpha=1.0,
            exclude_t_min_us=None,
            exclude_t_max_us=None,
            min_positive=1.0e-15,
            raw_bunched_fallback=lambda: (raw_f, raw_b, 2),
        )


def test_zf_lf_alpha_provenance_surfaces_same_run_estimate() -> None:
    run = _kubo_toyabe_fb_run(alpha=1.2, noisy=False)
    run.grouping["alpha_policy"] = {"mode": "per_run_estimate"}
    config = MaxEntConfig(
        n_spectrum_points=64,
        f_min_mhz=0.0,
        f_max_mhz=3.0,
        auto_window=False,
        outer_cycles=2,
        inner_iterations=2,
        mode="zf_lf",
        selected_group_ids=[1, 2],
    )
    prepared = build_maxent_input(run, config)
    assert prepared.metadata["zf_lf_alpha_provenance"] == "same_run_estimate"
    result = run_cycles(prepared, config, early_stop=False)
    spec_text = spectrum_to_text(result, config)
    log_text = run_log_text(result, config)
    assert "(same-run count ratio; static tails absorbed)" in spec_text
    assert "(same-run count ratio; static tails absorbed)" in log_text

    # An independently calibrated α from a different reference run is marked "calibrated".
    run.grouping.pop("alpha_policy")
    run.grouping["alpha_method"] = "count_fit"
    run.grouping["alpha_reference_run"] = 999
    cal_input = build_maxent_input(run, config)
    assert cal_input.metadata["zf_lf_alpha_provenance"] == "calibrated"
    cal_result = run_cycles(cal_input, config, early_stop=False)
    assert "(same-run count ratio; static tails absorbed)" not in spectrum_to_text(
        cal_result, config
    )


def test_zf_lf_from_counts_preserves_mapping_insertion_order() -> None:
    bin_width = 0.04
    n = 160
    time = np.arange(n, dtype=float) * bin_width
    decay = np.exp(-time / MUON_LIFETIME_US)
    polarisation = _kubo_toyabe_polarisation(time, delta=0.3)
    asymmetry = 0.25
    alpha = 2.0
    n0_b = 4000.0
    counts_forward = alpha * n0_b * decay * (1.0 + asymmetry * polarisation)
    counts_backward = n0_b * decay * (1.0 - asymmetry * polarisation)

    config = MaxEntConfig(
        n_spectrum_points=64,
        f_min_mhz=0.0,
        f_max_mhz=3.0,
        auto_window=False,
        mode="zf_lf",
    )
    # Key 9 is inserted BEFORE key 2: group 9 must stay forward (0°) with α baseline.
    prepared = build_maxent_input_from_counts(
        {9: counts_forward, 2: counts_backward},
        config,
        bin_width_us=bin_width,
        alpha=alpha,
    )
    assert [g.group_id for g in prepared.groups] == [9, 2]
    assert [g.phase_degrees for g in prepared.groups] == [0.0, 180.0]
    assert prepared.metadata["zf_lf_alpha_provenance"] == "explicit"
    np.testing.assert_allclose(
        prepared.groups[0].signal, asymmetry * polarisation, rtol=1e-12, atol=1e-12
    )
    np.testing.assert_allclose(
        prepared.groups[1].signal, -asymmetry * polarisation, rtol=1e-12, atol=1e-12
    )


def test_zf_lf_resolves_selected_projection_orientation_over_global_fb() -> None:
    n = 100
    bin_width = 0.04
    time = np.arange(n, dtype=float) * bin_width
    decay = np.exp(-time / MUON_LIFETIME_US)
    pol = _kubo_toyabe_polarisation(time, delta=0.3)
    asymmetry = 0.25
    # Global FB is (1, 2) with non-unit scalar beta=1.4; projection "UD" declares
    # forward=4, backward=3, alpha=1.1 (with unit projection beta=1.0).
    h1 = Histogram(counts=3000.0 * decay, bin_width=bin_width, t0_bin=0)
    h2 = Histogram(counts=3000.0 * decay, bin_width=bin_width, t0_bin=0)
    h3 = Histogram(counts=4000.0 * decay * (1.0 - asymmetry * pol), bin_width=bin_width, t0_bin=0)
    h4 = Histogram(
        counts=1.1 * 4000.0 * decay * (1.0 + asymmetry * pol), bin_width=bin_width, t0_bin=0
    )
    run = Run(
        run_number=77,
        histograms=[h1, h2, h3, h4],
        metadata={"field": 0.0},
        grouping={
            "groups": {1: [1], 2: [2], 3: [3], 4: [4]},
            "group_names": {1: "F", 2: "B", 3: "D", 4: "U"},
            "projections": [
                {"label": "FB", "forward_group": 1, "backward_group": 2, "alpha": 0.8},
                {"label": "UD", "forward_group": 4, "backward_group": 3, "alpha": 1.1},
            ],
            "forward_group": 1,
            "backward_group": 2,
            "alpha": 0.8,
            "beta": 1.4,
            "first_good_bin": 0,
            "last_good_bin": n - 1,
            "deadtime_correction": False,
        },
    )
    config = MaxEntConfig(
        n_spectrum_points=64,
        f_min_mhz=0.0,
        f_max_mhz=3.0,
        auto_window=False,
        mode="zf_lf",
        selected_group_ids=[3, 4],
    )
    prepared = build_maxent_input(run, config)
    assert [g.group_id for g in prepared.groups] == [4, 3]
    assert [g.phase_degrees for g in prepared.groups] == [0.0, 180.0]
    assert prepared.zf_lf_alpha == pytest.approx(1.1)
    np.testing.assert_allclose(prepared.groups[0].signal, asymmetry * pol, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(prepared.groups[1].signal, -asymmetry * pol, rtol=1e-12, atol=1e-12)

    # Conflicting projection orientations for the same unordered pair must raise.
    run.grouping["projections"].append(
        {"label": "DU", "forward_group": 3, "backward_group": 4, "alpha": 1.1}
    )
    with pytest.raises(ValueError, match="conflicting orientations"):
        build_maxent_input(run, config)


@pytest.mark.parametrize("bad_alpha", [0.0, -1.0, float("nan"), float("inf")])
def test_zf_lf_rejects_explicit_invalid_alpha_at_boundary(bad_alpha: float) -> None:
    counts = {1: np.full(64, 100.0), 2: np.full(64, 100.0)}
    config = MaxEntConfig(
        n_spectrum_points=32,
        f_min_mhz=0.0,
        f_max_mhz=3.0,
        auto_window=False,
        mode="zf_lf",
    )
    with pytest.raises(ValueError, match="finite positive alpha"):
        build_maxent_input_from_counts(counts, config, bin_width_us=0.04, alpha=bad_alpha)

    run = _kubo_toyabe_fb_run(alpha=1.0, noisy=False)
    run.grouping["alpha"] = bad_alpha
    with pytest.raises(ValueError, match="finite positive alpha"):
        build_maxent_input(run, config)


def test_zf_lf_nuisance_rejects_rank_deficient_design_and_zero_amplitude() -> None:
    from asymmetry.core.maxent.zf_lf import fit_zf_lf_nuisance

    run = _kubo_toyabe_fb_run(alpha=1.2, noisy=False)
    config = MaxEntConfig(
        n_spectrum_points=32,
        f_min_mhz=0.0,
        f_max_mhz=3.0,
        auto_window=False,
        mode="zf_lf",
        selected_group_ids=[1, 2],
        fit_amplitudes=True,
        fit_backgrounds=True,
    )
    prepared = build_maxent_input(run, config)
    state = initialize_state(prepared, config)
    saved_amps = dict(state.amplitudes)
    saved_bgs = dict(state.backgrounds)

    # Zero forward predictions -> rank-deficient design column for amplitude.
    zero_preds = {g.group_id: np.zeros_like(g.time_us) for g in prepared.groups}
    with pytest.raises(ValueError, match="rank-deficient"):
        fit_zf_lf_nuisance(
            state,
            prepared,
            config,
            predictions=zero_preds,
            amplitude_floor=1.0e-6,
            amplitude_cap=100.0,
            min_positive=1.0e-15,
        )
    assert state.amplitudes == saved_amps
    assert state.backgrounds == saved_bgs

    # Zero amplitude seed must raise rather than silently substituting 1.0.
    state.amplitudes = {1: 0.0, 2: 1.0}
    with pytest.raises(ValueError, match="non-zero group amplitude"):
        fit_zf_lf_nuisance(
            state,
            prepared,
            config,
            predictions={g.group_id: np.ones_like(g.time_us) for g in prepared.groups},
            amplitude_floor=1.0e-6,
            amplitude_cap=100.0,
            min_positive=1.0e-15,
        )

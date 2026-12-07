"""Tests for the shared averaged grouped-FFT spectrum core (Phase 3)."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

from asymmetry.core.data.dataset import Histogram, MuonDataset, Run
from asymmetry.core.fourier.fft import (
    average_fourier_display_values,
    fft_complex_asymmetry,
    fourier_display_values,
)
from asymmetry.core.fourier.grouped import build_group_signal_dataset
from asymmetry.core.fourier.spectrum import (
    GroupSpectrumConfig,
    compute_average_group_spectrum,
    precompute_group_fourier_inputs,
)
from asymmetry.core.transform.reference_scale import ReferenceScaleRequest


def _run() -> Run:
    rng = np.random.default_rng(0)
    counts_f = 1000.0 * np.exp(-np.arange(64) * 0.02) + rng.normal(0, 1, 64)
    counts_b = 950.0 * np.exp(-np.arange(64) * 0.02) + rng.normal(0, 1, 64)
    return Run(
        run_number=11,
        histograms=[
            Histogram(counts=np.abs(counts_f), bin_width=0.05, t0_bin=0),
            Histogram(counts=np.abs(counts_b), bin_width=0.05, t0_bin=0),
        ],
        metadata={"field": 100.0},
        grouping={
            "groups": {1: [1], 2: [2]},
            "group_names": {1: "Fwd", 2: "Bwd"},
            "first_good_bin": 0,
            "last_good_bin": 63,
        },
    )


def _golden_average(run: Run, config: GroupSpectrumConfig) -> np.ndarray:
    """Replicate the GUI averaged-FFT pipeline inline (non-entropy modes)."""
    prepared, ref_t0 = precompute_group_fourier_inputs(run)
    values = []
    for gid in (1, 2):
        gds = build_group_signal_dataset(
            run, gid, center_signal=False, reference_t0_bin=ref_t0, prepared=prepared
        )
        freqs, spectrum = fft_complex_asymmetry(
            gds,
            window=config.window,
            padding_factor=config.padding,
            subtract_average_signal=config.subtract_average_signal,
            # "(Power)^1/2" is a canonical (non-derived) mode, so the shared core
            # applies the fractional footing + percent amplitude calibration; the
            # inline replica must do the same to stay a self-consistency pin.
            fractional=True,
            amplitude_calibration=True,
        )
        values.append(fourier_display_values(spectrum, display=config.display))
    averaged, _err = average_fourier_display_values(values, estimate_error=False)
    return averaged


def test_average_matches_inline_pipeline():
    run = _run()
    config = GroupSpectrumConfig(display="(Power)^1/2")
    spectrum = compute_average_group_spectrum(run, config)
    assert spectrum is not None
    np.testing.assert_allclose(spectrum.asymmetry, _golden_average(run, config))
    assert spectrum.metadata["fourier_group_output"] == "average"
    assert spectrum.metadata["group_ids"] == [1, 2]


def test_selected_group_subset_changes_label_and_ids():
    run = _run()
    config = GroupSpectrumConfig(selected_group_ids=[1])
    spectrum = compute_average_group_spectrum(run, config)
    assert spectrum is not None
    assert spectrum.metadata["group_ids"] == [1]
    assert "Average (" in spectrum.metadata["run_label"]


def test_no_groups_returns_none():
    run = Run(run_number=1, histograms=[Histogram(np.array([1.0, 2.0]), 0.1)], grouping={})
    assert compute_average_group_spectrum(run, GroupSpectrumConfig()) is None


def test_empty_selection_returns_none():
    run = _run()
    config = GroupSpectrumConfig(selected_group_ids=[])
    assert compute_average_group_spectrum(run, config) is None


def test_config_from_dict_round_trip_fields():
    config = GroupSpectrumConfig.from_dict(
        {
            "display": "Cos",
            "padding": 4,
            "window": "gaussian",
            "t_min_us": 0.1,
            "t_max_us": 8.0,
            "selected_group_ids": [2],
            "group_phase_degrees": {"1": 12.0, "2": -3.0},
        }
    )
    assert config.display == "Cos"
    assert config.padding == 4
    assert config.window == "gaussian"
    assert config.t_min_us == 0.1
    assert config.t_max_us == 8.0
    assert config.selected_group_ids == [2]
    assert config.group_phase_degrees == {1: 12.0, 2: -3.0}


def test_phase_modes_use_resolved_group_phases():
    run = _run()
    # "Phase" is the phase-corrected display mode that consumes per-group phases.
    base = compute_average_group_spectrum(run, GroupSpectrumConfig(display="Phase"))
    phased = compute_average_group_spectrum(
        run,
        GroupSpectrumConfig(display="Phase", group_phase_degrees={1: 45.0, 2: 90.0}),
    )
    assert base is not None and phased is not None
    # A phase-correcting mode must respond to the resolved per-group phases.
    assert not np.allclose(base.asymmetry, phased.asymmetry)


def test_non_phase_mode_ignores_group_phases():
    run = _run()
    # Non-phase-correcting modes (e.g. magnitude) must ignore per-group phases,
    # matching the GUI's apply_phase_correction gating.
    base = compute_average_group_spectrum(run, GroupSpectrumConfig(display="(Power)^1/2"))
    phased = compute_average_group_spectrum(
        run,
        GroupSpectrumConfig(display="(Power)^1/2", group_phase_degrees={1: 45.0, 2: 90.0}),
    )
    assert base is not None and phased is not None
    np.testing.assert_allclose(base.asymmetry, phased.asymmetry)


def _fb_pair_run() -> Run:
    """A single F/B pair carrying a damped ~3 MHz oscillation with Poisson noise.

    Forward and backward counts share a common muon decay and carry the
    oscillation in antiphase (a real transverse-field asymmetry). The
    lifetime correction the grouped-average path applies amplifies the
    late-time Poisson noise, raising its spectral floor; the forward−backward
    asymmetry stays bounded, so it resolves the line with a cleaner floor.
    """
    rng = np.random.default_rng(42)
    n = 512
    dt = 0.016
    t = np.arange(n) * dt
    decay = np.exp(-t / 2.197)
    osc = 0.20 * np.cos(2 * np.pi * 3.0 * t) * np.exp(-t / 4.0)
    n0 = 3000.0
    counts_f = rng.poisson(n0 * decay * (1.0 + osc)).astype(float)
    counts_b = rng.poisson(n0 * decay * (1.0 - osc)).astype(float)
    return Run(
        run_number=7,
        histograms=[
            Histogram(counts=counts_f, bin_width=dt, t0_bin=0),
            Histogram(counts=counts_b, bin_width=dt, t0_bin=0),
        ],
        metadata={"field": 220.0},
        grouping={
            "groups": {1: [1], 2: [2]},
            "group_names": {1: "F", 2: "B"},
            "forward_group": 1,
            "backward_group": 2,
            "first_good_bin": 0,
            "last_good_bin": n - 1,
            "alpha": 1.0,
        },
    )


def _peak_to_floor_contrast(spectrum: MuonDataset) -> float:
    """Peak height over the median off-peak floor within the in-window band."""
    freqs = np.asarray(spectrum.time, dtype=float)
    values = np.abs(np.asarray(spectrum.asymmetry, dtype=float))
    band = (freqs > 0.2) & (freqs < 8.0)
    fb, yb = freqs[band], values[band]
    peak_idx = int(np.argmax(yb))
    off_peak = np.abs(fb - fb[peak_idx]) > 0.5
    floor = float(np.median(yb[off_peak]))
    return float(yb[peak_idx]) / floor


def test_fb_asymmetry_beats_grouped_average_contrast():
    run = _fb_pair_run()
    grouped = compute_average_group_spectrum(
        run, GroupSpectrumConfig(display="(Power)^1/2", signal_source="grouped_average")
    )
    fb = compute_average_group_spectrum(
        run, GroupSpectrumConfig(display="(Power)^1/2", signal_source="fb_asymmetry")
    )
    assert grouped is not None and fb is not None
    # Both resolve the same ~3 MHz line, but the F−B asymmetry keeps a cleaner
    # in-window floor than the lifetime-corrected grouped average.
    assert _peak_to_floor_contrast(fb) > _peak_to_floor_contrast(grouped)


def test_fb_asymmetry_metadata_and_label():
    run = _fb_pair_run()
    fb = compute_average_group_spectrum(
        run, GroupSpectrumConfig(display="(Power)^1/2", signal_source="fb_asymmetry")
    )
    grouped = compute_average_group_spectrum(
        run, GroupSpectrumConfig(display="(Power)^1/2", signal_source="grouped_average")
    )
    assert fb is not None and grouped is not None
    assert fb.metadata["fourier_signal_source"] == "fb_asymmetry"
    assert grouped.metadata["fourier_signal_source"] == "grouped_average"
    # The F−B label distinguishes the source from the grouped "… Average".
    assert fb.metadata["run_label"] == "7 F−B"
    assert grouped.metadata["run_label"].endswith("Average")
    # Labels and axes carry over unchanged from the grouped path.
    assert fb.metadata["x_label"] == grouped.metadata["x_label"]
    assert fb.metadata["y_label"] == grouped.metadata["y_label"]


def test_fb_asymmetry_ignores_group_selection_and_phase_table():
    run = _fb_pair_run()
    # selected_group_ids and the per-group phase table are inert in fb mode:
    # deselecting/rephasing groups must not change the spectrum.
    base = compute_average_group_spectrum(run, GroupSpectrumConfig(signal_source="fb_asymmetry"))
    perturbed = compute_average_group_spectrum(
        run,
        GroupSpectrumConfig(
            signal_source="fb_asymmetry",
            selected_group_ids=[1],
            group_phase_degrees={1: 33.0, 2: -12.0},
        ),
    )
    assert base is not None and perturbed is not None
    np.testing.assert_allclose(base.asymmetry, perturbed.asymmetry)


def test_signal_source_round_trip_and_missing_key_default():
    config = GroupSpectrumConfig(signal_source="fb_asymmetry")
    payload = config.to_dict()
    assert payload["signal_source"] == "fb_asymmetry"
    assert GroupSpectrumConfig.from_dict(payload).signal_source == "fb_asymmetry"
    # A pre-fb recipe (missing key) is a grouped-average recipe, not stale.
    legacy = {k: v for k, v in payload.items() if k != "signal_source"}
    assert GroupSpectrumConfig.from_dict(legacy).signal_source == "grouped_average"


def test_fb_mode_returns_none_without_fb_pair_grouped_still_computes():
    # A single detector group: the backward group (default id 2) references no
    # detectors, so the fb reduction is impossible. fb mode must return None
    # (a batch compute skips the run) while grouped mode still transforms the
    # one group.
    counts = 1000.0 * np.exp(-np.arange(64) * 0.02) + 1.0
    run = Run(
        run_number=12,
        histograms=[
            Histogram(counts=counts.copy(), bin_width=0.05, t0_bin=0),
            Histogram(counts=counts.copy(), bin_width=0.05, t0_bin=0),
        ],
        metadata={"field": 100.0},
        grouping={
            "groups": {1: [1, 2]},
            "group_names": {1: "All"},
            "first_good_bin": 0,
            "last_good_bin": 63,
        },
    )
    assert (
        compute_average_group_spectrum(run, GroupSpectrumConfig(signal_source="fb_asymmetry"))
        is None
    )
    grouped = compute_average_group_spectrum(run, GroupSpectrumConfig())
    assert grouped is not None


def test_grouped_spectrum_accepts_warned_uncorrected_file_result():
    import pytest

    run = _run()
    expected = compute_average_group_spectrum(run, GroupSpectrumConfig())
    run.grouping.update(deadtime_correction=True, deadtime_mode="file")
    with pytest.warns(UserWarning, match="File deadtime correction not applied"):
        actual = compute_average_group_spectrum(run, GroupSpectrumConfig())
    assert actual.metadata["deadtime_outcome"]["status"] == "skipped"
    np.testing.assert_array_equal(actual.time, expected.time)
    np.testing.assert_array_equal(actual.asymmetry, expected.asymmetry)


def test_fourier_digest_tracks_file_availability_and_requested_mode():
    from asymmetry.core.fourier.spectrum import fourier_grouping_digest

    run = _run()
    run.grouping.update(
        deadtime_correction=True,
        deadtime_mode="file",
        dead_time_us=[0.0, 0.0],
        deadtime_file_us=[],
        good_frames=100000.0,
    )
    skipped = fourier_grouping_digest(run)
    run.grouping["deadtime_file_us"] = [0.02, 0.02]
    applied = fourier_grouping_digest(run)
    assert applied != skipped
    run.grouping["deadtime_mode"] = "manual"
    assert fourier_grouping_digest(run) != applied


def test_fourier_reference_missing_file_table_skips_both_inputs(monkeypatch):
    import pytest

    from asymmetry.core.transform.corrections import BackgroundReference

    run = _run()
    reference = BackgroundReference(
        [Histogram(h.counts / 4, h.bin_width) for h in run.histograms],
        ReferenceScaleRequest("manual", 1.0).resolve(),
        deadtime_normaliser=100000.0,
    )
    monkeypatch.setattr("asymmetry.core.io.resolve_background_reference", lambda *a, **k: reference)
    run.grouping.update(
        deadtime_correction=True,
        deadtime_mode="file",
        dead_time_us=[0.02, 0.02],
        good_frames=100000.0,
        background_correction=True,
        background_mode="reference_run",
        background_run={"run_number": 42},
    )
    expected = build_group_signal_dataset(
        run, 1, use_deadtime=False, center_signal=False, apply_lifetime_correction=False
    )
    with pytest.warns(UserWarning, match="File deadtime correction not applied"):
        prepared, t0 = precompute_group_fourier_inputs(run)
        actual = build_group_signal_dataset(
            run,
            1,
            prepared=prepared,
            reference_t0_bin=t0,
            center_signal=False,
            apply_lifetime_correction=False,
        )
    assert actual.metadata["deadtime_outcome"]["status"] == "skipped"
    np.testing.assert_array_equal(actual.time, expected.time)
    np.testing.assert_array_equal(actual.asymmetry, expected.asymmetry)
    np.testing.assert_array_equal(actual.error, expected.error)


def test_precomputed_fourier_counts_do_not_bypass_fatal_deadtime_resolution():
    import pytest

    run = _run()
    run.grouping.update(
        deadtime_correction=True,
        deadtime_mode="file",
        dead_time_us=[0.02, 0.02],
        good_frames=100000.0,
    )
    prepared, _ = precompute_group_fourier_inputs(run)
    del run.grouping["good_frames"]
    with pytest.raises(ValueError, match="requested source, scope or correction settings"):
        build_group_signal_dataset(run, 1, prepared=prepared)


def test_reference_cache_tracks_authored_manual_coefficients(monkeypatch):
    from asymmetry.core.transform.corrections import BackgroundReference

    run = _run()
    reference = BackgroundReference(
        [Histogram(h.counts / 4, h.bin_width) for h in run.histograms],
        ReferenceScaleRequest("manual", 1.0).resolve(),
        deadtime_normaliser=100000.0,
    )
    monkeypatch.setattr("asymmetry.core.io.resolve_background_reference", lambda *a, **k: reference)
    run.grouping.update(
        deadtime_correction=True,
        deadtime_mode="manual",
        dead_time_us=[0.02, 0.02],
        good_frames=100000.0,
        background_correction=True,
        background_mode="reference_run",
        background_run={"run_number": 42},
    )
    cache = {}
    build_group_signal_dataset(run, 1, background_reference_cache=cache)
    run.grouping["dead_time_us"] = [0.04, 0.04]
    actual = build_group_signal_dataset(run, 1, background_reference_cache=cache)
    expected = build_group_signal_dataset(run, 1, background_reference_cache={})
    np.testing.assert_array_equal(actual.asymmetry, expected.asymmetry)
    np.testing.assert_array_equal(actual.error, expected.error)


def test_fb_fft_normalises_numeric_designated_group_ids():
    run = _fb_pair_run()
    config = GroupSpectrumConfig(signal_source="fb_asymmetry")
    expected = compute_average_group_spectrum(run, config)
    run.grouping.update(forward_group="01", backward_group="02")
    actual = compute_average_group_spectrum(run, config)
    assert actual is not None
    np.testing.assert_array_equal(actual.time, expected.time)
    np.testing.assert_array_equal(actual.asymmetry, expected.asymmetry)


def test_fb_spectrum_identity_changes_with_binning_contract(monkeypatch):
    import asymmetry.core.fourier.grouping_identity as module
    from asymmetry.core.data.dataset import Histogram, Run

    run = Run(histograms=[Histogram(np.ones(20), 0.1)], grouping={})
    current = module.fourier_grouping_digest(run, "fb_asymmetry")
    monkeypatch.setattr(module, "BINNING_POLICY", "ceiling_first_centre")
    assert module.fourier_grouping_digest(run, "fb_asymmetry") != current


@pytest.mark.parametrize(
    "metadata", [None, "pulse_width_us", "pulse_fwhm_us", "pulse_half_width_us"]
)
def test_compensation_requires_explicit_supported_width(metadata):
    run = _run()
    if metadata:
        run.metadata[metadata] = 0.08
    with pytest.raises(ValueError, match="half.width.*positive.*finite"):
        compute_average_group_spectrum(run, GroupSpectrumConfig(pulse_compensation=True))
    assert compute_average_group_spectrum(run, GroupSpectrumConfig()) is not None


@pytest.mark.parametrize("width", [0.0, -1.0, float("nan"), float("inf")])
def test_invalid_active_fft_width_is_typed(width):
    from asymmetry.core.maxent.pulse import PulseRequestError

    config = GroupSpectrumConfig.from_dict(
        {"pulse_compensation": True, "pulse_half_width_us": width}
    )
    with pytest.raises(PulseRequestError, match="half.width"):
        compute_average_group_spectrum(_run(), config)


def test_applied_fft_pulse_facts_and_inactive_identity():
    from dataclasses import replace

    config = GroupSpectrumConfig(
        pulse_compensation=True,
        pulse_half_width_us=0.05,
        pulse_n_pulses=2,
        pulse_separation_us=0.324,
    )
    result = compute_average_group_spectrum(_run(), config)
    response = result.metadata["fourier_pulse_response"]
    assert response["support_half_width_us"] == 0.05
    assert response["separation_us"] == 0.324
    assert response["incident_strengths"] == "equal"
    assert response["complex_sign"] == "P_cos-iP_sin"
    inactive = compute_average_group_spectrum(
        _run(),
        replace(
            config,
            pulse_compensation=False,
            pulse_half_width_us=float("nan"),
            pulse_separation_us=-1,
        ),
    )
    assert "fourier_pulse_response" not in inactive.metadata
    single = compute_average_group_spectrum(
        _run(), replace(config, pulse_n_pulses=1, pulse_separation_us=float("nan"))
    )
    assert "separation_us" not in single.metadata["fourier_pulse_response"]


@pytest.mark.parametrize("value", [None, "bad"])
@pytest.mark.parametrize("active", [False, True])
def test_fourier_restores_unresolved_width_for_compute_time_diagnosis(value, active):
    from asymmetry.core.maxent import PulseRequestError

    config = GroupSpectrumConfig.from_dict(
        {"pulse_compensation": active, "pulse_half_width_us": value}
    )
    if active:
        with pytest.raises(PulseRequestError, match="half.width"):
            compute_average_group_spectrum(_run(), config)
    else:
        result = compute_average_group_spectrum(_run(), config)
        assert "fourier_pulse_response" not in result.metadata


@pytest.mark.parametrize("value", [None, "bad"])
@pytest.mark.parametrize("pulses", [1, 2])
def test_fourier_resolves_only_consumed_separation(value, pulses):
    from asymmetry.core.maxent import PulseRequestError

    config = GroupSpectrumConfig.from_dict(
        {
            "pulse_compensation": True,
            "pulse_half_width_us": 0.05,
            "pulse_separation_us": value,
            "pulse_n_pulses": pulses,
        }
    )
    if pulses == 2:
        with pytest.raises(PulseRequestError, match="separation"):
            compute_average_group_spectrum(_run(), config)
    else:
        result = compute_average_group_spectrum(_run(), config)
        assert "separation_us" not in result.metadata["fourier_pulse_response"]


@pytest.mark.parametrize("pulses", [0.5, 1.5, 2.5, None, "bad"])
@pytest.mark.parametrize("active", [False, True])
def test_fourier_json_does_not_truncate_invalid_pulse_choice(pulses, active):
    from asymmetry.core.maxent import PulseRequestError

    config = GroupSpectrumConfig.from_dict(
        {"pulse_compensation": active, "pulse_half_width_us": 0.05, "pulse_n_pulses": pulses}
    )
    if active:
        with pytest.raises(PulseRequestError, match="Choose Ignore"):
            compute_average_group_spectrum(_run(), config)
    else:
        assert (
            "fourier_pulse_response" not in compute_average_group_spectrum(_run(), config).metadata
        )


@pytest.mark.parametrize("pulses", [0, 1, 2, "2"])
def test_fourier_json_retains_supported_integer_pulse_choices(pulses):
    config = GroupSpectrumConfig.from_dict({"pulse_n_pulses": pulses})
    assert isinstance(config.pulse_n_pulses, int)
    assert config.pulse_n_pulses == int(pulses)


def test_compensated_single_group_power_matches_magnitude_squared():
    config = GroupSpectrumConfig(
        selected_group_ids=[1], pulse_compensation=True, pulse_half_width_us=0.05
    )
    run = _run()
    magnitude = compute_average_group_spectrum(run, replace(config, display="Magnitude"))
    power = compute_average_group_spectrum(run, replace(config, display="Power"))
    assert magnitude is not None and power is not None
    np.testing.assert_allclose(power.asymmetry, magnitude.asymmetry**2, rtol=1e-12)


def _staggered_gps_run(
    *,
    forward_group: int = 3,
    backward_group: int = 4,
    good_window_policy: dict | None = None,
    bunching_factor: int = 10,
    n_bins: int = 8192,
) -> Run:
    """Synthetic four-detector GPS-like run with unequal file t0 anchors at the bin boundary."""
    from asymmetry.core.project.profiles import (
        GoodWindowPolicy,
        GroupingProfile,
        ProfileFingerprint,
        T0Policy,
        resolve_effective_grouping,
    )
    from asymmetry.core.transform.rebin import BinningSpec
    from tests._fourier_fixtures import synthetic_staggered_gps_observations

    bin_width, t0s, first_goods, count_rows = synthetic_staggered_gps_observations(n_bins=n_bins)
    last_goods = [n_bins - 1] * 4
    histograms = [
        Histogram(
            counts=counts,
            bin_width=bin_width,
            t0_bin=t0,
            good_bin_start=first_good,
            good_bin_end=last_good,
        )
        for t0, first_good, last_good, counts in zip(
            t0s, first_goods, last_goods, count_rows, strict=True
        )
    ]
    base_grouping = {
        "groups": {1: [1], 2: [2], 3: [3], 4: [4]},
        "group_names": {1: "Forw", 2: "Back", 3: "Up", 4: "Down"},
        "forward_group": 1,
        "backward_group": 2,
        "t0_bin": 130,
        "first_good_bin": 136,
        "last_good_bin": n_bins - 1,
        "detector_t0_bins": list(t0s),
        "detector_first_good_bins": list(first_goods),
        "detector_last_good_bins": list(last_goods),
        "deadtime_correction": False,
        "background_correction": False,
    }
    base_run = Run(
        run_number=9101,
        histograms=histograms,
        grouping=base_grouping,
        metadata={"field": 400.0, "instrument": "GPS", "facility": "PSI"},
    )
    profile = GroupingProfile(
        name="GPS Pair",
        fingerprint=ProfileFingerprint("psi.gps", 4),
        groups={1: [1], 2: [2], 3: [3], 4: [4]},
        group_names={1: "Forw", 2: "Back", 3: "Up", 4: "Down"},
        forward_group=forward_group,
        backward_group=backward_group,
        t0_policy=T0Policy(mode="from_file"),
        good_window_policy=GoodWindowPolicy.from_dict(good_window_policy),
        binning=BinningSpec(mode="fixed", factor=bunching_factor),
    )
    resolved = resolve_effective_grouping(profile, base_run)
    return replace(base_run, grouping=resolved)


def test_staggered_gps_grouped_average_fft_matches_across_active_pair():
    from asymmetry.core.fourier.group_preparation import prepare_group_counts
    from asymmetry.core.fourier.grouped import build_group_signal_dataset

    up_down_run = _staggered_gps_run(forward_group=3, backward_group=4)
    forw_back_run = _staggered_gps_run(forward_group=1, backward_group=2)
    assert up_down_run.grouping["t0_bin"] == 124
    assert up_down_run.grouping["first_good_bin"] == 130
    assert up_down_run.grouping["last_good_bin"] == 8191

    prepared = prepare_group_counts(up_down_run, [1, 2, 3, 4], shared_good_window=True)
    signals = [
        build_group_signal_dataset(up_down_run, gid, prepared=prepared, shared_good_window=True)
        for gid in (1, 2, 3, 4)
    ]
    grids = [signal.time for signal in signals]
    for grid in grids[1:]:
        np.testing.assert_allclose(grid, grids[0], rtol=0.0, atol=1e-15)
    assert grids[0].size == (8191 - 136 + 1) // 10
    for signal in signals:
        assert signal.metadata["grouped_good_window"]["reference_t0_bin"] == 130
        assert signal.metadata["grouped_good_window"]["reference_first_good_bin"] == 136
        assert signal.metadata["grouped_good_window"]["reference_last_good_bin"] == 8191
        assert signal.metadata["grouped_good_window"]["shared_good_window"] is True

    config = GroupSpectrumConfig(display="(Power)^1/2", signal_source="grouped_average")
    up_down_fft = compute_average_group_spectrum(up_down_run, config)
    forw_back_fft = compute_average_group_spectrum(forw_back_run, config)
    assert up_down_fft is not None and forw_back_fft is not None
    assert up_down_fft.metadata["grouped_good_window"] == {
        "first_good_bin": 136,
        "last_good_bin": 8191,
        "common_t0_bin": 130,
        "first_bin": 0,
        "reference_t0_bin": 130,
        "reference_first_good_bin": 136,
        "reference_last_good_bin": 8191,
        "shared_good_window": True,
    }
    assert (
        up_down_fft.metadata["grouped_good_window"] == forw_back_fft.metadata["grouped_good_window"]
    )
    np.testing.assert_allclose(up_down_fft.time, forw_back_fft.time, rtol=0.0, atol=1e-15)
    np.testing.assert_allclose(up_down_fft.asymmetry, forw_back_fft.asymmetry, rtol=1e-12)
    np.testing.assert_allclose(up_down_fft.error, forw_back_fft.error, rtol=1e-12)


def test_staggered_gps_grouped_average_subset_up_down_retains_full_window():
    from asymmetry.core.fourier.group_preparation import prepare_group_counts
    from asymmetry.core.fourier.grouped import build_group_signal_dataset

    run = _staggered_gps_run(forward_group=3, backward_group=4)
    prepared = prepare_group_counts(run, [3, 4], shared_good_window=True)
    for gid in (3, 4):
        layout = prepared.layouts[gid]
        assert layout.window.first == 130
        assert layout.window.last == 8191
        signal = build_group_signal_dataset(run, gid, prepared=prepared, shared_good_window=True)
        assert signal.time.size == (8191 - 130 + 1) // 10

    spectrum = compute_average_group_spectrum(
        run,
        GroupSpectrumConfig(
            display="(Power)^1/2",
            signal_source="grouped_average",
            selected_group_ids=[3, 4],
        ),
    )
    assert spectrum is not None
    assert spectrum.time.size == 806 // 2 + 1
    assert spectrum.metadata["grouped_good_window"] == {
        "first_good_bin": 130,
        "last_good_bin": 8191,
        "common_t0_bin": 124,
        "first_bin": 6,
        "reference_t0_bin": 130,
        "reference_first_good_bin": 136,
        "reference_last_good_bin": 8197,
        "shared_good_window": True,
    }


def test_staggered_gps_fb_asymmetry_fft_uses_up_down_timing_and_window():
    run = _staggered_gps_run(forward_group=3, backward_group=4)
    spectrum = compute_average_group_spectrum(
        run,
        GroupSpectrumConfig(display="(Power)^1/2", signal_source="fb_asymmetry"),
    )
    assert spectrum is not None
    assert spectrum.time.size == 806 // 2 + 1
    peak_mhz = float(spectrum.time[int(np.argmax(spectrum.asymmetry))])
    assert peak_mhz == pytest.approx(5.4, abs=0.15)


def test_staggered_gps_manual_good_window_policy_and_invalid_bounds():
    from asymmetry.core.fourier.group_preparation import prepare_group_counts

    manual_start = _staggered_gps_run(
        forward_group=3,
        backward_group=4,
        good_window_policy={"mode": "manual", "first_offset_bins": 20, "last_offset_bins": None},
    )
    prepared = prepare_group_counts(manual_start, [1, 2, 3, 4], shared_good_window=True)
    for gid in (1, 2, 3, 4):
        layout = prepared.layouts[gid]
        assert layout.window.first - layout.alignment.common_t0_bin == 20
        assert layout.window.last - layout.alignment.common_t0_bin == 8061

    # Out-of-range manual policy offset must still raise an actionable ValueError.
    invalid_policy = replace(
        manual_start,
        grouping=dict(
            manual_start.grouping,
            good_window_policy={
                "mode": "manual",
                "first_offset_bins": 20,
                "last_offset_bins": 8065,
            },
        ),
    )
    with pytest.raises(ValueError, match="outside observed support"):
        prepare_group_counts(invalid_policy, [1, 2, 3, 4], shared_good_window=True)

    # Legacy scalar grouping without good_window_policy retains strict explicit-scalar validation.
    legacy_grouping = dict(manual_start.grouping)
    legacy_grouping.pop("good_window_policy", None)
    legacy_grouping["t0_bin"] = 124
    legacy_grouping["first_good_bin"] = 130
    legacy_grouping["last_good_bin"] = 8191
    legacy_run = replace(manual_start, grouping=legacy_grouping)
    with pytest.raises(ValueError, match="outside 8192 bins"):
        prepare_group_counts(legacy_run, [1, 2, 3, 4], shared_good_window=True)


@pytest.mark.parametrize(
    ("policy", "last_good_bin", "expected_first_offset", "expected_last_offset"),
    [
        ({"mode": "from_file"}, 8000, 6, 7876),
        ({"mode": "from_file"}, 8191, 6, 8061),
        ({"mode": "manual", "first_offset_bins": 20, "last_offset_bins": None}, 8000, 20, 7876),
        ({"mode": "manual", "first_offset_bins": 20, "last_offset_bins": None}, 8191, 20, 8061),
    ],
)
def test_scalar_file_bounds_without_detector_tables_translate_to_cohort_reference(
    policy, last_good_bin, expected_first_offset, expected_last_offset
):
    from asymmetry.core.fourier.group_preparation import prepare_group_counts

    base = _staggered_gps_run(forward_group=3, backward_group=4)
    grouping = dict(base.grouping)
    for key in ("detector_t0_bins", "detector_first_good_bins", "detector_last_good_bins"):
        grouping.pop(key, None)
    grouping["t0_bin"] = 124
    grouping["first_good_bin"] = 130
    grouping["last_good_bin"] = last_good_bin
    grouping["good_window_policy"] = policy
    run = replace(base, grouping=grouping)

    prepared = prepare_group_counts(run, [1, 2, 3, 4], shared_good_window=True)
    for gid in (1, 2, 3, 4):
        layout = prepared.layouts[gid]
        assert layout.window.first - layout.alignment.common_t0_bin == expected_first_offset
        assert layout.window.last - layout.alignment.common_t0_bin == expected_last_offset


def test_maxent_retains_independent_group_good_windows_and_rejects_shared_mismatch():
    from asymmetry.core.fourier.group_preparation import prepare_group_counts
    from asymmetry.core.maxent import MaxEntConfig, build_maxent_input

    base = _staggered_gps_run(forward_group=3, backward_group=4, n_bins=512, bunching_factor=1)
    # Give Forw/Back a much shorter good window than Up/Down (ending at 300 vs 511).
    histograms = [
        replace(h, good_bin_end=300 if idx < 2 else 511) for idx, h in enumerate(base.histograms)
    ]
    grouping = dict(base.grouping, detector_last_good_bins=[300, 300, 511, 511])
    run = replace(base, histograms=histograms, grouping=grouping)

    # MaxEnt keeps shared_good_window=False so Up/Down retain their full [130, 511] support
    # while Forw/Back keep [136, 300] without truncating Up/Down or crashing on Up/Down's pair.
    maxent_input = build_maxent_input(
        run,
        MaxEntConfig(
            auto_steer=False,
            n_spectrum_points=64,
            auto_window=False,
            f_min_mhz=0.0,
            f_max_mhz=10.0,
            use_deadtime_correction=False,
        ),
    )
    lengths = {group.group_id: group.time_us.size for group in maxent_input.groups}
    assert lengths == {1: 165, 2: 165, 3: 382, 4: 382}

    # Passing a shared_good_window=True cohort preparation into MaxEnt (or passing
    # shared_good_window=False into grouped-average FFT) must fail.
    from asymmetry.core.fourier.grouped import build_group_signal_dataset

    shared_prep = prepare_group_counts(run, [1, 2, 3, 4], shared_good_window=True)
    with pytest.raises(ValueError, match="do not match"):
        build_maxent_input(
            run,
            MaxEntConfig(
                auto_steer=False,
                n_spectrum_points=64,
                auto_window=False,
                f_min_mhz=0.0,
                f_max_mhz=10.0,
                use_deadtime_correction=False,
            ),
            prepared=shared_prep,
        )
    with pytest.raises(ValueError, match="do not match"):
        build_group_signal_dataset(run, 1, prepared=shared_prep, shared_good_window=False)
    independent_prep = prepare_group_counts(run, [1, 2, 3, 4], shared_good_window=False)
    with pytest.raises(ValueError, match="do not match"):
        compute_average_group_spectrum(
            run,
            GroupSpectrumConfig(selected_group_ids=[1, 2, 3, 4]),
            prepared=independent_prep,
        )


def test_omitted_scalar_endpoints_resolve_on_staggered_subset_aligned_support():
    from asymmetry.core.fourier.group_preparation import prepare_group_counts

    base = _staggered_gps_run(forward_group=3, backward_group=4, n_bins=512, bunching_factor=1)
    # Subset [3, 4] has common_t0=130, detector t0=124 -> shifted aligned support [6, 517].
    stripped = {
        k: v
        for k, v in base.grouping.items()
        if k
        not in (
            "detector_t0_bins",
            "detector_first_good_bins",
            "detector_last_good_bins",
            "first_good_bin",
            "last_good_bin",
        )
    }

    # Manual last-only policy with no scalar first_good_bin starts at reference bin 6 (not 0).
    last_only_run = replace(
        base,
        grouping={
            **stripped,
            "t0_bin": 124,
            "last_good_bin": 500,
            "good_window_policy": {
                "mode": "manual",
                "first_offset_bins": None,
                "last_offset_bins": 300,
            },
        },
    )
    prepared_last = prepare_group_counts(last_only_run, [3, 4], shared_good_window=True)
    for gid in (3, 4):
        layout = prepared_last.layouts[gid]
        assert layout.alignment.first_bin + layout.window.first == 6
        assert layout.alignment.first_bin + layout.window.last == 430

    # Manual first-only and from_file policies with no scalar last_good_bin reach 517 (not 511).
    for policy, expected_first in (
        ({"mode": "from_file"}, 136),
        ({"mode": "manual", "first_offset_bins": 20, "last_offset_bins": None}, 150),
    ):
        first_only_run = replace(
            base,
            grouping={
                **stripped,
                "t0_bin": 124,
                "first_good_bin": 130,
                "good_window_policy": policy,
            },
        )
        prepared_first = prepare_group_counts(first_only_run, [3, 4], shared_good_window=True)
        for gid in (3, 4):
            layout = prepared_first.layouts[gid]
            assert layout.alignment.first_bin + layout.window.first == expected_first
            assert layout.alignment.first_bin + layout.window.last == 517


@pytest.mark.parametrize("bad_policy", [{"mode": "manul"}, {}, "manual", {"mode": 123}])
def test_invalid_good_window_policy_raises_before_transforming(bad_policy):
    from asymmetry.core.fourier.group_preparation import prepare_group_counts

    base = _staggered_gps_run(forward_group=3, backward_group=4, n_bins=512, bunching_factor=1)
    bad_run = replace(base, grouping=dict(base.grouping, good_window_policy=bad_policy))
    with pytest.raises(ValueError, match="good_window_policy"):
        prepare_group_counts(bad_run, [1, 2, 3, 4], shared_good_window=True)


def test_legacy_staggered_groups_without_policy_record_per_group_good_windows():
    base = _staggered_gps_run(forward_group=1, backward_group=2, n_bins=512, bunching_factor=1)
    legacy_grouping = {
        "groups": {1: [1], 3: [3]},
        "group_names": {1: "Forw", 3: "Up"},
        "forward_group": 1,
        "backward_group": 3,
        "t0_bin": 130,
        "deadtime_correction": False,
        "background_correction": False,
    }
    legacy_run = replace(base, grouping=legacy_grouping)
    spectrum = compute_average_group_spectrum(
        legacy_run,
        GroupSpectrumConfig(display="(Power)^1/2", selected_group_ids=[1, 3]),
    )
    assert spectrum is not None
    assert spectrum.metadata["grouped_good_window"]["shared_good_window"] is False
    per_group = spectrum.metadata["grouped_good_windows"]
    assert set(per_group) == {"1", "3"}
    assert (
        per_group["1"]["reference_first_good_bin"],
        per_group["1"]["reference_last_good_bin"],
    ) == (0, 511)
    assert (
        per_group["3"]["reference_first_good_bin"],
        per_group["3"]["reference_last_good_bin"],
    ) == (6, 517)


@pytest.mark.parametrize("display", ["(Power)^1/2", "Resolution (Burg)"])
def test_incompatible_frequency_grids_from_fractional_t0_crop_raise_clear_error(display):
    from asymmetry.core.utils.constants import MUON_LIFETIME_US

    bin_width = 0.01
    n_bins = 256
    t = np.arange(n_bins, dtype=float) * bin_width
    counts = 2000.0 * np.exp(-t / MUON_LIFETIME_US) * (1.0 + 0.15 * np.cos(2.0 * np.pi * 2.0 * t))
    # Distinct sub-bin t0_time_us residuals shift bin centres by 0.45 * bin_width, so a
    # crop at t_max_us = 1.003 us retains one more sample in group 2 than in group 1.
    histograms = [
        Histogram(
            counts=counts,
            bin_width=bin_width,
            t0_bin=0,
            t0_time_us=0.5 * bin_width,
            good_bin_start=0,
            good_bin_end=n_bins - 1,
        ),
        Histogram(
            counts=counts,
            bin_width=bin_width,
            t0_bin=0,
            t0_time_us=0.95 * bin_width,
            good_bin_start=0,
            good_bin_end=n_bins - 1,
        ),
    ]
    run = Run(
        run_number=9102,
        histograms=histograms,
        grouping={
            "groups": {1: [1], 2: [2]},
            "group_names": {1: "Early", 2: "Late"},
            "forward_group": 1,
            "backward_group": 2,
            "t0_bin": 0,
            "first_good_bin": 0,
            "last_good_bin": n_bins - 1,
            "detector_t0_bins": [0, 0],
            "detector_first_good_bins": [0, 0],
            "detector_last_good_bins": [n_bins - 1, n_bins - 1],
            "good_window_policy": {"mode": "from_file"},
            "deadtime_correction": False,
        },
        metadata={"field": 150.0},
    )
    with pytest.raises(ValueError, match="incompatible FFT frequency grids"):
        compute_average_group_spectrum(
            run,
            GroupSpectrumConfig(display=display, t_min_us=0.0, t_max_us=1.003),
        )

"""GUI and project round-trip tests for FFT replay after a GPS pair change."""

from __future__ import annotations

import os
import struct
from pathlib import Path

import numpy as np
import pytest

pytestmark = [pytest.mark.gui]

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
pytest.importorskip("PySide6")

from PySide6.QtWidgets import QApplication  # noqa: E402

from asymmetry.core.io import load  # noqa: E402
from asymmetry.core.project import save_project  # noqa: E402
from asymmetry.core.project.profiles import (  # noqa: E402
    GoodWindowPolicy,
    GroupingProfile,
    T0Policy,
    profile_fingerprint_for_run,
    resolve_effective_grouping,
)
from asymmetry.core.representation.base import RepresentationType  # noqa: E402
from asymmetry.core.transform.rebin import BinningSpec  # noqa: E402
from asymmetry.gui.mainwindow import MainWindow  # noqa: E402
from tests._fourier_fixtures import synthetic_staggered_gps_observations  # noqa: E402
from tests._qt_helpers import wait_for  # noqa: E402
from tests.io.test_psi_loader import _write_psi_bin  # noqa: E402


def _write_synthetic_gps_bin(path: Path, *, run_number: int = 9101, n_bins: int = 8192) -> Path:
    """Write a synthetic 4-detector GPS-like PSI binary file with unequal file t0s."""
    bin_width, t0s, first_goods, count_rows = synthetic_staggered_gps_observations(n_bins=n_bins)
    counts = np.vstack([np.rint(row).astype("<i4") for row in count_rows])
    _write_psi_bin(
        path,
        labels=[b"Forw", b"Back", b"Up  ", b"Down"],
        counts=counts,
        field=b"0.04T     ",
        title=b"Synthetic GPS pair replay",
        run_number=run_number,
        t0_values=t0s,
        first_good_values=first_goods,
    )
    # Set 1.25 ns native bin width (offset 1012 in the PSI BIN header).
    raw = bytearray(path.read_bytes())
    struct.pack_into("<f", raw, 1012, bin_width)
    path.write_bytes(bytes(raw))
    return path


def _load_and_apply_up_down(
    window: MainWindow,
    bin_path: Path,
    *,
    good_window_policy: GoodWindowPolicy | None = None,
) -> int:
    dataset = load(str(bin_path))
    run_number = int(dataset.run_number)
    window._data_browser.add_dataset(dataset)
    window._on_dataset_selected(run_number)

    profile = GroupingProfile(
        name="GPS Up/Down",
        fingerprint=profile_fingerprint_for_run(dataset.run),
        groups={1: [1], 2: [2], 3: [3], 4: [4]},
        group_names={1: "Forw", 2: "Back", 3: "Up", 4: "Down"},
        forward_group=3,
        backward_group=4,
        t0_policy=T0Policy(mode="from_file"),
        good_window_policy=good_window_policy or GoodWindowPolicy(mode="from_file"),
        binning=BinningSpec(mode="fixed", factor=10),
    )
    window._grouping_profiles = [profile]
    resolved = resolve_effective_grouping(profile, dataset.run)
    assert window._apply_grouping_settings_to_dataset(dataset, resolved)
    dataset.metadata["grouping_profile"] = profile.name
    window._on_dataset_selected(run_number)
    return run_number


def _wait_fft_idle(window: MainWindow) -> None:
    app = QApplication.instance()
    wait_for(
        lambda: not window._frequency_recompute_inflight and not window._fourier_compute_active,
        app,
        timeout_s=15.0,
    )


def _log_text(window: MainWindow) -> str:
    return window._log_panel._text.toPlainText()


@pytest.fixture
def window(qapp):
    win = MainWindow()
    yield win
    win._clear_dirty()
    win.close()


def test_gps_pair_change_entering_fft_succeeds_without_window_error(window, tmp_path) -> None:
    bin_path = _write_synthetic_gps_bin(tmp_path / "synthetic_gps_9101.bin")
    run_number = _load_and_apply_up_down(window, bin_path)

    # Entering the FFT view seeds a grouped_average recipe and computes automatically.
    window._plot_workspace.set_active_view("frequency")
    _wait_fft_idle(window)

    auto_spectra = window._cached_frequency_spectra(run_number, RepresentationType.FREQ_FFT)
    assert len(auto_spectra) == 1
    assert "outside 8192 bins" not in _log_text(window)
    assert "WARNING: could not recompute" not in _log_text(window)
    assert window._fourier_panel.is_stale() is False

    # Explicit Compute FFT with the same settings must match the automatic computation.
    window._on_compute_fourier()
    _wait_fft_idle(window)
    explicit_spectra = window._cached_frequency_spectra(run_number, RepresentationType.FREQ_FFT)
    assert len(explicit_spectra) == 1
    np.testing.assert_allclose(auto_spectra[0].time, explicit_spectra[0].time, rtol=0.0, atol=1e-15)
    np.testing.assert_allclose(
        auto_spectra[0].asymmetry, explicit_spectra[0].asymmetry, rtol=1e-12, atol=1e-12
    )
    np.testing.assert_allclose(
        auto_spectra[0].error, explicit_spectra[0].error, rtol=1e-12, atol=1e-12
    )


@pytest.mark.parametrize("signal_source", ["grouped_average", "fb_asymmetry"])
def test_gps_pair_project_round_trip_auto_replay_matches_explicit_compute(
    window, tmp_path, signal_source: str
) -> None:
    bin_path = _write_synthetic_gps_bin(tmp_path / "synthetic_gps_9101.bin")
    run_number = _load_and_apply_up_down(window, bin_path)

    state = window._fourier_panel.get_state()
    state["signal_source"] = signal_source
    window._fourier_panel.restore_state(state)
    window._plot_workspace.set_active_view("frequency")
    _wait_fft_idle(window)
    window._on_compute_fourier()
    _wait_fft_idle(window)

    saved_spectra = window._cached_frequency_spectra(run_number, RepresentationType.FREQ_FFT)
    assert len(saved_spectra) == 1
    assert saved_spectra[0].metadata["fourier_signal_source"] == signal_source

    project_path = tmp_path / f"gps_{signal_source}.asymp"
    save_project(window.collect_project_state(), project_path)

    reopened = MainWindow()
    try:
        assert reopened._open_project_file(str(project_path))
        reopened._plot_workspace.set_active_view("frequency")
        _wait_fft_idle(reopened)

        restored_dataset = reopened._data_browser.get_dataset(run_number)
        assert restored_dataset is not None
        assert restored_dataset.run is not None
        assert restored_dataset.run.grouping["t0_bin"] == 124
        assert restored_dataset.run.grouping["first_good_bin"] == 130
        assert restored_dataset.run.grouping["last_good_bin"] == 8191
        assert restored_dataset.run.grouping["good_window_policy"] == {"mode": "from_file"}

        replayed_spectra = reopened._cached_frequency_spectra(
            run_number, RepresentationType.FREQ_FFT
        )
        assert len(replayed_spectra) == 1
        if signal_source == "grouped_average":
            assert replayed_spectra[0].metadata["grouped_good_window"] == {
                "first_good_bin": 136,
                "last_good_bin": 8191,
                "common_t0_bin": 130,
                "first_bin": 0,
                "reference_t0_bin": 130,
                "reference_first_good_bin": 136,
                "reference_last_good_bin": 8191,
                "shared_good_window": True,
            }
        assert "outside 8192 bins" not in _log_text(reopened)
        assert "WARNING: could not recompute" not in _log_text(reopened)
        assert reopened._fourier_panel.is_stale() is False

        # Explicit Compute FFT after reopen must agree with automatic replay and pre-save result.
        reopened._on_compute_fourier()
        _wait_fft_idle(reopened)
        explicit_spectra = reopened._cached_frequency_spectra(
            run_number, RepresentationType.FREQ_FFT
        )
        assert len(explicit_spectra) == 1
        for expected in (saved_spectra[0], explicit_spectra[0]):
            np.testing.assert_allclose(
                replayed_spectra[0].time, expected.time, rtol=0.0, atol=1e-15
            )
            np.testing.assert_allclose(
                replayed_spectra[0].asymmetry, expected.asymmetry, rtol=1e-12, atol=1e-12
            )
            np.testing.assert_allclose(
                replayed_spectra[0].error, expected.error, rtol=1e-12, atol=1e-12
            )
    finally:
        reopened._clear_dirty()
        reopened.close()


def test_invalid_manual_good_window_reports_actionable_error_on_fft(window, tmp_path) -> None:
    bin_path = _write_synthetic_gps_bin(tmp_path / "synthetic_gps_9101.bin")
    # Valid for Up/Down alone (124 + 8065 = 8189 < 8192), but outside Forw/Back (130 + 8065 = 8195).
    run_number = _load_and_apply_up_down(
        window,
        bin_path,
        good_window_policy=GoodWindowPolicy(
            mode="manual", first_offset_bins=20, last_offset_bins=8065
        ),
    )

    window._plot_workspace.set_active_view("frequency")
    _wait_fft_idle(window)

    assert window._cached_frequency_spectra(run_number, RepresentationType.FREQ_FFT) == []
    log = _log_text(window)
    assert "outside observed support" in log

"""Grouping uses file-native bin numbers throughout its display."""

import pytest

pytestmark = pytest.mark.gui
pytest.importorskip("PySide6")

from asymmetry.core.io.nexus import NexusLoader  # noqa: E402
from asymmetry.core.io.nexus_writer import write_nexus_v1  # noqa: E402
from asymmetry.core.transform.t0 import RunT0Search  # noqa: E402
from asymmetry.gui.windows.grouping.dialog import GroupingDialog  # noqa: E402
from tests.gui.test_grouping_dialog import (  # noqa: E402
    _t0_line_dataset,
    _verdict_menu_entries,
    _wait_for_t0_detection,
    _wait_until,
)


@pytest.mark.parametrize(
    ("nexus", "file_t0", "last_good", "diagnostic"),
    [
        (True, 15, 40, "First good bin 17 is inside the muon pulse (peak at bin 19)"),
        (
            False,
            14,
            39,
            "Detected t0 is bin 10, file t0 is bin 14 — further apart than the 2-bin tolerance",
        ),
    ],
    ids=["NeXus", "PSI"],
)
def test_controls_counts_annotations_and_t0_diagnostic_agree(
    qapp, tmp_path, nexus, file_t0, last_good, diagnostic
):
    peak = 18 if nexus else 10
    dataset = _t0_line_dataset(t0_bins=(14, 14), peaks=(peak, peak), t_good_offset=2)
    run = dataset.run
    assert run is not None
    for histogram in run.histograms:
        histogram.good_bin_start = 16
        histogram.good_bin_end = histogram.n_bins - 1
        if nexus:
            histogram.counts[11:19] = [20, 85, 170, 250, 315, 380, 450, 500]
    if nexus:
        h5py = pytest.importorskip("h5py")
        path = tmp_path / "synthetic-pulse.nxs"
        write_nexus_v1(run, path)
        with h5py.File(path, "a") as handle:
            handle["run"].create_dataset("definition", data=b"pulsedTD")
        dataset = NexusLoader().load(path)
    else:
        run.grouping["bin_index_base"] = 0
    assert dataset.run is not None
    assert dataset.run.grouping["bin_index_base"] == int(nexus)

    dialog = GroupingDialog([dataset])
    try:
        pane = dialog._preview_pane
        dialog._preview_view_buttons["counts"].click()
        _wait_for_t0_detection(dialog)
        pane.flush()
        _wait_until(lambda: not pane._in_flight)
        assert pane._last_result is not None, pane._incomplete_banner.text()
        assert pane.corrections_complete, pane._incomplete_banner.text()

        assert dialog._t0_spin.value() == file_t0
        assert dialog._last_good_spin.value() == last_good
        assert dialog._t_good_offset_spin.value() == 2
        assert dialog._t0_detected_label.text().startswith(f"File bin {file_t0} · Detected bin ")
        expected_method = "pulse-edge midpoint" if nexus else "prompt peak"
        assert f"Method: {expected_method} · spread 0 bins" in dialog._t0_detected_label.toolTip()
        payload = dialog._current_grouping_payload()
        assert (payload["t0_bin"], payload["first_good_bin"], payload["last_good_bin"]) == (
            14,
            16,
            39,
        )
        labels = {artist.get_text() for artist in pane._axes.texts}
        assert f"t0 · bin {file_t0} (from file)" in labels, _verdict_menu_entries(dialog)
        assert f"last good bin {last_good}" in labels
        assert "good window: t_good offset 2 bins" in labels
        assert diagnostic in _verdict_menu_entries(dialog)
    finally:
        dialog.close()


@pytest.mark.parametrize(
    ("peaks", "expected_summary", "expected_detected_bin", "expected_delta", "expected_auto_t0"),
    [
        (
            (10, 10, 11),
            "File bin 11 · Detected bin 12 · Median Δ +0",
            12,
            0,
            11,
        ),
        (
            (9, 9, 10),
            "File bin 11 · Detected bin 11 · Median Δ -1",
            11,
            -1,
            10,
        ),
    ],
    ids=["adjacent_anchors_zero_median", "equal_anchors_nonzero_median"],
)
def test_t0_summary_distinguishes_common_anchors_from_median_shift(
    qapp, peaks, expected_summary, expected_detected_bin, expected_delta, expected_auto_t0
):
    """Common alignment anchors (max) and detector-median shift can differ."""
    dataset = _t0_line_dataset(t0_bins=(10, 10, 10), peaks=peaks, bin_index_base=1)
    dialog = GroupingDialog([dataset])
    try:
        _wait_for_t0_detection(dialog)

        assert dialog._bin_index_base() == 1
        assert dialog._t0_detected_label.text() == expected_summary
        assert dialog._t0_detected_label.toolTip() == "\n".join(
            [
                expected_summary,
                "Method: prompt peak · spread 1 bin",
                "File and Detected are common alignment anchors "
                "(maximum across selected detectors).",
                "Median Δ is the median shift across detectors, "
                "rounded to the nearest whole bin (detected − file).",
            ]
        )

        # File timing, verdict, and bin numbering stay unchanged.
        assert dialog._t0_spin.value() == 11
        assert dialog._current_grouping_payload()["t0_bin"] == 10
        verdict = dialog._current_t0_verdict()
        assert verdict.level == "ok"
        assert verdict.delta_bins == expected_delta
        assert verdict.messages == ()

        # Switching to Auto-detect keeps the summary and applies per-detector anchors.
        dialog._set_t0_mode_combo("auto_detect")
        dialog._on_t0_mode_changed()
        assert dialog._t0_detected_label.text() == expected_summary
        assert dialog._t0_spin.value() == expected_detected_bin
        auto_payload = dialog._current_grouping_payload()
        assert auto_payload["t0_bin"] == expected_auto_t0
        assert auto_payload["t0_policy"]["mode"] == "auto_detect"
        assert dialog._good_window_grouping()["effective_detector_t0_bins"] == list(peaks)

        _wait_until(lambda: dialog._preview_pane.corrections_complete)
        dialog._on_apply()
        assert dialog.result() == GroupingDialog.DialogCode.Accepted
        assert dialog.t0_apply_warnings == []
    finally:
        dialog._clear_dirty()
        dialog.close()


def test_t0_summary_states_for_missing_pending_and_unavailable(qapp):
    """Compact summary and tooltip remain consistent across non-detected states."""
    dataset = _t0_line_dataset(t0_bins=(10, 10), peaks=(10, 10), bin_index_base=1)
    dialog = GroupingDialog([dataset])
    try:
        dialog._t0_detect_timer.stop()
        dialog._t0_search_cache.clear()
        dialog._refresh_t0_line()
        assert dialog._t0_detected_label.text() == "File bin 11 · Detected …"
        assert dialog._t0_detected_label.toolTip() == "\n".join(
            [
                "File bin 11 · Detected …",
                "File and Detected are common alignment anchors "
                "(maximum across selected detectors).",
            ]
        )

        dialog._t0_search_cache[dialog._t0_cache_key()] = RunT0Search(
            [], 0, 0, "unknown", False, "No source strategy"
        )
        dialog._refresh_t0_line()
        assert dialog._t0_detected_label.text() == "File bin 11 · Detected unavailable"
        assert dialog._t0_detected_label.toolTip() == "\n".join(
            [
                "File bin 11 · Detected unavailable",
                "File and Detected are common alignment anchors "
                "(maximum across selected detectors).",
            ]
        )
    finally:
        dialog.close()

    for source in ("missing", "detected"):
        no_file = _t0_line_dataset(
            t0_bins=(0, 0), peaks=(10, 12), bin_index_base=1, t0_source=source
        )
        dialog = GroupingDialog([no_file])
        try:
            _wait_for_t0_detection(dialog)
            assert dialog._t0_detected_label.text() == "File none · Detected bin 13"
            assert dialog._t0_detected_label.toolTip() == "\n".join(
                [
                    "File none · Detected bin 13",
                    "Method: prompt peak",
                    "File and Detected are common alignment anchors "
                    "(maximum across selected detectors).",
                ]
            )
            assert "spread" not in dialog._t0_detected_label.toolTip()
            assert "Median Δ" not in dialog._t0_detected_label.toolTip()
        finally:
            dialog.close()

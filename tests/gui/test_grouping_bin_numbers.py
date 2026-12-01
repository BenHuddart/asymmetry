"""Grouping uses file-native bin numbers throughout its display."""

import pytest

pytestmark = pytest.mark.gui
pytest.importorskip("PySide6")

from asymmetry.core.io.nexus import NexusLoader  # noqa: E402
from asymmetry.core.io.nexus_writer import write_nexus_v1  # noqa: E402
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
        assert dialog._t0_detected_label.text().startswith(f"File: bin {file_t0} · ")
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

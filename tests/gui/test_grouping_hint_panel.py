"""The recorded-geometry grouping advisory surfaced on the plot / Fourier panels.

When a run records transverse geometry while still on a non-transverse grouping
preset, both plot panels show a dismissable advisory bar naming the applicable
transverse preset and linking to the Grouping dialog. File-backed runs attribute
the recommendation to ``File tag: <tag>``; derived (synthetic or combined) and
user-answered geometries attribute it to ``Field geometry: <tag>``.
"""

from __future__ import annotations

import numpy as np
import pytest

pytestmark = [pytest.mark.gui]

pytest.importorskip("PySide6")
from PySide6.QtWidgets import QApplication  # type: ignore

from asymmetry.core.data.combine import combine_runs, reduce_combined_run
from asymmetry.core.data.dataset import Histogram, MuonDataset, Run
from asymmetry.core.fitting.models import MODELS
from asymmetry.core.simulate import BUILTIN_TEMPLATES, simulate_run
from asymmetry.core.workflow.reduction import ReductionSettings, reduce_run
from asymmetry.gui.mainwindow import MainWindow


@pytest.fixture
def mainwindow(qapp: QApplication) -> MainWindow:
    return MainWindow()


def _run_dataset(
    run_number: int = 91491,
    *,
    instrument: str = "HIFI",
    facility: str | None = None,
    n_histograms: int = 64,
    groups: dict[int, list[int]] | None = None,
    field: float = 160.0,
    field_direction: str = "Transverse",
    field_state: str | None = "TF",
    field_direction_source: str | None = None,
    grouping_preset: str | None = None,
    source_file: str | None = None,
    extra_metadata: dict | None = None,
) -> MuonDataset:
    """Build a reduced-shape dataset for HiFi, MuSR, or PSI GPS runs."""
    fwd_counts = np.array([100.0, 95.0, 90.0, 85.0], dtype=float)
    bwd_counts = np.array([80.0, 76.0, 72.0, 68.0], dtype=float)
    resolved_groups = (
        groups
        if groups is not None
        else {
            1: list(range(1, n_histograms // 2 + 1)),
            2: list(range(n_histograms // 2 + 1, n_histograms + 1)),
        }
    )
    grouping: dict = {
        "groups": resolved_groups,
        "forward_group": 1,
        "backward_group": 2,
        "alpha": 1.0,
        "first_good_bin": 0,
        "last_good_bin": 3,
        "bunching_factor": 1,
        "deadtime_correction": False,
    }
    if grouping_preset is not None:
        grouping["grouping_preset"] = grouping_preset
    resolved_source = f"{instrument}{run_number:08d}.nxs" if source_file is None else source_file
    metadata: dict = {
        "run_number": run_number,
        "instrument": instrument,
        "field": field,
        "field_direction": field_direction,
    }
    if facility is not None:
        metadata["facility"] = facility
    if field_state is not None:
        metadata["field_state"] = field_state
    if field_direction_source is not None:
        metadata["field_direction_source"] = field_direction_source
    if resolved_source:
        metadata["source_file"] = resolved_source
    if extra_metadata:
        metadata.update(extra_metadata)
    half = n_histograms // 2
    histograms = [Histogram(counts=fwd_counts.copy(), bin_width=0.01) for _ in range(half)] + [
        Histogram(counts=bwd_counts.copy(), bin_width=0.01) for _ in range(n_histograms - half)
    ]
    run = Run(
        run_number=run_number,
        histograms=histograms,
        metadata=dict(metadata),
        grouping=grouping,
        source_file=resolved_source,
    )
    t = np.array([0.0, 0.01, 0.02, 0.03])
    return MuonDataset(
        time=t,
        asymmetry=np.zeros_like(t),
        error=np.full_like(t, 0.01),
        metadata=dict(metadata),
        run=run,
    )


def _time_bar(window: MainWindow):
    return window._plot_panel._grouping_hint_bar


def _freq_bar(window: MainWindow):
    return window._frequency_plot_panel._grouping_hint_bar


def test_transverse_run_shows_hint_on_both_panels(mainwindow: MainWindow) -> None:
    dataset = _run_dataset()
    mainwindow._data_browser.add_dataset(dataset)
    mainwindow._on_dataset_selected(91491)

    assert _time_bar(mainwindow).isVisibleTo(mainwindow._plot_panel)
    assert _freq_bar(mainwindow).isVisibleTo(mainwindow._frequency_plot_panel)
    expected = (
        "File tag: TF · If transverse, consider Transverse (Vector). "
        '<a href="#grouping">Open Grouping…</a>'
    )
    assert mainwindow._plot_panel._grouping_hint_label.text() == expected
    assert mainwindow._frequency_plot_panel._grouping_hint_label.text() == expected
    assert dataset.metadata["field_state"] == "TF"
    assert dataset.metadata["field_direction"] == "Transverse"


def test_tf_tagged_zero_field_run_uses_conditional_file_tag_wording(
    mainwindow: MainWindow, monkeypatch
) -> None:
    opened: list[bool] = []
    monkeypatch.setattr(mainwindow, "_on_grouping_current", lambda: opened.append(True))

    dataset = _run_dataset(
        run_number=38224,
        instrument="MUSR",
        field=0.0,
        field_state="TF",
        field_direction="Transverse",
    )
    mainwindow._data_browser.add_dataset(dataset)
    mainwindow._on_dataset_selected(38224)

    assert _time_bar(mainwindow).isVisibleTo(mainwindow._plot_panel)
    text = mainwindow._plot_panel._grouping_hint_label.text()
    assert text == (
        "File tag: TF · If transverse, consider Transverse (Vector). "
        '<a href="#grouping">Open Grouping…</a>'
    )
    assert "Transverse-field run" not in text
    assert "washes out" not in text

    # Source metadata stays intact and the Open Grouping… shortcut remains wired.
    assert dataset.metadata["field"] == 0.0
    assert dataset.metadata["field_state"] == "TF"
    assert dataset.metadata["field_direction"] == "Transverse"
    assert dataset.run.metadata["field_state"] == "TF"
    assert dataset.run.metadata["field_direction"] == "Transverse"

    mainwindow._plot_panel._grouping_hint_label.linkActivated.emit("#grouping")
    assert opened == [True]


def test_alternate_transverse_preset_names_gps_preset_and_recorded_tag(
    mainwindow: MainWindow,
) -> None:
    gps_text_tag = _run_dataset(
        run_number=2401,
        instrument="GPS",
        facility="PSI",
        n_histograms=6,
        groups={1: [1], 2: [2]},
        field=100.0,
        field_state=None,
        grouping_preset="Longitudinal",
        source_file="deltat_tdc_gps_2401.bin",
    )
    gps_tf_tag = _run_dataset(
        run_number=2402,
        instrument="GPS",
        facility="PSI",
        n_histograms=6,
        groups={1: [1], 2: [2]},
        field=100.0,
        field_state="TF",
        grouping_preset="Longitudinal",
        source_file="deltat_tdc_gps_2402.bin",
    )
    mainwindow._data_browser.add_dataset(gps_text_tag)
    mainwindow._data_browser.add_dataset(gps_tf_tag)

    mainwindow._on_dataset_selected(2401)
    assert mainwindow._plot_panel._grouping_hint_label.text() == (
        "File tag: Transverse · If transverse, consider Spin-rotated (B+U/F+D). "
        '<a href="#grouping">Open Grouping…</a>'
    )

    mainwindow._on_dataset_selected(2402)
    assert mainwindow._plot_panel._grouping_hint_label.text() == (
        "File tag: TF · If transverse, consider Spin-rotated (B+U/F+D). "
        '<a href="#grouping">Open Grouping…</a>'
    )


def test_user_selected_transverse_geometry_is_not_labelled_file_tag(
    mainwindow: MainWindow,
) -> None:
    dataset = _run_dataset(
        run_number=91495,
        field_state=None,
        field_direction="Transverse",
        field_direction_source="user",
    )
    mainwindow._data_browser.add_dataset(dataset)
    mainwindow._on_dataset_selected(91495)

    assert mainwindow._plot_panel._grouping_hint_label.text() == (
        "Field geometry: Transverse · If transverse, consider Transverse (Vector). "
        '<a href="#grouping">Open Grouping…</a>'
    )


def test_synthetic_run_uses_field_geometry_not_file_tag(mainwindow: MainWindow) -> None:
    template = BUILTIN_TEMPLATES["ideal_pulsed_fb"].build()
    template.metadata.update(
        instrument="HIFI",
        field=160.0,
        field_state="TF",
        field_direction="Transverse",
    )
    synthetic_run = simulate_run(
        template,
        MODELS["StaticGKT_ZF"].function,
        {"A0": 20.0, "Delta": 0.25, "baseline": 0.0},
        total_events=5.0e5,
        seed=966,
        run_number=9901,
    )
    dataset = reduce_run(synthetic_run, ReductionSettings())
    mainwindow._data_browser.add_dataset(dataset)
    mainwindow._on_dataset_selected(9901)

    assert mainwindow._plot_panel._grouping_hint_label.text() == (
        "Field geometry: TF · If transverse, consider Transverse (Vector). "
        '<a href="#grouping">Open Grouping…</a>'
    )


def test_combined_run_uses_field_geometry_not_file_tag(mainwindow: MainWindow) -> None:
    ds_a = _run_dataset(run_number=91491, field_state="TF", field_direction="Transverse")
    ds_b = _run_dataset(run_number=91492, field_state="TF", field_direction="Transverse")
    combined_run = combine_runs([ds_a.run, ds_b.run], run_number=-1)
    combined_dataset = reduce_combined_run(combined_run)
    mainwindow._data_browser.add_dataset(combined_dataset)
    mainwindow._on_dataset_selected(-1)

    assert mainwindow._plot_panel._grouping_hint_label.text() == (
        "Field geometry: TF · If transverse, consider Transverse (Vector). "
        '<a href="#grouping">Open Grouping…</a>'
    )


def test_longitudinal_run_shows_no_hint(mainwindow: MainWindow) -> None:
    mainwindow._data_browser.add_dataset(
        _run_dataset(run_number=91000, field_direction="Longitudinal", field_state="LF")
    )
    mainwindow._on_dataset_selected(91000)

    assert not _time_bar(mainwindow).isVisibleTo(mainwindow._plot_panel)
    assert not _freq_bar(mainwindow).isVisibleTo(mainwindow._frequency_plot_panel)


def test_run_already_on_recommended_preset_shows_no_hint(mainwindow: MainWindow) -> None:
    mainwindow._data_browser.add_dataset(
        _run_dataset(run_number=91492, grouping_preset="Transverse (Vector)")
    )
    mainwindow._on_dataset_selected(91492)

    assert not _time_bar(mainwindow).isVisibleTo(mainwindow._plot_panel)


def test_dismiss_hides_hint_for_that_run_across_reselection(mainwindow: MainWindow) -> None:
    mainwindow._data_browser.add_dataset(_run_dataset(run_number=91491))
    mainwindow._data_browser.add_dataset(_run_dataset(run_number=91493))
    mainwindow._on_dataset_selected(91491)
    assert _time_bar(mainwindow).isVisibleTo(mainwindow._plot_panel)

    # Dismiss by clicking the real ✕ button (exercises its clicked wiring).
    mainwindow._plot_panel._grouping_hint_dismiss_btn.click()
    assert not _time_bar(mainwindow).isVisibleTo(mainwindow._plot_panel)
    assert not _freq_bar(mainwindow).isVisibleTo(mainwindow._frequency_plot_panel)

    # A different transverse run still nudges…
    mainwindow._on_dataset_selected(91493)
    assert _time_bar(mainwindow).isVisibleTo(mainwindow._plot_panel)

    # …but the dismissed run stays quiet when reselected.
    mainwindow._on_dataset_selected(91491)
    assert not _time_bar(mainwindow).isVisibleTo(mainwindow._plot_panel)


def test_hint_link_opens_grouping_dialog(mainwindow: MainWindow, monkeypatch) -> None:
    opened: list[bool] = []
    monkeypatch.setattr(mainwindow, "_on_grouping_current", lambda: opened.append(True))

    mainwindow._data_browser.add_dataset(_run_dataset(run_number=91491))
    mainwindow._on_dataset_selected(91491)
    # Activating the label's link (its real linkActivated wiring) must reach the
    # grouping dialog opener.
    mainwindow._plot_panel._grouping_hint_label.linkActivated.emit("#grouping")

    assert opened == [True]


def test_regrouping_onto_recommended_preset_clears_hint(mainwindow: MainWindow) -> None:
    dataset = _run_dataset(run_number=91491)
    mainwindow._data_browser.add_dataset(dataset)
    mainwindow._on_dataset_selected(91491)
    assert _time_bar(mainwindow).isVisibleTo(mainwindow._plot_panel)

    # Applying the recommended preset records it on the run's grouping; the next
    # render must drop the nudge.
    dataset.run.grouping["grouping_preset"] = "Transverse (Vector)"
    mainwindow._render_current_selection_plot()

    assert not _time_bar(mainwindow).isVisibleTo(mainwindow._plot_panel)


def test_multi_run_overlay_suppresses_hint(mainwindow: MainWindow) -> None:
    mainwindow._data_browser.add_dataset(_run_dataset(run_number=91491))
    mainwindow._data_browser.add_dataset(_run_dataset(run_number=91493))
    # Single run first: the hint shows and _current_dataset is 91491.
    mainwindow._on_dataset_selected(91491)
    assert _time_bar(mainwindow).isVisibleTo(mainwindow._plot_panel)

    # Extend to a two-run overlay and re-render. _current_dataset stays 91491
    # (the overlay branch never reassigns it), so the hint must be suppressed by
    # the run-count gate rather than attributed to a run that isn't singled out.
    mainwindow._data_browser.select_runs([91491, 91493])
    mainwindow._render_current_selection_plot()
    assert not _time_bar(mainwindow).isVisibleTo(mainwindow._plot_panel)


def test_panel_clear_hides_hint(mainwindow: MainWindow) -> None:
    mainwindow._data_browser.add_dataset(_run_dataset(run_number=91491))
    mainwindow._on_dataset_selected(91491)
    assert _time_bar(mainwindow).isVisibleTo(mainwindow._plot_panel)

    mainwindow._plot_panel.clear()
    assert not _time_bar(mainwindow).isVisibleTo(mainwindow._plot_panel)


def test_dismissal_does_not_leak_across_projects(mainwindow: MainWindow) -> None:
    # Run numbers are per-experiment counters, so a dismissal must not silently
    # pre-suppress the nudge on a same-numbered run in the next project.
    mainwindow._data_browser.add_dataset(_run_dataset(run_number=3366))
    mainwindow._on_dataset_selected(3366)
    mainwindow._plot_panel._grouping_hint_dismiss_btn.click()
    assert (3366, "Transverse (Vector)") in mainwindow._dismissed_grouping_hints

    mainwindow._clear_all_state()
    assert mainwindow._dismissed_grouping_hints == set()
    assert mainwindow._active_grouping_hint_key is None

    mainwindow._data_browser.add_dataset(_run_dataset(run_number=3366))
    mainwindow._on_dataset_selected(3366)
    assert _time_bar(mainwindow).isVisibleTo(mainwindow._plot_panel)

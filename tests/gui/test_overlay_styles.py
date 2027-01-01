"""Overlaid periods and runs keep one colour and marker rule on screen and in exports."""

from __future__ import annotations

import numpy as np
import pytest

from asymmetry.core.data.dataset import MuonDataset
from asymmetry.core.io.period_entries import period_entry
from asymmetry.gui.panels.plot_panel import PlotPanel
from asymmetry.gui.styles import tokens
from asymmetry.gui.utils.overlay_styles import TraceStyle, name_period, overlay_styles
from tests.two_period_runs import two_period_run

RED, GREEN = 1, 2


def _showing(run_number: int, mode: str) -> MuonDataset:
    dataset = two_period_run(run_number)
    dataset.run.grouping["period_mode"] = mode
    return dataset


def _both(run_number: int) -> list[MuonDataset]:
    parent = two_period_run(run_number)
    return [period_entry(parent, RED), period_entry(parent, GREEN)]


def _plain(run_number: int) -> MuonDataset:
    time = np.linspace(0.0, 1.0, 5)
    return MuonDataset(time, time, np.full(5, 0.1), {"run_number": run_number})


def test_both_periods_of_one_run_wear_their_period_colours():
    assert overlay_styles(_both(42)) == [
        TraceStyle(tokens.PERIOD_RED, "o"),
        TraceStyle(tokens.PERIOD_GREEN, "o", True, "--"),
    ]


@pytest.mark.parametrize("count", [2, 8, 9, 30])
@pytest.mark.parametrize("period", [RED, GREEN])
def test_one_period_across_runs_gives_each_run_its_own_colour(count, period):
    rows = [period_entry(two_period_run(100 + i), period) for i in range(count)]
    styles = overlay_styles(rows)
    colors = {style.color for style in styles}
    assert len(colors) == count
    assert not colors & {tokens.PERIOD_RED, tokens.PERIOD_GREEN}
    assert not any(style.open for style in styles)


def test_both_periods_across_runs_share_the_run_colour_and_differ_by_marker():
    styles = overlay_styles([*_both(42), *_both(43)])
    assert [style.color for style in styles] == [
        *[tokens.TRACE_RUNS[0]] * 2,
        *[tokens.TRACE_RUNS[1]] * 2,
    ]
    assert [style.open for style in styles] == [False, True, False, True]


def test_a_difference_is_marked_apart_from_the_periods_it_came_from():
    styles = overlay_styles([_showing(42, "green_minus_red"), *_both(42), _plain(43)])
    assert [style.marker for style in styles] == ["x", "o", "o", "o"]
    assert len({style.color for style in styles[:3]}) == 1


def test_runs_in_one_rg_mode_and_ordinary_runs_follow_the_same_colours():
    for rows in (
        [_plain(1), _plain(2)],
        [_showing(1, "green_minus_red"), _showing(2, "green_minus_red")],
    ):
        assert overlay_styles(rows) == [TraceStyle(color) for color in tokens.TRACE_RUNS[:2]]


def test_traces_that_repeat_a_run_number_keep_their_own_colours():
    styles = overlay_styles([_plain(42), _plain(42), _plain(42)])
    assert [style.color for style in styles] == list(tokens.TRACE_RUNS[:3])


def test_a_period_mode_no_reduction_accepts_displays_no_period():
    assert overlay_styles([_showing(42, "blue"), _plain(43)]) == [
        TraceStyle(color) for color in tokens.TRACE_RUNS[:2]
    ]


def test_a_period_row_names_its_period_once():
    red = _both(42)[0].run
    assert name_period("5.00 K", red) == "5.00 K Red"
    assert name_period("77/Red", red) == "77/Red"
    assert name_period("5.00 K", two_period_run(42).run) == "5.00 K"


@pytest.fixture
def panel(qapp):
    panel = PlotPanel(domain="time")
    yield panel
    panel.close()
    panel.deleteLater()


@pytest.mark.gui
def test_the_overlay_draws_and_exports_the_same_styles(panel, tmp_path):
    glp = pytest.importorskip("gleplot")
    rows = [*_both(42), *_both(43)]
    panel.plot_datasets(rows)
    legend = panel._ax.get_legend()
    labels = [text.get_text() for text in legend.get_texts()]
    assert labels == ["42/1 Red", "42/2 Green", "43/1 Red", "43/2 Green"]
    traces = {line.get_label(): line for line in panel._ax.lines}
    for label, style in zip(labels, overlay_styles(rows), strict=True):
        line = traces[label]
        assert line.get_color() == style.color
        assert line.get_markerfacecolor() == (tokens.SURFACE if style.open else style.color)

    payloads = panel.exports.dataset_payloads()
    assert [payload["style"] for payload in payloads] == overlay_styles(rows)
    figure = glp.figure()
    axes = figure.add_subplot(1, 1, 1)
    panel.exports.gle_snapshot(payloads)._plot_export_payloads_on_axis(
        axes,
        payloads,
        axis_key=None,
        written_files=[],
        dat_writes=[],
        gle_path=tmp_path / "overlay.gle",
        colors=["black"],
        show_legend=True,
    )
    script = tmp_path / "overlay.gle"
    figure.savefig(str(script))
    text = script.read_text().lower()
    assert text.count("marker fcircle") == 2
    assert text.count("marker wcircle") == 2


@pytest.mark.gui
def test_spectra_of_one_run_colour_are_told_apart_by_their_line(qapp):
    panel = PlotPanel(domain="frequency")
    try:
        rows = [*_both(42), *_both(43)]
        for row in rows:
            row.metadata["x_label"] = "Frequency (MHz)"
        panel.plot_datasets(rows)
        lines = {line.get_label(): line.get_linestyle() for line in panel._ax.lines}
        assert (lines["42/1 Red"], lines["42/2 Green"]) == ("-", "--")
    finally:
        panel.close()
        panel.deleteLater()


@pytest.mark.gui
def test_a_run_keeps_one_colour_on_every_projection(panel):
    def projection(run_number, axis):
        dataset = _plain(run_number)
        dataset.metadata["vector_axis"] = axis
        return dataset

    axes = ("P_x", "P_y")
    panel.plot_vector_subplots({axis: [projection(run, axis) for run in (1, 2)] for axis in axes})
    for axis in axes:
        members = panel._vector_subplot_datasets[axis]
        colors = [style.color for style in panel._trace_styles(members)]
        assert colors == list(tokens.TRACE_RUNS[:2])

"""The main plot's figure folder: what it draws, and the steps from menu to preview."""

import sys
from pathlib import Path

import numpy as np
import pytest
from PySide6.QtCore import QFile
from PySide6.QtWidgets import QFileDialog, QMessageBox

from asymmetry.core.data.dataset import MuonDataset
from asymmetry.core.io.period_entries import period_entry
from asymmetry.figure_export import script_text
from asymmetry.gui.panels.plot_panel import PlotPanel
from asymmetry.gui.styles import tokens
from asymmetry.gui.windows.export_preview import ExportPreview
from tests._qt_helpers import wait_for
from tests.figure_scripts import run_figure_script
from tests.two_period_runs import two_period_run

pytestmark = [pytest.mark.gui]

HOSTILE = 'x"); raise SystemExit  # $y$'


def dataset(run, **metadata):
    time = np.linspace(0, 10, 101)
    values = 20 * np.exp(-0.1 * run * time) * np.cos(run * time)
    values[3] = np.nan
    return MuonDataset(time, values, 0.2 + 0.01 * time, {"run_number": run} | metadata)


def add_fit(panel, run, label="Model"):
    time = np.linspace(1, 8, 50)
    panel._fit_curves[run] = (time, 20 * np.cos(run * time), label)
    return time, 20 * np.cos(run * time)


@pytest.fixture
def panel(qapp, monkeypatch):
    monkeypatch.setattr(
        PlotPanel,
        "_low_count_mask_for_dataset",
        lambda _self, data, source_dataset=None: np.asarray(data.time) > 7,
    )
    panel = PlotPanel()
    yield panel
    panel.close()
    panel.deleteLater()


def export(panel, folder):
    figure = panel.exports.plot_figure(panel.exports.view_payloads())
    script = script_text(figure.build(folder, cancelled=lambda: False), ".pdf")
    return script, run_figure_script(script, folder)


def assert_axes_match(panel, axes):
    shown = list(panel._subplot_axes_by_polarization.values()) or [panel._ax]
    for ax, screen in zip(axes, shown, strict=True):
        for name in ("xlim", "ylim"):
            limits = getattr(screen, f"get_{name}")()
            np.testing.assert_allclose(
                getattr(ax, f"get_{name}")(), limits, atol=1e-4 * abs(limits[1] - limits[0])
            )
        assert ax.get_yscale() == screen.get_yscale()
        assert (ax.get_xlabel(), ax.get_ylabel()) == (screen.get_xlabel(), screen.get_ylabel())


def observations(ax):
    """Return the time and value of every drawn bin, by colour."""
    drawn = {}
    for container in ax.containers:
        points = container[0].get_xydata()
        drawn[container[0].get_color()] = points[np.isfinite(points[:, 1])]
    return drawn


def solid_lines(ax):
    return [line for line in ax.lines if line.get_linestyle() == "-" and len(line.get_xdata()) > 2]


def test_single_run_draws_its_bins_fit_and_annotation(panel, tmp_path):
    data = dataset(1)
    time, curve = add_fit(panel, 1)
    panel._annotations.append({"x": 2.0, "y": 5.0, "text": "$T_c$"})
    panel.plot_dataset(data)
    _, figure = export(panel, tmp_path)
    assert_axes_match(panel, figure.axes)
    (ax,) = figure.axes
    raw = np.c_[data.time, data.asymmetry]
    good = np.isfinite(data.asymmetry)
    drawn = observations(ax)
    np.testing.assert_allclose(drawn["black"], raw[good & (data.time <= 7)], atol=1e-8)
    np.testing.assert_allclose(drawn["gray"], raw[good & (data.time > 7)], atol=1e-8)
    (fit,) = solid_lines(ax)
    np.testing.assert_allclose(fit.get_xydata(), np.c_[time, curve], atol=1e-8)
    assert [(text.get_text(), text.xy) for text in ax.texts] == [("$T_c$", (2, 5))]
    assert ax.get_legend() is None


def test_waterfall_keeps_raw_values_and_draws_each_shifted_zero(panel, tmp_path):
    runs = [dataset(1), dataset(2)]
    fits = [add_fit(panel, run) for run in (1, 2)]
    panel.set_overlay_enabled(True)
    panel.set_waterfall_enabled(True)
    panel.set_waterfall_offset(30.0)
    panel.plot_datasets(runs)
    script, figure = export(panel, tmp_path)
    assert_axes_match(panel, figure.axes)
    (ax,) = figure.axes
    offsets = [panel._waterfall_drawn_offsets[id(run)] for run in runs]
    assert len(set(offsets)) == 2
    for line, (time, curve), offset in zip(solid_lines(ax), fits, offsets, strict=True):
        np.testing.assert_allclose(line.get_xydata(), np.c_[time, curve + offset], atol=1e-8)
    zeros = [line.get_ydata()[0] for line in ax.lines if line.get_color() == tokens.PLOT_ZERO_LINE]
    assert zeros == sorted({0.0, *offsets})
    for run in runs:
        written = np.loadtxt(tmp_path / f"run_{run.run_number}_main.dat", comments="!")
        np.testing.assert_allclose(written[:, 1], run.asymmetry, atol=1e-8)
    assert [text.get_text() for text in ax.get_legend().get_texts()] == ["1", "2"]


def test_connected_bins_match_the_screen(panel, tmp_path):
    panel.set_connect_points_enabled(True)
    panel.plot_dataset(dataset(1))
    panel._canvas.draw()
    _, figure = export(panel, tmp_path)
    joined = [line for line in figure.axes[0].lines if line.get_linestyle() == "--"]
    screen = [trace.connector.get_xydata() for trace in panel._time_view.traces]
    screen = [
        part[np.isfinite(part[:, 0])]
        for path in screen
        for part in np.split(path, np.flatnonzero(np.isnan(path[:, 0])))
    ]
    drawn = [line.get_xydata() for line in joined]
    assert len(drawn) == 3  # before and after the missing bin, and the low-count bins
    for expected in screen:
        assert any(len(d) == len(expected) and np.allclose(d, expected, atol=1e-8) for d in drawn)


@pytest.mark.parametrize("log", [False, True])
def test_detector_groups_keep_titles_and_log_scale(panel, tmp_path, log):
    groups = [dataset(run, run_label=name) for run, name in ((1, "Forward"), (2, "Backward $1"))]
    for group in groups:
        group.asymmetry[:] = 100 * np.exp(-group.time)
        group.metadata.update(
            grouped_time_domain=True,
            source_run_number=7,
            group_name=group.metadata["run_label"],
            group_id=group.run_number,
            x_label="Time (µs)",
            y_label="Counts",
            grouped_time_domain_bunch_factor=1,
        )
    panel._current_time_view_mode = "raw_counts"
    panel._log_counts_enabled = log
    panel.plot_grouped_time_domain_subplots(groups)
    _, figure = export(panel, tmp_path)
    assert_axes_match(panel, figure.axes)
    assert [ax.get_title().replace("\\$", "$") for ax in figure.axes] == [
        str(group.run_label) for group in groups
    ]
    zero_lines = [line for line in figure.axes[0].lines if list(line.get_ydata()) == [0, 0]]
    assert len(zero_lines) == (0 if log else 1)


def test_projections_are_stacked_with_their_labels(panel, tmp_path):
    panel._current_polarization_axis = "ALL"
    panel.plot_vector_subplots({"P_x": [dataset(1)], "P_y": [dataset(2)]})
    _, figure = export(panel, tmp_path)
    assert_axes_match(panel, figure.axes)
    assert sorted(path.name for path in tmp_path.iterdir()) == ["run_1_px.dat", "run_2_py.dat"]


def test_periods_keep_their_colours_and_markers(panel, tmp_path):
    parent = two_period_run(42)
    panel.plot_datasets([period_entry(parent, 1), period_entry(parent, 2)])
    _, figure = export(panel, tmp_path)
    styles = {
        container[0].get_color(): container[0].get_markerfacecolor()
        for container in figure.axes[0].containers
    }
    assert styles[tokens.PERIOD_RED] == tokens.PERIOD_RED
    assert styles[tokens.PERIOD_GREEN] == "white"


def test_a_spectrum_is_a_line_over_its_uncertainty_band(qapp, tmp_path):
    panel = PlotPanel(domain="frequency")
    frequency = np.linspace(0, 100, 200)
    values = np.exp(-((frequency - 40) ** 2) / 50)
    panel.plot_dataset(
        MuonDataset(
            frequency,
            values,
            np.full(200, 0.05),
            {"run_number": 20, "plot_domain": "frequency", "y_label": "$|F|$ (arb.)"},
        )
    )
    _, figure = export(panel, tmp_path)
    assert_axes_match(panel, figure.axes)
    (ax,) = figure.axes
    (line,) = solid_lines(ax)
    np.testing.assert_allclose(line.get_xydata(), np.c_[frequency, values], atol=1e-8)
    band = ax.collections[0].get_paths()[0].vertices
    assert band[:, 1].max() == pytest.approx(values.max() + 0.05)
    panel.close()


def test_several_fits_and_hostile_labels(panel, tmp_path, monkeypatch):
    data = dataset(1)
    time = np.linspace(0, 5, 20)
    fits = [((1, None, str(i)), (time, time * i, f"{HOSTILE} {i}")) for i in range(3)]
    monkeypatch.setattr(panel, "_shown_fit_curves_for_dataset", lambda _data: fits)
    panel.plot_dataset(data)
    _, figure = export(panel, tmp_path)
    (ax,) = figure.axes
    lines = solid_lines(ax)
    assert [line.get_ydata()[-1] for line in lines] == [0, 5, 10]
    assert len({line.get_color() for line in lines}) == 3
    labels = [text.get_text().replace("\\$", "$") for text in ax.get_legend().get_texts()]
    assert sorted(labels) == sorted(["1", *(f"{HOSTILE} {i}" for i in range(3))])


@pytest.mark.parametrize("domain", ["time", "frequency"])
def test_bins_hidden_for_a_non_finite_error_stay_hidden(qapp, tmp_path, domain):
    panel = PlotPanel(domain=domain)
    x, values, error = np.arange(20.0), np.ones(20), np.full(20, 0.1)
    values[[5, 9, 12]] = 50
    error[[5, 9, 12]] = np.nan, np.inf, -np.inf
    metadata = {"run_number": 1}
    if domain == "frequency":
        metadata["plot_domain"] = "frequency"
    panel.plot_dataset(MuonDataset(x, values, error, metadata))
    _, figure = export(panel, tmp_path)
    (ax,) = figure.axes
    drawn = observations(ax)["black"] if domain == "time" else solid_lines(ax)[0].get_xydata()
    np.testing.assert_allclose(drawn[:, 0], np.delete(x, [5, 9, 12]))
    written = np.loadtxt(tmp_path / "run_1_main.dat", comments="!")
    np.testing.assert_allclose(written[:, 1], values)
    panel.close()


def test_projections_with_different_runs_name_them_as_on_screen(panel, tmp_path):
    panel._current_polarization_axis = "ALL"
    add_fit(panel, 2)
    panel.plot_vector_subplots({"P_x": [dataset(1), dataset(2)], "P_y": [dataset(2)]})
    _, figure = export(panel, tmp_path)
    upper, lower = figure.axes
    assert [text.get_text() for text in lower.get_legend().get_texts()] == ["2"]
    color = upper.containers[-1][0].get_color()
    colors = {name for name in observations(lower) if name != "gray"}
    screen = panel._time_view.traces[-1].marker.get_color()
    assert colors == {screen}
    assert [line.get_color() for line in solid_lines(lower)] == [screen]
    assert color in {"gray", screen}


@pytest.mark.filterwarnings("error::UserWarning")
def test_an_empty_dataset_is_still_named(panel, tmp_path):
    panel.set_connect_points_enabled(True)
    panel._current_polarization_axis = "ALL"
    empty = MuonDataset(np.array([]), np.array([]), np.array([]), {"run_number": 2})
    panel.plot_vector_subplots({"P_x": [dataset(1)], "P_y": [empty]})
    _, figure = export(panel, tmp_path)
    assert [text.get_text() for text in figure.axes[1].get_legend().get_texts()] == ["2"]


@pytest.mark.parametrize("mode", ["absolute", "shift", "relative_ppm"])
@pytest.mark.parametrize("reference", ["run", "common"])
def test_spectrum_fits_follow_the_axis_on_screen_and_in_exports(qapp, tmp_path, mode, reference):
    panel = PlotPanel(domain="frequency")
    frequency = np.linspace(0, 100, 200)
    time = np.linspace(30, 50, 20)
    panel._fit_curves[1] = (time, np.full(20, 0.5), "Fit")
    metadata = {"run_number": 1, "plot_domain": "frequency", "field": 3000.0}
    panel._frequency_reference_mode = reference
    panel._frequency_common_reference_mhz = 30.0
    data = MuonDataset(frequency, np.ones(200), np.zeros(200), metadata)
    panel.plot_dataset(data)
    panel.set_frequency_axis_mode(mode)
    panel.plot_dataset(data)
    _, figure = export(panel, tmp_path)
    expected = panel._convert_frequency_axis_for_display(time, data)
    for ax in (panel._ax, figure.axes[0]):
        (fit,) = [line for line in ax.lines if len(line.get_xdata()) == 20]
        np.testing.assert_allclose(fit.get_xdata(), expected)
    shifted = mode != "absolute" and reference == "common"
    field = 30.0 / panel._mhz_per_gauss() if shifted else 3000.0
    header = (tmp_path / "run_1_main.dat").read_text()
    assert f"!  Reference field: {field:.4g} G\n" in header
    panel.close()


# ---------------------------------------------------------------------------
# From the menu to the preview
# ---------------------------------------------------------------------------


@pytest.fixture
def choose(panel, tmp_path, monkeypatch):
    """Show a run and return a function that exports it through the menu."""
    panel.plot_dataset(dataset(1))
    action = next(a for a in panel._export_menu.actions() if a.text() == "Export figure…")

    def run(name="lf.mplplot", file_filter=""):
        monkeypatch.setattr(
            QFileDialog, "getSaveFileName", lambda *_args: (str(tmp_path / name), file_filter)
        )
        action.trigger()
        previews = panel.findChildren(ExportPreview)
        return previews[-1] if previews else None

    return run


def finish(preview, qapp):
    wait_for(lambda: not preview.tasks.active_count, qapp, timeout_s=60)
    qapp.processEvents()
    return preview.status.text()


@pytest.mark.parametrize(
    ("file_filter", "suffix"),
    [
        ("", "pdf"),
        ("SVG figure folder (*.mplplot)", "svg"),
        ("EPS figure folder (*.mplplot)", "eps"),
    ],
)
def test_menu_writes_the_folder_and_previews_it(choose, qapp, tmp_path, file_filter, suffix):
    preview = choose("lf.mplplot", file_filter)
    folder = tmp_path / "lf.mplplot"
    assert finish(preview, qapp) == f"Figure exported to {folder}"
    names = ["lf.py", f"lf.{suffix}", "run_1_main.dat"]
    assert sorted(path.name for path in folder.iterdir()) == sorted(names)
    assert preview.document.pageCount() == 1
    assert preview.windowTitle() == "Figure Preview"


def test_the_export_shows_what_was_plotted_when_it_was_chosen(
    panel, choose, qapp, tmp_path, monkeypatch
):
    def change_plot(*_args):
        panel.plot_dataset(dataset(2))
        return str(tmp_path / "lf"), ""

    monkeypatch.setattr(QFileDialog, "getSaveFileName", change_plot)
    panel.exports.export_figure()
    finish(panel.findChildren(ExportPreview)[-1], qapp)
    assert (tmp_path / "lf.mplplot" / "run_1_main.dat").is_file()


@pytest.mark.skipif(sys.platform == "win32", reason="links need extra rights on Windows")
@pytest.mark.parametrize("target", ["missing", "empty"])
def test_a_link_is_replaced_only_after_asking(choose, tmp_path, monkeypatch, target):
    (tmp_path / "empty").mkdir()
    link = tmp_path / "lf.mplplot"
    link.symlink_to(tmp_path / target)
    asked = []
    monkeypatch.setattr(
        QMessageBox, "question", lambda *args: asked.append(args) or QMessageBox.StandardButton.No
    )
    assert choose() is None
    assert asked and link.is_symlink()


def earlier_folder(tmp_path):
    folder = tmp_path / "lf.mplplot"
    folder.mkdir()
    (folder / "mine.py").write_text("edited")
    return folder


def test_declining_replacement_changes_nothing(choose, tmp_path, monkeypatch):
    folder = earlier_folder(tmp_path)
    monkeypatch.setattr(QMessageBox, "question", lambda *_args: QMessageBox.StandardButton.No)
    assert choose() is None
    assert [path.name for path in folder.iterdir()] == ["mine.py"]


@pytest.mark.parametrize("trash_works", [True, False])
def test_a_replaced_folder_goes_to_the_trash_or_is_named(
    choose, qapp, tmp_path, monkeypatch, trash_works
):
    folder = earlier_folder(tmp_path)
    trashed = []

    def move_to_trash(path):
        trashed.append(path)
        if trash_works:
            Path(path).rename(tmp_path / "trash")
        return trash_works

    monkeypatch.setattr(QMessageBox, "question", lambda *_args: QMessageBox.StandardButton.Yes)
    monkeypatch.setattr(QFile, "moveToTrash", move_to_trash)
    status = finish(choose(), qapp)
    assert (folder / "lf.pdf").is_file() and not (folder / "mine.py").exists()
    (earlier,) = trashed
    kept = tmp_path / "trash" if trash_works else Path(earlier)
    assert (kept / "mine.py").read_text() == "edited"
    assert (earlier in status) == (not trash_works)


def test_files_added_during_an_export_are_not_trashed(choose, qapp, tmp_path, monkeypatch):
    folder = tmp_path / "lf.mplplot"
    folder.mkdir()
    rmdir = type(folder).rmdir

    def add_file_first(path):
        (path / "mine.py").write_text("new")
        rmdir(path)

    monkeypatch.setattr(type(folder), "rmdir", add_file_first)
    monkeypatch.setattr(QFile, "moveToTrash", lambda _path: pytest.fail("nobody was asked"))
    status = finish(choose(), qapp)
    assert "lf (replaced 1).mplplot" in status
    assert (tmp_path / "lf (replaced 1).mplplot" / "mine.py").is_file()


def test_closing_the_preview_cancels_and_leaves_nothing(choose, qapp, tmp_path, monkeypatch):
    monkeypatch.setattr("asymmetry.figure_export.script._STYLE", "import time\ntime.sleep(60)\n")
    preview = choose()
    wait_for(lambda: preview.status.text() == "Drawing figure…", qapp, timeout_s=30)
    runner = preview.tasks
    preview.close()
    assert not runner.active_count
    assert not list(tmp_path.glob("*.mplplot")) + list(tmp_path.glob(".asymmetry-export-*"))


def test_a_script_that_fails_is_reported_with_its_traceback(choose, qapp, tmp_path, monkeypatch):
    monkeypatch.setattr("asymmetry.figure_export.script._STYLE", "raise ValueError('broken')\n")
    preview = choose()
    assert finish(preview, qapp) == "Export failed: The figure could not be drawn."
    assert "ValueError: broken" in preview.details.toPlainText()
    assert not list(tmp_path.glob("*.mplplot")) + list(tmp_path.glob(".asymmetry-export-*"))

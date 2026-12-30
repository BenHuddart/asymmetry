"""The active scan's points and exclusions, from build through save and reopen."""

import json

import numpy as np
import pytest

from asymmetry.core.representation.series import FitSeries
from asymmetry.gui.mainwindow import MainWindow
from tests.gui.scan_fit_helpers import load_scan_selection, wait_for_fit
from tests.gui.test_integral_scan_gui import _ds, _enter_alc, _set_regions

pytestmark = pytest.mark.gui


@pytest.fixture
def mainwindow(qapp) -> MainWindow:
    return MainWindow()


def test_reopened_scan_has_exactly_the_built_points(mainwindow: MainWindow, monkeypatch):
    # Saved fits apply only to identical observations, so the percent-valued
    # series must reproduce the built points exactly.
    _enter_alc(mainwindow, monkeypatch)
    load_scan_selection(
        mainwindow,
        *(_ds(11 + i, 110.0 + i / 3.0, 90.0, 100.0 * i, 10.0 + i / 7.0) for i in range(9)),
    )
    mainwindow._on_scan_requested()
    built = mainwindow._scan
    saved = FitSeries.from_dict(json.loads(json.dumps(built.series.to_dict())))

    reopened = MainWindow()
    reopened._project_model.add_batch(saved)
    reopened._scan.restore()

    assert len(built.points) == 9
    assert reopened._scan.points == built.points
    for axis in ("field", "temperature", "run"):
        before, after = built.display_scan(axis), reopened._scan.display_scan(axis)
        for name in ("x", "value", "error"):
            np.testing.assert_array_equal(getattr(after, name), getattr(before, name))


def test_alc_point_toggle_excludes_and_restores(mainwindow: MainWindow, monkeypatch):
    # Clicking a scan point (the point_toggled signal) excludes that run: it is
    # rendered greyed, skipped by the fit-facing scan, and shown in the
    # provenance line; a second toggle restores it.
    mw = mainwindow
    _enter_alc(mw, monkeypatch)
    load_scan_selection(
        mw,
        _ds(11, 110.0, 90.0, 100.0),
        _ds(12, 120.0, 80.0, 200.0),
        _ds(13, 130.0, 70.0, 300.0),
    )
    mw._on_scan_requested()

    mw._alc_scan_view.point_toggled.emit(12)
    assert mw._scan.excluded_runs == {12}
    # Fits never see the excluded run; the renderer still shows it (greyed).
    assert mw._scan.display_scan("field").run_numbers == [11, 13]
    full = mw._scan.display_scan("field", include_excluded=True)
    assert full.run_numbers == [11, 12, 13]
    assert mw._alc_scan_view._last_plot["excluded"].tolist() == [False, True, False]
    assert "1 excluded" in mw._alc_scan_view._provenance_label.text()

    mw._alc_scan_view.point_toggled.emit(12)
    assert mw._scan.excluded_runs == set()
    assert mw._alc_scan_view._last_plot["excluded"].tolist() == [False, False, False]


def test_alc_exclusions_persist_and_survive_rebuild(mainwindow: MainWindow, monkeypatch):
    mw = mainwindow
    _enter_alc(mw, monkeypatch)
    datasets = [
        _ds(11, 110.0, 90.0, 100.0),
        _ds(12, 120.0, 80.0, 200.0),
        _ds(13, 130.0, 70.0, 300.0),
    ]
    load_scan_selection(mw, *datasets)
    mw._on_scan_requested()
    mw._scan.toggle_point(12)

    # Rebuild over the same selection: the exclusion is keyed by run and stays.
    mw._on_scan_requested()
    assert mw._scan.excluded_runs == {12}
    assert mw._alc_scan_view._last_plot["excluded"].tolist() == [False, True, False]

    # Persist onto the series and restore into a fresh window.
    mw._scan.save_to_series()
    saved = mw._project_model.batch(mw._scan.series_id).to_dict()
    assert saved["extra"]["excluded_runs"] == [12]
    mw2 = MainWindow()
    for ds in datasets:
        mw2._data_browser.add_dataset(ds)
    mw2._project_model.add_batch(FitSeries.from_dict(saved))
    mw2._scan.restore()
    assert mw2._scan.excluded_runs == {12}
    assert mw2._alc_scan_view._last_plot["excluded"].tolist() == [False, True, False]

    # Rebuild over a selection that no longer contains the run: pruned.
    mw._data_browser.select_runs([11, 13])
    mw._on_scan_requested()
    assert mw._scan.excluded_runs == set()


def test_alc_baseline_fit_skips_excluded_points(mainwindow: MainWindow, monkeypatch):
    # The dip run is excluded, so a flat baseline over the remaining points
    # leaves an (essentially) zero-corrected scan of 4 points.
    mw = mainwindow
    _enter_alc(mw, monkeypatch)
    load_scan_selection(
        mw,
        _ds(11, 110.0, 90.0, 100.0),
        _ds(12, 110.0, 90.0, 150.0),
        _ds(13, 105.0, 95.0, 200.0),  # dip (A = 0.05)
        _ds(14, 110.0, 90.0, 250.0),
        _ds(15, 110.0, 90.0, 300.0),
    )
    mw._on_scan_requested()
    mw._scan.toggle_point(13)
    _set_regions(mw._alc_scan_view, [(50.0, 350.0)])
    mw._on_fit_baseline()
    wait_for_fit(mw)
    corrected = mw._scan.baseline.corrected
    assert corrected is not None
    assert corrected.run_numbers == [11, 12, 14, 15]
    assert np.allclose(corrected.value, 0.0, atol=1e-9)
    # The overlay carries its own x (the included points), shorter than the
    # rendered scan (which still shows the greyed excluded point).
    bx, _by = mw._alc_scan_view._baseline_curve
    assert bx.size == 4
    assert mw._alc_scan_view._last_plot["x"].size == 5

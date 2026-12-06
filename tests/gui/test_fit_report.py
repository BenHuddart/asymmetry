"""Fit report export and verification of the observations it describes."""

from copy import deepcopy
from dataclasses import replace

import h5py
import numpy as np
import pytest

pytest.importorskip("PySide6")

from PySide6.QtCore import QSettings  # noqa: E402
from PySide6.QtWidgets import QFileDialog  # noqa: E402

from asymmetry.core import computation  # noqa: E402
from asymmetry.core.data.dataset import MuonDataset  # noqa: E402
from asymmetry.core.fitting.composite import CompositeModel  # noqa: E402
from asymmetry.core.fitting.input_attribution import (  # noqa: E402
    fit_input_attribution,
    saved_fit_matches,
)
from asymmetry.core.fitting.likelihood import dataset_observations  # noqa: E402
from asymmetry.core.io.periods import encode_period_run_number  # noqa: E402
from asymmetry.core.project import save_project  # noqa: E402
from asymmetry.core.representation import FitSlot, RepresentationType  # noqa: E402
from asymmetry.gui.mainwindow import MainWindow  # noqa: E402
from asymmetry.gui.utils import fit_inputs, project_sources, reduction_cache  # noqa: E402
from asymmetry.gui.utils.reduction_cache import histogram_array_fingerprints  # noqa: E402
from asymmetry.gui.utils.scientific_input import ScientificInputDialog  # noqa: E402
from tests.core.test_reference_timing import timing_runs  # noqa: E402
from tests.gui.test_mainwindow_additional import _make_two_period_vector_dataset  # noqa: E402
from tests.gui.test_reduction_cache import mainwindow as mainwindow  # noqa: E402
from tests.gui.test_reduction_cache import rebunch_current_operation  # noqa: E402
from tests.gui.test_saved_single_fits import _EXP, _RUN, _fit, _tab  # noqa: E402
from tests.gui.test_saved_single_fits import mw as mw  # noqa: E402
from tests.gui.test_saved_single_fits import unprofiled_run as unprofiled_run  # noqa: E402

pytestmark = pytest.mark.gui


def test_export_fit_report_includes_per_projection_fits(mainwindow: MainWindow) -> None:
    """The fit report lists each per-projection single fit, not just the default slot."""
    rep = mainwindow._project_model.ensure_dataset(8808).ensure(
        RepresentationType.TIME_FB_ASYMMETRY
    )
    rep.set_fit_for(None, FitSlot(provenance="single", result={"parameters": {"A": 0.1}}))
    rep.set_fit_for("P_x", FitSlot(provenance="single", result={"parameters": {"A": 0.2}}))
    rep.set_fit_for("P_z", FitSlot(provenance="single", result={"parameters": {"A": 0.3}}))

    titles = [title for title, _, _ in mainwindow._collect_latest_fit_records()]

    rep_label = RepresentationType.TIME_FB_ASYMMETRY.value
    # The default slot carries no projection suffix; each title ends with the
    # fit's name ("Single fit" for a slot with no model to name it after).
    assert titles == [
        f"Run 8808 · {rep_label} · Single fit",
        f"Run 8808 · {rep_label} · P_x · Single fit",
        f"Run 8808 · {rep_label} · P_z · Single fit",
    ]


def test_fit_report_keeps_recorded_grouping_and_source_after_replacement(
    unprofiled_run, tmp_path, monkeypatch
):
    path, window, dataset = unprofiled_run
    run_number = dataset.run_number
    rep_type = RepresentationType.TIME_FB_ASYMMETRY
    window._data_browser.select_runs([run_number])
    tab = _tab(window)
    tab._set_composite_model(_EXP)
    tab._fit_btn.click()
    assert tab.wait_for_fit(timeout_ms=10_000)
    original = window._project_model.representation(run_number, rep_type).fit
    recorded = deepcopy(original.result)
    assert recorded["success"]
    assert window._saved_fit_catalogue().entries[0].stale_reason == ""

    row = window.collect_project_state()["datasets"][0]
    grouping = row["grouping_overrides"] | {"alpha": 1.1}
    assert window._apply_grouping_settings_to_dataset(dataset, grouping)[0]
    state = window.collect_project_state()
    replacement = tmp_path / "replacement.nxs"
    replacement.write_bytes(path.read_bytes())
    with h5py.File(replacement, "r+") as handle:
        handle.create_dataset("replacement_marker", data=1)
    state["datasets"][0]["source_file"] = str(replacement)
    project = tmp_path / "grouped.asymp"
    save_project(state, project)
    monkeypatch.setattr(
        project_sources,
        "select_replacements",
        lambda parent, facts: tuple(
            i
            for i, fact in enumerate(facts)
            if fact.source.owner.active and fact.status == "changed"
        ),
    )

    assert window._open_project_file(str(project))
    window._data_browser.select_runs([run_number])
    window._on_dataset_selected(run_number)
    window._plot_workspace.set_active_view("fb_asymmetry")
    current_dataset = window._data_browser.get_dataset(run_number)
    assert current_dataset.run.grouping["alpha"] == 1.1
    assert current_dataset.run.source_file == str(replacement)
    assert current_dataset.run.source_binding.observed != dataset.run.source_binding.observed
    (historical,) = window._saved_fit_catalogue().entries
    assert historical.fit_id == original.fit_id
    assert historical.stale_reason.startswith("Historical fit:")

    tab._fit_btn.click()
    assert tab.wait_for_fit(timeout_ms=10_000)
    historical, current = window._saved_fit_catalogue().entries
    assert historical.fit_id == original.fit_id
    assert current.stale_reason == ""

    report = tmp_path / "report.txt"
    monkeypatch.setattr(QFileDialog, "getSaveFileName", lambda *_args: (str(report), ""))
    window._on_export_fit_report()
    contents = report.read_text(encoding="utf-8")
    first, second = contents.split(f"=== Run {run_number} · {rep_type.value} · {current.name} ===")
    assert f"=== Run {run_number} · {rep_type.value} · {historical.name} ===" in first
    assert f"Source file: {path.name}" in first
    assert "α: 1.0" in first
    assert (
        "Status: historical — observations, source context, or computation are different or unverified"
        in first
    )
    assert "Source file: replacement.nxs" in second
    assert "α: 1.1" in second
    assert "Status: historical" not in second
    assert str(tmp_path) not in contents
    saved = window._project_model.representation(run_number, rep_type).fit_set(None).fits[0]
    assert saved.result == recorded
    window._clear_dirty()
    window.close()


@pytest.mark.parametrize("points", [4, 4096], ids=["inline", "worker"])
def test_fit_report_detects_an_in_place_change_to_a_bunched_curve(
    mw, monkeypatch, tmp_path, points
):
    panel = mw._plot_panel
    dataset = mw._data_browser.get_dataset(_RUN)
    dataset.time = np.linspace(0.0, 0.3, points)
    dataset.asymmetry = np.full(points, 0.1)
    dataset.error = np.full(points, 0.01)
    panel.set_bunch_factor(2)
    panel.set_fit_range(0.0, 0.3)
    _fit(mw, CompositeModel(["Constant"]))
    assert not mw._saved_fit_catalogue().open_entry().stale_reason
    report = tmp_path / "report.txt"
    monkeypatch.setattr(QFileDialog, "getSaveFileName", lambda *_: (str(report), ""))

    mw._on_export_fit_report()
    assert "Status: historical" not in report.read_text(encoding="utf-8")
    dataset.asymmetry[:] += 0.25
    assert mw._saved_fit_catalogue().open_entry().stale_reason.startswith("Historical fit:")

    def unexpected(*_args, **_kwargs):
        pytest.fail("Export must not re-merge the curve")

    monkeypatch.setattr(panel, "get_analysis_dataset", unexpected)
    mw._on_export_fit_report()
    assert "Status: historical" in report.read_text(encoding="utf-8")


def test_cancelling_fit_report_verification_keeps_the_existing_file(mw, monkeypatch, tmp_path):
    dataset = mw._data_browser.get_dataset(_RUN)
    other = replace(
        dataset,
        metadata={"run_number": _RUN + 1},
        run=replace(dataset.run, run_number=_RUN + 1),
        asymmetry=dataset.asymmetry.copy(),
    )
    mw._plot_panel.set_bunch_factor(2)
    mw._plot_panel.set_fit_range(0.0, 0.3)
    _fit(mw, CompositeModel(["Constant"]))
    mw._data_browser.add_dataset(other)
    mw._on_dataset_selected(_RUN + 1)
    _fit(mw, CompositeModel(["Constant"]))
    assert len(mw._collect_latest_fit_records()) == 2
    report = tmp_path / "report.txt"
    report.write_bytes(b"existing report\n")
    settings = QSettings()
    previous = tmp_path / "exports"
    previous.mkdir()
    settings.setValue("io/last_export_dir", str(previous))
    checks = []

    def cancel(dialog, *_args, **_kwargs):
        checks.append(dialog)
        return None

    monkeypatch.setattr(QFileDialog, "getSaveFileName", lambda *_: (str(report), ""))
    monkeypatch.setattr(reduction_cache, "histogram_scan_needs_worker", lambda _: True)
    monkeypatch.setattr(ScientificInputDialog, "run", cancel)
    mw._on_export_fit_report()
    assert len(checks) == 1
    assert report.read_bytes() == b"existing report\n"
    assert settings.value("io/last_export_dir", "", str) == str(previous)


def _show_lab_fit_targets(mw, bunch):
    panel = mw._plot_panel
    dataset = _make_two_period_vector_dataset(7455)
    mw._data_browser.add_dataset(dataset)
    mw._data_browser.select_runs({dataset.run_number})
    panel.set_bunch_factor(bunch)
    bar = panel._projection_bar
    bar.set_selected(["P_y"])
    bar.selection_changed.emit(bar.selected_labels())
    assert mw._vector_axis_state_for_dataset(dataset)[1] == "P_y"
    bar.set_selected(["P_x", "P_y"])
    bar.selection_changed.emit(bar.selected_labels())
    return dataset, panel


@pytest.mark.parametrize("bunch", [1, 2])
def test_fit_report_uses_a_prepared_inactive_lab_subplot(mw, monkeypatch, tmp_path, bunch):
    dataset, panel = _show_lab_fit_targets(mw, bunch)
    projection = next(axis for axis in ("P_x", "P_y") if axis != panel.fit_target_projection())
    assert projection in panel._vector_subplot_datasets
    prepared = fit_inputs.prepared_observation(
        mw._fit_dataset_memo,
        dataset,
        (projection, bunch, None),
        histogram_array_fingerprints,
    )
    assert prepared is not None
    assert fit_inputs.observation_is_current(
        prepared, dataset, (dataset.run,), histogram_array_fingerprints
    )
    rep = mw._project_model.representation(dataset.run_number, RepresentationType.TIME_FB_ASYMMETRY)
    slot = FitSlot(
        result={
            "computation_revision": computation.COMPUTATION_REVISION,
            "objective": "gaussian",
            "parameters": {"A_bg": 0.1},
            "input_attribution": fit_input_attribution(dataset_observations(prepared), prepared),
        }
    )
    assert saved_fit_matches(slot, prepared)
    rep.set_fit_for(projection, slot)
    report = tmp_path / "report.txt"
    monkeypatch.setattr(QFileDialog, "getSaveFileName", lambda *_: (str(report), ""))
    mw._on_export_fit_report()
    assert f" · {projection} · " in report.read_text(encoding="utf-8")
    assert "Status: historical" not in report.read_text(encoding="utf-8")
    selected_histogram = 4 if projection == "P_x" else 2
    dataset.run.grouping["period_histograms"][0][selected_histogram].counts[0] += 50
    mw._on_export_fit_report()
    assert "Status: historical" in report.read_text(encoding="utf-8")


@pytest.mark.parametrize("bunch", [1, 2])
@pytest.mark.parametrize("edit_beta", [False, True], ids=["unchanged", "changed-beta"])
def test_fit_report_keeps_a_lab_fit_current_after_switching_targets(
    mw, monkeypatch, tmp_path, bunch, edit_beta
):
    dataset, panel = _show_lab_fit_targets(mw, bunch)
    panel.set_fit_target_projection("P_y")
    assert mw._current_single_fit_projection() == "P_y"
    _fit(mw, CompositeModel(["Constant"]))
    assert not mw._saved_fit_catalogue().open_entry().stale_reason
    rep = mw._project_model.representation(dataset.run_number, RepresentationType.TIME_FB_ASYMMETRY)
    slot = rep.fit_for("P_y")
    previous_base = dataset.asymmetry
    displayed = panel._vector_subplot_datasets["P_y"][0]
    if edit_beta:
        dataset.run.grouping["beta"] = 1.2

    panel.set_fit_target_projection("P_x")
    assert mw._current_single_fit_projection() == "P_x"
    assert dataset.asymmetry is not previous_base
    assert panel._vector_subplot_datasets["P_y"][0] is displayed
    assert dataset.run.grouping.get("beta", 1.0) == (1.2 if edit_beta else 1.0)
    content = histogram_array_fingerprints
    retained = fit_inputs.prepared_observation(
        mw._fit_dataset_memo, dataset, ("P_y", bunch, None), content
    )
    assert retained is not None
    assert fit_inputs.observation_is_current(retained, dataset, (dataset.run,), content) == (
        not edit_beta
    )
    assert saved_fit_matches(slot, retained)
    report = tmp_path / "report.txt"
    monkeypatch.setattr(QFileDialog, "getSaveFileName", lambda *_: (str(report), ""))
    mw._on_export_fit_report()
    contents = report.read_text(encoding="utf-8")
    assert " · P_y · " in contents
    assert ("Status: historical" in contents) == edit_beta
    if not edit_beta:
        dataset.run.grouping["period_histograms"][0][2].counts[0] += 50
        mw._on_export_fit_report()
        assert "Status: historical" in report.read_text(encoding="utf-8")


def test_live_reference_timing_refreshes_warm_rebunch_and_spectral_request(mainwindow):
    sample, reference = timing_runs()
    reference.run_number = encode_period_run_number(2, 1)
    reference.metadata.update(source_run_number=2, period_number=1)
    reference.grouping["t0_policy"] = {"mode": "manual", "offset_bins": 2}
    sample.grouping["background_run"] = {
        "run_number": 2,
        "source_file": reference.source_file,
        "period_number": 1,
    }
    datasets = [
        MuonDataset(np.array([]), np.array([]), np.array([]), run=run)
        for run in (sample, reference)
    ]
    for ds in datasets:
        mainwindow._data_browser.add_dataset(ds)
    first = rebunch_current_operation(mainwindow, datasets[0], 2)
    repeat = rebunch_current_operation(mainwindow, datasets[0], 2)
    np.testing.assert_array_equal(first[1], repeat[1])
    mainwindow._plot_panel.set_bunch_factor(2, emit_signal=False)
    assert mainwindow._get_fit_dataset(datasets[0]) is not None
    memo = mainwindow._fit_dataset_memo
    view = (None, 2, None)
    prepared = fit_inputs.prepared_observation(
        memo, datasets[0], view, histogram_array_fingerprints
    )

    def current(analysis):
        return fit_inputs.observation_is_current(
            analysis,
            datasets[0],
            (sample, reference),
            histogram_array_fingerprints,
        )

    assert current(prepared)
    reference.histograms[0].counts[8] += 50
    assert not current(prepared)
    assert not current(datasets[0])
    fresh = mainwindow._counts_first_rebunched_dataset(datasets[0], 2)
    assert current(fresh)
    reference.histograms[0].counts[8] -= 50
    reference.grouping["t0_policy"]["offset_bins"] = 4
    mainwindow._invalidate_fft_after_regroup([reference.run_number])
    assert not current(datasets[0])
    assert (
        fit_inputs.prepared_observation(memo, datasets[0], view, histogram_array_fingerprints)
        is None
    )
    assert sample.grouping["background_run"]["timing"] == {
        "t0_policy": {"mode": "manual", "offset_bins": 4},
        "source": {"pulsed": None, "reason": "absent", "origin": "metadata"},
    }
    second = rebunch_current_operation(mainwindow, datasets[0], 2)
    assert not np.array_equal(first[1], second[1])


def test_prepared_reference_must_still_resolve_the_authored_period_request(mainwindow):
    sample, green = timing_runs()
    green.run_number = encode_period_run_number(2, 2)
    green.metadata.update(source_run_number=2, period_number=2)
    red = replace(
        green,
        run_number=encode_period_run_number(2, 1),
        metadata=green.metadata | {"period_number": 1},
    )
    sample.grouping["background_run"] = {"run_number": 2}
    source = MuonDataset(np.array([]), np.array([]), np.array([]), run=sample)
    mainwindow._data_browser.add_dataset(source)
    mainwindow._data_browser.add_dataset(
        MuonDataset(np.array([]), np.array([]), np.array([]), run=green)
    )
    rebunch_current_operation(mainwindow, source, 2)
    derived = mainwindow._counts_first_rebunched_dataset(source, 2)
    assert derived is not None
    assert fit_inputs.observation_is_current(
        derived, source, (sample, green), histogram_array_fingerprints
    )
    mainwindow._data_browser.add_dataset(
        MuonDataset(np.array([]), np.array([]), np.array([]), run=red)
    )
    assert not fit_inputs.observation_is_current(
        derived, source, (sample, green, red), histogram_array_fingerprints
    )
    sample.grouping["background_run"] = {"run_number": 2, "period_number": 2}
    rebunch_current_operation(mainwindow, source, 2)
    explicit = mainwindow._counts_first_rebunched_dataset(source, 2)
    assert explicit is not None
    assert fit_inputs.observation_is_current(
        explicit, source, (sample, green, red), histogram_array_fingerprints
    )


def test_two_period_fit_report_preserves_source_periods_across_project_reopen(
    qapp, tmp_path, monkeypatch
):
    from asymmetry.core.io import load
    from tests.io.test_reduction_recipe import write_two_period_dae_nexus

    path = write_two_period_dae_nexus(tmp_path / "two_period_dae.nxs")
    dataset = load(str(path))
    run_number = dataset.run_number
    window = MainWindow()
    try:
        window._data_browser.add_dataset(dataset)
        window._data_browser.select_runs([run_number])
        window._on_dataset_selected(run_number)
        tab = _tab(window)
        tab._set_composite_model(CompositeModel(["Constant"]))

        # Fit Red (data period 1, DAE period 2), then switch to Green (data period 2, DAE period 4) and fit.
        tab._fit_btn.click()
        assert tab.wait_for_fit(timeout_ms=10_000)

        payload = window._extract_grouping_overrides(dataset)
        assert payload is not None
        payload["period_mode"] = "green"
        assert window._apply_grouping_settings_to_dataset(dataset, payload)[0]
        window._on_dataset_selected(run_number)
        tab._fit_btn.click()
        assert tab.wait_for_fit(timeout_ms=10_000)

        before_report = tmp_path / "before.txt"
        monkeypatch.setattr(QFileDialog, "getSaveFileName", lambda *_: (str(before_report), ""))
        window._on_export_fit_report()
        before_text = before_report.read_text(encoding="utf-8")

        blocks = before_text.split("\n\n=== ")
        assert len(blocks) == 3  # header + Red fit + Green fit
        red_block = next(b for b in blocks[1:] if "Data period: 1\n" in b)
        green_block = next(b for b in blocks[1:] if "Period green (coefficient 1):" in b)
        assert "  Data period: 1\n  DAE period: 2\n" in red_block
        assert "    Data period: 2\n    DAE period: 4\n" in green_block
        assert "Data period: 1" not in green_block
        assert "Status: historical" not in green_block

        project = tmp_path / "two_period.asymp"
        state = window.collect_project_state()
        save_project(state, project)
        assert window._open_project_file(str(project))
        window._data_browser.select_runs([run_number])
        window._on_dataset_selected(run_number)

        after_report = tmp_path / "after.txt"
        monkeypatch.setattr(QFileDialog, "getSaveFileName", lambda *_: (str(after_report), ""))
        window._on_export_fit_report()
        after_text = after_report.read_text(encoding="utf-8")

        after_blocks = after_text.split("\n\n=== ")
        assert len(after_blocks) == 3
        after_red = next(b for b in after_blocks[1:] if "Data period: 1\n" in b)
        after_green = next(b for b in after_blocks[1:] if "Period green (coefficient 1):" in b)
        assert "Status: historical" not in after_green
        assert "Model:  Constant" in after_green
        assert "A_bg =" in after_green
        assert "chi^2" in after_green
        assert "    Data period: 2\n    DAE period: 4\n" in after_green
        assert "Data period: 1" not in after_green
        assert after_green == green_block
        assert after_red == red_block

        # Pre-patch project whose saved Green fit carried stale Red container period numbers
        # reopens cleanly, exports truthful constituent period 2 / DAE 4, and stays historical.
        legacy_state = deepcopy(state)
        rep_fits = legacy_state["datasets"][0]["representations"]["time_fb_asymmetry"][
            "single_fits"
        ][""]["fits"]
        green_saved = next(
            fit
            for fit in rep_fits
            if "green"
            in (fit["result"]["input_attribution"]["effective_recipe"].get("periods") or {})
        )
        green_source = green_saved["result"]["input_attribution"]["effective_recipe"]["periods"][
            "green"
        ]["source"]
        green_source["data_period_number"] = 1
        green_source["dae_period_number"] = 2
        legacy_project = tmp_path / "pre_patch_two_period.asymp"
        save_project(legacy_state, legacy_project)
        assert window._open_project_file(str(legacy_project))
        window._data_browser.select_runs([run_number])
        window._on_dataset_selected(run_number)

        legacy_report = tmp_path / "legacy.txt"
        monkeypatch.setattr(QFileDialog, "getSaveFileName", lambda *_: (str(legacy_report), ""))
        window._on_export_fit_report()
        legacy_blocks = legacy_report.read_text(encoding="utf-8").split("\n\n=== ")
        legacy_green = next(b for b in legacy_blocks[1:] if "Period green (coefficient 1):" in b)
        assert "    Data period: 2\n    DAE period: 4\n" in legacy_green
        assert "Data period: 1" not in legacy_green
        assert "DAE period: 2" not in legacy_green
        assert "Reduced period:" not in legacy_green
        assert "Status: historical" in legacy_green
    finally:
        window._clear_dirty()
        window.close()

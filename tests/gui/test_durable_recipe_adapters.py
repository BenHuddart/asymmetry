"""Actual plot and scan adapters retain captured history and export context."""

import json
from dataclasses import replace

import h5py
import numpy as np
import pytest

from asymmetry.core.data.reduction_recipe import EffectiveReductionRecipe
from asymmetry.core.io import load
from asymmetry.core.io.nexus_grouping import NexusGroupingWarning
from asymmetry.core.simulate import reduce_run_to_dataset
from asymmetry.core.transform.preparation import prepare_wizard_dataset
from asymmetry.core.workflow.reduction import ReductionSettings, reduce_run
from tests.core.test_workflow_reduction import _continuous_run, _two_period_run
from tests.gui.test_rrf_controls import NU, _enable_rrf
from tests.io.test_load_source_defaults import source_file
from tests.io.test_nexus_grouping_declarations import legacy_zero_grouping_file

pytestmark = pytest.mark.gui


def _recipe_header(path):
    return {
        key: value
        for line in path.read_text().splitlines()
        if line.startswith("! ") and ": " in line
        for key, value in [line[2:].split(": ", 1)]
    }


def test_plot_payload_and_text_writer_use_captured_recipe(qapp, tmp_path):
    from asymmetry.gui.panels.plot_panel import PlotPanel

    dataset = reduce_run(
        _continuous_run(1000),
        ReductionSettings(alpha=1.0, alpha_source="user", background="range", rebin=2),
    )
    panel = PlotPanel()
    panel._current_datasets = [dataset]
    payload = panel.exports.dataset_payloads()[0]
    assert payload["effective_recipe"] is not None
    captured = json.dumps(payload["effective_recipe"], sort_keys=True)
    dataset.run.grouping["alpha"] = 3.0
    payload["waterfall_offset"] = 2.0
    for bake in (True, False):
        path = tmp_path / f"{bake}.dat"
        panel.exports.context()._write_data_file(
            path, payload, x_range=(0.3, 0.5), bake_waterfall_offset=bake
        )
        header = _recipe_header(path)
        exported = json.loads(header["effective_recipe"])
        assert json.loads(header["computation_revision"]) == payload["computation_revision"]
        assert "display_transform" not in header
        assert exported["periods"] == payload["effective_recipe"]["periods"]
        assert exported["curve_operations"][-1]["x_range"] == [0.3, 0.5]
        assert exported["curve_operations"][-1]["applied_value_offset"] == (2.0 if bake else 0.0)
        data = payload["data"]
        mask = (data["t"] >= 0.3) & (data["t"] <= 0.5)
        expected = np.column_stack((data["t"], data["y"] + (2.0 if bake else 0.0), data["err"]))
        np.testing.assert_allclose(np.loadtxt(path, comments="!"), expected[mask], rtol=1e-8)
        assert list(header)[0] == "Effective reduction (Period red)"
        summary = header["Effective reduction (Period red)"]
        for fact in (
            "F/B groups (zero-based histogram slots across constituents) [0] / [1]",
            "α 1.0",
            "aligned t0 (zero-based bin) 1000 (1.0005 µs)",
            "aligned good bins (zero-based) 1000–9999",
            "deadtime off",
            "background range (applied)",
            "base bunch ×1",
            "bin merge ×2",
        ):
            assert fact in summary
        assert "instrument" not in summary
    assert json.dumps(payload["effective_recipe"], sort_keys=True) == captured
    _enable_rrf(panel, component="magnitude")
    transformed = panel.exports.dataset_payloads()[0]
    assert transformed["effective_recipe"] is None
    path = tmp_path / "rrf.dat"
    panel.exports.context()._write_data_file(path, transformed)
    header = _recipe_header(path)
    assert header[" Captured result settings"] == "unknown"
    assert json.loads(header["effective_recipe"]) is None
    assert json.loads(header["computation_revision"]) == transformed["computation_revision"]
    display = json.loads(header["display_transform"])
    assert display["rrf_frequency_mhz"] == NU
    assert display["rrf_trim"][2] == dataset.n_points
    assert "magnitude" in display["rrf_frame"]
    assert not any(key.startswith("Effective reduction") for key in header)
    np.testing.assert_allclose(
        np.loadtxt(path, comments="!"),
        np.column_stack(tuple(transformed["data"][key] for key in ("t", "y", "err"))),
        rtol=1e-8,
    )
    panel.close()


def test_text_recipe_identifies_nested_prepared_and_correction_facts(qapp, tmp_path):
    from asymmetry.gui.panels.plot_panel import PlotPanel

    acquisition = tmp_path / "acquisition.nxs"
    source_file(acquisition, file_anchor=2)
    dataset = load(acquisition)
    panel = PlotPanel()
    panel._current_datasets = [dataset]
    payload = panel.exports.dataset_payloads()[0]
    captured = dataset.effective_recipe.to_dict()
    payload["effective_recipe"] = (
        EffectiveReductionRecipe.from_dict(
            {
                "version": 1,
                "operation": captured["operation"],
                "prepared": {key: value for key, value in captured.items() if key != "corrections"},
                "corrections": captured["corrections"],
            }
        )
        .scalar_units(units="percent", factor=1.0)
        .to_dict()
    )
    path = tmp_path / "nested.dat"
    panel.exports.context()._write_data_file(path, payload)
    header = _recipe_header(path)
    exported = json.loads(header["effective_recipe"])
    assert exported["input"]["prepared"]["source"]["source_assessment"]["profile_key"] == "isis.emu"
    assert header["Effective reduction (Input)"] == "deadtime off | background off"
    prepared = header["Effective reduction (Input / Prepared)"]
    assert "instrument isis.emu" in prepared
    assert (
        "F/B groups (zero-based histogram slots across constituents) [0–47] / [48–95]" in prepared
    )
    assert "base bunch ×1" in prepared
    assert str(tmp_path) not in prepared
    assert "acquisition.nxs" not in prepared
    panel.close()


def test_export_retains_grouping_profile_of_direct_nexus_acquisition(qapp, tmp_path):
    from asymmetry.gui.panels.plot_panel import PlotPanel

    acquisition = tmp_path / "direct.nxs"
    legacy_zero_grouping_file(acquisition, instrument="EMU", count=96, table=[0] * 96)
    with h5py.File(acquisition, "r+") as handle:
        handle["run"].create_dataset("definition", data=b"pulsedTD")
    with pytest.warns(NexusGroupingWarning):
        dataset = load(acquisition)
    panel = PlotPanel()
    panel._current_datasets = [dataset]
    path = tmp_path / "direct.dat"
    panel.exports.context()._write_data_file(path, panel.exports.dataset_payloads()[0])
    header = _recipe_header(path)
    recipe = json.loads(header["effective_recipe"])
    (member,) = recipe["constituents"]
    assert recipe["source"]["source_assessment"] == {"origin": "explicit", "pulsed": True}
    assert member["source"] == recipe["source"]
    assert member["input_number"] is None
    assert member["acquired_arithmetic"] is False
    assert recipe["grouping_provenance"]["profile_key"] == "isis.emu"
    np.testing.assert_allclose(
        np.loadtxt(path, comments="!"),
        np.column_stack((dataset.time, dataset.asymmetry, dataset.error)),
        rtol=1e-8,
    )
    assert "grouping profile isis.emu" in header["Effective reduction"]
    panel.close()


@pytest.mark.parametrize(
    ("mode", "timing_scope"),
    [
        ("green_minus_red", "Period green / Constituent 1"),
        ("green_plus_red", "Period green_plus_red / Constituent 2"),
    ],
)
def test_export_labels_distinct_period_and_constituent_facts(qapp, tmp_path, mode, timing_scope):
    from asymmetry.gui.panels.plot_panel import PlotPanel

    run = _two_period_run()
    histograms = run.grouping["period_histograms"]
    histograms[1] = [
        replace(hist, t0_bin=102 if i < 32 else 106) for i, hist in enumerate(histograms[1])
    ]
    run.grouping["period_mode"] = mode
    panel = PlotPanel()
    panel._current_datasets = [reduce_run_to_dataset(run)]
    payload = panel.exports.dataset_payloads()[0]
    path = tmp_path / "periods.dat"
    panel.exports.context()._write_data_file(path, payload)
    header = _recipe_header(path)
    exported = json.loads(header["effective_recipe"])
    assert set(exported["periods"]) == ({"red", "green"} if mode == "green_minus_red" else {mode})
    summaries = [key for key in header if key.startswith("Effective reduction")]
    assert len(summaries) == len(exported["periods"]) + 1
    summary = header[f"Effective reduction ({timing_scope})"]
    assert summary == "detector t0 bins (zero-based) 102, 106"
    if mode == "green_plus_red":
        groups = header["Effective reduction (Period green_plus_red)"]
        assert "[0–31, 64–95] / [32–63, 96–127]" in groups
    panel.close()


def test_export_retains_each_recorded_bunch_selection(qapp, tmp_path):
    from asymmetry.gui.panels.plot_panel import PlotPanel

    dataset = reduce_run(_continuous_run(0), ReductionSettings())
    cropped = dataset.time_range(dataset.time[2], dataset.time[-3])
    bunched = prepare_wizard_dataset(cropped, 2)
    result = prepare_wizard_dataset(bunched.time_range(bunched.time[1], bunched.time[-2]), 3)
    panel = PlotPanel()
    panel._current_datasets = [result]
    path = tmp_path / "selections.dat"
    panel.exports.context()._write_data_file(path, panel.exports.dataset_payloads()[0])
    header = _recipe_header(path)
    binning = json.loads(header["effective_recipe"])["periods"]["red"]["binning"]
    assert binning["selections"] == [
        [2, dataset.n_points - 2, 1],
        [0, cropped.n_points, 2],
        [1, bunched.n_points - 1, 1],
        [0, bunched.n_points - 2, 3],
    ]
    summary = header["Effective reduction (Period red)"]
    first = f"selection 2 bunch ×2 on input bins [0, {cropped.n_points})"
    second = f"selection 4 bunch ×3 on input bins [0, {bunched.n_points - 2})"
    assert first in summary and second in summary
    assert summary.index(first) < summary.index(second)
    panel.close()


@pytest.mark.parametrize(
    "mismatched_parent", [False, True], ids=["known-and-unknown", "mismatched-parent"]
)
def test_export_omits_absent_facts_and_scopes_incomplete_instruments(
    qapp, tmp_path, mismatched_parent
):
    from asymmetry.gui.panels.plot_panel import PlotPanel

    def source(profile_key):
        return {"source_assessment": {"profile_key": profile_key}} if profile_key else {}

    panel = PlotPanel()
    dataset = reduce_run(_continuous_run(0), ReductionSettings(t_max=0.1))
    panel._current_datasets = [dataset]
    payload = panel.exports.dataset_payloads()[0]
    raw_period = "green\nlegacy period" if mismatched_parent else "red\nlegacy period"
    raw_instrument = "isis.emu\r\nlegacy instrument"
    source_instrument = "isis.musr\nrecorded source" if mismatched_parent else raw_instrument
    periods = payload["effective_recipe"]["periods"]
    periods[raw_period] = leaf = periods.pop("red")
    leaf["source"] = source(source_instrument)
    leaf["constituents"] = [{"source": source(raw_instrument)}]
    if not mismatched_parent:
        leaf["constituents"].append({"source": source(None)})
    leaf["binning"]["merge"] = None
    leaf["good_window"] = {"first": None, "last": None}
    leaf["curve_operations"] = [
        {"operation": "mean_curve_bins"},
        {"operation": "mean_curve_bins", "factor": None},
    ]
    path = tmp_path / "archived.dat"
    panel.exports.context()._write_data_file(path, payload)
    header = _recipe_header(path)
    exported = json.loads(header["effective_recipe"])["periods"][raw_period]
    assert exported["source"] == source(source_instrument)
    assert exported["constituents"][0]["source"] == source(raw_instrument)
    assert exported["binning"]["merge"] is None
    assert exported["good_window"] == {"first": None, "last": None}
    assert exported["curve_operations"] == leaf["curve_operations"]
    scope = "Period " + " ".join(raw_period.splitlines())
    summary = header[f"Effective reduction ({scope})"]
    assert all(
        fact not in summary for fact in ("good bins", "bin merge", "curve bunch", "instrument")
    )
    assert header[f"Effective reduction ({scope} / Constituent 1)"] == (
        "instrument isis.emu legacy instrument"
    )
    assert f"Effective reduction ({scope} / Constituent 2)" not in header
    np.testing.assert_allclose(
        np.loadtxt(path, comments="!"),
        np.column_stack(tuple(payload["data"][key] for key in ("t", "y", "err"))),
        rtol=1e-8,
    )
    panel.close()


@pytest.mark.parametrize("labels", [("SIM", "sim"), ("μSR", "uSR")])
def test_gle_referenced_sidecars_retain_each_captured_recipe(qapp, tmp_path, labels):
    glp = pytest.importorskip("gleplot")
    from asymmetry.gui.panels.plot_panel import PlotPanel
    from asymmetry.gui.utils.gle_export import extract_gle_data_dependencies

    panel = PlotPanel()
    datasets = [
        reduce_run(_continuous_run(0), ReductionSettings(alpha=alpha)) for alpha in (1.0, 2.0)
    ]
    for number, (dataset, label) in enumerate(zip(datasets, labels, strict=True), 1):
        dataset.metadata.update(run_number=number, run_label=label)
    try:
        panel.plot_datasets(datasets)
        path = tmp_path / "owned.gle"
        panel.exports.gle_snapshot(panel.exports.dataset_payloads()).build(glp, path, tmp_path)
        dependencies = extract_gle_data_dependencies(path)
        assert len(dependencies) == 2
        assert len(set(dependencies)) == 2
        for dependency, dataset in zip(dependencies, datasets, strict=True):
            sidecar = tmp_path / dependency
            header = _recipe_header(sidecar)
            assert header[" Context"] == "source settings at export capture"
            assert header[" Captured result settings"] == "effective_recipe"
            assert json.loads(header["computation_revision"]) == dataset.computation_revision
            recipe = json.loads(header["effective_recipe"])
            alpha = dataset.effective_recipe.to_dict()["periods"]["red"]["alpha"]
            assert recipe["periods"]["red"]["alpha"] == alpha
            assert recipe["curve_operations"][-1]["operation"] == "export_curve"
            arrays = np.loadtxt(sidecar, comments="!")
            np.testing.assert_allclose(
                arrays, np.column_stack((dataset.time, dataset.asymmetry, dataset.error)), rtol=1e-8
            )
            assert f"α {alpha}" in header["Effective reduction (Period red)"]
    finally:
        panel.close()


def test_gui_scan_series_restores_captured_coordinates_and_recipes(qapp):
    from asymmetry.core.representation.series import FitSeries
    from asymmetry.gui.mainwindow import MainWindow
    from tests.gui.test_scan_construction_tasks import scan_datasets

    window = MainWindow()
    datasets = scan_datasets()
    for dataset in datasets:
        window._data_browser.add_dataset(dataset)
    window._plot_workspace.set_active_view("integral_scan")
    window._data_browser.select_runs([dataset.run_number for dataset in datasets])
    window._on_scan_requested()
    series = window._project_model.batch(window._scan.series_id)
    window._scan.save_to_series()
    restored = FitSeries.from_dict(json.loads(json.dumps(series.to_dict())))
    assert restored.extra["effective_recipe"] == series.extra["effective_recipe"]
    assert all(
        result["effective_recipe"]["units"] == "percent"
        for result in restored.results_by_run.values()
    )
    coordinates = {run: result["coordinates"] for run, result in restored.results_by_run.items()}
    for dataset in datasets:
        dataset.run.metadata["field"] = 999.0
    points = window._scan.points_from_series(restored)
    assert all(point["field"] == coordinates[point["run"]]["field"] for point in points)
    assert all(point["effective_recipe"]["units"] == "fraction" for point in points)
    window._scan.points = points
    shown = window._scan.display_scan("run")
    assert shown.effective_recipe.to_dict()["units"] == "percent"
    assert all(point.effective_recipe.to_dict()["units"] == "percent" for point in shown.points)
    window._clear_dirty()
    window.close()

"""Multi-group BATCH fitting: per-(dataset, group) seeds + single↔batch sync.

The grouped batch surface mirrors FB-asymmetry batch fitting: physics params take
Global/Local/Fixed roles and flow Single→Batch (chain-seeding + "Send to Batch"),
while the per-group nuisances are auto-seeded per (dataset, group) and edited via a
dialog (the in-tab table is hidden on the batch surface).
"""

from __future__ import annotations

import os

import numpy as np
import pytest

pytestmark = [pytest.mark.gui]

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
pytest.importorskip("PySide6")

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QComboBox

from asymmetry.core.data.dataset import MuonDataset
from asymmetry.core.fitting.composite import CompositeModel
from asymmetry.core.simulate import build_builtin_template, simulate_run
from asymmetry.gui.windows.multi_group_fit_window import MultiGroupFitWindow


def _tf(t, A=20.0, f=1.5, phi=0.0):  # noqa: N803 (A is the asymmetry symbol)
    return A * np.cos(2.0 * np.pi * f * np.asarray(t, dtype=float) + phi)


def _member(run_number: int, *, field: float, phi: float, seed: int) -> MuonDataset:
    """A grouped (F-B) member dataset with its own field and injected phase."""
    template = build_builtin_template("ideal_pulsed_fb")
    run = simulate_run(
        template, _tf, {"A": 20.0, "f": 1.5, "phi": phi}, total_events=6e6, alpha=1.2, seed=seed
    )
    run.run_number = run_number
    run.metadata["field"] = field
    time = np.linspace(0.0, 8.0, 400)
    return MuonDataset(
        time=time,
        asymmetry=0.2 * np.cos(2.0 * np.pi * 1.5 * time + phi),
        error=np.full_like(time, 0.01),
        metadata={"run_number": run_number, "field": field},
        run=run,
    )


def _physics_row(tab, name: str) -> int:
    table = tab._group_model_table
    for row in range(table.rowCount()):
        item = table.item(row, 0)
        if item is not None and item.data(Qt.ItemDataRole.UserRole) == name:
            return row
    raise AssertionError(f"physics param {name!r} not found")


def _prepared_parameters(tab, runs):
    params = {}

    def collect(_context):
        config = tab._parse_grouped_parameter_configuration()
        for run in runs:
            groups = tab._grouped_members[run]
            params[run] = next(
                iter(tab._build_grouped_initial_params(groups, config, run_number=run).values())
            )

    tab._prepare_grouped_action(collect)
    assert tab.wait_for_fit()
    return params


def test_batch_nuisance_seeds_differ_per_dataset(qapp) -> None:
    # Each member dataset's groups are seeded from their OWN data (FFT phase,
    # counts), not a single representative run's.
    win = MultiGroupFitWindow()
    tab = win._batch_fit_tab
    tab.set_member_datasets(
        [
            _member(401, field=100.0, phi=0.3, seed=1),
            _member(402, field=250.0, phi=1.2, seed=2),
        ]
    )
    seeds = _prepared_parameters(tab, (401, 402))
    assert seeds[401]["relative_phase"].value != pytest.approx(seeds[402]["relative_phase"].value)
    assert seeds[401]["N0"].value != pytest.approx(seeds[402]["N0"].value)


def _prepare_context(tab):
    result = []
    tab._prepare_grouped_action(
        lambda prepared: result.append((prepared.context, tuple(tab._grouped_members)))
    )
    assert tab.wait_for_fit()
    assert len(result) == 1
    return result[0]


def test_grouped_coadd_requires_independent_source_buffers_even_on_cache_hit(qapp) -> None:
    from tests.gui.test_fit_panel_tabs import _grouped_run_dataset

    win = MultiGroupFitWindow()
    tab = win._batch_fit_tab
    first = _grouped_run_dataset(421, 5.0)
    second = _grouped_run_dataset(422, 5.0)
    first.run.source_file = "first.nxs"
    second.run.source_file = "second.nxs"
    acquired = np.array([120.0, 115.0, 110.0, 105.0, 100.0])
    first.run.histograms[0].counts = acquired[:-1]
    second.run.histograms[0].counts = acquired[1:]
    tab.set_member_datasets([first, second])
    tab._coadd_mode = "bin"
    tab._coadd_window = 2

    (_, _, note), members = _prepare_context(tab)
    assert members == (421, 422)
    assert "left un-combined" in note
    assert (
        "421, 422: Run arithmetic requires independent observations"
        in tab._grouped_context_label.text()
    )

    second.run.histograms[0].counts = acquired[1:].copy()
    (_, _, note), members = _prepare_context(tab)
    assert members == (421,)
    assert "left un-combined" not in note

    second.run.histograms[0].counts = acquired[1:]
    (_, _, note), members = _prepare_context(tab)
    assert members == (421, 422)
    assert "left un-combined" in note


def test_grouped_warm_preparation_revalidates_acquired_readout_choice(qapp) -> None:
    from tests.core.test_readout_overlap import gps_run

    run = gps_run({1: [7, 8], 2: [9, 10]})
    run.run_number = 431
    run.grouping["readout_set"] = "individual"
    times = np.arange(40) * 0.1
    dataset = MuonDataset(times, np.zeros_like(times), np.ones_like(times), run=run)
    win = MultiGroupFitWindow()
    win.set_dataset(dataset)
    tab = win._single_fit_tab

    (_, traces, _), members = _prepare_context(tab)
    assert len(traces) == 2
    assert members == (431,)

    run.grouping["readout_set"] = "hardware_combined"
    (_, traces, reason), members = _prepare_context(tab)
    assert traces is None
    assert not members
    assert "outside readout set" in reason


def test_grouped_fit_reprepares_when_retained_timing_policy_changes(qapp) -> None:
    from asymmetry.core.data.combine import combine_runs
    from tests.core.test_acquired_run_preparation import acquired

    run = combine_runs([acquired(1, (60, 40), anchor=1), acquired(2, (90, 10), anchor=3)])
    time = np.arange(16) * 0.1 - 0.5
    dataset = MuonDataset(time, np.zeros_like(time), np.ones_like(time), run=run)
    win = MultiGroupFitWindow()
    tab = win._single_fit_tab
    tab.set_current_dataset(dataset)
    (initial, _, _), _ = _prepare_context(tab)
    assert _prepare_context(tab)[0][0] is initial

    run.grouping["t0_policy"] = {"mode": "manual", "offset_bins": 1}
    (warm, _, _), _ = _prepare_context(tab)
    other_window = MultiGroupFitWindow()
    cold_tab = other_window._single_fit_tab
    cold_tab.set_current_dataset(dataset)
    (cold, _, _), _ = _prepare_context(cold_tab)
    assert not np.array_equal(initial[0].time, cold[0].time)
    np.testing.assert_array_equal(warm[0].time, cold[0].time)
    np.testing.assert_array_equal(warm[0].counts, cold[0].counts)


def test_grouped_fit_rechecks_retained_acquisition_identity(qapp) -> None:
    from asymmetry.core.data.combine import combine_runs
    from asymmetry.core.instruments.resolution import choice_for_layout
    from tests.core.test_readout_overlap import gps_run

    sources = [gps_run({1: [7, 8], 2: [9, 10]}) for _ in range(2)]
    for number, source in enumerate(sources, start=1):
        source.run_number = number
        source.source_file = f"gps-{number}.root"
        source.instrument_choice = choice_for_layout(source, "GPS-RD15")
    run = combine_runs(sources)
    time = np.arange(40) * 0.1
    dataset = MuonDataset(time, np.zeros_like(time), np.ones_like(time), run=run)
    win = MultiGroupFitWindow()
    tab = win._single_fit_tab
    tab.set_current_dataset(dataset)
    assert _prepare_context(tab)[1] == (1,)

    run.grouping["period_inputs"][1].metadata.update(instrument="EMU", facility="ISIS")
    (_, traces, message), members = _prepare_context(tab)
    assert not members and traces is None
    assert "Instrument identity conflicts" in message


def test_grouped_batch_finds_first_member_with_two_included_groups(qapp) -> None:
    win = MultiGroupFitWindow()
    tab = win._batch_fit_tab
    first = _member(451, field=100.0, phi=0.3, seed=31)
    first.run.grouping["included_groups"] = {2: False}
    second = _member(452, field=150.0, phi=0.6, seed=32)
    tab.set_member_datasets([first, second])
    assert tab._fit_btn.isEnabled()
    assert _prepare_context(tab)[1] == (452,)
    assert (
        "451: Grouped time-domain fitting requires at least two included detector groups"
        in tab._grouped_context_label.text()
    )


def test_prepared_group_columns_survive_status_refresh_with_a_rejected_first_run(qapp) -> None:
    from tests.gui.test_fit_panel_tabs import _grouped_run_dataset

    win = MultiGroupFitWindow()
    tab = win._batch_fit_tab
    unusable = _grouped_run_dataset(461, 5.0)
    unusable.run.histograms[0].count_variance = np.array([np.nan, 1.0, 1.0, 1.0])
    valid = _grouped_run_dataset(462, 5.0)
    valid.run.grouping.update(groups={3: [1], 4: [2]}, group_names={3: "Up", 4: "Down"})
    tab.set_member_datasets([unusable, valid])
    assert tab._group_param_group_specs == [(1, "Forward"), (2, "Backward")]
    assert _prepare_context(tab)[1] == (462,)

    tab._update_mode_ui(preserve_result=True)
    assert tab._group_param_group_specs == [(3, "Up"), (4, "Down")]
    assert "461: Detector 1 requires supplied variance" in tab._fit_btn.toolTip()
    state = tab.get_state()
    assert all(set(row["group_values"]) == {"3", "4"} for row in state["group_parameters"])

    tab.set_fit_blocked(True, "Fit temporarily blocked")
    assert tab._grouped_context_label.text() == "Fit temporarily blocked"
    tab.set_fit_blocked(False)
    assert "461: Detector 1 requires supplied variance" in tab._grouped_context_label.text()
    assert tab._group_param_group_specs == [(3, "Up"), (4, "Down")]

    tab.set_member_datasets([unusable])
    assert tab._grouped_context_label.text() == "Detector groups selected."
    assert tab._group_param_group_specs == [(1, "Forward"), (2, "Backward")]


def test_single_surviving_batch_fit_publishes_the_prepared_run(qapp, monkeypatch) -> None:
    from types import SimpleNamespace

    from asymmetry.core.fitting.engine import FitResult
    from asymmetry.core.fitting.likelihood import Objective
    from asymmetry.core.fitting.parameters import ParameterSet
    from asymmetry.gui.panels.fit import global_tab
    from tests.gui.test_fit_panel_tabs import _grouped_run_dataset

    win = MultiGroupFitWindow()
    tab = win._batch_fit_tab
    rejected = _grouped_run_dataset(471, 5.0)
    rejected.run.histograms[0].count_variance = np.full(4, np.nan)
    rejected.metadata["fit_range"] = (0.0, 0.1)
    survivor = _grouped_run_dataset(472, 5.0)
    survivor.run.grouping.update(groups={3: [1], 4: [2]}, group_names={3: "Up", 4: "Down"})
    survivor.metadata["fit_range"] = (0.05, 0.35)
    tab.set_current_dataset(rejected)
    tab.set_member_datasets([rejected, survivor])
    tab._user_grouped_initial_values = {-472001: {"N0": 171.0}}
    output = []
    tab.grouped_fit_completed.connect(lambda datasets, curves: output.append((datasets, curves)))

    def fitted(_groups, _model, _global, _local, seeds, **_kwargs):
        return SimpleNamespace(
            shared_parameters=ParameterSet(),
            group_results={
                group: FitResult(parameters=params, objective=Objective.POISSON, success=True)
                for group, params in seeds.items()
            },
        )

    monkeypatch.setattr(global_tab, "fit_grouped_time_domain", fitted)
    tab._fit_btn.click()
    assert tab.wait_for_fit()

    [(datasets, curves)] = output
    assert [dataset.metadata["source_run_number"] for dataset in datasets] == [472, 472]
    assert set(curves) == {-472001, -472002}
    fit, (time, _), _ = curves[-472001]
    assert fit.parameters["N0"].value == 171.0
    np.testing.assert_allclose(time[[0, -1]], [0.05, 0.35])
    assert tab.grouped_simulate_seed_for_run(471) is None
    assert tab.grouped_simulate_seed_for_run(472)["specs"][0]["n0_weight"] == 171.0


def test_blocking_grouped_batch_keeps_member_binding_for_next_fit(qapp) -> None:
    win = MultiGroupFitWindow()
    tab = win._batch_fit_tab
    members = [
        _member(441, field=100.0, phi=0.3, seed=21),
        _member(442, field=150.0, phi=0.6, seed=22),
    ]
    tab.set_member_datasets(members)
    assert _prepare_context(tab)[1] == (441, 442)

    tab.set_fit_blocked(True, "Fit temporarily blocked")
    assert not tab._fit_btn.isEnabled()
    tab.set_fit_blocked(False)
    assert "Fit temporarily blocked" not in tab._grouped_context_label.text()
    assert "Fit temporarily blocked" not in tab._fit_btn.toolTip()
    assert tab._fit_btn.isEnabled()
    assert _prepare_context(tab)[1] == (441, 442)


def test_grouped_batch_default_classification_is_local(qapp) -> None:
    # D5/F10: a freshly built grouped-model table defaults every non-fixed
    # physics parameter to Local; only background/phase nuisances stay Fixed.
    # (Amplitude is normalised out of the grouped physics table entirely —
    # only group fractions and non-amplitude physics params appear here.)
    win = MultiGroupFitWindow()
    tab = win._batch_fit_tab
    tab.set_member_datasets(
        [_member(411, field=100.0, phi=0.3, seed=11), _member(412, field=150.0, phi=0.6, seed=12)]
    )
    # Amplitude ("A_1"/"A_bg") is normalised out of the grouped physics table
    # entirely, so use a model whose remaining physics params exercise both
    # the ordinary-Local default (Lambda) and the phase-nuisance-Fixed
    # default ("phase").
    model = CompositeModel(["Oscillatory", "Exponential", "Constant"], operators=["*", "+"])
    tab._set_composite_model(model)

    def _combo_text(name: str) -> str:
        combo = tab._group_model_table.cellWidget(_physics_row(tab, name), 2)
        assert isinstance(combo, QComboBox)
        return combo.currentText()

    assert _combo_text("Lambda") == "Local"
    assert _combo_text("frequency") == "Local"
    assert _combo_text("phase") == "Fixed"


def test_batch_seed_helper_is_cached(qapp) -> None:
    win = MultiGroupFitWindow()
    tab = win._batch_fit_tab
    tab.set_member_datasets(
        [_member(403, field=100.0, phi=0.3, seed=3), _member(404, field=120.0, phi=0.7, seed=4)]
    )
    seeds = []
    for _ in range(2):
        tab._prepare_grouped_action(lambda _: seeds.append(tab._grouped_seeds))
        assert tab.wait_for_fit()
    assert seeds[0] and seeds[0] is seeds[1]


def test_batch_physics_chain_seeds_local_per_run_global_averaged(qapp) -> None:
    # Registering each run's single grouped fit lets the batch seed Local physics
    # per run and Global physics from the cross-run average (FB parity).
    win = MultiGroupFitWindow()
    tab = win._batch_fit_tab
    tab.set_member_datasets(
        [_member(405, field=100.0, phi=0.3, seed=5), _member(406, field=100.0, phi=0.3, seed=6)]
    )
    model = CompositeModel(["Exponential", "Constant"], operators=["+"])
    tab.register_grouped_single_fit_seed(405, model, {"Lambda": 0.5})
    tab.register_grouped_single_fit_seed(406, model, {"Lambda": 1.5})
    assert tab._inherited_model_dict is not None

    def lambda_seed(run: int) -> float:
        return _prepared_parameters(tab, (run,))[run]["Lambda"].value

    # Default role is Local (D5) → each run seeds from its own single fit.
    assert lambda_seed(405) == pytest.approx(0.5)
    assert lambda_seed(406) == pytest.approx(1.5)

    # Explicit Global opt-in → both runs seed from the cross-run average (1.0).
    combo = tab._group_model_table.cellWidget(_physics_row(tab, "Lambda"), 2)
    combo.setCurrentText("Global")
    assert lambda_seed(405) == pytest.approx(1.0)
    assert lambda_seed(406) == pytest.approx(1.0)

    # Flip back to Local → each run seeds from its own single fit again.
    combo.setCurrentText("Local")
    assert lambda_seed(405) == pytest.approx(0.5)
    assert lambda_seed(406) == pytest.approx(1.5)


def test_batch_physics_fixed_value_typed_after_inheritance_reaches_fit(qapp) -> None:
    # The inherited average lands in the physics table; a Fixed value typed over
    # it afterwards is the one the grouped batch holds, not the average.
    win = MultiGroupFitWindow()
    tab = win._batch_fit_tab
    tab.set_member_datasets(
        [_member(415, field=100.0, phi=0.3, seed=15), _member(416, field=100.0, phi=0.3, seed=16)]
    )
    model = CompositeModel(["Exponential", "Constant"], operators=["+"])
    tab.register_grouped_single_fit_seed(415, model, {"Lambda": 0.8})
    tab.register_grouped_single_fit_seed(416, model, {"Lambda": 0.8})
    row = _physics_row(tab, "Lambda")
    assert float(tab._group_model_table.item(row, 1).text()) == pytest.approx(0.8)

    tab._group_model_table.cellWidget(row, 2).setCurrentText("Fixed")
    tab._group_model_table.item(row, 1).setText("2.5")

    for params in _prepared_parameters(tab, (415, 416)).values():
        assert params["Lambda"].fixed
        assert params["Lambda"].value == pytest.approx(2.5)


def test_send_to_batch_copies_model_and_seeds(qapp) -> None:
    win = MultiGroupFitWindow()
    win.set_dataset(_member(407, field=222.0, phi=0.3, seed=7))
    win._batch_fit_tab.set_member_datasets(
        [_member(407, field=222.0, phi=0.3, seed=7), _member(408, field=222.0, phi=0.3, seed=8)]
    )
    single = win._single_fit_tab
    single._set_composite_model(CompositeModel(["OscillatoryField", "Constant"], operators=["+"]))
    single._group_model_table.item(_physics_row(single, "field"), 1).setText("321.0")

    single.send_grouped_model_to_batch_requested.emit()

    batch = win._batch_fit_tab
    assert batch._composite_model.component_names == ["OscillatoryField", "Constant"]
    assert win._tabs.currentWidget() is batch
    assert float(batch._group_model_table.item(_physics_row(batch, "field"), 1).text()) == (
        pytest.approx(321.0)
    )


def test_send_grouped_model_to_batch_preserves_batch_role_across_resend(qapp) -> None:
    """A batch Type override must survive re-sending the same-named model.

    Mirrors ``test_send_to_batch_seeds_from_single_fit
    .test_send_to_batch_preserves_batch_role_across_resend`` for the grouped
    ("Single -> Batch" on the multi-group window) path: before
    ``aligned_origins`` was threaded through
    ``_on_send_grouped_model_to_batch``, resending the same model reset every
    row's Type combo to the model's default assignment (Fixed for
    ``OscillatoryField``'s ``phase``), clobbering a role the user had chosen
    (Local) on the batch surface itself.
    """
    win = MultiGroupFitWindow()
    win.set_dataset(_member(413, field=222.0, phi=0.3, seed=13))
    win._batch_fit_tab.set_member_datasets(
        [_member(413, field=222.0, phi=0.3, seed=13), _member(414, field=222.0, phi=0.3, seed=14)]
    )
    single = win._single_fit_tab
    single._set_composite_model(CompositeModel(["OscillatoryField", "Constant"], operators=["+"]))

    single.send_grouped_model_to_batch_requested.emit()

    batch = win._batch_fit_tab
    phase_combo = batch._group_model_table.cellWidget(_physics_row(batch, "phase"), 2)
    assert isinstance(phase_combo, QComboBox)
    assert phase_combo.currentText() == "Fixed"  # OscillatoryField's declared default
    phase_combo.setCurrentText("Local")

    # User sets a new field value in Single and sends the same model again.
    single._group_model_table.item(_physics_row(single, "field"), 1).setText("444.0")
    single.send_grouped_model_to_batch_requested.emit()

    phase_row = _physics_row(batch, "phase")
    phase_combo = batch._group_model_table.cellWidget(phase_row, 2)
    assert phase_combo.currentText() == "Local", (
        "resending the model reset the batch Type combo to its default role "
        "instead of carrying the user's override"
    )
    assert float(batch._group_model_table.item(_physics_row(batch, "field"), 1).text()) == (
        pytest.approx(444.0)
    ), "resending the model did not carry the single tab's new field value"


def test_batch_hides_per_group_table_single_keeps_it(qapp) -> None:
    win = MultiGroupFitWindow()
    win.set_dataset(_member(409, field=100.0, phi=0.3, seed=9))
    win._batch_fit_tab.set_member_datasets(
        [_member(409, field=100.0, phi=0.3, seed=9), _member(410, field=100.0, phi=0.3, seed=10)]
    )
    single, batch = win._single_fit_tab, win._batch_fit_tab
    single._update_mode_ui(preserve_result=False)
    batch._update_mode_ui(preserve_result=False)

    # Batch: per-group table hidden, button relabelled to the dialog action.
    assert batch._group_param_group.isHidden()
    assert batch._initial_values_btn.text() == "Edit per-group initial values…"
    # Single: per-group table kept (per-dataset editing in the tab).
    assert not single._group_param_group.isHidden()
    # The physics (fit-function) table stays on both surfaces.
    assert not batch._group_model_group.isHidden()

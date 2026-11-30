"""Single-fit carry-forward provenance tag (D2/F6) and D5 refresh-unless-fitted.

Selecting an unseen run kept showing the previously-fit model *and its fitted
values* with nothing indicating the new run had never been fit itself (F6);
after a project reload the mix-up got worse (F21). Carry-forward is useful
(a run series naturally inherits the model of its neighbours) and is kept,
but the panel must say so explicitly — a ``seeds from <run>`` tag on the
results card, cleared the moment a real fit is recorded for the run.

Under "refresh-unless-fitted", a run with a recorded fit result (single *or*
batch/global member) is PROTECTED and never auto-overwritten; everything else
is REFRESHABLE and, on selection, refreshes from the session's most recently
*fitted* single-tab state (superseding any stale cached carry for that run)
rather than restoring whatever it — or the previously active run — last
displayed. "Share with Group" is retired in the same change.
"""

from __future__ import annotations

import numpy as np
import pytest
from PySide6.QtWidgets import QApplication

from asymmetry.core.data.dataset import MuonDataset, Run
from asymmetry.core.fitting.composite import CompositeModel
from asymmetry.core.fitting.engine import FitResult
from asymmetry.core.fitting.likelihood import Objective
from asymmetry.core.fitting.parameters import Parameter, ParameterSet
from asymmetry.gui.panels.fit_panel import FitPanel

pytestmark = [pytest.mark.gui]


def _carry_tag(panel: FitPanel) -> str:
    """The results card's carry-forward tag ("" when the form was fitted here)."""
    return panel._single_tab._results_card._meta_tag.text()


def _carry_note(panel: FitPanel) -> str:
    """The sentence behind that tag."""
    return panel._single_tab._results_card._meta_tag.toolTip()


def _dataset(run_number: int) -> MuonDataset:
    time = np.linspace(0.1, 8.0, 8)
    return MuonDataset(
        time=time,
        asymmetry=np.zeros_like(time),
        error=np.ones_like(time),
        metadata={"run_number": run_number},
    )


def _fit_result() -> FitResult:
    ps = ParameterSet()
    ps.add(Parameter(name="A_1", value=0.2))
    return FitResult(
        objective=Objective.GAUSSIAN, success=True, reduced_chi_squared=1.0, parameters=ps
    )


def test_first_ever_selection_shows_no_badge(qapp: QApplication) -> None:
    """The very first run shown in a fresh panel holds the untouched default,

    not content inherited from a real prior selection -- badging it "carried"
    would be exactly the kind of false provenance claim this feature exists
    to prevent.
    """
    panel = FitPanel()
    panel.set_single_fit_restore_provider(lambda ds: None)

    panel.set_dataset(_dataset(2960))

    assert panel._single_fit_provenance == "representation_default"
    assert _carry_tag(panel) == ""


def test_own_slot_and_unseen_run_carries_with_named_source(qapp: QApplication) -> None:
    """Fit run A, select unseen run B: badge names A as the carry source."""
    panel = FitPanel()
    stored: dict[int, dict] = {}
    panel.set_single_fit_restore_provider(lambda ds: stored.get(int(ds.run_number)) if ds else None)

    panel.set_dataset(_dataset(2960))
    panel._single_tab.fit_completed.emit(_fit_result(), None, None, None)
    stored[2960] = panel.get_single_form_state()

    assert panel._single_fit_provenance == "own_slot"
    assert _carry_tag(panel) == ""

    panel.set_dataset(_dataset(2963))

    assert panel._single_fit_provenance == "carried_from_run"
    assert panel._single_fit_carry_source.run_number == 2960
    badge_text = _carry_note(panel)
    assert "2960" in badge_text
    assert "not fitted for this run" in badge_text
    assert _carry_tag(panel) == "seeds from 2960"


@pytest.mark.parametrize(
    ("source_field", "target_field", "field_change"),
    [
        (20.0, 0.0, "20 G → 0 G"),
        (20.0, 30.0, "20 G → 30 G"),
        (20.0, 20.0, None),
        (20.0, 20.0015, None),
        (0.0, 0.0009, None),
        (20.0, None, None),
        (None, 20.0, None),
        (20.0, float("nan"), None),
    ],
)
def test_named_carry_compares_recorded_fields(
    qapp: QApplication,
    source_field: float | None,
    target_field: float | None,
    field_change: str | None,
) -> None:
    panel = FitPanel()
    panel.set_single_fit_restore_provider(lambda ds: None)
    source = _dataset(2960)
    target = _dataset(2963)
    intervening = _dataset(2962)
    for dataset, field in (
        (source, source_field),
        (target, target_field),
        (intervening, target_field),
    ):
        metadata = {"field_state": "TF"}
        if field is not None:
            metadata["field"] = field
        dataset.run = Run(run_number=dataset.run_number, metadata=metadata)

    panel.set_dataset(source)
    tab = panel._single_tab
    tab._set_composite_model(CompositeModel(["LongitudinalFieldKT", "Constant"], operators=["+"]))
    source_state = panel.get_single_form_state()
    background = next(row for row in source_state["parameters"] if row["name"] == "A_bg")
    background.update(value="-20.1", min="-25", max="0", fixed=True, seeded=False)
    tab.restore_state(source_state)
    tab.fit_completed.emit(_fit_result(), None, None, None)
    source_form = {row["name"]: row for row in panel.get_single_form_state()["parameters"]}

    panel.set_dataset(intervening)
    panel.set_dataset(target)

    tag = "seeds from 2960"
    tooltip = "Model carried from run 2960 — not fitted for this run"
    if field_change is not None:
        from_field, to_field = field_change.split(" → ")
        tag += f" · {field_change}"
        tooltip += f". Recorded applied field changed from {from_field} to {to_field}."
    assert _carry_tag(panel) == tag
    assert _carry_note(panel) == tooltip
    target_form = {row["name"]: row for row in panel.get_single_form_state()["parameters"]}
    assert target_form["A_bg"] == source_form["A_bg"]
    if target_field == 30.0:
        assert float(target_form["B_L"]["value"]) == 30.0


def test_badge_clears_when_fit_recorded_for_carried_run(qapp: QApplication) -> None:
    panel = FitPanel()
    panel.set_single_fit_restore_provider(lambda ds: None)

    panel.set_dataset(_dataset(2960))
    panel.set_dataset(_dataset(2963))
    assert _carry_tag(panel) != ""

    panel._single_tab.fit_completed.emit(_fit_result(), None, None, None)

    assert panel._single_fit_provenance == "own_slot"
    assert _carry_tag(panel) == ""


@pytest.mark.parametrize("version", [1, 2])
@pytest.mark.parametrize(
    ("field_node", "sidecar", "numeric_field", "field_change"),
    [
        (None, False, 0.0, ""),
        (None, True, 100.0, " · 20 G → 100 G"),
        (0.0, True, 0.0, " · 20 G → 0 G"),
        (b"unavailable", True, 0.0, ""),
        (float("nan"), True, float("nan"), ""),
    ],
)
def test_nexus_carry_keeps_header_precedence_and_recorded_field_provenance(
    qapp: QApplication,
    tmp_path,
    version: int,
    field_node: bytes | float | None,
    sidecar: bool,
    numeric_field: float,
    field_change: str,
) -> None:
    from asymmetry.core.io import load
    from tests.io.test_nexus_loader import _DANFYSIK_LOG_TEXT, _write_v1_file, _write_v2_file

    source = _dataset(2960)
    source.metadata["field"] = 20.0
    path = tmp_path / "musr0002468.nxs"
    writer = {1: _write_v1_file, 2: _write_v2_file}[version]
    writer(path, field_state="TF", magnetic_field=field_node)
    if sidecar:
        path.with_suffix(".log").write_text(_DANFYSIK_LOG_TEXT)
    target = load(str(path))
    np.testing.assert_equal(target.field, numeric_field)

    panel = FitPanel()
    panel.set_dataset(source)
    panel._single_tab.fit_completed.emit(_fit_result(), None, None, None)
    panel.set_dataset(target)

    assert _carry_tag(panel) == f"seeds from 2960{field_change}"


def test_batch_carry_uses_field_from_the_launch_after_the_pool_changes(qapp: QApplication) -> None:
    from asymmetry.gui.mainwindow import MainWindow

    window = MainWindow()
    panel = window._fit_panel
    first, source, target = (_dataset(run) for run in (2960, 2961, 2962))
    for dataset, field in ((first, 25.0), (source, 20.0), (target, 0.0)):
        dataset.metadata["field"] = field
        window._data_browser.add_dataset(dataset)
    window._on_dataset_selected(first.run_number)
    panel.set_datasets([first, source])
    panel._global_tab._set_composite_model(CompositeModel(["Exponential"]))
    window._on_global_fit_started()
    panel.set_datasets([target])
    source.metadata["field"] = 99.0

    curve = (source.time, source.asymmetry)
    window._on_global_fit_completed(
        {dataset.run_number: (_fit_result(), curve, []) for dataset in (first, source)},
        ParameterSet(),
    )
    panel.set_dataset(target)

    assert _carry_tag(panel) == "seeds from 2961 · 20 G → 0 G"

    window._on_dataset_selected(source.run_number)
    assert panel._single_fit_provenance == "own_slot"
    window._on_dataset_selected(target.run_number)
    assert _carry_tag(panel) == "seeds from 2961 · 20 G → 0 G"


def test_active_successful_batch_member_clears_the_carry_tag(qapp: QApplication) -> None:
    panel = FitPanel()
    source, target = (_dataset(run) for run in (2960, 2961))
    source.metadata["field"] = 20.0
    target.metadata["field"] = 30.0
    panel.set_dataset(source)
    panel._single_tab.fit_completed.emit(_fit_result(), None, None, None)
    panel.set_dataset(target)
    assert _carry_tag(panel) == "seeds from 2960 · 20 G → 30 G"

    amplitude = panel._single_tab._param_table.item(0, 1)
    amplitude.setText("0.711")
    panel._tabs.setCurrentWidget(panel._global_tab)
    panel._global_tab._set_composite_model(CompositeModel(["Exponential"]))
    panel.register_global_fit_results({2961: (_fit_result(), None, [])}, {2961: 30.0})
    assert float(panel._single_tab._param_table.item(0, 1).text()) == pytest.approx(0.2)

    panel._tabs.setCurrentWidget(panel._single_tab)

    assert _carry_tag(panel) == ""
    assert panel._single_fit_provenance == "own_slot"
    assert float(panel._single_tab._param_table.item(0, 1).text()) == pytest.approx(0.2)


def test_active_successful_batch_member_keeps_the_single_snapshot_for_another_domain(
    qapp: QApplication,
) -> None:
    panel = FitPanel()
    dataset = _dataset(2960)
    panel.set_single_fit_restore_provider(lambda _ds: {})
    panel.set_dataset(dataset)
    panel._single_tab._set_composite_model(CompositeModel(["Gaussian"]))
    panel._tabs.setCurrentWidget(panel._global_tab)

    panel.set_domain("frequency")
    panel.set_dataset(dataset)
    panel.register_global_fit_results({2960: (_fit_result(), None, [])}, {2960: 20.0})
    panel.set_domain("time")
    panel.set_dataset(dataset)
    panel._tabs.setCurrentWidget(panel._single_tab)

    assert panel._single_tab._composite_model.component_names == ["Gaussian"]


def _edit_browser_field(browser, run_number, value):
    row = next(
        row
        for row in range(browser._table.rowCount())
        if browser._table.item(row, 0).data(browser._GROUP_ROLE) == run_number
    )
    browser._table.item(row, 3).setText(value)


def test_editing_the_active_browser_field_refreshes_the_carry_tag(qapp: QApplication) -> None:
    from asymmetry.gui.mainwindow import MainWindow

    window = MainWindow()
    panel = window._fit_panel
    browser = window._data_browser
    source, target = (_dataset(run) for run in (2960, 2961))
    for dataset, field in ((source, 20.0), (target, 30.0)):
        dataset.metadata["field"] = field
        browser.add_dataset(dataset)
    window._on_dataset_selected(source.run_number)
    panel._single_tab.fit_completed.emit(_fit_result(), (source.time, source.asymmetry), [], None)
    window._on_dataset_selected(target.run_number)
    assert _carry_tag(panel) == "seeds from 2960 · 20 G → 30 G"

    _edit_browser_field(browser, target.run_number, "20")

    assert target.metadata["field"] == 20.0
    assert _carry_tag(panel) == "seeds from 2960"
    assert "Recorded applied field changed" not in _carry_note(panel)


@pytest.mark.parametrize("launch_field", [None, 0.0, 20.0])
def test_single_fit_records_the_same_field_at_launch_for_slot_and_carry(
    qapp: QApplication, monkeypatch, launch_field
) -> None:
    from asymmetry.core.representation import RepresentationType
    from asymmetry.gui.mainwindow import MainWindow
    from asymmetry.gui.panels.fit import single_tab as single_tab_module

    window = MainWindow()
    panel = window._fit_panel
    tab = panel._single_tab
    browser = window._data_browser
    source, target = (_dataset(run) for run in (2960, 2961))
    for dataset, field in ((source, launch_field), (target, 30.0)):
        dataset.metadata["field"] = field
        browser.add_dataset(dataset)
    window._on_dataset_selected(source.run_number)
    tab._set_composite_model(CompositeModel(["Exponential"]))
    callbacks = []

    def hold_completion(_tab, _fit, *, on_finished, on_error, on_cancelled):
        callbacks.append(on_finished)

    monkeypatch.setattr(single_tab_module, "_start_fit_call", hold_completion)
    bound = panel.single_dataset()
    tab._run_fit()
    assert len(callbacks) == 1
    _edit_browser_field(browser, source.run_number, "99")
    assert window._single_fit_dataset(source) is panel.single_dataset() is bound
    assert bound.metadata["field"] == 99.0

    result = _fit_result()
    result.parameters = tab._parameter_set_from_table()
    callbacks.pop()(result)
    window._on_dataset_selected(target.run_number)
    rep = window._project_model.representation(
        source.run_number, RepresentationType.TIME_FB_ASYMMETRY
    )

    assert rep.fit.result["producing_field_gauss"] == launch_field
    tag = "seeds from 2960"
    if launch_field is not None:
        tag += f" · {launch_field:g} G → 30 G"
    assert _carry_tag(panel) == tag


def test_no_fit_yet_falls_back_to_last_displayed_carry(qapp: QApplication) -> None:
    """D5 TEST 7: with nothing fitted anywhere in the session yet, a refresh
    falls back to today's last-*displayed* carry-forward (unchanged
    behaviour) rather than refusing to show anything.
    """
    panel = FitPanel()
    panel.set_single_fit_restore_provider(lambda ds: None)

    panel.set_dataset(_dataset(2960))  # first-ever run: untouched default, no badge
    panel.set_dataset(_dataset(2963))  # unseen, no fit exists yet -> carries from 2960

    assert panel._single_fit_provenance == "carried_from_run"
    assert panel._single_fit_carry_source.run_number == 2960


def test_protected_single_fit_survives_a_different_model_fit_elsewhere(
    qapp: QApplication,
) -> None:
    """D5 TEST 1: run A fitted; fit a different model on run B; select A ->
    A's own fitted state (its model) is intact, not refreshed onto B's model.
    """
    panel = FitPanel()
    stored: dict[int, dict] = {}
    panel.set_single_fit_restore_provider(lambda ds: stored.get(int(ds.run_number)) if ds else None)

    a_model = CompositeModel(["Gaussian", "Constant"], operators=["+"])
    panel.set_dataset(_dataset(3001))
    panel._single_tab._set_composite_model(a_model)
    panel._single_tab.fit_completed.emit(_fit_result(), None, None, None)
    stored[3001] = panel.get_single_form_state()
    assert panel._single_fit_provenance == "own_slot"

    b_model = CompositeModel(["Exponential", "Exponential", "Constant"], operators=["+", "+"])
    panel.set_dataset(_dataset(3002))
    panel._single_tab._set_composite_model(b_model)
    panel._single_tab.fit_completed.emit(_fit_result(), None, None, None)
    stored[3002] = panel.get_single_form_state()

    panel.set_dataset(_dataset(3001))

    assert panel._single_fit_provenance == "own_slot"
    assert panel._single_tab._composite_model.component_names == a_model.component_names


def test_protected_batch_member_survives_a_different_single_fit_elsewhere(
    qapp: QApplication,
) -> None:
    """D5 TEST 2: a batch/global write-back protects its member runs exactly
    like a single fit -- this is the "pointer slot" path (batch members carry
    a real result but never a ``ui_state`` of their own; the persisted-slot
    reconstruction that makes this possible lives in
    ``MainWindow._single_fit_restore_payload`` /
    ``FitPanel.build_single_fit_payload_from_slot``, exercised for real in
    ``tests/gui/test_fit_slot_orchestration.py``). Here the panel's own
    batch-write-back cache (``register_global_fit_results`` writes exactly
    the state shape a reconstructed slot would) stands in for the persisted
    project-model slot a real mediator would return.
    """
    panel = FitPanel()
    stored: dict[int, dict] = {}
    panel.set_single_fit_restore_provider(lambda ds: stored.get(int(ds.run_number)) if ds else None)

    batch_model = CompositeModel(["Gaussian", "Constant"], operators=["+"])
    panel._global_tab._set_composite_model(batch_model)
    panel.register_global_fit_results(
        {
            1: (_fit_result(), None, []),
            2: (_fit_result(), None, []),
        }
    )
    stored[1] = panel._single_state_by_run[1]
    stored[2] = panel._single_state_by_run[2]

    other_model = CompositeModel(["Exponential", "Exponential", "Constant"], operators=["+", "+"])
    panel.set_dataset(_dataset(3))
    panel._single_tab._set_composite_model(other_model)
    panel._single_tab.fit_completed.emit(_fit_result(), None, None, None)

    panel.set_dataset(_dataset(1))

    assert panel._single_fit_provenance == "own_slot"
    assert panel._single_tab._composite_model.component_names == batch_model.component_names


def test_refresh_replaces_stale_cached_carry_with_latest_fitted_function(
    qapp: QApplication,
) -> None:
    """D5 TEST 4: viewing an unfit run C caches a carried form; fitting an
    improved model on D and re-selecting C must show D's function (the stale
    cached carry is replaced), name D in the badge, and clear the result label
    -- not resurrect the earlier, now-stale carry.
    """
    panel = FitPanel()
    panel.set_single_fit_restore_provider(lambda ds: None)

    panel.set_dataset(_dataset(4001))  # first-ever run: untouched default
    panel.set_dataset(_dataset(4002))  # C: unseen, no fit yet -> carries from 4001
    assert panel._single_fit_carry_source.run_number == 4001

    d_model = CompositeModel(["Gaussian", "Constant"], operators=["+"])
    panel.set_dataset(_dataset(4003))  # D
    panel._single_tab._set_composite_model(d_model)
    panel._single_tab.fit_completed.emit(_fit_result(), None, None, None)

    panel.set_dataset(_dataset(4002))  # revisit C

    assert panel._single_fit_provenance == "carried_from_run"
    assert panel._single_fit_carry_source.run_number == 4003
    assert panel._single_tab._composite_model.component_names == d_model.component_names
    assert panel._single_tab._results_card.content_html() == "No fit performed yet"
    badge_text = _carry_note(panel)
    assert "4003" in badge_text


def test_hand_edited_unfit_form_is_refreshable_by_design(qapp: QApplication) -> None:
    """D5 TEST 5: editing a run's model without fitting it does not protect it
    -- D5 deliberately has no dirty tracking; the protection trigger is "did
    you commit by fitting", so navigating away and a fit landing elsewhere
    means this run refreshes on return, same as any other unfit run.
    """
    panel = FitPanel()
    panel.set_single_fit_restore_provider(lambda ds: None)

    panel.set_dataset(_dataset(5001))  # first-ever run
    panel.set_dataset(_dataset(5002))  # E: unseen
    hand_edited_model = CompositeModel(["Gaussian", "Constant"], operators=["+"])
    panel._single_tab._set_composite_model(hand_edited_model)  # hand-edited, never fit

    d_model = CompositeModel(["Exponential", "Exponential", "Constant"], operators=["+", "+"])
    panel.set_dataset(_dataset(5003))  # navigate away
    panel._single_tab._set_composite_model(d_model)
    panel._single_tab.fit_completed.emit(_fit_result(), None, None, None)  # fit elsewhere

    panel.set_dataset(_dataset(5002))  # return to E

    assert panel._single_fit_provenance == "carried_from_run"  # refreshed, not protected
    assert panel._single_tab._composite_model.component_names == d_model.component_names


def test_reload_of_own_slot_shows_no_badge(qapp: QApplication) -> None:
    """A form restored from its own persisted slot must not be badged."""
    panel = FitPanel()
    stored = {2960: {"composite_model": None, "parameters": [], "result_html": "fit"}}
    panel.set_single_fit_restore_provider(lambda ds: stored.get(int(ds.run_number)) if ds else None)

    panel.set_dataset(_dataset(2960))

    assert panel._single_fit_provenance == "own_slot"
    assert _carry_tag(panel) == ""


def test_protected_across_reload_with_no_session_cache(qapp: QApplication) -> None:
    """D5 TEST 3: fit run A, "save + reload" (a fresh panel with no session
    cache but a mediator that still resolves A's persisted slot), fit a new
    model on B, select A -> A's fitted state is restored via the mediator/slot
    path alone -- ``_single_state_by_run`` is never consulted for protection.
    """
    a_model = CompositeModel(["Gaussian", "Constant"], operators=["+"])
    persisted = {
        6001: {
            "model_name": "Composite",
            "composite_model": a_model.to_dict(),
            "parameters": [],
            "result_html": "fit",
        }
    }

    # Fresh panel simulating a just-reloaded project: no run has ever been
    # shown, so ``_single_state_by_run`` starts empty; the mediator alone
    # supplies A's persisted state.
    panel = FitPanel()
    panel.set_single_fit_restore_provider(
        lambda ds: persisted.get(int(ds.run_number)) if ds else None
    )
    assert panel._single_state_by_run == {}

    b_model = CompositeModel(["Exponential", "Exponential", "Constant"], operators=["+", "+"])
    panel.set_dataset(_dataset(6002))
    panel._single_tab._set_composite_model(b_model)
    panel._single_tab.fit_completed.emit(_fit_result(), None, None, None)

    panel.set_dataset(_dataset(6001))

    assert panel._single_fit_provenance == "own_slot"
    assert panel._single_tab._composite_model.component_names == a_model.component_names


def test_representation_default_shows_no_badge(qapp: QApplication) -> None:
    """An explicitly-blanked unfit projection is not "carried" -- no badge."""
    panel = FitPanel()
    panel.set_single_fit_restore_provider(lambda ds: {})

    panel.set_dataset(_dataset(2960))

    assert panel._single_fit_provenance == "representation_default"
    assert _carry_tag(panel) == ""


@pytest.mark.parametrize(
    ("source", "field", "expected", "expected_source"),
    [
        ("user", 5.0, 5.0, "user"),
        ("user", 0.0, 0.0, "user"),
        (None, 5.0, 5.0, "saved_project"),
        (None, 0.0, None, "unrecorded"),
    ],
)
def test_browser_field_edit_survives_project_reload(
    qapp: QApplication, tmp_path, source, field, expected, expected_source
):
    from asymmetry.core.io import load
    from asymmetry.core.project.schema import load_project, save_project
    from asymmetry.gui.mainwindow import MainWindow
    from asymmetry.gui.utils.run_metadata import recorded_field_gauss
    from tests.io.test_nexus_loader import _write_v2_file

    run_path = tmp_path / "musr0002468.nxs"
    _write_v2_file(run_path, magnetic_field=None)
    dataset = load(str(run_path))
    window = MainWindow()
    browser = window._data_browser
    browser.add_dataset(dataset)
    browser._table.item(0, 3).setText(str(int(field)))
    assert recorded_field_gauss(dataset) == field

    path = tmp_path / "field.asymp"
    state = window.collect_project_state()
    if source is None:
        del state["datasets"][0]["metadata_overrides"]["field_source"]
    save_project(state, path)
    reopened = MainWindow()
    reopened.restore_project_state(load_project(path), str(path))
    restored = reopened._data_browser.get_dataset(dataset.run_number)

    assert recorded_field_gauss(restored) == expected
    for metadata in (restored.metadata, restored.run.metadata):
        assert metadata["field_source"] == expected_source


def test_accepted_comment_field_replaces_unknown_source(qapp: QApplication, tmp_path):
    from asymmetry.core.io import load
    from asymmetry.gui.mainwindow import MainWindow
    from asymmetry.gui.utils.run_metadata import recorded_field_gauss
    from tests.io.test_psi_loader import _write_psi_bin

    path = tmp_path / "run2468.bin"
    _write_psi_bin(path, field=b"", title=b"LF 32G Bz")
    dataset = load(str(path))

    window = MainWindow()
    assert window._maybe_apply_comment_field(dataset, str(path), apply_to_all=True) == "yes_to_all"
    assert recorded_field_gauss(dataset) == 32.0
    assert dataset.metadata["field_source"] == dataset.run.metadata["field_source"] == "comment"

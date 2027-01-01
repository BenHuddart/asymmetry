"""Tests for the MainWindow global-fit *studies* registry (Phase 2).

Covers the registry that replaced the trend panel's single-slot
``last_cross_group_fit``: create/update, project round-trip, legacy migration,
staleness, and off-thread Refit.
"""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

pytestmark = [pytest.mark.gui]

pyside6 = pytest.importorskip("PySide6")
from PySide6.QtWidgets import QApplication, QMessageBox  # type: ignore  # noqa: E402

from asymmetry.core import computation  # noqa: E402
from asymmetry.core.fitting.axis_transforms import AxisTransform  # noqa: E402
from asymmetry.core.fitting.parameter_models import (  # noqa: E402
    CrossGroupFitResult,
    ParameterCompositeModel,
    ParameterGroupData,
)
from asymmetry.core.fitting.parameters import Parameter, ParameterSet  # noqa: E402
from asymmetry.core.project import CURRENT_SCHEMA_VERSION  # noqa: E402
from asymmetry.core.representation.global_fit_study import (  # noqa: E402
    compute_group_input_digest,
)
from asymmetry.gui.mainwindow import MainWindow  # noqa: E402
from tests._qt_helpers import wait_for  # noqa: E402


@pytest.fixture
def mainwindow(qapp: QApplication) -> MainWindow:
    return MainWindow()


# ── synthetic builders ──────────────────────────────────────────────────────


def _groups(param: str = "A", *, scale: float = 1.0) -> list[ParameterGroupData]:
    return [
        ParameterGroupData(
            group_id="g0",
            group_name="G0",
            x=np.array([100.0, 200.0, 300.0], dtype=float),
            y=np.array([0.20, 0.15, 0.10], dtype=float) * scale,
            yerr=np.array([0.01, 0.01, 0.01], dtype=float),
            group_variable_value=10.0,
        ),
        ParameterGroupData(
            group_id="g1",
            group_name="G1",
            x=np.array([100.0, 200.0, 300.0], dtype=float),
            y=np.array([0.22, 0.16, 0.11], dtype=float) * scale,
            yerr=np.array([0.01, 0.01, 0.01], dtype=float),
            group_variable_value=20.0,
        ),
    ]


def _result() -> CrossGroupFitResult:
    return CrossGroupFitResult(
        success=True,
        chi_squared=2.0,
        reduced_chi_squared=1.0,
        global_parameters=ParameterSet([Parameter("m", value=-0.0005), Parameter("b", value=0.25)]),
        local_parameters={"g0": ParameterSet(), "g1": ParameterSet()},
        fixed_parameters=ParameterSet(),
        computation_revision=computation.COMPUTATION_REVISION,
    )


def _config(param: str = "A") -> dict:
    return {
        "model": ParameterCompositeModel(["Linear"]).to_dict(),
        "fit_x_min": None,
        "fit_x_max": None,
        "parameter_rows": [
            {"name": "m", "initial": -0.0005, "min": -1.0, "max": 1.0, "type": "Global"},
            {"name": "b", "initial": 0.25, "min": -1.0, "max": 1.0, "type": "Global"},
        ],
        "error_mode": "column",
        "error_value": None,
        "windows": None,
        "use_x_errors": False,
    }


def _output(param: str, x_key: str, groups: list[ParameterGroupData]) -> SimpleNamespace:
    return SimpleNamespace(
        fit_result=_result(),
        model=ParameterCompositeModel(["Linear"]),
        x_key=x_key,
        fit_x_min=float("nan"),
        fit_x_max=float("nan"),
        axis_transforms=(AxisTransform(), AxisTransform()),
        x_label="B (G)",
        x_fold_deg=None,
        config=_config(param),
    )


def _wait_idle(window: MainWindow, timeout_s: float = 10.0) -> None:
    win = window._global_parameter_fit_window
    if win is None:
        return
    wait_for(
        lambda: not win._fit_curve_compute_active,
        QApplication.instance(),
        timeout_s=timeout_s,
    )


# ── tests ────────────────────────────────────────────────────────────────────


def test_two_studies_persist(mainwindow: MainWindow) -> None:
    g_a = _groups("A")
    g_b = _groups("D_2D")
    mainwindow._on_cross_group_fit_completed("A", g_a, _output("A", "field", g_a))
    mainwindow._on_cross_group_fit_completed("D_2D", g_b, _output("D_2D", "field", g_b))
    _wait_idle(mainwindow)

    assert len(mainwindow._global_fit_studies) == 2
    ids = list(mainwindow._global_fit_studies)
    id_a = mainwindow._cross_group_batch_id("A", "field", g_a)
    id_b = mainwindow._cross_group_batch_id("D_2D", "field", g_b)
    assert set(ids) == {id_a, id_b}

    # The most-recently-created study (D_2D) is the one shown.
    assert mainwindow._global_parameter_fit_window.batch_id() == id_b

    state = mainwindow.collect_project_state()
    assert state["schema_version"] == CURRENT_SCHEMA_VERSION
    assert len(state["global_fit_studies"]) == 2

    restored = MainWindow()
    restored.restore_project_state(state, "")
    _wait_idle(restored)

    assert len(restored._global_fit_studies) == 2
    assert set(restored._global_fit_studies) == {id_a, id_b}
    # Both studies carry a readable name and their x-label.
    names = {s.name for s in restored._global_fit_studies.values()}
    assert any("A vs" in n for n in names)


def _project_with_two_studies(window: MainWindow) -> dict:
    for name in ("A", "D_2D"):
        groups = _groups(name)
        window._on_cross_group_fit_completed(name, groups, _output(name, "field", groups))
    _wait_idle(window)
    older, newer = window._global_fit_studies.values()
    older.updated, newer.updated = "2026-01-02T00:00:00", "2026-01-01T00:00:00"
    return window.collect_project_state()


def test_opening_a_project_shows_only_the_main_window(mainwindow: MainWindow) -> None:
    state = _project_with_two_studies(mainwindow)
    restored = MainWindow()
    restored.show()

    restored.restore_project_state(state, "")
    QApplication.processEvents()

    assert restored._global_parameter_fit_window is None
    assert restored._joint_fit_window is None
    assert restored._global_parameter_fit_action.isEnabled()


def test_every_study_opens_from_its_submenu_after_loading(mainwindow: MainWindow) -> None:
    state = _project_with_two_studies(mainwindow)
    for index, study_id in enumerate(mainwindow._global_fit_studies):
        restored = MainWindow()
        restored.restore_project_state(state, "")

        restored._global_fit_studies_menu.actions()[index].trigger()

        assert restored._global_parameter_fit_window.isVisible()
        assert restored._global_parameter_fit_window.batch_id() == study_id
        _wait_idle(restored)


def test_show_window_opens_the_latest_study_after_loading(mainwindow: MainWindow) -> None:
    state = _project_with_two_studies(mainwindow)
    latest = next(iter(mainwindow._global_fit_studies))
    restored = MainWindow()
    restored.restore_project_state(state, "")

    show_window = restored._global_fit_studies_menu.actions()[-1]
    assert show_window.text() == "Show window"
    show_window.trigger()

    assert restored._global_parameter_fit_window.isVisible()
    assert restored._global_parameter_fit_window.batch_id() == latest
    _wait_idle(restored)


def test_display_settings_survive_a_save_with_the_window_unopened(mainwindow: MainWindow) -> None:
    groups = _groups("A")
    mainwindow._on_cross_group_fit_completed("A", groups, _output("A", "field", groups))
    mainwindow._global_parameter_fit_window._local_log_x_check.setChecked(True)
    mainwindow._global_parameter_fit_window._fit_columns_combo.setCurrentText("3")
    _wait_idle(mainwindow)
    state = mainwindow.collect_project_state()

    unopened = MainWindow()
    unopened.restore_project_state(state, "")
    resaved = unopened.collect_project_state()
    assert (
        resaved["global_parameter_fit_window_state"] == state["global_parameter_fit_window_state"]
    )

    reopened = MainWindow()
    reopened.restore_project_state(resaved, "")
    reopened._on_global_parameter_fit()
    window = reopened._global_parameter_fit_window
    assert window._local_log_x_check.isChecked()
    assert window._fit_columns_combo.currentText() == "3"
    _wait_idle(reopened)


def test_display_settings_are_kept_with_no_studies_left(mainwindow: MainWindow) -> None:
    state = _project_with_two_studies(mainwindow)
    state["global_fit_studies"] = []
    settings = state["global_parameter_fit_window_state"]
    settings["local_log_x"] = True
    restored = MainWindow()

    restored.restore_project_state(state, "")

    assert restored.collect_project_state()["global_parameter_fit_window_state"] == settings


def test_submenu_marks_a_study_stale_before_the_window_is_opened(
    mainwindow: MainWindow, monkeypatch
) -> None:
    state = _project_with_two_studies(mainwindow)
    restored = MainWindow()
    monkeypatch.setattr(restored, "_study_staleness", lambda study: (False, ""))
    restored.restore_project_state(state, "")
    monkeypatch.setattr(restored, "_study_staleness", lambda study: (True, "trend data changed"))

    restored._refresh_global_fit_study_staleness()

    studies = restored._global_fit_studies_menu.actions()[:2]
    assert all(action.text().endswith(" (stale)") for action in studies)


def test_another_project_does_not_inherit_the_window_settings(mainwindow: MainWindow) -> None:
    empty = MainWindow().collect_project_state()
    state = _project_with_two_studies(mainwindow)
    window = MainWindow()
    window.restore_project_state(state, "")

    window.restore_project_state(empty, "")

    assert window.collect_project_state()["global_parameter_fit_window_state"] is None
    assert not window._global_parameter_fit_action.isEnabled()


def test_rerun_same_fit_updates_study_in_place(mainwindow: MainWindow) -> None:
    g = _groups("A")
    mainwindow._on_cross_group_fit_completed("A", g, _output("A", "field", g))
    _wait_idle(mainwindow)
    study_id = mainwindow._cross_group_batch_id("A", "field", g)
    study = mainwindow._global_fit_studies[study_id]
    # User renames the study.
    study.name = "My renamed study"
    original_created = study.created

    # Re-run the same fit (same parameter/x/groups → same id).
    mainwindow._on_cross_group_fit_completed("A", g, _output("A", "field", g))
    _wait_idle(mainwindow)

    assert len(mainwindow._global_fit_studies) == 1
    updated = mainwindow._global_fit_studies[study_id]
    assert updated.name == "My renamed study"  # preserved
    assert updated.created == original_created  # preserved
    assert updated.updated >= original_created  # refreshed (monotonic)


def test_default_name_collision_suffixed_for_new_study(mainwindow: MainWindow) -> None:
    # Two distinct studies whose default name "A vs ..." would collide: the
    # second gets a " (2)" suffix (they differ by group set → different ids).
    g_a = _groups("A")
    g_a2 = [
        ParameterGroupData(
            group_id="g2",
            group_name="G2",
            x=np.array([100.0, 200.0, 300.0], dtype=float),
            y=np.array([0.2, 0.15, 0.1], dtype=float),
            yerr=np.array([0.01, 0.01, 0.01], dtype=float),
            group_variable_value=30.0,
        ),
        _groups("A")[0],
    ]
    mainwindow._on_cross_group_fit_completed("A", g_a, _output("A", "field", g_a))
    mainwindow._on_cross_group_fit_completed("A", g_a2, _output("A", "field", g_a2))
    _wait_idle(mainwindow)
    names = [s.name for s in mainwindow._global_fit_studies.values()]
    assert len(names) == 2
    assert names[0] != names[1]
    assert any(n.endswith("(2)") for n in names)


def test_legacy_project_migrates_to_one_study(mainwindow: MainWindow) -> None:
    # Hand-build a v12 project whose panel state carries the legacy single-slot
    # ``last_cross_group_fit`` payload (the on-disk serialized shape).
    groups_payload = [
        {
            "group_id": "g0",
            "group_name": "G0",
            "x": [100.0, 200.0, 300.0],
            "y": [0.2, 0.15, 0.1],
            "yerr": [0.01, 0.01, 0.01],
            "group_variable_value": 10.0,
        },
        {
            "group_id": "g1",
            "group_name": "G1",
            "x": [100.0, 200.0, 300.0],
            "y": [0.22, 0.16, 0.11],
            "yerr": [0.01, 0.01, 0.01],
            "group_variable_value": 20.0,
        },
    ]
    legacy_fit = {
        "parameter_name": "Lambda",
        "x_key": "field",
        "fit_x_min": None,
        "fit_x_max": None,
        "config": {"config_key": "Lambda::field::g0|g1"},
        "config_key": "Lambda::field::g0|g1",
        "groups": groups_payload,
        "model": ParameterCompositeModel(["Linear"]).to_dict(),
        "fit_result": {
            "success": True,
            "chi_squared": 2.0,
            "reduced_chi_squared": 1.0,
            "message": "",
            "global_parameters": [
                {"name": "m", "value": -0.0005, "min": -1, "max": 1, "fixed": False}
            ],
            "global_uncertainties": {"m": 1e-5},
            "local_parameters": {"g0": [], "g1": []},
            "fixed_parameters": [],
            "local_uncertainties": {},
        },
    }

    base = mainwindow.collect_project_state()
    base["schema_version"] = 12
    base.pop("global_fit_studies", None)
    base.pop("view_modes_state")
    fp_state = dict(base.get("fit_parameters_state") or {})
    fp_state["last_cross_group_fit"] = legacy_fit
    base["fit_parameters_state"] = fp_state

    restored = MainWindow()
    restored.restore_project_state(base, "")
    _wait_idle(restored)

    assert len(restored._global_fit_studies) == 1
    study = next(iter(restored._global_fit_studies.values()))
    assert study.parameter_name == "Lambda"
    assert study.x_key == "field"
    assert len(study.groups) == 2
    restored._on_global_parameter_fit()
    assert restored._global_parameter_fit_window.batch_id() == study.study_id


def test_exclusion_flips_study_stale_and_refit_clears_it(mainwindow: MainWindow) -> None:
    g = _groups("A")
    mainwindow._on_cross_group_fit_completed("A", g, _output("A", "field", g))
    _wait_idle(mainwindow)
    study_id = mainwindow._cross_group_batch_id("A", "field", g)
    study = mainwindow._global_fit_studies[study_id]

    # Fresh study over the same groups is not stale.
    live_groups = _groups("A")

    def _assemble(param, x_key, group_ids, **_kwargs):
        return list(live_groups)

    mainwindow._fit_parameters_panel.assemble_cross_group_groups = _assemble  # type: ignore
    # Swapping the assembly stub is a data-input change from the cache's point of
    # view; bump the revision so the swapped assembly is consulted.
    mainwindow._fit_parameters_panel._bump_data_revision()
    stale, reason = mainwindow._study_staleness(study)
    assert not stale

    # Simulate an exclusion: the live rows now differ (one group's data shifts),
    # so the digest no longer matches the stored snapshot.
    shifted = _groups("A", scale=1.5)

    def _assemble_shifted(param, x_key, group_ids, **_kwargs):
        return list(shifted)

    mainwindow._fit_parameters_panel.assemble_cross_group_groups = _assemble_shifted  # type: ignore
    # A real exclusion routes through the panel and bumps its data revision, which
    # invalidates the per-study staleness cache; mirror that here.
    mainwindow._fit_parameters_panel._bump_data_revision()
    stale, reason = mainwindow._study_staleness(study)
    assert stale
    assert compute_group_input_digest(shifted) != study.input_digest

    # Refit re-runs against the current (shifted) data off-thread and clears it.
    shifted_digest = compute_group_input_digest(shifted)
    mainwindow._on_global_fit_refit_requested(study_id)
    wait_for(
        lambda: mainwindow._global_fit_studies[study_id].input_digest == shifted_digest,
        QApplication.instance(),
        timeout_s=15.0,
    )
    _wait_idle(mainwindow)

    updated = mainwindow._global_fit_studies[study_id]
    assert compute_group_input_digest(shifted) == updated.input_digest
    stale, reason = mainwindow._study_staleness(updated)
    assert not stale


def test_refit_done_persists_healed_config_not_stale_one(mainwindow: MainWindow) -> None:
    """WP-C: _on_global_fit_refit_done must save the config the run actually
    used (run.config, healed by run_cross_group_fit_from_config against the
    model's current param_names), not the stale study.config that was passed
    in to request the refit. Drives the handler directly with a stub run
    object so it does not depend on a real fit executing off-thread."""
    from asymmetry.core.representation import RepresentationType

    mainwindow._active_representation_type = lambda: RepresentationType.TIME_FB_ASYMMETRY
    g = _groups("A")
    mainwindow._on_cross_group_fit_completed("A", g, _output("A", "field", g))
    _wait_idle(mainwindow)
    study_id = mainwindow._cross_group_batch_id("A", "field", g)
    study = mainwindow._global_fit_studies[study_id]

    # The study's stored config is corrupted/stale (as it would be after an
    # edit-fit bug): still Linear's "m"/"b" rows.
    assert {row["name"] for row in study.config["parameter_rows"]} == {"m", "b"}

    # A healed config, as run_cross_group_fit_from_config would return after
    # classifying roles from a NEW Arrhenius model: "m"/"b" dropped, "a"/"Ea"
    # added as Global with model defaults.
    healed_config = dict(study.config)
    healed_config["model"] = ParameterCompositeModel(["Arrhenius"], []).to_dict()
    healed_config["parameter_rows"] = [
        {"name": "a", "initial": 1.0, "min": -float("inf"), "max": float("inf"), "type": "Global"},
        {"name": "Ea", "initial": 1.0, "min": -float("inf"), "max": float("inf"), "type": "Global"},
    ]

    stub_run = SimpleNamespace(
        model=ParameterCompositeModel(["Arrhenius"], []),
        result=CrossGroupFitResult(
            success=True,
            chi_squared=1.0,
            reduced_chi_squared=1.0,
            global_parameters=ParameterSet([Parameter("a", 1.0), Parameter("Ea", 1.0)]),
        ),
        fitted_groups=g,
        fit_x_min=float("nan"),
        fit_x_max=float("nan"),
        config=healed_config,
    )

    mainwindow._on_global_fit_refit_done(
        study_id, stub_run, (AxisTransform(), AxisTransform()), None
    )
    _wait_idle(mainwindow)

    updated = mainwindow._global_fit_studies[study_id]
    assert updated.config["model"]["component_names"] == ["Arrhenius"]
    persisted_names = {row["name"] for row in updated.config["parameter_rows"]}
    assert persisted_names == {"a", "Ea"}

    recorded = mainwindow._project_model.batch(study_id)
    assert recorded is not None
    assert (
        recorded.results_by_run[recorded.member_run_numbers[0]]["parameter_sources"]["a"][
            "component"
        ]
        == "Arrhenius"
    )


def test_deleted_source_series_marks_stale_and_disables_refit(
    mainwindow: MainWindow, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Silence the modal warning that Refit raises when the source is gone (a
    # blocking exec() would hang the headless test).
    monkeypatch.setattr(QMessageBox, "warning", lambda *a, **k: QMessageBox.StandardButton.Ok)
    g = _groups("A")
    mainwindow._on_cross_group_fit_completed("A", g, _output("A", "field", g))
    _wait_idle(mainwindow)
    study_id = mainwindow._cross_group_batch_id("A", "field", g)
    study = mainwindow._global_fit_studies[study_id]

    def _assemble_missing(param, x_key, group_ids, **_kwargs):
        return None  # a source series was deleted

    mainwindow._fit_parameters_panel.assemble_cross_group_groups = _assemble_missing  # type: ignore
    stale, reason = mainwindow._study_staleness(study)
    assert stale
    assert reason == "source series missing"

    # Displaying it disables the Refit button.
    mainwindow._display_global_fit_study(study_id)
    _wait_idle(mainwindow)
    window = mainwindow._global_parameter_fit_window
    assert window is not None
    assert window._stale_banner.isVisible()
    assert not window._refit_btn.isEnabled()

    # Refit is a no-op warning path (no study change) when the source is gone.
    mainwindow._on_global_fit_refit_requested(study_id)
    assert mainwindow._global_fit_studies[study_id] is study


# ── Phase 3 sidebar handlers: rename / duplicate / delete ────────────────────


def test_rename_updates_name_and_menu(mainwindow: MainWindow) -> None:
    g = _groups("A")
    mainwindow._on_cross_group_fit_completed("A", g, _output("A", "field", g))
    _wait_idle(mainwindow)
    study_id = mainwindow._cross_group_batch_id("A", "field", g)

    mainwindow._on_global_fit_study_rename_requested(study_id, "My study")
    assert mainwindow._global_fit_studies[study_id].name == "My study"
    # The window title reflects the new name.
    window = mainwindow._global_parameter_fit_window
    assert window is not None
    assert "My study" in window.windowTitle()
    # The sidebar carries the new name too.
    entries = mainwindow._global_fit_sidebar_entries()
    assert any(entry.name == "My study" for entry in entries)


def test_duplicate_creates_suffixed_id_marked_stale(mainwindow: MainWindow) -> None:
    g = _groups("A")
    mainwindow._on_cross_group_fit_completed("A", g, _output("A", "field", g))
    _wait_idle(mainwindow)
    study_id = mainwindow._cross_group_batch_id("A", "field", g)

    mainwindow._on_global_fit_study_duplicate_requested(study_id)
    _wait_idle(mainwindow)

    copy_id = f"{study_id}-copy"
    assert copy_id in mainwindow._global_fit_studies
    assert copy_id != study_id
    copy = mainwindow._global_fit_studies[copy_id]
    assert "(copy)" in copy.name
    # The copy's digest is deliberately mismatched so it reads as stale.
    assert copy.input_digest == "duplicated"
    # The copy is displayed and its banner is up.
    window = mainwindow._global_parameter_fit_window
    assert window is not None
    assert window.batch_id() == copy_id
    assert window._stale_banner.isVisible()


def test_duplicate_twice_avoids_id_collision(mainwindow: MainWindow) -> None:
    g = _groups("A")
    mainwindow._on_cross_group_fit_completed("A", g, _output("A", "field", g))
    _wait_idle(mainwindow)
    study_id = mainwindow._cross_group_batch_id("A", "field", g)

    mainwindow._on_global_fit_study_duplicate_requested(study_id)
    _wait_idle(mainwindow)
    mainwindow._on_global_fit_study_duplicate_requested(study_id)
    _wait_idle(mainwindow)

    assert f"{study_id}-copy" in mainwindow._global_fit_studies
    assert f"{study_id}-copy2" in mainwindow._global_fit_studies


def test_delete_displays_remaining_study(mainwindow: MainWindow) -> None:
    g_a = _groups("A")
    g_b = _groups("D_2D")
    mainwindow._on_cross_group_fit_completed("A", g_a, _output("A", "field", g_a))
    mainwindow._on_cross_group_fit_completed("D_2D", g_b, _output("D_2D", "field", g_b))
    _wait_idle(mainwindow)
    id_a = mainwindow._cross_group_batch_id("A", "field", g_a)
    id_b = mainwindow._cross_group_batch_id("D_2D", "field", g_b)

    # Delete the displayed study (id_b, the most recent) → id_a displayed.
    mainwindow._on_global_fit_study_delete_requested(id_b)
    _wait_idle(mainwindow)
    assert id_b not in mainwindow._global_fit_studies
    assert id_a in mainwindow._global_fit_studies
    window = mainwindow._global_parameter_fit_window
    assert window is not None
    assert window.batch_id() == id_a


def test_delete_last_study_clears_window(mainwindow: MainWindow) -> None:
    g = _groups("A")
    mainwindow._on_cross_group_fit_completed("A", g, _output("A", "field", g))
    _wait_idle(mainwindow)
    study_id = mainwindow._cross_group_batch_id("A", "field", g)

    mainwindow._on_global_fit_study_delete_requested(study_id)
    _wait_idle(mainwindow)
    assert not mainwindow._global_fit_studies
    window = mainwindow._global_parameter_fit_window
    assert window is not None
    assert not window.has_result()
    assert window.windowTitle() == "Global Parameter Fit"


def test_edit_fit_routes_through_fresh_fit_path(
    mainwindow: MainWindow, monkeypatch: pytest.MonkeyPatch
) -> None:
    g = _groups("A")
    mainwindow._on_cross_group_fit_completed("A", g, _output("A", "field", g))
    _wait_idle(mainwindow)
    study_id = mainwindow._cross_group_batch_id("A", "field", g)
    study = mainwindow._global_fit_studies[study_id]
    study.name = "Kept name"

    # Live groups available for re-assembly.
    live = _groups("A")
    mainwindow._fit_parameters_panel.assemble_cross_group_groups = (  # type: ignore
        lambda param, x_key, ids, **_kwargs: list(live)
    )

    # Stub the dialog so exec() returns Accepted with an output over the same
    # groups (same batch id → in-place update).
    from types import SimpleNamespace

    fresh_output = SimpleNamespace(
        fit_result=_result(),
        model=ParameterCompositeModel(["Linear"]),
        x_key="field",
        fit_x_min=float("nan"),
        fit_x_max=float("nan"),
        axis_transforms=(AxisTransform(), AxisTransform()),
        x_label="B (G)",
        x_fold_deg=None,
        config=_config("A"),
        groups=live,
    )

    class _FakeDialog:
        def __init__(self, *a, **k):
            pass

        def exec(self):
            from PySide6.QtWidgets import QDialog

            return QDialog.DialogCode.Accepted

        def output(self):
            return fresh_output

    monkeypatch.setattr(
        "asymmetry.gui.panels.cross_group_fit_dialog.CrossGroupFitDialog", _FakeDialog
    )

    mainwindow._on_global_fit_edit_requested(study_id)
    _wait_idle(mainwindow)

    # In-place update: same id, name preserved.
    assert study_id in mainwindow._global_fit_studies
    assert mainwindow._global_fit_studies[study_id].name == "Kept name"


# ── Phase 4: setup-sourced group-variable choices ───────────────────────────


def _config_with_group_variable() -> dict:
    """Config carrying an explicit setup-dialog group_variable block."""
    cfg = _config("A")
    cfg["group_variable"] = {
        "key": "temperature",
        "label": "My custom T (K)",
        "values": {"g0": 111.0, "g1": 222.0},
        "order": ["g0", "g1"],
    }
    return cfg


def _output_with_group_variable(x_key: str, groups: list[ParameterGroupData]) -> SimpleNamespace:
    return SimpleNamespace(
        fit_result=_result(),
        model=ParameterCompositeModel(["Linear"]),
        x_key=x_key,
        fit_x_min=float("nan"),
        fit_x_max=float("nan"),
        axis_transforms=(AxisTransform(), AxisTransform()),
        x_label="B (G)",
        x_fold_deg=None,
        config=_config_with_group_variable(),
    )


def test_new_global_parameter_fit_menu_action_exists(mainwindow: MainWindow) -> None:
    from PySide6.QtWidgets import QMenu

    labels: list[str] = []
    for menu in mainwindow.menuBar().findChildren(QMenu):
        for action in menu.actions():
            labels.append(action.text())
    assert any("New global parameter fit" in label for label in labels)


def _groups_with_overridden_gv() -> list[ParameterGroupData]:
    """Fitted groups carrying the setup dialog's overridden group-variable value.

    Mirrors what the panel emits: the fitted ParameterGroupData already have the
    explicit per-group values (111 / 222), so the study's stored digest is
    computed over those.
    """
    base = _groups("A")
    for grp, value in zip(base, (111.0, 222.0), strict=True):
        grp.group_variable_value = value
    return base


def test_setup_group_variable_flows_into_study_and_survives_refit(
    mainwindow: MainWindow,
) -> None:
    g = _groups_with_overridden_gv()
    mainwindow._on_cross_group_fit_completed("A", g, _output_with_group_variable("field", g))
    _wait_idle(mainwindow)

    study_id = mainwindow._cross_group_batch_id("A", "field", g)
    study = mainwindow._global_fit_studies[study_id]

    # The explicit setup choice replaced the field→temperature inference default
    # ("temperature"/"T (K)") with the user's custom axis label, and the config
    # carries the per-group values + order.
    assert study.group_variable_key == "temperature"
    assert study.group_variable_label == "My custom T (K)"
    assert study.config["group_variable"]["values"] == {"g0": 111.0, "g1": 222.0}

    # The overrides are surfaced back out for the reassembly path.
    overrides, order = mainwindow._study_group_variable_overrides(study)
    assert overrides == {"g0": 111.0, "g1": 222.0}
    assert order == ["g0", "g1"]

    # Staleness reassembly applies the overrides, so a study over the same live
    # groups stays fresh (digest stable across display → refit): the panel's real
    # assembly (stubbed here) must receive the overrides and honour them.
    captured: dict = {}

    def _assemble(
        param,
        x_key,
        group_ids,
        *,
        group_variable_overrides,
        group_order,
        axis_transforms,
        x_fold_deg,
    ):
        captured["overrides"] = group_variable_overrides
        captured["order"] = group_order
        # Rebuild groups carrying the overridden group-variable value so the
        # digest matches the one recorded at fit time.
        out = []
        for gid in group_order or group_ids:
            base = next(gg for gg in g if gg.group_id == gid)
            out.append(
                ParameterGroupData(
                    group_id=base.group_id,
                    group_name=base.group_name,
                    x=base.x,
                    y=base.y,
                    yerr=base.yerr,
                    group_variable_value=(group_variable_overrides or {}).get(
                        gid, base.group_variable_value
                    ),
                )
            )
        return out

    mainwindow._fit_parameters_panel.assemble_cross_group_groups = _assemble  # type: ignore
    # Force a cache miss so the (stubbed) reassembly actually runs, as it would
    # after any trend-input change bumped the panel's data revision.
    mainwindow._fit_parameters_panel._bump_data_revision()
    stale, _reason = mainwindow._study_staleness(study)
    assert captured["overrides"] == {"g0": 111.0, "g1": 222.0}
    assert captured["order"] == ["g0", "g1"]
    assert not stale


def test_setup_group_variable_label_reaches_window(mainwindow: MainWindow) -> None:
    g = _groups("A")
    mainwindow._on_cross_group_fit_completed("A", g, _output_with_group_variable("field", g))
    _wait_idle(mainwindow)

    window = mainwindow._global_parameter_fit_window
    assert window is not None
    # set_study carries group_variable_label → the window's local-axis override.
    assert window._local_group_axis_label() == "My custom T (K)"


# ── WP-A: per-study staleness cache ──────────────────────────────────────────


def test_staleness_computed_once_per_revision_across_menu_and_sidebar(
    mainwindow: MainWindow,
) -> None:
    """A menu + sidebar rebuild reassembles each study at most once per revision.

    Both rebuilds iterate every study calling ``_study_staleness``; with the
    cache keyed on ``(study.updated, data_revision)`` the underlying reassembly
    (``_compute_study_staleness``) runs once per study, then every later consult
    is a cache hit — no matter how many rebuilds fire.
    """
    g_a = _groups("A")
    g_b = _groups("D_2D")
    mainwindow._on_cross_group_fit_completed("A", g_a, _output("A", "field", g_a))
    mainwindow._on_cross_group_fit_completed("D_2D", g_b, _output("D_2D", "field", g_b))
    _wait_idle(mainwindow)

    calls: list[str] = []
    real = mainwindow._compute_study_staleness

    def _counting(study):
        calls.append(study.study_id)
        return real(study)

    mainwindow._compute_study_staleness = _counting  # type: ignore
    # Bump so the display's pre-primed entries miss, then prime once for the new
    # revision — one reassembly per study.
    mainwindow._fit_parameters_panel._bump_data_revision()
    for study in mainwindow._global_fit_studies.values():
        mainwindow._study_staleness(study)
    primed = len(calls)
    assert primed == len(mainwindow._global_fit_studies)

    calls.clear()
    # A menu rebuild AND a sidebar rebuild — no reassembly at all (all cached).
    mainwindow._rebuild_global_fit_studies_menu()
    mainwindow._global_fit_sidebar_entries()
    assert calls == []


def test_data_revision_bump_invalidates_staleness_cache(mainwindow: MainWindow) -> None:
    """Bumping the panel's data revision forces a reassembly on next consult."""
    g = _groups("A")
    mainwindow._on_cross_group_fit_completed("A", g, _output("A", "field", g))
    _wait_idle(mainwindow)
    study = next(iter(mainwindow._global_fit_studies.values()))

    calls: list[str] = []
    real = mainwindow._compute_study_staleness

    def _counting(s):
        calls.append(s.study_id)
        return real(s)

    mainwindow._compute_study_staleness = _counting  # type: ignore
    # Bump once so the display's pre-primed cache entry misses and our counting
    # wrapper runs on this first consult.
    mainwindow._fit_parameters_panel._bump_data_revision()
    mainwindow._study_staleness(study)
    assert len(calls) == 1
    # A second consult at the same revision is a cache hit.
    mainwindow._study_staleness(study)
    assert len(calls) == 1
    # A membership toggle bumps the revision (mirrored here) → recompute.
    mainwindow._fit_parameters_panel._bump_data_revision()
    mainwindow._study_staleness(study)
    assert len(calls) == 2


def test_duplicated_sentinel_short_circuits_without_reassembly(
    mainwindow: MainWindow,
) -> None:
    """A duplicated study is stale-by-construction and never reassembled."""
    g = _groups("A")
    mainwindow._on_cross_group_fit_completed("A", g, _output("A", "field", g))
    _wait_idle(mainwindow)
    source_id = next(iter(mainwindow._global_fit_studies))

    mainwindow._on_global_fit_study_duplicate_requested(source_id)
    _wait_idle(mainwindow)
    copy = next(
        s for s in mainwindow._global_fit_studies.values() if s.input_digest == "duplicated"
    )

    def _boom(_study):
        raise AssertionError("duplicated sentinel must not reassemble groups")

    mainwindow._compute_study_staleness = _boom  # type: ignore
    stale, reason = mainwindow._study_staleness(copy)
    assert stale
    assert reason == "duplicated — refit to solve"

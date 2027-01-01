"""Exported curves describe the fit that drew them, before saving and after reopening."""

from __future__ import annotations

import numpy as np
import pytest

import asymmetry
from asymmetry.core.fitting.fit_log import FitLog
from asymmetry.core.fitting.parameters import Parameter, ParameterSet
from asymmetry.core.fitting.results import FitResult
from asymmetry.core.io.nexus_writer import write_nexus_v1
from asymmetry.core.project import load_project, save_project
from asymmetry.core.representation import RepresentationType
from asymmetry.core.representation.curve_records import slot_record
from asymmetry.core.representation.series import FitSeries
from asymmetry.core.simulate import build_builtin_template, simulate_run
from asymmetry.gui.mainwindow import MainWindow
from asymmetry.gui.utils.curve_records import (
    PREVIEW,
    SAVED_FIT_ID_PREFIX,
    SINGLE_FIT_ID,
    UNSAVED,
    curve_metadata,
    displayed_curve_record,
)
from tests._qt_helpers import wait_for
from tests.gui.test_saved_single_fits import _EXP, _GAUSS, _RUN, _fit, mw  # noqa: F401

pytestmark = pytest.mark.gui

_FILE_RUN = 731
_FB = RepresentationType.TIME_FB_ASYMMETRY


@pytest.fixture
def window(qapp, tmp_path):
    """A window on a run with a file behind it, so its project can be reopened."""
    run = simulate_run(
        build_builtin_template("ideal_pulsed_fb", n_bins=256, bin_width_us=0.04),
        lambda time: 20.0 * np.cos(6.0 * time),
        total_events=4_000_000,
        run_number=_FILE_RUN,
        seed=3,
    )
    path = tmp_path / f"MUSR{_FILE_RUN:08d}.nxs"
    write_nexus_v1(run, path)
    window = MainWindow()
    window._load_files([str(path)])
    wait_for(lambda: not window._bulk_load_active, qapp)
    window._on_dataset_selected(_FILE_RUN)
    yield window
    window._clear_dirty()
    window.close()


def exported(window, tmp_path, name) -> dict[str, str]:
    """The text of every fit curve the plot exports, by file name."""
    panel = window._plot_panel
    folder = tmp_path / name
    folder.mkdir()
    for index, payload in enumerate(panel.get_current_plot_export_data()):
        panel._plot_export_context().write_text_files(
            folder / f"curve{index}", payload, "data_fit", None
        )
    for path in folder.iterdir():
        assert f"! Exported by Asymmetry {asymmetry.__version__}\n" in path.read_text("utf-8")
    return {path.name: path.read_text("utf-8") for path in sorted(folder.glob("*.fit"))}


def reopened(window, tmp_path):
    project = tmp_path / "saved.asymp"
    save_project(window.collect_project_state(), project)
    restored = MainWindow()
    restored._open_project_file(str(project))
    restored._on_dataset_selected(_FILE_RUN)
    return restored


def provenance(text: str) -> list[str]:
    lines = text.splitlines()
    start = next(i for i, line in enumerate(lines) if line.startswith("! Fitted by:"))
    return lines[start : lines.index("!", start)]


def _single_fit(window):
    tab = window._fit_panel._single_tab
    tab._set_composite_model(_EXP)
    tab._run_fit()
    assert tab.wait_for_fit()


def _grouped_fit(window):
    window._domain_buttons_by_token["groups"].click()
    tab = window._multi_group_fit_window._single_fit_tab
    tab._fit_btn.click()
    assert tab.wait_for_fit()


def _count_fit(window):
    window._domain_buttons_by_token["groups"].click()
    window._multi_group_fit_window._target_combo.setCurrentIndex(1)
    tab = window._multi_group_fit_window._single_fit_tab
    tab._run_count_domain_fit()
    assert tab.wait_for_fit()


def _open_saved_fit(window):
    representation = window._project_model.representation(_FILE_RUN, _FB)
    window._on_saved_fit_open_requested(representation.fit_set(None).open_id)


def _show_series(window):
    window._set_active_series(_FB, "series")
    window._plot_panel.set_shown_fits(_FILE_RUN, ["series"])


def _series_from_the_single_fit(window):
    slot = window._project_model.representation(_FILE_RUN, _FB).fit
    window._project_model.add_batch(
        FitSeries(
            batch_id="series",
            rep_type=_FB,
            member_run_numbers=[_FILE_RUN],
            canonical_model=slot.model,
            param_roles={"A_1": "global", "Lambda": "per set", "A_bg": "local"},
            results_by_run={_FILE_RUN: slot.result},
        )
    )
    _show_series(window)


@pytest.mark.parametrize("series", [False, True])
def test_reopening_a_project_keeps_the_exported_provenance(window, tmp_path, series):
    _single_fit(window)
    if series:
        _series_from_the_single_fit(window)
    ((_, before),) = exported(window, tmp_path, "before").items()
    restored = reopened(window, tmp_path)
    (_show_series if series else _open_saved_fit)(restored)
    ((_, after),) = exported(restored, tmp_path, "after").items()

    block = provenance(before)
    assert provenance(after) == block
    assert block[0].startswith(f"! Fitted by: Asymmetry {asymmetry.__version__} (comp")
    assert block[1] == f"! Model: {_EXP.formula_string()}"
    assert "not recorded" not in before
    roles = [line.split()[-1] for line in block[-3:]]
    assert roles == (["global", "set", "local"] if series else ["%", "µs⁻¹", "%"])
    restored._clear_dirty()
    restored.close()


@pytest.mark.parametrize(
    ("fit", "roles"),
    [(_grouped_fit, {"local", "fixed"}), (_count_fit, {"global", "local"})],
    ids=["grouped", "count"],
)
def test_detector_group_curves_state_their_own_fit(window, tmp_path, fit, roles):
    fit(window)
    curves = exported(window, tmp_path, "groups")
    blocks = [provenance(text) for text in curves.values()]
    assert len(blocks) == 2 and blocks[0] != blocks[1]
    for block in blocks:
        assert block[0].startswith(f"! Fitted by: Asymmetry {asymmetry.__version__} (comp")
        assert "not recorded" not in "\n".join(block)
        assert roles <= {line.split()[-1] for line in block}

    restored = reopened(window, tmp_path)
    member = -(_FILE_RUN * 1000 + 1)
    record = restored._plot_panel.saved_fit_record((member, None, SINGLE_FIT_ID), None)
    # A count fit lives with its curve, which a project does not keep.
    assert (record is not None) == (fit is _grouped_fit)
    if record is not None:
        assert [f"! {line}" for line in FitLog.curve_lines(record)] == blocks[0]
    restored._clear_dirty()
    restored.close()


def test_each_saved_fit_exports_its_own_values(mw):  # noqa: F811
    _fit(mw, _EXP, chi_squared=80.0)
    _fit(mw, _GAUSS, chi_squared=60.0)
    representation = mw._project_model.representation(_RUN, RepresentationType.TIME_FB_ASYMMETRY)
    first, second = representation.fit_set(None).fits
    lookup = mw._plot_panel.saved_fit_record

    older = lookup((_RUN, None, SAVED_FIT_ID_PREFIX + first.fit_id), None)
    current = lookup((_RUN, None, SINGLE_FIT_ID), RepresentationType.TIME_FB_ASYMMETRY)
    assert (older.model, older.statistics[0]) == (_EXP.formula_string(), "chi^2 = 80")
    assert (current.model, current.statistics[0]) == (_GAUSS.formula_string(), "chi^2 = 60")
    # The time plot never answers for another representation's fit.
    assert lookup((_RUN, None, SINGLE_FIT_ID), RepresentationType.FREQ_FFT) is None
    assert second.fit_id == representation.fit_set(None).open_id


def test_a_preview_or_unsaved_fit_never_borrows_the_saved_one(mw):  # noqa: F811
    _fit(mw, _EXP)
    lookup = mw._plot_panel.saved_fit_record
    key = (_RUN, None, SINGLE_FIT_ID)

    preview = displayed_curve_record(key, curve_metadata(None, "A", None, PREVIEW), lookup)
    assert (preview.model, preview.fitted, preview.parameters) == ("A", False, ())
    # A saved fit that the user named "Preview" is still a fit.
    saved = mw._project_model.representation(_RUN, _FB).fit
    named = displayed_curve_record(key, {"saved_in": _FB}, lookup)
    assert named == slot_record(saved, "time") and named.parameters
    other = (_RUN, None, SAVED_FIT_ID_PREFIX + saved.fit_id)
    assert displayed_curve_record(other, {}, lookup) == named
    fit = FitResult(
        objective="gaussian",
        success=True,
        chi_squared=2.0,
        reduced_chi_squared=1.0,
        parameters=ParameterSet([Parameter("A_1", 7.0)]),
    )
    unsaved = displayed_curve_record(key, curve_metadata(fit, "A", None, UNSAVED), lookup)
    assert (unsaved.model, unsaved.parameters[0].value) == ("A", 7.0)


def test_an_older_grouped_curve_is_attributed_only_when_one_fit_matches(window):
    _grouped_fit(window)
    project = window._project_model
    member = -(_FILE_RUN * 1000 + 1)
    lookup = window._plot_panel.saved_fit_record
    key = (member, None, SINGLE_FIT_ID)
    assert lookup(key, None) == lookup(key, RepresentationType.TIME_GROUPS) is not None

    summary = project.representation(_FILE_RUN, RepresentationType.TIME_GROUPS).fit.result
    project.add_batch(
        FitSeries(
            batch_id="both",
            rep_type=RepresentationType.TIME_GROUPS,
            member_kind="groups",
            results_by_run={member: summary["groups"][str(member)]},
        )
    )
    assert lookup(key, None) is None
    assert lookup(key, "both").model is None


def test_released_projects_still_load():
    for name in ("released-v0.5.0", "released-v0.17.1"):
        assert load_project(f"tests/fixtures/projects/{name}.asymp")


def test_a_preview_from_either_fit_form_is_marked(window, tmp_path):
    tab = window._fit_panel._single_tab
    tab._set_composite_model(_EXP)
    tab._on_preview()
    (text,) = exported(window, tmp_path, "single").values()
    assert "! Preview: not fitted\n" in text


def test_a_grouped_preview_is_marked_on_every_group(window, tmp_path):
    window._domain_buttons_by_token["groups"].click()
    tab = window._multi_group_fit_window._single_fit_tab
    tab._on_preview_requested()
    assert tab.wait_for_fit()
    texts = exported(window, tmp_path, "groups").values()
    assert len(texts) == 2 and all("! Preview: not fitted\n" in text for text in texts)


def test_a_count_fit_states_the_selection_it_was_launched_with(window, tmp_path):
    window._domain_buttons_by_token["groups"].click()
    window._multi_group_fit_window._target_combo.setCurrentIndex(1)
    tab = window._multi_group_fit_window._single_fit_tab
    tab.set_count_exclude((1.0, 2.0))
    tab._run_count_domain_fit()
    tab.set_count_exclude((3.0, 4.0))
    assert tab.wait_for_fit()
    curves = exported(window, tmp_path, "count").values()
    stated = "! Fitted range: 0 to 6.2 µs, excluding 1 to 2 µs\n"
    assert len(curves) == 2 and all(stated in text for text in curves)


def test_a_combined_runs_curves_find_their_saved_fits(mw, window):  # noqa: F811
    """A combined run has a negative number, like a detector group's key."""
    _fit(mw)
    project = mw._project_model
    project.datasets[-1] = project.datasets.pop(_RUN)
    lookup = mw._plot_panel.saved_fit_record
    saved = slot_record(project.representation(-1, _FB).fit, "time")
    assert lookup((-1, None, SINGLE_FIT_ID), _FB) == saved is not None

    _grouped_fit(window)
    project = window._project_model
    key = (-(_FILE_RUN * 1000 + 1), None, SINGLE_FIT_ID)
    lookup = window._plot_panel.saved_fit_record
    saved = lookup(key, RepresentationType.TIME_GROUPS)
    project.datasets[-_FILE_RUN] = project.datasets.pop(_FILE_RUN)
    assert lookup(key, RepresentationType.TIME_GROUPS) == saved is not None

"""Publish restored acquisitions and views on the GUI thread in saved order."""

import logging
from collections import Counter

from asymmetry.core.data.acquisition import SourceVerification
from asymmetry.core.fitting.knight_analysis import (
    migrate_legacy_state as migrate_legacy_knight_state,
)
from asymmetry.core.project.restore import combination_operation
from asymmetry.core.project.view_migration import VIEW_MODE_COUNT
from asymmetry.gui.panels.log_panel import LogPanel
from asymmetry.gui.utils.run_sources import first_run_source_collision


def publish_project(window, application, acquisitions, project_path, dialog):
    """Keep one restore owner from the first browser item to the final paint."""
    window._project_source_application = application
    window._background_run_cache = acquisitions.reference_cache
    window._grouping_profiles = application.prepared.profiles
    _log_source_checks(window._log_panel, application.verification)
    for notice in acquisitions.notices:
        if notice.tag == "grouping":
            logging.getLogger("asymmetry.gui.mainwindow").info(notice.text)
        window._log_panel.log(notice.text, tag=notice.tag)
    previous = window._restoring_project
    window._restoring_project = True
    try:
        completed = dialog.apply_phases(
            _project_phases(window, application.prepared, acquisitions, dialog, project_path)
        )
        if not completed:
            window._project_load_incomplete = True
            message = "Project workspace restoration cancelled — applied runs retained."
            window._log_panel.log(message)
            window.statusBar().showMessage(message)
    finally:
        window._restoring_project = previous


def _log_source_checks(log_panel: LogPanel, facts: tuple[SourceVerification, ...]) -> None:
    """Summarise verification facts from the project restore."""
    counts = Counter(fact.status for fact in facts)
    summary = ", ".join(
        f"{counts[status]} {label}"
        for status, label in (
            ("matched", "matched"),
            ("legacy_unknown", "unverified"),
            ("changed", "changed"),
            ("missing", "missing"),
            ("unreadable", "unreadable"),
        )
        if counts[status]
    )
    log_panel.log(f"Project sources: {summary or 'none to check'}.")
    for index, fact in enumerate(facts):
        if fact.status in {"changed", "missing", "unreadable"}:
            source = fact.source
            name = f"for run {source.run_number}" if source.run_number is not None else str(index)
            log_panel.log(f"Source {name} ({source.role}): {fact.status}")


def _project_phases(window, prepared, acquisitions, dialog, project_path):
    state = prepared.state
    datasets_info = state.get("datasets", [])
    combined_datasets_info = state.get("combined_datasets", [])
    browser = window._data_browser
    loaded_run_numbers = set()
    with window._browser_batch():
        yield "Restoring runs…"
        for entry, item in zip(datasets_info, acquisitions.samples, strict=True):
            if dialog.wasCanceled():
                break
            for notice in item.notices:
                window._log_panel.log(notice.text, tag=notice.tag)
            if item.failure == "sample":
                window._project_load_incomplete = True
            if item.dataset is not None:
                dataset = item.dataset
                prior = browser.get_dataset(dataset.run_number)
                collision = (
                    first_run_source_collision({prior.run_number: prior}, (dataset,))
                    if prior is not None
                    else None
                )
                if collision:
                    window._project_load_incomplete = True
                    window._log_panel.log(f"ERROR loading {entry['source_file']}: {collision}")
                else:
                    browser.add_dataset(dataset)
                    loaded_run_numbers.add(dataset.run_number)
            yield f"Restored run {entry['run_number']}…"

        if combined_datasets_info:
            yield "Restoring combined runs…"
        for entry, item in zip(combined_datasets_info, acquisitions.combinations, strict=True):
            if dialog.wasCanceled():
                break
            for notice in item.notices:
                window._log_panel.log(notice.text, tag=notice.tag)
            missing = set(entry["source_run_numbers"]) - loaded_run_numbers
            if item.dataset is not None and not missing:
                operation = combination_operation(entry)
                browser.install_combined_dataset(
                    item.dataset,
                    entry["source_run_numbers"],
                    1 if operation == "coadd" else -1,
                    operation,
                )
            elif item.failure == "combination" or missing:
                window._restore_unavailable_combination(
                    entry, item.reason or "Source acquisitions unavailable", prepared.model
                )
            yield f"Restored combined run {entry['combined_run_number']}…"

        if dialog.wasCanceled():
            window._project_load_incomplete = True
            window._log_panel.log(
                "WARNING: project restore was cancelled before every dataset was "
                f"re-applied ({len(loaded_run_numbers)} of {len(datasets_info)} runs). "
                "The project is PARTIALLY loaded — saving it now would drop the missing runs."
            )
            dialog.resume_after_item_cancel()
        yield "Restoring Data Browser…"

    for entry in datasets_info:
        if entry["run_number"] not in loaded_run_numbers:
            owner = prepared.model.ensure_dataset(entry["run_number"])
            owner.unavailable_source = {
                key: value for key, value in entry.items() if key != "representations"
            }
    # Unavailable definitions retain their history rows.
    lost_combined_runs = {int(ci["combined_run_number"]) for ci in combined_datasets_info} - set(
        window._data_browser._combined_datasets
    )
    window._data_browser.restore_state(dict(state.get("browser_state", {})))
    window._sync_temperature_log_option_action()
    window._sync_field_log_option_action()
    yield "Restoring saved results…"

    window._restore_frequency_spectra_state(state.get("fourier_spectra_state"))
    window._restore_frequency_representations(prepared.model, lost_combined_runs)
    dialog.begin_workspace_publication()
    yield "Restoring plots…"

    # ── restore plot state ─────────────────────────────────────────
    plot_state = state.get("plot_state", {})
    current_run = plot_state.get("current_run_number")
    current_dataset = (
        window._data_browser.get_dataset(int(current_run)) if current_run is not None else None
    )
    if current_dataset is not None:
        window._current_dataset = current_dataset
    # A saved workspace axis is an explicit request. Ordinary restore callbacks
    # can repaint without applying any provisional axis to a run's reduction.
    axis = window._normalize_vector_axis(plot_state.get("polarization_axis"))
    chips = plot_state.get("projection_selection") or ()
    if axis is None and len(chips) == 1:
        axis = window._normalize_vector_axis(chips[0])
    if axis is not None and axis != "ALL":
        window._select_projection(window._selected_or_current_datasets(), axis)
    window._plot_panel.restore_state(plot_state, current_dataset)
    window._auto_enable_rrf_for_active_project()
    yield "Restoring views…"

    window._frequency_plot_panel.restore_state(plot_state.get("frequency_plot_state", {}), None)
    views = state.get("view_modes_state") or {}
    window._active_view_mode_index = views.get("active_index", 0)
    window._view_modes = list(views.get("modes", [None] * VIEW_MODE_COUNT))
    window._set_view_bunch_spin_value(window._plot_panel.get_bunch_factor())
    window._plot_workspace.restore_state(plot_state.get("workspace_state"))
    view = window._plot_workspace.active_view()
    window._sync_saved_view_toolbar(view)
    if view == "fb_asymmetry" and window._activate_saved_fb_view():
        window._render_current_selection_plot()
    yield "Restoring frequency results…"

    if window._plot_workspace.active_domain() == "frequency":
        window._sync_frequency_plot_for_current_dataset()
    if current_dataset is not None:
        low, high = window._plot_panel.get_fit_range()
        if low is not None and high is not None:
            window._plot_panel._set_fit_range(low, high, emit_signal=False, redraw=True)
    # A restored frequency view with no computed spectrum keeps its compute
    # prompt (drawn by _render_frequency_spectra) rather than silently
    # bouncing to the time view — the user chose the frequency domain.

    yield "Restoring run selection…"

    # Propagate current dataset to fit panel.
    if current_dataset is not None:
        window._fit_panel.set_dataset(window._single_fit_dataset(current_dataset))
    window._update_selected_datasets()

    rotating = (
        window._plot_workspace.active_view() == "fb_asymmetry"
        and window._plot_panel.frame_rotating()
    )
    if axis == "ALL" or rotating:
        # The ordinary plot restore cannot render a vector cohort before its chips are bound.
        window._render_current_selection_plot()
        window._refresh_vector_axis_selector()
        window._rebind_single_fit_to_active_projection()

    yield "Restoring saved fits…"

    fit_states = state.get("fit_states")
    fit_states = fit_states if isinstance(fit_states, dict) else {}

    time_fit_state = fit_states.get("time")
    if not isinstance(time_fit_state, dict):
        time_fit_state = {
            "domain": "time",
            "single_fit_state": state.get("single_fit_state") or {},
            "global_fit_state": state.get("global_fit_state") or {},
            "fit_ui_state": state.get("fit_ui_state") or {},
        }
    frequency_fit_state = fit_states.get("frequency")
    if not isinstance(frequency_fit_state, dict):
        frequency_fit_state = state.get("frequency_fit_state")

    # Time-domain single/global blobs drive the "open fit dock on load"
    # heuristic below (``_has_saved_fit_results``).
    single_fit_state = time_fit_state.get("single_fit_state")
    global_fit_state = time_fit_state.get("global_fit_state")

    window._fit_panel.restore_domain_state("time", time_fit_state)

    yield "Restoring fit windows…"

    multi_group_fit_state = state.get("multi_group_fit_state")
    if multi_group_fit_state and window._multi_group_fit_window is not None:
        window._multi_group_fit_window.restore_state(multi_group_fit_state)

    if isinstance(frequency_fit_state, dict):
        window._fit_panel.restore_domain_state("frequency", frequency_fit_state)
        if window._plot_workspace.active_domain() == "frequency":
            window._fit_panel.set_domain("frequency")
            window._fit_panel.set_dataset(window._active_frequency_fit_dataset())
            window._set_frequency_fit_datasets_for_selection()

    # The restored plot owns the Single fit window, including any unsaved fit edits.
    window._sync_fit_range_from_active_plot()

    yield "Restoring fit trends…"

    fit_parameters_state = state.get("fit_parameters_state")
    if fit_parameters_state:
        window._fit_parameters_panel.restore_state(fit_parameters_state, defer_refresh=True)

    refreshed = window._refresh_trend_panel(surface=False)
    window._rearm_trends_from_project()
    window._reopen_saved_batch_series()
    if fit_parameters_state and not refreshed:
        # No active representation to re-derive from (e.g. a non-fit view was
        # active at save): draw the deferred restore now so the panel isn't
        # left blank.
        window._fit_parameters_panel.refresh_display()

    yield "Restoring fit studies…"

    window._restore_global_fit_studies(state, fit_parameters_state, prepared.studies)
    # Joint fits: the records came back with the project model; re-arm the
    # id counter, the submenu, and the window's open record (D11).
    window._restore_joint_fits(state)

    # Knight shift analysis window: cache the saved state (applied when the
    # window opens). Projects saved before the window existed migrate their
    # trend-panel conversion block so the analysis reopens configured.
    knight_state = state.get("knight_shift_analysis_state")
    if not isinstance(knight_state, dict):
        migrated = migrate_legacy_knight_state(fit_parameters_state)
        knight_state = migrated.to_dict() if migrated is not None else None
    window._knight_shift_analysis_state = knight_state
    if window._knight_shift_window is not None:
        if knight_state is not None:
            window._knight_shift_window.restore_state(knight_state)
        window._knight_shift_window.set_snapshot(
            window._fit_parameters_panel.knight_analysis_snapshot()
        )

    yield "Restoring Fourier settings…"

    # ── restore Fourier state ──────────────────────────────────────
    fourier_state = state.get("fourier_state")
    if fourier_state:
        raw_group_phase_states = fourier_state.get("group_phase_state_by_run", {})
        window._fourier_group_phase_state_by_run = {}
        window._fourier_included_seeded.clear()
        if isinstance(raw_group_phase_states, dict):
            for run_number, run_state in raw_group_phase_states.items():
                try:
                    parsed_run = int(run_number)
                except (TypeError, ValueError):
                    continue
                if isinstance(run_state, dict):
                    window._fourier_group_phase_state_by_run[parsed_run] = dict(run_state)
        window._fourier_panel.restore_state(fourier_state)
        if current_dataset is not None:
            if int(current_dataset.run_number) not in window._fourier_group_phase_state_by_run:
                window._fourier_group_phase_state_by_run[int(current_dataset.run_number)] = {
                    "group_enabled_table": dict(fourier_state.get("group_enabled_table", {})),
                    "group_phase_table": dict(fourier_state.get("group_phase_table", {})),
                    "group_auto_filled_ids": list(fourier_state.get("group_auto_filled_ids", [])),
                }
            window._sync_fourier_panel_for_dataset(current_dataset)

    yield "Restoring MaxEnt settings…"

    maxent_state = state.get("maxent_state")
    if isinstance(maxent_state, dict):
        window._maxent_panel.restore_state(maxent_state)
    raw_maxent_states = state.get("maxent_state_by_run")
    window._maxent_panel_state_by_run = {}
    if isinstance(raw_maxent_states, dict):
        for run_number, run_state in raw_maxent_states.items():
            try:
                parsed_run = int(run_number)
            except (TypeError, ValueError):
                continue
            if isinstance(run_state, dict):
                window._maxent_panel_state_by_run[parsed_run] = dict(run_state)
    if current_dataset is not None:
        window._sync_maxent_panel_for_dataset(current_dataset)

    yield "Restoring saved panels…"

    # Open fit-related docks automatically when project contains saved
    # results/state for those panes.
    if _has_saved_fit_results(single_fit_state, global_fit_state):
        window._show_panel("fit")

    if _has_saved_fit_parameters_results(fit_parameters_state):
        window._show_panel("fit_parameters")

    yield "Restoring Integral scan…"

    # Rebuild the ALC scan view (scan points + analysis) from its series.
    # Never let a malformed/foreign ALC `extra` abort the whole project open.
    try:
        yield from window._restore_alc_scan_phases()
    except Exception as exc:  # noqa: BLE001 — restore is best-effort
        window._log_panel.log(f"Could not restore ALC scan: {exc}")

    yield "Finishing project…"
    n_loaded = len(loaded_run_numbers)
    window._log_panel.log(f"Project opened: {n_loaded} run(s) loaded from {project_path}")
    window.statusBar().showMessage(f"Opened project — {n_loaded} run(s) loaded")


def _has_saved_fit_results(single_fit_state: dict | None, global_fit_state: dict | None) -> bool:
    """Return True when project state contains persisted fit result text."""
    default_single = "No fit performed yet"
    single_html = ""
    if isinstance(single_fit_state, dict):
        single_html = str(single_fit_state.get("result_html", "")).strip()
    if single_html and single_html != default_single:
        return True

    global_html = ""
    if isinstance(global_fit_state, dict):
        global_html = str(global_fit_state.get("result_html", "")).strip()
    if global_html and "No fit performed yet" not in global_html:
        return True

    return False


def _has_saved_fit_parameters_results(fit_parameters_state: dict | None) -> bool:
    """Return True when project state contains persisted fitted-parameter rows."""
    if not isinstance(fit_parameters_state, dict):
        return False
    rows = fit_parameters_state.get("rows", [])
    return isinstance(rows, list) and len(rows) > 0

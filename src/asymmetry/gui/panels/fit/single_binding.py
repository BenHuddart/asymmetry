"""Single-fit dataset binding, carry-forward refresh, and in-place crop updates.

``FitPanel`` and ``SingleFitTab`` delegate dataset-binding transitions here so
full bindings (run, projection, or domain switches) restore recorded fits or
refresh unfit slots while same-binding crop updates (fit-range or bunch-factor
changes on the active run) replace the bound ``MuonDataset`` without
overwriting the user's edited model or parameters.
"""

from __future__ import annotations

import copy

from asymmetry.core.data.dataset import MuonDataset
from asymmetry.core.fitting.composite import CompositeModel
from asymmetry.core.fitting.recipe_inputs import file_parameter_value
from asymmetry.core.fitting.seeding import Seed, SeedContext, seed_parameters
from asymmetry.core.fitting.spectral import default_frequency_model

from .carry_forward import CarrySource, recorded_field_gauss


def run_number_from_dataset(dataset: MuonDataset | None) -> int | None:
    """Return *dataset*'s integer run number, or ``None`` when absent/non-numeric."""
    if dataset is None:
        return None
    try:
        return int(dataset.run_number)
    except (TypeError, ValueError):
        return None


def single_tab_seed_context(tab, *, from_record: bool = True) -> SeedContext:
    """Build a :class:`SeedContext` from *tab*'s bound record and domain."""
    return SeedContext(
        dataset=tab._current_dataset if from_record else None,
        field_gauss=file_parameter_value(tab._current_dataset, "field"),
        domain=tab._domain,
    )


def single_tab_seeds(tab) -> dict[str, Seed]:
    """Return :func:`seed_parameters` for *tab*'s active model and bound record."""
    return seed_parameters(tab._composite_model, single_tab_seed_context(tab))


def reseed_single_tab(tab) -> None:
    """Re-seed still-seeded cells on *tab* for its currently bound record."""
    tab._param_table.reseed(single_tab_seeds(tab))


def reseed_carried_single_tab(tab) -> None:
    """Re-seed run-bound cells after carrying a form onto a different run.

    Run-bound values (applied field, frequency peak) describe the source run,
    so they are handed back to the seeder while user-typed or fitted guesses
    stay put.
    """
    seeds = single_tab_seeds(tab)
    tab._param_table.mark_run_bound_as_seeded(
        name for name, seed in seeds.items() if seed.run_bound
    )
    tab._param_table.reseed(seeds)


def _apply_single_tab_fit_enabled(tab, dataset: MuonDataset | None) -> None:
    busy = tab._fit_worker is not None
    enabled = (not busy) and dataset is not None and (not tab._fit_blocked)
    tab._fit_btn.setEnabled(enabled)
    tab._preview_btn.setEnabled(enabled)
    tab._fit_wizard_btn.setEnabled(enabled and tab._domain == "time")


def bind_single_tab_dataset(tab, dataset: MuonDataset | None) -> None:
    """Bind *dataset* to *tab* and drop any prior execution; host seeds the form."""
    tab._current_dataset = dataset
    tab._last_fit_result = tab._pull_fit_input = None
    tab._show_fit_verdict(None)
    tab._has_recorded_fit = False
    _apply_single_tab_fit_enabled(tab, dataset)
    tab._update_card_actions()
    tab._records_new_fit = False
    tab.refresh_saved_fits()


def update_single_tab_dataset(tab, dataset: MuonDataset) -> None:
    """Replace *tab*'s bound crop in place without resetting its visible form."""
    tab._current_dataset = dataset
    _apply_single_tab_fit_enabled(tab, dataset)
    tab.refresh_saved_fits()
    tab.restore_saved_fit_verdict()


def set_single_dataset(panel, dataset: MuonDataset | None) -> None:
    """Bind *dataset* to *panel*'s Single tab, restoring recorded fits or refreshing unfit slots.

    Three branches decide what the form shows:
    (A) Protected: a non-empty mediator payload restores the slot verbatim.
    (B) Empty mediator payload: slot confirmed unfit; refresh onto the session's
        latest fitted form if any, otherwise blank to the domain default.
    (C) ``None`` mediator payload: legacy/no-mediator path; prefer the session's
        latest fitted form, else fall back to cached or carried form.
    """
    previous_run_number = panel._active_single_run_number
    previous_source = None
    if previous_run_number is not None:
        panel._single_state_by_run[previous_run_number] = panel._single_tab.get_state()
        previous_source = CarrySource(
            previous_run_number, recorded_field_gauss(panel.single_dataset())
        )

    panel._single_tab.set_dataset(dataset)
    panel._global_tab.set_current_dataset(dataset)
    panel._bound_single_domain = panel._domain if dataset is not None else None
    panel.single_dataset_bound.emit()

    run_number = run_number_from_dataset(dataset)
    panel._active_single_run_number = run_number

    if run_number is None:
        panel._set_single_fit_provenance(None)
        # Without a run number there is no form to restore or carry: keep the
        # displayed form and re-seed still-seeded cells for the new record.
        panel._single_tab.reseed()
        return

    payload = (
        panel._single_fit_restore_provider(dataset)
        if panel._single_fit_restore_provider is not None
        else None
    )
    is_real_fit = isinstance(payload, dict) and bool(payload)
    panel._single_tab.set_has_recorded_fit(is_real_fit)
    if is_real_fit:
        restore_protected_single_fit_form(panel, run_number, payload)
    elif payload is not None:
        refresh_confirmed_unfit_slot(panel, run_number)
    else:
        refresh_single_fit_form(panel, run_number, previous_source)
    panel._single_tab.restore_saved_fit_verdict()


def update_single_dataset(panel, dataset: MuonDataset | None) -> None:
    """Update the bound Single crop in place when the active binding is unchanged.

    Fit-range and bunch-factor changes on the current run replace the cropped
    ``MuonDataset`` handed to the next Fit while retaining the visible model
    and all parameter edits (without restoring, carrying, or reseeding). When
    the domain, run number, or projection differs, or *dataset* is ``None``,
    fall back to a full :meth:`FitPanel.set_dataset` bind.
    """
    current = panel._single_tab._current_dataset
    run_number = run_number_from_dataset(dataset)
    if (
        dataset is None
        or current is None
        or panel._bound_single_domain != panel._domain
        or run_number != panel._active_single_run_number
        or dataset.metadata.get("projection") != current.metadata.get("projection")
    ):
        panel.set_dataset(dataset)
        return

    if panel._single_fit_restore_provider is not None:
        payload = panel._single_fit_restore_provider(dataset)
        panel._single_tab.set_has_recorded_fit(isinstance(payload, dict) and bool(payload))
    elif (
        panel._single_tab._last_fit_result is not None
        and panel._single_tab._last_fit_result.success
    ):
        panel._single_tab.set_has_recorded_fit(True)
    panel._single_tab.update_bound_dataset(dataset)
    panel._global_tab.set_current_dataset(dataset)
    panel.refresh_single_fit_carry_tag()
    panel.single_dataset_bound.emit()


def restore_protected_single_fit_form(panel, run_number: int, payload: dict) -> None:
    """Restore this run's own recorded fit verbatim without auto-overwriting it."""
    panel.restore_single_fit_ui(payload)
    panel._set_single_fit_provenance("own_slot")
    field = (
        payload["producing_field_gauss"]
        if "producing_field_gauss" in payload
        else recorded_field_gauss(panel.single_dataset())
    )
    panel._note_last_fitted_single_state(CarrySource(run_number, field))


def refresh_confirmed_unfit_slot(panel, run_number: int) -> None:
    """Refresh an explicitly checked unfit slot onto the latest fit or domain default."""
    if carry_last_fitted_single_form(panel):
        panel._single_state_by_run[run_number] = panel._single_tab.get_state()
    else:
        reset_single_fit_form(panel)
        panel._set_single_fit_provenance("representation_default")


def refresh_single_fit_form(panel, run_number: int, previous_source: CarrySource | None) -> None:
    """Refresh an unmediated slot from the latest fit, session cache, or carried form."""
    if carry_last_fitted_single_form(panel):
        panel._single_state_by_run[run_number] = panel._single_tab.get_state()
        return
    if run_number in panel._single_state_by_run:
        panel._single_tab.restore_state(panel._single_state_by_run[run_number])
        panel._set_single_fit_provenance("carried_session")
    elif previous_source is None:
        carry_forward_single_fit_form(panel)
        panel._set_single_fit_provenance("representation_default")
    else:
        carry_forward_single_fit_form(panel)
        panel._set_single_fit_provenance("carried_from_run", previous_source)
    panel._single_state_by_run[run_number] = panel._single_tab.get_state()


def carry_last_fitted_single_form(panel) -> bool:
    """Carry the session's last-fitted Single form if one exists."""
    if panel._last_fitted_single_form is None:
        return False
    source, form = panel._last_fitted_single_form
    carry_forward_single_fit_form(panel, source_state=form)
    panel._set_single_fit_provenance("carried_from_run", source)
    return True


def carry_forward_single_fit_form(panel, source_state: dict | None = None) -> None:
    """Inherit *source_state*'s model and parameter setup, sans fit results."""
    state = (
        copy.deepcopy(source_state) if source_state is not None else panel._single_tab.get_state()
    )
    for entry in state.get("parameters", []):
        entry["uncertainty"] = None
        entry["uncertainty_asymmetric"] = None
    panel._single_tab.restore_state(state)
    if not panel._single_tab._composite_model.missing_component_names:
        panel._single_tab._results_card.set_message("No fit performed yet")
    # Re-seed run-bound values (applied field, frequency peak) for the target run
    # while keeping user-typed or fitted guesses as starting values.
    panel._single_tab.reseed_carried_form()


def reset_single_fit_form(panel) -> None:
    """Blank the single-fit form to its domain default."""
    default_model = (
        default_frequency_model()
        if panel._domain == "frequency"
        else CompositeModel(["Exponential", "Constant"], operators=["+"])
    )
    panel._single_tab._set_composite_model(default_model)
    panel._single_tab._results_card.set_message("No fit performed yet")

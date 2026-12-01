"""Decorate fit series with their trend provenance."""

from collections.abc import Callable, Mapping

import numpy as np

from asymmetry.core.fitting.composite import CompositeModel
from asymmetry.core.representation.series import PARAM_ROLES, FitSeries


def batch_parameter_roles(state: dict) -> dict[str, str]:
    """Read the persisted parameter roles from the Batch form."""
    roles = {}
    for entry in state.get("parameters", []):
        if isinstance(entry, dict) and "name" in entry:
            role = str(entry.get("type", "local")).strip().lower()
            roles[str(entry["name"])] = role if role in PARAM_ROLES else "local"
    return roles


def matches_batch_editor(fit_panel, launch) -> bool:
    """Check that publishing can retain the seeds prepared in the launching editor."""
    same_setup = (
        launch.rep_type is not None
        and fit_panel.open_series_id() == launch.prior_series[0]
        and fit_panel.bound_group_id() == launch.bound_group
        and fit_panel.domain() == launch.domain
        and {int(dataset.run_number) for dataset in fit_panel.batch_datasets()} == launch.members
        and fit_panel.batch_recipe() == launch.recipe
    )
    if not same_setup:
        return False
    state = fit_panel.get_global_state()
    return (
        state.get("composite_model") == launch.model
        and batch_parameter_roles(state) == launch.roles
    )


def shared_parameter_trend_stale_reason(
    series: FitSeries,
    sources: Mapping[str, FitSeries],
    label_for: Callable[[str], str],
    stale_reason_for: Callable[[FitSeries], str],
) -> str:
    """Describe source deletions and fit publications newer than a saved trend."""
    reasons = []
    for reference in series.shared_trend_sources.values():
        source = sources.get(reference.series_id)
        label = label_for(reference.series_id)
        if source is None:
            reasons.append(f"Source Batch series {label} was removed.")
        elif source.fit_publication_id != reference.publication_id:
            reasons.append(f"Source Batch series {label} was refitted. Collect the trend again.")
        elif reason := stale_reason_for(source):
            reasons.append(f"Source Batch series {label}: {reason}")
    return "\n".join(reasons)


def fraction_weights_for_series(
    series: FitSeries, composite: CompositeModel | None
) -> dict[str, float]:
    """Return the fraction weights shared across successful members.

    A derived remainder is shared only when every free fraction in its group
    is identical across members. Each group of weights sums to one.
    """
    if composite is None:
        return {}
    members = [
        {str(k): float(v) for k, v in summary["parameters"].items()}
        for summary in series.results_by_run.values()
        if summary and summary.get("success") and isinstance(summary.get("parameters"), dict)
    ]
    if not members:
        return {}
    weights = composite.fraction_weights(members[0])
    # A weight is series-wide only when every free fraction it depends on is
    # identical across all members. The derived remainder name is not a fitted
    # key, so its stability is judged by the whole group being stable.
    derived_group = dict(composite.derived_fraction_terms())
    free_by_group = {
        tuple(group): names
        for names, (_derived, group) in zip(
            composite.fraction_parameter_groups(),
            composite.derived_fraction_terms(),
            strict=True,
        )
    }

    def _stable(free_names: list[str]) -> bool:
        return all(
            name in member
            and bool(np.isclose(member[name], members[0][name], rtol=1e-9, atol=1e-12))
            for name in free_names
            for member in members
        )

    stable: dict[str, float] = {}
    for name, weight in weights.items():
        group = derived_group.get(name)
        if group is not None:
            # Derived remainder: keep iff its whole group's free fractions are stable.
            if _stable(free_by_group.get(tuple(group), [])):
                stable[name] = weight
        elif all(
            name in member
            and bool(np.isclose(member[name], members[0][name], rtol=1e-9, atol=1e-12))
            for member in members
        ):
            stable[name] = weight
    return stable

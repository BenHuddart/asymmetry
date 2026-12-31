"""Decorate fit series with their trend provenance."""

from collections.abc import Callable, Mapping
from dataclasses import dataclass, field

import numpy as np

from asymmetry.core.data.dataset import MuonDataset
from asymmetry.core.fitting.composite import CompositeModel
from asymmetry.core.project.grouping_timing import normalize_grouping_axis
from asymmetry.core.representation.base import RepresentationType
from asymmetry.core.representation.series import PARAM_ROLES, FitSeries
from asymmetry.core.transform.preparation import wizard_observation_identity
from asymmetry.core.transform.rotating_frame import FrameSnapshot
from asymmetry.core.workflow.scan_trends import PEAK_TREND_KIND, peak_fit_publication

#: Gives a run's temperature, field and source run as the Data Browser shows them.
RunCoordinates = Callable[[MuonDataset], Mapping[str, float | None]]


def batch_parameter_roles(state: dict) -> dict[str, str]:
    """Read the persisted parameter roles from the Batch form."""
    roles = {}
    for entry in state.get("parameters", []):
        if isinstance(entry, dict) and "name" in entry:
            role = str(entry.get("type", "local")).strip().lower()
            roles[str(entry["name"])] = role if role in PARAM_ROLES else "local"
    return roles


def dataset_projection(dataset: MuonDataset) -> str | None:
    """Read the source projection carried by a prepared observation."""
    grouping = dataset.run.grouping if dataset.run is not None else {}
    projection = normalize_grouping_axis(
        dataset.metadata.get("projection") or grouping.get("vector_axis")
    )
    return None if projection == "ALL" else projection


def batch_input_key(dataset: MuonDataset) -> tuple[str | None, str]:
    """Identify the projection and sampled observations the Batch worker receives."""
    return dataset_projection(dataset), wizard_observation_identity(dataset)


@dataclass(frozen=True)
class BatchEditorIdentity:
    """Snapshot of the Batch editor and the represented inputs it describes."""

    domain: str
    representation: RepresentationType | None
    open_series_id: str | None
    recipe_key: str
    inputs: Mapping[int, tuple[str | None, str]]
    #: ``{run: set key}`` while a parameter is shared within sets of runs.
    run_sets: Mapping[int, int] = field(default_factory=dict)


@dataclass(frozen=True)
class GlobalFitLaunch:
    """Fit ownership, projection frames and member fields at Batch launch."""

    editor: BatchEditorIdentity | None = None
    projection: str | None = None
    member_frames: Mapping[int, FrameSnapshot] = field(default_factory=dict)
    member_fields_gauss: Mapping[int, float | None] = field(default_factory=dict)
    member_setpoints_k: Mapping[int, float | None] = field(default_factory=dict)
    member_sources: Mapping[int, tuple] = field(default_factory=dict)
    model: dict | None = None
    roles: dict[str, str] = field(default_factory=dict)
    recipe: dict = field(default_factory=dict)
    range_label: str = ""
    formula: str | None = None
    bound_group: str | None = None
    group_members: frozenset[int] = frozenset()
    prior_series: tuple[str | None, str | None] = (None, None)

    @property
    def rep_type(self) -> RepresentationType | None:
        return self.editor.representation if self.editor is not None else None

    @property
    def is_frequency(self) -> bool:
        """Whether the fit was launched against the frequency domain."""
        return self.editor is not None and self.editor.domain == "frequency"


def _peak_change(scan: FitSeries | None, label: str, peak: str, publication: str | None) -> str:
    """Say what brings a peak trend up to date after *scan* changed."""
    if scan is not None and peak not in {row[4] for row in scan.extra["peaks"]}:
        return f"{label} no longer has a peak named {peak}. Delete this trend or restore the name."
    if publication is None:
        return f"{label} has no current peak fit. Fit its peaks, then press Trend peaks again."
    return f"The peak fit or peak names of {label} changed. Press Trend peaks again."


def shared_parameter_trend_stale_reason(
    series: FitSeries,
    sources: Mapping[str, FitSeries],
    label_for: Callable[[str], str],
    stale_reason_for: Callable[[FitSeries], str],
) -> str:
    """Describe source deletions and fit publications newer than a saved trend."""
    peaks = series.extra.get("kind") == PEAK_TREND_KIND
    reasons = []
    for row, reference in series.shared_trend_sources.items():
        source = sources.get(reference.series_id)
        if peaks:
            # The row keeps the scan's name, which a deleted scan no longer has.
            label = series.results_by_run[row]["run_label"]
            subject = f"Source scan {label}"
            current = peak_fit_publication(source) if source is not None else None
            changed = _peak_change(source, label, series.extra["peak"], current)
        else:
            label = label_for(reference.series_id)
            subject = f"Source Batch series {label}"
            current = source.fit_publication_id if source is not None else None
            changed = f"{subject} was refitted. Collect the trend again."
        if source is None:
            reasons.append(f"{subject} was removed.")
        elif current != reference.publication_id:
            reasons.append(changed)
        elif reason := stale_reason_for(source):
            reasons.append(f"{subject}: {reason}")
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

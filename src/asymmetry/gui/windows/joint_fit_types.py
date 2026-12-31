"""What the joint-fit window is given to list, and what it hands back with a fit."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from asymmetry.core.fitting.composite import CompositeModel
from asymmetry.core.representation.base import RepresentationType


@dataclass(frozen=True)
class JointSeriesEntry:
    """One recorded series, as the joint-fit window lists it.

    Built by the host from the :class:`~asymmetry.core.representation.project_model.ProjectModel`
    so the window never holds it. ``members`` is the series' *live* effective
    membership (group members minus its own exclusions), which is what the
    overlap rule must be decided on — a stale snapshot would let two series
    that now share a run be ticked together. ``blocked_reason`` carries the
    reasons the host can see on its own (a detector-group series, a computed
    series with no model); the overlap reason is the window's to compute,
    because it depends on what is ticked.
    """

    batch_id: str
    label: str
    rep_type: RepresentationType
    model_text: str
    members: tuple[int, ...]
    status: str
    blocked_reason: str
    model: CompositeModel | None
    #: ``{parameter: "global"|"local"|"fixed"}`` — this series' roles (D4).
    roles: Mapping[str, str]
    #: This series' :attr:`FitSeries.recipe` (seeds, bounds, window) — D6.
    recipe: Mapping[str, Any]
    #: The short name ``naming.joint_member_name`` resolves for this series
    #: (its own label, else its data group's name, else its model label) —
    #: what the joint fit's default label is built from, instead of
    #: *label*'s full ``"<model> · <fit-range>[ · <group>]"`` form (D11). Not
    #: collision-resolved on its own: :func:`_member_default_labels` falls
    #: back to *label* for any two ticked entries that share a short_label.
    short_label: str

    def global_params(self) -> list[str]:
        """The parameters this series may contribute to a shared row (D4)."""
        return [name for name, role in self.roles.items() if role == "global"]


@dataclass(frozen=True)
class JointFitLaunch:
    """Frozen members, models and constraints used to interpret completion."""

    joint_id: str | None
    label: str
    rep_type: RepresentationType
    member_batch_ids: tuple[str, ...]
    #: Shared rows carry the launch-time constraints.
    shared_rows: tuple[dict[str, Any], ...]
    models: Mapping[str, CompositeModel]
    global_params: Mapping[str, tuple[str, ...]]
    #: ``{series: {run: set key}}``, empty for a series that shares nothing within sets.
    run_sets: Mapping[str, Mapping[int, int]]

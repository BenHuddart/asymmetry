"""The role each parameter takes in the global-fit form when a candidate is applied.

A field held at the magnet's setting belongs to its run, not to the series. The
form's File role reads it from each run again, so a later fit that adds a run
holds that run at its own field; Fixed would hold it at the first run's.
"""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from typing import TYPE_CHECKING

from asymmetry.core.data.dataset import MuonDataset
from asymmetry.core.fitting.fit_wizard import _ZERO_LONGITUDINAL_FIELD_MAX_GAUSS
from asymmetry.core.fitting.parameters import split_parameter_name
from asymmetry.core.fitting.recipe_inputs import file_parameter_value

if TYPE_CHECKING:
    from asymmetry.core.fitting.global_fit_wizard import GlobalCandidateAssessment


def _held_and_recorded(
    assessment: GlobalCandidateAssessment, name: str, datasets: Sequence[MuonDataset]
) -> Iterator[tuple[MuonDataset, float, float | None]]:
    """Each run with the value ``name`` was held at and the one its file records."""
    base_name, _index = split_parameter_name(name)
    for dataset in datasets:
        parameters = assessment.fit_results_by_run[int(dataset.run_number)].parameters
        yield dataset, parameters[name].value, file_parameter_value(dataset, base_name)


def _same_field(held: float, recorded: float | None) -> bool:
    """Equal up to the sign of the setpoint and the offset the wizard takes as zero field."""
    return (
        recorded is not None
        and abs(abs(held) - abs(recorded)) <= _ZERO_LONGITUDINAL_FIELD_MAX_GAUSS
    )


def form_roles(
    assessment: GlobalCandidateAssessment, datasets: Sequence[MuonDataset]
) -> dict[str, str]:
    """:attr:`applied_roles` with File for a field held at each run's own value."""
    roles = dict(assessment.applied_roles)
    for name in assessment.fixed_param_names:
        rows = list(_held_and_recorded(assessment, name, datasets))
        if len({held for _dataset, held, _recorded in rows}) > 1 or all(
            _same_field(held, recorded) for _dataset, held, recorded in rows
        ):
            roles[name] = "File"
    return roles


def file_role_warnings(
    assessment: GlobalCandidateAssessment, datasets: Sequence[MuonDataset]
) -> list[str]:
    """The runs that the File role would hold at another field than this candidate did.

    A run labelled zero field is fitted at zero whatever setpoint it records.
    """
    roles = form_roles(assessment, datasets)
    return [
        f"Run {dataset.run_label}: this fit held {name} at {held:g} G, but File uses the "
        f"recorded {recorded:g} G. A new fit in the global fit tab will differ."
        for name in assessment.fixed_param_names
        if roles[name] == "File"
        for dataset, held, recorded in _held_and_recorded(assessment, name, datasets)
        if recorded is not None and not _same_field(held, recorded)
    ]

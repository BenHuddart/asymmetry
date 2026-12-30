"""Cut and reduce Data Browser period rows on a cancellable worker."""

from __future__ import annotations

from collections.abc import Callable, Iterable
from functools import partial

from asymmetry.core.data.dataset import MuonDataset
from asymmetry.core.io.period_entries import period_entry
from asymmetry.core.project.calibration import PreparedGrouping, calibration_values
from asymmetry.core.project.preparation import PreparedProject
from asymmetry.core.project.profiles import GroupingProfile
from asymmetry.core.project.restore import project_reference, restore_grouping_request
from asymmetry.core.representation.project_model import ProjectModel
from asymmetry.gui.panels.period_rows import PeriodRequest
from asymmetry.gui.tasks import check_task_cancelled
from asymmetry.gui.utils.scientific_input import ScientificInputDialog


def reduce_period_entries(
    requests: list[PeriodRequest],
    saved_grouping: Callable[[MuonDataset], dict],
    profiles: list[GroupingProfile],
    *,
    datasets: Iterable[MuonDataset],
    references: dict,
    parent,
) -> list[MuonDataset] | None:
    """Reduce each requested period with its run's grouping; ``None`` when cancelled.

    *saved_grouping* gives the grouping a project records for a dataset. Applying it
    through the project's own restore makes a new row and a reopened one identical.
    """
    datasets, references = tuple(datasets), dict(references)

    def build(worker):
        checkpoint = partial(check_task_cancelled, worker)
        resolver = partial(
            project_reference, None, datasets=datasets, cache=references, checkpoint=checkpoint
        )
        entries = []
        for request in requests:
            checkpoint()
            entry = period_entry(*request)
            grouping = saved_grouping(entry)
            overrides = grouping.get("grouping_overrides")
            restore_grouping_request(
                entry,
                grouping,
                PreparedProject(
                    state={},
                    profiles=profiles,
                    model=ProjectModel(),
                    studies={},
                    groupings=(
                        {entry.run_number: PreparedGrouping(calibration_values(overrides))}
                        if overrides is not None
                        else {}
                    ),
                ),
                reference_resolver=resolver,
                checkpoint=checkpoint,
            )
            entries.append(entry)
        return entries

    dialog = ScientificInputDialog(parent, "Reducing periods…", "Period reduction")
    try:
        return dialog.run(build, show_after_ms=400)
    finally:
        dialog.deleteLater()

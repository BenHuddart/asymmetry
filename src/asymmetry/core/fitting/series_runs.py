"""Stretches of neighbouring runs in an ordered series, and how they are labelled."""

from __future__ import annotations

from asymmetry.core.data.dataset import MuonDataset


def longest_ordered_run_cluster(
    datasets: list[MuonDataset],
    run_numbers: tuple[int, ...],
) -> tuple[int, ...]:
    if not run_numbers:
        return ()

    run_number_set = set(run_numbers)
    best_cluster: list[int] = []
    current_cluster: list[int] = []
    for dataset in datasets:
        run_number = int(dataset.run_number)
        if run_number in run_number_set:
            current_cluster.append(run_number)
            continue
        if len(current_cluster) > len(best_cluster):
            best_cluster = current_cluster.copy()
        current_cluster.clear()
    if len(current_cluster) > len(best_cluster):
        best_cluster = current_cluster.copy()
    return tuple(best_cluster)


def run_label_span(
    datasets: list[MuonDataset],
    run_numbers: tuple[int, ...],
) -> str:
    if not run_numbers:
        return "the series"
    label_by_run = {int(dataset.run_number): dataset.run_label for dataset in datasets}
    start_label = label_by_run.get(run_numbers[0], str(run_numbers[0]))
    end_label = label_by_run.get(run_numbers[-1], str(run_numbers[-1]))
    if start_label == end_label:
        return start_label
    return f"{start_label}-{end_label}"

"""Source locations used for run-number ownership during desktop imports."""

import os
from collections.abc import Iterable, Mapping

from PySide6.QtWidgets import QMessageBox

from asymmetry.core.data.dataset import MuonDataset
from asymmetry.core.io.period_entries import bound_period_mode


def normalise_source_path(path: str) -> str:
    """Compare source locators independently of spelling and symbolic links."""
    return os.path.normcase(os.path.realpath(path)) if path else ""


def dataset_source_file(dataset: MuonDataset) -> str:
    """Return the acquisition path, using metadata for curve-only imports."""
    path = dataset.run.source_file if dataset.run is not None else ""
    return str(path or dataset.metadata.get("source_file") or "")


def first_run_source_collision(
    existing: Mapping[int, MuonDataset], incoming: Iterable[MuonDataset]
) -> str | None:
    """Find a row whose run number belongs to a different source."""
    for dataset in incoming:
        number = int(dataset.run_number)
        if number not in existing:
            continue
        current = dataset_source_file(existing[number])
        candidate = dataset_source_file(dataset)
        if normalise_source_path(current) != normalise_source_path(candidate):
            current_label = f'"{current}"' if current else "an in-memory dataset"
            if bound_period_mode(existing[number].run) is not None:
                current_label += f" as period row {existing[number].run_label}"
            candidate_label = f'"{candidate}"' if candidate else "an in-memory dataset"
            return (
                f"Run {number} is already loaded from {current_label}. "
                f"Could not load {candidate_label}. Use File → New Project for the other source."
            )
    return None


def run_numbers_from_source(datasets: Iterable[MuonDataset], path: str) -> list[int]:
    """Run numbers of the *datasets* read from the file at *path*."""
    target = normalise_source_path(path)
    return [
        int(dataset.run_number)
        for dataset in datasets
        if normalise_source_path(dataset_source_file(dataset)) == target
    ]


def release_period_numbers(window, incoming: Iterable[MuonDataset]) -> None:
    """Move unused period rows off *incoming* run numbers, with their recorded reductions."""
    moved = window._data_browser.release_period_numbers(incoming)
    for number in moved:
        window._project_model.datasets.pop(number, None)
        window._maxent_panel_state_by_run.pop(number, None)
        window._fourier_group_phase_state_by_run.pop(number, None)
    window._capture_time_results(list(moved.values()))


def ask_to_update_loaded_file(parent, run_numbers: list[int]) -> QMessageBox.StandardButton:
    """Ask whether to read a loaded file again; closing the question means No."""
    buttons = QMessageBox.StandardButton
    run_numbers_text = ", ".join(str(rn) for rn in sorted(run_numbers))
    answer = QMessageBox.question(
        parent,
        "Data File Already Loaded",
        "This data file is already in the Data Browser.\n\n"
        f"Run number(s): {run_numbers_text}\n\n"
        "Do you want to update this dataset and overwrite the existing one?",
        buttons.Yes | buttons.No | buttons.YesToAll,
        buttons.No,
    )
    return answer if answer in {buttons.Yes, buttons.YesToAll} else buttons.No

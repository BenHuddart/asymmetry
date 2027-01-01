"""Select saved records and assess their currentness for text reports."""

from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass
from functools import cache, partial
from pathlib import Path

from PySide6.QtWidgets import QFileDialog, QMessageBox

from asymmetry.core.data.dataset import MuonDataset, Run
from asymmetry.core.fitting.fit_log import FitLog
from asymmetry.core.fitting.input_attribution import (
    recorded_fit_observations,
    source_context_status,
)
from asymmetry.core.representation import FitSeries, FitSlot, Representation, RepresentationType
from asymmetry.core.representation.project_model import ProjectModel
from asymmetry.core.transform.rotating_frame import ROTATED_PROJECTIONS
from asymmetry.gui.export_paths import default_export_path, remember_export_path
from asymmetry.gui.utils import fit_inputs
from asymmetry.gui.utils.reduction_cache import array_content_key
from asymmetry.gui.utils.series_trends import dataset_projection

FitReportBinding = tuple[int, Representation, str | None]
FitObservation = Callable[[], tuple[MuonDataset, ...]]


class ReportVerification:
    """Own one set of input checks and honor cancellation for the whole export."""

    def __init__(self, read: fit_inputs.InputContent) -> None:
        self._read = read
        self._fingerprints: dict[tuple[int, ...], tuple[tuple, tuple]] = {}
        self.cancelled = False

    def content(self, arrays: tuple) -> tuple | None:
        if self.cancelled:
            return None
        key = tuple(map(id, arrays))
        if key in self._fingerprints:
            return self._fingerprints[key][1]
        result = self._read(arrays)
        if result is None:
            self.cancelled = True
        else:
            self._fingerprints[key] = arrays, result
        return result


@dataclass(frozen=True)
class SavedFit:
    binding: FitReportBinding
    slot: FitSlot


@dataclass(frozen=True)
class SpectralMember:
    series: FitSeries
    member: int


FitReportEntry = tuple[str, dict, SavedFit | SpectralMember]


def entries(
    project: ProjectModel, series_name: Callable[[FitSeries], str]
) -> Iterator[FitReportEntry]:
    """Yield saved single fits and fitted spectral-series members in report order."""
    for run_number, container in sorted(project.datasets.items()):
        for rep_type, representation in container.by_type.items():
            for projection, slot in representation.iter_fit_slots():
                record = slot.result
                if record and record.get("parameters"):
                    suffix = f" · {projection}" if projection else ""
                    title = f"Run {run_number} · {rep_type.value}{suffix}"
                    source = SavedFit((run_number, representation, projection), slot)
                    yield f"{title} · {representation.fit_name(slot)}", record, source
    for series in project.batches.values():
        if series.rep_type.domain != "frequency" or series.is_computed:
            continue
        label = series.label or series_name(series)
        for run_number, record in series.results_by_run.items():
            source = SpectralMember(series, run_number)
            yield f"Run {run_number} · {series.rep_type.value} · {label}", record, source


def remember_outgoing_lab_fit(window, next_projection: str) -> None:
    """Capture the bound lab fit before applying the newly selected pair."""
    dataset = window._current_dataset
    if dataset is None or next_projection in ROTATED_PROJECTIONS:
        return
    _, previous = window._vector_axis_state_for_dataset(dataset)
    if previous is None or previous == next_projection:
        return
    representation = window._project_model.representation(
        dataset.run_number, RepresentationType.TIME_FB_ASYMMETRY
    )
    if representation is not None:
        fit_inputs.remember_selected_projection(
            window._fit_dataset_memo,
            dataset,
            previous,
            window._plot_panel.get_bunch_factor(),
            representation.fit_set(previous).fits,
        )


def saved_fit_observations(
    window,
    binding: FitReportBinding,
    *,
    active: FitReportBinding | None,
    runs: tuple[Run, ...],
    verification: ReportVerification,
) -> tuple[MuonDataset, ...]:
    """Read current prepared observations without triggering a reduction."""
    run_number, representation, projection = binding
    if representation.rep_type.domain == "frequency":
        if binding == active:
            current = window._frequency_plot_panel._current_dataset
            return (current,) if current is not None else ()
        return tuple(window._cached_frequency_spectra(run_number, representation.rep_type))
    source = window._data_browser.get_dataset(run_number)
    if binding == active:
        source = window._current_dataset
    if source is None or representation.rep_type != RepresentationType.TIME_FB_ASYMMETRY:
        return ()
    bunch = window._plot_panel.get_bunch_factor()
    snapshot = window._frame_snapshot(source) if projection in ROTATED_PROJECTIONS else None
    if bunch == 1 and projection not in ROTATED_PROJECTIONS and binding == active:
        current = window._single_fit_source(source, projection)
    elif (
        bunch == 1
        and projection not in ROTATED_PROJECTIONS
        and projection in (None, window._vector_axis_state_for_dataset(source)[1])
    ):
        current = source
    else:
        current = fit_inputs.prepared_observation(
            window._fit_dataset_memo, source, (projection, bunch, snapshot), verification.content
        )
    if (
        not verification.cancelled
        and current is not None
        and fit_inputs.observation_is_current(current, source, runs, verification.content)
    ):
        return (current,)
    return ()


def format_report(
    entries: Sequence[FitReportEntry],
    observation_for: Callable[[FitReportBinding], tuple[MuonDataset, ...]],
    saved_stale_reason: Callable[[int, FitSlot, FitObservation], str],
    spectra_for: Callable[[int, RepresentationType], list[MuonDataset]],
    group_for: Callable[[str], object],
    source_for: Callable[[int], MuonDataset | None],
    verification: ReportVerification,
) -> str | None:
    observation_for = cache(observation_for)
    spectra_for = cache(spectra_for)

    @cache
    def series_matches(series: FitSeries) -> dict[int, bool]:
        matches = {}
        for member, record in series.results_by_run.items():
            run = series.source_run_for(member)
            spectrum = (
                next(iter(spectra_for(run, series.rep_type)), None) if run is not None else None
            )
            matches[member] = (
                spectrum is not None
                and "spectrum_source_projection" in record
                and record["spectrum_source_projection"] == dataset_projection(spectrum)
                and recorded_fit_observations(record, spectrum) is not None
                and source_context_status(record.get("input_attribution"), source_for(run))
                in {"matched", "in_memory"}
            )
        if series.is_global():
            group = group_for(series.group_id) if series.group_id is not None else None
            fitted = series.last_fitted_members or series.member_run_numbers
            if (
                (series.group_id is not None and group is None)
                or series.is_stale(group)
                or not all(matches.get(member, False) for member in fitted)
                or not all(matches.values())
            ):
                return dict.fromkeys(matches, False)
        return matches

    historical = []
    for _, _, source in entries:
        if isinstance(source, SpectralMember):
            historical.append(not series_matches(source.series)[source.member])
        else:
            binding = source.binding
            historical.append(
                bool(saved_stale_reason(binding[0], source.slot, partial(observation_for, binding)))
            )
        if verification.cancelled:
            return None
    return FitLog().format_report(
        (record for _, record, _ in entries),
        header=f"Asymmetry fit report — {len(entries)} fit(s)",
        titles=(title for title, _, _ in entries),
        historical=historical,
    )


def export_report(window) -> None:
    """Write the saved fit records to a human-readable text report."""
    errors = [
        f"Run {dataset.run_number}: {dataset.metadata['correction_error']}"
        for dataset in window._data_browser.get_all_datasets()
        if dataset.metadata.get("correction_error")
    ]
    if errors:
        QMessageBox.warning(window, "Corrections incomplete", "\n".join(errors))
        return
    records = window._collect_latest_fit_records()
    if not records:
        window._log_panel.log("No fits to export.")
        return
    path, _ = QFileDialog.getSaveFileName(
        window,
        "Export fit report",
        default_export_path("fit_report.txt"),
        "Text files (*.txt);;All files (*)",
    )
    if not path:
        return
    runs = tuple(
        dataset.run
        for dataset in window._data_browser.get_all_datasets()
        if dataset.run is not None
    )
    verification = ReportVerification(partial(array_content_key, parent=window))
    report = format_report(
        records,
        partial(
            saved_fit_observations,
            window,
            active=window._bound_saved_fits(),
            runs=runs,
            verification=verification,
        ),
        window._saved_fit_stale_reason,
        window._cached_frequency_spectra,
        window._project_model.data_group,
        window._data_browser.get_dataset,
        verification,
    )
    if report is None:
        window._log_panel.log("Fit report export cancelled.", tag="fit")
        return
    try:
        Path(path).write_text(report, encoding="utf-8")
    except OSError as exc:
        window._log_panel.error(f"Could not write the fit report: {exc}")
        return
    remember_export_path(path)
    window._log_panel.log(f"Exported fit report ({len(records)} fits) to {path}", tag="fit")

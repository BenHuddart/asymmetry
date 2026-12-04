"""Retain prepared time-fit observations and the most recent range for each view."""

import weakref
from collections.abc import Callable
from copy import deepcopy
from dataclasses import dataclass, field, replace
from functools import partial

from asymmetry.core.data.dataset import Histogram, MuonDataset, Run
from asymmetry.core.fitting.input_attribution import saved_fit_matches
from asymmetry.core.fourier.group_preparation import histogram_grid_identity
from asymmetry.core.instruments.source import source_for_run
from asymmetry.core.io.reference_selection import (
    reference_selection,
    reference_source,
    resolve_loaded_reference,
)
from asymmetry.core.representation import FitSlot
from asymmetry.core.transform.background import resolve_background_mode
from asymmetry.core.transform.corrections import BackgroundReference
from asymmetry.core.transform.deadtime import file_deadtime_table
from asymmetry.core.transform.grouping import good_frames
from asymmetry.core.transform.preparation import HistogramObservation, observation_histograms
from asymmetry.core.transform.projections import reduction_identity
from asymmetry.core.transform.reference_scale import ReferenceExposure
from asymmetry.core.transform.reference_timing import ReferenceTiming
from asymmetry.core.transform.rotating_frame import (
    ROTATED_PROJECTIONS,
    FrameSnapshot,
    run_period_weights,
)
from asymmetry.gui.utils.reduction_cache import (
    array_content_key,
    histogram_array_fingerprints,
    histogram_arrays,
)
from asymmetry.gui.widgets.rotating_frame_bar import FRAME_METADATA_KEY

INPUT_WITNESS_KEY = "prepared_fit_input_witness"
_LAB_SOURCE_STATE_KEY = "published_lab_input_state"
InputContent = Callable[[tuple], tuple | None]

FitWindow = tuple[float | None, float | None]
FitView = tuple[str | None, int, FrameSnapshot | None]


@dataclass
class PreparedFit:
    view: FitView
    analysis: MuonDataset | None
    window: FitWindow
    crop: MuonDataset | None
    curve_content: tuple | None


@dataclass
class FitInputs:
    source_arrays: tuple[int, ...]
    views: dict[str | None, PreparedFit] = field(default_factory=dict)
    plotted: dict[str, tuple[FitView, MuonDataset]] = field(default_factory=dict)
    selected: dict[str, tuple[FitView, MuonDataset]] = field(default_factory=dict)


def _source_arrays(dataset: MuonDataset) -> tuple[int, ...]:
    return tuple(
        map(
            id,
            (
                dataset.time,
                dataset.asymmetry,
                dataset.error,
                dataset.run,
                dataset.histogram_observation,
                dataset.effective_recipe,
                dataset.ratio_validity,
                dataset.counting_noise,
            ),
        )
    )


def _curve_content(dataset: MuonDataset, view: FitView, content_for: InputContent) -> tuple | None:
    if view[1] == 1 or view[2] is not None or dataset.histogram_observation is not None:
        return ()
    validity = dataset.ratio_validity
    arrays = (
        dataset.time,
        dataset.asymmetry,
        dataset.error,
        validity.reasons if validity is not None else None,
    )
    return content_for(arrays)


def _source_inputs(memo: dict[int, FitInputs], dataset: MuonDataset) -> FitInputs:
    key = id(dataset)
    arrays = _source_arrays(dataset)
    inputs = memo.get(key)
    if inputs is None:
        weakref.finalize(dataset, memo.pop, key, None)
        inputs = memo[key] = FitInputs(arrays)
    elif inputs.source_arrays != arrays:
        # The selected curve can change while the same lab cohort is still displayed.
        inputs.source_arrays = arrays
        inputs.views.clear()
    return inputs


def _same_view(saved: FitView, current: FitView) -> bool:
    return saved[:2] == current[:2] and (
        saved[2] is current[2]
        or (saved[2] is not None and current[2] is not None and saved[2].same_rotation(current[2]))
    )


@dataclass(frozen=True)
class HistogramWitness:
    grid: tuple
    good_bins: tuple
    content: tuple

    @classmethod
    def capture(cls, histograms: list[Histogram], content: tuple):
        return cls(
            histogram_grid_identity(histograms),
            tuple((h.good_bin_start, h.good_bin_end) for h in histograms),
            content,
        )

    def matches(self, histograms: list[Histogram], content_for: InputContent) -> bool:
        return (
            histogram_grid_identity(histograms) == self.grid
            and tuple((h.good_bin_start, h.good_bin_end) for h in histograms) == self.good_bins
            and content_for(histogram_arrays(histograms)) == self.content
        )


@dataclass(frozen=True)
class ReferenceWitness:
    selector: dict
    reference: BackgroundReference
    acquired: HistogramWitness

    @classmethod
    def capture(cls, selector: dict, reference: BackgroundReference, content: tuple):
        return cls(
            selector,
            replace(reference, histograms=[]),
            HistogramWitness.capture(reference.histograms, content),
        )

    def matches(self, runs: tuple[Run, ...], content_for: InputContent) -> bool:
        reference = self.reference
        run = resolve_loaded_reference(runs, self.selector, advisory=True)
        if run is None or run.source_binding.observed != reference.content_identity:
            return False
        selected = reference_selection(run)
        if (
            reference_source(selected["source_file"]) != reference_source(reference.source_file)
            or selected["run_number"] != reference.run_number
            or selected["period_number"] != reference.period_number
        ):
            return False
        grouping = run.grouping
        return (
            ReferenceTiming.from_grouping(
                run.histograms, grouping, run.metadata, source=source_for_run(run)
            )
            == reference.timing
            and good_frames(grouping, default=0.0) == (reference.deadtime_normaliser or 0.0)
            and tuple(file_deadtime_table(grouping)) == reference.file_dead_time_us
            and ReferenceExposure.from_grouping(grouping) == reference.scaling.reference
            and self.acquired.matches(run.histograms, content_for)
        )


def reference_selector(grouping: dict) -> dict:
    """Retain what the request selects before resolution fills historical fields."""
    request = grouping.get("background_run") or {}
    return {
        key: deepcopy(request[key])
        for key in (
            "source_file",
            "run_number",
            "legacy_run_number",
            "period_number",
            "period_mapping",
        )
        if key in request
    }


def projection_source_state(run: Run) -> tuple:
    """Read scalar authority independently of the selected lab axis."""
    return (
        reduction_identity(run.grouping),
        run_period_weights(run),
        run.source_binding.observed,
        run.instrument_choice,
    )


def record_lab_source(dataset: MuonDataset) -> None:
    """Retain the installed scalar state of the captured native lab reduction."""
    run, observation = dataset.run, dataset.histogram_observation
    if run is not None and observation is not None and run.grouping.get("vector_axis"):
        dataset.metadata[_LAB_SOURCE_STATE_KEY] = (
            observation.identity,
            projection_source_state(run),
        )


@dataclass(frozen=True)
class InputWitness:
    reference: ReferenceWitness | None
    sample: tuple[tuple, HistogramWitness] | None = None

    @classmethod
    def projection(
        cls, run: Run, reference: BackgroundReference | None, selector: dict, cancel_check
    ):
        histograms = observation_histograms(run)
        sample = HistogramWitness.capture(
            histograms,
            histogram_array_fingerprints(histogram_arrays(histograms), cancel_check=cancel_check),
        )
        captured = (
            None
            if reference is None
            else ReferenceWitness.capture(
                selector,
                reference,
                histogram_array_fingerprints(
                    histogram_arrays(reference.histograms), cancel_check=cancel_check
                ),
            )
        )
        return cls(captured, (projection_source_state(run), sample))

    def matches(self, run: Run, runs: tuple[Run, ...], content_for: InputContent) -> bool:
        if self.sample is not None:
            state, sample = self.sample
            if state != projection_source_state(run) or not sample.matches(
                observation_histograms(run), content_for
            ):
                return False
        return self.reference is None or self.reference.matches(runs, content_for)


@dataclass(frozen=True)
class SelectedInputWitness:
    state: tuple
    observation: HistogramObservation
    reference: ReferenceWitness | None

    def matches(self, run: Run, runs: tuple[Run, ...], content_for: InputContent) -> bool:
        if self.state != projection_source_state(run):
            return False
        histograms = observation_histograms(self.observation.source)
        content = content_for(histogram_arrays(histograms))
        if content is None or not HistogramWitness.capture(histograms, content).matches(
            observation_histograms(run), content_for
        ):
            return False
        if self.reference is not None:
            return self.reference.matches(runs, content_for)
        return _captured_reference_is_current(run, self.observation, runs, content_for)


def _captured_reference_is_current(
    run: Run,
    observation: HistogramObservation | None,
    runs: tuple[Run, ...],
    content_for: InputContent,
) -> bool:
    if (
        not run.grouping.get("background_correction")
        or resolve_background_mode(run.grouping) != "reference_run"
    ):
        return True
    captured = observation.reference if observation is not None else None
    if captured is None or (content := content_for(histogram_arrays(captured.histograms))) is None:
        return False
    return ReferenceWitness.capture(
        reference_selector(observation.source.grouping), captured, content
    ).matches(runs, content_for)


def observation_is_current(
    analysis: MuonDataset,
    source: MuonDataset,
    runs: tuple[Run, ...],
    content_for: InputContent,
) -> bool:
    """Check the provenance of this prepared observation without a new reduction."""
    run = source.run
    if run is None:
        return True
    if witness := analysis.metadata.get(INPUT_WITNESS_KEY):
        return witness.matches(run, runs, content_for)
    return _captured_reference_is_current(run, source.histogram_observation, runs, content_for)


def retire_reference_input(memo: dict[int, FitInputs], dataset: MuonDataset) -> None:
    """Discard prepared views after an accepted change to their reference."""
    if inputs := memo.get(id(dataset)):
        inputs.views.clear()
        inputs.plotted.clear()
        inputs.selected.clear()


def remember_plotted_projections(
    memo: dict[int, FitInputs],
    sources: list[MuonDataset],
    analyses: dict[str, list[MuonDataset | None]],
    bunch: int,
) -> None:
    """Keep compact evidence from the actual vector cohort prepared for display."""
    by_run = {source.run_number: _source_inputs(memo, source) for source in sources}
    for projection, curves in analyses.items():
        for curve in curves:
            if curve is not None:
                view = projection, bunch, curve.metadata.get(FRAME_METADATA_KEY)
                by_run[curve.run_number].plotted[projection] = view, curve.fit_record()


def prepared_observation(
    memo: dict[int, FitInputs], dataset: MuonDataset, view: FitView, content_for: InputContent
) -> MuonDataset | None:
    """Read a bound observation or an independently prepared plot candidate."""
    inputs = memo.get(id(dataset))
    if inputs is None:
        return None
    prepared = (
        inputs.views.get(view[0]) if inputs.source_arrays == _source_arrays(dataset) else None
    )
    if (
        prepared is not None
        and _same_view(prepared.view, view)
        and prepared.curve_content is not None
        and prepared.curve_content == _curve_content(dataset, view, content_for)
    ):
        return dataset if prepared.analysis is None else prepared.analysis
    for collection in (inputs.selected, inputs.plotted):
        record = collection.get(view[0])
        if record is not None and _same_view(record[0], view):
            return record[1]
    return None


def remember_selected_projection(
    memo: dict[int, FitInputs],
    dataset: MuonDataset,
    projection: str,
    bunch: int,
    fits: tuple[FitSlot, ...],
) -> None:
    """Retain the actual fitted Single input before another lab pair replaces it."""
    observation = dataset.histogram_observation
    run = dataset.run
    if not fits or observation is None or run is None:
        return
    arrays = _source_arrays(dataset)
    view = projection, bunch, None
    inputs = memo.get(id(dataset))
    if inputs is None or inputs.source_arrays != arrays:
        return
    prepared = inputs.views.get(projection)
    candidate = dataset if bunch == 1 else None
    if prepared is not None and prepared.view == view and prepared.analysis is not None:
        candidate = prepared.analysis
    if not any(saved_fit_matches(slot, candidate) for slot in fits):
        return

    witness = candidate.metadata.get(INPUT_WITNESS_KEY)
    reference = witness.reference if witness is not None else None
    published = dataset.metadata.get(_LAB_SOURCE_STATE_KEY)
    state = (
        published[1]
        if published is not None and published[0] == observation.identity
        else projection_source_state(observation.source)
    )
    recorded = SelectedInputWitness(state, observation, reference)
    inputs.selected[projection] = (
        view,
        replace(
            candidate.fit_record(), metadata=candidate.metadata | {INPUT_WITNESS_KEY: recorded}
        ),
    )


def fit_crop(
    memo: dict[int, FitInputs],
    dataset: MuonDataset,
    view: FitView,
    window: FitWindow,
    prepare: Callable[[], MuonDataset | None],
    crop_to_window: Callable[[MuonDataset, FitWindow], MuonDataset],
    metadata: dict,
    content_for: InputContent,
) -> MuonDataset | None:
    """Use the current prepared observation and update its range independently."""
    arrays = _source_arrays(dataset)
    content = _curve_content(dataset, view, content_for)
    inputs = _source_inputs(memo, dataset)
    prepared = inputs.views.get(view[0])
    if (
        prepared is not None
        and prepared.view == view
        and prepared.window == window
        and content is not None
        and prepared.curve_content == content
    ):
        if prepared.crop is None:
            return dataset
        prepared.crop.metadata = dict(dataset.metadata) | metadata
        if None not in window:
            prepared.crop.metadata["fit_range"] = window
        return prepared.crop
    analysis = prepare()
    if analysis is None or _source_arrays(dataset) != arrays:
        return None
    crop = crop_to_window(analysis, window)
    inputs.views[view[0]] = PreparedFit(
        view,
        None if analysis is dataset else analysis.fit_record(),
        window,
        None if crop is dataset else crop,
        content,
    )
    return crop


def prepare_fit_dataset(
    window,
    dataset: MuonDataset | None,
    fit_range: FitWindow | None = None,
    *,
    projection: str | None = None,
) -> MuonDataset | None:
    """Memoise *window*'s current reduction, projection, and requested fit range."""
    if dataset is None or dataset.metadata.get("correction_error") is not None:
        return None
    snapshot = window._frame_snapshot(dataset) if projection in ROTATED_PROJECTIONS else None
    if projection in ROTATED_PROJECTIONS and snapshot is None:
        return None
    rotated_tags = (
        {} if snapshot is None else {"projection": projection, FRAME_METADATA_KEY: snapshot}
    )
    plot_window = window._plot_panel.get_fit_range()
    if fit_range is None:
        requested = plot_window
    else:
        requested = tuple(
            current if bound is None else float(bound)
            for current, bound in zip(plot_window, fit_range, strict=True)
        )

    def prepare() -> MuonDataset | None:
        if snapshot is None:
            return window._plot_panel.get_analysis_dataset(dataset)
        curves = window._rotated_curves(dataset, snapshot)
        if curves is None:
            return None
        source = curves[projection]
        source.metadata = (
            dict(dataset.metadata)
            | rotated_tags
            | {INPUT_WITNESS_KEY: source.metadata[INPUT_WITNESS_KEY]}
        )
        return window._plot_panel.get_analysis_dataset(source)

    return fit_crop(
        window._fit_dataset_memo,
        dataset,
        (projection, window._plot_panel.get_bunch_factor(), snapshot),
        requested,
        prepare,
        window._plot_panel.get_fit_dataset,
        rotated_tags,
        partial(array_content_key, parent=window),
    )


def active_frequency_fit_dataset(window) -> MuonDataset | None:
    """Return the active frequency spectrum cropped to the Single fit range."""
    panel = window._frequency_plot_panel
    if (
        (key := window._frequency_display_key) is None
        or key[1] != window._active_frequency_rep_type()
        or key in window._frequency_recompute_inflight
        or (dataset := panel._current_dataset) is None
        or not any(dataset is spectrum for spectrum in window._cached_frequency_spectra(*key))
    ):
        return None
    return panel.get_fit_dataset(panel.get_analysis_dataset(dataset))

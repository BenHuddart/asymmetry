"""Adapt applied vector requests to the authoritative core projection cohort."""

from dataclasses import replace
from functools import partial

from asymmetry.core import computation
from asymmetry.core.instrument import (
    PROJECTION_TINTS,
    TRANSVERSE_PROJECTION_TINTS,
    active_projection_pairs,
    projection_memberships,
)
from asymmetry.core.project.profiles import profile_fingerprint_for_run
from asymmetry.core.transform.background import resolve_background_mode, resolve_facility
from asymmetry.core.transform.corrections import CorrectionUnavailableError
from asymmetry.core.transform.preparation import observation_histograms
from asymmetry.core.transform.projections import (
    reduce_selected_projections,
    rotate_selected_projections,
)
from asymmetry.core.transform.reduce import (
    asymmetry_reduction_metadata,
    correction_flags_from_grouping,
)
from asymmetry.gui.utils.fit_inputs import INPUT_WITNESS_KEY, InputWitness, reference_selector
from asymmetry.gui.utils.reduction_cache import prepare_histogram_operation
from asymmetry.gui.widgets.rotating_frame_bar import FRAME_METADATA_KEY


def view_projection_memberships(datasets):
    """Use the recorded instrument and applied pair to place each run in the view."""
    return projection_memberships(
        [
            dict(ds.run.grouping, instrument=profile_fingerprint_for_run(ds.run).instrument)
            if ds.run is not None
            else {}
            for ds in datasets
        ]
    )


def projection_specs(datasets, labels):
    """Choose view colours from the active runs, then the instrument palette."""
    tints = {}
    for ds in datasets:
        if ds.run is not None:
            for projection in ds.run.grouping.get("projections") or ():
                if (
                    isinstance(projection, dict)
                    and projection.get("label")
                    and projection.get("tint")
                ):
                    tints.setdefault(str(projection["label"]), str(projection["tint"]))
    specs = [{"label": label} for label in labels]
    for spec in specs:
        label = spec["label"]
        if (
            tint := tints.get(label)
            or PROJECTION_TINTS.get(label)
            or TRANSVERSE_PROJECTION_TINTS.get(label)
        ):
            spec["tint"] = tint
    return specs


def vector_axis_datasets(
    datasets, labels, memberships, reference_resolver, parent, *, prepare_project=None
):
    """Build each run's declared projections together, retaining shared noise."""
    axis_labels = list(labels) if labels else list(memberships)
    axis_map = {label: [] for label in axis_labels}
    for index, dataset in enumerate(datasets):
        selected = [label for label in axis_labels if index in memberships.get(label, ())]
        if not selected:
            continue
        run = dataset.run
        grouping = run.grouping
        pairs = active_projection_pairs(grouping)
        if len(pairs) < 2:
            axis_map[selected[0]].append(dataset)
            continue
        cohort = _prepare_vector(
            dataset,
            reference_resolver,
            parent,
            reduce_selected_projections,
            prepare_project=prepare_project,
        )
        if cohort is None:
            return None
        for label in selected:
            curve = cohort[label]
            axis_map[label].append(curve)
    return axis_map


def fit_projection_dataset(
    dataset, projection, cache, reference_resolver, parent, *, prepare_project=None
):
    """Prepare a lab fit projection from the run's captured histogram observation."""
    observation = dataset.histogram_observation

    def projected(snapshot, resolve_reference):
        cohort = _prepare_vector(
            snapshot,
            resolve_reference,
            parent,
            reduce_selected_projections,
            prepare_project=prepare_project,
        )
        return None if cohort is None else cohort[projection]

    if observation is None:
        return projected(dataset, reference_resolver)

    def prepare():
        snapshot = replace(dataset, run=observation.source)
        return projected(snapshot, lambda _: observation.reference)

    key = (observation.identity, projection, computation.COMPUTATION_REVISION)
    return cache.get_or_compute(dataset.run, "lab_fit_projection", key, prepare, _projection_bytes)


def bind_projection_conditions(curve, live):
    """Hand out the prepared projection with the live run's condition metadata."""
    return replace(
        curve,
        run=replace(curve.run, metadata=dict(live.run.metadata)),
        metadata=_projection_metadata(live, curve),
    )


def _projection_bytes(curve):
    """Count retained histogram buffers and sparse noise responses once."""
    observation = curve.histogram_observation
    histograms = observation_histograms(curve.run) + observation_histograms(observation.source)
    if observation.reference is not None:
        histograms.extend(observation.reference.histograms)
    buffers = [curve.time, curve.asymmetry, curve.error, curve.ratio_validity.reasons]
    buffers.extend(array for hist in histograms for array in (hist.counts, hist.count_variance))
    buffers.extend(
        hist.counting_observation.variance
        for hist in histograms
        if hist.counting_observation is not None
    )
    if curve.counting_noise is not None:
        for term in curve.counting_noise.terms:
            buffers.extend(
                (
                    term.observation.variance,
                    term.direct.data,
                    term.direct.indices,
                    term.direct.indptr,
                )
            )
            buffers.extend(array for estimator in term.estimators for array in estimator)
    return sum(array.nbytes for array in {id(a): a for a in buffers if a is not None}.values())


def _projection_metadata(dataset, curve):
    """Keep the projection, numerical metadata and selected window with the curve."""
    labels = {
        key: curve.metadata[key]
        for key in ("projection", "period_index", "fit_range")
        if key in curve.metadata
    }
    return (
        asymmetry_reduction_metadata(dataset.run.metadata | dataset.metadata, curve.metadata)
        | labels
    )


def _prepare_vector(dataset, reference_resolver, parent, operation, *, prepare_project=None):
    run = dataset.run
    grouping = run.grouping
    selector = reference_selector(grouping)
    flags = correction_flags_from_grouping(grouping)
    reference = None
    if flags.use_background and resolve_background_mode(grouping) == "reference_run":
        if prepare_project is None:
            reference = reference_resolver(grouping)
        elif dataset.histogram_observation is not None:
            reference = dataset.histogram_observation.reference
        if reference is None:
            raise CorrectionUnavailableError("The selected projection has no captured reference.")
        if prepare_project is not None:
            # The captured t0 table belongs to the original F/B detector pair.
            reference = replace(reference, resolved_timing=None)
    facility = resolve_facility(
        metadata=run.metadata, grouping=grouping, instrument_choice=run.instrument_choice
    )

    def prepare(cancel_check=None):
        witness = InputWitness.projection(run, reference, selector, cancel_check)
        return operation(
            run, facility=facility, reference=reference, cancel_check=cancel_check
        ), witness

    label = "Preparing vector projections…"
    result = (
        prepare_project(prepare, label=label)
        if prepare_project is not None
        else prepare_histogram_operation(
            run,
            reference=reference,
            parent=parent,
            prepare=prepare,
            label=label,
            context="Vector projection",
        )
    )
    if result is None:
        return None
    curves, witness = result
    for curve in curves.values():
        curve.metadata = _projection_metadata(dataset, curve) | {INPUT_WITNESS_KEY: witness}
    return curves


def rotated_vector_datasets(dataset, snapshot, reference_resolver, parent, *, prepare_project=None):
    """Obtain rotated display and fit observations from the same worker operation."""
    result = _prepare_vector(
        dataset,
        reference_resolver,
        parent,
        partial(rotate_selected_projections, frame=snapshot.frame, weights=snapshot.weights),
        prepare_project=prepare_project,
    )
    if result is None:
        return None
    for curve in result.values():
        curve.metadata[FRAME_METADATA_KEY] = snapshot
    return result

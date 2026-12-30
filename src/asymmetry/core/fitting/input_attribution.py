"""Durable attribution of fitted observations, separate from model structure."""

import json
from hashlib import sha256

import numpy as np

from asymmetry.core import computation
from asymmetry.core.data.reduction_recipe import numerical_recipe
from asymmetry.core.data.time_window import time_window_mask
from asymmetry.core.fitting.likelihood import GaussianObservations, gaussian_selection
from asymmetry.core.fitting.spectral_weights import SpectralWeightPolicy, spectral_weight_policy
from asymmetry.core.fourier.uncertainty import FIT_UNCERTAINTY_SCOPE


def fit_input_attribution(
    observations,
    dataset=None,
    *,
    window=None,
    error_oversampling=1.0,
    coupled_unit_weights=False,
):
    """Capture sampled values, errors and omission support without archiving arrays.

    Labels and model-screening metadata do not identify observations. The recipe
    identifies interpretation only; the digest also includes actual sampled bytes.
    This record neither verifies external files nor restores counting covariance.
    """
    gaussian = isinstance(observations, GaussianObservations)
    arrays = (
        (observations.time, observations.values, observations.sigma)
        if gaussian
        else (
            observations.time,
            observations.counts,
            *(() if observations.live_fraction is None else (observations.live_fraction,)),
        )
    )
    spectral = (
        observations.spectral_weighting.to_dict()
        if gaussian and observations.spectral_weighting is not None
        else None
    )
    recipe = dataset.effective_recipe if dataset is not None else None
    interpretation = numerical_recipe(recipe.to_dict()) if recipe is not None else None
    if interpretation is not None:
        # Exact sampled coordinates below own centre selection; keep value transforms.
        operations = interpretation.pop("curve_operations", [])
        operations = [op for op in operations if op["operation"] != "select_time_centres"]
        if operations:
            interpretation["curve_operations"] = operations
        if interpretation.get("operation") == "rotate_transverse":
            from asymmetry.core.transform.rotating_frame import FRAME_FIELDS, RotatingFrame

            frame = RotatingFrame.from_dict(interpretation["frame"])
            # Only the selected baseline and frame values interpret these observations.
            interpretation["frame"] = {
                key: interpretation["frame"][key] for key in FRAME_FIELDS
            } | {"combined_baseline": frame.combined_baseline(interpretation["weights"])}
    context = {
        "version": 1,
        "error_oversampling": error_oversampling,
        "objective": "gaussian" if gaussian else "poisson",
        "report": observations.report.to_dict()
        if gaussian and observations.report is not None
        else None,
        "interpretation": interpretation,
    }
    if spectral is not None:
        context["spectral_weighting"] = spectral
    digest = sha256(json.dumps(context, sort_keys=True, separators=(",", ":")).encode())
    for array in arrays:
        values = np.ascontiguousarray(array, dtype="<f8")
        digest.update(str(values.shape).encode())
        digest.update(values.tobytes())
    if gaussian and observations.support is not None:
        support = observations.support.time
        validity = observations.support.validity
    elif dataset is not None:
        lower, upper = window if window is not None else (None, None)
        inside = dataset.window_mask(lower, upper)
        support = dataset.time[inside]
        validity = (
            dataset.ratio_validity.select(inside) if dataset.ratio_validity is not None else None
        )
    else:
        lower, upper = window if window is not None else (None, None)
        support = observations.time[time_window_mask(observations.time, lower, upper)]
        validity = None
    digest.update(np.ascontiguousarray(support, dtype="<f8").tobytes())
    if validity is not None:
        digest.update(validity.reasons.tobytes())
    return {
        "identity": digest.hexdigest(),
        "computation_revision": dataset.computation_revision if dataset is not None else None,
        "error_oversampling": error_oversampling,
        "n": int(observations.time.size),
        "min": float(support.min()),
        "max": float(support.max()),
        "effective_recipe": recipe.to_dict() if recipe is not None else None,
        "uncertainty_scope": FIT_UNCERTAINTY_SCOPE
        if spectral is not None and not observations.uses_unit_weights
        else None,
        **({"spectral_weighting": spectral} if spectral is not None else {}),
        **({"coupled_unit_weights": True} if coupled_unit_weights else {}),
    }


def saved_fit_matches(slot, dataset):
    """Check whether the saved fit's observations and source context still match."""
    return saved_fit_observations(slot, dataset) is not None


def saved_fit_observations(slot, dataset) -> GaussianObservations | None:
    """Restore exactly the verified observations used for the saved Gaussian fit."""
    return recorded_fit_observations(slot.result or {}, dataset)


def recorded_fit_observations(summary, dataset) -> GaussianObservations | None:
    """Verify the prepared observation captured by a single fit or series member."""
    recorded = summary.get("input_attribution")
    if (
        dataset is None
        or not recorded
        or not {"identity", "min", "max"} <= recorded.keys()
        or spectral_weight_policy(recorded) is SpectralWeightPolicy.UNKNOWN
        or not computation.is_current(summary.get("computation_revision"))
        or summary.get("objective") != "gaussian"
    ):
        return None
    selection = gaussian_selection(dataset, recorded["min"], recorded["max"], exact=True)
    mask = selection.mask
    if not selection.used or not (
        np.isfinite(dataset.time[mask]).all() and np.isfinite(dataset.asymmetry[mask]).all()
    ):
        return None
    if dataset.metadata.get("plot_domain") != "frequency" and not (
        np.isfinite(dataset.error[mask]).all() and np.all(dataset.error[mask] > 0)
    ):
        return None
    observations = selection.observations(dataset)
    current = fit_input_attribution(
        observations,
        dataset,
        error_oversampling=recorded.get("error_oversampling", 1.0),
    )
    return (
        observations
        if current["identity"] == recorded["identity"] and same_source_context(current, recorded)
        else None
    )


def same_source_context(first, second):
    """Keep equal sampled observations from overwriting a different source history.

    This comparison does not redefine observation identity. Unknown legacy sources
    stay unknown and do not prevent an explicitly requested new fit.
    """
    return source_context_key(first) == source_context_key(second)


def source_context_key(attribution):
    """Hashable ordered source context, separate from the sampled-observation digest."""
    from asymmetry.core.data.reduction_recipe import recipe_source_declarations

    recipe = (attribution or {}).get("effective_recipe")
    return _source_signature(recipe_source_declarations(recipe) if recipe else ())


def _source_signature(sources):
    """Ordered source content and selectors, independent of local locators."""
    return tuple(
        (
            s.role,
            s.expected,
            s.run_number,
            s.period_number,
            s.coefficient,
            s.input_number,
            s.dae_period_number,
            s.reduced_period_number,
        )
        for s in sources
    )


def source_context_status(attribution, dataset):
    """Describe source currentness from captured in-memory facts without acquisition I/O."""
    from asymmetry.core.data.reduction_recipe import recipe_source_declarations
    from asymmetry.core.io.periods import source_run_of

    recipe = (attribution or {}).get("effective_recipe")
    sources = (
        tuple(
            s
            for s in recipe_source_declarations(recipe)
            if s.role != "calibration" and s.coefficient != 0
        )
        if recipe
        else ()
    )
    if (
        dataset is not None
        and not (
            dataset.run.source_file
            if dataset.run is not None
            else dataset.metadata.get("source_file")
        )
        and not any(s.source_file or s.expected is not None for s in sources)
    ):
        return "in_memory"
    if not sources or any(s.expected is None for s in sources):
        return "unverified"
    if dataset is None:
        return "unavailable"
    if dataset.effective_recipe is not None:
        current = tuple(
            s
            for s in dataset.effective_recipe.sources()
            if s.role != "calibration" and s.coefficient != 0
        )
        # Locators do not identify the acquired counts; ordered selections do.
        if current and all(s.expected is not None for s in current):
            return (
                "matched" if _source_signature(sources) == _source_signature(current) else "changed"
            )
    run = dataset.run
    if (
        run is None
        or run.source_binding.observed is None
        or any(
            s.role not in {"sample", "constituents"} or s.run_number != source_run_of(run)
            for s in sources
        )
    ):
        return "unverified"
    return (
        "matched" if all(s.expected == run.source_binding.observed for s in sources) else "changed"
    )

"""Time-domain representations: F-B asymmetry and individual groups.

Both are driven by the detector grouping carried on the :class:`Run`.  The F-B
asymmetry representation reduces the forward/backward groups to a single
asymmetry curve; the groups representation yields one lifetime-corrected count
curve per included detector group (the input to the joint multi-group fit).

The reduction here delegates to the existing core transform helpers.  Full
parity with the GUI reduction (deadtime, background, period mode) is layered in
when representations are wired into the main window; the recipe is the seam.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from asymmetry.core import computation
from asymmetry.core.data.dataset import MuonDataset, Run
from asymmetry.core.data.reduction_recipe import ratio_recipe
from asymmetry.core.fitting.grouped_time_domain import build_grouped_time_domain_datasets
from asymmetry.core.maxent import (
    MaxEntConfig,
    ReconstructedGroup,
    build_maxent_input,
    reconstruct_group_signals,
    resolve_backend,
    run_cycles,
)
from asymmetry.core.representation.base import Representation, RepresentationType
from asymmetry.core.transform.corrections import reference_observation_metadata
from asymmetry.core.transform.grouping import effective_grouping, group_forward_backward
from asymmetry.core.transform.rebin import binned_ratio_observation, binning_spec


class TimeFBAsymmetry(Representation):
    """Forward-backward asymmetry curve for one run.

    Recipe keys (all optional; fall back to ``run.grouping``)::

        {"grouping_ref": {...grouping overrides...}}
    """

    rep_type = RepresentationType.TIME_FB_ASYMMETRY

    def compute(self, run: Run, *, context: Any = None) -> list[MuonDataset]:
        histograms = list(run.histograms)
        if not histograms:
            raise ValueError("F-B asymmetry requires detector histograms.")
        grouping = effective_grouping(run, self.recipe.get("grouping_ref"))
        fb = group_forward_backward(
            histograms, grouping, metadata=reference_observation_metadata(run)
        )
        forward_gid = fb.forward_gid
        backward_gid = fb.backward_gid
        alpha = fb.alpha

        binned = binned_ratio_observation(
            fb.counts,
            binning=binning_spec(grouping),
            alpha=fb.alpha,
            beta=fb.beta,
        )

        time, asymmetry, error, validity, _, _ = binned
        metadata = dict(run.metadata)
        metadata.update(
            {
                "run_number": run.run_number,
                "run_label": str(run.run_number),
                "plot_domain": "time",
                "x_label": "Time (µs)",
                "y_label": "Asymmetry",
                "forward_group": forward_gid,
                "backward_group": backward_gid,
                "alpha": alpha,
                "grouped_alignment": fb.counts.alignment.to_dict(),
            }
        )
        # Emitted only when the correction is active so existing metadata
        # snapshots stay byte-identical at the beta = 1 default.
        if fb.beta != 1.0:
            metadata["beta"] = fb.beta
        return [
            MuonDataset(
                effective_recipe=ratio_recipe(
                    fb.counts,
                    binning_spec(grouping),
                    fb.alpha,
                    fb.beta,
                    None,
                    binned,
                    units="fraction",
                ),
                ratio_validity=validity,
                time=np.asarray(time, dtype=float),
                asymmetry=np.asarray(asymmetry, dtype=float),
                error=np.asarray(error, dtype=float),
                metadata=metadata,
                run=run,
                computation_revision=computation.COMPUTATION_REVISION,
            )
        ]


class TimeGroups(Representation):
    """Per-group count curves for one run (lifetime-corrected by default).

    Fitting this representation is always the joint multi-group fit.

    Recipe keys (optional)::

        {"t_min": float | None, "t_max": float | None,
         "lifetime_corrected": bool}

    With ``lifetime_corrected`` false the raw detector counts are returned
    (the GUI's Raw counts view; Poisson statistics are exact on them).
    """

    rep_type = RepresentationType.TIME_GROUPS

    def compute(self, run: Run, *, context: Any = None) -> list[MuonDataset]:
        if not run.histograms:
            raise ValueError("Individual-groups representation requires detector histograms.")
        # build_grouped_time_domain_datasets reads grouping/histograms from .run.
        source = MuonDataset(
            time=np.asarray([], dtype=float),
            asymmetry=np.asarray([], dtype=float),
            error=np.asarray([], dtype=float),
            metadata={},
            run=run,
            computation_revision=computation.COMPUTATION_REVISION,
        )
        t_min = self.recipe.get("t_min")
        t_max = self.recipe.get("t_max")
        datasets = build_grouped_time_domain_datasets(
            source,
            t_min=None if t_min is None else float(t_min),
            t_max=None if t_max is None else float(t_max),
            lifetime_corrected=bool(self.recipe.get("lifetime_corrected", True)),
        )
        for dataset in datasets:
            dataset.metadata.setdefault("plot_domain", "time")
            dataset.run = run
        return datasets


def build_maxent_reconstruction_datasets(
    reconstructions: dict[int, ReconstructedGroup],
    run: Run,
    *,
    computation_revision: str | None = None,
    input_computation_revision: str | None = None,
) -> list[MuonDataset]:
    """Package per-group MaxEnt reconstructions as plottable overlay datasets.

    Each group becomes one :class:`MuonDataset` whose ``asymmetry`` is the
    observed (normalised) signal and whose ``error`` is σ; the forward-model
    reconstruction and the weighted residual ride along in ``metadata`` under
    ``maxent_model`` / ``maxent_residual`` for the overlay renderer.  The arrays
    are transient display state (representations persist recipes, not arrays).
    """
    datasets: list[MuonDataset] = []
    for group_id in sorted(reconstructions):
        recon = reconstructions[group_id]
        metadata = {
            "run_number": run.run_number,
            "run_label": f"{run.run_number} · {recon.group_name}",
            "plot_domain": "time",
            "x_label": "Time (µs)",
            "y_label": "Reconstruction (a.u.)",
            "group_id": int(recon.group_id),
            "group_name": str(recon.group_name),
            "maxent_reconstruction": True,
            "input_computation_revision": input_computation_revision,
            "maxent_model": np.asarray(recon.model, dtype=float),
            "maxent_residual": np.asarray(recon.residual, dtype=float),
            "maxent_group_chi2": float(recon.chi2),
            "maxent_group_n_obs": int(recon.n_obs),
        }
        datasets.append(
            MuonDataset(
                computation_revision=computation_revision,
                time=np.asarray(recon.time_us, dtype=float),
                asymmetry=np.asarray(recon.data, dtype=float),
                error=np.asarray(recon.sigma, dtype=float),
                metadata=metadata,
                run=run,
            )
        )
    return datasets


class TimeMaxEntReconstruction(Representation):
    """Per-group MaxEnt time-domain reconstruction overlay for a run.

    Shares the MaxEnt recipe with :class:`FrequencyMaxEnt` (the same
    ``maxent_config`` block).  Like that representation it is expensive and is
    **not** recomputed on project load; the GUI caches the reconstruction
    directly from a completed run, and this ``compute`` is the on-demand
    fallback that re-runs MaxEnt from the recorded recipe.

    Recipe::

        {"maxent_config": {...same block as FrequencyMaxEnt...}}
    """

    rep_type = RepresentationType.TIME_MAXENT_RECON
    recompute_on_load = False

    def maxent_config(self) -> dict[str, Any]:
        """Return the raw ``maxent_config`` recipe block (possibly empty)."""
        config = self.recipe.get("maxent_config")
        return dict(config) if isinstance(config, dict) else {}

    def compute(self, run: Run, *, context: Any = None) -> list[MuonDataset]:
        # Imported here to avoid a module-level import cycle (frequency imports
        # base/spectrum/maxent; this keeps time independent of frequency at
        # import time while reusing its group-id resolver).
        from asymmetry.core.representation.frequency import _resolve_selected_group_ids

        if not run.histograms:
            raise ValueError("MaxEnt reconstruction requires detector histograms.")
        config_dict = self.maxent_config()
        config = MaxEntConfig.from_dict(config_dict)
        if config.selected_group_ids is None:
            config.selected_group_ids = _resolve_selected_group_ids(run, config_dict)
        maxent_input = build_maxent_input(run, config)
        result = run_cycles(maxent_input, config)
        reconstructions = reconstruct_group_signals(
            maxent_input, result.state, backend=resolve_backend(config.backend)
        )
        self.result_metadata = {
            "computation_revision": computation.COMPUTATION_REVISION,
            "input_computation_revision": result.computation_revision,
            "cycles": result.state.cycle,
            "stop_reason": result.stop_reason,
            "stopping_cycle": result.stopping_cycle,
            "stop_evidence": result.metadata.get("maxent_stop_evidence"),
            "maxent_chi2": result.metadata.get("maxent_chi2"),
        }
        return build_maxent_reconstruction_datasets(
            reconstructions,
            run,
            computation_revision=computation.COMPUTATION_REVISION,
            input_computation_revision=result.computation_revision,
        )

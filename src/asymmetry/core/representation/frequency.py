"""Frequency-domain representations: FFT and (reserved) MaxEnt.

``FrequencyFFT`` generates the averaged grouped-FFT spectrum from the recipe's
Fourier configuration, delegating to the shared
:func:`asymmetry.core.fourier.spectrum.compute_average_group_spectrum` so a
generated spectrum and a recipe-recomputed spectrum are identical by
construction.  ``FrequencyMaxEnt`` is a registered placeholder whose
``compute`` raises until the method is implemented.

The recipe's ``fourier_config`` carries the concrete generation settings
(window/display/padding/phase/t0/filter, the selected groups, and resolved
per-group phases).
"""

from __future__ import annotations

from collections.abc import Callable
from math import isfinite
from typing import Any

from asymmetry.core import computation
from asymmetry.core.data.dataset import MuonDataset, Run
from asymmetry.core.fourier.fft import fourier_mode_uses_phase_fit
from asymmetry.core.fourier.spectrum import (
    GroupSpectrumConfig,
    compute_average_group_spectrum,
)
from asymmetry.core.maxent import MaxEntConfig, apply_maxent_specbg, maxent
from asymmetry.core.representation.base import Representation, RepresentationType

# Re-exported for callers that historically imported it from this module; the
# single implementation now lives beside the SpecBG model in core.maxent.specbg
# and is applied through MaxEntResult.as_dataset (one application point).
__all__ = ["FrequencyFFT", "FrequencyMaxEnt", "apply_maxent_specbg"]


def _resolve_selected_group_ids(run: Run, config: dict) -> list[int] | None:
    """Resolve the included group ids from a recipe ``fourier_config``.

    An explicit ``selected_group_ids`` list wins; otherwise a
    ``group_enabled_table`` (as carried by migrated v5 projects) is reduced
    against the run's groups; otherwise ``None`` (meaning all groups).
    """
    selected = config.get("selected_group_ids")
    if isinstance(selected, list):
        return [int(g) for g in selected]

    enabled = config.get("group_enabled_table")
    if isinstance(enabled, dict):
        grouping = run.grouping if isinstance(run.grouping, dict) else {}
        groups = grouping.get("groups")
        if not isinstance(groups, dict):
            return None
        ids: list[int] = []
        for raw_id in groups:
            try:
                gid = int(raw_id)
            except (TypeError, ValueError):
                continue
            if bool(enabled.get(gid, enabled.get(str(gid), True))):
                ids.append(gid)
        return sorted(ids)

    return None


class FrequencyFFT(Representation):
    """Averaged grouped fast-Fourier-transform spectrum for a run.

    Recipe::

        {"fourier_config": {display, window, padding, phase/t0/filter settings,
                            selected_group_ids, group_phase_degrees}}
    """

    rep_type = RepresentationType.FREQ_FFT

    @property
    def recompute_on_load(self) -> bool:
        """Require explicit computation for the iterative automatic phase fit."""
        return not fourier_mode_uses_phase_fit(
            str(self.fourier_config().get("display", "(Power)^1/2"))
        )

    def fourier_config(self) -> dict[str, Any]:
        """Return the raw ``fourier_config`` recipe block (possibly empty)."""
        config = self.recipe.get("fourier_config")
        return dict(config) if isinstance(config, dict) else {}

    def compute(self, run: Run, *, context: Any = None) -> list[MuonDataset]:
        if not run.histograms:
            raise ValueError("FFT representation requires detector histograms.")
        config_dict = self.fourier_config()
        config = GroupSpectrumConfig.from_dict(config_dict)
        config.selected_group_ids = _resolve_selected_group_ids(run, config_dict)
        cancel_callback: Callable[[], bool] | None = context
        if cancel_callback is not None and not callable(cancel_callback):
            raise TypeError("FFT computation context must be a cancellation callback or None.")
        spectrum = compute_average_group_spectrum(run, config, cancel_callback=cancel_callback)
        if spectrum is None:
            raise ValueError("FFT representation produced no spectrum (no enabled groups).")
        if fourier_mode_uses_phase_fit(config.display):
            self.result_metadata = {"fourier_phase_fit": spectrum.metadata["fourier_phase_fit"]}
        else:
            self.result_metadata = {}
        spectrum.computation_revision = computation.COMPUTATION_REVISION
        self.result_metadata["computation_revision"] = spectrum.computation_revision
        return [spectrum]


class FrequencyMaxEnt(Representation):
    """Grouped maximum-entropy spectrum for a run.

    Recipe::

        {"maxent_config": {n_spectrum_points, window, phase/background settings,
                           selected_group_ids, group_phase_degrees}}
    """

    rep_type = RepresentationType.FREQ_MAXENT

    #: MaxEnt is an expensive iterative reconstruction: recomputing it
    #: synchronously during project load would freeze the GUI with no
    #: progress/cancel and bypass the workload confirmation. It is recomputed
    #: on demand (GUI worker thread, or an explicit scripted call) instead.
    recompute_on_load = False

    def maxent_config(self) -> dict[str, Any]:
        """Return the raw ``maxent_config`` recipe block (possibly empty)."""
        config = self.recipe.get("maxent_config")
        return dict(config) if isinstance(config, dict) else {}

    def compute(self, run: Run, *, context: Any = None) -> list[MuonDataset]:
        if not run.histograms:
            raise ValueError("MaxEnt representation requires detector histograms.")
        config_dict = self.maxent_config()
        config = MaxEntConfig.from_dict(config_dict)
        if config.selected_group_ids is None:
            config.selected_group_ids = _resolve_selected_group_ids(run, config_dict)
        result = maxent(run, config)
        self.result_metadata = {
            "computation_revision": result.computation_revision,
            "cycles": result.state.cycle,
            "stop_reason": result.stop_reason,
            "stopping_cycle": result.stopping_cycle,
            "stop_evidence": result.metadata.get("maxent_stop_evidence"),
            "diagnostics": result.diagnostics.to_dict(),
            "f_min_mhz": float(result.frequencies_mhz[0]) if result.frequencies_mhz.size else None,
            "f_max_mhz": float(result.frequencies_mhz[-1]) if result.frequencies_mhz.size else None,
        }
        return [result.as_dataset(run, config)]

    def cache_datasets(self, datasets: list[MuonDataset], *, replace_history: bool = True) -> None:
        """Recover saved stop evidence only when the retained result is reproduced."""
        if not replace_history and self.result_metadata:
            recorded = self.result_metadata
            history = {
                key: recorded[key]
                for key in ("cycles", "stop_reason", "stopping_cycle", "stop_evidence")
                if recorded.get(key) is not None
            }
            diagnostic = recorded.get("diagnostics")
            values = diagnostic.get("chi2") if isinstance(diagnostic, dict) else None
            chi2 = values[-1] if isinstance(values, list) and values else None
            exact = self.maxent_config().get("exact_cycles") is True
            for dataset in datasets:
                meta = dataset.metadata
                reason = history.get("stop_reason")
                if (
                    exact
                    and reason
                    and recorded.get("computation_revision") == dataset.computation_revision
                    and computation.is_current(dataset.computation_revision)
                    and history.get("cycles") == meta.get("maxent_cycles")
                    and isinstance(chi2, (float, int))
                    and isfinite(chi2)
                    and chi2 == meta.get("maxent_chi2")
                ):
                    meta["maxent_stop_reason"] = reason
                    meta["maxent_converged"] = reason == "converged"
                    meta["maxent_diverged"] = reason == "diverged"
                    for key in ("stopping_cycle", "stop_evidence"):
                        if (value := history.get(key)) is None:
                            meta.pop(f"maxent_{key}", None)
                        else:
                            meta[f"maxent_{key}"] = value
                    meta.pop("maxent_recorded_stop", None)
                elif history:
                    meta["maxent_recorded_stop"] = {**history, "chi2": chi2}
        super().cache_datasets(datasets, replace_history=replace_history)

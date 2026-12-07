"""Per-group lifetime-corrected count signals for MaxEnt input construction."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from asymmetry.core.data.dataset import Run
from asymmetry.core.fourier.group_preparation import GroupPreparation
from asymmetry.core.fourier.grouped import build_group_signal_dataset


@dataclass(frozen=True)
class GroupCountSignal:
    """One acquired group's lifetime-corrected count signal before normalisation."""

    group_id: int
    group_name: str
    time_us: NDArray[np.float64]
    signal: NDArray[np.float64]
    sigma: NDArray[np.float64]


def build_maxent_group_signals(
    run: Run,
    selected: Sequence[int],
    names_by_group: Mapping[int, str],
    *,
    use_deadtime: bool,
    reference_t0_bin: int | None,
    prepared: GroupPreparation | None,
    time_range: tuple[float | None, float | None],
) -> list[GroupCountSignal]:
    """Build independent per-group MaxEnt count signals without cohort truncation."""
    signals: list[GroupCountSignal] = []
    for group_id in selected:
        dataset = build_group_signal_dataset(
            run,
            group_id,
            center_signal=False,
            apply_lifetime_correction=True,
            use_deadtime=use_deadtime,
            reference_t0_bin=reference_t0_bin,
            prepared=prepared,
            time_range=time_range,
            shared_good_window=False,
        )
        signals.append(
            GroupCountSignal(
                group_id=int(group_id),
                group_name=str(names_by_group.get(group_id, f"Group {group_id}")),
                time_us=np.asarray(dataset.time, dtype=np.float64),
                signal=np.asarray(dataset.asymmetry, dtype=np.float64),
                sigma=np.asarray(dataset.error, dtype=np.float64),
            )
        )
    return signals

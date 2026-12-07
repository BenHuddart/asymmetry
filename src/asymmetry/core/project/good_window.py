"""Good-bin window policy and per-run/cohort window resolution."""

from __future__ import annotations

from dataclasses import dataclass
from numbers import Integral
from typing import Any

from asymmetry.core.data.dataset import Run
from asymmetry.core.transform.fb_counts import AlignmentCrop
from asymmetry.core.transform.grouping import effective_group_indices, resolve_alignment
from asymmetry.core.transform.t0 import effective_detector_t0_bins

#: Good-window policy modes (one selector governs both ends of the window).
GOOD_WINDOW_POLICY_MODES = ("from_file", "manual")


def _as_int(value: Any, default: int | None = None) -> int | None:
    try:
        return int(value)
    except (TypeError, ValueError):
        return default


@dataclass
class GoodWindowPolicy:
    """File bounds or signed authored offsets from effective t0.

    An omitted manual endpoint retains its mapped file limit; acquired facts
    remain separate from the resolved aligned interval. Malformed authored values
    survive persistence for editing and become unavailable at resolution.
    """

    mode: str = "from_file"
    first_offset_bins: Any = None
    last_offset_bins: Any = None

    def __post_init__(self) -> None:
        if self.mode not in GOOD_WINDOW_POLICY_MODES:
            raise ValueError(f"Unknown good window mode {self.mode!r}.")

    def to_dict(self) -> dict[str, Any]:
        """Serialize to a plain, JSON-safe dict (round-trips via :meth:`from_dict`)."""
        data: dict[str, Any] = {"mode": self.mode}
        if self.mode == "manual":
            for name, value in (
                ("first_offset_bins", self.first_offset_bins),
                ("last_offset_bins", self.last_offset_bins),
            ):
                if value is not None:
                    data[name] = (
                        int(value)
                        if isinstance(value, Integral) and not isinstance(value, bool)
                        else value
                    )
        return data

    @classmethod
    def from_dict(cls, data: Any) -> GoodWindowPolicy:
        """Reconstruct a policy from :meth:`to_dict` output (lenient; defaults to ``from_file``)."""
        if not isinstance(data, dict):
            return cls()
        mode = str(data.get("mode", "from_file")).strip().lower()
        if mode not in GOOD_WINDOW_POLICY_MODES:
            mode = "from_file"
        return cls(
            mode=mode,
            first_offset_bins=data.get("first_offset_bins"),
            last_offset_bins=data.get("last_offset_bins"),
        )


def _analysis_group_indices(grouping: dict[str, Any], n_hist: int) -> list[int]:
    """Timing/window support uses the selected union; independence belongs to statistics."""
    return sorted(
        {
            i
            for key, default in (("forward_group", 1), ("backward_group", 2))
            for i in effective_group_indices(
                grouping, _as_int(grouping.get(key), default) or default, n_histograms=n_hist
            )
        }
    )


def _is_detector_table(raw: object, n_hist: int) -> bool:
    """True when *raw* is a per-detector table covering every histogram."""
    return isinstance(raw, (list, tuple)) and len(raw) == n_hist


def _has_good_window_tables(grouping: dict[str, Any], n_hist: int) -> bool:
    """Detector tables cover every acquired histogram; absent tables retain scalar limits.

    Malformed or half-present per-detector tables raise ``ValueError`` instead of
    silently falling back to scalar bounds.
    """
    present: dict[str, bool] = {}
    for key in ("detector_t0_bins", "detector_first_good_bins", "detector_last_good_bins"):
        value = grouping.get(key)
        if value is not None:
            if not _is_detector_table(value, n_hist):
                got = len(value) if isinstance(value, (list, tuple)) else type(value).__name__
                raise ValueError(
                    f"{key} must be a sequence of {n_hist} entries (one per histogram); got {got}."
                )
            present[key] = True
        else:
            present[key] = False
    if present["detector_first_good_bins"] != present["detector_last_good_bins"]:
        missing = (
            "detector_last_good_bins"
            if present["detector_first_good_bins"]
            else "detector_first_good_bins"
        )
        raise ValueError(f"Incomplete per-detector good-window tables: missing {missing}.")
    return (
        present["detector_t0_bins"]
        and present["detector_first_good_bins"]
        and present["detector_last_good_bins"]
    )


def run_file_good_window(
    run: Run,
    grouping: dict[str, Any],
    *,
    common_t0_bin: int,
    alignment: AlignmentCrop | None = None,
    allow_empty: bool = False,
) -> tuple[int, int]:
    """Map acquired file bounds through raw-bin offsets, retaining scalar legacy coordinates."""
    if not _has_good_window_tables(grouping, len(run.histograms)) and (
        "first_good_bin" in grouping or "last_good_bin" in grouping
    ):
        return grouping.get("first_good_bin", 0), grouping.get(
            "last_good_bin", run.histograms[0].n_bins - 1
        )
    indices = (
        [i for i, _ in alignment.detector_offsets]
        if alignment is not None
        else _analysis_group_indices(grouping, len(run.histograms))
        if grouping.get("groups")
        else list(range(len(run.histograms)))
    )
    bins = effective_detector_t0_bins(run.histograms, grouping)
    if alignment is None:
        alignment = resolve_alignment(
            run.histograms, indices, detector_t0_bins=bins, common_t0_bin=common_t0_bin
        )
    from asymmetry.core.transform.t0 import good_window_for_groups

    first, last = good_window_for_groups(
        indices,
        bins,
        grouping.get("detector_first_good_bins", [h.good_bin_start for h in run.histograms]),
        grouping.get(
            "detector_last_good_bins",
            [h.n_bins - 1 if h.good_bin_end < 0 else h.good_bin_end for h in run.histograms],
        ),
        common_t0_bin=common_t0_bin,
        n_bins=alignment.first_bin + alignment.length,
        allow_empty=allow_empty,
    )
    return max(alignment.first_bin, first), last


def resolve_good_window(
    policy: GoodWindowPolicy,
    *,
    t0_bin: int,
    file_first_good: int,
    file_last_good: int,
    n_bins: int,
    first_bin: int = 0,
) -> tuple[int, int]:
    """Resolve signed authored offsets without altering an explicit endpoint.

    Omitted endpoints retain mapped file limits. Automatic limits intersect
    observed support; authored limits must name actual observations.
    """
    first_good, last_good = file_first_good, file_last_good
    if policy.mode == "manual":
        for name in ("first_offset_bins", "last_offset_bins"):
            value = (
                policy.first_offset_bins if name == "first_offset_bins" else policy.last_offset_bins
            )
            if value is not None and (isinstance(value, bool) or not isinstance(value, Integral)):
                raise ValueError(f"Good window {name} must be a signed integer; got {value!r}.")

        if policy.first_offset_bins is not None:
            first_good = int(t0_bin) + int(policy.first_offset_bins)
        if policy.last_offset_bins is not None:
            last_good = int(t0_bin) + int(policy.last_offset_bins)
    if any(
        isinstance(value, bool) or not isinstance(value, Integral)
        for value in (first_good, last_good)
    ):
        raise ValueError("Good window endpoints must be integer bin indices.")
    if policy.mode == "from_file":
        first_good = max(first_bin, first_good)
        last_good = min(n_bins - 1, last_good)
    if first_good > last_good:
        raise ValueError(f"Good window [{first_good}, {last_good}] is reversed or empty.")
    if first_good < first_bin or last_good >= n_bins:
        raise ValueError(
            f"Requested good window [{first_good}, {last_good}] is outside observed "
            f"support [{first_bin}, {n_bins - 1}]."
        )
    return first_good, last_good


def resolve_run_good_window(
    policy: GoodWindowPolicy,
    run: Run,
    grouping: dict[str, Any],
    *,
    alignment: AlignmentCrop | None = None,
) -> tuple[int, int]:
    """Resolve file limits and authored offsets on current observed aligned support."""
    if alignment is None:
        alignment = resolve_alignment(
            run.histograms,
            _analysis_group_indices(grouping, len(run.histograms)),
            detector_t0_bins=effective_detector_t0_bins(run.histograms, grouping),
        )
    t0_bin = alignment.common_t0_bin + alignment.first_bin
    if (
        policy.mode == "manual"
        and policy.first_offset_bins is not None
        and policy.last_offset_bins is not None
    ):
        file_first_good, file_last_good = (
            alignment.first_bin,
            alignment.first_bin + alignment.length - 1,
        )
    else:
        one_sided_manual = policy.mode == "manual" and (
            policy.first_offset_bins is not None or policy.last_offset_bins is not None
        )
        file_first_good, file_last_good = run_file_good_window(
            run,
            grouping,
            common_t0_bin=t0_bin,
            alignment=alignment,
            allow_empty=one_sided_manual,
        )
    return resolve_good_window(
        policy,
        t0_bin=t0_bin,
        file_first_good=file_first_good,
        file_last_good=file_last_good,
        n_bins=alignment.first_bin + alignment.length,
        first_bin=alignment.first_bin,
    )

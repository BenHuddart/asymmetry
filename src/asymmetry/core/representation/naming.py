"""Unified default labelling for fit/trend series.

One naming scheme for every :class:`~asymmetry.core.representation.series.FitSeries`
chip, replacing the four divergent conventions the D4/D8 audit found ("Model ·
2923–2960", "B = 60 G", "GaussianPeak + ConstantBackground · 2952–29…",
"Series N"). The label produced here is a *default* (a display fallback): a user
rename stored on :attr:`FitSeries.label` always wins via
:meth:`FitSeries.display_name`.

The scheme is ``"<model> · <fit-range>[ · <group>]"`` (D10):

* ``<model>`` — the composite-model expression (e.g. ``"Exponential + Constant"``);
  omitted for model-less (computed) series.
* ``<fit-range>`` — the series recipe's fit window in its domain's unit
  (``"0–6 µs"`` in the time domain, ``"0–20 MHz"`` in the frequency domain);
  omitted when the recipe leaves the window unbounded. The window is what
  distinguishes two otherwise identical runs of one analysis (D3), so it is the
  part of the label that tells them apart.
* ``<group>`` — an optional :class:`DataGroup`-name suffix (e.g. ``"B = 60 G"``)
  when the batch's members coincide with a browser data group. It is a *suffix*,
  not a replacement, so the group hint survives without colliding with the model.

Two series in one group can still land on the same default label (same model,
same window); :func:`disambiguate_series_label` appends ``" (2)"``, ``" (3)"``…
at record time so the chips stay distinguishable.
"""

from __future__ import annotations

import math
import re
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING

from asymmetry.core.representation.series import FitSeries

if TYPE_CHECKING:
    from asymmetry.core.representation.base import FitSlot
    from asymmetry.core.representation.group import DataGroup

#: Axis unit rendered in a default label, per representation domain.
_DOMAIN_UNITS = {"time": "µs", "frequency": "MHz"}
_ORDINAL_SUFFIX = re.compile(r" \(\d+\)$")


def composite_model_label(composite: object) -> str | None:
    """Human-readable model expression from a serialised composite model.

    e.g. ``{"component_names": ["Exponential", "Constant"], "operators": ["+"]}``
    -> ``"Exponential + Constant"``. Returns ``None`` when the structure is
    missing or empty.
    """
    if not isinstance(composite, dict):
        return None
    names = composite.get("component_names") or []
    operators = composite.get("operators") or []
    if not names:
        return None
    parts = [str(names[0])]
    for op, name in zip(operators, names[1:]):
        parts.append(str(op))
        parts.append(str(name))
    return " ".join(parts)


def format_run_range(runs) -> str:
    """Return the compact run-range string for an arbitrary run collection.

    ``""`` for no runs, ``"2960"`` for a single run, ``"2923–2960"`` for a span
    (first–last of the sorted, de-duplicated numbers). The single formatter both
    :func:`member_range` and the auto-group namer share so a group minted from a
    batch ("Runs 1001–1010") reads identically to the batch's own member range.
    """
    nums = sorted({int(r) for r in (runs or [])})
    if not nums:
        return ""
    return f"{nums[0]}" if len(nums) == 1 else f"{nums[0]}–{nums[-1]}"


def member_range(series: FitSeries) -> str:
    """Return the compact member-range string for *series*.

    ``""`` when it has no members, ``"2960"`` for a single run, ``"2923–2960"``
    for a span; detector-group series gain a ``"groups "`` prefix.
    """
    span = format_run_range(series.source_runs())
    if not span:
        return ""
    return f"groups {span}" if series.member_kind == "groups" else span


def compact_run_range(runs: Iterable[int] | None) -> str:
    """Format a run collection concisely for a series chip.

    Single runs format as ``"2960"``, contiguous spans as ``"1234–1250"``,
    two non-contiguous runs as ``"1234, 1240"``, and larger gapped sets as
    ``"1234…1250 (7)"`` so non-contiguous sets never read like full ranges.
    """
    nums = sorted({int(r) for r in (runs or [])})
    if not nums:
        return ""
    if len(nums) == 1:
        return f"{nums[0]}"
    if nums[-1] - nums[0] + 1 == len(nums):
        return f"{nums[0]}–{nums[-1]}"
    if len(nums) == 2:
        return f"{nums[0]}, {nums[1]}"
    return f"{nums[0]}…{nums[-1]} ({len(nums)})"


def compact_member_range(series: FitSeries) -> str:
    """Return the chip-oriented run range for *series* (accurate for gaps)."""
    span = compact_run_range(series.source_runs())
    if not span:
        return ""
    return f"groups {span}" if series.member_kind == "groups" else span


def _recorded_member_fit_range(series: FitSeries) -> str:
    """Format the fit window recorded on member results when the recipe has none.

    Grouped Batch fits leave ``series.recipe`` at ``default_recipe()`` while
    each member's ``input_attribution`` (or explicit ``fit_range``) records the
    actual fitted support bounds. Returns ``""`` when no bounds were recorded
    and ``"varies"`` when members disagree.
    """
    windows: set[str] = set()
    domain = series.rep_type.domain
    for summary in series.results_by_run.values():
        if not isinstance(summary, Mapping):
            continue
        source = summary.get("fit_range")
        if not isinstance(source, Mapping):
            source = summary.get("input_attribution")
        if not isinstance(source, Mapping):
            continue
        low = source.get("min")
        high = source.get("max")
        if low is None and high is None:
            continue
        low_f = float(low) if isinstance(low, (int, float)) and math.isfinite(low) else None
        high_f = float(high) if isinstance(high, (int, float)) and math.isfinite(high) else None
        if low_f is None and high_f is None:
            continue
        formatted = fit_window_label({"min": low_f, "max": high_f}, domain)
        if formatted:
            windows.add(formatted)
    if len(windows) == 1:
        return next(iter(windows))
    if len(windows) > 1:
        return "varies"
    return ""


def series_chip_metadata(series: FitSeries) -> tuple[str, str, int]:
    """Return ``(model_name, fit_range, member_count)`` for a series chip tooltip.

    ``fit_range`` prefers the explicit recipe window, then falls back to the
    recorded member fit window (``"varies"`` when members differ), and stays
    ``""`` when no window was recorded rather than assuming a full-range fit.
    ``member_count`` counts physical source runs for acquisition series (even
    when individual fits failed) and source Batch fits for trend series.
    """
    model = composite_model_label(series.canonical_model) or ""
    rng = fit_range_label(series) or _recorded_member_fit_range(series)
    if series.member_kind == "trend":
        count = (
            len(series.shared_trend_sources)
            or len(series.member_run_numbers)
            or len(series.results_by_run)
        )
    else:
        count = len(series.source_runs())
    return model, rng, count


@dataclass(frozen=True)
class ChipSeriesDescriptor:
    """Inputs for deriving one compact series chip label."""

    batch_id: str
    series: FitSeries
    section_key: str | None = None
    group_suffix: str | None = None
    phase_prefix: str | None = None


def _is_auto_series_label(series: FitSeries, group_suffix: str | None) -> bool:
    """True when *series* has no custom user rename (unset or auto-disambiguated)."""
    if not series.label:
        return True
    stripped = _ORDINAL_SUFFIX.sub("", series.label)
    defaults = {default_series_label(series)}
    if group_suffix:
        defaults.add(default_series_label(series, group_name=group_suffix))
    return stripped in defaults


def compact_series_chip_labels(
    descriptors: Sequence[ChipSeriesDescriptor],
) -> dict[str, str]:
    """Compute compact chip labels for a representation's series.

    Custom-named series keep their user label (elided later by the chip strip
    if long). Auto-named series show their compact member run range
    (``"1234–1250"``, ``"2960"``, ``"1234, 1240"``, or ``"1234…1250 (7)"``),
    disambiguated within a section only when two auto-named chips collide
    (by fit window, then model, then group suffix, then ordinal).
    """
    labels: dict[str, str] = {}
    auto_ids: set[str] = set()
    by_id: dict[str, ChipSeriesDescriptor] = {}
    for desc in descriptors:
        by_id[desc.batch_id] = desc
        if _is_auto_series_label(desc.series, desc.group_suffix):
            auto_ids.add(desc.batch_id)
            labels[desc.batch_id] = compact_member_range(desc.series) or default_series_label(
                desc.series
            )
        else:
            labels[desc.batch_id] = str(desc.series.label)

    # Disambiguate colliding auto-named chips within each section.
    for extractor in (
        lambda d: fit_range_label(d.series) or _recorded_member_fit_range(d.series),
        lambda d: composite_model_label(d.series.canonical_model) or "",
        lambda d: d.group_suffix or "",
    ):
        buckets: dict[tuple[str | None, str], list[str]] = {}
        for desc in descriptors:
            if desc.batch_id not in auto_ids:
                continue
            key = (desc.section_key, labels[desc.batch_id])
            buckets.setdefault(key, []).append(desc.batch_id)
        for colliding_ids in buckets.values():
            if len(colliding_ids) < 2:
                continue
            parts = {bid: extractor(by_id[bid]) for bid in colliding_ids}
            # Only append this differentiator when it actually separates chips.
            if len(set(parts.values())) < 2:
                continue
            for bid, part in parts.items():
                if part:
                    labels[bid] = f"{labels[bid]} · {part}"

    # Final ordinal fallback for identical runs + window + model in one section.
    seen_counts: Counter[tuple[str | None, str]] = Counter()
    totals = Counter(
        (desc.section_key, labels[desc.batch_id])
        for desc in descriptors
        if desc.batch_id in auto_ids
    )
    for desc in descriptors:
        if desc.batch_id not in auto_ids:
            continue
        key = (desc.section_key, labels[desc.batch_id])
        if totals[key] > 1:
            seen_counts[key] += 1
            if seen_counts[key] > 1:
                labels[desc.batch_id] = f"{labels[desc.batch_id]} ({seen_counts[key]})"

    for desc in descriptors:
        if desc.phase_prefix:
            labels[desc.batch_id] = f"{desc.phase_prefix}: {labels[desc.batch_id]}"
    return labels


def _format_bound(value: float | None) -> str:
    """Render one fit-range bound compactly (``6.0`` -> ``"6"``, ``None`` -> ``""``)."""
    if value is None:
        return ""
    text = f"{float(value):.3f}".rstrip("0").rstrip(".")
    return text or "0"


def fit_range_label(series: FitSeries) -> str:
    """Return the series' fit window as a label fragment, or ``""``.

    ``"0–6 µs"`` for a time-domain series, ``"0–20 MHz"`` for a frequency-domain
    one. An unbounded side renders as nothing (``"–6 µs"`` reads "up to 6 µs");
    a window unbounded on *both* sides has nothing to say and returns ``""``.
    """
    return fit_window_label(series.recipe["fit_range"], series.rep_type.domain)


def fit_window_label(fit_range: Mapping[str, float | None], domain: str) -> str:
    """A recipe ``fit_range`` in *domain*'s unit, as :func:`fit_range_label` renders it."""
    low, high = fit_range["min"], fit_range["max"]
    if low is None and high is None:
        return ""
    return f"{_format_bound(low)}–{_format_bound(high)} {_DOMAIN_UNITS[domain]}"


def default_single_fit_label(slot: FitSlot, domain: str) -> str:
    """``"<model> · <window>"`` for a saved single fit, its default name (single-fit plan D5).

    A fit saved before its window was recorded (pre-v25) reads as its model alone.
    """
    window = fit_window_label(slot.fit_range, domain) if slot.fit_range is not None else ""
    parts = [part for part in (composite_model_label(slot.model), window) if part]
    return " · ".join(parts) if parts else "Single fit"


def default_series_label(series: FitSeries, *, group_name: str | None = None) -> str:
    """Return the default (fallback) label for *series* (D10).

    ``"<model> · <fit-range>[ · <group>]"``. *group_name*, when supplied, is
    the browser :class:`DataGroup` name shared by every member; it is appended as
    a suffix. A user rename on :attr:`FitSeries.label` takes precedence — this is
    only the fallback rendered when no label is set.
    """
    model = composite_model_label(series.canonical_model)
    rng = fit_range_label(series)
    parts = [part for part in (model, rng) if part]
    base = " · ".join(parts) if parts else "Series"
    suffix = (group_name or "").strip()
    return f"{base} · {suffix}" if suffix else base


def joint_member_name(series: FitSeries, group: DataGroup | None) -> str:
    """Return the short display name a joint fit's default label uses for *series*.

    A joint fit's default label (:func:`default_joint_fit_label`) reads badly
    when it is built from each member's full fallback name (D10's
    ``"<model> · <fit-range>[ · <group>]"``) — that is what made
    ``"Joint: OverhauserPowderCutoff · 0.002–0.1 µs · low + Exponential ·
    0.002–0.1 µs · high"`` unreadable. This picks the shortest thing that
    still identifies *series* on its own: its own user label, else its data
    group's name (*group* is the :class:`~asymmetry.core.representation.
    group.DataGroup` named by ``series.group_id``, or ``None`` when it has
    none), else its model's expression. It does not resolve a collision
    between two members that land on the same short name — the caller sees
    the whole member set and falls back to the member's full name
    (``MainWindow._series_fallback_name``) for those.
    """
    group_name = group.name if group is not None and group.name else None
    # A stored label that merely spells out the default (some recording paths
    # pin the fallback text rather than leaving ``label`` unset) is no rename:
    # it would drag the whole ``model · range · group`` string back into the
    # joint label this helper exists to shorten.
    if series.label and series.label not in (
        default_series_label(series, group_name=group_name),
        default_series_label(series),
    ):
        return series.label
    if group_name is not None:
        return group_name
    return composite_model_label(series.canonical_model) or "Series"


def default_joint_fit_label(series_labels: Sequence[str]) -> str:
    """Return the default label for a joint fit: ``"Joint: <A> + <B>"``.

    Same "fallback, user rename wins" contract as :func:`default_series_label`
    — :meth:`JointFit.display_name` only reaches this when no label has been
    set. *series_labels* is the member series' own display names, in the
    joint fit's member order, so relabeling one member does not reshuffle a
    joint fit's default label out from under a user who has not renamed it.
    """
    return "Joint: " + " + ".join(str(label) for label in series_labels)


def disambiguate_series_label(label: str, existing_labels: Iterable[str]) -> str:
    """Return *label*, suffixed ``" (2)"``, ``" (3)"``… until it is unused.

    Called at record time with the labels already on show, so two series that
    share a model, a window and a group still read as distinct chips (D10).
    """
    taken = {str(existing) for existing in existing_labels}
    if label not in taken:
        return label
    ordinal = 2
    while f"{label} ({ordinal})" in taken:
        ordinal += 1
    return f"{label} ({ordinal})"

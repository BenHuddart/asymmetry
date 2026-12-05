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


def _member_physical_identity(
    series: FitSeries,
    member_key: int,
    source_run_overrides: Mapping[int, int] | None = None,
) -> tuple[int | None, int | None]:
    """Return ``(physical_run_number, period_number)`` for one member key.

    Period-selected browser rows carry synthetic keys ``run * 1000 + period``
    while their recorded ``input_attribution.effective_recipe.source`` (or live
    browser metadata passed via *source_run_overrides*) retains the physical
    source run number and acquired period number.
    """
    raw_run = series.source_run_for(member_key)
    if raw_run is None:
        return None, None
    override = None
    if source_run_overrides is not None:
        override = source_run_overrides.get(member_key)
        if override is None:
            override = source_run_overrides.get(raw_run)
    summary = series.results_by_run.get(member_key)
    recorded_run: int | None = None
    period: int | None = None
    if isinstance(summary, Mapping):
        attribution = summary.get("input_attribution")
        recipe = attribution.get("effective_recipe") if isinstance(attribution, Mapping) else None
        source = recipe.get("source") if isinstance(recipe, Mapping) else None
        if isinstance(source, Mapping):
            src_num = source.get("run_number")
            if isinstance(src_num, int) and not isinstance(src_num, bool):
                recorded_run = src_num
            raw_period = source.get("data_period_number")
            if isinstance(raw_period, int) and not isinstance(raw_period, bool) and raw_period >= 1:
                period = raw_period
    physical = (
        override
        if override is not None
        else (recorded_run if recorded_run is not None else raw_run)
    )
    if period is None and physical != raw_run and raw_run > physical * 1000:
        candidate = raw_run - physical * 1000
        if 1 <= candidate < 1000:
            period = candidate
    return int(physical), period if physical != raw_run else None


def _physical_source_runs(
    series: FitSeries,
    source_run_overrides: Mapping[int, int] | None = None,
) -> list[int]:
    """De-duplicated sorted physical run numbers backing *series*'s members."""
    runs: set[int] = set()
    for member_key in series.member_run_numbers:
        physical, _period = _member_physical_identity(series, member_key, source_run_overrides)
        if physical is not None:
            runs.add(physical)
    return sorted(runs)


def _member_period_label(
    series: FitSeries,
    source_run_overrides: Mapping[int, int] | None = None,
) -> str:
    """Compact period qualifier (e.g. ``"P1"``) when members are period-selected."""
    periods: set[int] = set()
    for member_key in series.member_run_numbers:
        _physical, period = _member_physical_identity(series, member_key, source_run_overrides)
        if period is not None:
            periods.add(period)
    if not periods:
        return ""
    ordered = sorted(periods)
    if len(ordered) == 1:
        return f"P{ordered[0]}"
    if ordered[-1] - ordered[0] + 1 == len(ordered):
        return f"P{ordered[0]}–P{ordered[-1]}"
    return ",".join(f"P{p}" for p in ordered)


def compact_member_range(
    series: FitSeries,
    *,
    source_run_overrides: Mapping[int, int] | None = None,
) -> str:
    """Return the chip-oriented physical run range for *series* (accurate for gaps and periods)."""
    span = compact_run_range(_physical_source_runs(series, source_run_overrides))
    if not span:
        return ""
    return f"groups {span}" if series.member_kind == "groups" else span


def _bounds_close(
    first: tuple[float | None, float | None],
    second: tuple[float | None, float | None],
) -> bool:
    for a, b in zip(first, second, strict=True):
        if a is None or b is None:
            if a is not b:
                return False
        elif not math.isclose(a, b, rel_tol=1e-9, abs_tol=1e-9):
            return False
    return True


def _recorded_member_fit_range(series: FitSeries) -> str:
    """Format the fit window recorded on member results when the recipe has none.

    Prefers each member's configured ``fit_range`` (text string stamped by fit
    recording, or ``{"min", "max"}`` mapping) over the sampled support in
    ``input_attribution``. Numeric bounds are compared before display rounding
    so close-but-different windows report ``"varies"`` rather than collapsing.
    Returns ``""`` when no member recorded a window.
    """
    text_windows: set[str] = set()
    bound_windows: list[tuple[float | None, float | None]] = []
    for summary in series.results_by_run.values():
        if not isinstance(summary, Mapping):
            continue
        raw_range = summary.get("fit_range")
        if isinstance(raw_range, str) and raw_range.strip():
            text_windows.add(raw_range.strip())
            continue
        source = raw_range if isinstance(raw_range, Mapping) else summary.get("input_attribution")
        if not isinstance(source, Mapping):
            continue
        low = source.get("min")
        high = source.get("max")
        low_f = float(low) if isinstance(low, (int, float)) and math.isfinite(low) else None
        high_f = float(high) if isinstance(high, (int, float)) and math.isfinite(high) else None
        if low_f is None and high_f is None:
            continue
        bound_windows.append((low_f, high_f))

    if text_windows and bound_windows:
        return "varies"
    if text_windows:
        return next(iter(text_windows)) if len(text_windows) == 1 else "varies"
    if not bound_windows:
        return ""
    first = bound_windows[0]
    if any(not _bounds_close(first, other) for other in bound_windows[1:]):
        return "varies"
    return fit_window_label({"min": first[0], "max": first[1]}, series.rep_type.domain)


def series_chip_metadata(
    series: FitSeries,
    *,
    source_run_overrides: Mapping[int, int] | None = None,
) -> tuple[str, str, int, str]:
    """Return ``(model_name, fit_range, member_count, run_range)`` for a series chip tooltip.

    ``fit_range`` prefers the explicit recipe window, then falls back to the
    recorded member fit window (``"varies"`` when members differ), and stays
    ``""`` when no window was recorded rather than assuming a full-range fit.
    ``member_count`` counts physical source runs for acquisition series (even
    when individual fits failed or multiple periods belong to one run) and
    source Batch fits for trend series. ``run_range`` is the compact physical
    run span (e.g. ``"2001–2003"``) for acquisition series and ``""`` for
    shared-Batch trend series.
    """
    model = composite_model_label(series.canonical_model) or ""
    rng = fit_range_label(series) or _recorded_member_fit_range(series)
    if series.member_kind == "trend":
        count = (
            len(series.shared_trend_sources)
            or len(series.member_run_numbers)
            or len(series.results_by_run)
        )
        run_range = ""
    else:
        physical_runs = _physical_source_runs(series, source_run_overrides)
        count = len(physical_runs)
        span = compact_run_range(physical_runs)
        run_range = f"groups {span}" if span and series.member_kind == "groups" else span
    return model, rng, count, run_range


@dataclass(frozen=True)
class ChipSeriesDescriptor:
    """Inputs for deriving one compact series chip label."""

    series: FitSeries
    section_key: str | None = None
    group_suffix: str | None = None
    phase_prefix: str | None = None
    source_run_overrides: Mapping[int, int] | None = None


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
    if long). Auto-named series that are the sole chip in a named data-group
    section use their scan/group name directly (e.g. ``"Scan 100 K"``), letting
    the strip omit a redundant inline section header. Standalone series and
    chips inside multi-chip sections use their compact physical member run
    range (``"1234–1250"``, ``"2960"``, ``"1234, 1240"``, or
    ``"1234…1250 (7)"``), disambiguated only when two auto-named chips collide
    within the same visible scope (by period, run range, fit window, model,
    group suffix, then ordinal).
    """
    section_counts = Counter(desc.section_key for desc in descriptors)
    labels: dict[str, str] = {}
    auto_ids: set[str] = set()
    by_id: dict[str, ChipSeriesDescriptor] = {}
    scope_by_id: dict[str, str | None] = {}
    for desc in descriptors:
        bid = desc.series.batch_id
        by_id[bid] = desc
        is_single_in_section = section_counts[desc.section_key] == 1
        # Collapsed 1-chip sections sit side-by-side without section headers,
        # so they share one flat disambiguation scope (None).
        scope_by_id[bid] = None if is_single_in_section else desc.section_key
        if _is_auto_series_label(desc.series, desc.group_suffix):
            auto_ids.add(bid)
            group_name = (desc.group_suffix or "").strip()
            if is_single_in_section and desc.series.group_id is not None and group_name:
                labels[bid] = group_name
            else:
                labels[bid] = compact_member_range(
                    desc.series, source_run_overrides=desc.source_run_overrides
                ) or default_series_label(desc.series)
        else:
            labels[bid] = str(desc.series.label)

    # Disambiguate colliding auto-named chips within each visible scope.
    for extractor in (
        lambda d: _member_period_label(d.series, d.source_run_overrides),
        lambda d: compact_member_range(d.series, source_run_overrides=d.source_run_overrides),
        lambda d: fit_range_label(d.series) or _recorded_member_fit_range(d.series),
        lambda d: composite_model_label(d.series.canonical_model) or "",
        lambda d: (d.group_suffix or "").strip(),
    ):
        buckets: dict[tuple[str | None, str], list[str]] = {}
        for desc in descriptors:
            bid = desc.series.batch_id
            if bid not in auto_ids:
                continue
            key = (scope_by_id[bid], labels[bid])
            buckets.setdefault(key, []).append(bid)
        for colliding_ids in buckets.values():
            if len(colliding_ids) < 2:
                continue
            parts = {bid: extractor(by_id[bid]) for bid in colliding_ids}
            # Only append this differentiator when it actually separates chips.
            if len(set(parts.values())) < 2:
                continue
            for bid, part in parts.items():
                if part and part not in labels[bid].split(" · "):
                    labels[bid] = f"{labels[bid]} · {part}"

    # Final ordinal fallback for identical chips in one visible scope.
    seen_counts: Counter[tuple[str | None, str]] = Counter()
    totals = Counter(
        (scope_by_id[desc.series.batch_id], labels[desc.series.batch_id])
        for desc in descriptors
        if desc.series.batch_id in auto_ids
    )
    for desc in descriptors:
        bid = desc.series.batch_id
        if bid not in auto_ids:
            continue
        key = (scope_by_id[bid], labels[bid])
        if totals[key] > 1:
            seen_counts[key] += 1
            if seen_counts[key] > 1:
                labels[bid] = f"{labels[bid]} ({seen_counts[key]})"

    for desc in descriptors:
        if desc.phase_prefix:
            bid = desc.series.batch_id
            if labels[bid] != desc.phase_prefix and not labels[bid].startswith(
                f"{desc.phase_prefix} · "
            ):
                labels[bid] = f"{desc.phase_prefix}: {labels[bid]}"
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

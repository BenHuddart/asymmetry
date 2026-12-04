"""Recorded-geometry grouping advisory resolution and formatting."""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Set
from html import escape
from typing import Any

from asymmetry.core.data.dataset import MuonDataset
from asymmetry.core.instrument import recommend_grouping_preset_for_run
from asymmetry.core.instruments.resolution import resolve_instrument
from asymmetry.gui.utils.run_sources import dataset_source_file

_DERIVED_PROVENANCE_KEYS = (
    "synthetic",
    "simulation",
    "combined_from",
    "combination",
    "degraded",
)


def recorded_field_tag(metadata: Mapping[str, Any] | None) -> str:
    """Return the recorded field-geometry tag from *metadata*, or ``""``."""
    if not isinstance(metadata, Mapping):
        return ""
    for key in ("field_state", "magnetic_field_state", "field_direction"):
        raw = metadata.get(key)
        if raw is not None:
            text = str(raw).strip()
            if text:
                return text
    return ""


def is_file_backed_geometry(
    metadata: Mapping[str, Any] | None,
    *,
    source_file: str | None = None,
) -> bool:
    """Return True only when the run's geometry came from a single loaded file."""
    meta = metadata if isinstance(metadata, Mapping) else {}
    if meta.get("field_direction_source") == "user":
        return False
    if any(meta.get(key) for key in _DERIVED_PROVENANCE_KEYS):
        return False
    resolved_source = str(source_file or meta.get("source_file") or "").strip()
    return bool(resolved_source)


def _geometry_prefix(
    metadata: Mapping[str, Any] | None,
    *,
    field_tag: str | None = None,
    field_direction: str | None = None,
    source_file: str | None = None,
) -> str:
    """Attribute the advisory to a file tag or derived/selected geometry."""
    tag = (
        (field_tag or "").strip() or recorded_field_tag(metadata) or (field_direction or "").strip()
    )
    if not tag:
        raise ValueError("Transverse grouping hint requires a recorded field tag or direction")
    if is_file_backed_geometry(metadata, source_file=source_file):
        return f"File tag: {tag}"
    return f"Field geometry: {tag}"


def format_plot_grouping_hint(
    recommended_preset: str,
    metadata: Mapping[str, Any] | None = None,
    *,
    field_tag: str | None = None,
    source_file: str | None = None,
) -> str:
    """Format the rich-text plot/Fourier grouping advisory banner."""
    prefix = escape(_geometry_prefix(metadata, field_tag=field_tag, source_file=source_file))
    preset = escape(recommended_preset)
    return f'{prefix} · If transverse, consider {preset}. <a href="#grouping">Open Grouping…</a>'


def format_detector_layout_grouping_hint(
    recommended_preset: str,
    *,
    metadata: Mapping[str, Any] | None = None,
    field_tag: str | None = None,
    field_direction: str | None = None,
    source_file: str | None = None,
) -> str:
    """Format the plain-text advisory shown inside the Detector Layout Editor."""
    prefix = _geometry_prefix(
        metadata,
        field_tag=field_tag,
        field_direction=field_direction,
        source_file=source_file,
    )
    return f"{prefix} · If transverse, consider {recommended_preset}. Click Apply Grouping."


def resolve_plot_grouping_hint(
    current_dataset: MuonDataset | None,
    displayed_datasets: Iterable[MuonDataset | None],
    *,
    dismissed: Set[tuple[int, str]],
) -> tuple[tuple[int, str] | None, str | None]:
    """Return ``(hint_key, rich_text)`` for the current plot selection.

    Only surfaces the advisory when at most one distinct run is displayed so
    an overlay never attributes one member's recorded tag to the whole plot.
    """
    distinct_runs = {
        int(ds.run_number) for ds in displayed_datasets if ds is not None and ds.run is not None
    }
    if current_dataset is None or current_dataset.run is None or len(distinct_runs) > 1:
        return None, None

    recommended = recommend_grouping_preset_for_run(
        n_histograms=len(current_dataset.run.histograms),
        metadata=current_dataset.metadata,
        current_preset=current_dataset.run.grouping.get("grouping_preset"),
        instrument_context=resolve_instrument(current_dataset.run),
    )
    if recommended is None:
        return None, None

    run_key = (int(current_dataset.run_number), recommended)
    if run_key in dismissed:
        return None, None
    return run_key, format_plot_grouping_hint(
        recommended,
        current_dataset.metadata,
        source_file=dataset_source_file(current_dataset),
    )

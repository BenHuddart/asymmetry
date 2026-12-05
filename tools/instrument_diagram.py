"""Render reviewer-facing instrument SVG schematics with explicit legends."""

from __future__ import annotations

import math
from pathlib import Path

from asymmetry.core.instruments.numbering import numbering_template
from asymmetry.core.instruments.readouts import layout_for_readout_set
from asymmetry.core.instruments.resolve import layout_from_profile
from asymmetry.core.instruments.schema import InstrumentProfile
from asymmetry.gui.utils import detector_drawing

_ACTIVE_UNGROUPED_STYLE = {
    "facecolor": "#ffffff",
    "edgecolor": "0.25",
    "linewidth": 0.9,
}
_READONLY_CONTEXT_STYLE = {
    "facecolor": "#e2e5ea",
    "edgecolor": "0.55",
    "linewidth": 0.75,
    "linestyle": "--",
    "hatch": "///",
}


def _build_legend(layout, preset, memberships, *, blank: bool):
    import matplotlib as mpl
    from matplotlib.patches import Patch

    segments = tuple(
        segment
        for group in (*(bank.segments for bank in layout.banks), layout.auxiliary)
        for segment in group
    )
    present_groups = {
        memberships[segment.detector_id]
        for segment in segments
        if not segment.read_only and segment.detector_id in memberships
    }
    has_ungrouped_active = any(
        not segment.read_only
        and segment.shape in {"wedge", "rectangle"}
        and segment.detector_id not in memberships
        for segment in segments
    )
    has_readonly_context = any(
        segment.read_only and segment.shape in {"wedge", "rectangle"} for segment in segments
    )
    handles: list[Patch] = []
    title: str | None = None
    if not blank:
        if preset is not None:
            for group_id, group in preset.groups.items():
                if group_id in present_groups:
                    handles.append(
                        Patch(
                            facecolor=mpl.colors.to_rgba(f"C{(group_id - 1) % 10}", 0.42),
                            edgecolor="0.28",
                            linewidth=0.75,
                            label=group.name,
                        )
                    )
            if present_groups:
                title = f"{preset.name} preset"
        if has_ungrouped_active and (present_groups or has_readonly_context):
            handles.append(Patch(**_ACTIVE_UNGROUPED_STYLE, label="Ungrouped (active)"))
        if has_readonly_context:
            handles.append(Patch(**_READONLY_CONTEXT_STYLE, label="Repeated context (read-only)"))
    elif has_readonly_context:
        handles = [
            Patch(**_ACTIVE_UNGROUPED_STYLE, label="Editable slot"),
            Patch(**_READONLY_CONTEXT_STYLE, label="Repeated context (read-only)"),
        ]
    return handles, title


def render_profile_diagram(
    profile: InstrumentProfile,
    acquisition: str | None,
    output: Path,
    *,
    n_histograms: int | None = None,
    blank: bool = False,
    readout_set: str | None = None,
) -> None:
    """Render the same resolved primitive coordinates as the detector editor."""
    import matplotlib as mpl
    from matplotlib.figure import Figure
    from matplotlib.patches import Circle, Rectangle, Wedge

    layout = layout_from_profile(profile, acquisition, n_histograms=n_histograms)
    if layout.readout_sets:
        layout = layout_for_readout_set(layout, readout_set or layout.readout_sets[0].key)
    slots = (
        {slot.ordinal: slot for slot in numbering_template(profile, acquisition)}
        if acquisition
        else {}
    )
    views = (
        next(config.views for config in profile.detectors.acquisitions if config.key == acquisition)
        if acquisition is not None
        else ()
    )
    preset = next(iter(layout.presets.values()), None)
    memberships = (
        {
            ordinal: group_id
            for group_id, group in preset.groups.items()
            for ordinal in group.detector_ids
        }
        if preset
        else {}
    )
    legend_handles, legend_title = _build_legend(layout, preset, memberships, blank=blank)

    fig_width = max(6.0, 5.0 * len(layout.banks))
    max_cols = 4 if fig_width < 8.0 else 5
    ncol = min(len(legend_handles), max_cols) if legend_handles else 0
    legend_rows = math.ceil(len(legend_handles) / ncol) if ncol else 0
    legend_height_in = (
        ((0.32 if legend_title else 0.10) + 0.28 * legend_rows) if legend_handles else 0.0
    )
    base_height = 6.9 if layout.auxiliary else 5.6
    fig_height = base_height + legend_height_in
    figure = Figure(figsize=(fig_width, fig_height))
    bank_axes, auxiliary_axes = detector_drawing.schematic_axes(figure, layout)
    panels = [
        (axes, bank.name, bank.segments, bank.beam)
        for axes, bank in zip(bank_axes, layout.banks, strict=True)
    ]
    if auxiliary_axes is not None:
        panels.append((auxiliary_axes, "Auxiliary — position unspecified", layout.auxiliary, None))

    for axes, name, segments, beam in panels:
        axes.set_aspect("equal")
        axes.axis("off")
        axes.set_title(name)
        for segment in segments:
            if segment.shape == "wedge":
                patch = Wedge(
                    (0, 0),
                    segment.r_outer,
                    segment.angle_start_deg,
                    segment.angle_end_deg,
                    width=segment.r_outer - segment.r_inner,
                )
                radius = (segment.r_inner + segment.r_outer) / 2
                x = radius * math.cos(math.radians(segment.angle_center_deg))
                y = radius * math.sin(math.radians(segment.angle_center_deg))
            elif segment.shape == "rectangle":
                patch = Rectangle(
                    (segment.x_center - segment.width / 2, segment.y_center - segment.height / 2),
                    segment.width,
                    segment.height,
                    angle=segment.rotation_deg,
                    rotation_point="center",
                )
                x, y = segment.x_center, segment.y_center
            else:
                radius = segment.width / 2
                patch = Circle((segment.x_center, segment.y_center), radius, fill=False)
                axes.text(
                    segment.x_center,
                    segment.y_center,
                    "·" if segment.shape == "endon_out" else "×",
                    ha="center",
                    va="center",
                )
                x, y = segment.x_center, segment.y_center - radius - 0.1

            is_filled = segment.shape in {"wedge", "rectangle"}
            if not is_filled:
                patch.set_facecolor("none")
                patch.set_edgecolor("0.35")
                patch.set_linewidth(0.7)
            elif segment.read_only:
                patch.set(**_READONLY_CONTEXT_STYLE)
            elif not blank and segment.detector_id in memberships:
                group_color = f"C{(memberships[segment.detector_id] - 1) % 10}"
                patch.set_facecolor(mpl.colors.to_rgba(group_color, 0.42))
                patch.set_edgecolor("0.28")
                patch.set_linewidth(0.75)
            else:
                patch.set(**_ACTIVE_UNGROUPED_STYLE)
            axes.add_patch(patch)

            label = (
                str(segment.detector_id) if segment.detector_id is not None else segment.label or ""
            )
            if blank and segment.detector_id in slots:
                slot = slots[segment.detector_id]
                label = slot.channel if segment.read_only else f"{slot.channel}\n___\n# ___"
            elif segment.shape == "rectangle" and segment.detector_id in slots:
                label = f"{segment.detector_id}\n{slots[segment.detector_id].channel}"
            text_kwargs = {}
            if segment.read_only and is_filled:
                text_kwargs["bbox"] = {
                    "boxstyle": "round,pad=0.12",
                    "facecolor": "#e2e5ea",
                    "edgecolor": "none",
                    "alpha": 0.9,
                }
            axes.text(
                x,
                y,
                label,
                ha="center",
                va="top" if segment.shape.startswith("endon_") else "center",
                fontsize=6.5 if blank else 9,
                color="0.42" if segment.read_only else "0.12",
                **text_kwargs,
            )

        detector_drawing.draw_beam(axes, beam)
        detector_drawing.draw_readout_rows(axes, segments)
        for arrow in layout.reference_arrows:
            axes.annotate(
                "",
                xy=arrow.end,
                xytext=arrow.start,
                color=arrow.color,
                fontsize=10,
                ha="center",
                va="bottom",
                arrowprops={"arrowstyle": "->", "color": arrow.color},
            )
            axes.text(
                (arrow.start[0] + arrow.end[0]) / 2,
                (arrow.start[1] + arrow.end[1]) / 2 + 0.1,
                arrow.label,
                color=arrow.color,
                ha="center",
                va="bottom",
                fontsize=10,
            )
            axes.update_datalim((arrow.start, arrow.end))
        axes.autoscale_view()
        axes.margins(0.12)

    config_label = (
        next(config.label for config in profile.detectors.acquisitions if config.key == acquisition)
        if acquisition is not None
        else "Generic acquired channels"
    )
    figure.suptitle(f"{profile.identity.name}: {config_label}", y=1.0 - 0.22 / fig_height)
    if legend_handles:
        figure.legend(
            handles=legend_handles,
            loc="upper center",
            bbox_to_anchor=(0.5, 1.0 - 0.50 / fig_height),
            ncol=ncol,
            frameon=True,
            facecolor="#f8fafc",
            edgecolor="0.82",
            fontsize=8.5,
            handlelength=1.5,
            columnspacing=1.2,
            handletextpad=0.5,
            title=legend_title,
            title_fontsize=8.5,
        )
    figure.text(
        0.5,
        0.052 if blank else 0.044,
        " · ".join(dict.fromkeys(f"{view.scale}; {view.units}" for view in views))
        or "Dimensionless schematic",
        ha="center",
        fontsize=8,
    )
    if blank:
        figure.text(
            0.5,
            0.018,
            f"Slot prefix: {profile.identity.key}/{acquisition}/ · Blanks: readout label / histogram number; hatched dashed: repeated context",
            ha="center",
            fontsize=8,
        )
    top_margin = 1.0 - (0.62 + legend_height_in + (0.22 if legend_handles else 0.0)) / fig_height
    figure.subplots_adjust(
        left=0.03,
        right=0.97,
        bottom=0.11 if layout.auxiliary else 0.15,
        top=top_margin,
        wspace=0.1,
        hspace=0.38 if layout.auxiliary else 0.2,
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    with mpl.rc_context({"svg.hashsalt": "asymmetry-instruments", "svg.fonttype": "none"}):
        figure.savefig(output, format="svg", metadata={"Date": None, "Creator": "Asymmetry"})

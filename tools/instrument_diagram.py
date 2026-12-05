"""Render instrument schematic diagrams from resolved profile data."""

from __future__ import annotations

from pathlib import Path

from asymmetry.core.instruments.numbering import numbering_template
from asymmetry.core.instruments.readouts import layout_for_readout_set
from asymmetry.core.instruments.resolve import layout_from_profile
from asymmetry.core.instruments.schema import InstrumentProfile
from asymmetry.gui.utils import detector_drawing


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
    figure = Figure(figsize=(max(6, 5 * len(layout.banks)), 6.5 if layout.auxiliary else 5.3))
    bank_axes, auxiliary_axes = detector_drawing.schematic_axes(figure, layout)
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
    panels = [
        (axes, bank.name, bank.segments, bank.beam)
        for axes, bank in zip(bank_axes, layout.banks, strict=True)
    ]
    if auxiliary_axes is not None:
        panels.append((auxiliary_axes, "Auxiliary — position unspecified", layout.auxiliary, None))
    for index, (axes, name, segments, beam) in enumerate(panels):
        axes.set_aspect("equal")
        axes.axis("off")
        axes.set_title(name)
        for segment in segments:
            color = (
                "0.93"
                if blank or segment.read_only or segment.detector_id not in memberships
                else f"C{(memberships[segment.detector_id] - 1) % 10}"
            )
            if segment.shape == "wedge":
                patch = Wedge(
                    (0, 0),
                    segment.r_outer,
                    segment.angle_start_deg,
                    segment.angle_end_deg,
                    width=segment.r_outer - segment.r_inner,
                )
                import math

                radius = (segment.r_inner + segment.r_outer) / 2
                x, y = (
                    radius * math.cos(math.radians(segment.angle_center_deg)),
                    radius * math.sin(math.radians(segment.angle_center_deg)),
                )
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
            patch.set_facecolor(
                mpl.colors.to_rgba(color, 0.4)
                if segment.shape in {"wedge", "rectangle"}
                else "none"
            )
            patch.set_edgecolor("0.35")
            patch.set_linewidth(0.7)
            if segment.read_only:
                patch.set_linestyle("--")
            axes.add_patch(patch)
            label = (
                str(segment.detector_id) if segment.detector_id is not None else segment.label or ""
            )
            if blank and segment.detector_id in slots:
                slot = slots[segment.detector_id]
                label = slot.channel if segment.read_only else f"{slot.channel}\n___\n# ___"
            elif segment.shape == "rectangle" and segment.detector_id in slots:
                label = f"{segment.detector_id}\n{slots[segment.detector_id].channel}"
            axes.text(
                x,
                y,
                label,
                ha="center",
                va="top" if segment.shape.startswith("endon_") else "center",
                fontsize=6.5 if blank else 9,
                color="0.5" if segment.read_only else "0.15",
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
    figure.suptitle(
        f"{profile.identity.name}: {next(config.label for config in profile.detectors.acquisitions if config.key == acquisition) if acquisition is not None else 'Generic acquired channels'}"
    )
    figure.text(
        0.5,
        0.055,
        " · ".join(dict.fromkeys(f"{view.scale}; {view.units}" for view in views))
        or "Dimensionless schematic",
        ha="center",
        fontsize=8,
    )
    if blank:
        figure.text(
            0.5,
            0.02,
            f"Slot prefix: {profile.identity.key}/{acquisition}/ · Blanks: readout label / histogram number; grey: repeated context",
            ha="center",
            fontsize=8,
        )
    figure.subplots_adjust(left=0.03, right=0.97, bottom=0.12, top=0.88, wspace=0.1)
    output.parent.mkdir(parents=True, exist_ok=True)
    with mpl.rc_context({"svg.hashsalt": "asymmetry-instruments", "svg.fonttype": "none"}):
        figure.savefig(output, format="svg", metadata={"Date": None, "Creator": "Asymmetry"})

"""Single-fit form provenance shown in the Results card."""

from dataclasses import dataclass

from asymmetry.core.data.dataset import MuonDataset
from asymmetry.gui.utils.run_metadata import fields_are_effectively_constant, recorded_field_gauss


@dataclass(frozen=True)
class CarrySource:
    """The run and its recorded field when its form became the seed source."""

    run_number: int
    field_gauss: float | None

    @classmethod
    def from_dataset(cls, dataset: MuonDataset) -> "CarrySource":
        return cls(int(dataset.run_number), recorded_field_gauss(dataset))


def carry_tag(
    source: CarrySource | None, projection: str | None, dataset: MuonDataset | None
) -> tuple[str, str]:
    """Format the tag and its tooltip for a carried fit form."""
    tag = "carried seeds" if source is None else f"seeds from {source.run_number}"
    origin = "" if source is None else f" from run {source.run_number}"
    suffix = f" ({projection})" if projection else ""
    tooltip = f"Model carried{origin}{suffix} — not fitted for this run"
    from_field = source.field_gauss if source is not None else None
    to_field = recorded_field_gauss(dataset)
    if (
        from_field is not None
        and to_field is not None
        and not fields_are_effectively_constant([from_field, to_field])
    ):
        source_label, target_label = f"{from_field:.6g} G", f"{to_field:.6g} G"
        tag += f" · {source_label} → {target_label}"
        tooltip += f". Recorded applied field changed from {source_label} to {target_label}."
    return tag, tooltip

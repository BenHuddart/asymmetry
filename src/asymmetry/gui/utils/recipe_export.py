"""Write the shared disclosed recipe header for plotted data and GLE sidecars."""

import json
from itertools import groupby

import asymmetry
from asymmetry.core.data.recipe_export import exported_recipe


def _instrument(record):
    source = record.get("source") or {}
    assessment = source.get("source_assessment") or {}
    grouping = record.get("grouping_provenance") or {}
    return record.get("instrument") or assessment.get("profile_key") or grouping.get("profile_key")


def _detector_indices(indices):
    ranges = []
    for _, run in groupby(enumerate(indices), key=lambda item: item[1] - item[0]):
        span = [index for _, index in run]
        first, last = span[0], span[-1]
        ranges.append(str(first) if first == last else f"{first}–{last}")
    return "[" + ", ".join(ranges) + "]"


def _correction_summary(value):
    if not isinstance(value, dict):
        return value
    requested, status = value.get("requested"), value.get("status")
    if requested in (None, "off", "none") and status == "off":
        return status
    if requested and status and requested != status:
        return f"{requested.replace('_', ' ')} ({status})"
    return requested or status


def _reduction_summary(record, scope=(), *, parent_instrument=None, aligned_t0=None):
    """Keep facts at their recorded period, preparation or constituent scope."""
    constituents = record.get("constituents") or ()
    instruments = {_instrument(member) for member in constituents}
    instrument = _instrument(record)
    if instruments and instruments != {instrument}:
        instrument = None
    facts = [f"instrument {instrument}"] if instrument and instrument != parent_instrument else []

    if instruments == {None} and len(constituents) == 1:
        (member,) = constituents
        source = record.get("source")
        profile = (record.get("grouping_provenance") or {}).get("profile_key")
        if (
            profile
            and source
            and member.get("source") == source
            and member.get("acquired_arithmetic") is False
            and "input_number" in member
            and member["input_number"] is None
        ):
            facts.append(f"grouping profile {profile}")

    groups = record.get("groups") or {}
    forward, backward = groups.get("forward"), groups.get("backward")
    if forward is not None and backward is not None:
        facts.append(
            "F/B groups (zero-based histogram slots across constituents) "
            f"{_detector_indices(forward)} / {_detector_indices(backward)}"
        )
    if (alpha := record.get("alpha")) is not None:
        facts.append(f"α {alpha}")

    t0 = (record.get("alignment") or {}).get("common_t0_bin")
    time = record.get("t0_time_us")
    if t0 is not None:
        facts.append(
            f"aligned t0 (zero-based bin) {t0}" + (f" ({time} µs)" if time is not None else "")
        )
    elif time is not None:
        facts.append(f"aligned t0 {time} µs")
    detector_t0 = {
        detector["t0_bin"]
        for detector in record.get("detectors") or ()
        if detector.get("t0_bin") is not None
    }
    if detector_t0 and detector_t0 != {aligned_t0}:
        facts.append("detector t0 bins (zero-based) " + ", ".join(map(str, sorted(detector_t0))))
    window = record.get("good_window") or {}
    first, last = window.get("first"), window.get("last")
    if first is not None and last is not None:
        facts.append(f"aligned good bins (zero-based) {first}–{last}")
    else:
        for end, value in (("first", first), ("last", last)):
            if value is not None:
                facts.append(f"aligned {end} good bin (zero-based) {value}")

    corrections = record.get("corrections") or {}
    for name in ("deadtime", "background"):
        if outcome := _correction_summary(corrections.get(name)):
            facts.append(f"{name} {outcome}")
    binning = record.get("binning") or {}
    mode = binning.get("mode")
    if mode in (None, "fixed") and binning.get("factor") is not None:
        facts.append(f"base bunch ×{binning['factor']}")
    elif mode:
        facts.append(f"base binning {mode.replace('_', ' ')}")
    if (merge := binning.get("merge")) is not None and merge > 1:
        facts.append(f"bin merge ×{merge}")
    for index, (start, stop, factor) in enumerate(binning.get("selections") or (), 1):
        if factor is not None and factor > 1 and start is not None and stop is not None:
            facts.append(f"selection {index} bunch ×{factor} on input bins [{start}, {stop})")
    for step in record.get("curve_operations") or ():
        if (
            step.get("operation") == "mean_curve_bins"
            and (factor := step.get("factor")) is not None
        ):
            facts.append(f"curve bunch ×{factor}")
    if facts:
        qualifier = f" ({' / '.join(scope)})" if scope else ""
        yield f" Effective reduction{qualifier}: {' | '.join(facts)}"

    children = [
        *((name.capitalize(), record.get(name)) for name in ("input", "prepared", "recipe")),
        *((f"Period {name}", child) for name, child in (record.get("periods") or {}).items()),
        *((f"Input {index}", child) for index, child in enumerate(record.get("inputs") or (), 1)),
    ]
    for label, child in children:
        if child:
            yield from _reduction_summary(child, (*scope, label))
    for index, member in enumerate(constituents, 1):
        yield from _reduction_summary(
            member,
            (*scope, f"Constituent {index}"),
            parent_instrument=instrument,
            aligned_t0=t0,
        )


def comment_line(text, marker="!"):
    """Return one physical line; a line break inside *text* would start a data row."""
    return marker + " ".join(text.splitlines()) + "\n"


def write_comment(stream, text=""):
    stream.write(comment_line(text))


def write_export_version(stream):
    write_comment(stream, f" Exported by Asymmetry {asymmetry.__version__}")


def write_recipe_header(stream, payload, *, x_range=None, bake_waterfall_offset=True):
    """Keep the header bound to the actual writer's row selection and offset."""
    recipe = exported_recipe(payload, x_range=x_range, bake_waterfall_offset=bake_waterfall_offset)
    if recipe is not None:
        for line in _reduction_summary(recipe):
            write_comment(stream, line)
    write_comment(
        stream, " computation_revision: " + json.dumps(payload.get("computation_revision"))
    )
    write_comment(
        stream, " effective_recipe: " + json.dumps(recipe, sort_keys=True, allow_nan=False)
    )
    display = {
        key: value
        for key, value in payload.get("run_metadata", {}).items()
        if key
        in {"rrf_frame", "rrf_frequency_mhz", "rrf_phase_deg", "rrf_bandwidth_mhz", "rrf_trim"}
    }
    if display:
        write_comment(
            stream, " display_transform: " + json.dumps(display, sort_keys=True, allow_nan=False)
        )

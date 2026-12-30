"""Draft-profile / payload bridging helpers for the grouping editor.

The grouping dialog edits an in-memory :class:`~asymmetry.core.project.profiles.GroupingProfile`
(the *draft*) through the historical per-control form, which reads and writes a
flat ``run.grouping`` *payload* dict. This module is the seam between the two:

* :func:`payload_from_profile_for_preview` resolves a draft against a preview run
  so the form controls (which still speak "payload") can be seeded from the draft
  plus the preview run's per-run facts.
* :func:`profile_from_form_payload` lifts the shareable settings back out of the
  payload the form built into an updated draft (preserving the draft's name /
  fingerprint / active flag).
* :func:`preset_payload` turns an instrument :class:`PresetGrouping` into the
  groups / names / forward / backward / projections a form apply needs, and
  :func:`payload_matches_preset` reports whether a payload still equals a named
  preset (so a drifted draft can drop its stale ``grouping_preset``).

Keeping this logic out of the ~2.7k-line dialog module makes the preset-drift and
draft-isolation rules testable in isolation.
"""

from __future__ import annotations

from typing import Any

from asymmetry.core.data.dataset import Run
from asymmetry.core.instrument import (
    InstrumentLayout,
    PresetGrouping,
    instrument_display_name,
)
from asymmetry.core.instruments.readouts import readout_presets
from asymmetry.core.io.periods import held_period_count
from asymmetry.core.project.calibration import (
    CALIBRATION_PAYLOAD_KEYS,
    CalibratedCoefficient,
    QuickCalibratedCoefficient,
)
from asymmetry.core.project.profiles import (
    AlphaPolicy,
    GoodWindowPolicy,
    GroupingProfile,
    ProfileFingerprint,
    profile_from_payload,
    resolve_effective_grouping,
)
from asymmetry.core.transform.grouping import resolve_group_indices
from asymmetry.core.transform.projections import _AXIS_ALPHA_KEYS


def instrument_display_for_fingerprint(
    fingerprint: ProfileFingerprint,
    all_fingerprints: list[ProfileFingerprint],
) -> str:
    """Return the user-facing instrument label for *fingerprint*.

    The grouping editor keys everything off a
    :class:`~asymmetry.core.project.profiles.ProfileFingerprint`
    ``(instrument, histogram_count)`` pair, but the term "fingerprint" never
    appears in the interface — the user only ever sees the *instrument*.

    The label is the instrument's display name (``"GPS"``), resolved through
    :func:`instrument_display_name` so a variant key such as ``"GPS-RD"`` still
    reads as ``"GPS"``. The detector count is appended — ``"GPS (6 detectors)"``
    — only when *another* fingerprint in *all_fingerprints* shares the same
    display name, so the two are told apart. An empty / unresolved instrument
    falls back to ``"<N> detectors"`` (or ``"Unknown instrument"`` when even the
    count is unknown).

    Parameters
    ----------
    fingerprint
        The fingerprint to describe.
    all_fingerprints
        Every fingerprint present in the current project; used only to decide
        whether the detector-count disambiguator is needed.
    """
    display = instrument_display_name(fingerprint.instrument).strip()
    count = int(fingerprint.histogram_count)
    if not display:
        if count > 0:
            noun = "detector" if count == 1 else "detectors"
            return f"{count} {noun}"
        return "Unknown instrument"

    # Disambiguate only when a *different* fingerprint shares this display name.
    shared = False
    for other in all_fingerprints:
        if other is fingerprint:
            continue
        if int(other.histogram_count) == count and other.instrument == fingerprint.instrument:
            # The same fingerprint may appear twice in the list; ignore exact twins.
            continue
        if instrument_display_name(other.instrument).strip() == display:
            shared = True
            break
    if shared:
        noun = "detector" if count == 1 else "detectors"
        return f"{display} ({count} {noun})"
    return display


def payload_from_profile_for_preview(
    profile: GroupingProfile, preview_run, **timing_options
) -> dict[str, Any]:
    """Resolve *profile* against *preview_run* into a full grouping payload.

    This is exactly :func:`resolve_effective_grouping`, exposed under a name that
    documents its dialog use: seed the payload-speaking form controls from the
    draft profile merged with the preview run's own per-run facts (t0, good-bin
    window, file deadtime, period tables). Changing the preview run therefore
    only changes the per-run facts, never the draft's shareable settings.
    """
    return resolve_effective_grouping(profile, preview_run, **timing_options)


def profile_from_form_payload(
    payload: dict[str, Any],
    *,
    name: str,
    fingerprint: ProfileFingerprint,
    active: bool = True,
    alpha_policy: AlphaPolicy | None = None,
    calibration_source: GroupingProfile | None = None,
    good_window_policy: GoodWindowPolicy | None = None,
) -> GroupingProfile:
    """Lift the shareable settings out of a form-built *payload* into a profile.

    Thin wrapper over :func:`profile_from_payload` that names the dialog use: the
    form's ``_current_grouping_payload`` output is turned back into the draft
    profile on every edit and at apply time. Per-run/file-derived keys in the
    payload are ignored (they come back from the run at resolve time).
    An explicit ``alpha_policy`` preserves the editor's selected policy; a
    numeric preview value alone cannot distinguish fixed and automatic alpha.
    """
    fields = (
        payload
        if calibration_source is None
        else {key: value for key, value in payload.items() if key not in CALIBRATION_PAYLOAD_KEYS}
    )
    profile = profile_from_payload(fields, name, fingerprint, active=active)
    if alpha_policy is not None:
        profile.alpha_policy = alpha_policy
    if calibration_source is not None:
        profile.calibration_records = calibration_source.calibration_records
        if alpha_policy is None and (
            payload.get("projections")
            or isinstance(
                calibration_source.alpha_policy, (CalibratedCoefficient, QuickCalibratedCoefficient)
            )
        ):
            profile.alpha_policy = calibration_source.alpha_policy
        bindings = {}
        keys = _AXIS_ALPHA_KEYS
        for label, policy in calibration_source.projection_alpha_policies.items():
            value = (
                payload.get(keys.get(label))
                if label in keys
                else next(
                    (p.get("alpha") for p in profile.projections if p["label"] == label), None
                )
            )
            if value is not None and abs(float(value) - policy.value) < 0.5e-6:
                bindings[label] = policy
        if bindings:
            profile.projection_alpha_policies = bindings
        previous = calibration_source.beta_policy
        if payload.get("projections"):
            profile.beta_policy = previous
        elif isinstance(previous, CalibratedCoefficient) and (
            profile.beta_policy.method == previous.method
            and profile.beta_policy.source_run == previous.source_run
            and profile.beta_policy.error == previous.error
            and abs(profile.beta_policy.value - previous.value) < 0.5e-6
        ):
            profile.beta_policy = previous
    if good_window_policy is not None:
        profile.good_window_policy = good_window_policy
    return profile


def preset_payload(
    instrument: InstrumentLayout, preset_name: str, *, readout_set: str | None = None
) -> dict[str, Any] | None:
    """Return the groups/names/slots/projections a preset assigns, or ``None``.

    The returned dict has the payload keys the grouping form consumes when a
    preset is applied to the draft: ``groups`` (1-based detector id lists),
    ``group_names``, ``forward_group``, ``backward_group``, ``grouping_preset``,
    and ``projections``. ``None`` when the instrument has no such preset.
    """
    preset = instrument.presets.get(preset_name)
    if preset is None:
        return None
    chosen = readout_set
    if instrument.readout_sets:
        if chosen is None:
            chosen = next(
                r.key
                for r in instrument.readout_sets
                if preset_name in readout_presets(instrument, r.key)
            )
        if preset_name not in readout_presets(instrument, chosen):
            raise ValueError("Preset is unavailable for the selected readout set")
    groups: dict[int, list[int]] = {}
    group_names: dict[int, str] = {}
    for gid, gdef in preset.groups.items():
        if not gdef.detector_ids:
            continue
        groups[int(gid)] = sorted(int(d) for d in gdef.detector_ids)
        if gdef.name:
            group_names[int(gid)] = str(gdef.name)
    return {
        "groups": groups,
        "group_names": group_names,
        "forward_group": int(preset.forward_group),
        "backward_group": int(preset.backward_group),
        "grouping_preset": preset_name,
        **({"readout_set": chosen} if chosen is not None else {}),
        "instrument": instrument.name,
        "projections": [dict(p.to_payload()) for p in preset.projections],
    }


def _preset_groups(preset: PresetGrouping) -> dict[int, set[int]]:
    return {
        int(gid): {int(d) for d in gdef.detector_ids}
        for gid, gdef in preset.groups.items()
        if gdef.detector_ids
    }


def payload_matches_preset(
    payload: dict[str, Any], instrument: InstrumentLayout, preset_name: str
) -> bool:
    """Return whether *payload* still equals the named preset of *instrument*.

    Compares the same fields the detector-layout editor uses for its
    ``(Current: …)`` status: the group→detector-id sets, the group names, and the
    forward/backward slot ids. When any differs the draft has *drifted* from the
    preset and the caller should clear the stale ``grouping_preset`` marker.
    Detector ids in *payload* are 1-based (as the form stores them).
    """
    preset = instrument.presets.get(preset_name)
    if preset is None:
        return False

    raw_groups = payload.get("groups")
    if not isinstance(raw_groups, dict):
        return False
    try:
        current_groups = {
            int(key): {index + 1 for index in resolve_group_indices(raw_groups, key)}
            for key in raw_groups
        }
    except ValueError:
        return False
    if current_groups != _preset_groups(preset):
        return False

    raw_names = payload.get("group_names")
    current_names = (
        {int(k): str(v) for k, v in raw_names.items() if _is_int(k) and str(v).strip()}
        if isinstance(raw_names, dict)
        else {}
    )
    preset_names = {int(gid): str(gdef.name) for gid, gdef in preset.groups.items() if gdef.name}
    if current_names != preset_names:
        return False

    try:
        if int(payload.get("forward_group", -1)) != int(preset.forward_group):
            return False
        if int(payload.get("backward_group", -1)) != int(preset.backward_group):
            return False
    except (TypeError, ValueError):
        return False
    return True


def _is_int(value: object) -> bool:
    try:
        int(value)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return False
    return True


__all__ = [
    "instrument_display_for_fingerprint",
    "payload_from_profile_for_preview",
    "profile_from_form_payload",
    "preset_payload",
    "payload_matches_preset",
]


def profile_from_run(run: Run, name: str, fingerprint: ProfileFingerprint) -> GroupingProfile:
    """Start a profile from *run*'s settings; only a two-period run supplies an RG Mode."""
    payload = dict(run.grouping) if isinstance(run.grouping, dict) else {}
    if held_period_count(run) != 2:
        payload.pop("period_mode", None)
    return profile_from_form_payload(payload, name=name, fingerprint=fingerprint, active=True)

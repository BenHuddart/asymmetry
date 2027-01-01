"""Repair of stored manual t0 policies when a project opens."""

import logging

from asymmetry.core.project.profiles import ProfileFingerprint, T0Policy, heal_t0_policies
from tests.core.test_grouping_profiles import _base_profile, _run_with_detector_t0


def test_heal_converts_a_legacy_absolute_t0_into_an_offset():
    run = _run_with_detector_t0([4, 6])
    profile = _base_profile(
        fingerprint=ProfileFingerprint("isis.emu", 2),
        groups={1: [1], 2: [2]},
        t0_policy=T0Policy(mode="manual", legacy_value=9),
    )

    messages = heal_t0_policies([profile], {1: run})

    # The run's file common t0 is max(4, 6) = 6, so bin 9 was a +3 offset.
    assert profile.t0_policy == T0Policy(mode="manual", offset_bins=3)
    assert messages == [
        (
            logging.INFO,
            "Grouping profile 'Default (EMU)': converted the stored manual t0 bin 9 to "
            "offset +3 bins against run 1's file t0 (bin 6).",
        )
    ]


def test_heal_converts_a_legacy_value_equal_to_the_file_t0_to_from_file():
    run = _run_with_detector_t0([4, 6])
    profile = _base_profile(
        fingerprint=ProfileFingerprint("isis.emu", 2),
        groups={1: [1], 2: [2]},
        t0_policy=T0Policy(mode="manual", legacy_value=6),
    )

    messages = heal_t0_policies([profile], {1: run})

    assert profile.t0_policy == T0Policy(mode="from_file")
    assert len(messages) == 1
    assert messages[0][1].endswith("to mode from_file against run 1's file t0 (bin 6).")


def test_heal_prefers_the_policys_source_run_as_the_reference():
    typed_against = _run_with_detector_t0([4, 6])
    typed_against.run_number = 7
    other = _run_with_detector_t0([1, 1])
    other.run_number = 3
    profile = _base_profile(
        fingerprint=ProfileFingerprint("isis.emu", 2),
        groups={1: [1], 2: [2]},
        t0_policy=T0Policy(mode="manual", legacy_value=9, source_run=7),
    )

    heal_t0_policies([profile], {3: other, 7: typed_against})

    assert profile.t0_policy.offset_bins == 3  # 9 - 6, not 9 - 1


def test_heal_leaves_a_legacy_value_alone_when_no_run_is_loaded():
    """Nothing resolves such a profile, so the stored value survives untouched."""
    profile = _base_profile(t0_policy=T0Policy(mode="manual", legacy_value=9))

    assert heal_t0_policies([profile], {}) == []
    assert profile.t0_policy.legacy_value == 9


def test_heal_rewrites_a_zero_offset_manual_policy_to_from_file():
    profile = _base_profile(t0_policy=T0Policy(mode="manual", offset_bins=0))

    messages = heal_t0_policies([profile], {})

    assert profile.t0_policy == T0Policy(mode="from_file")
    assert messages == [
        (
            logging.INFO,
            "Grouping profile 'Default (EMU)': manual t0 offset is 0 on every run in "
            "scope, healed to mode from_file.",
        )
    ]


def test_heal_keeps_a_real_manual_offset():
    profile = _base_profile(t0_policy=T0Policy(mode="manual", offset_bins=-2))

    assert heal_t0_policies([profile], {}) == []
    assert profile.t0_policy == T0Policy(mode="manual", offset_bins=-2)


def test_a_legacy_value_that_cannot_be_converted_is_a_warning():
    """Groups naming a detector the run lacks leave the stored value unresolved."""
    profile = _base_profile(
        fingerprint=ProfileFingerprint("isis.emu", 2),
        groups={1: [1], 2: [9]},
        t0_policy=T0Policy(mode="manual", legacy_value=9),
    )

    [(level, message)] = heal_t0_policies([profile], {1: _run_with_detector_t0([4, 6])})

    assert level == logging.WARNING
    assert "manual t0 remains unresolved" in message
    assert profile.t0_policy.legacy_value == 9

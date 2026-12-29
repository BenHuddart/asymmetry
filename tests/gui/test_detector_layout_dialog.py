"""Tests for the DetectorLayoutDialog."""

from __future__ import annotations

import os

import pytest

pytestmark = [pytest.mark.gui]

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
pytest.importorskip("PySide6")

from asymmetry.core.instrument import (
    INSTRUMENT_NAMES,
    generic_layout,
    get_instrument_layout,
    instrument_choices_for,
    instrument_display_name,
)
from asymmetry.gui.windows.detector_layout_dialog import _MAX_GROUPS, DetectorLayoutDialog


def _default_groups() -> dict[int, list[int]]:
    return {1: list(range(1, 33)), 2: list(range(33, 65))}


# ---------------------------------------------------------------------------
# Construction
# ---------------------------------------------------------------------------


class TestConstruction:
    def test_creates_for_hifi(self, qapp):
        layout = get_instrument_layout("HiFi")
        dlg = DetectorLayoutDialog(layout, groups=_default_groups())
        assert dlg is not None

    def test_creates_for_musr(self, qapp):
        layout = get_instrument_layout("MuSR")
        groups = {1: list(range(1, 33)), 2: list(range(33, 65))}
        dlg = DetectorLayoutDialog(layout, groups=groups)
        assert dlg is not None

    def test_creates_for_emu(self, qapp):
        layout = get_instrument_layout("EMU")
        groups = {1: list(range(1, 49)), 2: list(range(49, 97))}
        dlg = DetectorLayoutDialog(layout, groups=groups)
        assert dlg is not None

    def test_creates_for_flame(self, qapp):
        layout = get_instrument_layout("FLAME")
        groups = {1: [1], 2: [2]}
        dlg = DetectorLayoutDialog(layout, groups=groups)
        assert dlg is not None

    def test_creates_with_empty_groups(self, qapp):
        layout = get_instrument_layout("HiFi")
        dlg = DetectorLayoutDialog(layout, groups={})
        assert dlg is not None

    def test_creates_with_group_names(self, qapp):
        layout = get_instrument_layout("HiFi")
        dlg = DetectorLayoutDialog(
            layout,
            groups=_default_groups(),
            group_names={1: "Forward", 2: "Backward"},
        )
        assert dlg._group_names == {1: "Forward", 2: "Backward"}

    def test_eight_group_buttons_exist(self, qapp):
        layout = get_instrument_layout("HiFi")
        dlg = DetectorLayoutDialog(layout, groups={})
        assert len(dlg._group_buttons) == _MAX_GROUPS

    def test_eight_name_edits_exist(self, qapp):
        layout = get_instrument_layout("HiFi")
        dlg = DetectorLayoutDialog(layout, groups={})
        assert len(dlg._group_name_edits) == _MAX_GROUPS

    @pytest.mark.styled
    @pytest.mark.parametrize("family", [None, "DejaVu Sans", "IBM Plex Mono"])
    @pytest.mark.parametrize("body_size", [None, 16])
    def test_group_controls_fit_the_styled_text(self, qapp, family, body_size):
        from PySide6.QtGui import QFont
        from PySide6.QtWidgets import QStyle, QStyleOptionButton, QStyleOptionFrame

        font = qapp.font()
        if family is not None:
            font.setFamily(family)
        if body_size is not None:
            font.setPointSize(body_size)
            font.setStretch(QFont.Stretch.Expanded)
        qapp.setFont(font)

        layout = get_instrument_layout("HiFi")
        dialog = DetectorLayoutDialog(layout, groups={}, group_names={1: "Backward"})
        dialog.show()
        qapp.processEvents()
        button = dialog._group_buttons[1]
        edit = dialog._group_name_edits[1]

        for active_group in (1, 2):
            dialog._group_buttons[active_group].click()
            qapp.processEvents()
            button_option = QStyleOptionButton()
            button.initStyleOption(button_option)
            edit_option = QStyleOptionFrame()
            edit.initStyleOption(edit_option)
            assert button.height() >= edit.sizeHint().height()
            for widget, option, element in (
                (button, button_option, QStyle.SubElement.SE_PushButtonContents),
                (edit, edit_option, QStyle.SubElement.SE_LineEditContents),
            ):
                room = widget.style().subElementRect(element, option, widget)
                assert room.width() >= widget.fontMetrics().horizontalAdvance(widget.text())
                assert room.height() >= widget.fontMetrics().height()

    def test_instrument_combo_has_all_names(self, qapp):
        layout = get_instrument_layout("HiFi")
        dlg = DetectorLayoutDialog(layout, groups={})
        combo_texts = [
            dlg._instrument_combo.itemText(i) for i in range(dlg._instrument_combo.count())
        ]
        # The dropdown shows display names, with the GPS variants collapsed to a
        # single "GPS" entry.
        for display, _key in instrument_choices_for(None):
            assert display in combo_texts
        assert combo_texts.count("GPS") == 1

    def test_instrument_combo_offers_generic_for_the_run(self, qapp):
        dlg = DetectorLayoutDialog(get_instrument_layout("HiFi"), groups={}, n_histograms=16)
        index = dlg._instrument_combo.findData("Generic")
        assert dlg._instrument_combo.itemText(index) == "Generic (16 detectors)"

        dlg._instrument_combo.setCurrentIndex(index)

        assert dlg._instrument.n_detectors == 16
        assert dlg._preset_combo.count() == 0
        assert dlg._preset_combo.isEnabled() is False
        assert dlg._apply_preset_btn.isEnabled() is False
        assert dlg.get_result()["instrument"] == "Generic"

    def test_ok_needs_two_groups_with_detectors(self, qapp, monkeypatch):
        """Switching instrument clears the groups; OK must not hand back none."""
        warnings: list[str] = []
        monkeypatch.setattr(
            "asymmetry.gui.windows.detector_layout_dialog.QMessageBox.warning",
            lambda _parent, _title, text: warnings.append(text),
        )
        dlg = DetectorLayoutDialog(get_instrument_layout("HiFi"), groups={}, n_histograms=16)
        dlg._instrument_combo.setCurrentIndex(dlg._instrument_combo.findData("Generic"))
        dlg._groups[1] = {1, 2}

        dlg._on_ok()

        assert dlg.result() != DetectorLayoutDialog.DialogCode.Accepted
        assert warnings == [
            "Assign detectors to at least two groups: the asymmetry needs a "
            "forward and a backward group."
        ]

        dlg._groups[2] = {3}
        dlg._on_ok()
        assert dlg.result() == DetectorLayoutDialog.DialogCode.Accepted

    def test_generic_layout_opens_on_its_own_entry(self, qapp):
        dlg = DetectorLayoutDialog(generic_layout(12), groups={1: [1, 2]})
        assert dlg._instrument_combo.currentText() == "Generic (12 detectors)"
        assert dlg._apply_preset_btn.isEnabled() is False

    def test_preset_combo_populated_for_hifi(self, qapp):
        layout = get_instrument_layout("HiFi")
        dlg = DetectorLayoutDialog(layout, groups={})
        preset_texts = [dlg._preset_combo.itemText(i) for i in range(dlg._preset_combo.count())]
        assert "Longitudinal" in preset_texts

    def test_instrument_combo_shows_current_instrument(self, qapp):
        for name in INSTRUMENT_NAMES:
            layout = get_instrument_layout(name)
            groups = {}
            dlg = DetectorLayoutDialog(layout, groups=groups)
            # Combo shows the display name; itemData carries the registry key.
            assert dlg._instrument_combo.currentText() == instrument_display_name(name)
            assert dlg._instrument_combo.currentData() == name

    def test_gps_root_variant_shown_as_gps(self, qapp):
        # An 11-detector GPS ROOT run shows a single "GPS" entry mapping to the
        # GPS-RD layout.
        layout = get_instrument_layout("GPS-RD")
        dlg = DetectorLayoutDialog(layout, groups={})
        combo_texts = [
            dlg._instrument_combo.itemText(i) for i in range(dlg._instrument_combo.count())
        ]
        assert combo_texts.count("GPS") == 1
        assert dlg._instrument_combo.currentText() == "GPS"
        assert dlg._instrument_combo.currentData() == "GPS-RD"
        assert dlg.get_result()["instrument"] == "GPS-RD"


# ---------------------------------------------------------------------------
# Transverse-field grouping nudge (B8a)
# ---------------------------------------------------------------------------


class TestTransverseFieldNudge:
    """A TF run on a longitudinal preset should nudge toward the spin-rotated one."""

    _RECOMMENDED = "Spin-rotated (B+U/F+D)"

    def test_tf_on_longitudinal_shows_hint_and_preselects(self, qapp):
        layout = get_instrument_layout("GPS")
        dlg = DetectorLayoutDialog(
            layout,
            groups={1: [1], 2: [2]},
            initial_preset_name="Longitudinal",
            field_direction="Transverse",
        )
        assert dlg._tf_hint_label.isVisibleTo(dlg)
        assert dlg._tf_hint_label.text() == (
            f"Field geometry: Transverse · If transverse, consider {self._RECOMMENDED}. "
            "Click Apply Grouping."
        )
        # Recommended preset pre-selected so applying it is one click.
        assert dlg._preset_combo.currentText() == self._RECOMMENDED

    def test_tf_file_state_metadata_is_attributed_in_dialog_hint(self, qapp):
        layout = get_instrument_layout("HiFi")
        dlg = DetectorLayoutDialog(
            layout,
            groups={1: list(range(1, 33)), 2: list(range(33, 65))},
            initial_preset_name="Longitudinal",
            field_direction="Transverse",
            field_metadata={"field_state": "TF", "field_direction": "Transverse"},
            source_file="HIFI00091491.nxs",
        )
        assert dlg._tf_hint_label.isVisibleTo(dlg)
        assert dlg._tf_hint_label.text() == (
            "File tag: TF · If transverse, consider Transverse (Vector). Click Apply Grouping."
        )

    @pytest.mark.parametrize(
        "extra_meta",
        [
            {"synthetic": True},
            {"combined_from": [91491, 91492]},
        ],
    )
    def test_derived_run_uses_field_geometry_in_dialog_hint(self, qapp, extra_meta):
        layout = get_instrument_layout("HiFi")
        dlg = DetectorLayoutDialog(
            layout,
            groups={1: list(range(1, 33)), 2: list(range(33, 65))},
            initial_preset_name="Longitudinal",
            field_direction="Transverse",
            field_metadata={"field_state": "TF", "field_direction": "Transverse", **extra_meta},
            source_file="",
        )
        assert dlg._tf_hint_label.isVisibleTo(dlg)
        assert dlg._tf_hint_label.text() == (
            "Field geometry: TF · If transverse, consider Transverse (Vector). "
            "Click Apply Grouping."
        )

    def test_dialog_hint_renders_field_tag_as_plain_text(self, qapp):
        from PySide6.QtCore import Qt

        layout = get_instrument_layout("HiFi")
        dlg = DetectorLayoutDialog(
            layout,
            groups={1: list(range(1, 33)), 2: list(range(33, 65))},
            initial_preset_name="Longitudinal",
            field_direction="Transverse",
            field_metadata={"field_state": "<b>TF</b>", "field_direction": "Transverse"},
            source_file="HIFI00091491.nxs",
        )
        assert dlg._tf_hint_label.textFormat() == Qt.TextFormat.PlainText
        assert dlg._tf_hint_label.text() == (
            "File tag: <b>TF</b> · If transverse, consider Transverse (Vector). "
            "Click Apply Grouping."
        )

    def test_no_field_direction_does_not_nudge(self, qapp):
        layout = get_instrument_layout("GPS")
        dlg = DetectorLayoutDialog(
            layout, groups={1: [1], 2: [2]}, initial_preset_name="Longitudinal"
        )
        assert not dlg._tf_hint_label.isVisibleTo(dlg)

    def test_longitudinal_run_does_not_nudge(self, qapp):
        layout = get_instrument_layout("GPS")
        dlg = DetectorLayoutDialog(
            layout,
            groups={1: [1], 2: [2]},
            initial_preset_name="Longitudinal",
            field_direction="Longitudinal",
        )
        assert not dlg._tf_hint_label.isVisibleTo(dlg)

    def test_hint_clears_after_applying_recommended_preset(self, qapp):
        layout = get_instrument_layout("GPS")
        dlg = DetectorLayoutDialog(
            layout,
            groups={1: [1], 2: [2]},
            initial_preset_name="Longitudinal",
            field_direction="Transverse",
        )
        assert dlg._tf_hint_label.isVisibleTo(dlg)
        # The recommended preset is pre-selected; applying it dismisses the nudge.
        dlg._on_apply_preset()
        assert dlg._applied_preset_name == self._RECOMMENDED
        assert not dlg._tf_hint_label.isVisibleTo(dlg)


# ---------------------------------------------------------------------------
# Group name edits prefilled from constructor
# ---------------------------------------------------------------------------


class TestGroupNamesPrefill:
    def test_name_edits_prefilled(self, qapp):
        layout = get_instrument_layout("HiFi")
        dlg = DetectorLayoutDialog(
            layout,
            groups=_default_groups(),
            group_names={1: "Fwd", 2: "Bwd"},
        )
        assert dlg._group_name_edits[1].text() == "Fwd"
        assert dlg._group_name_edits[2].text() == "Bwd"

    def test_unused_group_name_edits_are_empty(self, qapp):
        layout = get_instrument_layout("HiFi")
        dlg = DetectorLayoutDialog(
            layout,
            groups=_default_groups(),
            group_names={1: "Fwd"},
        )
        # Slot 3 through 8 should be empty
        for gid in range(3, _MAX_GROUPS + 1):
            assert dlg._group_name_edits[gid].text() == ""


# ---------------------------------------------------------------------------
# Preset application
# ---------------------------------------------------------------------------


class TestPresetApplication:
    def test_apply_longitudinal_preset_hifi(self, qapp):
        layout = get_instrument_layout("HiFi")
        dlg = DetectorLayoutDialog(layout, groups={})
        # Select Longitudinal and apply
        dlg._preset_combo.setCurrentText("Longitudinal")
        dlg._on_apply_preset()
        result = dlg.get_result()
        assert set(result["groups"][1]) == set(range(1, 33))
        assert set(result["groups"][2]) == set(range(33, 65))

    def test_apply_longitudinal_sets_group_names(self, qapp):
        layout = get_instrument_layout("HiFi")
        dlg = DetectorLayoutDialog(layout, groups={})
        dlg._preset_combo.setCurrentText("Longitudinal")
        dlg._on_apply_preset()
        result = dlg.get_result()
        assert result["group_names"].get(1) == "Forward"
        assert result["group_names"].get(2) == "Backward"

    def test_apply_longitudinal_sets_forward_backward(self, qapp):
        layout = get_instrument_layout("HiFi")
        dlg = DetectorLayoutDialog(layout, groups={})
        dlg._preset_combo.setCurrentText("Longitudinal")
        dlg._on_apply_preset()
        result = dlg.get_result()
        assert result["forward_group"] == 1
        assert result["backward_group"] == 2

    def test_apply_emu_vector_polarization(self, qapp):
        layout = get_instrument_layout("EMU")
        dlg = DetectorLayoutDialog(layout, groups={})
        dlg._preset_combo.setCurrentText("Vector Polarization")
        dlg._on_apply_preset()
        result = dlg.get_result()
        # Six groups
        assert len(result["groups"]) == 6
        names = set(result["group_names"].values())
        assert "Pz Forward" in names
        assert "Pz Backward" in names
        assert "Py Top" in names
        assert "Py Bottom" in names
        assert "Px Left" in names
        assert "Px Right" in names

    def test_apply_emu_vector_polarization_emits_projections(self, qapp):
        layout = get_instrument_layout("EMU")
        dlg = DetectorLayoutDialog(layout, groups={})
        dlg._preset_combo.setCurrentText("Vector Polarization")
        dlg._on_apply_preset()
        result = dlg.get_result()
        projections = result["projections"]
        assert [p["label"] for p in projections] == ["P_x", "P_y", "P_z"]
        by_label = {p["label"]: p for p in projections}
        assert (by_label["P_z"]["forward_group"], by_label["P_z"]["backward_group"]) == (1, 2)
        assert all(p["tint"] for p in projections)

    def test_longitudinal_preset_emits_no_projections(self, qapp):
        layout = get_instrument_layout("EMU")
        dlg = DetectorLayoutDialog(layout, groups={})
        dlg._preset_combo.setCurrentText("Longitudinal")
        dlg._on_apply_preset()
        assert dlg.get_result()["projections"] == []

    def test_seeded_projections_survive_open_without_reapply(self, qapp):
        layout = get_instrument_layout("EMU")
        seeded = [{"label": "P_x", "forward_group": 5, "backward_group": 6}]
        dlg = DetectorLayoutDialog(layout, groups={}, projections=seeded)
        assert dlg.get_result()["projections"] == seeded

    def test_apply_flame_transverse(self, qapp):
        layout = get_instrument_layout("FLAME")
        dlg = DetectorLayoutDialog(layout, groups={})
        dlg._preset_combo.setCurrentText("Transverse")
        dlg._on_apply_preset()
        result = dlg.get_result()
        assert set(result["groups"][1]) == {3, 5, 6}
        assert set(result["groups"][2]) == {4, 7, 8}
        assert result["group_names"][1] == "Right"
        assert result["group_names"][2] == "Left"

    def test_apply_preset_populates_name_edits(self, qapp):
        layout = get_instrument_layout("HiFi")
        dlg = DetectorLayoutDialog(layout, groups={})
        dlg._preset_combo.setCurrentText("Longitudinal")
        dlg._on_apply_preset()
        assert dlg._group_name_edits[1].text() == "Forward"
        assert dlg._group_name_edits[2].text() == "Backward"

    def test_apply_preset_clears_unused_slot_names(self, qapp):
        layout = get_instrument_layout("HiFi")
        # Start with group 3 named something
        dlg = DetectorLayoutDialog(layout, groups={}, group_names={3: "Old name"})
        dlg._preset_combo.setCurrentText("Longitudinal")
        dlg._on_apply_preset()
        # After applying Longitudinal (only 2 groups), slot 3 should be cleared
        assert dlg._group_name_edits[3].text() == ""

    def test_instrument_override_changes_presets(self, qapp):
        layout = get_instrument_layout("HiFi")
        dlg = DetectorLayoutDialog(layout, groups={})
        # Switch instrument to EMU
        dlg._instrument_combo.setCurrentText("EMU")
        preset_texts = [dlg._preset_combo.itemText(i) for i in range(dlg._preset_combo.count())]
        assert "Vector Polarization" in preset_texts
        assert "Longitudinal" in preset_texts

    def test_preset_status_shows_applied_preset(self, qapp):
        layout = get_instrument_layout("HiFi")
        dlg = DetectorLayoutDialog(layout, groups={})
        dlg._preset_combo.setCurrentText("Longitudinal")
        dlg._on_apply_preset()
        assert dlg._preset_status_label.text() == "(Current: Longitudinal)"

    def test_preset_status_resets_to_custom_after_edit(self, qapp):
        layout = get_instrument_layout("HiFi")
        dlg = DetectorLayoutDialog(layout, groups={})
        dlg._preset_combo.setCurrentText("Longitudinal")
        dlg._on_apply_preset()

        dlg._active_group = 1
        dlg._on_detector_toggled(1, False)
        assert dlg._preset_status_label.text() == "(Current: Custom)"

    def test_initial_preset_name_restores_status(self, qapp):
        layout = get_instrument_layout("HiFi")
        groups = {1: list(range(1, 33)), 2: list(range(33, 65))}
        dlg = DetectorLayoutDialog(
            layout,
            groups=groups,
            group_names={1: "Forward", 2: "Backward"},
            initial_preset_name="Longitudinal",
            forward_group=1,
            backward_group=2,
        )
        assert dlg._preset_status_label.text() == "(Current: Longitudinal)"


# ---------------------------------------------------------------------------
# get_result contract
# ---------------------------------------------------------------------------


class TestGetResult:
    def test_result_keys_present(self, qapp):
        layout = get_instrument_layout("HiFi")
        dlg = DetectorLayoutDialog(layout, groups=_default_groups())
        result = dlg.get_result()
        assert "groups" in result
        assert "group_names" in result
        assert "forward_group" in result
        assert "backward_group" in result
        assert "instrument" in result
        assert "grouping_preset" in result

    def test_result_instrument_name(self, qapp):
        layout = get_instrument_layout("HiFi")
        dlg = DetectorLayoutDialog(layout, groups={})
        assert dlg.get_result()["instrument"] == "HiFi"

    def test_result_only_non_empty_groups(self, qapp):
        layout = get_instrument_layout("HiFi")
        dlg = DetectorLayoutDialog(layout, groups={1: [1, 2], 2: []})
        result = dlg.get_result()
        assert 2 not in result["groups"]
        assert 1 in result["groups"]

    def test_result_groups_sorted_detector_ids(self, qapp):
        layout = get_instrument_layout("HiFi")
        dlg = DetectorLayoutDialog(layout, groups={1: [3, 1, 2]})
        result = dlg.get_result()
        assert result["groups"][1] == [1, 2, 3]

    def test_result_group_names_from_edits(self, qapp):
        layout = get_instrument_layout("HiFi")
        dlg = DetectorLayoutDialog(layout, groups={1: [1, 2]})
        dlg._group_name_edits[1].setText("My Group")
        result = dlg.get_result()
        assert result["group_names"].get(1) == "My Group"

    def test_result_group_names_empty_edit_excluded(self, qapp):
        layout = get_instrument_layout("HiFi")
        dlg = DetectorLayoutDialog(layout, groups={1: [1, 2]})
        dlg._group_name_edits[1].setText("")
        result = dlg.get_result()
        assert 1 not in result["group_names"]

    def test_forward_backward_preserved_from_constructor(self, qapp):
        layout = get_instrument_layout("HiFi")
        dlg = DetectorLayoutDialog(
            layout,
            groups=_default_groups(),
            forward_group=2,
            backward_group=1,
        )
        result = dlg.get_result()
        assert result["forward_group"] == 2
        assert result["backward_group"] == 1


# ---------------------------------------------------------------------------
# Detector toggle
# ---------------------------------------------------------------------------


class TestDetectorToggle:
    def test_on_detector_toggled_adds_to_active_group(self, qapp):
        layout = get_instrument_layout("HiFi")
        dlg = DetectorLayoutDialog(layout, groups={})
        dlg._active_group = 1
        dlg._on_detector_toggled(5, True)
        assert 5 in dlg._groups.get(1, set())

    def test_on_detector_toggled_removes_from_active_group(self, qapp):
        layout = get_instrument_layout("HiFi")
        dlg = DetectorLayoutDialog(layout, groups={1: [5]})
        dlg._active_group = 1
        dlg._on_detector_toggled(5, False)
        assert 5 not in dlg._groups.get(1, set())

    def test_toggle_in_keeps_detector_in_other_groups(self, qapp):
        """Adding a detector to group 2 does not remove it from group 1."""
        layout = get_instrument_layout("HiFi")
        dlg = DetectorLayoutDialog(layout, groups={1: [5], 2: []})
        dlg._active_group = 2
        dlg._on_detector_toggled(5, True)
        assert 5 in dlg._groups.get(1, set())
        assert 5 in dlg._groups.get(2, set())


# ---------------------------------------------------------------------------
# Group button member-count labels (problem 5a)
# ---------------------------------------------------------------------------


class TestGroupButtonCounts:
    def test_button_label_shows_member_count(self, qapp):
        layout = get_instrument_layout("HiFi")
        dlg = DetectorLayoutDialog(layout, groups=_default_groups())
        assert dlg._group_buttons[1].text() == "Group 1 (32)"
        assert dlg._group_buttons[2].text() == "Group 2 (32)"

    def test_button_label_uses_group_name_when_set(self, qapp):
        layout = get_instrument_layout("HiFi")
        dlg = DetectorLayoutDialog(
            layout, groups=_default_groups(), group_names={1: "Forward", 2: "Backward"}
        )
        assert dlg._group_buttons[1].text() == "Forward (32)"
        assert dlg._group_buttons[2].text() == "Backward (32)"

    def test_empty_group_button_has_no_count_suffix(self, qapp):
        layout = get_instrument_layout("HiFi")
        dlg = DetectorLayoutDialog(layout, groups={})
        assert dlg._group_buttons[3].text() == "Group 3"

    def test_button_label_updates_after_detector_toggle(self, qapp):
        layout = get_instrument_layout("HiFi")
        dlg = DetectorLayoutDialog(layout, groups={})
        dlg._active_group = 1
        dlg._on_detector_toggled(5, True)
        assert dlg._group_buttons[1].text() == "Group 1 (1)"

    def test_transverse_vector_preset_matches_audited_example(self, qapp):
        """HiFi's Transverse (Vector) preset gives each split group 18 members
        (verbatim example from the audit: "Top-Bottom Top (18)")."""
        layout = get_instrument_layout("HiFi")
        dlg = DetectorLayoutDialog(layout, groups={})
        dlg._preset_combo.setCurrentText("Transverse (Vector)")
        dlg._on_apply_preset()
        assert dlg._group_buttons[3].text() == "Top-Bottom Top (18)"

    def test_button_label_updates_after_apply_preset(self, qapp):
        layout = get_instrument_layout("HiFi")
        dlg = DetectorLayoutDialog(layout, groups={})
        dlg._preset_combo.setCurrentText("Longitudinal")
        dlg._on_apply_preset()
        assert dlg._group_buttons[1].text() == "Forward (32)"
        assert dlg._group_buttons[2].text() == "Backward (32)"

    def test_button_label_updates_after_clear_all(self, qapp):
        layout = get_instrument_layout("HiFi")
        dlg = DetectorLayoutDialog(layout, groups=_default_groups())
        for members in dlg._groups.values():
            members.clear()
        dlg._sync_schematic()
        dlg._on_group_definition_changed()
        assert dlg._group_buttons[1].text() == "Group 1"


# ---------------------------------------------------------------------------
# Group-row hover highlight (problem 5b)
# ---------------------------------------------------------------------------


class TestGroupRowHoverHighlight:
    def test_hover_enter_highlights_schematic_group(self, qapp):
        from PySide6.QtCore import QEvent

        layout = get_instrument_layout("HiFi")
        dlg = DetectorLayoutDialog(layout, groups=_default_groups())
        row = dlg._group_rows[1]
        dlg.eventFilter(row, QEvent(QEvent.Type.Enter))
        assert dlg._schematic._highlighted_groups == {1}

    def test_hover_leave_clears_highlight(self, qapp):
        from PySide6.QtCore import QEvent

        layout = get_instrument_layout("HiFi")
        dlg = DetectorLayoutDialog(layout, groups=_default_groups())
        row = dlg._group_rows[1]
        dlg.eventFilter(row, QEvent(QEvent.Type.Enter))
        dlg.eventFilter(row, QEvent(QEvent.Type.Leave))
        assert dlg._schematic._highlighted_groups == set()

    def test_all_eight_group_rows_exist(self, qapp):
        layout = get_instrument_layout("HiFi")
        dlg = DetectorLayoutDialog(layout, groups={})
        assert len(dlg._group_rows) == _MAX_GROUPS


# ---------------------------------------------------------------------------
# "Clear excluded" button (problem 5c)
# ---------------------------------------------------------------------------


class TestClearExcluded:
    def test_clear_excluded_button_exists(self, qapp):
        layout = get_instrument_layout("HiFi")
        dlg = DetectorLayoutDialog(layout, groups={})
        assert dlg._clear_excluded_btn is not None

    def test_clear_excluded_empties_exclusion_set(self, qapp):
        layout = get_instrument_layout("HiFi")
        dlg = DetectorLayoutDialog(layout, groups={}, excluded_detectors=[1, 2, 3])
        assert dlg._schematic.get_excluded_detectors() == {1, 2, 3}
        dlg._on_clear_excluded()
        assert dlg._schematic.get_excluded_detectors() == set()

    def test_clear_excluded_button_click_clears_via_ui(self, qapp):
        layout = get_instrument_layout("HiFi")
        dlg = DetectorLayoutDialog(layout, groups={}, excluded_detectors=[7])
        dlg._clear_excluded_btn.click()
        assert dlg._schematic.get_excluded_detectors() == set()


# ---------------------------------------------------------------------------
# Group button sizing: no clipping of the member-count label (bug fix)
# ---------------------------------------------------------------------------


class TestGroupButtonSizing:
    """The member-count suffix (e.g. "Backward (1)") must never be clipped.

    Previously every group button was pinned to a uniform ``setFixedWidth``
    that was narrower than the text it had to display once a name and member
    count were applied, clipping the centred label at both ends. Buttons now
    get a per-button ``setMinimumWidth`` derived from their own text.
    """

    @pytest.mark.styled
    def test_flame_longitudinal_buttons_fit_their_text(self, qapp):
        from PySide6.QtGui import QFontMetrics

        layout = get_instrument_layout("FLAME")
        preset = layout.presets["Longitudinal"]
        groups = {gid: list(gdef.detector_ids) for gid, gdef in preset.groups.items()}
        names = {gid: gdef.name for gid, gdef in preset.groups.items()}
        dlg = DetectorLayoutDialog(
            layout,
            groups=groups,
            group_names=names,
            initial_preset_name="Longitudinal",
            forward_group=preset.forward_group,
            backward_group=preset.backward_group,
        )

        for gid, btn in dlg._group_buttons.items():
            fm = QFontMetrics(btn.font())
            text_advance = fm.horizontalAdvance(btn.text())
            # Some headroom for the style's own button padding/frame, mirroring
            # the fallback floor used by _button_text_min_width.
            assert btn.minimumWidth() >= text_advance, (
                f"gid={gid} text={btn.text()!r} minimumWidth={btn.minimumWidth()} "
                f"< text_advance={text_advance} (would clip)"
            )

    def test_flame_longitudinal_buttons_carry_full_tooltip(self, qapp):
        layout = get_instrument_layout("FLAME")
        preset = layout.presets["Longitudinal"]
        groups = {gid: list(gdef.detector_ids) for gid, gdef in preset.groups.items()}
        names = {gid: gdef.name for gid, gdef in preset.groups.items()}
        dlg = DetectorLayoutDialog(
            layout,
            groups=groups,
            group_names=names,
            initial_preset_name="Longitudinal",
            forward_group=preset.forward_group,
            backward_group=preset.backward_group,
        )

        # FLAME's Longitudinal preset names group 1 "Forward" and group 2
        # "Backward" (independent of which group id is wired up as the
        # forward/backward *role* for asymmetry — that mapping is swapped
        # for this instrument and is not part of this bug fix).
        assert dlg._group_buttons[1].toolTip() == "Forward (1)"
        assert dlg._group_buttons[2].toolTip() == "Backward (1)"
        for gid, btn in dlg._group_buttons.items():
            assert btn.toolTip() == btn.text()

    @pytest.mark.styled
    def test_button_grows_to_fit_after_typing_a_long_name(self, qapp):
        layout = get_instrument_layout("FLAME")
        dlg = DetectorLayoutDialog(layout, groups={1: [1]})
        from PySide6.QtGui import QFontMetrics

        # Long enough to need more than the scaled floor, short enough to
        # stay under the pathological-name elide ceiling (see the dedicated
        # elision test below for that boundary).
        dlg._group_name_edits[1].setText("Custom Name")
        btn = dlg._group_buttons[1]
        fm = QFontMetrics(btn.font())
        assert btn.minimumWidth() >= fm.horizontalAdvance(btn.text())
        assert btn.toolTip() == btn.text()
        assert btn.text() == "Custom Name (1)"

    def test_pathologically_long_name_is_elided_but_tooltip_keeps_full_text(self, qapp):
        layout = get_instrument_layout("FLAME")
        dlg = DetectorLayoutDialog(layout, groups={1: [1]})
        long_name = "An Extremely Long Group Name That Should Never Fit On A Button"
        dlg._group_name_edits[1].setText(long_name)
        btn = dlg._group_buttons[1]
        full_text = f"{long_name} (1)"
        assert btn.toolTip() == full_text
        assert btn.text() != full_text
        assert btn.text().endswith("…")

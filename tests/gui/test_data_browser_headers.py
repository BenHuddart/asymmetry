"""Group and phase header rows, and the room they leave the columns."""

from __future__ import annotations

import numpy as np
import pytest
from PySide6.QtCore import QPoint, QRect, Qt
from PySide6.QtGui import QFont, QFontMetrics
from PySide6.QtTest import QTest

from asymmetry.core.data.dataset import MuonDataset
from asymmetry.core.representation.group import PhaseSpec
from asymmetry.core.representation.project_model import ProjectModel
from asymmetry.gui.panels.data_browser import DataBrowserPanel
from asymmetry.gui.styles import metrics
from asymmetry.gui.styles.fonts import mono_font
from asymmetry.gui.utils.phase_colors import format_group_range
from asymmetry.gui.widgets.group_header import GROUP_HEADER_ROLE, GroupHeader, header_layout

pytestmark = [pytest.mark.gui, pytest.mark.usefixtures("qapp"), pytest.mark.styled]

_NAN = float("nan")
_LONG_NAME = "Long field calibration group"


def _panel(name: str = _LONG_NAME, *, width: int = 380, phases: bool = False):
    """Four runs of a 2–5 K scan at 100 G, in one group."""
    panel = DataBrowserPanel()
    model = ProjectModel()
    panel.set_project_model(model)
    with panel.batch_updates():
        for run_number in range(123451, 123455):
            panel.add_dataset(
                MuonDataset(
                    time=np.arange(4.0),
                    asymmetry=np.zeros(4),
                    error=np.ones(4),
                    metadata={
                        "run_number": run_number,
                        "title": f"Synthetic sample temperature scan {run_number - 123449} K",
                        "temperature": float(run_number - 123449),
                        "field": 100.0,
                    },
                )
            )
    group_id = panel.create_data_group([123451, 123452, 123453, 123454], name=name)
    if phases:
        model.create_phase_groups(
            group_id,
            [
                PhaseSpec(
                    ordinal=1,
                    name="Phase I",
                    member_run_numbers=(123451, 123452),
                    phase_range=(2.0, 3.0),
                    phase_boundaries={"lower": None, "upper": None},
                    phase_color=None,
                )
            ],
        )
        panel.sync_groups_from_project_model()
    panel.resize(width, 300)
    panel.show()
    _settle()
    return panel, group_id


def _settle() -> None:
    QTest.qWait(30)


def _header(panel: DataBrowserPanel, row: int = 0) -> GroupHeader:
    return panel._table.item(row, 0).data(GROUP_HEADER_ROLE)


def _strip(panel: DataBrowserPanel, row: int = 0):
    """What is on screen along a row, the pinned Run column included."""
    table = panel._table
    rect = table.full_width_rect(row)
    return table.viewport().grab(rect).toImage(), table.pinned_viewport().grab(
        QRect(0, rect.top(), table.pinned_width(), rect.height())
    ).toImage()


def test_a_group_name_takes_no_room_from_the_run_column() -> None:
    short, _ = _panel("A")
    long, _ = _panel(_LONG_NAME)
    assert long._table.columnWidth(0) == short._table.columnWidth(0)
    bar = long._table.horizontalScrollBar()
    assert bar.maximum() == 0, "four columns fit without scrolling"


def test_the_run_column_makes_room_for_runs_that_expanding_a_group_shows() -> None:
    panel, group_id = _panel()
    expanded = panel._table.columnWidth(0)
    panel._toggle_group_collapsed(group_id)
    panel._resize_columns_to_content()
    assert panel._table.columnWidth(0) < expanded
    panel._toggle_group_collapsed(group_id)
    assert panel._table.columnWidth(0) == expanded


def test_scrolling_sideways_leaves_a_header_as_it_was() -> None:
    panel, _ = _panel(phases=True)
    for name in ("Current", "Angle", "Batch"):
        panel.add_custom_column(name)
    _settle()
    bar = panel._table.horizontalScrollBar()
    bar.setValue(0)
    _settle()
    before = [_strip(panel, row) for row in (0, 1)]
    layout = panel._header_layout(0)
    assert layout.info.right() < panel._table.viewport().width()

    bar.setValue(bar.maximum())
    _settle()
    assert bar.value() > 0
    assert panel._header_layout(0) == layout
    assert [_strip(panel, row) for row in (0, 1)] == before


@pytest.mark.parametrize("scrolled", [False, True])
def test_the_arrow_and_the_info_mark_answer_where_they_are_drawn(scrolled) -> None:
    panel, group_id = _panel(phases=True)
    for name in ("Current", "Angle", "Batch"):
        panel.add_custom_column(name)
    _settle()
    bar = panel._table.horizontalScrollBar()
    bar.setValue(bar.maximum() if scrolled else 0)
    panel.select_runs([123453])
    selected = panel._selected_keys()

    def click(viewport, point: QPoint) -> None:
        QTest.mouseClick(viewport, Qt.MouseButton.LeftButton, pos=point)

    click(panel._table.viewport(), panel._header_layout(1).info.center())
    assert panel._phase_popover.isVisible()
    panel._phase_popover.hide()
    assert panel._selected_keys() == selected

    click(panel._table.pinned_viewport(), panel._header_layout(1).chevron.center())
    assert panel._is_collapsed(panel._phases_for(group_id)[0].group_id)
    assert panel._selected_keys() == selected


def test_double_clicking_a_name_past_the_run_column_collapses_the_group() -> None:
    panel, group_id = _panel()
    label = panel._header_layout(0).label
    past_run = QPoint(panel._table.pinned_width() + 10, label.center().y())
    assert label.contains(past_run)
    QTest.mouseDClick(panel._table.viewport(), Qt.MouseButton.LeftButton, pos=past_run)
    assert panel._is_collapsed(group_id)


def test_a_header_follows_an_edited_field() -> None:
    panel, _ = _panel()
    assert _header(panel).span == "2 – 5 K"
    panel._table.item(1, 3).setText("250")
    assert _header(panel).span == "2 – 5 K, 100 – 250 G"
    assert "100 – 250 G" in panel._table.item(0, 2).toolTip()


def test_a_header_follows_the_temperature_source(monkeypatch) -> None:
    panel, _ = _panel()
    monkeypatch.setattr(
        panel, "_temperature_from_log_for_display", lambda ds: 2.0 * ds.metadata["temperature"]
    )
    panel.set_use_temperature_from_log(True)
    assert _header(panel).span == "4 – 10 K"


@pytest.mark.parametrize(
    ("temperatures", "fields", "order_key", "expected"),
    [
        ([2.0, 50.0], [0.0, 0.0], "run", "2 – 50 K"),
        ([5.0, 5.0], [0.0, 200.0], "run", "0 – 200 G"),
        ([0.02, 0.05], [0.0, 0.0], "run", "0.02 – 0.05 K"),
        ([2.0, 50.0], [0.0, 200.0], "run", "2 – 50 K, 0 – 200 G"),
        ([2.0, 50.0], [0.0, 200.0], "field", "0 – 200 G"),
        ([2.0, 50.0], [7.0, 7.0], "field", "2 – 50 K"),
        ([5.0, 5.001], [7.0, 7.0], "temperature", ""),
        ([_NAN, 2.0, 50.0], [_NAN, _NAN, _NAN], "run", "2 – 50 K"),
        ([_NAN, 2.0], [], "run", ""),
    ],
)
def test_a_group_names_the_range_of_what_varies(temperatures, fields, order_key, expected) -> None:
    assert format_group_range(temperatures, fields, order_key) == expected


def test_a_narrow_row_gives_up_the_range_before_the_name() -> None:
    header = GroupHeader(label="▾ Cold runs", count="12 runs", span="2 – 50 K", has_info=True)
    font = mono_font()
    header_font = QFont(font)
    header_font.setBold(True)
    wide = header_layout(header, QRect(0, 0, 600, 20), font)
    assert wide.label.right() < wide.span.left() <= wide.span.right() < wide.count.left()
    assert wide.count.right() < wide.info.left() and wide.info.right() == 599

    name = QFontMetrics(header_font).horizontalAdvance(header.label)
    needed = name + 600 - wide.count.left() + 20
    narrow = header_layout(header, QRect(0, 0, needed, 20), font)
    assert narrow.span.isNull()
    assert narrow.label.width() >= name
    tight = header_layout(header, QRect(0, 0, needed - 40, 20), font)
    assert tight.label.width() < name
    assert tight.count.width() == wide.count.width()


def test_a_name_with_room_to_spare_is_drawn_in_full() -> None:
    """Fallback glyphs such as the arrow can paint wider than they measure."""
    panel, _ = _panel("Hot phase")
    font = QFont(panel._table.font())
    font.setBold(True)
    label = _header(panel).label
    layout = panel._header_layout(0)
    assert layout.label.width() > QFontMetrics(font).horizontalAdvance(label)
    assert layout.label.right() < layout.span.left()


def test_wide_values_narrow_the_title_rather_than_push_t_and_b_out_of_view() -> None:
    panel, _ = _panel(width=560)
    table = panel._table
    others = sum(table.columnWidth(column) for column in (0, 2, 3))
    room = metrics.char_width(11, table.font())
    frame = panel.width() - table.viewport().width()
    panel.resize(others + room + frame, 300)
    _settle()
    assert table.horizontalScrollBar().maximum() == 0
    assert table.columnWidth(1) == room


def test_the_columns_still_fit_once_the_vertical_scrollbar_appears() -> None:
    panel, _ = _panel()
    table = panel._table
    before = table.viewport().width()
    panel.resize(panel.width(), 130)
    _settle()
    assert table.viewport().width() < before
    assert table.horizontalScrollBar().maximum() == 0

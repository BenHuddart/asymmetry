"""Project open rejects a measurement file and a malformed project."""

from __future__ import annotations

import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from PySide6.QtGui import QAction
from PySide6.QtWidgets import QFileDialog, QMessageBox

from ..data import make_generic_zf_gkt
from ._base import Scenario, register


class ProjectRejectionScenario(Scenario):
    name = "project_rejection"
    description = "Project open errors with unsaved synthetic Gaussian-field data retained."
    size = (1200, 760)

    def build(self):
        from asymmetry.core.project import CURRENT_SCHEMA_VERSION
        from asymmetry.gui.mainwindow import MainWindow

        window = MainWindow()
        errors = []
        with (
            TemporaryDirectory() as directory,
            patch.object(QMessageBox, "critical", side_effect=lambda *args: errors.append(args)),
        ):
            measurement = Path(directory) / "MUSR00001276.nxs"
            measurement.write_bytes(b"\x89HDF\r\n\x1a\n")
            action = next(
                action
                for action in window.findChildren(QAction)
                if action.text() == "Open Project…"
            )
            with patch.object(
                QFileDialog, "getOpenFileName", return_value=(str(measurement), "All files (*)")
            ):
                action.trigger()
            assert "To load measurement data, use File → Open Data File(s)…" in errors[0][-1]

            dataset = make_generic_zf_gkt()
            window._data_browser.add_dataset(dataset)
            window._on_dataset_selected(dataset.run_number)
            window._mark_dirty()
            path = Path(directory) / "malformed.asymp"
            path.write_text(
                json.dumps(
                    {
                        "schema_version": CURRENT_SCHEMA_VERSION,
                        "datasets": [{"run_number": 12, "source_file": []}],
                    }
                )
            )
            window._open_project_file(str(path))
        assert window._data_browser.get_dataset(dataset.run_number) is dataset
        assert window._dirty
        window._on_show_log()
        assert "source_file: expected str" in errors[1][-1]
        return window


register(ProjectRejectionScenario())

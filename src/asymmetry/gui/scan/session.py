"""The project's integral scans: which one is active, its rendering and its saved state."""

import re
from statistics import fmean

import numpy as np
from PySide6.QtCore import QObject, Qt
from PySide6.QtGui import QGuiApplication
from PySide6.QtWidgets import QMenu

from asymmetry.core.data.reduction_recipe import EffectiveReductionRecipe, field_scan_recipe
from asymmetry.core.fitting.field_scan import ScanBaselineResult
from asymmetry.core.representation import RepresentationType
from asymmetry.core.representation.series import FitSeries
from asymmetry.core.transform import differentiate_scan
from asymmetry.core.transform.corrections import CorrectionOutcomes, correction_warnings
from asymmetry.core.transform.integral import FieldScan, FieldScanPoint
from asymmetry.core.transform.scalar_observation import ScalarObservation
from asymmetry.core.transform.units import ASYMMETRY_PERCENT
from asymmetry.core.utils.coerce import optional_float
from asymmetry.core.workflow.scan_trends import scan_temperatures
from asymmetry.gui.scan.fit_history import present_fit, restore_fits
from asymmetry.gui.scan.observations import observation_status
from asymmetry.gui.scan.overlays import ScanOverlay
from asymmetry.gui.utils.series_colours import series_colours
from asymmetry.gui.widgets.series_dialogs import SCAN, confirm_delete, prompt_rename

#: The scan series' one result parameter, stored in percent.
SCAN_QUANTITY = "Integral asymmetry (%)"

X_LABELS = {"field": "B (G)", "temperature": "T (K)", "run": "Run"}
DERIVATIVE_UNITS = {"field": "%/G", "temperature": "%/K", "run": "%/run"}
ESTIMATOR_LABELS = {
    "integral": "Count integral",
    "differential": "Time-bin mean",
    "legacy_unspecified": "Stored scan (estimator unspecified)",
}


def _abscissa(point: dict, x_key: str) -> float:
    """Both periods of a run sit at the run's own number on a run axis."""
    recorded = point["recorded_run"] if x_key == "run" else None
    return point[x_key] if recorded is None else recorded


class ScanSession(QObject):
    """Present the active scan series; the project model owns every scan and what is saved."""

    def __init__(self, window):
        super().__init__(window)
        self.window = window
        #: True when the scan is an RF (Green − Red) difference scan.
        self.rf_mode = False
        self.clear()

    def clear(self) -> None:
        """Forget the scan on show."""
        #: Per-run points in fractional asymmetry, with their captured coordinates.
        #: Empty means the view shows no scan, so it has no state worth saving.
        self.points: list[dict] = []
        #: Runs excluded by clicking their points: drawn greyed and skipped by fits.
        self.excluded_runs: set[int] = set()
        #: Source snapshot and fitted baseline used for propagated peak errors.
        self.baseline: ScanBaselineResult | None = None
        #: Scans to draw together. The active one is a member, so it stays drawn after switching.
        self.overlaid: set[str] = set()

    @property
    def series_id(self) -> str | None:
        return self.window._project_model.active_scan

    @property
    def series(self) -> FitSeries | None:
        return self.window._project_model.batch(self.series_id)

    def scans(self) -> list[FitSeries]:
        """Every scan the project keeps, in creation order."""
        batches = self.window._project_model.batches.values()
        return [batch for batch in batches if batch.extra.get("kind") == "alc_scan"]

    def next_number(self) -> int:
        """One more than the highest scan number in the project, so it collides with none."""
        taken = (re.fullmatch(r"scan-(\d+)", key) for key in self.window._project_model.batches)
        return max((int(match[1]) for match in taken if match), default=0) + 1

    def estimator(self) -> str:
        series = self.series
        return series.extra["estimator"] if series is not None else "legacy_unspecified"

    # ── points ─────────────────────────────────────────────────────────────

    def points_from_series(self, series: FitSeries) -> list[dict]:
        """Read captured scan points; legacy coordinates use available run metadata."""
        points: list[dict] = []
        for run, summary in series.results_by_run.items():
            pct = summary.get("parameters", {}).get(SCAN_QUANTITY)
            if pct is None:
                continue
            err_pct = summary.get("uncertainties", {}).get(SCAN_QUANTITY, 0.0)
            try:
                value, error = float(pct) / 100.0, float(err_pct) / 100.0
            except (TypeError, ValueError):
                continue
            coordinates = summary.get("coordinates")
            if coordinates is None:
                dataset = self.window._data_browser.get_dataset(int(run))
                coordinates = {} if dataset is None else (dataset.run or dataset).metadata
            recipe = summary.get("effective_recipe")
            points.append(
                {
                    "run": int(run),
                    "recorded_run": coordinates.get("recorded_run"),
                    "correction_outcomes": summary.get("correction_outcomes") or {},
                    "observation": summary.get("observation"),
                    "scan_index": summary.get("scan_index"),
                    "effective_recipe": recipe["input"] if recipe is not None else None,
                    "value": value,
                    "error": error,
                    "field": optional_float(coordinates.get("field")),
                    "temperature": optional_float(coordinates.get("temperature")),
                }
            )
        return points

    def display_scan(self, x_key: str, *, include_excluded: bool = False) -> FieldScan | None:
        """Sort the requested points into a percent scan with their mathematical fit support."""
        selected = [
            p
            for p in self.points
            if (include_excluded or p["run"] not in self.excluded_runs)
            and (x_key == "run" or p[x_key] is not None)
        ]
        selected.sort(key=lambda p: (_abscissa(p, x_key), p["run"]))
        if len(selected) < 2:
            return None
        series = self.series
        positions = {p.get("scan_index"): i for i, p in enumerate(selected)}
        points = [
            FieldScanPoint(
                p["run"],
                _abscissa(p, x_key),
                p["value"] * 100.0,
                p["error"] * 100.0,
                effective_recipe=EffectiveReductionRecipe.from_dict(
                    p["effective_recipe"]
                ).scalar_units(units="percent", factor=100.0)
                if p.get("effective_recipe") is not None
                else None,
            )
            for p in selected
        ]
        scan = FieldScan(
            computation_revision=series.extra.get("computation_revision")
            if series is not None
            else None,
            x=np.array([_abscissa(p, x_key) for p in selected], dtype=float),
            value=np.array([p["value"] * 100.0 for p in selected]),
            error=np.array([p["error"] * 100.0 for p in selected]),
            run_numbers=[p["run"] for p in selected],
            order_key=x_key,
            method=self.estimator(),
            x_label=X_LABELS[x_key],
            units=ASYMMETRY_PERCENT,
            correction_outcomes={
                p["run"]: {
                    label: CorrectionOutcomes.from_dict(record)
                    for label, record in p.get("correction_outcomes", {}).items()
                }
                for p in selected
            },
            observations=tuple(
                ScalarObservation.from_dict(p["observation"])
                if p.get("observation") is not None
                else None
                for p in selected
            ),
            correlated_pairs=tuple(
                (positions[a], positions[b])
                for a, b in series.extra.get("correlated_pairs", ())
                if a in positions and b in positions
            )
            if series is not None
            else (),
        )
        scan.effective_recipe = (
            field_scan_recipe(points, x_key, scan.method)
            .with_facts(
                units="percent",
                correlated_pairs=[list(pair) for pair in scan.correlated_pairs],
                source_assumption=scan.source_assumption,
            )
            .curve_operation(
                "convert_scalar_units", factor=100.0, input_units="fraction", output_units="percent"
            )
        )
        return scan

    def too_few_points_message(self) -> str:
        """Guidance when the fit-facing scan has fewer than two points.

        Click-exclusions can starve an already-built scan, in which case
        "build a scan first" would name the wrong remedy.
        """
        if self.excluded_runs and self.points:
            return (
                "Fewer than two points remain after exclusions — click the "
                "greyed points to restore them, or rebuild the scan."
            )
        return "Build a scan with at least two points first."

    def toggle_point(self, run_number: int) -> None:
        """Exclude or restore one point (a click on the scan plot).

        Membership feeds the fits, so the re-render drops any fitted
        baseline, peak or RF overlay.
        """
        run = int(run_number)
        if not any(p["run"] == run for p in self.points):
            return
        if run in self.excluded_runs:
            self.excluded_runs.discard(run)
            self.window._log_panel.log(f"Integral scan: restored run {run}.")
        else:
            self.excluded_runs.add(run)
            self.window._log_panel.log(
                f"Integral scan: excluded run {run} (click again to restore)."
            )
        # Same scan, one point toggled — keep the user's current zoom.
        self.redraw(reset_view=False)
        self.save_to_series()
        self.window._mark_dirty()

    def invalidate_baseline(self) -> None:
        """Drop the fitted baseline after its regions or model changed."""
        self.baseline = None
        self.window._scan_fits.invalidate("baseline")

    # ── rendering ──────────────────────────────────────────────────────────

    def redraw(self, *, reset_view: bool = True) -> None:
        """Draw the scan on the selected axis, in percent or as its derivative.

        Same-scan click exclusions retain manual zoom when *reset_view* is False.
        """
        view = self.window._alc_scan_view
        self.window._scan_fits.invalidate()
        self.baseline = None
        if not self.points:
            view.clear()
            return

        self._draw_overlays()
        x_key = view.x_key()
        x_label = X_LABELS[x_key]
        # Excluded points are drawn too (greyed, clickable to restore); fits
        # use the included-only scan.
        scan = self.display_scan(x_key, include_excluded=True)
        if scan is None:
            view.show_empty_scan(f"No {x_label} values to plot — try a different x-axis.")
            return

        excluded_mask = np.array(
            [run in self.excluded_runs for run in scan.run_numbers], dtype=bool
        )
        if view.derivative_enabled():
            # Differentiate the included points of this same scan, so the
            # drop/sort rules cannot diverge from the ordinary view.
            base = scan.select(~excluded_mask) if excluded_mask.any() else scan
            deriv = differentiate_scan(base) if base.n_points >= 2 else None
            if deriv is None or deriv.n_points < 1:
                view.show_empty_scan(
                    f"No derivative points on {x_label} (need distinct, increasing x)."
                )
                return
            quantity = f"dA/dx ({DERIVATIVE_UNITS[x_key]})"
            # Derivative points are pair-midpoints with no greyed marker to
            # click back, so click-to-exclude is disarmed in this view.
            view.show_scan(
                deriv.x,
                deriv.value,
                deriv.error,
                deriv.run_numbers,
                x_label=x_label,
                y_label=quantity,
                value_header=quantity,
                toggleable=False,
                reset_view=reset_view,
            )
        else:
            view.show_scan(
                scan.x,
                scan.value,
                scan.error,
                scan.run_numbers,
                x_label=x_label,
                y_label=SCAN_QUANTITY,
                value_header="A (%)",
                excluded_mask=excluded_mask,
                reset_view=reset_view,
            )
        self.update_provenance(shown_runs=scan.run_numbers, x_label=x_label)

    def update_provenance(self, *, shown_runs: list[int], x_label: str) -> None:
        """Show contributing runs, exclusions and retained correction warnings."""
        member_runs = {p["run"] for p in self.points}
        # Count each run in exactly one bucket: a click-excluded run missing
        # the displayed axis has no greyed point to restore, so it reports
        # under "without <axis>" (it feeds neither the plot nor the fits).
        excluded_shown = sorted(self.excluded_runs & set(shown_runs))
        no_axis = len(member_runs) - len(shown_runs)
        parts = [
            f"{len(shown_runs) - len(excluded_shown)} runs in scan",
            ESTIMATOR_LABELS[self.estimator()],
        ]
        tooltip_lines: list[str] = []
        if excluded_shown:
            parts.append(f"{len(excluded_shown)} excluded by click")
            tooltip_lines.append(
                "Excluded (click the greyed point to restore): "
                + ", ".join(str(r) for r in excluded_shown)
            )
        if no_axis:
            parts.append(f"{no_axis} without {x_label}")
        series = self.series
        if dropped := series.extra.get("build_excluded") if series is not None else None:
            parts.append(f"{len(dropped)} dropped at build")
            tooltip_lines.extend(f"Run {run}: {reason}" for run, reason in dropped)
        messages = dict.fromkeys(
            warning
            for point in self.points
            for warning in correction_warnings(
                {"correction_outcomes": point.get("correction_outcomes", {})}
            )
        )
        if messages:
            parts.append("Correction warning")
            tooltip_lines.extend(messages)
        view = self.window._alc_scan_view
        scan = self.display_scan(view.x_key())
        if scan is not None:
            status, details = observation_status(scan)
            parts.extend(status)
            tooltip_lines.extend(details)
        view.set_provenance(" · ".join(parts), "\n".join(tooltip_lines))

    # ── the project's scans ────────────────────────────────────────────────

    def shown_scans(self) -> list[FitSeries]:
        """The scans drawn together, or every scan when only the active one is drawn."""
        return [scan for scan in self.scans() if scan.batch_id in self.overlaid] or self.scans()

    def refresh_chips(self) -> None:
        """Show the project's scans as chips, and the overlaid ones on the plot."""
        self.overlaid &= {scan.batch_id for scan in self.scans()}
        if self.overlaid <= {self.series_id}:
            self.overlaid.clear()
        else:
            self.overlaid.add(self.series_id)
        self.window._integral_scan_panel.show_scans(
            self.scans(), self.series_id, self._overlay_colours()
        )
        self._draw_overlays()

    def press_chip(self, series_id: str) -> None:
        """Activate the clicked scan; Shift overlays or removes it, keeping the active scan."""
        if not QGuiApplication.keyboardModifiers() & Qt.KeyboardModifier.ShiftModifier:
            if series_id == self.series_id:
                self.overlaid.clear()
            self.activate(series_id)
            return
        if series_id != self.series_id:
            self.overlaid ^= {series_id}
        self.refresh_chips()

    def _overlay_colours(self) -> dict[str, str]:
        """One colour per overlaid scan, evenly graded in order of temperature over all scans."""
        if not self.overlaid:
            return {}
        means = []
        for scan in self.scans():
            known = [t for t in scan_temperatures(scan) if t is not None]
            means.append(fmean(known) if known else None)
        # Rank, not value: 10 K and 50 K must stay distinct beside 350 K.
        order = sorted({mean for mean in means if mean is not None})
        ranks = [None if mean is None else order.index(mean) for mean in means]
        colours = zip(self.scans(), series_colours(ranks), strict=True)
        return {s.batch_id: colour for s, colour in colours if s.batch_id in self.overlaid}

    def _draw_overlays(self) -> None:
        """Draw the overlaid scans on the active scan's axis; slopes have no overlays."""
        view, colours = self.window._alc_scan_view, self._overlay_colours()
        if view.derivative_enabled() or not colours:
            view.show_overlays([], None)
            return
        overlays = [
            self._overlay(scan, view.x_key(), colours[scan.batch_id])
            for scan in self.scans()
            if scan.batch_id in colours and scan.batch_id != self.series_id
        ]
        active = (self.series.display_name(self.series_id), colours[self.series_id])
        view.show_overlays(overlays, active)

    def _overlay(self, scan: FitSeries, x_key: str, colour: str) -> ScanOverlay:
        excluded = set(scan.extra.get("excluded_runs", ()))
        points = sorted(
            (p[x_key], p["value"] * 100.0, p["error"] * 100.0)
            for p in self.points_from_series(scan)
            if p["run"] not in excluded and p[x_key] is not None
        )
        x, value, error = np.array(points, dtype=float).reshape(-1, 3).T
        history = scan.extra.get("fit_history") or {"active": {}}
        curve = None
        for kind in ("rf", "peaks", "baseline"):
            if kind in history["active"]:
                record = history["records"][history["active"][kind]]
                if record["support"]["order_key"] == x_key:
                    curve = (np.array(record["support"]["x"]), np.array(record["prediction"]))
                break
        return ScanOverlay(scan.display_name(scan.batch_id), colour, x, value, error, curve)

    def activate(self, series_id: str) -> None:
        """Switch to a retained scan, restoring its build inputs in the Integral scan view."""
        window = self.window
        if series_id == self.series_id:
            self.refresh_chips()  # the click toggled the chip's own checked state
            return
        window._scan_controller.invalidate()
        window._scan_fits.reset()
        self.save_to_series()
        window._project_model.active_scan = series_id
        if window._alc_mode:
            self._restore_build_inputs()
        for _ in self._present_phases():
            pass
        window._mark_dirty()

    def _restore_build_inputs(self) -> None:
        """Select the active scan's runs and window, so Build Scan repeats it."""
        window, series = self.window, self.series
        dropped = {run for run, _reason in series.extra.get("build_excluded", [])}
        runs = {*series.member_run_numbers, *dropped}
        window._data_browser.select_runs(runs)
        selected = len(window._data_browser.get_selected_datasets())
        if selected < len(runs):
            window._log_panel.warning(
                f"{series.display_name(series.batch_id)}: selected {selected} of its {len(runs)} "
                "runs. The others are not loaded, or are hidden by a filter or collapsed group. "
                "Select them before pressing Build Scan."
            )
        bounds = series.extra["time_window_us"]
        if bounds is not None and None not in bounds:
            window._plot_panel.set_fit_range(*bounds)

    def after_removal(self) -> None:
        """Follow the project model after one of its series was deleted."""
        scans = self.scans()
        if self.series_id is None and scans:
            self.activate(scans[-1].batch_id)
        elif self.series_id is None and self.points:
            self.clear()
            self.window._scan_controller.invalidate()
            self.window._scan_fits.reset()
            self.window._alc_scan_view.reset()
        self.refresh_chips()

    def show_chip_menu(self, series_id: str, button, position) -> None:
        """Offer to rename or delete the scan of the right-clicked chip."""
        window = self.window
        name = window._project_model.batch(series_id).display_name(series_id)
        menu = QMenu(window)
        rename = menu.addAction("Rename…")
        delete = menu.addAction("Delete scan…")
        chosen = menu.exec(button.mapToGlobal(position))
        if chosen is rename:
            if (new_name := prompt_rename(window, SCAN, name)) is not None:
                window._on_series_rename_requested(series_id, new_name)
        elif chosen is delete and confirm_delete(window, SCAN, name):
            window._on_series_delete_requested(series_id)

    def peaks_renamed(self) -> None:
        """Carry a new peak name into the fit readout and the saved scan."""
        history = self.window._alc_scan_view.fit_history
        if "peaks" in history.active:
            present_fit(self.window, history.records[history.active["peaks"]])
        self.save_to_series()
        self.window._mark_dirty()

    # ── persistence ────────────────────────────────────────────────────────

    def save_to_series(self) -> None:
        """Write the scan view's analysis state into the scan series' ``extra``."""
        series = self.series
        if series is None or not self.points:
            return
        view = self.window._alc_scan_view
        series.extra = {
            "effective_recipe": None,
            "computation_revision": None,
            "correlated_pairs": [],
            **series.extra,
            **view.analysis_state(),
            "kind": "alc_scan",
            "mode_active": self.window._alc_mode,
            "rf_mode": self.rf_mode,
            "fit_history": view.fit_history.to_dict(),
            "excluded_runs": sorted(self.excluded_runs),
        }

    def load_series(self, series: FitSeries) -> None:
        """Make *series* the scan, keeping the exclusions that are still its members."""
        self.window._project_model.active_scan = series.batch_id
        if self.overlaid:
            self.overlaid.add(series.batch_id)
        self.points = self.points_from_series(series)
        self.excluded_runs &= {p["run"] for p in self.points}

    def restore(self) -> None:
        """Rebuild the active scan and its analysis from the project."""
        for _ in self.restore_phases():
            pass

    def restore_phases(self):
        """Publish analysis controls, scan points and recorded overlays in order."""
        window = self.window
        series = self.series
        if series is None:
            return
        yield from self._present_phases()
        # Resume the integral-scan view if it was active at save time and the
        # restored view is in the F-B family. New projects persist the view
        # token directly in the workspace state; this also maps legacy saves
        # (mode_active=True with an fb_asymmetry view).
        if (
            self.points
            and series.extra.get("mode_active")
            and window._active_representation_type() == RepresentationType.TIME_FB_ASYMMETRY
        ):
            window._plot_workspace.set_active_view("integral_scan")
            # The restored scan renders in the central panel; raise the
            # Parameters dock so its Baseline/Peaks/RF controls are in reach.
            window._show_panel("fit_parameters")

    def _present_phases(self):
        """Show the active scan from what its series retains."""
        window, series = self.window, self.series
        self.refresh_chips()
        self.rf_mode = bool(series.extra.get("rf_mode", False))
        window._alc_fit_panel._rf_difference_check.setChecked(self.rf_mode)
        self.excluded_runs = set()
        for item in series.extra.get("excluded_runs", []) or []:
            try:
                self.excluded_runs.add(int(item))
            except (TypeError, ValueError):
                continue
        self.load_series(series)
        if not self.points:
            window._alc_scan_view.reset()
            return
        window._alc_scan_view.restore_analysis_state(series.extra)
        yield "Rendering Integral scan…"
        self.redraw()
        yield "Restoring Integral scan fits…"
        restore_fits(
            window, series.extra.get("fit_history", {"records": [], "active": {}, "missing": []})
        )

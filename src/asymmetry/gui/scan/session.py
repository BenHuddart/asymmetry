"""The active integral scan: its captured points, exclusions, rendering and saved state."""

import numpy as np
from PySide6.QtCore import QObject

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
from asymmetry.gui.scan.fit_history import restore_fits
from asymmetry.gui.scan.observations import observation_status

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
    """Present one scan series; the series in the project model owns what is saved."""

    def __init__(self, window):
        super().__init__(window)
        self.window = window
        #: Number of the next built scan, used in its id and label.
        self.next_index = 1
        #: True when the scan is an RF (Green − Red) difference scan.
        self.rf_mode = False
        self.clear()

    def clear(self) -> None:
        """Forget the departing project's scan."""
        #: Project-model id of the scan series.
        self.series_id: str | None = None
        #: Per-run points in fractional asymmetry, with their captured coordinates.
        self.points: list[dict] = []
        #: Runs excluded by clicking their points: drawn greyed and skipped by fits.
        self.excluded_runs: set[int] = set()
        #: (run, reason) pairs dropped by the last build; not persisted.
        self.build_excluded: list[tuple[int, str]] = []
        #: Source snapshot and fitted baseline used for propagated peak errors.
        self.baseline: ScanBaselineResult | None = None

    @property
    def series(self) -> FitSeries | None:
        return self.window._project_model.batch(self.series_id)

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
        if self.build_excluded:
            parts.append(f"{len(self.build_excluded)} dropped at build")
            tooltip_lines.extend(f"Run {run}: {reason}" for run, reason in self.build_excluded)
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

    # ── persistence ────────────────────────────────────────────────────────

    def save_to_series(self) -> None:
        """Write the scan view's analysis state into the scan series' ``extra``."""
        series = self.series
        if series is None:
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
        """Take *series* as the scan, keeping the exclusions that are still its members."""
        self.series_id = series.batch_id
        self.points = self.points_from_series(series)
        self.excluded_runs &= {p["run"] for p in self.points}

    def restore(self) -> None:
        """Rebuild the scan and its analysis from the project's computed series."""
        for _ in self.restore_phases():
            pass

    def restore_phases(self):
        """Publish analysis controls, scan points and recorded overlays in order."""
        window = self.window
        series = next(
            (
                batch
                for batch in window._project_model.batches.values()
                if batch.is_computed and batch.extra.get("kind") == "alc_scan"
            ),
            None,
        )
        if series is None:
            return
        self.rf_mode = bool(series.extra.get("rf_mode", False))
        self.build_excluded = []
        self.excluded_runs = set()
        for item in series.extra.get("excluded_runs", []) or []:
            try:
                self.excluded_runs.add(int(item))
            except (TypeError, ValueError):
                continue
        self.load_series(series)
        if not self.points:
            return
        window._alc_scan_view.restore_analysis_state(series.extra)
        yield "Rendering Integral scan…"
        self.redraw()
        yield "Restoring Integral scan fits…"
        restore_fits(
            window, series.extra.get("fit_history", {"records": [], "active": {}, "missing": []})
        )
        # Resume the integral-scan view if it was active at save time and the
        # restored view is in the F-B family. New projects persist the view
        # token directly in the workspace state; this also maps legacy saves
        # (mode_active=True with an fb_asymmetry view).
        if (
            series.extra.get("mode_active")
            and window._active_representation_type() == RepresentationType.TIME_FB_ASYMMETRY
        ):
            window._plot_workspace.set_active_view("integral_scan")
            # The restored scan renders in the central panel; raise the
            # Parameters dock so its Baseline/Peaks/RF controls are in reach.
            window._show_panel("fit_parameters")

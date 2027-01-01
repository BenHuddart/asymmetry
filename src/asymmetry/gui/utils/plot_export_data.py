"""Spectrum export tables, with a captured frequency display context."""

from __future__ import annotations

from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from asymmetry.core.instrument import CANONICAL_VECTOR_AXES
from asymmetry.core.transform.grouping import (
    grouping_balances,
)
from asymmetry.core.transform.rebin import binning_spec
from asymmetry.core.transform.rotating_frame import ROTATED_LABELS, ROTATED_PROJECTIONS
from asymmetry.gui.tasks import TaskCancelledError
from asymmetry.gui.utils.gle_export import dedup_export_token, safe_file_token
from asymmetry.gui.utils.recipe_export import write_comment, write_recipe_header
from asymmetry.gui.widgets.rotating_frame_bar import FRAME_METADATA_KEY, rotated_ylabel

_DENSITY_COLUMN_NAME = {
    "mhz": "density_per_MHz",
    "gauss": "density_per_G",
    "tesla": "density_per_T",
}
_FREQUENCY_X_COLUMN_NAME = {
    "frequency_mhz": "frequency_MHz",
    "field_gauss": "field_G",
    "field_tesla": "field_T",
}
_FREQUENCY_SHIFT_X_COLUMN_NAME = {
    "frequency_mhz": "shift_MHz",
    "field_gauss": "shift_G",
    "field_tesla": "shift_T",
}

#: File-name suffix of each projection, lab and rotated.
PROJECTION_SUFFIXES = {axis: axis.lower().replace("_", "") for axis in CANONICAL_VECTOR_AXES}
PROJECTION_SUFFIXES |= {
    rotated: f"{PROJECTION_SUFFIXES[lab]}_rotated" for lab, rotated in ROTATED_LABELS.items()
}


def fit_sidecar_stems(base: str, fits: list[dict]) -> Iterator[tuple[str, dict]]:
    """Name visible fits without colliding with other dataset stems."""
    used: set[str] = set()
    for fit in fits:
        # Dataset tokens collapse repeated underscores, reserving "__" for fits.
        stem = f"{base}__{safe_file_token(fit['label'].casefold())}" if len(fits) > 1 else base
        yield dedup_export_token(stem, used), fit


@dataclass(frozen=True)
class PlotExportData:
    cancelled: Callable[[], bool] | None = field(
        default=None, kw_only=True, repr=False, compare=False
    )

    def check_cancelled(self):
        if self.cancelled is not None and self.cancelled():
            raise TaskCancelledError

    frequency_unit: str = "frequency_mhz"
    axis_mode: str = "absolute"
    correlation: bool = False
    frequency_panel: bool = False
    reference_mhz: float | None = None
    x_label: str = "Frequency (MHz)"

    def _display_x_label(self):
        return self.x_label

    def _convert_frequency_axis_for_display(self, values):
        from asymmetry.core.fourier.units import convert as convert_field_unit
        from asymmetry.core.fourier.units import relative_shift_ppm

        array = np.asarray(values, dtype=float)
        if not self.frequency_panel or self.correlation:
            return array
        unit = {"field_gauss": "gauss", "field_tesla": "tesla"}.get(self.frequency_unit, "mhz")
        if (
            self.axis_mode == "relative_ppm"
            and self.reference_mhz is not None
            and self.reference_mhz > 0
        ):
            return np.asarray(relative_shift_ppm(array, self.reference_mhz))
        if self.axis_mode == "shift":
            array = array - (self.reference_mhz or 0.0)
        return np.asarray(convert_field_unit(array, "mhz", unit)) if unit != "mhz" else array

    def _write_data_file(
        self,
        dat_path: Path,
        payload: dict,
        *,
        label_text: object | None = None,
        x_range: tuple[float, float] | None = None,
        axis_key: str | None = None,
        bake_waterfall_offset: bool = True,
    ) -> None:
        """Write a .dat file with spectra data and metadata header.

        Row selection and baked display offsets are recorded with the captured
        effective recipe; GLE script offsets leave the written values unchanged.
        """
        data = payload.get("data") or {}
        t_data = data.get("t")
        y_data = data.get("y")
        y_err = data.get("err")
        if t_data is None or y_data is None:
            return

        # Only baked offsets change the written values.
        waterfall_offset = float(payload.get("waterfall_offset", 0.0))
        if waterfall_offset and bake_waterfall_offset:
            y_data = np.asarray(y_data, dtype=float) + waterfall_offset

        display_label = label_text if label_text is not None else payload.get("label", "dataset")
        run_metadata = (
            payload.get("run_metadata") if isinstance(payload.get("run_metadata"), dict) else {}
        )
        histogram_info = (
            payload.get("histogram_info") if isinstance(payload.get("histogram_info"), dict) else {}
        )
        grouping = payload.get("grouping") if isinstance(payload.get("grouping"), dict) else {}

        def _fmt_float(value: object, decimals: int) -> str:
            try:
                return f"{float(value):.{decimals}f}"
            except (TypeError, ValueError):
                return ""

        def _fmt_mev(value: object) -> str:
            try:
                return f"{float(value) / 1.0e6:.2f}"
            except (TypeError, ValueError):
                return ""

        def _safe_int(value: object) -> int | None:
            try:
                return int(value)
            except (TypeError, ValueError):
                return None

        title = str(run_metadata.get("title", "") or "")
        comment = str(run_metadata.get("comment", "") or "")
        started = str(run_metadata.get("started", "") or "")
        stopped = str(run_metadata.get("stopped", "") or "")
        temperature = _fmt_float(run_metadata.get("temperature"), 3)
        temperature_label = str(
            run_metadata.get("temperature_label") or run_metadata.get("temperature_setpoint") or ""
        ).strip()
        field = _fmt_float(run_metadata.get("field"), 2)

        n_hist = _safe_int(histogram_info.get("count"))
        n_bins = _safe_int(histogram_info.get("n_bins"))
        bin_width_us = histogram_info.get("bin_width_us")
        bin_width_ps_text = ""
        bin_width_us_text = ""
        if bin_width_us is not None:
            bin_width_ps_text = _fmt_float(float(bin_width_us) * 1.0e6, 6)
            bin_width_us_text = _fmt_float(bin_width_us, 2)

        events_grouped = _fmt_mev(histogram_info.get("events_grouped"))
        events_raw = _fmt_mev(histogram_info.get("events_total"))

        groups_raw = grouping.get("groups")
        groups: dict[int, list[int]] = {}
        if isinstance(groups_raw, dict):
            for key, values in groups_raw.items():
                self.check_cancelled()
                gid = _safe_int(key)
                if gid is None or not isinstance(values, list):
                    continue
                detectors: list[int] = []
                for v in values:
                    self.check_cancelled()
                    vv = _safe_int(v)
                    if vv is not None:
                        detectors.append(vv)
                if detectors:
                    groups[gid] = sorted(set(detectors))

        # Backward-compatible fallback for payloads that store detectors as
        # direct forward/backward lists rather than a groups mapping.
        if not groups:
            f_list = grouping.get("forward")
            b_list = grouping.get("backward")
            if isinstance(f_list, list):
                f_det = [v for v in (_safe_int(x) for x in f_list) if v is not None]
                if f_det:
                    groups[1] = sorted(set(f_det))
            if isinstance(b_list, list):
                b_det = [v for v in (_safe_int(x) for x in b_list) if v is not None]
                if b_det:
                    groups[2] = sorted(set(b_det))

        t0_bins = (
            histogram_info.get("t0_bins") if isinstance(histogram_info.get("t0_bins"), list) else []
        )
        forward_group = _safe_int(grouping.get("forward_group"))
        backward_group = _safe_int(grouping.get("backward_group"))
        alpha = _fmt_float(grouping_balances(grouping)[0], 4)
        t0_bin = _safe_int(grouping.get("t0_bin"))
        if t0_bin is None:
            t0_bin = 0
        t_good_offset = _safe_int(grouping.get("t_good_offset"))
        first_good_bin = _safe_int(grouping.get("first_good_bin"))
        if t_good_offset is None and first_good_bin is not None:
            t_good_offset = first_good_bin - t0_bin
        last_good_bin = _safe_int(grouping.get("last_good_bin"))
        binning = binning_spec(grouping)
        bunching_factor = binning.factor
        deadtime_correction = bool(grouping.get("deadtime_correction", False))
        is_grouped = "group_id" in payload

        with open(dat_path, "w", encoding="utf-8") as f:
            write_comment(f, " START OF RUN INFORMATION")
            write_recipe_header(
                f, payload, x_range=x_range, bake_waterfall_offset=bake_waterfall_offset
            )
            write_comment(f, f"  Run number  : {payload.get('run_number', '')}")
            if is_grouped:
                write_comment(f, f"  Detector group: {payload['label']} (ID {payload['group_id']})")
            if title:
                write_comment(f, f"  Title       : {title}")
            if temperature:
                if temperature_label:
                    write_comment(f, f"  Temperature : {temperature} K (label {temperature_label})")
                else:
                    write_comment(f, f"  Temperature : {temperature} K")
            if field:
                write_comment(f, f"  Field       : {field} G")
            if comment:
                write_comment(f, f"  Comment     : {comment}")
            if started:
                write_comment(f, f"  Started     : {started}")
            if stopped:
                write_comment(f, f"  Stopped     : {stopped}")
            if (
                n_hist is not None
                and n_bins is not None
                and bin_width_ps_text
                and bin_width_us_text
            ):
                write_comment(
                    f,
                    "  Histograms  : "
                    f"{n_hist} ({n_bins} bins of {bin_width_ps_text} ps = {bin_width_us_text} us)",
                )
            if events_grouped and events_raw:
                write_comment(
                    f, f"  Events      : {events_grouped} MEv grouped in range (raw = {events_raw})"
                )
            elif events_raw:
                write_comment(f, f"  Events      : {events_raw} MEv")
            write_comment(f, " END OF RUN INFORMATION")
            write_comment(f)

            write_comment(f, " START OF GROUPING INFORMATION")
            write_comment(f, "  Context: source settings at export capture")
            write_comment(
                f,
                "  Captured result settings: "
                + (
                    "effective_recipe" if payload.get("effective_recipe") is not None else "unknown"
                ),
            )
            for gid in sorted(groups):
                self.check_cancelled()
                det_tokens: list[str] = []
                for det in groups[gid]:
                    self.check_cancelled()
                    idx = det - 1
                    if 0 <= idx < len(t0_bins):
                        det_tokens.append(f"{det:02d}({int(t0_bins[idx])})")
                    else:
                        det_tokens.append(f"{det:02d}")
                write_comment(f, f"  Group#{gid:02d}  Hist(t0): {', '.join(det_tokens)}")

            if forward_group is not None or backward_group is not None:
                fwd_text = "" if forward_group is None else str(forward_group)
                bwd_text = "" if backward_group is None else str(backward_group)
                write_comment(
                    f, f"  Forward Group = {fwd_text}, Backward Group = {bwd_text}, Alpha = {alpha}"
                )
            elif isinstance(grouping.get("forward"), list) or isinstance(
                grouping.get("backward"), list
            ):
                write_comment(
                    f, f"  Forward Group = forward, Backward Group = backward, Alpha = {alpha}"
                )
            if t_good_offset is not None or last_good_bin is not None:
                fg_text = "" if t_good_offset is None else str(t_good_offset)
                lg_text = "" if last_good_bin is None else str(last_good_bin)
                write_comment(
                    f, f"  Offset to first good bin = {fg_text}, Last good bin = {lg_text}"
                )
            binning_mode = binning.mode
            if binning_mode == "variable":
                write_comment(
                    f,
                    f"  Variable binning, initial bin = {binning.bin0_us} us, "
                    f"bin at 10 us = {binning.bin10_us} us",
                )
            elif binning_mode == "constant_error":
                write_comment(f, f"  Constant-error binning, initial bin = {binning.bin0_us} us")
            elif bunching_factor is not None and (grouping or not is_grouped):
                write_comment(f, f"  Fixed binning, bunching factor = {bunching_factor}")
            if is_grouped:
                outcome = run_metadata.get("deadtime_outcome") or {}
                write_comment(f, f"  Deadtime correction {outcome.get('status', 'unknown')}")
            else:
                write_comment(f, f"  Deadtime correction {'on' if deadtime_correction else 'off'}")
            write_comment(f, " END OF GROUPING INFORMATION")
            write_comment(f)

            if payload.get("domain") == "frequency":
                self._write_frequency_data_body(
                    f,
                    payload,
                    t_data,
                    y_data,
                    y_err,
                    display_label=display_label,
                    waterfall_offset=waterfall_offset,
                    x_range=x_range,
                )
                return

            column_name = "asymmetry"
            if is_grouped:
                datarow_label = ylabel = payload["y_label"]
                column_name = ylabel.lower().replace(" ", "_")
            elif axis_key in PROJECTION_SUFFIXES:
                datarow_label = f"a_0 {axis_key}(t)"
                ylabel = f"{datarow_label} (%)"
                if axis_key in ROTATED_PROJECTIONS:
                    frame = run_metadata[FRAME_METADATA_KEY].frame
                    ylabel = rotated_ylabel(axis_key, [frame], plain=True)
            else:
                datarow_label = "FB asymmetry"
                ylabel = "% Asymmetry"

            write_comment(f, " START OF DATA SET INFORMATION")
            write_comment(f, f"  Datarow: (Time) ({datarow_label}) (Error)")
            if axis_key in PROJECTION_SUFFIXES:
                write_comment(f, f"  Projection: {axis_key}")
            write_comment(f, f"  Title: {display_label}")
            write_comment(f, "  Xlabel: Time in microseconds")
            write_comment(f, f"  Ylabel: {ylabel}")
            if is_grouped:
                write_comment(f, f"  Display bunching factor: {payload['display_bunch_factor']}")
            if waterfall_offset:
                write_comment(f, f"  waterfall offset: {waterfall_offset:.10g}")
            write_comment(f, " END OF DATA SET INFORMATION")
            write_comment(f, f" time  {column_name}  error")
            err_arr = y_err if y_err is not None else np.zeros_like(y_data)
            lo, hi = (None, None) if x_range is None else (min(x_range), max(x_range))
            for t_val, y_val, e_val in zip(t_data, y_data, err_arr):
                self.check_cancelled()
                tf = float(t_val)
                if lo is not None and (tf < lo or tf > hi):
                    continue
                f.write(f"{tf:.10g} {float(y_val):.10g} {float(e_val):.10g}\n")

    def write_text_files(
        self,
        base: Path,
        payload: dict,
        content: str,
        x_range: tuple[float, float] | None,
        axis_key: str | None = None,
    ) -> list[Path]:
        """Write the selected dataset table and fit sidecars."""
        written = []
        if content in ("data", "data_fit"):
            dat_path = base.parent / f"{base.name}.dat"
            self._write_data_file(
                dat_path,
                payload,
                label_text=payload["label"],
                x_range=x_range,
                axis_key=axis_key,
            )
            written.append(dat_path)
        if content in ("data_fit", "fit"):
            for stem, fit in fit_sidecar_stems(base.name, payload["fits"]):
                fit_path = base.parent / f"{stem}.fit"
                self._write_fit_file(fit_path, payload, fit, axis_key=axis_key, x_range=x_range)
                written.append(fit_path)
        return written

    def _write_fit_file(
        self,
        fit_path: Path,
        payload: dict,
        fit: dict,
        *,
        axis_key: str | None,
        x_range: tuple[float, float] | None = None,
        bake_waterfall_offset: bool = True,
    ) -> None:
        """Write a .fit file with fit-curve data and metadata header.

        ``x_range`` optionally restricts the written rows to ``[lo, hi]``;
        ``None`` (the GLE-export default) writes the whole curve.

        ``bake_waterfall_offset`` adds the payload's waterfall offset to the
        written curve. The plain-text export leaves it ``True`` (the text is the
        final artifact, so it must carry the stack). The GLE export passes
        ``False`` because gleplot applies the offset in the script
        (``let``) instead, keeping the sidecar values raw. The header records
        the offset either way.
        """
        # Match the drawn fit curve's waterfall offset (see _write_data_file).
        t_fit, y_fit = fit["t"], fit["y"]
        waterfall_offset = float(payload.get("waterfall_offset", 0.0))
        if waterfall_offset and bake_waterfall_offset:
            y_fit = np.asarray(y_fit, dtype=float) + waterfall_offset

        meta = fit["metadata"]
        with open(fit_path, "w", encoding="utf-8") as f:
            write_comment(f, f" Fit curve for {payload.get('label', 'dataset')}")
            write_comment(f, f" run_number: {payload.get('run_number', '')}")
            write_comment(f, f" fit_id: {fit['id']}")
            write_comment(f, f" fit_label: {fit['label']}")
            if axis_key in PROJECTION_SUFFIXES:
                write_comment(f, f" Projection: {axis_key}")
            source_factor = meta.get("grouped_bunch_factor")
            display_factor = payload.get("display_bunch_factor")
            if (
                source_factor is not None
                and display_factor is not None
                and source_factor != display_factor
            ):
                write_comment(
                    f, " Count overlay: linear interpolation at fitted-bin centres before summing"
                )
            if waterfall_offset:
                write_comment(f, f" waterfall offset: {waterfall_offset:.10g}")
            fit_function = meta.get("fit_function") or fit.get("label") or "Fit"
            write_comment(f, f" fit_function: {fit_function}")
            chi2 = meta.get("chi_squared")
            red_chi2 = meta.get("reduced_chi_squared")
            if chi2 is not None:
                write_comment(f, f" chi_squared: {chi2:.8g}")
            if red_chi2 is not None:
                write_comment(f, f" reduced_chi_squared: {red_chi2:.8g}")
            params = meta.get("parameters")
            if params:
                write_comment(f, " fitted_parameters:")
                for p in params:
                    self.check_cancelled()
                    err = p.get("error", float("nan"))
                    if np.isfinite(err):
                        write_comment(f, f"   {p['name']} = {p['value']:.8g} +/- {err:.4g}")
                    else:
                        write_comment(f, f"   {p['name']} = {p['value']:.8g}")
            write_comment(f)
            if payload.get("domain") == "frequency":
                x_unit = str(payload.get("x_unit", "frequency_mhz"))
                x_column = self._frequency_x_column_name(
                    x_unit,
                    str(payload.get("axis_mode", "absolute")),
                    bool(payload.get("is_correlation")),
                )
                x_display = fit.get("x_display")
                x_fit = (
                    np.asarray(x_display, dtype=float)
                    if x_display is not None
                    else self._convert_frequency_axis_for_display(t_fit)
                )
                density_unit = payload.get("density_unit")
                y_fit_column = (
                    f"{_DENSITY_COLUMN_NAME.get(str(density_unit), 'density_per_MHz')}_fit"
                    if density_unit is not None
                    else "amplitude_fit"
                )
                write_comment(f, f" {x_column}  {y_fit_column}")
            else:
                x_fit = t_fit
                quantity = (
                    payload["y_label"].lower().replace(" ", "_")
                    if "group_id" in payload
                    else "asymmetry"
                )
                write_comment(f, f" time  {quantity}_fit")
            lo, hi = (None, None) if x_range is None else (min(x_range), max(x_range))
            for t_val, y_val in zip(x_fit, y_fit):
                self.check_cancelled()
                tf = float(t_val)
                if lo is not None and (tf < lo or tf > hi):
                    continue
                f.write(f"{tf:.10g} {float(y_val):.10g}\n")

    def _write_frequency_data_body(
        self,
        f,
        payload: dict,
        t_data,
        y_data,
        y_err,
        *,
        display_label: object,
        waterfall_offset: float,
        x_range: tuple[float, float] | None,
    ) -> None:
        """Write the frequency-view DATA SET / FOURIER header and data rows.

        Columns are ``c1`` = x in the current display unit, ``c2`` = amplitude,
        ``c3`` = error, and — only when the display unit differs from canonical
        MHz — ``c4`` = the canonical ``frequency_MHz`` axis, so the file stays
        self-describing while the GLE script's ``d1=c1,c2`` mapping (plotted x,
        amplitude) remains valid. The x-range filter is applied to the
        display-unit column, matching the on-screen window and the text
        export's control-value conversion.
        """
        mhz_arr = np.asarray(t_data, dtype=float)
        x_display = payload.get("x_display")
        x_disp_arr = (
            np.asarray(x_display, dtype=float)
            if x_display is not None
            else self._convert_frequency_axis_for_display(t_data)
        )

        x_unit = str(payload.get("x_unit", "frequency_mhz"))
        axis_mode = str(payload.get("axis_mode", "absolute"))
        is_correlation = bool(payload.get("is_correlation"))
        x_column = self._frequency_x_column_name(x_unit, axis_mode, is_correlation)
        # Shift/ppm columns are not self-describing on their own (they need the
        # reference), so always keep the canonical frequency_MHz column beside
        # them; absolute field columns keep it only when the unit differs from MHz.
        if is_correlation:
            include_mhz = False
        elif axis_mode in ("shift", "relative_ppm"):
            include_mhz = True
        else:
            include_mhz = x_unit in ("field_gauss", "field_tesla")

        x_label = str(payload.get("x_label") or self._display_x_label())
        y_label = str(payload.get("y_label") or "FFT (%)")
        # A unit-area field distribution is a density in the displayed x unit
        # (the payload carries the exported Jacobian's unit), so name its column
        # distinctly from an amplitude spectrum. The label sniff is a fallback
        # for payloads without the explicit key.
        density_unit = payload.get("density_unit")
        if density_unit is None and "1/mhz" in y_label.lower():
            density_unit = "mhz"
        amplitude_column = (
            _DENSITY_COLUMN_NAME.get(str(density_unit), "density_per_MHz")
            if density_unit is not None
            else "amplitude"
        )

        write_comment(f, " START OF DATA SET INFORMATION")
        write_comment(f, f"  Datarow: ({x_label}) (Amplitude) (Error)")
        write_comment(f, f"  Title: {display_label}")
        write_comment(f, f"  Xlabel: {x_label}")
        write_comment(f, f"  Ylabel: {y_label}")
        if waterfall_offset:
            write_comment(f, f"  waterfall offset: {waterfall_offset:.10g}")
        write_comment(f, " END OF DATA SET INFORMATION")
        write_comment(f)

        write_comment(f, " START OF FOURIER INFORMATION")
        fourier_metadata = payload.get("fourier_metadata")
        if isinstance(fourier_metadata, dict):
            for key in sorted(fourier_metadata):
                self.check_cancelled()
                write_comment(f, f"  {key}: {fourier_metadata[key]}")
        write_comment(f, f"  Display mode: {y_label}")
        write_comment(f, f"  X unit: {x_unit}")
        write_comment(f, f"  Axis mode: {axis_mode}")
        if density_unit is not None:
            write_comment(
                f,
                f"  Density unit: {_DENSITY_COLUMN_NAME.get(str(density_unit), str(density_unit))}",
            )
        reference_gauss = payload.get("reference_field_gauss")
        if reference_gauss is not None:
            write_comment(f, f"  Reference field: {float(reference_gauss):.4g} G")
        write_comment(f, " END OF FOURIER INFORMATION")

        column_names = [x_column, amplitude_column, "error"]
        if include_mhz:
            column_names.append("frequency_MHz")
        write_comment(f, " " + "  ".join(column_names) + "")

        err_arr = y_err if y_err is not None else np.zeros_like(y_data)
        lo, hi = (None, None) if x_range is None else (min(x_range), max(x_range))
        for x_val, y_val, e_val, mhz_val in zip(x_disp_arr, y_data, err_arr, mhz_arr):
            self.check_cancelled()
            xf = float(x_val)
            if lo is not None and (xf < lo or xf > hi):
                continue
            if include_mhz:
                f.write(
                    f"{xf:.10g} {float(y_val):.10g} {float(e_val):.10g} {float(mhz_val):.10g}\n"
                )
            else:
                f.write(f"{xf:.10g} {float(y_val):.10g} {float(e_val):.10g}\n")

    @staticmethod
    def _frequency_x_column_name(x_unit: str, axis_mode: str, is_correlation: bool) -> str:
        """Return the self-describing ``.dat`` x-column name for the display mode."""
        if is_correlation:
            return "coupling_MHz"
        if axis_mode == "relative_ppm":
            return "relative_shift_ppm"
        if axis_mode == "shift":
            return _FREQUENCY_SHIFT_X_COLUMN_NAME.get(x_unit, "shift_MHz")
        return _FREQUENCY_X_COLUMN_NAME.get(x_unit, "frequency_MHz")

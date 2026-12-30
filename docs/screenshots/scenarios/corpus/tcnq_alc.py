"""Corpus scenarios — ALC resonance in TCNQ (Chemistry).

Drives the Asymmetry GUI through the WiMDA muon-school **ALC-µSR** example on the
real EMU ``.nxs`` corpus runs (``emu00019485–19612``): avoided-level-crossing
longitudinal-field scans of a muoniated TCNQ radical, repeated at 350 / 100 /
50 / 10 K. Each temperature scan is 31 runs stepped 2000 → 5000 G in 100 G steps
(GROUND_TRUTH §3). The observable is the **time-integral asymmetry vs field** —
a field-domain (not time-domain) technique — and the D1 resonance shows up as a
dip in that integral scan near the expected ≈2.94 kG (A_µ ≈ 80 MHz).

The example's ``GROUND_TRUTH.md`` is the spec. Workflow followed (GT §4):
batch-build the 350 K integral scan (runs 19489–19519), fit a **cubic
background** over the non-resonant edges, then a **Lorentzian** line to the
resonance, and read the resonance field B_res off the fitted centre. The
hyperfine coupling inverts from B_res via the guide relation
``A_µ[MHz] ≈ B_res[G] / 36.71`` (GT §6) and the muon dipolar coupling from
``D_µ[MHz] ≈ FWHM[G] / 68`` (GT §4D).

Scenarios registered:

* ``corpus_tcnq_integral_scan`` — the raw 350 K integral-asymmetry field scan in
  the integral-scan view; the ALC dip near ~3.1 kG stands clear of a flat ~25 %
  baseline.
* ``corpus_tcnq_alc_fit``       — converged Cubic-background + Lorentzian fit on
  the 350 K scan; B_res ≈ 3104 G readable → A_µ ≈ 84.6 MHz.
* ``corpus_tcnq_temperature``   — all four T scans (350/100/50/10 K) overlaid in
  the Integral scan view beside their peak trend: the dip deepens and narrows as
  T rises (motional narrowing).
* ``corpus_tcnq_dmu_trend``     — headline hyperfine deliverable: A_µ(T) and the
  muon dipolar coupling D_µ(T) from the four fitted resonances.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PySide6.QtCore import QEventLoop, Qt, QTimer
from PySide6.QtWidgets import QApplication, QTableWidgetItem, QWidget

from asymmetry.gui.styles import tokens
from docs.workflows.alc_scan_examples import (
    TCNQ_BASELINE_MODEL,
    TCNQ_BASELINE_REGIONS,
    TCNQ_RUNS,
    build_example_scan,
    fit_tcnq,
)

from .._base import pump_until
from ._corpus import CorpusScenario, corpus_root, load_corpus_datasets, register

EXAMPLE = "Chemistry/ALC resonance in TCNQ"
_DATA = f"{EXAMPLE}/Data"

# Okabe–Ito trace palette (tokens), warm→cool with temperature.
_T_COLOURS: dict[int, str] = {
    350: tokens.TRACE_VERMILLION,
    100: tokens.TRACE_ORANGE,
    50: tokens.TRACE_GREEN,
    10: tokens.TRACE_BLUE,
}


def _pump_events(milliseconds: int) -> None:
    loop = QEventLoop()
    QTimer.singleShot(int(milliseconds), loop.quit)
    loop.exec()
    QApplication.processEvents()


def _grab_widget(widget: QWidget, name: str, output_dir: Path) -> Path:
    out_path = output_dir / f"{name}.png"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    pix = widget.grab()
    if not pix.save(str(out_path), "PNG"):
        raise RuntimeError(f"Failed to save screenshot to {out_path}")
    return out_path


def _grab_canvas_agg(canvas, name: str, output_dir: Path) -> Path:
    """Save a drawn matplotlib canvas from its Agg buffer (byte-deterministic).

    ``QWidget.grab`` on a fresh offscreen FigureCanvas settles the last pixel
    column two ways ~1/3 of the time (a first-paint edge artifact). The Agg
    RGBA buffer the figure already rendered is byte-stable, so read it directly
    rather than round-tripping through Qt's grab.
    """
    from PySide6.QtGui import QImage

    buf = canvas.buffer_rgba()
    arr = np.asarray(buf)
    height, width = arr.shape[:2]
    image = QImage(arr.tobytes(), width, height, QImage.Format.Format_RGBA8888)
    out_path = output_dir / f"{name}.png"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if not image.save(str(out_path), "PNG"):
        raise RuntimeError(f"Failed to save screenshot to {out_path}")
    return out_path


def _scan_rels(runs: range) -> list[str]:
    return [f"{_DATA}/emu000{run}.nxs" for run in runs]


# ══════════════════════════════════════════════════════════════════════════
# 1. Raw integral scan — the ALC dip in the integral-scan view (real GUI)
# ══════════════════════════════════════════════════════════════════════════
class TcnqIntegralScanScenario(CorpusScenario):
    name = "corpus_tcnq_integral_scan"
    description = (
        "350 K TCNQ ALC scan: 31 EMU runs (2000–5000 G) reduced to integral "
        "asymmetry vs longitudinal field in the integral-scan view — the D1 "
        "resonance dips near ~3.1 kG out of a flat ~25 % baseline."
    )
    example = EXAMPLE
    size = (1500, 900)

    def build(self) -> QWidget:
        from asymmetry.gui.mainwindow import MainWindow

        window = MainWindow()
        window.resizeDocks([window._dock_data_browser], [340], Qt.Orientation.Horizontal)

        datasets = load_corpus_datasets(_scan_rels(TCNQ_RUNS[350]))
        with window._data_browser.batch_updates():
            for dataset in datasets:
                window._data_browser.add_dataset(dataset)
        window._data_browser.create_data_group(
            [int(ds.run_number) for ds in datasets],
            name="TCNQ ALC 350 K — 2000–5000 G",
        )
        # Build Scan uses the Data Browser selection.
        window._data_browser._table.selectAll()
        _pump_events(200)
        window._plot_workspace.set_active_view("integral_scan")
        _pump_events(150)
        window._alc_fit_panel.build_requested.emit()
        _pump_events(400)
        return window


# ══════════════════════════════════════════════════════════════════════════
# 2. Converged Cubic-background + Lorentzian fit (real GUI, requires_fit)
# ══════════════════════════════════════════════════════════════════════════
class TcnqAlcFitScenario(CorpusScenario):
    name = "corpus_tcnq_alc_fit"
    description = (
        "Converged ALC fit on the 350 K TCNQ scan: Cubic background over the "
        "non-resonant edges + a Lorentzian resonance line. B_res ≈ 3104 G is "
        "read off the fitted centre → A_µ ≈ 84.6 MHz (target ≈ 80 MHz)."
    )
    example = EXAMPLE
    size = (1500, 900)
    requires_fit = True

    def build(self) -> QWidget:
        from asymmetry.gui.mainwindow import MainWindow

        window = MainWindow()
        window.resizeDocks([window._dock_data_browser], [320], Qt.Orientation.Horizontal)

        datasets = load_corpus_datasets(_scan_rels(TCNQ_RUNS[350]))
        with window._data_browser.batch_updates():
            for dataset in datasets:
                window._data_browser.add_dataset(dataset)
        window._data_browser.create_data_group(
            [int(ds.run_number) for ds in datasets],
            name="TCNQ ALC 350 K — 2000–5000 G",
        )
        window._data_browser._table.selectAll()
        _pump_events(200)
        window._plot_workspace.set_active_view("integral_scan")
        _pump_events(150)
        window._alc_fit_panel.build_requested.emit()
        _pump_events(400)

        view = window._alc_scan_view

        # Baseline: Cubic over the two non-resonant edges (GT §4C). The dip lives
        # ~2700–3400 G, so the edge windows bracket it.
        view._baseline_model_combo.setCurrentText(TCNQ_BASELINE_MODEL)
        for lo, hi in TCNQ_BASELINE_REGIONS:
            view._add_region()
        for row, (lo, hi) in enumerate(TCNQ_BASELINE_REGIONS):
            view._regions_table.setItem(row, 0, QTableWidgetItem(f"{lo:.0f}"))
            view._regions_table.setItem(row, 1, QTableWidgetItem(f"{hi:.0f}"))
        _pump_events(120)
        view.baseline_fit_requested.emit()
        pump_until(lambda: window._scan_fits.idle)
        assert window._scan.baseline is not None

        # Peak: a Lorentzian seeded a little off the resonance (3050 G) so the
        # fit visibly moves onto B_res ≈ 3104 G.
        assert view._peaks_table.horizontalHeaderItem(2).text() == "B_wid (G)"
        view._add_peak("Lorentzian")
        view._peaks_table.setItem(0, 1, QTableWidgetItem("3050"))
        view._peaks_table.setItem(0, 2, QTableWidgetItem("140"))
        view._peaks_table.setItem(0, 3, QTableWidgetItem("-5"))
        _pump_events(120)
        assert view.peak_specs()[0]["Bwid"] == 140.0
        view.peaks_fit_requested.emit()
        pump_until(lambda: window._scan_fits.idle)
        assert "peaks" in view.fit_history.active
        summary = view._peaks_results.text()
        fwhm = float(summary.split("FWHM = ")[1].split(" ±")[0])
        assert np.isclose(fwhm, 325.2, atol=0.5)
        assert np.isclose(fwhm, 2 * view.peak_specs()[0]["Bwid"], rtol=0.001)
        return window


# ══════════════════════════════════════════════════════════════════════════
# 3. Temperature comparison — all four ALC scans overlaid (motional narrowing)
# ══════════════════════════════════════════════════════════════════════════
class TcnqTemperatureScenario(CorpusScenario):
    name = "corpus_tcnq_temperature"
    description = (
        "Four retained TCNQ scans (350/100/50/10 K) overlaid in the Integral scan view, "
        "with the fitted D1 centre, FWHM and amplitude trended against temperature."
    )
    example = EXAMPLE
    size = (1300, 820)
    requires_fit = True

    def build(self) -> QWidget:
        from asymmetry.gui.mainwindow import MainWindow

        window = MainWindow()
        window.resizeDocks([window._dock_data_browser], [320], Qt.Orientation.Horizontal)
        window._plot_workspace.set_active_view("integral_scan")
        view, panel = window._alc_scan_view, window._alc_fit_panel
        for number, (temperature, runs) in enumerate(TCNQ_RUNS.items(), start=1):
            for dataset in load_corpus_datasets(_scan_rels(runs)):
                window._data_browser.add_dataset(dataset)
            window._data_browser.create_data_group(list(runs), name=f"TCNQ ALC {temperature} K")
            window._data_browser.select_runs(runs)
            (panel._build_btn if number == 1 else panel._new_btn).click()
            pump_until(lambda count=number: len(window._scan.scans()) == count)
            window._on_series_rename_requested(f"scan-{number}", f"{temperature} K")
            if number == 1:
                view._baseline_model_combo.setCurrentText(TCNQ_BASELINE_MODEL)
                for row, (lo, hi) in enumerate(TCNQ_BASELINE_REGIONS):
                    view._add_region()
                    view._regions_table.item(row, 0).setText(f"{lo:.0f}")
                    view._regions_table.item(row, 1).setText(f"{hi:.0f}")
                view._add_peak("Lorentzian")
            for column, text in ((1, "3050"), (2, "140"), (3, "-5")):
                view._peaks_table.item(0, column).setText(text)
            view.baseline_fit_requested.emit()
            pump_until(lambda: window._scan_fits.idle)
            view.peaks_fit_requested.emit()
            pump_until(lambda: window._scan_fits.idle)
            assert "peaks" in view.fit_history.active
        window._scan.overlaid = {scan.batch_id for scan in window._scan.scans()}
        window._scan.activate("scan-1")
        window._scan_trends.collect_button.click()
        chips = window._fit_parameters_panel._y_chips
        chips["FWHM (G)"].setChecked(True)
        chips["Amplitude (%)"].setChecked(False)
        window._integral_scan_panel.time_strip()._toggle_btn.setChecked(False)
        window._show_panel("fit_parameters")
        _pump_events(600)
        return window


# ══════════════════════════════════════════════════════════════════════════
# 4. Headline — A_µ(T) and D_µ(T) hyperfine deliverable from the four fits
# ══════════════════════════════════════════════════════════════════════════
class TcnqDMuTrendScenario(CorpusScenario):
    name = "corpus_tcnq_dmu_trend"
    description = (
        "TCNQ hyperfine deliverable: muon coupling A_µ(T) (≈80–85 MHz, near the "
        "≈80 MHz target) and dipolar coupling D_µ(T)=FWHM/68 from the four fitted "
        "ALC resonances — D_µ falls as T rises (motional narrowing, GT Q5)."
    )
    example = EXAMPLE
    size = (1020, 720)
    requires_fit = True

    def capture(self, ctx) -> Path:  # noqa: D401
        from matplotlib.ticker import FuncFormatter

        from asymmetry.gui.widgets.mpl_canvas import create_canvas

        _warm_fig, _warm_canvas = create_canvas(layout="tight")
        _warm_canvas.draw()
        _pump_events(60)

        temps: list[int] = []
        a_mu: list[float] = []
        d_mu: list[float] = []
        data = corpus_root() / _DATA
        for temp, runs in sorted(TCNQ_RUNS.items()):
            fit = fit_tcnq(build_example_scan(data, "emu000", runs))
            temps.append(temp)
            a_mu.append(fit.a_mu)
            d_mu.append(fit.d_mu)
        t = np.array(temps, dtype=float)

        # Two stacked single-axis panels sharing the log-temperature x. A twin-y
        # axis was byte-flaky offscreen (the twinned right spine settled the last
        # canvas column two ways ~1/3 of the time); two plain subplots under
        # tight layout render deterministically.
        figure, canvas = create_canvas(layout="tight")
        ax_a = figure.add_subplot(211)
        ax_d = figure.add_subplot(212, sharex=ax_a)

        ax_a.plot(t, a_mu, "o-", color=tokens.TRACE_BLUE, lw=1.6, ms=6)
        # The ≈80 MHz guide target the radical's resonance is set to match (GT §6).
        ax_a.axhline(80.0, color=tokens.TEXT_DIM, ls="--", lw=1.1, label="target ≈ 80 MHz")
        ax_a.set_ylabel("A_µ (MHz)")
        ax_a.set_ylim(min(a_mu) - 3.0, max(a_mu) + 3.0)
        ax_a.legend(loc="lower right", fontsize="small", framealpha=0.92)
        ax_a.grid(True, which="both", color=tokens.PLOT_GRID, linewidth=0.8)
        ax_a.tick_params(labelbottom=False)
        ax_a.set_title("TCNQ hyperfine parameters vs temperature — D_µ narrows as motion grows")

        ax_d.plot(t, d_mu, "s-", color=tokens.TRACE_VERMILLION, lw=1.6, ms=6)
        ax_d.set_ylabel("D_µ = FWHM/68 (MHz)")
        ax_d.set_ylim(min(d_mu) - 0.6, max(d_mu) + 0.6)
        ax_d.set_xscale("log")
        ax_d.set_xlabel("Temperature (K, log scale)")
        ax_d.set_xticks(t)
        ax_d.get_xaxis().set_major_formatter(FuncFormatter(lambda v, _: f"{v:.0f}"))
        ax_d.grid(True, which="both", color=tokens.PLOT_GRID, linewidth=0.8)

        canvas.resize(*self.size)
        canvas.setAttribute(Qt.WidgetAttribute.WA_DontShowOnScreen, True)
        canvas.show()
        _pump_events(200)
        canvas.draw()
        _pump_events(80)
        canvas.draw()
        out = _grab_canvas_agg(canvas, self.name, ctx.output_dir)
        canvas.close()
        canvas.deleteLater()
        _pump_events(40)
        return out


register(TcnqIntegralScanScenario())
register(TcnqAlcFitScenario())
register(TcnqTemperatureScenario())
register(TcnqDMuTrendScenario())

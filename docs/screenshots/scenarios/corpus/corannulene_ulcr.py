"""Corpus scenarios — Molecular dynamics of corannulene (Chemistry).

Drives the Asymmetry GUI through the WiMDA muon-school **µLCR / avoided-level-
crossing** example on the real **HiFi ``HIFI00118xxx.nxs`` (HDF4)** corpus runs
(118133–118515, 383 files — the largest set in the corpus). Corannulene
(C₂₀H₁₀, a cup-shaped PAH ≈ 1/3 of a C₆₀ ball) chemisorbs muonium to form four
long-lived muoniated radical adducts R1–R4; the observable is the **time-
integral asymmetry vs longitudinal field** and each |ΔM|=1 resonance shows as a
dip in that field scan. The reference paper is the spec: M. Gaboardi *et al.*,
"The interaction of hydrogen with corannulene," *Carbon* **155** (2019) 432–437.
See the example's ``GROUND_TRUTH.md``.

Two dense µLCR field scans dominate the run table (GT §3):

* **40 K** (setpoint 50 K; measured sample-T ≈ 42.7 K) — runs **118242–118416**,
  0–3.0 T. The low-field log-spaced block 118242–118259 (0–5000 G) is the LF
  **repolarisation** curve; 118259–118416 (0.5–3.0 T, 100–200 G steps) is the
  **wide µLCR scan** carrying all four resonances.
* **410 K** (setpoint 420 K; measured ≈ 410 K) — repolarisation block
  118204–118221 (0–5000 G) plus the wide µLCR scan **118417–118515**
  (0.5–2.46 T, 200 G steps).

Resonance fields → hyperfine couplings via **eq. 2: B_r = (Aᵤ/2)(1/γᵤ − 1/γₑ)**,
i.e. ``A_µ[MHz] = B_r[G] / 36.713`` (equivalently B_r[T] = 0.0036713·A_µ). Paper
targets (Table 1, 40 K): R4 192(11), R3 419(10), R2 484(20), R1 665(15) MHz at
B_r = 0.7 / 1.53 / 1.8 / 2.44 T (GT §6).

Scenarios registered:

* ``corpus_corannulene_ulcr_scan``     — the 40 K wide µLCR scan (118259–118416,
  0.5–3.0 T) in the GUI integral-scan view: the corpus's widest field scan, the
  R3 dip carved out of the rising repolarisation baseline (program-in-action).
* ``corpus_corannulene_resonance_fit`` — background-subtracted 40 K Δα scan with
  the **four |ΔM|=1 Gaussian dips** fitted (R2/R3 as a joint doublet); B_r read
  off each centre → A_µ = 190 / 418 / 485 / 667 MHz vs the paper's 192/419/484/665.
* ``corpus_corannulene_temperature``   — 40 K vs 410 K subtracted scans overlaid:
  R4 and R3 **narrow sharply** (Lorentzian, molecular rotation) while R1/R2
  broaden and weaken — the "molecular dynamics" signature (GT §6/§6b).
* ``corpus_corannulene_repolarisation`` — normalised integral asymmetry at 40 K
  and 410 K with the half-recovery field marked for each scan.

``requires_fit = True`` where a real iminuit fit runs at capture time.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PySide6.QtCore import QEventLoop, Qt, QTimer
from PySide6.QtWidgets import QApplication, QWidget

from asymmetry.core.utils.constants import GAUSS_TO_TESLA
from asymmetry.gui.styles import tokens
from docs.workflows.alc_scan_examples import (
    CORANNULENE_LOW_RUNS,
    CORANNULENE_OVERLAY_MAX_G,
    CORANNULENE_OVERLAY_OFFSET_PERCENT,
    CORANNULENE_PAPER,
    CORANNULENE_WIDE_RUNS,
    build_example_scan,
    fit_corannulene_resonances,
    subtract_corannulene_baseline,
)
from docs.workflows.alc_scan_examples import normalised_recovery as _normalised_recovery

from ._corpus import CorpusScenario, corpus_root, load_corpus_datasets, register

EXAMPLE = "Chemistry/Molecular dynamics of corannulene"
_DATA = f"{EXAMPLE}/data"

_RES_COLOUR = {
    "R4": tokens.TRACE_BLUE,
    "R3": tokens.TRACE_VERMILLION,
    "R2": tokens.TRACE_GREEN,
    "R1": tokens.TRACE_ORANGE,
}


# ── event / grab helpers (mirror tcnq_alc.py) ──────────────────────────────
def _pump_events(milliseconds: int) -> None:
    loop = QEventLoop()
    QTimer.singleShot(int(milliseconds), loop.quit)
    loop.exec()
    QApplication.processEvents()


def _grab_canvas_agg(canvas, name: str, output_dir: Path) -> Path:
    """Save a drawn matplotlib canvas from its Agg buffer (byte-deterministic)."""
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


def _build_scan_pct(runs):
    return build_example_scan(corpus_root() / _DATA, "HIFI00", runs)


# ══════════════════════════════════════════════════════════════════════════
# 1. Wide µLCR scan (40 K) — the corpus's widest field scan, in the GUI
# ══════════════════════════════════════════════════════════════════════════
class CorannuleneUlcrScanScenario(CorpusScenario):
    name = "corpus_corannulene_ulcr_scan"
    description = (
        "Corannulene 40 K wide µLCR scan: 158 HiFi runs (0.5–3.0 T, the corpus's "
        "widest field scan) reduced to integral asymmetry vs longitudinal field "
        "in the integral-scan view — the strong R3 |ΔM|=1 dip near ~1.53 T is "
        "carved out of the rising LF repolarisation baseline."
    )
    example = EXAMPLE
    size = (1500, 900)

    def build(self) -> QWidget:
        from asymmetry.gui.mainwindow import MainWindow

        window = MainWindow()
        window.resizeDocks([window._dock_data_browser], [340], Qt.Orientation.Horizontal)

        datasets = load_corpus_datasets(
            [f"{_DATA}/HIFI00{run}.nxs" for run in CORANNULENE_WIDE_RUNS[40]]
        )
        with window._data_browser.batch_updates():
            for dataset in datasets:
                window._data_browser.add_dataset(dataset)
        window._data_browser.create_data_group(
            [int(ds.run_number) for ds in datasets],
            name="Corannulene µLCR 40 K — 0.5–3.0 T",
        )
        window._data_browser._table.selectAll()
        _pump_events(250)
        window._plot_workspace.set_active_view("integral_scan")
        _pump_events(150)
        window._alc_fit_panel.build_requested.emit()
        _pump_events(500)
        return window


# ══════════════════════════════════════════════════════════════════════════
# 2. Resonance fit — four Gaussian dips → A_µ vs paper (headline analysis)
# ══════════════════════════════════════════════════════════════════════════
class CorannuleneResonanceFitScenario(CorpusScenario):
    name = "corpus_corannulene_resonance_fit"
    description = (
        "Background-subtracted 40 K Δα µLCR scan with the four |ΔM|=1 Gaussian "
        "dips fitted (R2/R3 as a joint doublet). Resonance fields → hyperfine "
        "couplings A_µ = 190 / 418 / 485 / 667 MHz for R4/R3/R2/R1, reproducing "
        "the paper's 192(11) / 419(10) / 484(20) / 665(15) MHz (Table 1)."
    )
    example = EXAMPLE
    size = (1180, 760)
    requires_fit = True

    def capture(self, ctx) -> Path:  # noqa: D401
        from asymmetry.gui.widgets.mpl_canvas import create_canvas

        _warm_fig, _warm_canvas = create_canvas(layout="tight")
        _warm_canvas.draw()
        _pump_events(60)

        fit = fit_corannulene_resonances(_build_scan_pct(CORANNULENE_WIDE_RUNS[40]))
        x = fit.corrected.x * GAUSS_TO_TESLA
        figure, canvas = create_canvas(layout="tight")
        axes = figure.add_subplot(111)
        axes.errorbar(
            x,
            fit.corrected.value,
            yerr=fit.corrected.error,
            fmt="o",
            ms=3.0,
            lw=0.0,
            elinewidth=0.7,
            color=tokens.PLOT_DATA,
            alpha=0.8,
            label="Δα (40 K)",
        )
        axes.plot(
            fit.field_grid * GAUSS_TO_TESLA,
            fit.curve,
            color=tokens.PLOT_FIT,
            lw=1.8,
            label="4× Gaussian |ΔM|=1 fit",
        )
        axes.axhline(0.0, color=tokens.PLOT_ZERO_LINE, lw=0.8)
        # Mark each fitted resonance field and annotate A_µ vs the paper.
        ymin = float(np.nanmin(fit.corrected.value))
        for name, centre in fit.centres.items():
            br_t = centre * GAUSS_TO_TESLA
            colour = _RES_COLOUR[name]
            axes.axvline(br_t, color=colour, ls=":", lw=1.2)
            axes.annotate(
                f"{name}: {fit.a_mu(centre):.0f} MHz\n(paper {CORANNULENE_PAPER[name][0]})",
                xy=(br_t, ymin * 0.5),
                xytext=(br_t + 0.04, ymin * 1.16),
                ha="left",
                va="top",
                fontsize="small",
                color=colour,
                bbox=dict(boxstyle="round,pad=0.2", fc="white", ec=colour, alpha=0.85),
            )
        axes.set_xlabel("Longitudinal field B (T)")
        axes.set_ylabel("Δα integral asymmetry (%, baseline-subtracted)")
        axes.set_title("Corannulene 40 K µLCR — four muoniated-radical |ΔM|=1 resonances")
        axes.set_xlim(0.5, 3.0)
        axes.set_ylim(ymin * 1.30, max(0.6, -ymin * 0.35))
        axes.legend(loc="upper left", fontsize="small", framealpha=0.92)
        axes.grid(True, color=tokens.PLOT_GRID, linewidth=0.8)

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


# ══════════════════════════════════════════════════════════════════════════
# 3. Temperature comparison — 40 K vs 410 K (molecular dynamics)
# ══════════════════════════════════════════════════════════════════════════
class CorannuleneTemperatureScenario(CorpusScenario):
    name = "corpus_corannulene_temperature"
    description = (
        "Corannulene µLCR vs temperature: 40 K and 410 K background-subtracted "
        "Δα scans overlaid (offset for clarity, paper Fig. 4 style). At 410 K "
        "the low-field R4 and R3 lines narrow sharply (fast molecular rotation / "
        "pre-melting) while R1 and R2 broaden and weaken — the molecular-dynamics "
        "signature."
    )
    example = EXAMPLE
    size = (1180, 760)
    requires_fit = True

    def capture(self, ctx) -> Path:  # noqa: D401
        from asymmetry.gui.widgets.mpl_canvas import create_canvas

        _warm_fig, _warm_canvas = create_canvas(layout="tight")
        _warm_canvas.draw()
        _pump_events(60)

        offset = CORANNULENE_OVERLAY_OFFSET_PERCENT
        figure, canvas = create_canvas(layout="tight")
        axes = figure.add_subplot(111)
        for temp, colour, off in (
            (40, tokens.TRACE_BLUE, offset),
            (410, tokens.TRACE_VERMILLION, 0.0),
        ):
            scan = _build_scan_pct(CORANNULENE_WIDE_RUNS[temp])
            corr = subtract_corannulene_baseline(scan, temp, max_field=CORANNULENE_OVERLAY_MAX_G)
            axes.errorbar(
                corr.x * GAUSS_TO_TESLA,
                corr.value + off,
                yerr=corr.error,
                fmt="o",
                ms=3.0,
                lw=0.0,
                elinewidth=0.6,
                color=colour,
                alpha=0.55,
            )
            axes.plot(
                corr.x * GAUSS_TO_TESLA,
                corr.value + off,
                color=colour,
                lw=1.0,
                alpha=0.9,
                label=f"{temp} K  (Δα offset {off:+.1f}%)",
            )
            axes.axhline(off, color=colour, lw=0.5, ls="--", alpha=0.4)
        for name, (_, br_t) in CORANNULENE_PAPER.items():
            axes.axvline(br_t, color=tokens.TEXT_DIM, ls=":", lw=1.0)
            axes.text(
                br_t, offset + 0.7, name, ha="center", fontsize="small", color=tokens.TEXT_DIM
            )
        axes.set_xlabel("Longitudinal field B (T)")
        axes.set_ylabel("Δα integral asymmetry (%, offset)")
        axes.set_title("Corannulene µLCR 40 K vs 410 K — R4/R3 narrow, R1/R2 broaden on warming")
        axes.set_xlim(0.5, 2.55)
        axes.legend(loc="lower right", fontsize="small", framealpha=0.92)
        axes.grid(True, color=tokens.PLOT_GRID, linewidth=0.8)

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


# ══════════════════════════════════════════════════════════════════════════
# 4. Half recovery in the low-field scans
# ══════════════════════════════════════════════════════════════════════════
class CorannuleneRepolarisationScenario(CorpusScenario):
    name = "corpus_corannulene_repolarisation"
    description = (
        "Normalised integral asymmetry versus longitudinal field at 40 K and 410 K, "
        "with half-recovery fields interpolated between measured points."
    )
    example = EXAMPLE
    size = (1120, 720)

    def capture(self, ctx) -> Path:  # noqa: D401
        from asymmetry.gui.widgets.mpl_canvas import create_canvas

        _warm_fig, _warm_canvas = create_canvas(layout="tight")
        _warm_canvas.draw()
        _pump_events(60)

        figure, canvas = create_canvas(layout="tight")
        axes = figure.add_subplot(111)
        for temperature, colour in ((40, tokens.TRACE_BLUE), (410, tokens.TRACE_VERMILLION)):
            scan = _build_scan_pct(CORANNULENE_LOW_RUNS[temperature])
            recovery, half_field = _normalised_recovery(scan.x, scan.value)
            visible = scan.x > 0.0  # Zero field contributes to the reference outside the log plot.
            axes.plot(
                scan.x[visible],
                recovery[visible],
                "o",
                ms=5.0,
                color=colour,
                label=f"{temperature} K (B½ ≈ {round(half_field, -1):.0f} G)",
            )
            axes.vlines(half_field, 0.0, 0.5, color=colour, ls=":", lw=1.1)
        axes.axhline(0.5, color=tokens.PLOT_ZERO_LINE, lw=0.8, ls="--")
        axes.set_xscale("log")
        axes.set_xlabel("Longitudinal field B (G, log scale)")
        axes.set_ylabel("Normalised integral asymmetry")
        axes.set_title("Half recovery in corannulene")
        axes.set_ylim(-0.05, 1.08)
        axes.legend(loc="upper left", fontsize="small", framealpha=0.92)
        axes.grid(True, which="both", color=tokens.PLOT_GRID, linewidth=0.7)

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


register(CorannuleneUlcrScanScenario())
register(CorannuleneResonanceFitScenario())
register(CorannuleneTemperatureScenario())
register(CorannuleneRepolarisationScenario())

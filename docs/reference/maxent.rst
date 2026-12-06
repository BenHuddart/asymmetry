Maximum entropy reconstruction
==============================

Maximum entropy (MaxEnt) reconstructs the frequency spectrum as the *least
committal* positive distribution consistent with the measured counts: it
maximises the spectral entropy subject to a :math:`\chi^2` constraint against
the data, weighting each bin by its own error [1]_ [2]_. Compared with the FFT
this can resolve sharper lines from short or noisy time windows, at the cost of
an iterative refinement that you drive cycle by cycle and watch converge.

Asymmetry follows the **MULTIMAX lineage** of grouped-count μSR MaxEnt [2]_
[3]_ [4]_: one non-negative frequency spectrum is reconstructed *jointly* from
every
detector group's raw count signal, carrying per-group phases, amplitudes, and
backgrounds through a forward model of the counts. The numerical kernel is a
deterministic entropy-regularised projected-gradient engine that shares
the forward/adjoint contract of the full three-direction Skilling–Bryan search
[1]_ without implementing that search itself; it is available from both
the core Python API and the desktop GUI. A reduced asymmetry curve is not an
input to this implementation: it does not retain the separate detector-group
signals and count-domain errors required by the forward model.

.. _maxent-caution:

.. caution::

   **A MaxEnt spectrum is an estimate, not a measurement — do not over-read
   its line shapes or amplitudes.** Because the reconstruction chooses the
   maximum-entropy distribution consistent with the data, the recovered
   peak heights, widths, and the exact shape of a broad distribution depend on
   the estimator and its settings (spectrum points, cycle count, prior level,
   frequency window). Two runs to different cycle counts can give visibly
   different lines. Read a MaxEnt spectrum for **the number and rough positions
   of the lines and the qualitative shape of a field distribution**; when you
   need a calibrated amplitude, width, or field, fit the spectrum
   (:doc:`frequency_domain_fitting`) or fit the time domain directly. The
   time-domain reconstruction overlay (see `Reading the reconstruction
   overlay`_) is the check that the spectrum is consistent with the data, not a
   guarantee that its amplitudes are unique.

.. _maxent-formulation:

Mathematical formulation
------------------------

Each selected detector group :math:`g` supplies a lifetime-corrected count
trace :math:`s_g(t_i) = N_g(t_i)\,e^{t_i/\tau_\mu}` with propagated counting
uncertainty :math:`\sigma_{s,g}(t_i) = \sqrt{v_g(t_i)}\,e^{t_i/\tau_\mu}`,
where :math:`v_g(t_i)` is the binned count variance after any applied deadtime
and background corrections (including shared background uncertainty and
estimation-window overlap via
:func:`~asymmetry.core.transform.fb_counts.linear_combination_variance`;
when no explicit per-bin variance is carried, :math:`v_g(t_i)` is floored at
:math:`1`). In the uncorrected raw-Poisson special case (and in
:func:`~asymmetry.core.maxent.engine.maxent_from_counts`),
:math:`v_g(t_i) = \max(N_g(t_i), 1)` and
:math:`\sigma_{s,g}(t_i) = \sqrt{\max(N_g(t_i), 1)}\,e^{t_i/\tau_\mu}`
(i.e. :math:`\sqrt{N_g(t_i)}\,e^{t_i/\tau_\mu}` for occupied bins). In general
mode, Asymmetry normalises each group independently by its inverse-variance
weighted baseline,

.. math::

   \bar{s}_g = \frac{\sum_i s_g(t_i)/\sigma_{s,g}(t_i)^2}
                    {\sum_i 1/\sigma_{s,g}(t_i)^2},
   \qquad
   y_g(t_i) = \frac{s_g(t_i)}{\bar{s}_g} - 1,
   \qquad
   \sigma_g(t_i) = \frac{\sigma_{s,g}(t_i)}{|\bar{s}_g|},

inflating :math:`\sigma_g(t_i)` by :math:`10^8` inside an interior de-weight
window so those bins remain on the time grid while carrying negligible weight.

In ZF/LF mode (``mode="zf_lf"``), forward and backward detectors observe
opposite signs of the same muon-spin polarisation with relative count
efficiency :math:`\alpha = N_{0,F}/N_{0,B}` [9]_. Assuming equal forward and
backward analysing powers (:math:`\beta = A_{0,B}/A_{0,F} = 1`), the
expected counts follow
:math:`N_F(t_i) = \alpha N_{0,B}\,e^{-t_i/\tau_\mu}[1 + A_0 P(t_i)]` and
:math:`N_B(t_i) = N_{0,B}\,e^{-t_i/\tau_\mu}[1 - A_0 P(t_i)]`, so the
lifetime-corrected traces satisfy
:math:`s_F(t_i) = \alpha N_{0,B}[1 + A_0 P(t_i)]` and
:math:`s_B(t_i) = N_{0,B}[1 - A_0 P(t_i)]`. Distinct from the general
MULTIMAX multi-group formulation [2]_ [3]_ [4]_, Asymmetry maps this two-group
ZF/LF count model onto the fractional-residual forward map below using a joint
polarisation-cancelling baseline estimator on matched non-excluded physical
time bins :math:`t_i`:

.. math::

   u_i = \frac{1}{2}\!\left(\frac{s_F(t_i)}{\alpha} + s_B(t_i)\right),
   \qquad
   w_i = \exp\!\left(-\frac{t_i - t_{\mathrm{ref}}}{\tau_\mu}\right),
   \qquad
   \hat{N}_{0,B} = \frac{\sum_i w_i u_i}{\sum_i w_i},

where :math:`t_{\mathrm{ref}} = \min_i t_i` and the sum runs over valid
forward/backward bin pairs whose physical times match (within :math:`10^{-9}`
μs, one-to-one) outside any interior de-weight window. Weighting by the
model-based muon-decay exposure :math:`w_i` equals
:math:`\tfrac{1}{2}\sum_i (N_F(t_i)/\alpha + N_B(t_i)) / \sum_i e^{-t_i/\tau_\mu}`
in raw count space, which avoids observed-count Neyman downward bias in sparse
Poisson data while preserving non-zero static tails (:math:`\bar{P} \neq 0`,
such as an isotropic static Kubo–Toyabe :math:`1/3` tail or longitudinal-field
repolarisation). Setting :math:`\bar{s}_F = \alpha\hat{N}_{0,B}` and
:math:`\bar{s}_B = \hat{N}_{0,B}` in the normalisation equations above maps
ideal counts to :math:`y_F(t_i) = +A_0 P(t_i)` and
:math:`y_B(t_i) = -A_0 P(t_i)` with
:math:`\sigma_F(t_i) = \sigma_{s,F}(t_i)/(\alpha\hat{N}_{0,B})` and
:math:`\sigma_B(t_i) = \sigma_{s,B}(t_i)/\hat{N}_{0,B}`. Preserving non-zero
static tails requires an independently calibrated :math:`\alpha` (for example
from a weak transverse-field calibration run); when :math:`\alpha` comes from
a same-run count ratio (``per_run_estimate``), the ratio absorbs the static
tail and exported headers note this provenance explicitly. Reconstructing the
resulting :math:`\nu = 0` longitudinal line in the spectrum also requires a
frequency window that includes :math:`0` MHz (automatic on zero-field and
low-field runs with :math:`B \le` ``window_half_width_gauss``, or by turning
off **Auto window from field** and setting **Min frequency (MHz)** to ``0`` at
higher longitudinal fields). Pairs with mismatched time-bin widths, no
overlapping non-excluded valid time bins, non-positive unpolarised baselines,
or calibrated analysing-power imbalance (:math:`\beta \neq 1`) raise an error
rather than falling back silently; use **General (multi-group)** mode when
:math:`\beta \neq 1`.

A single non-negative spectrum :math:`f_k \ge 10^{-15}` on the uniform
frequency grid :math:`\{\nu_k\}_{k=1}^{M}` (MHz) predicts every group's
normalised signal through the grouped-count forward map (``opus``),

.. math::

   \hat{y}_g(t_i) = a_g \sum_{k=1}^{M} R(\nu_k)\,
   \cos\!\bigl(2\pi\nu_k t_i + \phi_g - \delta(\nu_k)\bigr)\,f_k + b_g,

where :math:`a_g`, :math:`\phi_g` (converted from degrees to radians), and
:math:`b_g` are the group's amplitude, phase, and constant offset, and
:math:`(R(\nu_k), \delta(\nu_k))` is the pulsed-beam transfer response
(:math:`R = 1`, :math:`\delta = 0` when pulse shaping is ignored; see
:ref:`maxent-pulse-response`). The joint data misfit across all included groups
and good bins is

.. math::

   \chi^2 = \sum_g \sum_i \left(\frac{y_g(t_i) - \hat{y}_g(t_i)}{\sigma_g(t_i)}\right)^2,

and the reported Shannon–Jaynes cross-entropy relative to the uniform prior
level :math:`m` (``default_level``) [1]_ [8]_ is

.. math::

   S(f) = -\sum_{k=1}^{M} f_k \ln\!\left(\frac{f_k}{m}\right),

subject to unit-area normalisation :math:`\int_{\nu_{\min}}^{\nu_{\max}}
f(\nu)\,\mathrm{d}\nu = 1` evaluated by the trapezoidal rule. Because ``opus``
sums the unit-area density :math:`f_k` (:math:`\mathrm{MHz}^{-1}`) directly
without multiplying by the grid spacing :math:`\Delta\nu`, a coherent line
carries discrete sum :math:`\sim 1/\Delta\nu` and the fitted nuisance amplitude
scales as :math:`a_g \approx A_{\mathrm{osc}}\,\Delta\nu` rather than the
fractional asymmetry :math:`A_{\mathrm{osc}}` directly (motivating the
:math:`10^{-6}` lower bound on :math:`a_g` below).

.. dropdown:: Update rule and contrast with Skilling–Bryan

   Classical μSR MaxEnt implementations [2]_ [4]_ optimise
   :math:`\alpha S(f) - \tfrac{1}{2}\chi^2(f)` using the Skilling–Bryan [1]_
   [8]_ three- (or four-) dimensional quadratic subspace Newton step, solving
   for the Lagrange multiplier :math:`\alpha` to hit
   :math:`\chi^2 = N_{\mathrm{obs}}`.

   Asymmetry's engine instead alternates per-cycle nuisance updates with a
   deterministic **multiplicative projected-gradient** inner loop. Each outer
   cycle first updates whichever nuisance parameters are enabled (all default
   on). In general mode, each group is refitted independently by
   :math:`1/\sigma_g`-whitened linear least squares: **Fit amplitudes**
   (``fit_amplitudes``) updates :math:`a_g` (clipped to :math:`[10^{-6}, 100]`),
   and whenever **either** **Fit backgrounds** (``fit_backgrounds``) **or**
   **Fit constant background** (``fit_constant_background``) is enabled,
   :math:`b_g` is refitted in the same regression — **both** controls must be
   turned off to freeze the background offset. In ZF/LF mode, because
   :math:`\alpha` is already removed by the joint baseline normalisation, both
   groups enter a single joint :math:`1/\sigma`-whitened linear least-squares
   regression enforcing equal fractional amplitude :math:`a_F = a_B = a`
   (clipped to :math:`[10^{-6}, 100]`) when **Fit amplitudes** is enabled
   and/or equal fractional offset :math:`b_F = b_B = b` when either background
   toggle is enabled. If the shared amplitude hits a bound while background
   fitting is enabled, the shared offset is refitted at the clamped amplitude
   so the constrained optimum :math:`\partial\chi^2/\partial b = 0` holds; a
   singular or non-finite solve raises an error rather than retaining stale
   nuisance parameters. When **Fit phases** (``fit_phases``) is enabled in
   general mode, each group phase is refined on a nine-point :math:`\pm 4^\circ`
   grid around the current angle (ZF/LF pins phases to :math:`0^\circ`/180°).
   Any disabled parameter (including a background offset with both background
   toggles off) is held fixed at each group's current value. It then runs
   ``inner_iterations`` (default 12) multiplicative steps using the exact
   transpose (``tropus``) negative-half-gradient of :math:`\chi^2`,

   .. math::

      g_k = -\frac{1}{2}\frac{\partial \chi^2}{\partial f_k}
          = R(\nu_k)\sum_g a_g \sum_i
            \cos\!\bigl(2\pi\nu_k t_i + \phi_g - \delta(\nu_k)\bigr)\,
            \frac{y_g(t_i) - \hat{y}_g(t_i)}{\sigma_g(t_i)^2},

   combined with the entropic direction :math:`-\ln(f_k/m)` (omitting the
   constant :math:`-1` of :math:`\partial S/\partial f_k = -\ln(f_k/m) - 1`):

   .. math::

      p = \min\!\left(1,\, \frac{\chi^2}{N_{\mathrm{obs}}\,(\chi^2/N)_{\mathrm{target}}}\right),
      \qquad
      d_k = g_k + 0.02\,p\,\bigl(-\ln(f_k / m)\bigr),

   .. math::

      \eta = \frac{0.15}{\max_k |d_k|},
      \qquad
      \tilde{f}_k = f_k\,\exp\!\bigl(\operatorname{clip}(\eta\,d_k, -0.5, 0.5)\bigr),
      \qquad
      f_k^{(n+1)} = \max\!\left(\frac{\tilde{f}_k}{\int_{\nu_{\min}}^{\nu_{\max}} \tilde{f}(\nu)\,\mathrm{d}\nu},\, 10^{-15}\right).

   Because the coupling :math:`0.02\,p`, step cap :math:`\pm 0.5`, and
   unit-area projection are fixed rather than driven by a Skilling–Bryan
   curvature solve, convergence depends on cycle count and stops early after
   six warm-up cycles once :math:`\chi^2` changes by less than :math:`0.5\%` or
   rises (a non-finite :math:`\chi^2` aborts immediately on any cycle).

GUI workflow
------------

Select the run in **F-B asymmetry**, then click **MaxEnt** in the toolbar's
**Frequency domain** section. The inspector shows the **MaxEnt** controls even
when you switch directly from **Fit**. Click **FFT** to show the **Fourier**
controls, or **F-B asymmetry** to return to the time-domain inspector.

The panel groups its controls as follows:

* **Groups** table — include each detector group and set its per-group phase.
* **Spectrum** — number of spectrum points and the default level (the flat
  prior the reconstruction starts from).
* **Window** — ``Auto window from field`` (derive the frequency window from the
  applied field), ``Half width (G)``, or an explicit ``Min`` and ``Max``
  frequency.
* **Time** — ``Auto workload steering`` (size unset workload settings to the
  run — see below), ``Start`` / ``End`` (μs) of the fitted window, and a
  ``Binning`` factor.
* **Cycle Refinement** — ``Inner iterations``; ``χ² target / N``; toggles to
  ``Fit phases`` / ``amplitudes`` / ``backgrounds`` / ``constant background``;
  ``Seed phases from data`` (estimate each group's starting phase from the
  data rather than the Groups table — see below); and ``Use existing deadtime
  correction``.

The run controls sit in a footer pinned to the bottom of the panel, so they
stay reachable however far the settings above are scrolled:

* The **+1**, **+5**, and **+25** buttons set the maximum number of additional
  outer cycles. **Converge** requests a larger cycle budget with the same stop
  checks. **Restart** discards the current state. **Cancel** stops a running
  calculation.
* **Apply to selection** copies the current configuration to the other selected
  runs.
* A **Progress** bar shows the cycle in progress. The **Diagnostics** line
  reports the retained ``Cycle``, with its ``χ²``, ``TEST``, and ``entropy``.

After the first six cycles, a relative χ² change within 0.5% gives the status
**MaxEnt for run R stopped at the χ² plateau (cycle N).** A larger rise after
the warm-up, or a non-finite χ² at any cycle, gives
**MaxEnt diverged for run R at cycle N.** At that stop, the software keeps
the finite iterate with the smaller χ² from the attempted cycle and the
immediately preceding state. If the attempted cycle is rejected, the message
adds **Retained cycle K.** The spectrum, fitted group parameters, χ², and
time-domain reconstruction all use the retained cycle. The saved result
metadata records the stop reason, attempted cycle, and χ² values for the
preceding state and the attempt. When the attempted χ² is non-finite, the record
stores its name (such as ``inf`` or ``nan``).

.. important::

   After changing **any** configuration — the frequency window, spectrum
   points, time window, binning, or the fit toggles — click **Restart** before
   running more cycles. Continuing into a stale state fails with *"MaxEnt state
   is incompatible with the current configuration."* Restart discards the
   resumable state so the next cycle button rebuilds it from the new settings.

Engine API
----------

.. code-block:: python

   from asymmetry.core.io import load
   from asymmetry.core.maxent import maxent, MaxEntConfig

   dataset = load("data.nxs")

   config = MaxEntConfig(
       n_spectrum_points=2048,
       f_min_mhz=0.0,
       f_max_mhz=5.0,
       t_min_us=0.1,
       t_max_us=8.0,
   )
   result = maxent(dataset.run, config, cycles=10)

   import matplotlib.pyplot as plt
   plt.plot(result.frequencies_mhz, result.spectrum)
   plt.xlabel(r"$\nu$ (MHz)")
   plt.ylabel("MaxEnt amplitude")
   plt.show()

.. warning::

   **Pass** ``dataset.run``\ **, not the dataset.** ``maxent()`` operates on a
   :class:`~asymmetry.core.data.dataset.Run` — the raw-histogram object — *not* on the
   :class:`~asymmetry.core.data.dataset.MuonDataset` that ``load()`` returns.
   The dataset exposes the required ``Run`` as its ``.run`` attribute, so the
   call is ``maxent(dataset.run, config)``. Passing the ``MuonDataset`` itself
   raises a ``TypeError`` that names the fix (*"MaxEnt expects a Run … pass the
   dataset's .run"*).

.. warning::

   **This implementation requires grouped detector counts.** Its forward
   model carries a phase, amplitude, background and count-domain errors for
   each detector group. A reduced asymmetry curve does not retain those
   separate signals. For an asymmetry curve, use the FFT
   (:ref:`fft-arrays-without-a-dataset`) or a frequency-domain fit
   (:doc:`frequency_domain_fitting`).

   If you have **counts but no** ``Run`` to carry them — a re-grouped detector
   sum, a simulation, counts reconstructed from an export — use
   :func:`~asymmetry.core.maxent.engine.maxent_from_counts`
   (`Reconstructing from count arrays`_), which shares ``maxent``'s entire
   implementation.

.. warning::

   ``MaxEntConfig`` is a dataclass whose **first** positional field is
   ``n_spectrum_points`` — *not* ``f_min_mhz``. Always construct it with
   **keyword arguments**. A positional call such as ``MaxEntConfig(0.0, 5.0)``
   silently misconfigures the run, binding your intended frequency bounds to
   the wrong fields rather than raising an error. The time-window fields are
   ``t_min_us`` / ``t_max_us`` (microseconds), not ``t_min`` / ``t_max``.

``maxent(run, config, *, cycles=None, state=None, ...)`` returns a
``MaxEntResult`` with:

* ``frequencies_mhz`` — the frequency grid (MHz)
* ``spectrum`` — the reconstructed amplitudes on that grid
* ``diagnostics`` — metrics for accepted cycles (``chi2``, ``entropy``,
  ``test``, ``sconv``, and the fitted phases/amplitudes/backgrounds)
* ``state`` — a resumable state object whose ``cycle`` is the retained cycle
* ``stopping_cycle`` — the last attempted cycle
* ``stop_reason`` — ``"max_cycles"``, ``"plateau"``, or ``"diverged"``

A result with ``"plateau"`` has ``early_stopped=True`` and ``converged=False``.
``result.metadata["maxent_chi2"]`` reports the retained iterate's χ². The
exported spectrum and run log include the retained cycle, stopping cycle,
and stop reason. When a stop condition is reached, both exports include the
preceding and attempted χ². A signed relative change is reported when both
values are finite and the preceding χ² is positive.

``cycles`` sets how many outer refinement cycles to run. When ``cycles=None``
(the default) the engine runs ``config.outer_cycles`` cycles (``10`` by
default). Each call returns a usable spectrum; pass the returned ``result.state``
back in via ``state=`` to add further cycles incrementally rather than starting
over. Reusing a ``state`` after changing the configuration raises
``ValueError`` (``"MaxEnt state is incompatible with the current
configuration; restart."``) — build a fresh state for the new settings.

.. _maxent-from-counts:

Reconstructing from count arrays
--------------------------------

``maxent_from_counts`` is the entry point for counts that are not inside a
``Run``:

.. code-block:: python

   from asymmetry.core.maxent import MaxEntConfig, maxent_from_counts

   result = maxent_from_counts(
       {1: forward_counts, 2: backward_counts, 3: up_counts, 4: down_counts},
       MaxEntConfig(n_spectrum_points=2048, f_min_mhz=0.0, f_max_mhz=5.0),
       bin_width_us=0.016,
       t0_bin=310,
       field_gauss=200.0,
       cycles=10,
   )

``counts`` is a mapping ``{group_id: counts}`` or a plain sequence of arrays
(numbered ``1…n`` in order); every group must share one time axis. The keyword
arguments are exactly the count-domain calibration the algorithm cannot infer
from the arrays:

* ``bin_width_us`` — required; the counts alone carry no time axis.
* ``t0_bin`` — index of :math:`t = 0` within the supplied arrays (fractional
  values allowed); the axis is ``(bin − t0_bin) · bin_width_us``.
* ``field_gauss`` — used only for the field-centred automatic window and the
  binning auto-steer, exactly as ``run.metadata["field"]`` is on the ``Run``
  path.
* ``alpha`` — used only in ``mode="zf_lf"``. Without run metadata to designate
  the pair, **the order of** ``counts`` **decides**: the first group is forward
  (pinned to 0°), the second backward (180°).
* ``group_names``, ``run_number`` — labels only.

Everything else stays in ``MaxEntConfig`` — spectrum points, frequency window,
time window and exclusions, cycles and inner iterations, prior level, mode,
pulse shape, binning, backend — because that object is already the algorithm's
configuration and duplicating it here would only let the two drift.

These are **counts**, not an asymmetry: values must be finite and
non-negative, and the Poisson :math:`\sigma = \sqrt{N}` (floored at one count)
is derived from them. There is deliberately no way to supply your own errors —
a :math:`\sigma` that is not the counting error breaks the algorithm's premise.
Passing an asymmetry curve is caught by the non-negativity guard with a message
saying so.

``maxent_from_counts`` and ``maxent`` share one implementation: both build a
``MaxEntInput`` through the same core and run the same cycle loop, so the same
counts give the same spectrum, pinned bit for bit by test.

.. _maxent-gpu-acceleration:

GPU acceleration (optional)
----------------------------

MaxEnt's inner loop regenerates and projects through the time–frequency design
matrix every outer cycle, and that cost grows with both the time-bin count and
the spectrum resolution — a large joint reconstruction (many detector groups,
a fine frequency grid, an unbinned time window) can take a while on the CPU.
For a published release (see :doc:`/getting_started/installation`),
installing the optional ``gpu`` extra lets the same kernels run on an NVIDIA
GPU through `CuPy <https://cupy.dev/>`_:

.. code-block:: bash

   python -m pip install "asymmetry[gpu]"

This installs the CUDA-13 wheel (``cupy-cuda13x``); on a CUDA-12 system,
install Asymmetry without ``gpu`` and select ``cupy-cuda12x[ctk]>=13.0``
instead. Choose one CUDA variant; do not install both CuPy distributions.
See :ref:`external-programs-and-runtimes` for the commands and
`CuPy's installation guide <https://docs.cupy.dev/en/stable/install.html>`__
for hardware and driver requirements. CuPy is imported lazily on first use,
so the core package stays importable with no GPU, no CuPy, and no CUDA driver
present.

Select the backend with the ``backend`` field on ``MaxEntConfig``:

.. code-block:: python

   config = MaxEntConfig(
       n_spectrum_points=2048,
       f_max_mhz=5.0,
       t_min_us=0.1,
       t_max_us=8.0,
       backend="cuda",
   )
   result = maxent(dataset.run, config, cycles=10)

* ``"numpy"`` (the default) runs on the CPU.
* ``"cuda"`` requires a working GPU: if CuPy is missing or no CUDA device is
  found, ``maxent()`` raises ``MaxEntBackendError`` naming the ``gpu`` extra
  and the driver requirement.
* ``"auto"`` prefers CUDA but falls back to ``"numpy"`` silently when it is
  unavailable, so the same script runs unmodified on a workstation with a GPU
  and on a laptop or CI runner without one.

.. dropdown:: Precision, state portability, and benchmark notes

   Everything on the GPU runs in float64 — there is no float32 path — so the
   reconstructed spectrum agrees with the CPU result to solver tolerance. It is
   not bit-for-bit identical, because a GPU reduction sums the same terms in a
   different order. The backend is not part of a state's identity, so a state
   produced with one backend resumes cleanly under another; switching
   ``backend`` between calls is safe and never invalidates a resumable state.

   The speed-up scales with problem size: on an RTX 3080, the projection kernels
   measured roughly 160× faster than NumPy at a large workload (16384 time bins
   by :math:`2^{20}` spectrum points). At the smaller, interactive scale typical
   of the GUI's default settings, the CPU path is already fast, which is why the
   GUI does not expose this option. The ``backend`` field is scripting-API only:
   a MaxEnt recompute driven from the GUI always runs the CPU backend and records
   ``backend: "numpy"`` in the stored recipe. A recipe authored with ``"cuda"`` or
   ``"auto"`` through the scripting API therefore keeps that setting only until a
   GUI recompute overwrites it — the recipe faithfully records what produced the
   stored spectrum.

Phase seeding
-------------

A joint multi-group reconstruction needs each group's phase to be roughly
right before the cycles begin: the per-cycle phase refinement only moves ±4°
per cycle, so it can never reach the large geometric offsets real detector
rings carry (MUSR's quadrant groups sit ~90° apart, HiFi's octants ~45°). A
group started far off phase either poisons χ² or fits its amplitude to zero
and drops out of the reconstruction.

With ``Seed phases from data`` ticked (the default), the engine estimates
every group's starting phase from the data itself — a weighted lock-in at the
strongest line inside the frequency window — and the Groups table is only a
fallback for groups with no coherent signal there. Untick it to seed from the
table instead; hand-editing a phase in the Groups table, or clicking **Use
fitted phases**, unticks it for you so the values you set actually drive the
next reconstruction.

Workload steering and the large-calculation warning
----------------------------------------------------

Raw high-resolution data can make an unsteered reconstruction enormous: a
HiFi/HAL ``.mdu`` run arrives with ~0.02 ns bins (≈390 000 time points and a
20 GHz bandwidth), far beyond what any windowed reconstruction needs. With
``Auto workload steering`` ticked (the default), settings you leave unset are
sized to the run automatically, while explicit values you type always win.

.. dropdown:: Auto-steering point budgets and large-calculation warnings

   When ``Auto workload steering`` is enabled, unset controls are sized as
   follows:

   * a ``Binning`` left at 1 is raised until the post-binning Nyquist frequency
     still clears the top of the frequency window with a comfortable margin
     (this only applies when the window is known up front — from the applied
     field or explicit bounds — never on a zero-field run whose window is found
     from the data);
   * an empty ``End`` time is capped on very large runs so the grid stays within
     a fixed per-group point budget, trimming the statistically weakest
     late-time tail first;
   * the scripting API's default spectrum length stops growing with the raw bin
     count (the GUI always uses the explicit ``Spectrum points`` value).

   Explicit values always win — steering never overrides a field you set. The
   result records what was steered in its metadata (``auto_steer_applied``), and
   the scripting API exposes the resolver directly as
   ``resolve_maxent_auto_steering(run, config)``.

   Configurations that remain very large trigger the **Large MaxEnt calculation**
   warning before launch, with a **Proceed anyway** / **Cancel** choice. In a
   headless session (offscreen/minimal platform — CI, screenshot scenarios,
   scripted driving) there is no user to dismiss a modal dialog, so the warning
   is written to the log panel and the calculation proceeds; setting the
   ``ASYMMETRY_SUPPRESS_WORKLOAD_WARNING`` environment variable does the same for
   scripted runs that drive a visible window.

Seeding a clean reconstruction
--------------------------------

MaxEnt rewards a tightly scoped problem. To resolve a clean precession line:

* **Narrow the frequency window.** Uncheck ``Auto window from field`` and set a
  ``Max frequency`` just above the line you expect, so the reconstruction does
  not spend amplitude on empty high-frequency bins.
* **Set a sensible time window.** Start after t\ :sub:`0` and end where the
  signal has decayed into noise.
* **Keep the spectrum points and cycle count modest.** Fewer points and fewer
  cycles are usually enough to bring a single line out; reach for more only
  when a feature is genuinely unresolved.
* **Watch the Diagnostics line.** The ``χ²`` should fall toward the target and
  settle. If it stops improving — or starts climbing again under continued
  refinement — the fit is over-iterating; **Restart** and run fewer cycles
  (or with fewer spectrum points) rather than pushing it further.

.. _cds-shallow-donor:

Finding shallow-muonium satellites in CdS
-----------------------------------------

Does shallow muonium produce a pair of side peaks in CdS, and what
happens to them when the donor ionises? Compare the 100 G transverse-field EMU runs 20721
(logged 5.175 K) and 20729 (50 K) from the
:ref:`Rigi school data <rigi-school-data>`. At low temperature a muon can bind
an electron to form shallow neutral muonium (Mu\ :sup:`0`). Its weak hyperfine
interaction produces a pair of precession frequencies that flank the separate
diamagnetic Mu\ :sup:`+` Larmor line. The warm run provides a control with one
dominant line as shallow muonium ionises. [5]_ [6]_

Gil *et al.* measured an inner-pair spacing of 0.214(5) MHz and an outer-pair
spacing of 0.335(7) MHz in the Fourier spectrum of a CdS crystal at 2.1 K,
with 10 mT along the crystal's hexagonal axis. The two spacings reflect
different orientations of the same anisotropic hyperfine interaction. The
dotted lines in the example use their reported 1.38 MHz Larmor frequency plus
and minus half their inner-pair spacing. [5]_

.. figure:: /_generated/corpus_screenshots/corpus_cds_maxent_triplet.png
   :alt: CdS cold and warm spectra in grouped FFT and MaxEnt, with dotted
      literature guides and circles at prominent grid maxima. The cold
      spectra have side peaks around the central line. The warm spectra have
      one dominant line. The bottom panels show both groups' weighted MaxEnt
      residuals, with the largest departures early in the cold run.
   :width: 100%

   Matched spectra and MaxEnt residuals for the two CdS runs at 100 G. Each
   spectrum is scaled to its maximum in the plotted band. Circles mark grid
   maxima with prominence at least 20% of that maximum, keeping the taller
   peak when maxima are less than 0.03 MHz apart. Dotted lines are fixed
   literature guides. The residual panels report χ²/N with *N* equal to the
   number of included observations. Both runs show excess residual scatter,
   and the cold run has larger, structured deviations at early times.

The figure uses the Python API with the standard EMU forward/backward
groups for both runs. Use ``maxent`` from ``asymmetry.core.maxent`` for the
spectra, then pass each result's ``maxent_input`` and ``state`` to
``reconstruct_group_signals`` to obtain the per-group weighted residuals.

* The grouped FFT uses ``compute_average_group_spectrum`` with
  ``display="(Power)^1/2"``, ``subtract_average_signal=True``, a Lorentzian
  filter starting at 0 μs with τ = 6 μs, and a zero-pad factor of 4. The API
  explicitly selects 0–31 μs. With no filter, the cold spectrum retains side
  structure over 0–12 μs and 0–18 μs, although the maxima shift. At 31 μs
  without a filter, the noisy late bins have more influence and obscure the
  pattern. The warm FFT has weaker side structure on the shorter windows.
* The MaxEnt reconstruction uses 0.9–1.9 MHz, 128 spectrum points, the
  good-bin time range, and time binning by a factor of 4. Each run starts
  fresh with a single ``maxent(..., cycles=20)`` call. The engine can stop
  before 20 cycles. Repeating the calculation with 0.85–1.95 MHz at 128
  points or 0.9–1.9 MHz at 96 points retains three prominent regions in the
  cold spectrum and one dominant peak in the warm spectrum. The individual
  maxima and subsidiary lobes vary, and the residual structure persists.

Use the desktop controls to inspect these runs interactively.

#. Select EMU 20721 and 20729 in the Data Browser and open **FFT**.
   Choose **Grouped average**, **(Power)^1/2**, and **Lorentzian**. Set **Filter start (µs)** to 0, **Filter τ (µs)** to 6,
   and **Zero-pad factor** to 4, and enable **Subtract average signal**.
   Click **Compute FFT (2 runs)**. The **Fit range** in **Single** sets the requested
   window, and the sparse-count cutoff caps it at about 10.23 μs for both
   runs with the school files' default timing. Use the grouped FFT API to
   reproduce the longer windows in the figure and the sensitivity check.
#. Open **MaxEnt** with the cold run active and both runs selected. Untick
   **Auto window from field** and enter 0.9 and 1.9 in **Min frequency (MHz)**
   and **Max frequency (MHz)**. Use **Binning** 4 and **Spectrum points**
   128. Include both detector groups. Leave **Start (µs)** and **End (µs)**
   blank to use the available good bins. Leave **De-weight from (µs)** and
   **De-weight to (µs)** blank to retain the default count-error weights
   throughout the time window.
#. Start each run from a fresh state. Click **+25** once for the cold run.
   With both runs still selected and the cold run active, click **Apply to
   selection** to copy the computed run's settings. Activate the warm run and
   click **+25** once. Read the stop reason and retained cycle in each
   status message. Another cycle-button press resumes from the retained
   spectrum and group parameters.
#. Tick **Show time-domain reconstruction** and inspect both groups. The
   residual strip shows :math:`(d-m)/\sigma`. Look for oscillations or
   excursions over several bins. In the figure, the early cold residuals
   are structured, and the warm run also has larger excursions near the
   ends of the record. See `Reading the reconstruction overlay`_ for how
   to view the residuals by group. Use **Restart** after changing the
   window or grid for a sensitivity check.

On the 31 μs FFT the unpadded grid spacing is about 32 kHz, and a zero-pad
factor of 4 samples it about every 8 kHz. The MaxEnt grid in the figure is
also spaced by about 8 kHz. These increments describe where the spectra are
sampled. The usable signal duration, time weighting, and noise affect whether
neighbouring lines can be distinguished.

The cold–warm contrast supports a qualitative identification of the satellite
pair. The settings sensitivity and structured residuals limit what can be
inferred from its grid maxima. To report a splitting, fit justified line
components and give the run, time range, model assumptions, and uncertainty.
For fitted satellite centres, propagate their covariance to their difference.
For an equal-spacing :ref:`time-domain fit <affine-ties>`, report twice the
fitted half-splitting and twice its standard error. A frequency-domain fit
requires the uncertainty checks in :doc:`frequency_domain_fitting`.

Reading the reconstruction overlay
------------------------------------

The spectrum is what MaxEnt is *for*, but the **time-domain reconstruction** is
how you check it. MaxEnt works by forward-modelling the raw counts: it asks what
each detector group's signal would look like if the data really came from the
current spectrum, and adjusts the spectrum until those model signals match the
measurements. The reconstruction overlay shows that comparison directly — the
measured signal and the model the spectrum predicts, group by group, in time.

After a run, tick **Show time-domain reconstruction** in the MaxEnt panel. The
plot workspace switches to a stacked view: one panel per detector group with the
data and the reconstructed model on the same axes, and a residuals strip beneath
showing the weighted residual :math:`(d-m)/\sigma`. The χ² printed above the
plot is the same number the Diagnostics line reports — it is computed from these
very residuals, so the overlay and the convergence figure can never disagree.

Tick **Combine groups on one axis** to overlay every group's data and model on a
single colour-coded panel above one shared residuals strip, instead of the
per-group stack. The combined view is the quicker read when you only want to see
whether the whole fit holds together; the per-group stack is better for tracing
left-over structure to a particular detector. Both report the same total χ².
In both layouts the heading names the source run and counts the detector
groups, for example ``MaxEnt reconstruction — run 7301 · 2 detector groups``.
A single group is labelled ``1 detector group``. Selecting another run switches
the overlay to that run's cached reconstruction. If the run has none, the
workspace returns to the last available time-domain data view. When a Data
Browser group header is selected, the MaxEnt panel and reconstruction use the
current run if it belongs to the group, or the first run in that group.
With **Overlay** off, MaxEnt uses the same representative run as
**F-B asymmetry** for an ungrouped multi-run selection. Selecting **FFT**
returns to the Fourier spectrum heading.

.. image:: /_generated/screenshots/maxent_time_reconstruction.png
   :alt: Combined MaxEnt time-domain reconstruction with the source run and two detector groups in the heading.
   :width: 100%

This is the strongest single check of fit quality:

* **A good fit** sits on the data with residuals scattered evenly around zero
  and no left-over oscillation — the model has captured the precession.
* **Left-over structure in the residuals** (a coherent wiggle, a slow drift)
  means the spectrum is missing a line, has put it at the wrong frequency, or
  has the wrong phase for that group. Widen or re-centre the frequency window,
  re-seed the phases, and run again.
* **Residuals that blow up at early or late times** point at the time window or
  an instrumental artefact (deadtime at short times on a pulsed source; noise at
  long times) rather than at the spectrum itself.

The reconstruction uses the retained spectrum and group parameters.
The project stores the recipe for regenerating that iterate at its exact
cycle count. Regeneration attaches the recorded stop to a matching retained
spectrum. Other replays keep the recorded diagnostics separate from the
regenerated spectrum's diagnostics. Reopen the spectrum and run a cycle to
refresh the overlay in the desktop. If it cannot be generated, the status includes
**Time-domain reconstruction unavailable.** Untick the box or click the
**MaxEnt** domain button to return to the spectrum.

.. _maxent-pulse-response:

Pulsed sources: the pulse-shape response
----------------------------------------

At a pulsed source (ISIS) the muons arrive spread over a finite pulse of order
tens of nanoseconds, so a precession signal that oscillates fast compared with
the pulse is averaged across the spread of arrival times and its amplitude is
suppressed. Above roughly 5 MHz this distorts the recovered spectrum: a real
line at high frequency comes out with too little weight. Continuous sources
(PSI, TRIUMF) do not have this limit, so the correction is off by default.

The **Pulse shape** controls fold the instrument response into the forward
model, where it belongs — MaxEnt then reconstructs the *true* spectral weight
rather than the attenuated one. Choose:

* **Ignore** — the identity response; available for any source.
* **Single pulse** — one proton pulse of the given **Half-width** (μs).
* **Double pulse** — the ISIS double-pulse structure, with the **Separation**
  (μs) between the two pulses.

The response is a normalised parabolic proton pulse convolved with causal
pion decay [9]_. **Half-width (µs):** names the support half-width :math:`w`,
with support :math:`[-w, w]` and :math:`\mathrm{FWHM} = \sqrt{2}\,w`.
**Separation (µs):** is fixed and consumed only for **Double pulse**; incident
strengths are equal and weights include muon survival. The editable initial
values, 0.05 μs and 0.324 μs, are supplied model assumptions, not measurements
from the loaded run.

With angular frequency :math:`\omega = 2\pi\nu` (rad/μs) and
:math:`x = \omega w`, the cosine transform of the normalised symmetric parabola
:math:`\tfrac{3}{4w}[1 - (t/w)^2]` on :math:`[-w, w]` is

.. math::

   G(\omega) = 3\left(\frac{\sin x}{x^3} - \frac{\cos x}{x^2}\right),
   \qquad x = \omega w,
   \qquad G(0) = 1

(evaluated by its Taylor series :math:`1 - x^2/10` for :math:`|x| < 10^{-2}` to
avoid cancellation). Convolving with the causal pion-decay exponential
:math:`\tau_\pi^{-1} e^{-t/\tau_\pi}\Theta(t)` (:math:`\tau_\pi =` |pion_lifetime_us| μs)
multiplies by :math:`(1 + i\omega\tau_\pi)^{-1}`, and a second equal-strength
pulse separated by :math:`s` (centred on their midpoint, weighted by unequal
muon survival :math:`\tanh(s / 2\tau_\mu)` with :math:`\tau_\mu =` |muon_lifetime_us| μs)
gives the complex transfer response :math:`P(\omega) = P_{\cos}(\omega) - i P_{\sin}(\omega)`:

.. math::

   P_{\cos}(\omega) = \frac{G(\omega)}{1 + (\omega\tau_\pi)^2}
   \left[\cos\!\left(\frac{\omega s}{2}\right)
         - \tanh\!\left(\frac{s}{2\tau_\mu}\right)\sin\!\left(\frac{\omega s}{2}\right)\omega\tau_\pi\right],

.. math::

   P_{\sin}(\omega) = \frac{G(\omega)}{1 + (\omega\tau_\pi)^2}
   \left[\tanh\!\left(\frac{s}{2\tau_\mu}\right)\sin\!\left(\frac{\omega s}{2}\right)
         + \cos\!\left(\frac{\omega s}{2}\right)\omega\tau_\pi\right],

where **Single pulse** is the :math:`s = 0` limit
(:math:`P_{\cos} = G(\omega)/[1 + (\omega\tau_\pi)^2]`,
:math:`P_{\sin} = G(\omega)\,\omega\tau_\pi/[1 + (\omega\tau_\pi)^2]`).
The forward kernel folds these in as amplitude and phase lag,

.. math::

   R(\nu) = \sqrt{P_{\cos}(\omega)^2 + P_{\sin}(\omega)^2},
   \qquad
   \delta(\nu) = \operatorname{atan2}\!\bigl(P_{\sin}(\omega),\, P_{\cos}(\omega)\bigr),

so each frequency contributes
:math:`P_{\cos}\cos(\omega t + \phi_g) + P_{\sin}\sin(\omega t + \phi_g) = R(\nu)\cos(\omega t + \phi_g - \delta(\nu))`,
where :math:`t` is the already resolved observation clock. Its source origin is
the single proton-pulse centre or double-pulse midpoint. The causal pion delay
is included in the response, without a shift to file t₀ or good-bin bounds. The
model describes the spectral response; it does not certify early-bin
finite-width count predictions or an acquired source shape.

Asymmetry also checks that an active width is finite and strictly positive and
that a consumed separation is finite and nonnegative. Invalid requests report
input guidance; they do not become an applied identity response. **Ignore**
leaves dormant width/separation fields unused. Raw loading, inspection, and
uncorrected analysis remain available independently of these settings.


For Fourier **Pulse-response compensation** on FFT displays (gain limits and high-frequency cutoff policy), see :ref:`fourier-pulse-compensation` in :doc:`fourier_analysis`.

Compared with other programs
~~~~~~~~~~~~~~~~~~~~~~~~~~~~

In Mantid's standalone MaxEnt kernel (checkout
``1967ccb45164a21dc611f03361ee0251b46a0a94``), the phase origin
includes the mean pion arrival delay. Multiplying that response by
exp(−iωτ_π) converts it to Asymmetry's proton-centred origin. Kernel agreement
is checked with this explicit conversion: relative tolerance 10⁻⁹ for a single
pulse and 10⁻³ for double pulses (absolute 10⁻¹² and 10⁻⁶ respectively), the latter
allowing for the different muon-lifetime constants. This executes the standalone
kernel in a separate Python process, not a full installed MuonMaxent
reconstruction. The module ``scripts/Muon/MaxentTools/start.py`` is pinned to
SHA256 ``1f5b394ea9bd8473f8df159e73f711841b994151ed74052587260cee2e448562``.
The control uses 1000 points at 0.016 μs, 256 frequency channels, zero fine
offset, half-width 0.05 μs, separation 0.324 μs, and one or two pulses. Its
source lifetimes are 0.026 μs (pion) and 2.19704 μs (muon); the origin conversion
is explicit. This source identity is separate from installed Mantid 6.16.1. See
Mantid 6.16.1 `MuonMaxent v1 <https://docs.mantidproject.org/v6.16.1/algorithms/MuonMaxent-v1.html>`_.
WiMDA's original manual, version 1.2, Sec. 9, describes Gaussian Fourier
frequency-response compensation. That documented model differs from Asymmetry's
parabolic-plus-pion response; no matched native compensation result is claimed.
See :ref:`comparison-maxent` for the separate reconstruction methods and limits.

Excluding a time window
-------------------------

A laser flash, an RF burst, or a detector glitch can corrupt an interior stretch
of the histogram. Set **De-weight from / to** (μs) to down-weight that window in
the reconstruction. The points are *de-weighted* (their error bars are inflated
so they carry essentially no weight), not removed, so the time grid — and any
frequency resolution derived from it — is unchanged. This is why the control is
named for de-weighting rather than exclusion (contrast the count fit's hard
*Skip window*; see :doc:`exclusions`). Leave the fields blank to disable.


.. _maxent-calibration:

Calibration: phases, deadtime, and ZF/LF mode
-----------------------------------------------

MaxEnt needs one phase per detector group, and a good spectrum needs good
phases. The **Calibration** controls connect MaxEnt to the rest of the analysis.

**Phase exchange.** If you have already fitted the run with a grouped
time-domain fit, click **Use fitted phases** to fill the Groups table's phase
seeds from that fit (converted from radians to degrees). After MaxEnt completes
a reconstruction for the active run, click **Send phases to fit** to copy the
phases used in that reconstruction into the grouped fit. The transfer matches
group IDs and converts degrees to radians. Without a completed reconstruction,
the status reads **Reconstruct MaxEnt for this run before sending phases.**
A provenance line records the direction and time of the exchange.

.. _maxent-phase-units:

.. warning::

   **Phase units: MaxEnt uses degrees, time-domain fit models use radians.**
   ``MaxEntConfig.group_phase_degrees``, the **Groups** table, and the
   diagnostic log store phases in **degrees** (ZF/LF pins 0° and 180°).
   **Use fitted phases** and **Send phases to fit** convert automatically
   between degrees and the **radians** used by grouped time-domain fits; when
   scripting, convert explicitly with ``np.deg2rad`` / ``np.rad2deg`` (see
   :ref:`convention-traps`).

.. note::

   **FFT and MaxEnt retain separate group-phase stores.** The manual FFT
   table and **Auto Phase** estimate describe a sampled Fourier projection.
   MaxEnt fits phases within its reconstruction model and exchanges them only
   with the grouped time-domain fit through **Use fitted phases** and
   **Send phases to fit**. Neither operation updates the FFT table, and FFT
   estimates do not seed MaxEnt automatically. Group identity alone does not
   make estimates interchangeable: timing origin, source response, correction
   recipe, observation window, and estimator must also match. A group phase
   is not a detector-geometry calibration.

**Deadtime.** At a pulsed source the detectors lose counts at early times where
the rate is highest, distorting the signal that carries the high-frequency
information. **Fit deadtime** estimates a per-detector deadtime from the
early-time count decay. Click **Apply to grouping** to save the coefficients as
a grouping override and re-reduce the active run with those values. The panel
reports the mean deadtime before and after the change. The project keeps the
fitted coefficients and their MaxEnt provenance when you save it. Changing
the active run clears the pending calibration.

**Apply to grouping** is available when **Fit deadtime** succeeds for every
detector. If calibration cannot finish, the panel gives the reason and identifies
the first detector that cannot be fitted, using the one-based numbering in
**Grouping**. The fit uses at least three bins and at least three bins with positive
counts per detector. Missing histograms, a shorter fit window, too few positive
bins, and an invalid fit each produce a specific message.

.. figure:: /_generated/screenshots/maxent_deadtime_failure.png
   :alt: MaxEnt Calibration showing a deadtime fit failure for detector 3 and a disabled Apply to grouping button.

   For this synthetic run, the panel reads **Deadtime fit failed for detector 3
   because only 0 of 400 bins in the fit window have positive counts (at least
   3 required).** **Apply to grouping** stays disabled.

**ZF/LF mode.** In zero or longitudinal field the two detectors (forward and
backward) measure the same relaxation with opposite phase. Select **ZF / LF
(two-group)** as the mode: include exactly two groups (with equal analysing
powers, :math:`\beta = 1`), and MaxEnt pins their phases to 0° and 180°,
normalises both groups jointly through the run's α (the forward/backward
detector-efficiency balance) so static tails such as the 1/3 Kubo–Toyabe
baseline are preserved, and fits their shared fractional amplitude and constant
offset jointly in a 1:1 tie. Preserving static tails requires an independently
calibrated α (for example from a weak-TF calibration run) rather than a
same-run integral count ratio (``per_run_estimate``), which absorbs any
:math:`\bar{P} \neq 0` baseline; similarly, reconstructing the :math:`\nu = 0`
longitudinal line requires a frequency window containing 0 MHz (automatic for
zero-field and low-field runs with :math:`B \le` ``window_half_width_gauss``,
or by disabling **Auto window from field** and setting **Min frequency (MHz)**
to ``0`` at higher longitudinal fields). The resulting spectrum is the **cosine
frequency spectrum of the measured polarisation**, not the internal-field
distribution :math:`p(B)` directly: any non-precessing longitudinal component
contributes a zero-frequency line at :math:`\nu = 0` (for example, the
:math:`1/3` tail of an isotropic static Gaussian Kubo–Toyabe relaxation
produces a strong :math:`\nu = 0` peak even though :math:`p(B) = 0` at
:math:`B = 0`), alongside the precessing dipolar/internal-field weight at
:math:`\nu > 0`. Distinguish that longitudinal :math:`\nu = 0` weight from
:math:`p(B)` before interpreting the spectrum or subtracting the central peak
with SpecBG. (The MaxEnt method is tuned more for transverse-field rotation
than for zero-field precession, so read ZF spectra as distributions, not as
resolved frequencies.)

**Zero-frequency background (SpecBG).** A ZF field distribution is dominated by
its strong central peak, which can bury weak satellite structure. Enable
**Zero-frequency background** (ZF/LF mode only) to subtract a zero-centred
pseudo-Voigt model of that central peak from the *displayed* spectrum:

.. math::

   \Delta(\nu) = a_0\left[
     (1 - \eta)\,\exp\!\left(-\left(\frac{\nu}{1.201\,w_G}\right)^2\right)
     + \frac{\eta}{1 + (\nu / w_L)^2}
   \right],

where :math:`a_0` is the spectrum value at the frequency bin nearest
:math:`\nu = 0`, :math:`w_G` and :math:`w_L` are the Gaussian and Lorentzian
width parameters in MHz (floored at :math:`10^{-3}` MHz), :math:`\eta \in [0, 1]`
is the Lorentzian fraction, and the factor :math:`1.201 \approx 1/\sqrt{\ln 2}`
converts the Gaussian HWHM parameter :math:`w_G` to its :math:`1/e` half-width.
Subtraction is skipped when the
frequency window does not reach within :math:`\max(w_G, w_L, 10^{-3})` MHz of
zero frequency; it is display-only and never alters the reconstructed spectrum.

**Export.** **Export spectrum…** writes the spectrum as text (frequency MHz,
field G, density, with a parameter header); **Export log…** writes the per-cycle
convergence trace and the final per-group phases, amplitudes, and backgrounds.


The same line, two ways
-----------------------

The two quantitative estimators are most easily compared on one dataset. The
figures below show the transverse-field signal of a YBCO vortex lattice — whose
internal-field distribution :math:`P(B)` is intrinsically asymmetric, with a
sharp edge near the saddle-point field and a long tail towards the vortex cores
— reconstructed both ways.

.. image:: /_generated/screenshots/fourier_tf.png
   :alt: FFT spectrum of a YBCO vortex-lattice transverse-field signal
   :width: 100%

*The FFT: a fast, linear transform of the (optionally apodised) asymmetry,
framed on the precession line. The* **Fourier** *tab alongside holds the
transform's controls — the FFT phase mode, the* **Apodisation** *filter
(shown at its* ``None`` *default), and* **Compute FFT**.

.. image:: /_generated/screenshots/maxent_ybco.png
   :alt: MaxEnt reconstruction of the same YBCO vortex-lattice signal
   :width: 100%

*The maximum-entropy reconstruction of the same run. Switch the frequency-domain
workspace to* **MaxEnt** *and click* **Converge** *(or a* **+1** */* **+5** */*
**+25** *cycle button) on the* **MaxEnt** *tab alongside. The retained spectrum
appears when the calculation stops.*

Read on the same precession-frequency axis, the two are complementary: the FFT is
immediate and its areas map onto the apodisation settings, while the MaxEnt
reconstruction resolves the asymmetric line at higher effective resolution and
carries the per-group phases, the per-bin errors, and — at a pulsed source — the
pulse response through its forward model. Choose between them with :ref:`choosing-spectral-estimator`.

.. _kappa-cl-high-field:

High-field FFT and MaxEnt on HAL data
-------------------------------------

What changes in the 6 T precession line of an organic antiferromagnet
when it orders? Compare the cold and warm FFTs on the same scales, then
use MaxEnt to check where the dominant low-temperature line lies relative
to the applied-field frequency. The material κ-(BEDT-TTF)\ :sub:`2`\ Cu[N(CN)\ :sub:`2`]Cl was
measured in transverse fields of 6 and 8 T on the HAL9500 spectrometer at
PSI [7]_. At 6 T the diamagnetic Larmor frequency is about 813 MHz, well
below the Nyquist frequency for the 0.0244 ns HAL ``.mdu`` bins. You can
analyse the precession directly in the laboratory frame. Find the raw HAL
runs in the :ref:`Rigi school data <rigi-school-data>`.

Open HAL runs 686 and 693. Their histogram labels ``MV, F1…F8`` match the
forward-ring readout and load with **Transverse (opposed pairs)**. In
**Grouping**, check that F1–F8 each have their own group and that MV is
excluded. The FFT uses **F−B asymmetry** with F1 as **Forward Group** and
F5 as **Backward Group**. MaxEnt uses all eight forward groups. Keep the
file timing and good-bin limits. For the FFT overlay, set the
**Fit range** in **Single** to 0–8 μs, within both runs' usable count
statistics. Select both runs and open **FFT**. Select
**F−B asymmetry**, **(Power)^1/2**, and **Lorentzian**, and set
**Filter τ (µs)** to 3. Click **Compute FFT (2 runs)**, then turn on
**Overlay** and select **Temperature (K)** under **Label**.

.. figure:: /_generated/corpus_screenshots/corpus_kappacl_tf_fft.png
   :alt: FFT overlay of two κ-Cl 6 T runs near 813.6 MHz. The central peak
      is lower at 3.24 K than at 50.66 K.
   :width: 100%

   Two 6 T runs overlaid with **Label** set to **Temperature (K)**. Both
   transforms use 0–8 μs, **F−B asymmetry**, **(Power)^1/2**, and
   **Lorentzian** apodisation with a 3 μs time constant. The peaks sit near 813.6 MHz, and
   the ordered run (3.24 K) has the lower central peak. The view is zoomed
   to the line so the two traces can be compared on the same scale.
   The lower central peak in the cold run is consistent with spectral
   weight spreading into the wings. The paper tracks the integrated
   weight of those wings through the transition [7]_.

In **MaxEnt**, choose **General (multi-group)** with all eight groups enabled,
set **Spectrum points** to 256, and enable **Auto window from field**. With
**Auto workload steering** enabled, leave **End** and **Binning** at their
defaults so the engine chooses the time range and binning for this run. The
result's ``auto_steer_applied`` metadata records those choices. Select
run 686 and click **Converge**. See
`Workload steering and the large-calculation warning`_.

.. figure:: /_generated/corpus_screenshots/corpus_kappacl_maxent.png
   :alt: MaxEnt spectrum of the ordered κ-Cl 6 T run 686, with its main
      peak near 813.6 MHz to the right of the applied-field marker.
   :width: 100%

   Run 686 (6 T, 3.24 K) reconstructed from the forward-ring histograms. The
   dominant peak lies near 813.6 MHz, above the :math:`\gamma_\mu \cdot B`
   marker. At cycle eight, the solver detects a χ² plateau, stops, and retains
   the spectrum from that cycle. To view the offset from the applied field,
   select **X Units** and **Axis:** as described in :ref:`frequency-shift-axes`.


Deadtime calibration tasks
--------------------------

The MaxEnt deadtime calibration fits a signed rational coefficient for each
detector in the active run, using all its raw histograms rather than only the
selected MaxEnt groups. It passes effective detector t0 values, the post-t0
offset, and the inclusive last-good bound. The caller omits ``max_bins``, so
the API default limits each detector to 400 bins; scripted callers can supply
a different ``max_bins`` value. This differs from Grouping Cal/Estimate, which
uses stored t0 and the default unbounded end. It is a dedicated fixed-lifetime
decay fit with no fitted background or polarisation, not a fit of a residual
DT₀ in the MaxEnt reconstruction. Its errors are conditional Hessian errors.

The fit runs in a background task. While it runs, the panel displays
"Fitting deadtime…". A finite positive good-frame count is required. Applying
a calibration writes its total table in Manual mode with the ``maxent_fit``
method and source run. A result for another run, or an obsolete fit request,
cannot replace the active calibration. See :doc:`data_reduction/deadtime` for the
mean model and its domain.

.. rubric:: References

.. [1] J\. Skilling and R. K. Bryan, Mon. Not. R. Astron. Soc. **211**, 111 (1984).

.. [2] B\. D. Rainford and G. J. Daniell, Hyperfine Interact. **87**, 1129 (1994).

.. [3] F\. L. Pratt, Physica B **289–290**, 710 (2000).

.. [4] T\. M. Riseman and E. M. Forgan, Physica B **289–290**, 718 (2000).

.. [5] J\. M. Gil *et al.*, Phys. Rev. Lett. **83**, 5294 (1999).
   `DOI: 10.1103/PhysRevLett.83.5294 <https://doi.org/10.1103/PhysRevLett.83.5294>`_.

.. [6] J\. M. Gil *et al.*, Phys. Rev. B **64**, 075205 (2001).

.. [7] B\. M. Huddart, T. Lancaster, S. J. Blundell, Z. Guguchia, H. Taniguchi,
   S\. J. Clark, and F. L. Pratt, Phys. Rev. Research **5**, 013015 (2023).

.. [8] S\. F. Gull and J. Skilling, IEE Proc. F **131**, 646 (1984).

.. [9] S\. J. Blundell, R. De Renzi, T. Lancaster, and F. L. Pratt,
   *Muon Spectroscopy: An Introduction* (Oxford University Press, Oxford, 2022),
   §14.2 and §15.5.

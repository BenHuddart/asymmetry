.. _fit-functions:

Fit functions
=============

This chapter documents every fit function (component) available in the
fit-function builder. The pages mirror the submenus of the builder's
component picker exactly, so the section a function is documented under is
the submenu it lives under in the GUI:

.. toctree::
   :maxdepth: 2

   relaxation
   oscillation
   kubo_toyabe
   muonium
   nuclear_dipolar
   background
   frequency_domain

Components are *building blocks*: each evaluates its defined shape, with the
amplitude convention stated in its section, and a fittable model is assembled by
combining components with ``+``, ``-``, ``*``, ``/`` and fraction groups in
the builder (see :doc:`../composite_models`). The two canonical patterns are
an additive background,

.. code-block:: text

   StaticGKT_ZF + Constant

and a multiplicative relaxation envelope on an oscillating or entangled-state
signal,

.. code-block:: text

   FmuF_Linear * Exponential + Constant

A small number of single-channel models (with an explicit ``baseline``
parameter) are also exposed through the Python ``MODELS`` registry for
scripted fits; these are noted on the relevant component sections.

Conventions
-----------

Time is measured in μs, frequencies in MHz, fields in Gauss, distances in Å,
and relaxation rates in μs⁻¹; phases are in radians. The muon gyromagnetic
ratio is :math:`\gamma_\mu/(2\pi) \approx` |muon_gamma_over_2pi_mhz_per_t_3dp|
MHz/T. Component notation is kept
consistent with Blundell, De Renzi, Lancaster and Pratt, *Muon Spectroscopy:
An Introduction* (Oxford University Press, Oxford, 2022); each function's section
cites the literature supporting its physical assumptions. Elementary envelopes,
spectral peaks and backgrounds are mathematical definitions; their equations
and units specify the convention without assigning an original discovery paper.
An empirical fit shape does not by itself establish a physical mechanism.

Source support for a family is distinct from evidence for an implemented
variant. Width averaging, selected transition pairs, detector filtering and
powder approximations carry the limits stated on the owning page. Numerical
checks apply to their tested parameters and observable, rather than certifying
an entire physical family; see :doc:`/explanation/numerical_accuracy`.

The builder only offers components belonging to the analysis domain being
fitted: time-domain representations see the time-domain categories
(:doc:`relaxation`, :doc:`oscillation`, :doc:`kubo_toyabe`, :doc:`muonium`,
:doc:`nuclear_dipolar`, :doc:`background`), while Fourier spectra are fitted
with the :doc:`frequency_domain` components.

.. _fit-functions-convention-traps:

Literature and software convention traps
----------------------------------------

Before porting parameters between Asymmetry's interfaces, other μSR packages,
or published tables, check these seven recurring convention traps (see also
:ref:`convention-traps`):

.. include:: /_includes/convention_traps_table.rst

.. _fit-function-doc-policy:

Documentation policy
--------------------

Every fit component must be documented in the page of this chapter that
corresponds to its category in the component picker, in the same pedagogical
style: the mathematical form (rendered with LaTeX), parameter table, practical
fitting guidance, physical assumptions and APS-style references where relevant.
User-defined functions remain the responsibility of their authors.

Migrating from WiMDA
--------------------

The time-domain pages define the available oscillation, relaxation, muonium
and dipolar components and their parameter conventions. See the
:doc:`scoped comparisons </explanation/comparison>` for named reference-program
methods and observations. Mathematical identities and independent Hamiltonian
checks are distinct from executing another program.

Some scaled or shared-parameter forms can be expressed using constraints rather
than separate components:

**Scaled frequency rotation** (``otScaledFRotation``) — a cosine at
``frequency × scale``. Use ``Oscillatory`` and tie the frequency with an
**affine tie** (:ref:`affine-ties`), e.g. for a component locked to 1.2× the
first component's frequency::

   from asymmetry.core.fitting import AffineTie, Parameter

   Parameter("frequency_2", value=..., tie=AffineTie(main="frequency_1", scale=1.2))

or use a link group when the ratio is exactly 1.

**Frequency-normalised stretched exponential** (``rtFstr``) — a stretched
exponential whose rate scales with the component's precession frequency
(``Lambda = 2π·c·frequency``). This couples *two* fitted parameters
multiplicatively, so it is **not** an affine tie; it needs the general
expression constraint (``Parameter.expr``), which is reserved but not yet
evaluated by the engine. Until then, fit ``Lambda`` directly, or fix
``frequency`` and use an :ref:`affine tie <affine-ties>`
``AffineTie(main="frequency", scale=2*pi*c)`` for a known ``c``.

**Gaussian variants** (``rtGau2``, ``rtSig2``) — reparameterisations of
``Gaussian`` :math:`e^{-(\sigma t)^2}`: WiMDA's ``Gau2``
:math:`e^{-(\sigma' t)^2/2}` corresponds to :math:`\sigma = \sigma'/\sqrt{2}`
(the transverse-field envelope convention :math:`e^{-\Delta^2 t^2/2}`),
and ``Sig2`` fits :math:`s_2 = \sigma^2` directly.

**RIKEN BeCu pressure cell** (``BeCu ZF``) — exactly the composite::

   StaticGKT_ZF + Exponential

with the amplitude split between the two terms. The companion empirical
``BeCu LF 110G`` calibration curve (a polynomial λ(T) for one cell at one
field) is instrument calibration data rather than a fit function and was not
ported.

.. rubric:: References

- R\. S. Hayano, Y. J. Uemura, J. Imazato, N. Nishida, T. Yamazaki, and
  R\. Kubo, Phys. Rev. B **20**, 850 (1979).
- Y\. J. Uemura, T. Yamazaki, D. R. Harshman, M. Senba, and E. J. Ansaldo,
  Phys. Rev. B **31**, 546 (1985).
- J\. H. Brewer *et al.*, Phys. Rev. B **33**, 7813 (1986).
- E\. Roduner, *The Positive Muon as a Probe in Free Radical Chemistry*,
  Lecture Notes in Chemistry Vol. 49 (Springer, Berlin, 1988).
- M\. Tinkham, *Introduction to Superconductivity*, 2nd ed. (McGraw-Hill,
  New York, 1996).
- E\. H. Brandt, Phys. Rev. B **68**, 054506 (2003).
- R\. Prozorov and R. W. Giannetta, Supercond. Sci. Technol. **19**, R41 (2006).
- S\. J. Blundell, R. De Renzi, T. Lancaster, and F. L. Pratt,
  *Muon Spectroscopy: An Introduction* (Oxford University Press, Oxford, 2022).

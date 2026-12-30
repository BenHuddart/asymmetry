"""BENCH design-token palette for the Asymmetry GUI.

This module is the single source of truth for every colour the GUI paints.
Tokens are grouped into semantic roles (backgrounds, borders, text, accents,
semantic states, data-trace palette, plot chrome) so a future dark theme can be
introduced by swapping the values in one place — every consumer (Python panels,
``styles/palette.py``, the templated ``bench.qss``, and ``styles/plots.py``)
reads from here rather than inlining literals.
"""

# ── Backgrounds ───────────────────────────────────────────────────────────────
BG = "#fafaf9"
SURFACE = "#ffffff"
SURFACE_ALT = "#f4f3f0"
SURFACE_HI = "#ececea"
SURFACE_PRESS = "#e2e1dd"  # pressed/checked button background
WHITE = "#ffffff"  # pure white for bevels/bright-text roles

# ── Borders ───────────────────────────────────────────────────────────────────
BORDER = "#dedcd6"
BORDER_STRONG = "#c2c0b9"

# ── Text ──────────────────────────────────────────────────────────────────────
TEXT = "#1c1d20"
TEXT_MUTED = "#67676b"
TEXT_DIM = "#9a9a9e"
TEXT_DISABLED = "#adadb0"  # disabled control text/icon tint

# ── Accent — blue (primary UI chrome) ─────────────────────────────────────────
ACCENT = "#1f4d8a"
ACCENT_SOFT = "#e8eef7"
ACCENT_SOFT2 = "#dfe8f4"

# ── Accent — red (FitSeries identity: browser highlight tint, series buttons) ─
ACCENT_RED = "#a8332a"
ACCENT_RED_SOFT = "#f5dcd8"
ACCENT_RED_SOFT2 = "#efcfca"

# ── Data browser groups ───────────────────────────────────────────────────────
# User (hand-made) groups wear the blue ramp; auto-groups (minted for an ad-hoc
# batch selection, D4) wear a red-grey analogue mirroring the same header/sel/
# focus/member ladder. The auto ramp is kept deliberately lighter and greyer than
# ACCENT_RED_SOFT (#f5dcd8) — the selected-series highlight tint — so a series
# highlight still reads clearly on top of an auto-group member row.
GROUP_HEADER_BG = "#c8d2e1"
GROUP_HEADER_SEL_BG = "#a8b8d0"
GROUP_HEADER_FOCUS_BG = "#8fa3c2"
GROUP_MEMBER_BG = "#ebeff7"
BROWSER_SELECTED_BG = "#d0def1"
BROWSER_CURRENT_BG = "#bfd3ed"
AUTO_GROUP_HEADER_BG = "#e1cdc8"
AUTO_GROUP_HEADER_SEL_BG = "#d0b3ab"
AUTO_GROUP_HEADER_FOCUS_BG = "#c29a8f"
AUTO_GROUP_MEMBER_BG = "#f7efeb"

# ── Grouping-profile identity colours (schema v17 multi-profile projects) ────
# Each NON-default grouping profile of an instrument carries a stable identity
# colour (stored on the profile; assigned from this palette at first save),
# worn by the run numbers in the Data Browser, the grouping window's scope
# rows and editing strip, and the profile selector's swatches. The ★ default
# profile stays uncoloured — plain black run numbers — so colour itself reads
# as "moved off the default". Muted hues, curated for mutual distinguishability
# and to avoid the meanings already taken: black (the default / plain text),
# ACCENT (derived runs), WARN (released overrides / staleness), and the
# ACCENT_RED family (fit series / auto groups). Cycles when an instrument
# outgrows the palette.
PROFILE_COLORS: tuple[str, ...] = (
    "#5f4a87",  # violet
    "#176e66",  # teal
    "#a34d7d",  # plum
    "#8a6d1f",  # ochre
    "#4a6d8a",  # slate
)

# ── Phase identity (Global Fit Wizard transitions, D1) ───────────────────────
# A series crossing one or more transitions is partitioned into ordinal
# *phases*; each phase wears a stable colour on its Data Browser sub-header
# stripe/swatch and its Fit Parameters panel series button and range shading.
# Unlike PROFILE_COLORS (an arbitrary, order-independent identity — "which
# profile"), a phase's colour must itself read as "which position along the
# sweep", so the ramp is ordered cold-to-hot rather than merely distinct:
# cobalt and aqua (cool) for the first phases, leaf and gold (transitional)
# in the middle, brick (hot) for the last — a break always reads as "further
# along", never as an arbitrary re-shuffle. Lightness alternates
# dark/light/dark/light/dark across the five so two *adjacent* phases stay
# separable even under greyscale conversion or the common red-green
# deficiencies, where hue alone can collapse the cool and warm halves toward
# each other. Cycles (by ordinal) past five phases, same as PROFILE_COLORS.
# Reserves its own hues: it deliberately avoids the violet/teal/plum/ochre/
# slate of PROFILE_COLORS (grouping-profile identity), the teal/violet/red/
# steel-blue of the STAGE_* correction identities below, and the
# ACCENT / ACCENT_RED / WARN semantic roles — a phase swatch must never be
# mistaken for a profile, a correction stage, or a status colour.
PHASE_COLORS: tuple[str, ...] = (
    "#2F4DA0",  # cobalt   — phase I   (coldest)
    "#2AA198",  # aqua     — phase II
    "#4F7F1E",  # leaf     — phase III
    "#D9A21B",  # gold     — phase IV
    "#B8432B",  # brick    — phase V  (hottest)
)
# Dark-theme counterparts: the same cold->hot, alternating-lightness ramp
# lifted to hold contrast against a dark surface (higher lightness throughout,
# hue held roughly constant) rather than a literal per-colour inverse.
PHASE_COLORS_DARK: tuple[str, ...] = (
    "#8FA3E8",  # cobalt (dark surface)
    "#5CCFC4",  # aqua (dark surface)
    "#8BC34A",  # leaf (dark surface)
    "#F2C94C",  # gold (dark surface)
    "#E8826A",  # brick (dark surface)
)

# ── Correction-stage identity (grouping dialog) ──────────────────────────────
# One muted hue per correction stage, shared by the pipeline chip's outline and
# its card's stripe/comparing tint so chip ↔ card read as the same thing at a
# glance: teal for deadtime, violet for background, the muted brick red for α
# (Ben's pick; it reuses the ACCENT_RED ramp — the FitSeries identity red lives
# on a different surface, the Data Browser, so the hues never meet). Orange
# stays reserved for staleness (WARN).
STAGE_DEADTIME = "#176e66"
STAGE_DEADTIME_SOFT = "#e2f0ee"
STAGE_BACKGROUND = "#5f4a87"
STAGE_BACKGROUND_SOFT = "#ece8f4"
STAGE_ALPHA = ACCENT_RED
STAGE_ALPHA_SOFT = ACCENT_RED_SOFT
# Steel blue for β (Ben's pick for the intrinsic-asymmetry balance card) —
# clearly apart from the deadtime teal at this muted saturation.
STAGE_BETA = "#2e5e8f"
STAGE_BETA_SOFT = "#e6edf5"

# ── Semantic states ───────────────────────────────────────────────────────────
WARN = "#b66815"
# Amber banner fill + text for a non-blocking "out of date" warning strip (used
# by the Global Parameter Fit window's stale banner). A muted amber background
# with a darker amber text keeps the strip legible against the light theme.
WARN_BANNER_BG = "#fdf2d9"
WARN_BANNER_TEXT = "#7a5210"
# Orange banner fill + text for a "strong" caveat strip — one that invalidates
# a reading rather than just cautioning (make_warning_banner severity="strong";
# e.g. the Global Fit compare dialog's "criteria not comparable"). Softer
# cautions use the WARN_BANNER_* amber above.
CAVEAT_BANNER_BG = "#ffd9b3"
CAVEAT_BANNER_TEXT = "#7a3b00"
OK = "#2a7a3f"
FIT = "#c34a2c"
ERROR = "#b3261e"

# Logged/real-time value foreground (data browser temperature & field columns):
# a distinct alarm red signalling a *measured* reading rather than a setpoint.
LOGGED_VALUE_FG = "#b02424"

# Success state (converged result groups)
SUCCESS_BG = "#f4f8f4"
SUCCESS_BORDER = "#cbe1cf"
# Failure tint — the ERROR-red counterpart of SUCCESS_BG, for a chip whose
# verdict is bad (a "poor" χ² on a trend card) rather than merely cautionary.
ERROR_BG = "#fdf3f2"
# Soft fills for a graded cell or state disc (good / fair / poor χ²ᵣ, done /
# stale wizard steps): saturated enough to tell apart in a dense grid, where
# SUCCESS_BG and ERROR_BG read as white. Text on them uses OK / WARN_BANNER_TEXT
# / ERROR.
SUCCESS_SOFT = "#e3f0e7"
WARN_SOFT = "#fbecd0"
ERROR_SOFT = "#f3d3cd"

# ── Data-trace palette ────────────────────────────────────────────────────────
# Okabe-Ito colour-blind-safe qualitative set, used for multi-run overlays and
# the two-period (RG) overlay traces in the plot panel. The ordered per-mode
# palettes that consume these live in ``styles/plots.py``.
TRACE_BLUE = "#0072b2"
TRACE_SKY = "#56b4e9"
TRACE_GREEN = "#009e73"
TRACE_YELLOW = "#f0e442"
TRACE_MAGENTA = "#cc79a7"
TRACE_BLACK = "#000000"
TRACE_ORANGE = "#e69f00"
TRACE_VERMILLION = "#d55e00"

# Two-period (RG) mode base colours — WiMDA convention (the selected period
# mode's primary trace colour).
PERIOD_RED = "#c00000"
PERIOD_GREEN = "#008000"
PERIOD_DIFF = "#0000c0"  # GREEN_MINUS_RED
PERIOD_SUM = "#800080"  # GREEN_PLUS_RED

# Overlaid runs. Adjacent colours stay apart under the common colour-vision
# deficiencies, and none reads as the period red or green.
TRACE_RUNS = (
    "#0072b2",
    "#f0772d",
    "#880a5d",
    "#7ca99f",
    "#242303",
    "#c96ffb",
    "#7b5e1c",
    "#2b0ba4",
)
# Dark-to-light stops for overlays of more runs than TRACE_RUNS can name.
TRACE_RUN_RAMP = (
    "#1b068d",
    "#4903a0",
    "#6f00a8",
    "#9110a3",
    "#ae2892",
    "#c5407e",
    "#d8576b",
    "#e76f5a",
    "#f48849",
    "#fca537",
)

# ── Matplotlib plot chrome — used by styles/plots.py ──────────────────────────
PLOT_AXIS = "#3a3c40"
PLOT_TICK_MARK = "#8a8d92"
PLOT_TICK_LABEL = "#56585b"
PLOT_GRID = (0, 0, 0, 0.06)  # (r, g, b, alpha) tuple for mpl
PLOT_ZERO_LINE = "#b0b3b7"
PLOT_LEGEND_BG = (1, 1, 1, 0.95)  # (r, g, b, alpha) for legend frame fill
PLOT_DATA = ACCENT  # default single-run data colour
PLOT_FIT = FIT  # default single-run fit-line colour
PLOT_FIT_PREVIEW = "#d73a49"  # transient preview-curve colour (distinct from FIT)
PLOT_FIT_RANGE_FACE = ACCENT  # axvspan fill colour (low alpha applied at draw time)
PLOT_FIT_RANGE_EDGE = ACCENT  # axvline edge colour (medium alpha applied at draw time)
PLOT_LOW_COUNT = "0.6"  # matplotlib grey shorthand for low-count data points

# ── Log tag colours (by category) — used in log_panel.py ──────────────────────
LOG_TAG_ACCENT = ACCENT
LOG_TAG_OK = OK
LOG_TAG_WARN = WARN

# BENCH point sizes shared by Qt font builders and the application stylesheet.
SIZE_BODY = 10.35
SIZE_NUMERIC = 9.9
SIZE_HEADER = 8.55
SIZE_STATUS = 9.45
SIZE_FOOTER = 9.0

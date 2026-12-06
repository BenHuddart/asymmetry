# Configuration file for the Sphinx documentation builder.

import importlib
import inspect
import os
import sys
from math import pi
from pathlib import Path

_DOCS_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(_DOCS_ROOT.parent / 'src'))
sys.path.insert(0, str(_DOCS_ROOT / '_ext'))
sys.path.insert(0, str(_DOCS_ROOT.parent))

# Imported as a module (not `from asymmetry import __version__`) because
# `linkcode_resolve` below also needs `asymmetry.__file__` to anchor source paths.
import asymmetry
from asymmetry.core.project.schema import CURRENT_SCHEMA_VERSION
from asymmetry.core.utils.constants import (
    ELECTRON_GYROMAGNETIC_RATIO_RAD_PER_US_PER_G,
    FLUORINE_19_GYROMAGNETIC_RATIO_MHZ_PER_T,
    GAUSS_TO_TESLA,
    MUON_GYROMAGNETIC_RATIO_MHZ_PER_T,
    MUON_LIFETIME_US,
    MUONIUM_VACUUM_HYPERFINE_MHZ,
    PION_LIFETIME_US,
    PROTON_GYROMAGNETIC_RATIO_MHZ_PER_T,
)
from tools.docs_source import source_identity

_MUON_GAMMA_OVER_2PI_MHZ_PER_G = MUON_GYROMAGNETIC_RATIO_MHZ_PER_T * GAUSS_TO_TESLA
_ELECTRON_GAMMA_OVER_2PI_MHZ_PER_G = ELECTRON_GYROMAGNETIC_RATIO_RAD_PER_US_PER_G / (2 * pi)
_ALC_D1_G_PER_MHZ = (
    1.0 / _MUON_GAMMA_OVER_2PI_MHZ_PER_G - 1.0 / _ELECTRON_GAMMA_OVER_2PI_MHZ_PER_G
)
_PROTON_OVER_FLUORINE_PCT = (
    PROTON_GYROMAGNETIC_RATIO_MHZ_PER_T / FLUORINE_19_GYROMAGNETIC_RATIO_MHZ_PER_T - 1.0
) * 100.0
_PROTON_OVER_MUON_GAMMA = PROTON_GYROMAGNETIC_RATIO_MHZ_PER_T / MUON_GYROMAGNETIC_RATIO_MHZ_PER_T
_MUON_OVER_PROTON_GAMMA = MUON_GYROMAGNETIC_RATIO_MHZ_PER_T / PROTON_GYROMAGNETIC_RATIO_MHZ_PER_T

rst_epilog = f"""
.. |muon_gamma_over_2pi_mhz_per_t| replace:: {MUON_GYROMAGNETIC_RATIO_MHZ_PER_T}
.. |muon_gamma_over_2pi_mhz_per_t_3dp| replace:: {MUON_GYROMAGNETIC_RATIO_MHZ_PER_T:.3f}
.. |muon_gamma_over_2pi_mhz_per_kg_3dp| replace:: {MUON_GYROMAGNETIC_RATIO_MHZ_PER_T / 10.0:.3f}
.. |muon_gamma_over_2pi_mhz_per_g_6dp| replace:: {_MUON_GAMMA_OVER_2PI_MHZ_PER_G:.6f}
.. |electron_gamma_over_2pi_mhz_per_g_4dp| replace:: {_ELECTRON_GAMMA_OVER_2PI_MHZ_PER_G:.4f}
.. |electron_over_muon_gamma_2dp| replace:: {_ELECTRON_GAMMA_OVER_2PI_MHZ_PER_G / _MUON_GAMMA_OVER_2PI_MHZ_PER_G:.2f}
.. |alc_d1_g_per_mhz_2dp| replace:: {_ALC_D1_G_PER_MHZ:.2f}
.. |proton_gamma_over_2pi_mhz_per_t_3dp| replace:: {PROTON_GYROMAGNETIC_RATIO_MHZ_PER_T:.3f}
.. |fluorine_gamma_over_2pi_mhz_per_t_3dp| replace:: {FLUORINE_19_GYROMAGNETIC_RATIO_MHZ_PER_T:.3f}
.. |proton_over_fluorine_pct_1dp| replace:: {_PROTON_OVER_FLUORINE_PCT:.1f}%
.. |proton_over_muon_gamma_4dp| replace:: {_PROTON_OVER_MUON_GAMMA:.4f}
.. |muon_over_proton_gamma_4dp| replace:: {_MUON_OVER_PROTON_GAMMA:.4f}
.. |muon_lifetime_us| replace:: {MUON_LIFETIME_US}
.. |muonium_vacuum_hyperfine_mhz| replace:: {MUONIUM_VACUUM_HYPERFINE_MHZ}
.. |pion_lifetime_us| replace:: {PION_LIFETIME_US}
.. |current_schema_version| replace:: {CURRENT_SCHEMA_VERSION}
"""

# -- Project information -----------------------------------------------------
project = 'Asymmetry'
copyright = '2026, Asymmetry Contributors'
author = 'Asymmetry Contributors'
_source = source_identity(asymmetry.__file__, asymmetry.__version__)
release = _source.label
html_context = {'docs_source_label': _source.label, 'docs_source_revision': _source.revision}

# -- General configuration ---------------------------------------------------
extensions = [
    'sphinx.ext.autodoc',
    'sphinx.ext.autosummary',
    'sphinx.ext.napoleon',
    'sphinx.ext.linkcode',
    'sphinx.ext.intersphinx',
    'sphinx.ext.mathjax',
    'sphinx_design',
    'defer_scripts',
    'lazy_images',
    'reduction_guide',
    'tools.docs_policy',
    'tools.instrument_docs',
]

instrument_review_directory = 'reference/instruments'

templates_path = ['_templates']
exclude_patterns = ['_build', '_generated', '_includes', 'Thumbs.db', '.DS_Store']
html_css_files = ['custom.css']
# Search uses titles and headings without fetching every matching page for a snippet.
html_show_search_summary = False
# Omit copied reStructuredText sources and "View page source" chrome from built HTML.
html_copy_source = False
html_show_sourcelink = False

# -- Options for HTML output -------------------------------------------------
html_theme = 'sphinx_rtd_theme'
html_static_path = ['_static']
html_logo = '_static/logo.svg'
html_favicon = '_static/favicon.ico'
html_theme_options = {
    'navigation_depth': 3,
    'collapse_navigation': True,
}

# mathjax: pin an exact version (rather than the floating "@4" major-version
# tag) so the CDN URL is immutable and can be cached long-term, and use the
# tex-chtml bundle (rather than tex-mml-chtml) to drop the unused MathML
# input processor -- this repo only authors math with the tex extension.
# Load ui/lazy so off-screen equations typeset on demand instead of blocking
# initial render, and disable the context menu extension.
mathjax_path = 'https://cdn.jsdelivr.net/npm/mathjax@4.1.3/tex-chtml.js'
mathjax3_config = {
    'loader': {'load': ['ui/lazy']},
    'options': {'enableMenu': False},
}

# -- Extension configuration -------------------------------------------------

# autodoc (kept in lockstep with tools.docs_policy)
autodoc_typehints = 'none'
autodoc_default_options = {
    'member-order': 'bysource',
    'exclude-members': '__weakref__, staticMetaObject',
}

# autosummary
autosummary_generate = True

# napoleon (kept in lockstep with tools.docs_policy)
napoleon_google_docstring = False
napoleon_numpy_docstring = True
napoleon_include_init_with_doc = True
napoleon_include_private_with_doc = False
napoleon_include_special_with_doc = True
napoleon_use_admonition_for_examples = True
napoleon_use_admonition_for_notes = True
napoleon_use_admonition_for_references = True
napoleon_use_ivar = False
napoleon_use_param = False
napoleon_use_rtype = False
napoleon_preprocess_types = False
napoleon_type_aliases = None
napoleon_attr_annotations = True

# Source line numbers and links refer to the same imported, clean checkout.
_GITHUB_BLOB = 'https://github.com/BenHuddart/asymmetry/blob/{ref}/{path}#L{start}-L{end}'
_SOURCE_REF = _source.revision

# Root of the importable source tree (``.../src``), derived from the package
# actually imported so the links are correct from a git worktree too.
_SRC_ROOT = os.path.realpath(os.path.join(os.path.dirname(asymmetry.__file__), os.pardir))


def _unwrap_object(obj):
    """Peel decorators/descriptors off ``obj`` until source lookup can work."""
    if isinstance(obj, property):
        obj = obj.fget
    elif isinstance(obj, (classmethod, staticmethod)):
        obj = obj.__func__
    if obj is None:
        return None
    return inspect.unwrap(obj)


def linkcode_resolve(domain, info):
    """Return a GitHub URL for the Python object described by ``info``."""
    if domain != 'py' or _SOURCE_REF is None:
        return None
    module_name = info.get('module')
    fullname = info.get('fullname')
    if not module_name or not fullname:
        return None

    try:
        obj = importlib.import_module(module_name)
        for part in fullname.split('.'):
            obj = getattr(obj, part)
        obj = _unwrap_object(obj)
        if obj is None:
            return None
        source_file = inspect.getsourcefile(obj)
        if not source_file:
            return None
        lines, start = inspect.getsourcelines(obj)
    except Exception:
        # Attributes without source, C extensions, lazily-created objects,
        # re-exported names -- all simply get no [source] link.
        return None

    rel_path = os.path.relpath(os.path.realpath(source_file), _SRC_ROOT)
    if rel_path.startswith(os.pardir) or os.path.isabs(rel_path):
        return None

    return _GITHUB_BLOB.format(
        ref=_SOURCE_REF,
        path='src/' + rel_path.replace(os.sep, '/'),
        start=start,
        end=start + len(lines) - 1,
    )


# Inventory lookups are disabled by tools.docs_policy in both gated modes.
intersphinx_mapping = {}

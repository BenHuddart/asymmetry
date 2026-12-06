"""Regressions for unified autodoc policy and built API HTML hygiene."""

from __future__ import annotations

import os
import re
import runpy
import subprocess
import sys
from pathlib import Path

import numpy as np

from tools.docs_build import (
    BROWSER_API_MATH_ANCHORS,
    INTERNAL_WIMDA_IDENTIFIERS,
    api_html_defects,
)
from tools.docs_policy import (
    _INSTANCE_ATTR_SENTINELS,
    _skip_private_and_qt_members,
)

ROOT = Path(__file__).resolve().parents[2]


def test_conf_and_docs_policy_agree_on_autodoc_and_napoleon_settings():
    conf = runpy.run_path(str(ROOT / "docs/conf.py"))
    assert conf["autodoc_typehints"] == "none"
    assert conf["napoleon_google_docstring"] is True
    assert conf["napoleon_use_param"] is False
    assert conf["napoleon_use_rtype"] is False

    defaults = conf["autodoc_default_options"]
    assert "undoc-members" not in defaults
    assert "special-members" not in defaults
    assert "members" not in defaults
    excluded = {tok.strip() for tok in defaults["exclude-members"].split(",")}
    assert "staticMetaObject" in excluded


def test_skip_member_supports_sentinels_exclude_members_and_non_scalar_objects():
    for sentinel in _INSTANCE_ATTR_SENTINELS:
        assert (
            _skip_private_and_qt_members(None, "class", "field_name", sentinel, True, None) is False
        )
        # Explicit :exclude-members: must take precedence over INSTANCE_ATTR un-skipping.
        assert (
            _skip_private_and_qt_members(
                None,
                "class",
                "missing_component_names",
                sentinel,
                True,
                {"exclude_members": {"missing_component_names"}},
            )
            is True
        )
    # Non-scalar values with custom __eq__ (e.g. NumPy arrays) must not raise and stay skipped.
    assert (
        _skip_private_and_qt_members(None, "class", "arr", np.array([1.0, 2.0]), True, None) is True
    )
    assert _skip_private_and_qt_members(None, "class", "staticMetaObject", object(), False, None)
    assert _skip_private_and_qt_members(None, "class", "_private", object(), False, None)


def test_browser_api_math_anchors_stay_in_lockstep_with_docs_browser_mjs():
    browser_script = (ROOT / "tools/docs_browser.mjs").read_text(encoding="utf-8")
    match = re.search(r"const apiMathCases = \{(.*?)\n\};", browser_script, re.S)
    assert match is not None
    block = match.group(1)
    parsed: dict[str, tuple[str, ...]] = {}
    for page_match in re.finditer(r"'([^']+\.html)':\s*\[(.*?)\],", block, re.S):
        anchors = tuple(re.findall(r"anchor:\s*'([^']+)'", page_match.group(2)))
        parsed[page_match.group(1)] = anchors
    assert parsed == BROWSER_API_MATH_ANCHORS


def test_api_html_defects_checks_scoped_sections_constructors_and_leaks(tmp_path):
    api = tmp_path / "api"
    api.mkdir()
    # Clean page: unique id="id1", distinct nested sections sharing "Examples",
    # and a documented __init__ followed by an empty attribute <dd></dd>.
    (api / "clean.html").write_text(
        '<section id="overview"><h1>Overview</h1>'
        '<section id="id1"><h2>ID1</h2></section>'
        '<section id="preparation"><h2>Preparation</h2>'
        '<section id="examples"><h3>Examples</h3></section>'
        "</section>"
        '<section id="fitting"><h2>Fitting</h2>'
        '<section id="id2"><h3>Examples</h3></section>'
        "</section>"
        '<dl class="py class">'
        '<dt class="sig sig-object py" id="pkg.Thing">'
        '<em class="sig-param"><span class="n"><span class="pre">value</span></span></em>'
        "</dt><dd>"
        '<dl class="py method">'
        '<dt class="sig sig-object py" id="pkg.Thing.__init__"></dt>'
        "<dd><p>Construct a Thing.</p></dd>"
        "</dl>"
        '<dl class="py attribute">'
        '<dt class="sig sig-object py" id="pkg.Thing.value"></dt>'
        "<dd></dd>"
        "</dl>"
        "</dd></dl></section>",
        encoding="utf-8",
    )
    assert api_html_defects(tmp_path) == []
    assert any(
        "missing required browser apiMathCases page" in d
        for d in api_html_defects(tmp_path, require_browser_anchors=True)
    )

    # Bad page: duplicate section ID, duplicate sibling headings -> #id1,
    # child repeating parent heading -> #id2, empty __init__, and repr leaks.
    (api / "bad.html").write_text(
        '<section id="models"><h1>Models</h1>'
        '<section id="id2"><h2>Models</h2></section>'
        '<section id="timing"><h2>Timing</h2></section>'
        '<section id="timing"><h2>Other Timing</h2></section>'
        '<section id="scale"><h3>Scale<a class="headerlink" href="#scale">#</a></h3></section>'
        '<section id="id1"><h3>Scale<a class="headerlink" href="#id1">#</a></h3></section>'
        "</section>"
        "<p>PySide6.QtCore.QMetaObject</p>"
        "<p>Built-in immutable sequence.</p>"
        "<p>Convert a number or string to an integer</p>"
        '<dl class="py method">'
        '<dt class="sig sig-object py" id="pkg.Thing.__init__">'
        '<em class="sig-param"><span class="n"><span class="pre">_secret</span></span></em>'
        "</dt><dd></dd></dl>",
        encoding="utf-8",
    )
    defects = api_html_defects(tmp_path)
    assert any("duplicate section id #timing" in d for d in defects)
    assert any("duplicate heading section anchor #id1 ('Scale')" in d for d in defects)
    assert any("duplicate heading section anchor #id2 ('Models')" in d for d in defects)
    assert any("QMetaObject" in d for d in defects)
    assert any("tuple.__doc__" in d for d in defects)
    assert any("int.__doc__" in d for d in defects)
    assert any("empty __init__ entry (pkg.Thing.__init__)" in d for d in defects)
    assert any("'_secret'" in d for d in defects)


def test_api_html_defects_rejects_internal_wimda_identifiers(tmp_path):
    api = tmp_path / "api"
    api.mkdir()
    (api / "clean.html").write_text(
        "<p>WiMDA's Set as BG workflow and SpecBG display mode.</p>"
        "<p>Musr</p><p>Fun</p>"
        "<script>var ignored = 'RatioButtonClick';</script>",
        encoding="utf-8",
    )
    assert api_html_defects(tmp_path) == []

    (api / "leaks.html").write_text(
        "<p>Mirrors <code>fgFB</code>, <code>MusrFun</code>, <code>rotfreq</code>, and <code>Rgoodfit</code>.</p>"
        "<p>Same as SetBgButtonClick and <code>Ratio<b>Button</b>Click</code>.</p>",
        encoding="utf-8",
    )
    defects = api_html_defects(tmp_path)
    for ident in (
        "MusrFun",
        "RatioButtonClick",
        "Rgoodfit",
        "SetBgButtonClick",
        "fgFB",
        "rotfreq",
    ):
        assert any(f"leaks internal WiMDA identifier {ident!r}" in d for d in defects)
    assert set(INTERNAL_WIMDA_IDENTIFIERS) >= {
        "RatioButtonClick",
        "SetBgButtonClick",
        "MusrFun",
        "Rgoodfit",
        "rotfreq",
        "fgFB",
    }


def test_api_html_defects_enforces_browser_anchors_when_requested(tmp_path):
    fitting = tmp_path / "api" / "fitting"
    fitting.mkdir(parents=True)
    (fitting / "models.html").write_text(
        '<dt id="asymmetry.core.fitting.models.abragam"></dt>', encoding="utf-8"
    )
    (fitting / "sc.html").write_text(
        '<dt id="asymmetry.core.fitting.sc.bcs.delta_generalized"></dt>'
        '<dt id="asymmetry.core.fitting.sc.models.sc_two_gap_ss"></dt>',
        encoding="utf-8",
    )
    defects = api_html_defects(tmp_path, require_browser_anchors=True)
    assert defects == [
        "api/fitting/models.html: missing browser apiMathCases anchor #asymmetry.core.fitting.models.risch_kehr"
    ]


def test_docs_build_cleans_stale_api_html_and_preserves_custom_source_suffix(tmp_path):
    source = tmp_path / "docs"
    source.mkdir()
    (source / "scenarios_pkg.py").write_text(
        "from dataclasses import dataclass\n"
        "from enum import Enum\n\n"
        "class Mode(Enum):\n"
        "    FAST = 'fast'\n\n"
        "@dataclass\n"
        "class Record:\n"
        "    '''Public record.'''\n"
        "    value: float\n"
        "    _cache: tuple[int, ...] = ()\n"
        "    staticMetaObject = 'QMetaObject placeholder'\n\n"
        "    def undocumented_slot(self):\n"
        "        pass\n",
        encoding="utf-8",
    )
    (source / "conf.py").write_text(
        f"import sys\nsys.path.insert(0, {str(ROOT)!r})\n"
        f"sys.path.insert(0, {str(source)!r})\n"
        "extensions = ['sphinx.ext.autodoc', 'sphinx.ext.napoleon', 'tools.docs_policy']\n"
        "source_suffix = {'.rst': 'restructuredtext', '.rest': 'restructuredtext'}\n"
        "autodoc_default_options = {'exclude-members': '__weakref__, staticMetaObject'}\n"
        "project = 'API policy fixture'\n",
        encoding="utf-8",
    )
    scenarios = source / "screenshots" / "scenarios"
    scenarios.mkdir(parents=True)
    (source / "api").mkdir()
    (source / "api/sample.rst").write_text(
        "Sample\n======\n\n"
        ".. autoclass:: scenarios_pkg.Record\n"
        "   :members:\n\n"
        ".. autoclass:: scenarios_pkg.Mode\n"
        "   :members:\n",
        encoding="utf-8",
    )
    (source / "api/custom_suffix.rest").write_text(
        "Custom suffix page\n==================\n\nBuilt from a ``.rest`` source.\n",
        encoding="utf-8",
    )
    (source / "index.rst").write_text(
        "Root\n====\n\n.. toctree::\n\n   api/sample\n   api/custom_suffix\n",
        encoding="utf-8",
    )
    out = tmp_path / "html"
    # Pre-seed a stale removed API page containing a QMetaObject leak from a prior checkout.
    stale = out / "api" / "gui_mainwindow.html"
    stale.parent.mkdir(parents=True)
    stale.write_text("<p>PySide6.QtCore.QMetaObject</p>", encoding="utf-8")

    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "tools.docs_build",
            "--mode",
            "source",
            "--source-dir",
            str(source),
            "--output-dir",
            str(out),
        ],
        cwd=ROOT,
        env=os.environ.copy(),
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert not stale.exists()
    assert (out / "api/custom_suffix.html").is_file()
    html = (out / "api/sample.html").read_text(encoding="utf-8")
    assert "scenarios_pkg.Record.value" in html
    assert "scenarios_pkg.Mode.FAST" in html
    assert "_cache" not in html
    assert "staticMetaObject" not in html
    assert "undocumented_slot" not in html
    assert "__init__" not in html
    assert api_html_defects(out) == []

"""Regressions for unified autodoc policy and built API HTML hygiene."""

from __future__ import annotations

import os
import runpy
import subprocess
import sys
from pathlib import Path

import pytest

from tools.docs_build import DOCS_HTML_DIR, api_html_defects

ROOT = Path(__file__).resolve().parents[2]


def test_conf_and_docs_policy_agree_on_autodoc_and_napoleon_settings():
    conf = runpy.run_path(str(ROOT / "docs/conf.py"))
    assert conf["autodoc_typehints"] == "none"
    assert conf["napoleon_google_docstring"] is False
    assert conf["napoleon_use_param"] is False
    assert conf["napoleon_use_rtype"] is False

    defaults = conf["autodoc_default_options"]
    assert "undoc-members" not in defaults
    assert "special-members" not in defaults
    assert "members" not in defaults
    excluded = {tok.strip() for tok in defaults["exclude-members"].split(",")}
    assert "staticMetaObject" in excluded


def test_api_html_defects_catches_autodoc_leaks_and_duplicate_anchors(tmp_path):
    api = tmp_path / "api"
    api.mkdir()
    (api / "clean.html").write_text(
        '<section id="overview"><dl class="py class">'
        '<dt class="sig sig-object py" id="pkg.Thing">'
        '<em class="sig-param"><span class="n"><span class="pre">value</span></span></em>'
        "</dt><dd><p>Documented.</p></dd></dl></section>",
        encoding="utf-8",
    )
    assert api_html_defects(tmp_path) == []

    (api / "bad.html").write_text(
        '<section id="id1">'
        "<p>PySide6.QtCore.QMetaObject</p>"
        "<p>Built-in immutable sequence.</p>"
        "<p>Convert a number or string to an integer</p>"
        '<dt class="sig sig-object py" id="pkg.Thing.__init__">'
        '<em class="sig-param"><span class="n"><span class="pre">_secret</span></span></em>'
        "</dt><dd></dd></section>",
        encoding="utf-8",
    )
    defects = api_html_defects(tmp_path)
    assert any("QMetaObject" in d for d in defects)
    assert any("tuple.__doc__" in d for d in defects)
    assert any("int.__doc__" in d for d in defects)
    assert any("#id1" in d for d in defects)
    assert any("empty __init__" in d for d in defects)
    assert any("'_secret'" in d for d in defects)


def test_docs_policy_hides_private_params_qt_metaobject_and_empty_init(tmp_path):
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
    (source / "index.rst").write_text(
        "Root\n====\n\n.. toctree::\n\n   api/sample\n",
        encoding="utf-8",
    )
    out = tmp_path / "html"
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
    html = (out / "api/sample.html").read_text(encoding="utf-8")
    assert "scenarios_pkg.Record.value" in html
    assert "scenarios_pkg.Mode.FAST" in html
    assert "_cache" not in html
    assert "staticMetaObject" not in html
    assert "undocumented_slot" not in html
    assert "__init__" not in html
    assert api_html_defects(out) == []


def test_built_api_html_is_clean_and_preserves_browser_math_anchors():
    api_dir = DOCS_HTML_DIR / "api"
    if not api_dir.is_dir():
        pytest.skip("docs/_build/html/api has not been built in this checkout")
    assert api_html_defects(DOCS_HTML_DIR) == []
    # Keep anchors pinned by tools/docs_browser.mjs apiMathCases intact.
    expected_anchors = {
        "fitting/models.html": (
            "asymmetry.core.fitting.models.abragam",
            "asymmetry.core.fitting.models.risch_kehr",
        ),
        "fitting/sc.html": (
            "asymmetry.core.fitting.sc.bcs.delta_generalized",
            "asymmetry.core.fitting.sc.models.sc_two_gap_ss",
        ),
    }
    for rel, anchors in expected_anchors.items():
        html = (api_dir / rel).read_text(encoding="utf-8")
        for anchor in anchors:
            assert f'id="{anchor}"' in html, f"Missing apiMathCases anchor {anchor} in {rel}"

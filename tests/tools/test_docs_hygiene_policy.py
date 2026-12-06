"""Tests for published documentation hygiene policy gates."""

from __future__ import annotations

import os
import runpy
import subprocess
import sys
from pathlib import Path

import pytest

from tools.harness_retired_docs import (
    check_published_rst_file,
    find_published_docs_hygiene_violations,
)

ROOT = Path(__file__).resolve().parents[2]
HARNESS = runpy.run_path(str(ROOT / "tools" / "harness.py"))


def _write_doc(docs_dir: Path, relative: str, content: str) -> Path:
    path = docs_dir / relative
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")
    return path


def test_live_docs_tree_passes_published_hygiene_gates() -> None:
    assert find_published_docs_hygiene_violations(ROOT / "docs") == []


@pytest.mark.parametrize(
    ("relative", "content"),
    [
        (
            "reference/valid_rubric.rst",
            "Title\n=====\n\nBody text.\n\n"
            ".. figure:: /_generated/screenshots/example.png\n   :alt: Example\n\n"
            "Section\n-------\n\nMore text.\n\n"
            ".. rubric:: References\n\n- A\\. Author, Phys. Rev. B **1**, 1 (2000).\n",
        ),
        (
            "reference/valid_section_refs.rst",
            "Title\n=====\n\nSection\n-------\n\nText.\n\n"
            "References\n----------\n\n- A\\. Author, Phys. Rev. B **1**, 1 (2000).\n",
        ),
        (
            "reference/fit_functions/catalogue.rst",
            "Catalogue\n=========\n\nModelA\n------\n\n**References**\n\n- Ref 1.\n\n"
            "ModelB\n------\n\n**References**\n\n- Ref 2.\n",
        ),
        (
            "contributing.rst",
            "Contributing\n============\n\nRun ``python tools/harness.py lint``.\n",
        ),
        (
            "reference/external_url.rst",
            "External\n========\n\nSee https://example.org/tools/guide.html for details.\n",
        ),
        (
            "reference/comment_with_tools_path.rst",
            "Notes\n=====\n\n"
            ".. Maintainer note: regenerate figures with tools/harness.py.\n\n"
            "..\n   Also mentions ../tools/agent_eval/run_eval.py inside a block comment.\n\n"
            "User-facing prose.\n",
        ),
        (
            "reference/code_example_only.rst",
            "Code example\n============\n\n.. code-block:: rst\n\n"
            "   .. rubric:: References\n\n   Later heading\n   -------------\n\n"
            "Real section\n------------\n\nText.\n",
        ),
        (
            "reference/comment_and_code_after_refs.rst",
            "Title\n=====\n\n.. rubric:: References\n\n- Ref 1.\n\n"
            "..\n   .. image:: /_generated/screenshots/example.png\n"
            "   Commented heading\n   -----------------\n\n"
            ".. This comment contains a directive example\n"
            "   .. figure:: /_generated/screenshots/example.png\n\n"
            ".. code:: rst\n\n"
            "   .. image:: /_generated/screenshots/example.png\n"
            "   Heading inside code\n   -------------------\n\n"
            "- .. code-block:: rst\n\n"
            "     .. image:: /_generated/screenshots/example.png\n\n"
            "Literal example::\n\n"
            "   .. image:: /_generated/screenshots/example.png\n",
        ),
        (
            "api/core.rst",
            "API\n===\n\n.. rubric:: References\n\nNext\n----\n\nUses tools/harness.py.\n",
        ),
    ],
)
def test_passing_published_docs_fixtures(tmp_path: Path, relative: str, content: str) -> None:
    docs_dir = tmp_path / "docs"
    path = _write_doc(docs_dir, relative, content)
    assert check_published_rst_file(path, docs_dir) == []


def test_sliced_include_ignores_excluded_tail(tmp_path: Path) -> None:
    docs_dir = tmp_path / "docs"
    _write_doc(
        docs_dir,
        "_includes/shared.rst",
        "Intro line\n"
        ".. start-marker\n"
        "- A\\. Author, Phys. Rev. B **1**, 1 (2000).\n"
        ".. end-marker\n"
        "Excluded trailing section\n"
        "-------------------------\n\n"
        "Excluded internal note: tools/harness.py\n",
    )
    page_by_markers = _write_doc(
        docs_dir,
        "reference/sliced_markers.rst",
        "Title\n=====\n\n.. rubric:: References\n\n"
        ".. include:: /_includes/shared.rst\n"
        "   :start-after: .. start-marker\n"
        "   :end-before: .. end-marker\n",
    )
    page_by_lines = _write_doc(
        docs_dir,
        "reference/sliced_lines.rst",
        "Title\n=====\n\n.. rubric:: References\n\n"
        ".. include:: /_includes/shared.rst\n"
        "   :start-line: 2\n"
        "   :end-line: 3\n",
    )

    assert check_published_rst_file(page_by_markers, docs_dir) == []
    assert check_published_rst_file(page_by_lines, docs_dir) == []


@pytest.mark.parametrize(
    ("content", "expected_fragment"),
    [
        (
            "Title\n=====\n\n.. rubric:: References\n\n- Ref 1.\n\n"
            "Trailing section\n----------------\n\nBody.\n",
            "appears after References",
        ),
        (
            "Title\n=====\n\n.. rubric:: References\n\n- Ref 1.\n\n"
            "Trailing section\n<<<<<<<<<<<<<<<<\n\nBody.\n",
            "appears after References",
        ),
        (
            "Title\n=====\n\nReferences\n----------\n\n- Ref 1.\n\n"
            "Trailing section\n----------------\n\nBody.\n",
            "appears after References",
        ),
        (
            "Title\n=====\n\nReferences\n----------\n\n- Ref 1.\n\n"
            "Subsection\n~~~~~~~~~~\n\nBody.\n",
            "appears after References",
        ),
        (
            "Title\n=====\n\n.. rubric:: References\n\n- Ref 1.\n\n"
            ".. figure:: /_generated/screenshots/example.png\n   :alt: Example\n",
            "Figure or image appears after References",
        ),
        (
            "Title\n=====\n\nReferences\n----------\n\n- Ref 1.\n\n"
            ".. image:: /_generated/screenshots/example.png\n   :alt: Example\n",
            "Figure or image appears after References",
        ),
        (
            "Title\n=====\n\n.. rubric:: References\n\n- Ref 1.\n\n"
            "- .. figure:: /_generated/screenshots/example.png\n     :alt: Nested\n",
            "Figure or image appears after References",
        ),
        (
            "Title\n=====\n\n.. rubric:: References\n\n- Ref 1.\n\n"
            "1. .. image:: /_generated/screenshots/example.png\n",
            "Figure or image appears after References",
        ),
        (
            "Title\n=====\n\nReferences\n----------\n\n.. rubric:: References\n\n- Ref 1.\n",
            "Rubric heading 'References' appears after References",
        ),
        (
            "Title\n=====\n\n.. rubric:: References\n\n- Ref 1.\n\n.. rubric:: References\n",
            "Rubric heading 'References' appears after References",
        ),
        (
            "Title\n=====\n\n.. rubric:: References\n\n- Ref 1.\n\n.. rubric:: Further analysis\n",
            "Rubric heading 'Further analysis' appears after References",
        ),
    ],
)
def test_post_references_defects_are_rejected(
    tmp_path: Path, content: str, expected_fragment: str
) -> None:
    docs_dir = tmp_path / "docs"
    path = _write_doc(docs_dir, "reference/bad.rst", content)

    violations = check_published_rst_file(path, docs_dir)

    assert len(violations) == 1
    assert violations[0].path == path
    assert expected_fragment in violations[0].message


@pytest.mark.parametrize(
    "body",
    [
        "Run ``tools/global_wizard_harness.py`` to compare engines.\n",
        "Evaluation rubrics live under ``tools/agent_eval/``.\n",
        "Inspect tools/harness.py for details.\n",
        "Run ``./tools/harness.py`` or ``../tools/demo.py``.\n",
        "See ``../../tools/harness.py`` for the runner.\n",
        ".. literalinclude:: ../tools/demo.py\n   :language: python\n",
        ".. code-block:: bash\n\n   python tools/agent_eval/run_eval.py\n",
        "See ``tools/`` for internal scripts.\n",
        "See `harness <https://github.com/BenHuddart/asymmetry/blob/main/tools/harness.py>`_.\n",
        "See https://github.com/BenHuddart/Asymmetry/tree/main/tools/agent_eval for rubrics.\n",
    ],
)
def test_internal_tools_path_leaks_are_rejected(tmp_path: Path, body: str) -> None:
    docs_dir = tmp_path / "docs"
    path = _write_doc(docs_dir, "reference/leaked.rst", f"Title\n=====\n\n{body}")

    violations = check_published_rst_file(path, docs_dir)

    assert len(violations) == 1
    assert violations[0].path == path
    assert "Repository-internal path" in violations[0].message


@pytest.mark.parametrize(
    ("include_rel", "include_target", "include_content", "expected_fragment"),
    [
        (
            "_includes/trailing_section.rst",
            "/_includes/trailing_section.rst",
            "Included trailing section\n-------------------------\n\nBody.\n",
            "appears after References",
        ),
        (
            "reference/trailing_fig.inc",
            "trailing_fig.inc",
            ".. figure:: /_generated/screenshots/example.png\n   :alt: Included\n",
            "Figure or image appears after References",
        ),
        (
            "_includes/tools_leak.inc",
            "../_includes/tools_leak.inc",
            "Run ``../../tools/harness.py`` for checks.\n",
            "Repository-internal path",
        ),
    ],
)
def test_included_fragments_are_checked_by_structural_gate(
    tmp_path: Path,
    include_rel: str,
    include_target: str,
    include_content: str,
    expected_fragment: str,
) -> None:
    docs_dir = tmp_path / "docs"
    included = _write_doc(docs_dir, include_rel, include_content)
    page = _write_doc(
        docs_dir,
        "reference/page.rst",
        f"Title\n=====\n\n.. rubric:: References\n\n- Ref.\n\n.. include:: {include_target}\n",
    )

    violations = check_published_rst_file(page, docs_dir)

    assert len(violations) == 1
    assert violations[0].path == included
    assert expected_fragment in violations[0].message


def test_structural_harness_reports_published_docs_hygiene_failures(tmp_path: Path) -> None:
    baseline = tmp_path / "tools/baselines/retired_docs.txt"
    baseline.parent.mkdir(parents=True)
    baseline.write_text("", encoding="utf-8")
    bad_page = _write_doc(
        tmp_path / "docs",
        "reference/leaked.rst",
        "Title\n=====\n\nSee ``../../tools/harness.py``.\n\n"
        ".. rubric:: References\n\n- Ref.\n\n"
        "After\n<<<<<\n\nBody.\n",
    )

    failures = HARNESS["find_retired_doc_violations"](tmp_path)

    assert len(failures) == 2
    assert all(failure.path == bad_page for failure in failures)
    messages = "\n".join(failure.message for failure in failures)
    assert "Repository-internal path" in messages
    assert "appears after References" in messages


def _build_sphinx_fixture(site: Path) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [
            sys.executable,
            "-m",
            "tools.docs_build",
            "--mode",
            "source",
            "--source-dir",
            str(site),
            "--output-dir",
            str(site.parent / "html"),
        ],
        cwd=ROOT,
        env=os.environ.copy(),
        capture_output=True,
        text=True,
        timeout=60,
    )


def _create_sphinx_site(tmp_path: Path) -> Path:
    site = tmp_path / "docs"
    site.mkdir(parents=True)
    (site / "conf.py").write_text(
        f"import sys\nsys.path.insert(0, {str(ROOT)!r})\n"
        "extensions = ['sphinx.ext.autodoc', 'tools.docs_policy']\n"
        "project = 'Hygiene fixture'\n",
        encoding="utf-8",
    )
    scenarios = site / "screenshots" / "scenarios"
    scenarios.mkdir(parents=True)
    (scenarios / "example.py").write_text(
        "class Example:\n    name = 'example'\n", encoding="utf-8"
    )
    (site / "index.rst").write_text(
        "Fixture\n=======\n\n.. image:: /_generated/screenshots/example.png\n\n"
        ".. toctree::\n\n   contributing\n",
        encoding="utf-8",
    )
    (site / "contributing.rst").write_text(
        "Contributing\n============\n\nRun ``python tools/harness.py lint``.\n",
        encoding="utf-8",
    )
    return site


@pytest.mark.parametrize(
    ("defect", "diagnostic"),
    [
        (
            "\n.. rubric:: References\n\n- Ref.\n\nTrailing\n--------\n\nText.\n",
            "appears after References",
        ),
        (
            "\n.. rubric:: References\n\n- Ref.\n\nTrailing\n<<<<<<<<\n\nText.\n",
            "appears after References",
        ),
        (
            "\n.. rubric:: References\n\n- Ref.\n\n.. rubric:: Further analysis\n\nText.\n",
            "Rubric heading 'Further analysis' appears after References",
        ),
        (
            "\n.. rubric:: References\n\n- Ref.\n\n"
            ".. figure:: /_generated/screenshots/example.png\n   :alt: Trailing\n",
            "Figure or image appears after References",
        ),
        (
            "\n.. rubric:: References\n\n- Ref.\n\n"
            ".. image:: /_generated/screenshots/example.png\n",
            "Figure or image appears after References",
        ),
        (
            "\nRun ``tools/agent_eval/run_eval.py``.\n",
            "Repository-internal path",
        ),
        (
            "\nSee ``../../tools/harness.py``.\n",
            "Repository-internal path",
        ),
        (
            "\nSee `internal <https://github.com/BenHuddart/asymmetry/blob/main/tools/harness.py>`_.\n",
            "Repository-internal path",
        ),
    ],
)
def test_sphinx_docs_policy_rejects_hygiene_defects(
    tmp_path: Path, defect: str, diagnostic: str
) -> None:
    site = _create_sphinx_site(tmp_path)
    with (site / "index.rst").open("a", encoding="utf-8") as stream:
        stream.write(defect)

    result = _build_sphinx_fixture(site)

    assert result.returncode != 0, result.stdout + result.stderr
    assert diagnostic in result.stdout + result.stderr


def test_sphinx_docs_policy_rejects_included_and_literalinclude_defects(tmp_path: Path) -> None:
    site = _create_sphinx_site(tmp_path)
    _write_doc(
        site,
        "_includes/post_refs.inc",
        "Included section\n----------------\n\nText.\n",
    )
    with (site / "index.rst").open("a", encoding="utf-8") as stream:
        stream.write(
            "\n.. rubric:: References\n\n- Ref.\n\n.. include:: /_includes/post_refs.inc\n"
        )

    result = _build_sphinx_fixture(site)

    assert result.returncode != 0, result.stdout + result.stderr
    assert "appears after References" in result.stdout + result.stderr

    site2 = _create_sphinx_site(tmp_path / "case2")
    _write_doc(tmp_path / "case2", "tools/demo.py", "VALUE = 1\n")
    with (site2 / "index.rst").open("a", encoding="utf-8") as stream:
        stream.write("\n.. literalinclude:: ../tools/demo.py\n   :language: python\n")

    result2 = _build_sphinx_fixture(site2)

    assert result2.returncode != 0, result2.stdout + result2.stderr
    assert "Repository-internal path" in result2.stdout + result2.stderr

    site3 = _create_sphinx_site(tmp_path / "case3")
    _write_doc(site3, "_includes/tools_leak.inc", "Run ``../tools/harness.py``.\n")
    with (site3 / "index.rst").open("a", encoding="utf-8") as stream:
        stream.write("\n.. include:: /_includes/tools_leak.inc\n")

    result3 = _build_sphinx_fixture(site3)

    assert result3.returncode != 0, result3.stdout + result3.stderr
    assert "Repository-internal path" in result3.stdout + result3.stderr


def test_sphinx_docs_policy_allows_contributing_comments_sliced_include_and_code(
    tmp_path: Path,
) -> None:
    site = _create_sphinx_site(tmp_path)
    _write_doc(
        site,
        "_includes/sliced.inc",
        "keep-start\n- Ref from slice.\nkeep-end\nExcluded\n--------\n\nSee tools/harness.py.\n",
    )
    with (site / "index.rst").open("a", encoding="utf-8") as stream:
        stream.write(
            "\n.. Maintainer note: run tools/harness.py locally.\n\n"
            "See https://example.org/tools/guide.html for third-party docs.\n\n"
            ".. rubric:: References\n\n"
            ".. include:: /_includes/sliced.inc\n"
            "   :start-after: keep-start\n"
            "   :end-before: keep-end\n\n"
            "..\n   .. image:: /_generated/screenshots/example.png\n\n"
            ".. code:: rst\n\n   .. image:: /_generated/screenshots/example.png\n\n"
            "- .. code-block:: rst\n\n     .. image:: /_generated/screenshots/example.png\n"
        )

    result = _build_sphinx_fixture(site)

    assert result.returncode == 0, result.stdout + result.stderr

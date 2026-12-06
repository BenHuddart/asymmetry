"""Run the shared, fresh Sphinx HTML gate without importing Sphinx in the harness."""

from __future__ import annotations

import argparse
import re
import shutil
import subprocess
import sys
from collections import Counter
from html.parser import HTMLParser
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DOCS_HTML_DIR = ROOT / "docs" / "_build" / "html"
DOCS_PAGE_SIZE_BUDGET_BYTES = 600_000
_UNUSED_FONT_DIRS = ("Lato", "RobotoSlab")
_UNUSED_CSS_FONT_PREFIXES = ("lato-", "roboto-slab-")
_DOCUTILS_COLLISION_ID_RE = re.compile(r"^id\d+$")

# Anchors pinned by tools/docs_browser.mjs apiMathCases.
BROWSER_API_MATH_ANCHORS: dict[str, tuple[str, ...]] = {
    "api/fitting/models.html": (
        "asymmetry.core.fitting.models.abragam",
        "asymmetry.core.fitting.models.risch_kehr",
    ),
    "api/fitting/sc.html": (
        "asymmetry.core.fitting.sc.bcs.delta_generalized",
        "asymmetry.core.fitting.sc.models.sc_two_gap_ss",
    ),
}


def prune_unused_theme_fonts(html_dir: Path = DOCS_HTML_DIR) -> list[str]:
    """Remove unreferenced Lato and RobotoSlab font assets when custom CSS replaces theme fonts."""
    static_dir = html_dir / "_static"
    custom_css = static_dir / "custom.css"
    if not custom_css.is_file() or "font-family:" not in custom_css.read_text(encoding="utf-8"):
        return []
    removed: list[str] = []
    fonts_dir = static_dir / "fonts"
    for family in _UNUSED_FONT_DIRS:
        target = fonts_dir / family
        if target.is_dir():
            for child in sorted(target.rglob("*")):
                if child.is_file():
                    removed.append(child.relative_to(html_dir).as_posix())
            shutil.rmtree(target)
    if fonts_dir.is_dir() and not any(fonts_dir.iterdir()):
        fonts_dir.rmdir()
    css_fonts_dir = static_dir / "css" / "fonts"
    if css_fonts_dir.is_dir():
        for font_file in sorted(css_fonts_dir.iterdir()):
            if font_file.is_file() and font_file.name.lower().startswith(_UNUSED_CSS_FONT_PREFIXES):
                removed.append(font_file.relative_to(html_dir).as_posix())
                font_file.unlink()
    return sorted(removed)


def prune_stale_api_html(source_dir: Path, html_dir: Path = DOCS_HTML_DIR) -> list[str]:
    """Remove stale built HTML pages under ``api/`` whose ``.rst`` source no longer exists."""
    api_html = html_dir / "api"
    if not api_html.is_dir():
        return []
    api_src = source_dir / "api"
    expected = (
        {p.relative_to(api_src).with_suffix(".html") for p in api_src.rglob("*.rst")}
        if api_src.is_dir()
        else set()
    )
    removed: list[str] = []
    for page in sorted(api_html.rglob("*.html")):
        if page.relative_to(api_html) not in expected:
            page.unlink()
            removed.append(page.relative_to(html_dir).as_posix())
    for directory in sorted(
        (p for p in api_html.rglob("*") if p.is_dir()),
        key=lambda p: len(p.parts),
        reverse=True,
    ):
        if not any(directory.iterdir()):
            directory.rmdir()
    return removed


def oversized_docs_pages(
    html_dir: Path = DOCS_HTML_DIR, budget_bytes: int = DOCS_PAGE_SIZE_BUDGET_BYTES
) -> list[str]:
    """List over-budget HTML pages, largest first."""
    oversized = [(p, p.stat().st_size) for p in html_dir.rglob("*.html")]
    oversized.sort(key=lambda item: item[1], reverse=True)
    return [
        f"{p.relative_to(html_dir).as_posix()} ({size / 1000:.1f} KB)"
        for p, size in oversized
        if size > budget_bytes
    ]


class _ApiHtmlAudit(HTMLParser):
    """Inspect a single built API HTML page without cross-tag regex matching."""

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.all_ids: set[str] = set()
        self.section_id_counts: Counter[str] = Counter()
        self.section_headings: list[tuple[str, str]] = []
        self.empty_inits: list[str] = []
        self.private_params: list[str] = []

        self._section_stack: list[dict[str, object]] = []
        self._heading_depth = 0
        self._heading_chunks: list[str] = []
        self._in_headerlink = False

        self._pending_init_id: str | None = None
        self._active_init_id: str | None = None
        self._active_init_dd_depth = 0
        self._active_init_has_text = False

        self._sig_param_depth = 0
        self._param_name_depth = 0
        self._param_pre_depth = 0

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        attr_map = dict(attrs)
        elem_id = attr_map.get("id")
        if elem_id:
            self.all_ids.add(elem_id)
        classes = set((attr_map.get("class") or "").split())

        if tag == "section":
            if elem_id:
                self.section_id_counts[elem_id] += 1
            self._section_stack.append({"id": elem_id or "", "captured": False})
        elif tag in ("h1", "h2", "h3", "h4", "h5", "h6"):
            if self._section_stack and not self._section_stack[-1]["captured"]:
                self._heading_depth += 1
                if self._heading_depth == 1:
                    self._heading_chunks = []
        elif tag == "a" and "headerlink" in classes and self._heading_depth:
            self._in_headerlink = True

        if tag == "dt":
            self._pending_init_id = elem_id if elem_id and elem_id.endswith(".__init__") else None
        elif tag == "dd":
            if self._active_init_id is not None:
                self._active_init_dd_depth += 1
            elif self._pending_init_id is not None:
                self._active_init_id = self._pending_init_id
                self._active_init_dd_depth = 1
                self._active_init_has_text = False
                self._pending_init_id = None
        elif tag == "dl":
            # A nested <dl> inside an active <dd> belongs to the outer description;
            # otherwise clear any stale pending constructor marker.
            if self._active_init_id is None:
                self._pending_init_id = None

        if tag == "em" and "sig-param" in classes:
            self._sig_param_depth += 1
        elif self._sig_param_depth and tag == "span":
            if "n" in classes and not self._param_name_depth:
                self._param_name_depth = 1
            elif self._param_name_depth:
                self._param_name_depth += 1
                if "pre" in classes and not self._param_pre_depth:
                    self._param_pre_depth = 1
                elif self._param_pre_depth:
                    self._param_pre_depth += 1

    def handle_endtag(self, tag: str) -> None:
        if tag == "section" and self._section_stack:
            self._section_stack.pop()
        elif tag in ("h1", "h2", "h3", "h4", "h5", "h6") and self._heading_depth:
            self._heading_depth -= 1
            if self._heading_depth == 0 and self._section_stack:
                current = self._section_stack[-1]
                current["captured"] = True
                heading = " ".join("".join(self._heading_chunks).split())
                if current["id"] and heading:
                    self.section_headings.append((str(current["id"]), heading))
        elif tag == "a" and self._in_headerlink:
            self._in_headerlink = False

        if tag == "dd" and self._active_init_id is not None:
            self._active_init_dd_depth -= 1
            if self._active_init_dd_depth == 0:
                if not self._active_init_has_text:
                    self.empty_inits.append(self._active_init_id)
                self._active_init_id = None

        if tag == "em" and self._sig_param_depth:
            self._sig_param_depth -= 1
        elif tag == "span" and self._sig_param_depth:
            if self._param_pre_depth:
                self._param_pre_depth -= 1
            if self._param_name_depth:
                self._param_name_depth -= 1

    def handle_data(self, data: str) -> None:
        if self._heading_depth and not self._in_headerlink:
            self._heading_chunks.append(data)
        if self._active_init_id is not None and data.strip():
            self._active_init_has_text = True
        if self._param_pre_depth and data.startswith("_"):
            self.private_params.append(data)


def api_html_defects(
    html_dir: Path = DOCS_HTML_DIR, *, require_browser_anchors: bool = False
) -> list[str]:
    """Check built API reference HTML for autodoc noise, duplicate anchors, and pinned IDs."""
    api_dir = html_dir / "api"
    if not api_dir.is_dir():
        return []
    defects: list[str] = []
    ids_by_page: dict[str, set[str]] = {}
    for page in sorted(api_dir.rglob("*.html")):
        rel = page.relative_to(html_dir).as_posix()
        text = page.read_text(encoding="utf-8")
        if "QMetaObject" in text:
            defects.append(f"{rel}: leaks Qt QMetaObject repr")
        if "Built-in immutable sequence" in text:
            defects.append(f"{rel}: leaks Python tuple.__doc__")
        if "int(x=0)" in text or "Convert a number or string to an integer" in text:
            defects.append(f"{rel}: leaks Python int.__doc__")

        audit = _ApiHtmlAudit()
        audit.feed(text)
        audit.close()
        ids_by_page[rel] = audit.all_ids

        for sec_id, count in sorted(audit.section_id_counts.items()):
            if count > 1:
                defects.append(f"{rel}: duplicate section id #{sec_id} ({count} occurrences)")
        seen_headings: set[str] = set()
        for sec_id, heading in audit.section_headings:
            key = heading.casefold()
            if _DOCUTILS_COLLISION_ID_RE.match(sec_id) and key in seen_headings:
                defects.append(f"{rel}: duplicate heading section anchor #{sec_id} ({heading!r})")
            seen_headings.add(key)
        for init_id in audit.empty_inits:
            defects.append(f"{rel}: empty __init__ entry ({init_id})")
        for param in audit.private_params:
            defects.append(f"{rel}: private signature parameter {param!r}")

    if require_browser_anchors:
        for rel, anchors in BROWSER_API_MATH_ANCHORS.items():
            page_ids = ids_by_page.get(rel)
            if page_ids is None:
                defects.append(f"{rel}: missing required browser apiMathCases page")
                continue
            for anchor in anchors:
                if anchor not in page_ids:
                    defects.append(f"{rel}: missing browser apiMathCases anchor #{anchor}")
    return defects


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("source", "publish", "pages"), required=True)
    parser.add_argument("--source-dir", type=Path, default=ROOT / "docs")
    parser.add_argument("--output-dir", type=Path, default=DOCS_HTML_DIR)
    args = parser.parse_args(argv)
    sources_dir = args.output_dir / "_sources"
    if sources_dir.is_dir() and not sources_dir.is_symlink():
        shutil.rmtree(sources_dir)
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "sphinx",
            "-E",
            "-a",
            "-W",
            "--keep-going",
            "-N",
            "-D",
            f"docs_build_mode={args.mode}",
            "-d",
            str(args.output_dir.parent / "doctrees"),
            "-b",
            "html",
            str(args.source_dir),
            str(args.output_dir),
        ],
        check=False,
    )
    if result.returncode:
        return result.returncode
    prune_unused_theme_fonts(args.output_dir)
    prune_stale_api_html(args.source_dir, args.output_dir)
    if sources_dir.is_dir() and not any(sources_dir.iterdir()):
        sources_dir.rmdir()
    oversized = oversized_docs_pages(args.output_dir)
    for entry in oversized:
        print(
            f"[docs] page exceeds {DOCS_PAGE_SIZE_BUDGET_BYTES // 1000} KB: {entry}",
            file=sys.stderr,
        )
    require_browser_anchors = args.source_dir.resolve() == (ROOT / "docs").resolve()
    defects = api_html_defects(args.output_dir, require_browser_anchors=require_browser_anchors)
    for defect in defects:
        print(f"[docs] API HTML defect: {defect}", file=sys.stderr)
    return int(bool(oversized or defects))


if __name__ == "__main__":
    raise SystemExit(main())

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

# Internal WiMDA routine/unit identifiers that must never appear in rendered API docs.
INTERNAL_WIMDA_IDENTIFIERS: tuple[str, ...] = (
    "RatioButtonClick",
    "SetBgButtonClick",
    "Chi2UpdateClick",
    "Rgoodfit",
    "MusrFun",
    "rotfreq",
    "fgFB",
    "itPrevious",
    "FreqDiff1exact",
    "FreqDiff2exact",
    "RFresonanceMuPlusProtonExact",
    "ZFdipgen",
    "ZFdipole",
    "parabpkextrap",
    "PeriodMappingUnit",
    "evfactor",
    "nptsME",
    "CorrFn",
)
_INTERNAL_WIMDA_RE = re.compile(
    r"\b(?:" + "|".join(re.escape(name) for name in INTERNAL_WIMDA_IDENTIFIERS) + r")\b"
)
_BLOCK_BOUNDARY_TAGS = frozenset(
    {
        "article",
        "aside",
        "blockquote",
        "br",
        "dd",
        "div",
        "dl",
        "dt",
        "figcaption",
        "figure",
        "footer",
        "h1",
        "h2",
        "h3",
        "h4",
        "h5",
        "h6",
        "header",
        "hr",
        "li",
        "main",
        "nav",
        "ol",
        "p",
        "pre",
        "section",
        "table",
        "tbody",
        "td",
        "tfoot",
        "th",
        "thead",
        "tr",
        "ul",
    }
)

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
        self.duplicate_heading_collisions: list[tuple[str, str]] = []
        self.empty_inits: list[str] = []
        self.private_params: list[str] = []
        self.wimda_identifiers: set[str] = set()

        self._skip_text_depth = 0
        self._text_chunks: list[str] = []

        self._root_headings: set[str] = set()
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

    def _flush_text(self) -> None:
        if not self._text_chunks:
            return
        block = "".join(self._text_chunks)
        self._text_chunks.clear()
        for match in _INTERNAL_WIMDA_RE.finditer(block):
            self.wimda_identifiers.add(match.group(0))

    def close(self) -> None:
        super().close()
        self._flush_text()

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        attr_map = dict(attrs)
        elem_id = attr_map.get("id")
        if elem_id:
            self.all_ids.add(elem_id)
        classes = set((attr_map.get("class") or "").split())

        if tag in ("script", "style"):
            self._flush_text()
            self._skip_text_depth += 1
        elif tag in _BLOCK_BOUNDARY_TAGS:
            self._flush_text()

        if tag == "section":
            if elem_id:
                self.section_id_counts[elem_id] += 1
            self._section_stack.append(
                {"id": elem_id or "", "captured": False, "seen_headings": set()}
            )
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
        if tag in ("script", "style") and self._skip_text_depth:
            self._skip_text_depth -= 1
        elif tag in _BLOCK_BOUNDARY_TAGS:
            self._flush_text()
        if tag == "section" and self._section_stack:
            self._section_stack.pop()
        elif tag in ("h1", "h2", "h3", "h4", "h5", "h6") and self._heading_depth:
            self._heading_depth -= 1
            if self._heading_depth == 0 and self._section_stack:
                current = self._section_stack[-1]
                current["captured"] = True
                heading = " ".join("".join(self._heading_chunks).split())
                if heading:
                    key = heading.casefold()
                    sec_id = str(current["id"])
                    # Scope collision checks to the enclosing section (catching both
                    # duplicate sibling headings and child headings repeating their
                    # parent's title, while allowing distinct nested sections such as
                    # Preparation -> Examples and Fitting -> Examples).
                    parent_seen: set[str] = (
                        self._section_stack[-2]["seen_headings"]  # type: ignore[assignment]
                        if len(self._section_stack) >= 2
                        else self._root_headings
                    )
                    if sec_id and _DOCUTILS_COLLISION_ID_RE.match(sec_id) and key in parent_seen:
                        self.duplicate_heading_collisions.append((sec_id, heading))
                    parent_seen.add(key)
                    current_seen: set[str] = current["seen_headings"]  # type: ignore[assignment]
                    current_seen.add(key)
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
        if not self._skip_text_depth:
            self._text_chunks.append(data)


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
        for sec_id, heading in audit.duplicate_heading_collisions:
            defects.append(f"{rel}: duplicate heading section anchor #{sec_id} ({heading!r})")
        for init_id in audit.empty_inits:
            defects.append(f"{rel}: empty __init__ entry ({init_id})")
        for param in audit.private_params:
            defects.append(f"{rel}: private signature parameter {param!r}")
        for ident in sorted(audit.wimda_identifiers):
            defects.append(f"{rel}: leaks internal WiMDA identifier {ident!r}")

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
    # Clean _sources/ and api/ before `-E -a` so removed API pages never linger
    # while pages from any configured source_suffix are regenerated by Sphinx.
    for stale_dir in (sources_dir, args.output_dir / "api"):
        if stale_dir.is_dir() and not stale_dir.is_symlink():
            shutil.rmtree(stale_dir)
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

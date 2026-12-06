"""Run the shared, fresh Sphinx HTML gate without importing Sphinx in the harness."""

from __future__ import annotations

import argparse
import re
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DOCS_HTML_DIR = ROOT / "docs" / "_build" / "html"
DOCS_PAGE_SIZE_BUDGET_BYTES = 600_000
_UNUSED_FONT_DIRS = ("Lato", "RobotoSlab")
_UNUSED_CSS_FONT_PREFIXES = ("lato-", "roboto-slab-")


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


_EMPTY_INIT_RE = re.compile(r'<dt[^>]*id="([^"]*\.__init__)"[^>]*>.*?</dt>\s*<dd>\s*</dd>', re.S)
_DUPLICATE_SECTION_ID_RE = re.compile(r'<section[^>]*id="(id\d+)"')
_PRIVATE_SIG_PARAM_RE = re.compile(
    r'<em class="sig-param"><span class="n"><span class="pre">(_[^<]+)</span>'
)


def api_html_defects(html_dir: Path = DOCS_HTML_DIR) -> list[str]:
    """Check built API reference HTML for autodoc noise and markup regressions."""
    api_dir = html_dir / "api"
    if not api_dir.is_dir():
        return []
    defects: list[str] = []
    for page in sorted(api_dir.rglob("*.html")):
        rel = page.relative_to(html_dir).as_posix()
        text = page.read_text(encoding="utf-8")
        if "QMetaObject" in text:
            defects.append(f"{rel}: leaks Qt QMetaObject repr")
        if "Built-in immutable sequence" in text:
            defects.append(f"{rel}: leaks Python tuple.__doc__")
        if "int(x=0)" in text or "Convert a number or string to an integer" in text:
            defects.append(f"{rel}: leaks Python int.__doc__")
        for anchor in _DUPLICATE_SECTION_ID_RE.findall(text):
            defects.append(f"{rel}: duplicate section anchor #{anchor}")
        for init_id in _EMPTY_INIT_RE.findall(text):
            defects.append(f"{rel}: empty __init__ entry ({init_id})")
        for param in _PRIVATE_SIG_PARAM_RE.findall(text):
            defects.append(f"{rel}: private signature parameter {param!r}")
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
    if sources_dir.is_dir() and not any(sources_dir.iterdir()):
        sources_dir.rmdir()
    oversized = oversized_docs_pages(args.output_dir)
    for entry in oversized:
        print(
            f"[docs] page exceeds {DOCS_PAGE_SIZE_BUDGET_BYTES // 1000} KB: {entry}",
            file=sys.stderr,
        )
    defects = api_html_defects(args.output_dir)
    for defect in defects:
        print(f"[docs] API HTML defect: {defect}", file=sys.stderr)
    return int(bool(oversized or defects))


if __name__ == "__main__":
    raise SystemExit(main())

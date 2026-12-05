"""Defer render-blocking scripts in <head> and guard inline jQuery boot hooks."""

from __future__ import annotations

import re
from html.parser import HTMLParser
from pathlib import Path
from typing import Any

from sphinx.application import Sphinx

_HEAD_RE = re.compile(r"(<head\b[^>]*>)(.*?)(</head>)", re.IGNORECASE | re.DOTALL)
_SCRIPT_OPEN_RE = re.compile(r"<script\b[^>]*>", re.IGNORECASE)
_SCRIPT_BLOCK_RE = re.compile(r"(<script\b[^>]*>)(.*?)(</script>)", re.IGNORECASE | re.DOTALL)
_CLASSIC_JS_TYPES = frozenset({"", "text/javascript", "application/javascript"})


class _TagAttributes(HTMLParser):
    """Decode start-tag attributes without rewriting existing markup."""

    def __init__(self, tag: str) -> None:
        super().__init__()
        self.attributes: dict[str, str | None] = {}
        self.feed(tag)

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        self.attributes = dict(attrs)


def _defer_head_scripts(head_html: str) -> str:
    def defer_script(match: re.Match[str]) -> str:
        tag = match.group()
        attrs = _TagAttributes(tag).attributes
        if "src" not in attrs:
            return tag
        if "defer" in attrs or "async" in attrs:
            return tag
        script_type = (attrs.get("type") or "").strip().lower()
        if script_type == "module":
            return tag
        return "<script defer" + tag[7:]

    return _SCRIPT_OPEN_RE.sub(defer_script, head_html)


def _wrap_inline_jquery_scripts(html: str) -> str:
    def wrap_block(match: re.Match[str]) -> str:
        opening, body, closing = match.groups()
        attrs = _TagAttributes(opening).attributes
        if "src" in attrs:
            return match.group()
        script_type = (attrs.get("type") or "").strip().lower()
        if script_type not in _CLASSIC_JS_TYPES:
            return match.group()
        if "jQuery(" not in body or "DOMContentLoaded" in body:
            return match.group()
        # Deferred <head> scripts run before DOMContentLoaded, so wrapping
        # theme/search jQuery boot calls preserves execution order cleanly.
        return (
            f'{opening}\ndocument.addEventListener("DOMContentLoaded", function () {{\n'
            f"{body.strip()}\n}});\n{closing}"
        )

    return _SCRIPT_BLOCK_RE.sub(wrap_block, html)


def _patch_html_file(path: Path) -> bool:
    """Defer external <head> scripts and guard inline jQuery boot calls."""
    original = path.read_text(encoding="utf-8")
    patched = _HEAD_RE.sub(
        lambda m: m.group(1) + _defer_head_scripts(m.group(2)) + m.group(3),
        original,
        count=1,
    )
    patched = _wrap_inline_jquery_scripts(patched)
    if patched == original:
        return False
    path.write_text(patched, encoding="utf-8")
    return True


def _on_build_finished(app: Sphinx, exception: Exception | None) -> None:
    if exception is not None or app.builder.name not in ("html", "dirhtml"):
        return
    for html_path in Path(app.outdir).rglob("*.html"):
        _patch_html_file(html_path)


def setup(app: Sphinx) -> dict[str, Any]:
    app.connect("build-finished", _on_build_finished)
    return {"parallel_read_safe": True, "parallel_write_safe": True}

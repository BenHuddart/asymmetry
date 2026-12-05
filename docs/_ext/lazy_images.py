"""Reserve image space, load lead figures eagerly, and serve WebP via <picture>."""

from __future__ import annotations

import re
import shutil
from html import escape, unescape
from html.parser import HTMLParser
from pathlib import Path
from typing import Any
from urllib.parse import unquote, urlsplit, urlunsplit

from sphinx.application import Sphinx
from sphinx.util.images import get_image_size

from docs.screenshots.capture import write_webp_sidecar

_IMG_TAG_RE = re.compile(r"<img\b[^>]*>", re.IGNORECASE)
_PICTURE_BLOCK_RE = re.compile(r"<picture\b[^>]*>.*?</picture>", re.IGNORECASE | re.DOTALL)
_GENERATED_WEBP_PICTURE_RE = re.compile(
    r'<picture><source type="image/webp" srcset="([^"]+)">(<img\b[^>]*>)</picture>',
    re.IGNORECASE,
)
_ARTICLE_BODY_OPEN_RE = re.compile(
    r'<[a-z]+\b[^>]*\bitemprop=["\']articleBody["\'][^>]*>', re.IGNORECASE
)
_VOID_ELEMENTS = frozenset(
    {
        "area",
        "base",
        "br",
        "col",
        "embed",
        "hr",
        "img",
        "input",
        "link",
        "meta",
        "param",
        "source",
        "track",
        "wbr",
    }
)
# Roughly the opening screen (450-500 words) of visible article prose before a
# lead figure; deeper figures stay lazy so off-screen images never compete for
# initial bandwidth.
_LEAD_IMAGE_MAX_VISIBLE_CHARS = 3000


class TagAttributes(HTMLParser):
    """Decode start-tag attributes without rewriting existing HTML markup."""

    def __init__(self, tag: str):
        super().__init__()
        self.attributes: dict[str, str | None] = {}
        self.feed(tag)

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        self.attributes = dict(attrs)


class _LeadTextCounter(HTMLParser):
    """Count initially visible text characters before a candidate lead image."""

    def __init__(self) -> None:
        super().__init__()
        self.chars = 0
        self.article_depth = 1
        self._skip_depth = 0
        self._seen_reduction_step = False

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if self.article_depth <= 0:
            return
        lower = tag.lower()
        is_void = lower in _VOID_ELEMENTS
        if not is_void:
            self.article_depth += 1
        if self._skip_depth > 0:
            if not is_void:
                self._skip_depth += 1
            return
        if is_void:
            return
        classes = (dict(attrs).get("class") or "").split()
        if lower in ("details", "script", "style"):
            self._skip_depth = 1
        elif "reduction-step" in classes:
            if self._seen_reduction_step:
                self._skip_depth = 1
            else:
                self._seen_reduction_step = True

    def handle_endtag(self, tag: str) -> None:
        if self.article_depth <= 0:
            return
        if tag.lower() in _VOID_ELEMENTS:
            return
        self.article_depth -= 1
        if self._skip_depth > 0:
            self._skip_depth -= 1

    def handle_data(self, data: str) -> None:
        if self.article_depth <= 0 or self._skip_depth > 0:
            return
        collapsed = " ".join(data.split())
        if collapsed:
            self.chars += len(collapsed)


def _lead_image_offset(html: str) -> int | None:
    """Return the start offset of the first qualifying lead content image."""
    article_open = _ARTICLE_BODY_OPEN_RE.search(html)
    if article_open is None:
        return None
    body_start = article_open.end()
    for match in _IMG_TAG_RE.finditer(html, body_start):
        attrs = TagAttributes(match.group()).attributes
        if "logo" in (attrs.get("class") or "").split():
            continue
        counter = _LeadTextCounter()
        counter.feed(html[body_start : match.start()])
        if counter.article_depth > 0 and counter.chars <= _LEAD_IMAGE_MAX_VISIBLE_CHARS:
            return match.start()
        return None
    return None


def _webp_matches_png(png_path: Path, webp_path: Path) -> bool:
    """Return True when ``webp_path`` decodes to the exact RGBA pixels of ``png_path``."""
    from PIL import Image, UnidentifiedImageError

    try:
        with Image.open(png_path) as png_img, Image.open(webp_path) as webp_img:
            if webp_img.format != "WEBP" or webp_img.size != png_img.size:
                return False
            return webp_img.convert("RGBA").tobytes() == png_img.convert("RGBA").tobytes()
    except (OSError, SyntaxError, UnidentifiedImageError, Image.DecompressionBombError):
        return False


def _stage_webp_siblings(srcdir: Path, outdir: Path, images: dict[str, str]) -> int:
    """Stage pixel-verified ``.webp`` siblings next to Sphinx-copied PNGs in ``_images/``.

    If a sibling ``.webp`` exists beside the source PNG and decodes to identical
    RGBA pixels, it is copied directly. If the sibling ``.webp`` is stale or
    mismatched (for example a leftover stub beside a verified capture), the
    staged ``.webp`` is re-encoded from the validated PNG so stale pixels can
    never be served.
    """
    images_dir = outdir / "_images"
    staged = 0
    for src, dest in images.items():
        src_path = srcdir / src
        if src_path.suffix.lower() != ".png":
            continue
        dest_webp = images_dir / Path(dest).with_suffix(".webp")
        src_webp = src_path.with_suffix(".webp")
        if not src_webp.is_file():
            dest_webp.unlink(missing_ok=True)
            continue
        dest_webp.parent.mkdir(parents=True, exist_ok=True)
        if _webp_matches_png(src_path, src_webp):
            shutil.copyfile(src_webp, dest_webp)
        else:
            write_webp_sidecar(src_path, dest=dest_webp)
        staged += 1
    return staged


def _unwrap_stale_webp_pictures(html: str, html_dir: Path) -> str:
    """Unwrap generated WebP ``<picture>`` tags whose ``.webp`` asset is absent."""

    def reconcile(match: re.Match[str]) -> str:
        srcset, img_tag = match.groups()
        source = urlsplit(unescape(srcset))
        if not source.scheme and not source.netloc and source.path:
            if (html_dir / unquote(source.path)).is_file():
                return match.group()
        return img_tag

    return _GENERATED_WEBP_PICTURE_RE.sub(reconcile, html)


def _patch_html_file(path: Path) -> bool:
    """Reserve image dimensions, load lead figures eagerly, and wrap WebP siblings."""
    original = path.read_text(encoding="utf-8")
    reconciled = _unwrap_stale_webp_pictures(original, path.parent)
    lead_offset = _lead_image_offset(reconciled)
    picture_spans = [m.span() for m in _PICTURE_BLOCK_RE.finditer(reconciled)]

    def image_layout(match: re.Match[str]) -> str:
        tag = match.group()
        attrs = TagAttributes(tag).attributes
        additions = []
        if "loading" not in attrs:
            is_logo = "logo" in (attrs.get("class") or "").split()
            loading = "eager" if (is_logo or match.start() == lead_offset) else "lazy"
            additions.append(f'loading="{loading}"')
        if "decoding" not in attrs:
            additions.append('decoding="async"')
        source = urlsplit(attrs.get("src") or "")
        local_path: Path | None = None
        if not source.scheme and not source.netloc and source.path:
            local_path = path.parent / unquote(source.path)
            size = get_image_size(local_path)
            if size and not any(key in attrs for key in ("width", "height")):
                width, height = size
                additions.extend((f'width="{width}"', f'height="{height}"'))
        patched_img = "<img " + " ".join(additions) + tag[4:] if additions else tag
        in_picture = any(start <= match.start() < end for start, end in picture_spans)
        if (
            not in_picture
            and local_path is not None
            and source.path.lower().endswith(".png")
            and local_path.with_suffix(".webp").is_file()
        ):
            webp_src = urlunsplit(
                (
                    source.scheme,
                    source.netloc,
                    source.path[:-4] + ".webp",
                    source.query,
                    source.fragment,
                )
            )
            return (
                f'<picture><source type="image/webp" srcset="{escape(webp_src, quote=True)}">'
                f"{patched_img}</picture>"
            )
        return patched_img

    patched = _IMG_TAG_RE.sub(image_layout, reconciled)
    if patched == original:
        return False
    path.write_text(patched, encoding="utf-8")
    return True


def _on_build_finished(app: Sphinx, exception: Exception | None) -> None:
    if exception is not None or app.builder.name not in ("html", "dirhtml"):
        return
    _stage_webp_siblings(Path(app.srcdir), Path(app.outdir), app.builder.images)
    for html_path in Path(app.outdir).rglob("*.html"):
        _patch_html_file(html_path)


def setup(app: Sphinx) -> dict[str, Any]:
    app.connect("build-finished", _on_build_finished)
    return {"parallel_read_safe": True, "parallel_write_safe": True}

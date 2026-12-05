"""Image layout reserves source dimensions before deferred assets arrive."""

from html.parser import HTMLParser

from PIL import Image

from docs._ext.lazy_images import _patch_html_file, _stage_webp_siblings


class Images(HTMLParser):
    def __init__(self, markup):
        super().__init__()
        self.tags = []
        self.pictures = []
        self._in_picture = False
        self.feed(markup)

    def handle_starttag(self, tag, attrs):
        attr_map = dict(attrs)
        if tag == "picture":
            self._in_picture = True
            self.pictures.append({"sources": [], "imgs": []})
        elif tag == "source" and self._in_picture:
            self.pictures[-1]["sources"].append(attr_map)
        elif tag == "img":
            self.tags.append(attr_map)
            if self._in_picture:
                self.pictures[-1]["imgs"].append(attr_map)

    def handle_endtag(self, tag):
        if tag == "picture":
            self._in_picture = False


def test_reserve_raster_and_svg_dimensions_without_losing_percentage_style(tmp_path):
    Image.new("RGB", (640, 320)).save(tmp_path / "figure.png")
    (tmp_path / "diagram.svg").write_text(
        '<svg xmlns="http://www.w3.org/2000/svg" width="800" height="200" viewBox="0 0 800 200"></svg>'
    )
    page = tmp_path / "index.html"
    page.write_text(
        '<img src="figure.png" class="logo"/>'
        '<img src="figure.png" style="width: 100%;" alt="Counts &amp; errors" />'
        '<img src="diagram.svg" />'
    )
    assert _patch_html_file(page)
    logo, figure, diagram = Images(page.read_text()).tags
    for tag in (logo, figure):
        assert (tag["width"], tag["height"]) == ("640", "320")
    assert logo["loading"] == "eager"
    assert figure["loading"] == "lazy"
    assert figure["style"] == "width: 100%;"
    assert figure["alt"] == "Counts & errors"
    assert (diagram["width"], diagram["height"]) == ("800", "200")
    assert not _patch_html_file(page)


def test_preserve_authored_dimensions_and_remote_images(tmp_path):
    page = tmp_path / "index.html"
    page.write_text(
        '<img src="https://example.invalid/plot.png" width="20" height="10" loading="eager" />'
    )
    _patch_html_file(page)
    (tag,) = Images(page.read_text()).tags
    assert (tag["width"], tag["height"], tag["loading"]) == ("20", "10", "eager")


def test_lead_article_image_loads_eagerly_and_later_or_deep_images_stay_lazy(tmp_path):
    Image.new("RGB", (640, 320)).save(tmp_path / "lead.png")
    Image.new("RGB", (640, 320)).save(tmp_path / "later.png")
    page = tmp_path / "guide.html"
    page.write_text(
        '<nav><img src="lead.png" class="logo" /></nav>'
        '<div itemprop="articleBody">'
        "<h1>Guide</h1><p>Short introduction.</p>"
        '<div class="reduction-guide">'
        '<div class="reduction-step"><p>Visible first step.</p></div>'
        '<div class="reduction-step"><p>' + ("collapsed " * 500) + "</p></div>"
        "</div>"
        '<figure><img src="lead.png" alt="Lead" /></figure>'
        '<figure><img src="later.png" alt="Later" /></figure>'
        "</div>"
    )
    assert _patch_html_file(page)
    logo, lead, later = Images(page.read_text()).tags
    assert logo["loading"] == "eager"
    assert lead["loading"] == "eager"
    assert later["loading"] == "lazy"

    deep = tmp_path / "deep.html"
    deep.write_text(
        '<div itemprop="articleBody"><h1>Deep</h1><p>'
        + ("prose " * 700)
        + '</p><figure><img src="lead.png" alt="Deep figure" /></figure></div>'
    )
    assert _patch_html_file(deep)
    (deep_img,) = Images(deep.read_text()).tags
    assert deep_img["loading"] == "lazy"


def test_webp_sibling_wraps_local_png_in_picture_and_is_idempotent(tmp_path):
    Image.new("RGB", (320, 200), (20, 40, 60)).save(tmp_path / "shot.png")
    Image.new("RGB", (320, 200), (20, 40, 60)).save(
        tmp_path / "shot.webp", format="WEBP", lossless=True, quality=100, method=4
    )
    Image.new("RGB", (16, 16)).save(tmp_path / "icon.png")
    (tmp_path / "diagram.svg").write_text(
        '<svg xmlns="http://www.w3.org/2000/svg" width="400" height="100" viewBox="0 0 400 100"></svg>'
    )
    page = tmp_path / "page.html"
    page.write_text(
        '<div itemprop="articleBody">'
        '<img src="shot.png" style="width: 100%;" alt="Shot" />'
        '<img src="icon.png" alt="No webp" />'
        '<img src="diagram.svg" alt="Vector" />'
        "</div>"
    )
    assert _patch_html_file(page)
    parsed = Images(page.read_text())
    assert len(parsed.pictures) == 1
    pic = parsed.pictures[0]
    assert pic["sources"] == [{"type": "image/webp", "srcset": "shot.webp"}]
    (wrapped_img,) = pic["imgs"]
    assert (wrapped_img["width"], wrapped_img["height"]) == ("320", "200")
    assert wrapped_img["loading"] == "eager"
    assert wrapped_img["decoding"] == "async"
    assert wrapped_img["style"] == "width: 100%;"
    assert len(parsed.tags) == 3
    assert not _patch_html_file(page)


def test_stage_webp_siblings_matches_disambiguated_sphinx_destinations(tmp_path):
    srcdir = tmp_path / "src"
    outdir = tmp_path / "out"
    (srcdir / "a").mkdir(parents=True)
    (srcdir / "b").mkdir(parents=True)
    Image.new("RGB", (8, 8), (10, 20, 30)).save(srcdir / "a/shot.png")
    Image.new("RGB", (8, 8), (10, 20, 30)).save(
        srcdir / "a/shot.webp", format="WEBP", lossless=True, quality=100, method=4
    )
    Image.new("RGB", (8, 8), (200, 40, 50)).save(srcdir / "b/shot.png")
    # Deliberately stale/mismatched WebP beside b/shot.png: staging must re-encode from PNG.
    Image.new("RGB", (4, 4), (0, 0, 0)).save(
        srcdir / "b/shot.webp", format="WEBP", lossless=True, quality=100, method=4
    )
    Image.new("RGB", (8, 8)).save(srcdir / "a/only.png")
    (srcdir / "a/diagram.svg").write_text("<svg/>")

    staged = _stage_webp_siblings(
        srcdir,
        outdir,
        {
            "a/shot.png": "shot.png",
            "b/shot.png": "shot1.png",
            "a/only.png": "only.png",
            "a/diagram.svg": "diagram.svg",
        },
    )
    assert staged == 2
    with Image.open(outdir / "_images/shot.webp") as img_a:
        assert img_a.size == (8, 8)
        assert img_a.getpixel((0, 0)) == (10, 20, 30)
    with Image.open(outdir / "_images/shot1.webp") as img_b:
        assert img_b.size == (8, 8)
        assert img_b.getpixel((0, 0)) == (200, 40, 50)
    assert not (outdir / "_images/only.webp").exists()


def test_incremental_build_unwraps_stale_webp_picture_on_unchanged_page(tmp_path):
    import subprocess
    import sys
    from pathlib import Path

    root = Path(__file__).resolve().parents[2]
    src = tmp_path / "src"
    out = tmp_path / "html"
    doctrees = tmp_path / "doctrees"
    src.mkdir()
    (src / "conf.py").write_text(
        f"import sys\nsys.path.insert(0, {str(root)!r})\n"
        f"sys.path.insert(0, {str(root / 'docs/_ext')!r})\n"
        "extensions = ['lazy_images']\n"
        "project = 'Incremental WebP'\n"
    )
    png = src / "shared.png"
    webp = src / "shared.webp"
    Image.new("RGB", (64, 32), (10, 80, 140)).save(png, "PNG")
    Image.new("RGB", (64, 32), (10, 80, 140)).save(
        webp, format="WEBP", lossless=True, quality=100, method=4
    )
    (src / "index.rst").write_text(
        "Home\n====\n\n.. image:: shared.png\n\n.. toctree::\n\n   unchanged\n"
    )
    (src / "unchanged.rst").write_text("Unchanged\n=========\n\n.. image:: shared.png\n")

    cmd = [sys.executable, "-m", "sphinx", "-b", "html", "-d", str(doctrees), str(src), str(out)]
    subprocess.run(cmd, check=True, capture_output=True, text=True, timeout=60)
    assert (out / "_images/shared.webp").is_file()
    for page in ("index.html", "unchanged.html"):
        parsed = Images((out / page).read_text(encoding="utf-8"))
        assert len(parsed.pictures) == 1
        assert parsed.pictures[0]["sources"] == [
            {"type": "image/webp", "srcset": "_images/shared.webp"}
        ]

    # Remove the WebP sidecar and touch only index.rst so unchanged.rst is not rewritten by Sphinx.
    webp.unlink()
    (src / "index.rst").write_text(
        "Home\n====\n\nUpdated intro.\n\n.. image:: shared.png\n\n.. toctree::\n\n   unchanged\n"
    )
    subprocess.run(cmd, check=True, capture_output=True, text=True, timeout=60)
    assert not (out / "_images/shared.webp").exists()
    for page in ("index.html", "unchanged.html"):
        html = (out / page).read_text(encoding="utf-8")
        parsed = Images(html)
        assert parsed.pictures == []
        assert "<picture>" not in html
        imgs = [t for t in parsed.tags if t.get("src") == "_images/shared.png"]
        assert len(imgs) == 1
        assert (imgs[0]["width"], imgs[0]["height"]) == ("64", "32")

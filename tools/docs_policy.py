"""Sphinx policy for source, preview, and Pages builds."""

import enum
import inspect
import os
from pathlib import Path

from docutils import nodes
from sphinx import addnodes, version_info
from sphinx.errors import ConfigError
from sphinx.ext.autodoc import ALL, INSTANCEATTR
from sphinx.util import logging

from docs.screenshots.capture import (
    check_screenshot_references,
    missing_screenshots,
    scenario_names_from_source,
)
from docs.screenshots.capture_corpus import _static_scenarios_by_module, corpus_capture_problem
from tools.harness_retired_docs import (
    INTERNAL_TOOLS_PATH_EXEMPT,
    find_internal_tools_path_violations,
    find_tools_path_match,
    is_published_rst,
)

try:
    from sphinx.ext.autodoc._sentinels import INSTANCE_ATTR as _SPHINX_INSTANCE_ATTR
except ImportError:
    _SPHINX_INSTANCE_ATTR = INSTANCEATTR

_INSTANCE_ATTR_SENTINELS = (INSTANCEATTR, _SPHINX_INSTANCE_ATTR)

logger = logging.getLogger(__name__)


# No inventories are acquired during any mode. These authored external
# objects retain their readable names without links; local targets stay strict.
OFFLINE_EXTERNAL_REFERENCES = (
    ("py:class", "numpy.random.Generator"),
    ("py:class", "numpy.ndarray"),
    ("py:class", "numpy.typing.NDArray"),
    ("py:func", "scipy.optimize.least_squares"),
    ("py:func", "numpy.fft.rfft"),
    ("py:func", "numpy.linalg.eigvalsh"),
    ("py:class", "enum.Enum"),
    ("py:class", "abc.ABC"),
    ("py:class", "pathlib.Path"),
    ("py:class", "PySide6.QtWidgets.QWidget"),
    ("py:class", "PySide6.QtWidgets.QDialog"),
    ("py:class", "PySide6.QtWidgets.QMainWindow"),
    ("py:class", "PySide6.QtCore.QSettings"),
    ("py:mod", "iminuit"),
    ("py:mod", "warnings"),
)


def configure(app, config):
    if config.docs_build_mode not in ("source", "publish", "pages"):
        raise ConfigError(f"Unknown docs_build_mode: {config.docs_build_mode!r}")
    config.intersphinx_mapping = {}
    if version_info >= (7, 3):
        config.show_warning_types = True
    config.nitpicky = True
    config.nitpick_ignore = list(OFFLINE_EXTERNAL_REFERENCES)
    config.autodoc_typehints = "none"
    config.napoleon_google_docstring = True
    config.napoleon_use_param = False
    config.napoleon_use_rtype = False
    docs = Path(app.srcdir)
    scenarios = docs / "screenshots/scenarios"
    problems = check_screenshot_references(docs, scenarios)
    if config.docs_build_mode != "source":
        problems.extend(
            f"missing screenshot: {n}"
            for n in missing_screenshots(docs / "_generated/screenshots", scenarios)
        )
    if problems:
        raise ConfigError("Screenshot contract failed:\n" + "\n".join(problems))
    logger.info(
        "[docs] mode=%s; external inventories disabled (offline limitation)", config.docs_build_mode
    )
    logger.info(
        "[docs] declared external references without inventory links: %s",
        ", ".join(f"{kind}:{target}" for kind, target in OFFLINE_EXTERNAL_REFERENCES),
    )


def generated_images(app, doctree):
    images = list(doctree.findall(nodes.image))
    if not images:
        return
    docs = Path(app.srcdir)
    scenarios = docs / "screenshots/scenarios"
    ordinary_dir = docs / "_generated/screenshots"
    corpus_dir = docs / "_generated/corpus_screenshots"
    registered = {ordinary_dir / f"{name}.png" for name in scenario_names_from_source(scenarios)}
    registered.update(
        corpus_dir / f"{name}.png"
        for names in _static_scenarios_by_module(scenarios / "corpus").values()
        for name in names
    )
    mode = app.config.docs_build_mode
    omitted = []
    for node in images:
        uri = node["uri"]
        if "://" in uri or uri.startswith("data:"):
            continue
        # Registry identity follows the declared path, before symlinks resolve;
        # an alias cannot turn an unknown generated name into a registered asset.
        parent = (
            docs if uri.startswith(("/", "\\")) else Path(app.env.doc2path(app.env.docname)).parent
        )
        path = Path(os.path.abspath(parent / uri.lstrip("/\\")))
        if (
            any(path.is_relative_to(directory) for directory in (ordinary_dir, corpus_dir))
            and path not in registered
        ):
            logger.warning(
                "Generated image has no registered scenario: %s",
                path.relative_to(docs).as_posix(),
                location=node,
                type="docs",
                subtype="asset",
            )
        if mode == "pages" and path in registered and path.is_relative_to(corpus_dir):
            problem = corpus_capture_problem(path)
            if problem:
                logger.warning(problem, location=node, type="docs", subtype="asset")
        if mode == "source" and path in registered and not path.is_file():
            notice = nodes.admonition(classes=["note"])
            notice += nodes.title(text="Optional generated screenshot")
            notice += nodes.paragraph(
                text="This screenshot has not been captured for the source build."
            )
            node.replace_self(notice)
            omitted.append(path.name)
    if omitted:
        logger.info(
            "[docs] %s: optional registered images omitted (%d): %s",
            app.env.docname,
            len(omitted),
            ", ".join(omitted),
        )


def rendered_markup(app, doctree):
    """Reject valid RST that accidentally exposes role syntax or initial lists."""
    for node in doctree.findall(nodes.Text):
        if ":math:`" in str(node) and not isinstance(
            node.parent, (nodes.literal, nodes.literal_block)
        ):
            logger.warning(
                "Literal math role in prose; separate mathematics from emphasis",
                location=node.parent,
                type="docs",
                subtype="markup",
            )
    for reference in doctree.findall(
        lambda node: isinstance(node, (nodes.footnote, nodes.citation))
    ):
        for node in reference.findall(nodes.enumerated_list):
            if node["enumtype"] in ("upperalpha", "loweralpha"):
                logger.warning(
                    "Alphabetic list in a reference; escape the first author initial",
                    location=node,
                    type="docs",
                    subtype="markup",
                )


def _walk_post_references(doctree):
    """Yield `(node, message)` for sections, figures, images, or duplicate rubrics after References."""
    references_seen = False
    findings = []

    def visit(node, section_depth):
        nonlocal references_seen
        if isinstance(node, (addnodes.desc_content, nodes.comment)):
            return
        if isinstance(node, nodes.rubric):
            title = node.astext().strip()
            if references_seen:
                findings.append(
                    (
                        node,
                        f"Rubric heading {title!r} appears after References; move it above References.",
                    )
                )
            elif title.casefold() == "references":
                references_seen = True
            return
        if isinstance(node, nodes.section):
            title_node = node.next_node(nodes.title)
            title = title_node.astext().strip() if title_node is not None else ""
            if references_seen:
                findings.append(
                    (
                        node,
                        f"Section heading {title!r} appears after References; move it above References.",
                    )
                )
                return
            if section_depth <= 1 and title.casefold() == "references":
                references_seen = True
            for child in node.children:
                visit(child, section_depth + 1)
            return
        if isinstance(node, (nodes.figure, nodes.image)):
            if references_seen:
                findings.append(
                    (
                        node,
                        "Figure or image appears after References; move it into its owning section above References.",
                    )
                )
            return
        if isinstance(node, nodes.Element):
            for child in node.children:
                visit(child, section_depth)

    visit(doctree, 0)
    return findings


def published_docs_hygiene(app, doctree):
    """Enforce post-References placement (on the parsed doctree) and internal tools/ path rules."""
    docs_dir = Path(app.srcdir)
    source_path = Path(app.env.doc2path(app.env.docname))
    if not is_published_rst(source_path, docs_dir):
        return

    for node, message in _walk_post_references(doctree):
        logger.warning(message, location=node, type="docs", subtype="hygiene")

    if source_path.relative_to(docs_dir).as_posix() in INTERNAL_TOOLS_PATH_EXEMPT:
        return

    reported_paths: set[str] = set()
    for violation in find_internal_tools_path_violations(source_path, docs_dir):
        matched = find_tools_path_match(violation.message)
        if matched is not None:
            reported_paths.add(matched)
        location = (
            (app.env.docname, violation.line)
            if violation.path.resolve() == source_path.resolve()
            else f"{violation.path}:{violation.line}"
        )
        logger.warning(violation.message, location=location, type="docs", subtype="hygiene")

    for text_node in doctree.findall(nodes.Text):
        if isinstance(text_node.parent, nodes.comment):
            continue
        matched = find_tools_path_match(str(text_node))
        if matched is not None and matched not in reported_paths:
            reported_paths.add(matched)
            logger.warning(
                "Repository-internal path %r in published docs; describe user-facing behaviour instead.",
                matched,
                location=text_node.parent,
                type="docs",
                subtype="hygiene",
            )

    for ref_node in doctree.findall(nodes.reference):
        uri = ref_node.get("refuri")
        if not uri:
            continue
        matched = find_tools_path_match(uri)
        if matched is not None and matched not in reported_paths:
            reported_paths.add(matched)
            logger.warning(
                "Repository-internal path %r in published docs; describe user-facing behaviour instead.",
                matched,
                location=ref_node,
                type="docs",
                subtype="hygiene",
            )


def _strip_private_signature_params(app, what, name, obj, options, signature, return_annotation):
    """Hide leading-underscore internal parameters from public API signatures."""
    if signature is None or what not in ("class", "exception", "function", "method"):
        return None
    if "_" not in signature:
        return None
    try:
        parsed = inspect.signature(obj)
    except (TypeError, ValueError):
        return None
    params = list(parsed.parameters.values())
    if not any(param.name.startswith("_") for param in params):
        return None
    public_params = [
        param.replace(annotation=inspect.Parameter.empty)
        for param in params
        if not param.name.startswith("_")
    ]
    if what == "method" and public_params and public_params[0].name in ("self", "cls"):
        public_params = public_params[1:]
    cleaned = inspect.Signature(public_params)
    return (str(cleaned), return_annotation)


def _skip_private_and_qt_members(app, what, name, obj, skip, options):
    """Exclude Qt meta-object handles and private attrs; keep dataclass/Enum fields."""
    if name == "staticMetaObject":
        return True
    if name.startswith("_") and not (name.startswith("__") and name.endswith("__")):
        return True
    if options is not None:
        excluded = (
            options.get("exclude_members") if isinstance(options, dict) else options.exclude_members
        )
        if excluded is ALL or (excluded and name in excluded):
            return True
    if skip and what == "class" and not name.startswith("_"):
        if (
            any(obj is sentinel for sentinel in _INSTANCE_ATTR_SENTINELS)
            or isinstance(obj, enum.Enum)
            or isinstance(obj, (int, float, str, bool, bytes, tuple, frozenset, type(None)))
        ):
            return False
    return skip


def setup(app):
    app.add_config_value("docs_build_mode", "source", "env", types=[str])
    app.connect("config-inited", configure, priority=100)
    # Run hygiene before generated_images (priority 100) replaces missing source-mode images.
    app.connect("doctree-read", published_docs_hygiene, priority=50)
    app.connect("doctree-read", generated_images, priority=100)
    app.connect("doctree-read", rendered_markup)
    app.connect("autodoc-process-signature", _strip_private_signature_params)
    app.connect("autodoc-skip-member", _skip_private_and_qt_members)
    return {"parallel_read_safe": True, "parallel_write_safe": True}

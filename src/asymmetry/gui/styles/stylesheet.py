"""Render the BENCH application stylesheet from shared style definitions."""

from __future__ import annotations

import re
from pathlib import Path

from asymmetry.gui.styles import tokens

_TEMPLATE_NAME = "bench.qss"
_PLACEHOLDER = re.compile(r"@([A-Z][A-Z0-9_]*)@")

_RESOURCE_DIR = Path(__file__).resolve().parents[2] / "resources"
_STYLESHEET_VALUES = {
    "HEADER_PT": str(tokens.SIZE_HEADER),
    "STATUS_PT": str(tokens.SIZE_STATUS),
    "SPIN_UP_ARROW": (_RESOURCE_DIR / "spin_up_arrow.svg").as_posix(),
    "SPIN_DOWN_ARROW": (_RESOURCE_DIR / "spin_down_arrow.svg").as_posix(),
    "CHECKMARK": (_RESOURCE_DIR / "checkmark.svg").as_posix(),
}


def substitute_tokens(template: str) -> str:
    """Replace every ``@TOKEN@`` placeholder with its theme value.

    Raises:
        KeyError: if a placeholder names an unknown theme value.
    """

    def _sub(match: re.Match[str]) -> str:
        name = match.group(1)
        value = _STYLESHEET_VALUES.get(name, getattr(tokens, name, None))
        if not isinstance(value, str):
            raise KeyError(f"bench.qss references unknown theme token @{name}@")
        return value

    return _PLACEHOLDER.sub(_sub, template)


def load_template() -> str:
    """Return the raw ``bench.qss`` template text (disk first, then resources).

    Mirrors the dual lookup the app relies on: the on-disk path for source and
    editable installs, and ``importlib.resources`` for a frozen (PyInstaller)
    build where ``__file__`` paths do not resolve into the bundled package tree.
    """
    path = Path(__file__).parent / _TEMPLATE_NAME
    try:
        return path.read_text(encoding="utf-8")
    except OSError:
        pass

    try:
        from importlib.resources import files

        resource = files("asymmetry.gui.styles").joinpath(_TEMPLATE_NAME)
        if resource.is_file():
            return resource.read_text(encoding="utf-8")
    except (ImportError, ModuleNotFoundError, TypeError, AttributeError, OSError):
        pass

    return ""


def render_bench_stylesheet() -> str:
    """Return the rendered BENCH stylesheet, or ``""`` if unavailable.

    A templating typo (a placeholder naming a missing token) makes
    :func:`substitute_tokens` raise — which a test catches loudly — but at
    runtime we must never crash app startup over chrome, so the production entry
    point degrades to bare Fusion (``""``) instead, matching the prior loader's
    "ugly but runs" failure mode.
    """
    template = load_template()
    if not template:
        return ""
    try:
        return substitute_tokens(template)
    except KeyError:
        return ""

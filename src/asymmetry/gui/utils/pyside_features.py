"""Classify known modules for PySide without reading their source."""

from __future__ import annotations

import sys

#: Large libraries whose Python files never name PySide6.
LIBRARIES_WITHOUT_PYSIDE = frozenset({"h5py", "numpy", "pyparsing", "scipy"})


def skip_known_source_scans() -> None:
    """Answer PySide's per-module source check for modules whose answer is known.

    After each import, PySide searches the module's source for "PySide6". Modules
    that name it keep their own choice of ``__feature__`` options, and the rest
    inherit the choice of the last module that touched Qt. Asymmetry and
    Matplotlib's Qt canvas always use the default names. Packaged builds have no
    source to search, and run the launcher as ``__main__``. User plugins and all
    other modules still reach PySide's own check.

    The check is private to PySide, so a version whose check differs is left alone.
    """
    try:
        from shibokensupport import feature
    except ImportError:
        return
    search_source = getattr(feature, "_mod_uses_pyside", None)
    code = getattr(search_source, "__code__", None)
    if (
        code is None
        or code.co_varnames[: code.co_argcount] != ("module",)
        or "getsource" not in code.co_names
        or "PySide6" not in code.co_consts
    ):
        return
    without_pyside = LIBRARIES_WITHOUT_PYSIDE | sys.stdlib_module_names

    def uses_pyside(module) -> bool:
        # sys.modules can hold None and nameless objects, which PySide also visits.
        name = str(getattr(module, "__name__", ""))
        package = name.partition(".")[0]
        if package in ("asymmetry", "__main__") or name.startswith("matplotlib.backends."):
            return True
        return package not in without_pyside and search_source(module)

    feature._mod_uses_pyside = uses_pyside

"""Classify known modules for PySide without reading their source."""

from __future__ import annotations

import sys

#: Large libraries whose Python files never name PySide6.
LIBRARIES_WITHOUT_PYSIDE = frozenset({"h5py", "numpy", "pyparsing", "scipy"})


def _always_uses_default_names(name: str) -> bool:
    return name.partition(".")[0] == "asymmetry" or name.startswith("matplotlib.backends.")


class _DefaultNamesRecorder:
    """Record the default selection for the application's Qt modules before they run.

    PySide 6.8.3 to 6.10.1 do not see imports made while another import runs
    (PYSIDE-3250), and an unrecorded module inherits a plugin's selection. The
    import system asks every ``sys.meta_path`` entry about nested imports too.
    """

    def __init__(self, selections: dict[str, int]) -> None:
        self._selections = selections

    def find_spec(self, name: str, path=None, target=None) -> None:
        """Record *name* and leave finding the module to the other entries."""
        if _always_uses_default_names(name):
            self._selections.setdefault(name, 0)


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
    selections = getattr(feature, "pyside_feature_dict", None)
    if (
        code is None
        or not isinstance(selections, dict)
        or code.co_varnames[: code.co_argcount] != ("module",)
        or "getsource" not in code.co_names
        or "PySide6" not in code.co_consts
    ):
        return
    without_pyside = LIBRARIES_WITHOUT_PYSIDE | sys.stdlib_module_names

    def uses_pyside(module) -> bool:
        # sys.modules can hold None and nameless objects, which PySide also visits.
        name = str(getattr(module, "__name__", ""))
        return name.partition(".")[0] not in without_pyside and search_source(module)

    feature._mod_uses_pyside = uses_pyside
    for name in ("__main__", *filter(_always_uses_default_names, list(sys.modules))):
        selections.setdefault(name, 0)
    sys.meta_path.insert(0, _DefaultNamesRecorder(selections))

"""Structural checks for GUI export dialogs and orchestration."""

import ast
import re
from collections.abc import Iterable
from pathlib import Path

from harness_checks import HarnessFailure

GLEPLOT_IMPORT_RE = re.compile(r"""import_module\(\s*["']gleplot["']\s*\)""")
GLE_PREVIEW_DEF_RE = re.compile(r"^\s*def\s+_show_gle_preview\b")


def find_bespoke_gle_export_violations(paths: Iterable[Path]) -> list[HarnessFailure]:
    """Return GLE export sequences outside the shared export helper."""

    failures: list[HarnessFailure] = []
    for path in paths:
        for lineno, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
            if "compile_gle(" in line:
                failures.append(
                    HarnessFailure(
                        path,
                        lineno,
                        (
                            "Direct `compile_gle(` call (synchronous subprocess on the "
                            "GUI thread). Export via "
                            "`asymmetry.gui.utils.gle_export.run_gle_export`."
                        ),
                    )
                )
            if GLEPLOT_IMPORT_RE.search(line):
                failures.append(
                    HarnessFailure(
                        path,
                        lineno,
                        (
                            "Bespoke dynamic gleplot import. "
                            "`run_gle_export` owns the import and its failure dialog."
                        ),
                    )
                )
            if GLE_PREVIEW_DEF_RE.match(line):
                failures.append(
                    HarnessFailure(
                        path,
                        lineno,
                        (
                            "Bespoke `_show_gle_preview` implementation. Use "
                            "`asymmetry.gui.utils.gle_export.post_export_view` "
                            "(editor with static-preview fallback)."
                        ),
                    )
                )
    return failures


def find_literal_save_dialog_paths(paths: Iterable[Path]) -> list[HarnessFailure]:
    """Return save dialogs seeded with a nonempty string or f-string literal."""
    failures = []
    for path in paths:
        source = path.read_text(encoding="utf-8")
        if "getSaveFileName" not in source:
            continue
        for node in ast.walk(ast.parse(source, filename=str(path))):
            match node:
                case ast.Call(
                    func=ast.Attribute(attr="getSaveFileName") | ast.Name(id="getSaveFileName"),
                    args=args,
                    keywords=keywords,
                ):
                    seed = (
                        args[2]
                        if len(args) > 2
                        else next((kw.value for kw in keywords if kw.arg == "dir"), None)
                    )
                case _:
                    continue
            if (
                isinstance(seed, ast.Constant)
                and isinstance(seed.value, str)
                and seed.value
                or isinstance(seed, ast.JoinedStr)
                and seed.values
            ):
                failures.append(
                    HarnessFailure(
                        path,
                        node.lineno,
                        "Save dialog starts from a literal path. "
                        "Use `default_export_path` or `default_project_path`.",
                    )
                )
    return failures

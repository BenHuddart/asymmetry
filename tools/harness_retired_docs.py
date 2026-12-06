"""Retired planning locations, shrinking baseline, and published-docs hygiene checks."""

from __future__ import annotations

import posixpath
import re
from pathlib import Path

try:
    from harness_checks import HarnessFailure
except ImportError:
    from tools.harness_checks import HarnessFailure

ROOT = Path(__file__).resolve().parents[1]
RETIRED_DOC_PATHS = (
    "docs/plans",
    "docs/porting",
    "docs/studies",
    "docs/audit",
    "docs/investigations",
    "docs/PLANS.md",
)
RETIRED_DOCS_BASELINE = Path("tools/baselines/retired_docs.txt")

# Directories under docs/ that are generated, partial includes, or auto-generated API docs.
SKIPPED_PUBLISHED_DOCS_PARTS = frozenset(
    {"api", "_build", "_generated", "_includes", "screenshots"}
)
# Contributor-facing pages that legitimately document repository tooling commands.
INTERNAL_TOOLS_PATH_EXEMPT = frozenset({"contributing.rst"})

_UNDERLINE_RE = re.compile(r"^([=\-~^\"`#*+':._])\1{2,}\s*$")
_CODE_BLOCK_RE = re.compile(r"^\.\.\s+(?:code-block|literalinclude|math)::")
_RUBRIC_REFERENCES_RE = re.compile(r"^\.\.\s+rubric::\s+References\s*$", re.IGNORECASE)
_FIGURE_OR_IMAGE_RE = re.compile(r"^\s*\.\.\s+(?:figure|image)::")
_URL_RE = re.compile(r"https?://\S+")
_TOOLS_PATH_RE = re.compile(r"(?:^|[\s(`\"'\[])(tools/(?:[A-Za-z0-9_./-]+)?)")


def is_published_rst(path: Path, docs_dir: Path) -> bool:
    """Return True for authored, non-API published .rst files under *docs_dir*."""
    if path.suffix != ".rst" or not path.is_file():
        return False
    try:
        relative = path.relative_to(docs_dir)
    except ValueError:
        return False
    return not any(
        part in SKIPPED_PUBLISHED_DOCS_PARTS or part.startswith(".") or part == "__pycache__"
        for part in relative.parts
    )


def _iter_non_code_lines(lines: list[str]):
    """Yield (1-based line number, text) for lines outside RST code/math/literal blocks."""
    in_block = False
    block_indent = 0
    for lineno, line in enumerate(lines, 1):
        stripped = line.lstrip()
        indent = len(line) - len(stripped)
        if in_block:
            if stripped and indent <= block_indent:
                in_block = False
            else:
                continue
        if _CODE_BLOCK_RE.match(stripped):
            in_block = True
            block_indent = indent
            continue
        yield lineno, line
        if stripped.endswith("::") and not stripped.startswith(".. "):
            in_block = True
            block_indent = indent


def find_post_references_violations(path: Path) -> list[HarnessFailure]:
    """Reject sections, figures, images, or duplicate References after page References."""
    lines = path.read_text(encoding="utf-8").splitlines()
    non_code = dict(_iter_non_code_lines(lines))
    seen_underlines: list[str] = []
    references_line: int | None = None
    failures: list[HarnessFailure] = []

    lineno = 1
    while lineno <= len(lines):
        if lineno not in non_code:
            lineno += 1
            continue
        line = lines[lineno - 1]

        if not line.startswith(" ") and _RUBRIC_REFERENCES_RE.match(line):
            if references_line is None:
                references_line = lineno
            else:
                failures.append(
                    HarnessFailure(
                        path,
                        lineno,
                        f"Duplicate References rubric after line {references_line}; keep one References block at the end of the page.",
                    )
                )
            lineno += 1
            continue

        is_heading = (
            bool(line.strip())
            and not line.startswith(" ")
            and not line.startswith(".. ")
            and not _UNDERLINE_RE.match(line)
            and lineno < len(lines)
            and (lineno + 1) in non_code
            and bool(_UNDERLINE_RE.match(lines[lineno]))
        )
        if is_heading:
            underline_char = lines[lineno][0]
            if underline_char not in seen_underlines:
                seen_underlines.append(underline_char)
            depth = seen_underlines.index(underline_char)
            title = line.strip()
            if references_line is not None:
                failures.append(
                    HarnessFailure(
                        path,
                        lineno,
                        f"Section heading {title!r} appears after References (line {references_line}); move it above References.",
                    )
                )
            elif title.casefold() == "references" and depth <= 1:
                references_line = lineno
            lineno += 2
            continue

        if references_line is not None and _FIGURE_OR_IMAGE_RE.match(line):
            failures.append(
                HarnessFailure(
                    path,
                    lineno,
                    f"Figure or image appears after References (line {references_line}); move it into its owning section above References.",
                )
            )
        lineno += 1

    return failures


def find_internal_tools_path_violations(path: Path, docs_dir: Path) -> list[HarnessFailure]:
    """Reject repository-internal tools/ path references in published user docs."""
    relative = path.relative_to(docs_dir).as_posix()
    if relative in INTERNAL_TOOLS_PATH_EXEMPT:
        return []
    failures: list[HarnessFailure] = []
    for lineno, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        cleaned = _URL_RE.sub("", line)
        match = _TOOLS_PATH_RE.search(cleaned)
        if match:
            failures.append(
                HarnessFailure(
                    path,
                    lineno,
                    f"Repository-internal path {match.group(1)!r} in published docs; describe user-facing behaviour instead.",
                )
            )
    return failures


def check_published_rst_file(path: Path, docs_dir: Path) -> list[HarnessFailure]:
    """Run all published-documentation hygiene checks on one .rst file."""
    if not is_published_rst(path, docs_dir):
        return []
    return [
        *find_post_references_violations(path),
        *find_internal_tools_path_violations(path, docs_dir),
    ]


def find_published_docs_hygiene_violations(docs_dir: Path) -> list[HarnessFailure]:
    """Scan all published non-API .rst files under *docs_dir*."""
    if not docs_dir.is_dir():
        return []
    failures: list[HarnessFailure] = []
    for path in sorted(docs_dir.rglob("*.rst")):
        failures.extend(check_published_rst_file(path, docs_dir))
    return failures


def find_retired_doc_violations(root: Path = ROOT) -> list[HarnessFailure]:
    """Reject new historical plans, require baseline shrinkage, and check published docs hygiene."""

    baseline = root / RETIRED_DOCS_BASELINE
    if not baseline.is_file():
        return [HarnessFailure(baseline, 0, "Missing retired-docs baseline.")]
    failures: list[HarnessFailure] = []
    entries: set[str] = set()
    previous = ""
    for line, relative in enumerate(baseline.read_text(encoding="utf-8").splitlines(), 1):
        path = Path(relative)
        if (
            not relative
            or relative != relative.strip()
            or path.is_absolute()
            or "\\" in relative
            or ".." in path.parts
            or path.as_posix() != relative
            or not any(relative == p or relative.startswith(f"{p}/") for p in RETIRED_DOC_PATHS)
            or relative <= previous
        ):
            failures.append(
                HarnessFailure(
                    baseline,
                    line,
                    "Malformed retired-docs baseline entry; use strictly sorted, unique repo-relative POSIX file paths in retired locations.",
                )
            )
        else:
            entries.add(relative)
            if not (root / relative).is_file():
                failures.append(
                    HarnessFailure(
                        baseline,
                        line,
                        f"Retired file {relative} is gone; delete line {line} from {RETIRED_DOCS_BASELINE} so it cannot return.",
                    )
                )
        previous = relative
    for relative in RETIRED_DOC_PATHS:
        location = root / relative
        paths = [location] if location.is_file() else sorted(location.rglob("*"))
        for path in paths:
            parts = path.relative_to(root).parts
            if not path.is_file() or any(p.startswith(".") or p == "__pycache__" for p in parts):
                continue
            if path.relative_to(root).as_posix() not in entries:
                failures.append(
                    HarnessFailure(
                        path,
                        0,
                        "New file in a retired planning location; plans go in a GitHub issue, lasting content in the owning Sphinx page, a regression test, or an invariant comment.",
                    )
                )
    return (
        failures
        + find_retired_doc_links(root)
        + find_published_docs_hygiene_violations(root / "docs")
    )


def find_retired_doc_links(root: Path) -> list[HarnessFailure]:
    """Reject explicit local Markdown/RST targets, not prose or historical URLs."""
    targets = re.compile(
        r"\]\(([^)\s]+)(?:\s+[^)]*)?\)|^\s*\[[^\]]+\]:\s*(\S+)"
        r"|<([^<>\s]+)>|^\s*\.\.\s+(?:include|literalinclude)::\s*(\S+)"
        r"|:doc:`([^`]+)`"
    )
    paths = list(root.glob("*"))
    for directory in ("docs", "tools", "tests", "src", ".github", ".claude"):
        paths.extend((root / directory).rglob("*"))
    failures = []
    for path in paths:
        relative = path.relative_to(root)
        if (
            not path.is_file()
            or path.suffix not in {".md", ".rst"}
            or any(
                (p.startswith(".") and p not in {".github", ".claude"})
                or p in {"_build", "_generated", "__pycache__"}
                for p in relative.parts
            )
        ):
            continue
        for line, text in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
            for match in targets.finditer(text):
                target = next(value for value in match.groups() if value is not None)
                target = target.rsplit("<", 1)[-1].rstrip(">")
                if re.match(r"(?:[a-zA-Z][a-zA-Z0-9+.-]*:|//|#)", target):
                    continue
                target = target.split("#", 1)[0]
                parent = relative.parent.as_posix()
                if target.startswith("/"):
                    parent = "docs" if match.group(4) or match.group(5) else "."
                resolved = posixpath.normpath(posixpath.join(parent, target.lstrip("/")))
                if match.group(5) and resolved == "docs/PLANS":
                    resolved += ".md"
                if any(resolved == p or resolved.startswith(p + "/") for p in RETIRED_DOC_PATHS):
                    failures.append(
                        HarnessFailure(
                            path,
                            line,
                            "Local link targets retired planning material; use its maintained owner or issue.",
                        )
                    )
    return failures

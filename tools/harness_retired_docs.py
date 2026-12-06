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

# Full docutils RST section adornment character set (all 32 ASCII punctuation marks).
_ADORNMENT_CHARS = re.escape("!\"#$%&'()*+,-./:;<=>?@[\\]^_`{|}~")
_UNDERLINE_RE = re.compile(rf"^([{_ADORNMENT_CHARS}])\1{{2,}}\s*$")
_NON_RENDERED_DIRECTIVE_RE = re.compile(
    r"^\.\.\s+(?:code-block|code|sourcecode|literalinclude|math|raw)::"
)
_EXPLICIT_MARKUP_RE = re.compile(
    r"^\.\.\s+(?:[A-Za-z0-9_.-]+::|\[[^\]]+\]\s|_[^:]+:|__:|\|[^|]+\|\s)"
)
_INCLUDE_DIRECTIVE_RE = re.compile(r"^(\s*)\.\.\s+include::\s+(\S+)\s*$")
_INCLUDE_LITERAL_OPT_RE = re.compile(r"^\s*:(?:literal|code):")
_RUBRIC_REFERENCES_RE = re.compile(r"^\.\.\s+rubric::\s+References\s*$", re.IGNORECASE)
_FIGURE_OR_IMAGE_RE = re.compile(r"^\s*\.\.\s+(?:figure|image)::")
_URL_RE = re.compile(r"https?://\S+")
_TOOLS_PATH_RE = re.compile(r"(?:^|[\s(`\"'\[<])((?:\.\.?/)*tools/(?:[A-Za-z0-9_./-]+)?)")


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


def _is_comment_start(stripped: str) -> bool:
    """Return True for RST comment headers (`..` alone or `.. text` that is not explicit markup)."""
    if stripped == "..":
        return True
    return stripped.startswith(".. ") and not _EXPLICIT_MARKUP_RE.match(stripped)


def _resolve_include_path(source_path: Path, docs_dir: Path, target: str) -> Path:
    """Resolve an RST `.. include::` target relative to *docs_dir* (leading `/`) or *source_path*."""
    if target.startswith("/"):
        return (docs_dir / target.lstrip("/")).resolve()
    return (source_path.parent / target).resolve()


def _expand_rst_lines(
    path: Path,
    docs_dir: Path,
    *,
    _seen: frozenset[Path] = frozenset(),
    _literal: bool = False,
) -> list[tuple[Path, int, str, bool]]:
    """Return expanded `(source_path, lineno, line, is_rendered_rst)` entries across `.. include::`."""
    resolved_self = path.resolve()
    if resolved_self in _seen or not resolved_self.is_file():
        return []
    seen = _seen | {resolved_self}
    lines = path.read_text(encoding="utf-8").splitlines()
    entries: list[tuple[Path, int, str, bool]] = []

    in_non_rendered = _literal
    block_indent = -1 if _literal else 0
    idx = 0
    while idx < len(lines):
        lineno = idx + 1
        line = lines[idx]
        stripped = line.lstrip()
        indent = len(line) - len(stripped)

        if not _literal and in_non_rendered:
            if stripped and indent <= block_indent:
                in_non_rendered = False
            else:
                entries.append((path, lineno, line, False))
                idx += 1
                continue

        if _literal:
            entries.append((path, lineno, line, False))
            idx += 1
            continue

        if _is_comment_start(stripped):
            entries.append((path, lineno, line, False))
            in_non_rendered = True
            block_indent = indent
            idx += 1
            continue

        if _NON_RENDERED_DIRECTIVE_RE.match(stripped):
            entries.append((path, lineno, line, False))
            in_non_rendered = True
            block_indent = indent
            idx += 1
            continue

        include_match = _INCLUDE_DIRECTIVE_RE.match(line)
        if include_match:
            entries.append((path, lineno, line, False))
            include_indent = len(include_match.group(1))
            target = include_match.group(2)
            idx += 1
            literal_include = False
            while idx < len(lines):
                opt_line = lines[idx]
                opt_stripped = opt_line.lstrip()
                opt_indent = len(opt_line) - len(opt_stripped)
                if not opt_stripped:
                    entries.append((path, idx + 1, opt_line, False))
                    idx += 1
                    break
                if opt_indent > include_indent and opt_stripped.startswith(":"):
                    if _INCLUDE_LITERAL_OPT_RE.match(opt_line):
                        literal_include = True
                    entries.append((path, idx + 1, opt_line, False))
                    idx += 1
                    continue
                break
            included_path = _resolve_include_path(path, docs_dir, target)
            entries.extend(
                _expand_rst_lines(included_path, docs_dir, _seen=seen, _literal=literal_include)
            )
            continue

        entries.append((path, lineno, line, True))
        if stripped.endswith("::") and not stripped.startswith(".. "):
            in_non_rendered = True
            block_indent = indent
        idx += 1

    return entries


def find_post_references_violations(
    path: Path, docs_dir: Path | None = None
) -> list[HarnessFailure]:
    """Reject sections, figures, images, or duplicate References after page References."""
    base_dir = path.parent if docs_dir is None else docs_dir
    entries = _expand_rst_lines(path, base_dir)
    seen_underlines: list[str] = []
    references_line: int | None = None
    failures: list[HarnessFailure] = []

    idx = 0
    while idx < len(entries):
        src_path, lineno, line, is_rendered = entries[idx]
        if not is_rendered:
            idx += 1
            continue

        if not line.startswith(" ") and _RUBRIC_REFERENCES_RE.match(line):
            if references_line is None:
                references_line = lineno
            else:
                failures.append(
                    HarnessFailure(
                        src_path,
                        lineno,
                        f"Duplicate References rubric after line {references_line}; keep one References block at the end of the page.",
                    )
                )
            idx += 1
            continue

        next_is_underline = (
            idx + 1 < len(entries)
            and entries[idx + 1][3]
            and entries[idx + 1][0] == src_path
            and bool(_UNDERLINE_RE.match(entries[idx + 1][2]))
        )
        is_heading = (
            bool(line.strip())
            and not line.startswith(" ")
            and not line.startswith(".. ")
            and not _UNDERLINE_RE.match(line)
            and next_is_underline
        )
        if is_heading:
            underline_char = entries[idx + 1][2][0]
            if underline_char not in seen_underlines:
                seen_underlines.append(underline_char)
            depth = seen_underlines.index(underline_char)
            title = line.strip()
            if references_line is not None:
                failures.append(
                    HarnessFailure(
                        src_path,
                        lineno,
                        f"Section heading {title!r} appears after References (line {references_line}); move it above References.",
                    )
                )
            elif title.casefold() == "references" and depth <= 1:
                references_line = lineno
            idx += 2
            continue

        if references_line is not None and _FIGURE_OR_IMAGE_RE.match(line):
            failures.append(
                HarnessFailure(
                    src_path,
                    lineno,
                    f"Figure or image appears after References (line {references_line}); move it into its owning section above References.",
                )
            )
        idx += 1

    return failures


def find_internal_tools_path_violations(path: Path, docs_dir: Path) -> list[HarnessFailure]:
    """Reject repository-internal tools/ path references in published user docs and their includes."""
    relative = path.relative_to(docs_dir).as_posix()
    if relative in INTERNAL_TOOLS_PATH_EXEMPT:
        return []
    failures: list[HarnessFailure] = []
    seen_hits: set[tuple[Path, int, str]] = set()
    for src_path, lineno, line, _is_rendered in _expand_rst_lines(path, docs_dir):
        cleaned = _URL_RE.sub("", line)
        match = _TOOLS_PATH_RE.search(cleaned)
        if match:
            hit = (src_path, lineno, match.group(1))
            if hit in seen_hits:
                continue
            seen_hits.add(hit)
            failures.append(
                HarnessFailure(
                    src_path,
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
        *find_post_references_violations(path, docs_dir),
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

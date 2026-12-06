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
_LIST_BULLET_RE = re.compile(r"^(\s*)(?:[-*+]|\d+\.|#\.)\s+(.*)$")
_NON_RENDERED_DIRECTIVE_RE = re.compile(
    r"^\.\.\s+(?:code-block|code|sourcecode|literalinclude|math|raw)::"
)
_EXPLICIT_MARKUP_RE = re.compile(
    r"^\.\.\s+(?:[A-Za-z0-9_.-]+::|\[[^\]]+\]\s|_[^:]+:|__:|\|[^|]+\|\s)"
)
_INCLUDE_DIRECTIVE_RE = re.compile(r"^\.\.\s+include::\s+(\S+)\s*$")
_INCLUDE_OPTION_RE = re.compile(r"^\s*:([a-z-]+):(.*)$")
_RUBRIC_RE = re.compile(r"^\.\.\s+rubric::\s*(.*?)\s*$", re.IGNORECASE)
_FIGURE_OR_IMAGE_RE = re.compile(r"^\.\.\s+(?:figure|image)::")
_URL_RE = re.compile(r"https?://\S+")
_OWN_REPO_TOOLS_URL_RE = re.compile(
    r"https?://(?:(?:www\.)?github\.com|raw\.githubusercontent\.com)/benhuddart/asymmetry/"
    r"[^\s>`\"')\]}]*?/tools/(?:[A-Za-z0-9_./-]+)?",
    re.IGNORECASE,
)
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


def find_tools_path_match(text: str) -> str | None:
    """Return a matched repository-internal tools/ path or own-repo tools/ URL, else None."""
    own_repo = _OWN_REPO_TOOLS_URL_RE.search(text)
    if own_repo:
        return own_repo.group(0)
    cleaned = _URL_RE.sub("", text)
    match = _TOOLS_PATH_RE.search(cleaned)
    return match.group(1) if match else None


def _strip_list_prefix(line: str) -> tuple[int, str]:
    """Return `(content_indent, body)` after stripping a leading RST list-item marker if present."""
    match = _LIST_BULLET_RE.match(line)
    if match:
        body = match.group(2)
        return len(line) - len(body), body
    stripped = line.lstrip()
    return len(line) - len(stripped), stripped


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


def _slice_included_lines(
    lines: list[str],
    *,
    start_line: int | None = None,
    end_line: int | None = None,
    start_after: str | None = None,
    end_before: str | None = None,
) -> list[tuple[int, str]]:
    """Apply docutils `.. include::` slicing options while retaining 1-based line numbers."""
    indexed = list(enumerate(lines, 1))[start_line:end_line]
    if not indexed:
        return []
    if start_after is None and end_before is None:
        return indexed
    first_lineno = indexed[0][0]
    text = "\n".join(line for _, line in indexed)
    if start_after is not None:
        pos = text.find(start_after)
        if pos == -1:
            return []
        cut = pos + len(start_after)
        first_lineno += text[:cut].count("\n")
        text = text[cut:]
    if end_before is not None:
        pos = text.find(end_before)
        if pos == -1:
            return []
        text = text[:pos]
    return [(first_lineno + offset, line) for offset, line in enumerate(text.splitlines())]


def _expand_rst_lines(
    path: Path,
    docs_dir: Path,
    *,
    _seen: frozenset[Path] = frozenset(),
    _literal: bool = False,
    _start_line: int | None = None,
    _end_line: int | None = None,
    _start_after: str | None = None,
    _end_before: str | None = None,
) -> list[tuple[Path, int, str, str]]:
    """Expand `.. include::` into `(path, lineno, line, kind)` where kind is rst/code/comment."""
    resolved_self = path.resolve()
    if resolved_self in _seen or not resolved_self.is_file():
        return []
    seen = _seen | {resolved_self}
    raw_lines = path.read_text(encoding="utf-8").splitlines()
    numbered = _slice_included_lines(
        raw_lines,
        start_line=_start_line,
        end_line=_end_line,
        start_after=_start_after,
        end_before=_end_before,
    )
    entries: list[tuple[Path, int, str, str]] = []

    block_kind: str | None = "code" if _literal else None
    block_indent = -1 if _literal else 0
    idx = 0
    while idx < len(numbered):
        lineno, line = numbered[idx]
        stripped = line.lstrip()
        indent = len(line) - len(stripped)

        if _literal:
            entries.append((path, lineno, line, "code"))
            idx += 1
            continue

        if block_kind is not None:
            if stripped and indent <= block_indent:
                block_kind = None
            else:
                entries.append((path, lineno, line, block_kind))
                idx += 1
                continue

        eff_indent, eff_body = _strip_list_prefix(line)

        if _is_comment_start(eff_body):
            entries.append((path, lineno, line, "comment"))
            block_kind = "comment"
            block_indent = eff_indent
            idx += 1
            continue

        if _NON_RENDERED_DIRECTIVE_RE.match(eff_body):
            entries.append((path, lineno, line, "code"))
            block_kind = "code"
            block_indent = eff_indent
            idx += 1
            continue

        include_match = _INCLUDE_DIRECTIVE_RE.match(eff_body)
        if include_match:
            entries.append((path, lineno, line, "code"))
            target = include_match.group(1)
            idx += 1
            literal_include = False
            inc_start_line: int | None = None
            inc_end_line: int | None = None
            inc_start_after: str | None = None
            inc_end_before: str | None = None
            while idx < len(numbered):
                opt_lineno, opt_line = numbered[idx]
                opt_stripped = opt_line.lstrip()
                opt_indent = len(opt_line) - len(opt_stripped)
                if not opt_stripped:
                    entries.append((path, opt_lineno, opt_line, "code"))
                    idx += 1
                    break
                opt_match = _INCLUDE_OPTION_RE.match(opt_line) if opt_indent > eff_indent else None
                if opt_match:
                    opt_name = opt_match.group(1)
                    opt_val = opt_match.group(2).strip()
                    if opt_name in ("literal", "code"):
                        literal_include = True
                    elif opt_name == "start-line" and opt_val.lstrip("-").isdigit():
                        inc_start_line = int(opt_val)
                    elif opt_name == "end-line" and opt_val.lstrip("-").isdigit():
                        inc_end_line = int(opt_val)
                    elif opt_name == "start-after":
                        inc_start_after = opt_val
                    elif opt_name == "end-before":
                        inc_end_before = opt_val
                    entries.append((path, opt_lineno, opt_line, "code"))
                    idx += 1
                    continue
                break
            included_path = _resolve_include_path(path, docs_dir, target)
            entries.extend(
                _expand_rst_lines(
                    included_path,
                    docs_dir,
                    _seen=seen,
                    _literal=literal_include,
                    _start_line=inc_start_line,
                    _end_line=inc_end_line,
                    _start_after=inc_start_after,
                    _end_before=inc_end_before,
                )
            )
            continue

        entries.append((path, lineno, line, "rst"))
        if eff_body.endswith("::") and not eff_body.startswith(".. "):
            block_kind = "code"
            block_indent = eff_indent
        idx += 1

    return entries


def find_post_references_violations(
    path: Path, docs_dir: Path | None = None
) -> list[HarnessFailure]:
    """Reject sections, rubrics, figures, or images placed after page References."""
    base_dir = path.parent if docs_dir is None else docs_dir
    entries = _expand_rst_lines(path, base_dir)
    seen_underlines: list[str] = []
    references_line: int | None = None
    failures: list[HarnessFailure] = []

    idx = 0
    while idx < len(entries):
        src_path, lineno, line, kind = entries[idx]
        if kind != "rst":
            idx += 1
            continue

        _eff_indent, eff_body = _strip_list_prefix(line)
        rubric_match = _RUBRIC_RE.match(eff_body)
        if rubric_match:
            title = rubric_match.group(1)
            if references_line is not None:
                failures.append(
                    HarnessFailure(
                        src_path,
                        lineno,
                        f"Rubric heading {title!r} appears after References (line {references_line}); move it above References.",
                    )
                )
            elif title.casefold() == "references":
                references_line = lineno
            idx += 1
            continue

        next_is_underline = (
            idx + 1 < len(entries)
            and entries[idx + 1][3] == "rst"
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

        if references_line is not None and _FIGURE_OR_IMAGE_RE.match(eff_body):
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
    """Reject repository-internal tools/ path references in published docs and their includes."""
    relative = path.relative_to(docs_dir).as_posix()
    if relative in INTERNAL_TOOLS_PATH_EXEMPT:
        return []
    failures: list[HarnessFailure] = []
    seen_hits: set[tuple[Path, int, str]] = set()
    for src_path, lineno, line, kind in _expand_rst_lines(path, docs_dir):
        if kind == "comment":
            continue
        matched = find_tools_path_match(line)
        if matched is not None:
            hit = (src_path, lineno, matched)
            if hit in seen_hits:
                continue
            seen_hits.add(hit)
            failures.append(
                HarnessFailure(
                    src_path,
                    lineno,
                    f"Repository-internal path {matched!r} in published docs; describe user-facing behaviour instead.",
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

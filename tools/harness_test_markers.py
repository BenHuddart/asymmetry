"""Marker rules for tests that need Qt isolation or the application stylesheet."""

from __future__ import annotations

import ast
import re
from pathlib import Path

try:
    from harness_checks import HarnessFailure
except ImportError:
    from tools.harness_checks import HarnessFailure

TESTS_ROOT = Path(__file__).resolve().parents[1] / "tests"

# Qt calls whose result depends on the stylesheet's padding, borders and fonts.
STYLE_DEPENDENT_CALLS = frozenset(
    """
    childAt childrenRect columnWidth contentsRect elidedText ensurePolished fontMetrics
    frameGeometry geometry grab height heightForWidth horizontalAdvance horizontalScrollBar
    mapFrom mapTo mapToGlobal mapToParent maximumHeight maximumWidth minimumHeight
    minimumSizeHint minimumWidth pixelColor pixelMetric polish pos rect render resize
    rowHeight sectionSize setFixedWidth setStyleSheet size sizeHint sizes styleSheet
    subControlRect toImage verticalScrollBar viewport visibleRegion visualItemRect visualRect
    widgetAt width x y
    """.split()
)

# Every test in these GUI modules is `styled`. They exceed the module size limit, so an
# edit to add the marker would have to shrink them; mark new and split modules in place.
STYLED_OVERSIZED_MODULES = frozenset(
    {
        "test_cross_group_fit_dialog.py",
        "test_data_browser_panel.py",
        "test_fit_panel_tabs.py",
        "test_fit_parameters_panel.py",
        "test_fit_wizard_window.py",
        "test_global_parameter_fit_window.py",
        "test_grouping_dialog.py",
        "test_gui_panels_basic.py",
        "test_integral_scan_gui.py",
        "test_model_fit_dialog.py",
        "test_plot_panel.py",
    }
)


def find_missing_gui_marker_violations(tests_root: Path = TESTS_ROOT) -> list[HarnessFailure]:
    """Require a GUI marker wherever a test requests the qapp fixture."""

    failures: list[HarnessFailure] = []
    func_pattern = re.compile(r"^def (test_\w+)\s*\(([^)]*)\)", re.MULTILINE)
    module_qapp_fixture = re.compile(r'pytestmark\s*=.*usefixtures\(\s*["\']qapp["\']')
    for path in sorted(tests_root.rglob("test_*.py")):
        if not path.is_file() or "__pycache__" in path.parts:
            continue
        text = path.read_text(encoding="utf-8")
        if re.search(r"pytest\.mark\.gui\b", text):
            continue

        offenders = [
            match.group(1)
            for match in func_pattern.finditer(text)
            if re.search(r"(?:^|,)\s*qapp\b", match.group(2))
        ]
        if not offenders and module_qapp_fixture.search(text):
            offenders = ["<module-level pytestmark>"]
        if offenders:
            message = (
                f"{len(offenders)} test(s) request `qapp` (e.g. `{offenders[0]}`) without "
                "`pytest.mark.gui`. Add a module marker or mark each Qt test with "
                "`@pytest.mark.gui` so it runs with GUI isolation."
            )
            failures.append(HarnessFailure(path, 0, message))
    return failures


def _references(function: ast.FunctionDef) -> tuple[bool, set[str]]:
    """Whether a function makes a style-dependent call, and every name it could call."""
    calls = {
        node.func.attr
        for node in ast.walk(function)
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
    }
    names = {node.id for node in ast.walk(function) if isinstance(node, ast.Name)}
    names |= {argument.arg for argument in function.args.args}
    names |= {node.attr for node in ast.walk(function) if isinstance(node, ast.Attribute)}
    return bool(calls & STYLE_DEPENDENT_CALLS) or "render_bench_stylesheet" in names, names


def _is_styled(node: ast.AST) -> bool:
    return any(isinstance(part, ast.Attribute) and part.attr == "styled" for part in ast.walk(node))


def unstyled_geometry_tests(source: str) -> list[ast.FunctionDef]:
    """Tests that read layout or style, directly or through this module's helpers and fixtures."""
    tree = ast.parse(source)
    marks = (
        node.value
        for node in tree.body
        if isinstance(node, ast.Assign) and ast.unparse(node.targets[0]) == "pytestmark"
    )
    if any(map(_is_styled, marks)):
        return []
    tests: list[ast.FunctionDef] = []
    helpers: dict[str, ast.FunctionDef] = {}
    styled_class_tests: set[ast.AST] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.ClassDef) and any(map(_is_styled, node.decorator_list)):
            styled_class_tests.update(node.body)
        elif isinstance(node, ast.FunctionDef):
            if node.name.startswith("test_"):
                tests.append(node)
            else:
                helpers[node.name] = node

    def reads_layout(function: ast.FunctionDef) -> bool:
        pending, seen = [function], set()
        while pending:
            direct, names = _references(pending.pop())
            if direct:
                return True
            reached = names & helpers.keys() - seen
            seen |= reached
            pending.extend(helpers[name] for name in reached)
        return False

    return [
        test
        for test in tests
        if test not in styled_class_tests
        and not any(map(_is_styled, test.decorator_list))
        and reads_layout(test)
    ]


def find_unstyled_geometry_violations(tests_root: Path = TESTS_ROOT) -> list[HarnessFailure]:
    """Require the application stylesheet wherever a GUI test reads layout or style."""
    return [
        HarnessFailure(
            path,
            test.lineno,
            f"`{test.name}` reads widget layout or style without the application stylesheet. "
            "Add `@pytest.mark.styled`, or `pytest.mark.styled` to the module's `pytestmark`.",
        )
        for path in sorted((tests_root / "gui").rglob("test_*.py"))
        if path.name not in STYLED_OVERSIZED_MODULES
        for test in unstyled_geometry_tests(path.read_text(encoding="utf-8"))
    ]

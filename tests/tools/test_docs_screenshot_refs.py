"""Tests for the docs screenshot-reference consistency check.

Covers the static check itself (``docs/screenshots/capture.py``), its harness
wiring (``find_screenshot_reference_violations`` in the ``structural`` command),
and the ``--check-refs`` CLI mode.
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
HARNESS_PATH = ROOT / "tools" / "harness.py"
CAPTURE_PATH = ROOT / "docs" / "screenshots" / "capture.py"


def _load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _load_harness():
    return _load_module("asymmetry_harness", HARNESS_PATH)


def _load_capture():
    return _load_module("asymmetry_screenshot_capture_test", CAPTURE_PATH)


def _write_scenario(scenarios_dir: Path, module_name: str, scenario_name: str) -> Path:
    scenarios_dir.mkdir(parents=True, exist_ok=True)
    path = scenarios_dir / f"{module_name}.py"
    path.write_text(
        f'class _Scenario:\n    name = "{scenario_name}"\n',
        encoding="utf-8",
    )
    return path


def _write_rst(docs_dir: Path, relative: str, *screenshot_names: str) -> Path:
    path = docs_dir / relative
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [f".. image:: /_generated/screenshots/{name}.png" for name in screenshot_names]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def test_current_tree_screenshot_references_are_consistent() -> None:
    harness = _load_harness()

    assert harness.find_screenshot_reference_violations() == []


def test_check_refs_cli_mode_passes_on_current_tree(capsys) -> None:
    # The CLI mode must run the static check without booting Qt or arming the
    # watchdog, and exit 0 on the current (consistent) tree.
    capture = _load_capture()

    assert capture.main(["--check-refs"]) == 0
    assert "screenshot references: ok" in capsys.readouterr().out


def test_unregistered_reference_is_reported(tmp_path: Path) -> None:
    docs_dir = tmp_path / "docs"
    scenarios_dir = docs_dir / "screenshots" / "scenarios"
    _write_scenario(scenarios_dir, "real_scenario", "real_scenario")
    _write_rst(docs_dir, "reference/page.rst", "real_scenario", "ghost_scenario")
    capture = _load_capture()

    problems = capture.check_screenshot_references(docs_dir, scenarios_dir)

    assert len(problems) == 1
    assert "ghost_scenario" in problems[0]
    assert "no registered scenario" in problems[0]
    # The failing reference is located for the reader.
    assert "page.rst:2" in problems[0]


def test_unreferenced_scenario_is_reported(tmp_path: Path) -> None:
    docs_dir = tmp_path / "docs"
    scenarios_dir = docs_dir / "screenshots" / "scenarios"
    _write_scenario(scenarios_dir, "used_scenario", "used_scenario")
    _write_scenario(scenarios_dir, "orphan_scenario", "orphan_scenario")
    _write_rst(docs_dir, "reference/page.rst", "used_scenario")
    capture = _load_capture()

    problems = capture.check_screenshot_references(docs_dir, scenarios_dir)

    assert len(problems) == 1
    assert "orphan_scenario" in problems[0]
    assert "never referenced" in problems[0]


def test_scenario_scan_ignores_call_kwargs_and_private_modules(tmp_path: Path) -> None:
    # `name="..."` keyword arguments inside builder calls (dataset titles etc.)
    # and underscore-prefixed modules (_base.py) must not register names.
    scenarios_dir = tmp_path / "scenarios"
    scenarios_dir.mkdir()
    (scenarios_dir / "fancy.py").write_text(
        "class FancyScenario:\n"
        '    name = "fancy"\n'
        "\n"
        "    def build(self):\n"
        '        return make_series([1, 2], name="LF decoupling - Ag")\n',
        encoding="utf-8",
    )
    (scenarios_dir / "_base.py").write_text(
        'class Scenario:\n    name = "should_not_count"\n', encoding="utf-8"
    )
    capture = _load_capture()

    assert capture.scenario_names_from_source(scenarios_dir) == {"fancy"}


def test_reference_scan_skips_build_and_generated_trees(tmp_path: Path) -> None:
    docs_dir = tmp_path / "docs"
    _write_rst(docs_dir, "reference/page.rst", "real_scenario")
    _write_rst(docs_dir, "_build/html/_sources/stale.rst", "stale_scenario")
    _write_rst(docs_dir, "_generated/copy.rst", "generated_scenario")
    capture = _load_capture()

    assert set(capture.referenced_screenshot_names(docs_dir)) == {"real_scenario"}


def test_harness_wraps_problems_as_structural_failures(tmp_path: Path) -> None:
    root = tmp_path
    docs_dir = root / "docs"
    scenarios_dir = docs_dir / "screenshots" / "scenarios"
    _write_scenario(scenarios_dir, "orphan_scenario", "orphan_scenario")
    _write_rst(docs_dir, "reference/page.rst", "ghost_scenario")
    # The harness loads the real capture module but points it at *root*'s docs.
    (docs_dir / "screenshots" / "capture.py").write_text("", encoding="utf-8")
    harness = _load_harness()

    failures = harness.find_screenshot_reference_violations(root)

    messages = [failure.message for failure in failures]
    assert len(messages) == 2
    assert any("ghost_scenario" in message for message in messages)
    assert any("orphan_scenario" in message for message in messages)


def test_docs_command_runs_capture_first_with_screenshots_flag(monkeypatch) -> None:
    harness = _load_harness()
    recorded: list[list[str]] = []

    def _fake_run(command):
        recorded.append(list(command))
        return 0

    monkeypatch.setattr(harness, "_run_command", _fake_run)
    from types import SimpleNamespace

    assert harness.cmd_docs(SimpleNamespace(screenshots=True, mode="publish")) == 0
    assert len(recorded) == 2
    assert recorded[0][1:] == ["-m", "docs.screenshots.capture"]
    assert recorded[1][1:] == [str(ROOT / "tools/docs_build.py"), "--mode", "publish"]

    recorded.clear()
    assert harness.cmd_docs(SimpleNamespace(screenshots=False, mode="source")) == 0
    assert len(recorded) == 1
    assert recorded[0][1:] == [str(ROOT / "tools/docs_build.py"), "--mode", "source"]


def test_default_capture_output_is_the_sphinx_screenshot_directory() -> None:
    capture = _load_capture()
    assert capture._parse_args([]).out == Path("docs/_generated/screenshots")


def test_oversized_paths_flags_only_files_over_budget(tmp_path: Path) -> None:
    # Exercises the exact helper `main()` calls on the just-captured paths
    # (as opposed to `oversized_screenshots`, which re-globs a directory) so
    # the CLI's non-zero-exit path has a direct, Qt-free unit test.
    capture = _load_capture()
    small = tmp_path / "small.png"
    big = tmp_path / "big.png"
    small.write_bytes(b"0" * 100)
    big.write_bytes(b"0" * 1000)

    entries = capture._oversized_paths([small, big], budget_bytes=500)

    assert len(entries) == 1
    assert "big.png" in entries[0]
    assert "small.png" not in entries[0]


def test_oversized_paths_empty_when_all_within_budget(tmp_path: Path) -> None:
    capture = _load_capture()
    path = tmp_path / "fine.png"
    path.write_bytes(b"0" * 100)

    assert capture._oversized_paths([path], budget_bytes=500) == []


def test_oversized_screenshots_skips_silently_when_dir_absent(tmp_path: Path) -> None:
    capture = _load_capture()

    assert capture.oversized_screenshots(tmp_path / "does_not_exist") == []


def test_oversized_screenshots_flags_files_over_budget(tmp_path: Path) -> None:
    capture = _load_capture()
    generated_dir = tmp_path / "screenshots"
    generated_dir.mkdir()
    small = generated_dir / "small.png"
    big = generated_dir / "big.png"
    small.write_bytes(b"0" * 100)
    big.write_bytes(b"0" * 1000)

    problems = capture.oversized_screenshots(generated_dir, budget_bytes=500)

    assert len(problems) == 1
    assert "big.png" in problems[0]
    assert "small.png" not in problems[0]


def test_oversized_screenshots_respects_default_budget_on_current_tree() -> None:
    # Guards against accidentally lowering the shared budget below the
    # largest screenshot actually committed to the generated output, which
    # would make `structural`/`--check-refs` fail on a clean, in-budget tree.
    capture = _load_capture()

    assert capture.SCREENSHOT_SIZE_BUDGET_BYTES >= 600 * 1024


def test_check_screenshot_references_reports_oversized_generated_png(tmp_path: Path) -> None:
    docs_dir = tmp_path / "docs"
    scenarios_dir = docs_dir / "screenshots" / "scenarios"
    _write_scenario(scenarios_dir, "real_scenario", "real_scenario")
    _write_rst(docs_dir, "reference/page.rst", "real_scenario")
    generated_dir = docs_dir / "_generated" / "screenshots"
    generated_dir.mkdir(parents=True)
    (generated_dir / "real_scenario.png").write_bytes(b"0" * (capture_budget_bytes() + 1))
    capture = _load_capture()

    problems = capture.check_screenshot_references(docs_dir, scenarios_dir)

    assert len(problems) == 1
    assert "real_scenario.png" in problems[0]
    assert "budget" in problems[0]


def capture_budget_bytes() -> int:
    return _load_capture().SCREENSHOT_SIZE_BUDGET_BYTES


def test_missing_screenshots_reports_absent_pngs(tmp_path: Path) -> None:
    scenarios_dir = tmp_path / "scenarios"
    _write_scenario(scenarios_dir, "present_scenario", "present_scenario")
    _write_scenario(scenarios_dir, "absent_scenario", "absent_scenario")
    out_dir = tmp_path / "out"
    out_dir.mkdir()
    (out_dir / "present_scenario.png").write_bytes(b"0")
    capture = _load_capture()

    missing = capture.missing_screenshots(out_dir, scenarios_dir)

    assert missing == ["absent_scenario"]


def test_missing_screenshots_empty_when_all_present(tmp_path: Path) -> None:
    scenarios_dir = tmp_path / "scenarios"
    _write_scenario(scenarios_dir, "only_scenario", "only_scenario")
    out_dir = tmp_path / "out"
    out_dir.mkdir()
    (out_dir / "only_scenario.png").write_bytes(b"0")
    capture = _load_capture()

    assert capture.missing_screenshots(out_dir, scenarios_dir) == []


def test_missing_screenshots_treats_absent_out_dir_as_all_missing(tmp_path: Path) -> None:
    scenarios_dir = tmp_path / "scenarios"
    _write_scenario(scenarios_dir, "only_scenario", "only_scenario")
    capture = _load_capture()

    missing = capture.missing_screenshots(tmp_path / "does_not_exist", scenarios_dir)

    assert missing == ["only_scenario"]


def test_missing_screenshots_ignores_corpus_subdirectory(tmp_path: Path) -> None:
    # scenarios/corpus/*.py mirrors the real layout: capture.py's scan is a
    # non-recursive glob, so corpus scenarios (captured/guarded separately by
    # capture_corpus.py) must never surface as "missing" GUI screenshots.
    scenarios_dir = tmp_path / "scenarios"
    _write_scenario(scenarios_dir, "gui_scenario", "gui_scenario")
    _write_scenario(scenarios_dir / "corpus", "corpus_scenario", "corpus_scenario")
    out_dir = tmp_path / "out"
    out_dir.mkdir()
    capture = _load_capture()

    missing = capture.missing_screenshots(out_dir, scenarios_dir)

    assert missing == ["gui_scenario"]


def test_check_complete_cli_mode_fails_on_missing_and_prints_names(tmp_path: Path, capsys) -> None:
    capture = _load_capture()
    empty_out = tmp_path / "empty_out"

    exit_code = capture.main(["--check-complete", "--out", str(empty_out)])

    assert exit_code == 1
    err = capsys.readouterr().err
    assert "screenshot completeness: failed" in err
    assert "missing screenshot: main_window" in err


def test_check_complete_cli_mode_passes_when_every_scenario_has_a_png(
    tmp_path: Path, capsys
) -> None:
    capture = _load_capture()
    out_dir = tmp_path / "out"
    out_dir.mkdir()
    for name in capture.scenario_names_from_source():
        (out_dir / f"{name}.png").write_bytes(b"0")

    exit_code = capture.main(["--check-complete", "--out", str(out_dir)])

    out = capsys.readouterr().out
    assert exit_code == 0
    assert "screenshot completeness: ok" in out


def test_check_complete_cli_mode_does_not_require_qt(monkeypatch, tmp_path: Path) -> None:
    # ``--check-complete`` must short-circuit before the watchdog/QApplication
    # boot, exactly like ``--check-refs`` — otherwise the PR smoke job (no Qt
    # runtime libraries installed) would break if this check were ever added
    # there.
    capture = _load_capture()

    def _boom(*_args, **_kwargs):
        raise AssertionError("Qt/watchdog machinery must not run for --check-complete")

    monkeypatch.setattr(capture, "_start_watchdog", _boom)
    monkeypatch.setattr(capture, "_boot_qapplication", _boom)

    exit_code = capture.main(["--check-complete", "--out", str(tmp_path / "out")])

    assert exit_code == 1


def test_published_corpus_capture_imports_only_the_selected_module(tmp_path, monkeypatch):
    from docs.screenshots import capture_corpus
    from docs.screenshots.scenarios import _base, corpus

    scenarios = tmp_path / "scenarios"
    module = _write_scenario(scenarios, "published_probe", "corpus_used")
    module.write_text(
        "from PIL import Image\n"
        "from docs.screenshots.scenarios._base import register\n"
        "class Used:\n"
        "    name = 'corpus_used'\n"
        "    def capture(self, ctx):\n"
        "        path = ctx.output_dir / 'corpus_used.png'\n"
        "        Image.new('RGB', (2, 2)).save(path)\n"
        "        return path\n"
        "class Unused:\n"
        "    name = 'corpus_unused'\n"
        "register(Used())\n"
        "register(Unused())\n",
        encoding="utf-8",
    )
    unpublished = _write_scenario(scenarios, "unpublished_probe", "corpus_unpublished")
    with unpublished.open("a") as stream:
        stream.write("raise RuntimeError('an unpublished module cannot import')\n")
    (tmp_path / "index.rst").write_text(
        ".. figure:: _generated/corpus_screenshots/corpus_used.png\n"
    )
    scan = capture_corpus._static_scenarios_by_module
    monkeypatch.setattr(capture_corpus, "DOCS_DIR", tmp_path)
    monkeypatch.setattr(capture_corpus, "_static_scenarios_by_module", lambda: scan(scenarios))
    monkeypatch.setattr(capture_corpus, "_start_watchdog", lambda: None)
    monkeypatch.setattr(capture_corpus, "_boot_qapplication", lambda: None)
    monkeypatch.setattr(corpus, "__path__", [str(scenarios)])
    monkeypatch.setattr(_base, "_REGISTRY", {})

    out = tmp_path / "output"
    status = capture_corpus.main(["--out", str(out), "--module", "published_probe", "--published"])
    assert status == 0
    assert sorted(p.name for p in out.iterdir()) == [
        "corpus_used.png",
        "corpus_used.sha256",
        "corpus_used.webp",
    ]


def test_capture_runner_writes_webp_for_custom_capture_override(
    monkeypatch, tmp_path: Path
) -> None:
    from contextlib import nullcontext

    from PIL import Image

    from docs.screenshots import capture
    from docs.screenshots.scenarios import _base

    class CustomOverride:
        name = "custom_override"
        requires_fit = False

        def capture(self, ctx):
            path = ctx.output_dir / f"{self.name}.png"
            Image.new("RGB", (24, 16), (30, 140, 210)).save(path, "PNG")
            return path

    monkeypatch.setattr(capture, "_start_watchdog", lambda *_a, **_k: None)
    monkeypatch.setattr(capture, "_boot_qapplication", lambda: None)
    monkeypatch.setattr(capture, "_import_scenarios", lambda: None)
    monkeypatch.setattr(_base, "auto_dismiss_modals", nullcontext)
    monkeypatch.setattr(_base, "_REGISTRY", {"custom_override": CustomOverride()})

    out = tmp_path / "out"
    assert capture.main(["--out", str(out), "--only", "custom_override"]) == 0
    webp = out / "custom_override.webp"
    assert webp.is_file()
    with Image.open(webp) as decoded:
        assert decoded.format == "WEBP"
        assert decoded.size == (24, 16)
        assert decoded.getpixel((0, 0)) == (30, 140, 210)


def test_write_webp_sidecar_is_deterministic_lossless_webp(tmp_path: Path) -> None:
    from PIL import Image

    capture = _load_capture()
    png = tmp_path / "sample.png"
    src = Image.new("RGB", (64, 48), (18, 52, 86))
    src.putpixel((10, 12), (240, 120, 30))
    src.save(png, "PNG")

    webp_first = capture.write_webp_sidecar(png)
    first_bytes = webp_first.read_bytes()
    webp_second = capture.write_webp_sidecar(png)
    assert webp_first == png.with_suffix(".webp")
    assert webp_second.read_bytes() == first_bytes
    with Image.open(webp_first) as decoded:
        assert decoded.format == "WEBP"
        assert decoded.size == (64, 48)
        assert decoded.getpixel((10, 12)) == (240, 120, 30)


def test_corpus_stubs_write_png_and_webp_siblings_without_qt(monkeypatch, tmp_path: Path) -> None:
    from docs.screenshots import capture_corpus

    def _boom(*_args, **_kwargs):
        raise AssertionError("Qt must not boot for --stubs")

    monkeypatch.setattr(capture_corpus, "_boot_qapplication", _boom)
    out = tmp_path / "stubs"
    assert (
        capture_corpus.main(["--stubs", "--out", str(out), "--only", "corpus_quickstart_first_fit"])
        == 0
    )
    assert (out / "corpus_quickstart_first_fit.png").is_file()
    assert (out / "corpus_quickstart_first_fit.webp").is_file()

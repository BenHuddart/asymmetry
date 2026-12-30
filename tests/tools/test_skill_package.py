"""Tests for the packaged ``asymmetry-analysis`` skill and its install/check/uninstall CLI.

Covers the two things Phase 3 adds around the skill: that it ships as package
data with valid frontmatter (:mod:`asymmetry.cli.skill`'s
:func:`~asymmetry.cli.skill.skill_source_dir`, located exactly as the module
documents — via :mod:`importlib.resources`), and that ``install``/``check``/
``uninstall`` preserve the packaged manifest. Everything uses a ``tmp_path``.
"""

from __future__ import annotations

import argparse
import importlib.resources
import importlib.util
import json
import sys
from pathlib import Path

import pytest

from asymmetry import __version__, cli
from asymmetry.cli import skill
from asymmetry.cli._output import UserError

ROOT = Path(__file__).resolve().parents[2]
RENDERER_PATH = ROOT / "tools" / "agent_eval" / "render_command_reference.py"


def _load_renderer():
    """The command-reference generator, loaded from ``tools/`` by path."""
    spec = importlib.util.spec_from_file_location("asymmetry_command_reference", RENDERER_PATH)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _subcommand_names() -> list[str]:
    """Every subcommand the CLI registers, top level and nested."""
    names: list[str] = []

    def walk(parser: argparse.ArgumentParser) -> None:
        for action in parser._actions:  # noqa: SLF001 — argparse exposes no public walk
            if isinstance(action, argparse._SubParsersAction):
                for name, subparser in action.choices.items():
                    names.append(name)
                    walk(subparser)

    walk(cli.build_parser())
    return names


def _parse_frontmatter(text: str) -> dict[str, str]:
    """A minimal ``---``-delimited YAML-frontmatter parser (``key: value`` only).

    Skills use plain scalar frontmatter, so a full YAML parser is not needed
    here; this reads exactly what :func:`test_skill_frontmatter_has_name_and_description`
    checks for.
    """
    assert text.startswith("---\n")
    _, _, rest = text.partition("---\n")
    body, _, _ = rest.partition("\n---")
    fields: dict[str, str] = {}
    for line in body.splitlines():
        if not line.strip():
            continue
        key, separator, value = line.partition(":")
        assert separator, f"Frontmatter line {line!r} is not key: value"
        fields[key.strip()] = value.strip()
    return fields


# -- packaging ----------------------------------------------------------


def test_skill_is_reachable_via_importlib_resources() -> None:
    packaged = importlib.resources.files("asymmetry.resources") / "skills" / "asymmetry-analysis"
    assert (packaged / "SKILL.md").is_file()
    assert skill.skill_source_dir() == Path(str(packaged))


def test_skill_frontmatter_has_a_name_and_a_description() -> None:
    text = (skill.skill_source_dir() / "SKILL.md").read_text(encoding="utf-8")
    fields = _parse_frontmatter(text)
    assert fields["name"] == "asymmetry-analysis"
    assert fields["description"]
    # The description is the trigger text an agent's skill-selection reads;
    # it must actually say what the skill is for.
    assert "asymmetry" in fields["description"].lower()
    # Skill descriptions are matched, not read: an over-long one is truncated
    # by the agent before it ever reaches the selection.
    assert len(fields["description"]) <= 300


def test_skill_body_names_every_subcommand() -> None:
    """A command the skill never mentions is a command the agent never runs."""
    body = (skill.skill_source_dir() / "SKILL.md").read_text(encoding="utf-8")

    missing = [name for name in _subcommand_names() if name not in body]

    assert missing == []


# -- references/commands.md ------------------------------------------------


def test_command_reference_is_current() -> None:
    """The bundled ``--help`` reference matches a fresh render of the parser.

    Regenerate with ``python tools/agent_eval/render_command_reference.py``
    whenever a flag changes; a stale reference misleads the agent about the
    exact spelling of an option, which is the one thing it cannot guess.
    """
    renderer = _load_renderer()
    bundled = (skill.skill_source_dir() / "references" / "commands.md").read_text(encoding="utf-8")

    assert bundled == renderer.render()


def test_command_reference_ships_with_the_skill(tmp_path: Path) -> None:
    result = skill.install("claude", into=tmp_path)

    assert (result.path / "references" / "commands.md").is_file()


# -- install / uninstall (asymmetry.cli.skill) ---------------------------


def test_install_writes_skill_md_and_a_manifest(tmp_path: Path) -> None:
    result = skill.install("claude", into=tmp_path)

    assert result.agent == "claude"
    assert result.path == tmp_path / "asymmetry-analysis"
    assert (result.path / "SKILL.md").is_file()
    manifest = json.loads((result.path / skill.MANIFEST_NAME).read_text(encoding="utf-8"))
    assert manifest == result.manifest
    assert manifest["schema"] == 1
    assert manifest["asymmetry_version"] == __version__
    assert manifest["agent"] == "claude"
    assert manifest["installed_at"]


def test_a_second_install_overwrites_the_first(tmp_path: Path) -> None:
    first = skill.install("claude", into=tmp_path)
    stray = first.path / "leftover.txt"
    stray.write_text("stale", encoding="utf-8")

    second = skill.install("claude", into=tmp_path)

    assert second.path == first.path
    assert not stray.exists()
    assert (second.path / "SKILL.md").is_file()


def test_a_foreign_directory_is_refused_without_force_and_accepted_with_it(
    tmp_path: Path,
) -> None:
    target = tmp_path / "asymmetry-analysis"
    target.mkdir()
    (target / "not-ours.txt").write_text("hello", encoding="utf-8")

    with pytest.raises(UserError, match="not removing it|not written by"):
        skill.install("claude", into=tmp_path)
    with pytest.raises(UserError):
        skill.uninstall("claude", into=tmp_path)

    result = skill.install("claude", into=tmp_path, force=True)
    assert not (result.path / "not-ours.txt").exists()
    assert (result.path / "SKILL.md").is_file()


def test_uninstall_removes_only_our_directory(tmp_path: Path) -> None:
    result = skill.install("claude", into=tmp_path)

    removed = skill.uninstall("claude", into=tmp_path)

    assert removed == result.path
    assert not result.path.exists()


def test_uninstall_refuses_a_directory_with_no_manifest(tmp_path: Path) -> None:
    target = tmp_path / "asymmetry-analysis"
    target.mkdir()
    with pytest.raises(UserError):
        skill.uninstall("claude", into=tmp_path)
    assert target.exists()  # never touched


#: Manifest-shaped files that are *not* this command's manifest. Each one is a
#: readable file at the manifest path that ``install --force``/``uninstall``
#: must not accept as proof the directory is ours — otherwise a foreign
#: directory holding one gets ``rmtree``'d.
_NOT_OUR_MANIFESTS = {
    "unknown agent": json.dumps(
        {
            "schema": 1,
            "asymmetry_version": __version__,
            "installed_at": "2026-01-01T00:00:00+00:00",
            "agent": "gpt",
        }
    ),
    "no schema": json.dumps(
        {
            "asymmetry_version": __version__,
            "installed_at": "2026-01-01T00:00:00+00:00",
            "agent": "claude",
        }
    ),
    "invalid json": "{not json at all",
    "not an object": json.dumps(["claude"]),
}


@pytest.mark.parametrize("description", sorted(_NOT_OUR_MANIFESTS))
def test_a_directory_whose_manifest_is_not_ours_is_refused(
    tmp_path: Path, description: str
) -> None:
    target = tmp_path / skill.SKILL_NAME
    target.mkdir()
    (target / skill.MANIFEST_NAME).write_text(_NOT_OUR_MANIFESTS[description], encoding="utf-8")
    (target / "someone-elses-work.txt").write_text("keep me", encoding="utf-8")

    assert skill.read_manifest(target) is None
    with pytest.raises(UserError, match="no manifest found"):
        skill.install("claude", into=tmp_path)
    with pytest.raises(UserError, match="no manifest found"):
        skill.uninstall("claude", into=tmp_path)

    assert (target / "someone-elses-work.txt").is_file()


def test_the_manifest_install_writes_is_the_one_read_manifest_accepts(tmp_path: Path) -> None:
    result = skill.install("claude", into=tmp_path)
    assert skill.read_manifest(result.path) == result.manifest


def test_target_dir_rejects_an_unknown_agent(tmp_path: Path) -> None:
    with pytest.raises(UserError, match="Unknown agent"):
        skill.target_dir("gpt", into=tmp_path)


# -- install --link (development) ------------------------------------------


def test_link_points_at_the_packaged_skill_and_writes_no_manifest(tmp_path: Path) -> None:
    result = skill.install("claude", into=tmp_path, link=True)

    assert result.linked is True
    assert result.manifest is None
    assert result.path.is_symlink()
    assert result.path.resolve() == skill.skill_source_dir().resolve()
    assert (result.path / "SKILL.md").is_file()
    # Nothing is written into the package directory — a manifest there would
    # land in the repository and in every other install made from it.
    assert not (skill.skill_source_dir() / skill.MANIFEST_NAME).exists()


def test_an_edit_to_the_checkout_reaches_a_linked_skill(tmp_path: Path) -> None:
    result = skill.install("claude", into=tmp_path, link=True)

    # The point of --link: the agent reads the checkout, not a snapshot of it.
    source = skill.skill_source_dir() / "SKILL.md"
    assert (result.path / "SKILL.md").read_text(encoding="utf-8") == source.read_text(
        encoding="utf-8"
    )
    assert (result.path / "SKILL.md").resolve() == source.resolve()


def test_check_reports_a_linked_skill_as_current(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    result = skill.install("claude", link=True)

    report = skill.run_check(("claude",))

    assert report["skills"]["claude"] == {
        "installed": True,
        "linked": True,
        "path": str(result.path),
        "version": __version__,
        "up_to_date": True,
    }
    assert any("linked (development)" in line["text"] for line in report["lines"])


def test_a_copy_install_replaces_our_link_without_following_it(tmp_path: Path) -> None:
    linked = skill.install("claude", into=tmp_path, link=True)

    copied = skill.install("claude", into=tmp_path)

    assert copied.path == linked.path
    assert not copied.path.is_symlink()
    assert copied.linked is False
    assert (copied.path / skill.MANIFEST_NAME).is_file()
    # The package directory the link pointed at is untouched.
    assert (skill.skill_source_dir() / "SKILL.md").is_file()
    assert not (skill.skill_source_dir() / skill.MANIFEST_NAME).exists()


def test_a_link_replaces_a_previous_copy_install(tmp_path: Path) -> None:
    skill.install("claude", into=tmp_path)

    result = skill.install("claude", into=tmp_path, link=True)

    assert result.path.is_symlink()
    assert result.path.resolve() == skill.skill_source_dir().resolve()


def test_uninstall_removes_our_link_and_leaves_the_package_alone(tmp_path: Path) -> None:
    result = skill.install("claude", into=tmp_path, link=True)

    removed = skill.uninstall("claude", into=tmp_path)

    assert removed == result.path
    assert not result.path.exists()
    assert not result.path.is_symlink()
    assert (skill.skill_source_dir() / "SKILL.md").is_file()


def test_a_symlink_pointing_elsewhere_is_refused_without_force(tmp_path: Path) -> None:
    elsewhere = tmp_path / "somebody-elses-skill"
    elsewhere.mkdir()
    (elsewhere / "SKILL.md").write_text("not ours", encoding="utf-8")
    target = tmp_path / "asymmetry-analysis"
    target.symlink_to(elsewhere, target_is_directory=True)

    assert skill.links_into_package(target) is False
    with pytest.raises(UserError, match="not the packaged skill"):
        skill.install("claude", into=tmp_path)
    with pytest.raises(UserError, match="not written by"):
        skill.uninstall("claude", into=tmp_path)
    assert target.is_symlink()  # never touched

    result = skill.install("claude", into=tmp_path, force=True)
    assert not result.path.is_symlink()
    # Forcing replaced the link, not what it pointed at.
    assert (elsewhere / "SKILL.md").read_text(encoding="utf-8") == "not ours"


def test_cli_skill_install_link_round_trip(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys
) -> None:
    monkeypatch.setattr(Path, "home", lambda: tmp_path)

    cli.main(["skill", "install", "--agent", "claude", "--link", "--json"])
    installed = _json_output(capsys)["install"]
    assert installed["linked"] is True
    assert installed["manifest"] is None
    assert Path(installed["path"]).is_symlink()

    cli.main(["skill", "check", "--agent", "claude", "--json"])
    checked = _json_output(capsys)["check"]
    assert checked["skills"]["claude"]["linked"] is True
    assert checked["skills"]["claude"]["up_to_date"] is True

    cli.main(["skill", "uninstall", "--agent", "claude", "--json"])
    assert not Path(installed["path"]).is_symlink()


# -- shared and dedicated destinations -------------------------------------

#: The skills directory each ``--agent`` option selects, relative to the root.
_DESTINATIONS = {
    "shared": ([], ".agents/skills"),
    "codex": (["--agent", "codex"], ".codex/skills"),
    "claude": (["--agent", "claude"], ".claude/skills"),
}


@pytest.fixture
def roots(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> dict[str, Path]:
    """Separate temporary home and project directories, with the project current."""
    home, project = tmp_path / "home", tmp_path / "project"
    home.mkdir()
    project.mkdir()
    monkeypatch.setattr(Path, "home", lambda: home)
    monkeypatch.chdir(project)
    return {"home": home, "project": project}


def _mark_as_codex(target: Path) -> None:
    """Rewrite a shared copy's manifest as releases that called it Codex's did."""
    path = target / skill.MANIFEST_NAME
    manifest = json.loads(path.read_text(encoding="utf-8"))
    path.write_text(
        json.dumps({**manifest, "agent": "codex", "asymmetry_version": "0.30.0.dev0"}),
        encoding="utf-8",
    )


@pytest.mark.parametrize("link", [False, True])
@pytest.mark.parametrize("scope", ["home", "project"])
@pytest.mark.parametrize("name", sorted(_DESTINATIONS))
def test_cli_installs_and_uninstalls_at_each_destination(
    roots: dict[str, Path], capsys, name: str, scope: str, link: bool
) -> None:
    options, subdir = _DESTINATIONS[name]
    options = options + (["--project"] if scope == "project" else [])
    expected = roots[scope] / subdir / skill.SKILL_NAME

    cli.main(["skill", "install", *options, *(["--link"] if link else []), "--json"])
    installed = _json_output(capsys)["install"]
    assert (installed["agent"], Path(installed["path"])) == (name, expected)
    assert expected.is_symlink() is link
    assert [path for root in roots.values() for path in root.glob("*/skills/*")] == [expected]

    cli.main(["skill", "uninstall", *options, "--json"])
    removed = _json_output(capsys)
    assert (removed["agent"], Path(removed["path"])) == (name, expected)
    assert not expected.is_symlink() and not expected.exists()
    assert (skill.skill_source_dir() / "SKILL.md").is_file()


@pytest.mark.parametrize("name", sorted(_DESTINATIONS))
def test_cli_into_takes_precedence_over_the_destination(
    roots: dict[str, Path], tmp_path: Path, capsys, name: str
) -> None:
    options = [*_DESTINATIONS[name][0], "--project", "--into", str(tmp_path / "chosen")]
    target = tmp_path / "chosen" / skill.SKILL_NAME

    cli.main(["skill", "install", *options])
    assert f"skill ({name}) into {target}" in capsys.readouterr().out
    assert (target / "SKILL.md").is_file()
    cli.main(["skill", "uninstall", *options])
    assert not target.exists()
    assert not any(any(root.iterdir()) for root in roots.values())


@pytest.mark.parametrize("name", sorted(_DESTINATIONS))
def test_cli_protects_unmanaged_content_at_each_destination(
    roots: dict[str, Path], name: str
) -> None:
    options, subdir = _DESTINATIONS[name]
    target = roots["home"] / subdir / skill.SKILL_NAME
    target.mkdir(parents=True)
    (target / "notes.txt").write_text("keep me", encoding="utf-8")

    for command in ("install", "uninstall"):
        with pytest.raises(SystemExit) as stopped:
            cli.main(["skill", command, *options])
        assert stopped.value.code == 1
        assert (target / "notes.txt").is_file()

    cli.main(["skill", "install", *options, "--force"])
    assert not (target / "notes.txt").exists()


def test_check_distinguishes_shared_codex_and_claude_installs(
    roots: dict[str, Path], capsys
) -> None:
    skill.install()
    skill.install("codex", link=True)

    cli.main(["skill", "check", "--json"])
    skills = _json_output(capsys)["check"]["skills"]
    assert {name: (s["installed"], s["linked"]) for name, s in skills.items()} == {
        "shared": (True, False),
        "claude": (False, False),
        "codex": (True, True),
    }

    cli.main(["skill", "check"])
    text = capsys.readouterr().out
    assert "shared skill installed: yes" in text
    assert "codex skill installed: linked (development)" in text
    assert "claude skill installed: no" in text


@pytest.mark.parametrize("removed, kept", [("shared", "codex"), ("codex", "shared")])
def test_shared_and_codex_installs_are_independent(
    roots: dict[str, Path], removed: str, kept: str
) -> None:
    skill.install("shared")
    skill.install("codex")

    skill.uninstall(removed)

    assert not skill.target_dir(removed).exists()
    assert (skill.target_dir(kept) / "SKILL.md").is_file()


def test_a_shared_copy_marked_codex_is_checked_updated_and_removed(
    roots: dict[str, Path],
) -> None:
    target = skill.install().path
    _mark_as_codex(target)

    report = skill.run_check()
    assert report["skills"]["shared"]["installed"] is True
    assert report["skills"]["shared"]["up_to_date"] is False
    assert report["skills"]["codex"]["installed"] is False
    assert any("rerun 'asymmetry skill install'" in line["text"] for line in report["lines"])

    updated = skill.install()
    assert updated.path == target
    assert updated.manifest is not None and updated.manifest["agent"] == "shared"

    _mark_as_codex(target)
    with pytest.raises(UserError):
        skill.uninstall("codex")  # names the dedicated directory, which is empty
    assert target.is_dir()
    assert skill.uninstall() == target
    assert not target.exists()


def test_checking_codex_fails_on_a_stale_shared_copy(roots: dict[str, Path], capsys) -> None:
    _mark_as_codex(skill.install().path)

    with pytest.raises(SystemExit) as stopped:
        cli.main(["skill", "check", "--agent", "codex", "--json"])
    assert stopped.value.code == 1
    skills = _json_output(capsys)["check"]["skills"]
    assert list(skills) == ["shared", "codex"]
    assert skills["shared"]["up_to_date"] is False

    cli.main(["skill", "check", "--agent", "claude", "--json"])
    assert list(_json_output(capsys)["check"]["skills"]) == ["claude"]


@pytest.mark.parametrize("project", [False, True])
def test_cli_notes_a_shared_copy_when_installing_for_codex(
    roots: dict[str, Path], capsys, project: bool
) -> None:
    options = ["--project"] if project else []
    install_codex = ["skill", "install", "--agent", "codex", *options, "--json"]
    cli.main(install_codex)
    assert capsys.readouterr().err == ""

    shared = skill.install(project=project).path
    cli.main(install_codex)
    captured = capsys.readouterr()
    assert json.loads(captured.out)["install"]["agent"] == "codex"
    assert str(shared) in captured.err
    assert f"'asymmetry skill uninstall{' --project' if project else ''}'" in captured.err
    assert shared.is_dir()

    cli.main(["skill", "install", "--agent", "claude", *options, "--json"])
    assert capsys.readouterr().err == ""


def test_one_skills_directory_under_both_names_is_not_a_duplicate(
    roots: dict[str, Path],
) -> None:
    shared = skill.install().path
    (roots["home"] / ".codex").mkdir()
    (roots["home"] / ".codex" / "skills").symlink_to(shared.parent, target_is_directory=True)

    assert skill.shared_duplicate("codex") is None


def test_uninstall_refuses_a_link_to_a_managed_copy(roots: dict[str, Path]) -> None:
    shared = skill.install().path
    link = skill.target_dir("codex")
    link.parent.mkdir(parents=True)
    link.symlink_to(shared, target_is_directory=True)

    with pytest.raises(UserError, match="is a symlink to"):
        skill.uninstall("codex")

    assert link.is_symlink()
    assert (shared / "SKILL.md").is_file()


# -- check ----------------------------------------------------------------


def test_check_reports_a_version_mismatch_after_the_manifest_is_edited(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(Path, "home", lambda: tmp_path)

    # Nothing installed yet: informational, not a failure, as long as the
    # environment otherwise has matplotlib and a loader.
    report = skill.run_check(("claude",))
    assert report["skills"]["claude"]["installed"] is False
    assert report["skills"]["claude"]["up_to_date"] is True

    result = skill.install("claude")  # into the monkeypatched home
    report = skill.run_check(("claude",))
    assert report["skills"]["claude"] == {
        "installed": True,
        "linked": False,
        "path": str(result.path),
        "version": __version__,
        "up_to_date": True,
    }
    assert report["ok"] is True

    manifest_path = result.path / skill.MANIFEST_NAME
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["asymmetry_version"] = "0.0.0"
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

    report = skill.run_check(("claude",))
    assert report["skills"]["claude"]["up_to_date"] is False
    assert report["ok"] is False
    assert any(
        "rerun 'asymmetry skill install --agent claude'" in line["text"] for line in report["lines"]
    )


# -- the CLI wiring (asymmetry skill <sub>) --------------------------------


def _json_output(capsys) -> dict:
    return json.loads(capsys.readouterr().out)


def test_cli_skill_install_check_uninstall_round_trip(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys
) -> None:
    monkeypatch.setattr(Path, "home", lambda: tmp_path)

    cli.main(["skill", "install", "--agent", "claude", "--json"])
    installed = _json_output(capsys)["install"]
    assert Path(installed["path"]).is_file() is False
    assert Path(installed["path"], "SKILL.md").is_file()

    cli.main(["skill", "check", "--agent", "claude", "--json"])
    checked = _json_output(capsys)["check"]
    assert checked["skills"]["claude"]["up_to_date"] is True

    cli.main(["skill", "uninstall", "--agent", "claude", "--json"])
    uninstalled = _json_output(capsys)["agent"]
    assert uninstalled == "claude"
    assert not Path(installed["path"]).exists()

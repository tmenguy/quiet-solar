"""Tests for ``SPHarness/scripts/task_names.py`` (QS-519): the one module that builds every task name.

AC-3: ``TaskNames`` built with another prefix gives every name with that
prefix, and reads back only names of its own prefix. AC-4 and AC-5: no other
script, no template and no shell script writes the prefix.
"""

from __future__ import annotations

import ast
import re
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

from SPHarness.tests._paths import HARNESS_SCRIPTS
from SPHarness.tests._sample import SAMPLE_NAMES, SAMPLE_PREFIX
from SPHarness.tests.conftest import git_commit_all, write_settings
from SPHarness.tests.test_project_settings import BAD_PREFIXES, GOOD_PREFIXES

# The guard's patterns come from task_names.py, the one module that may write the prefix (<prefix>-545 D5), fed the
# setting ``project_prefix`` of the tree they check (<prefix>-548 D2); the scans of this installation's tree are in
# test_task_names_project.py (QS-547). This module builds them at collection, before the autouse fixture of
# conftest.py puts SPHarness/scripts on sys.path: it puts the path there itself, as test_render_agents.py does (idempotent
# with the fixture).
sys.path.insert(0, str(HARNESS_SCRIPTS))

import project_settings as _project_settings_at_collection  # type: ignore[import-not-found]  # noqa: E402
import task_names as _task_names_at_collection  # type: ignore[import-not-found]  # noqa: E402
from launchers.sessions import SESSIONS_DIR_ENV  # type: ignore[import-not-found]  # noqa: E402

# The sample project's names, for the guard tables (<prefix>-556 D8); the rows whose subject is the session
# variable's exemption run under the default prefix's names, whose prefix that variable holds.
PINNED_NAMES = SAMPLE_NAMES
DEFAULT_NAMES = _task_names_at_collection.TaskNames(_task_names_at_collection.PROJECT_PREFIX)
# A project whose prefix the session variable's name holds: the one case its exemption serves.
VARIABLE_NAMES = _task_names_at_collection.TaskNames("SPH")


def guard_names(root: Path) -> Any:
    """The names of the prefix that the setting ``project_prefix`` of the tree ``root`` gives, else of the default
    prefix — the fallback of ``task_names.names``. Reads ``.sph/settings.json`` through ``project_settings``, runs
    no git command and sets no state of ``task_names``; raises ``project_settings.SettingsError``, naming the file,
    on settings that cannot give the prefix."""
    prefix = _project_settings_at_collection.project_prefix(root)
    return _task_names_at_collection.TaskNames(prefix or _task_names_at_collection.PROJECT_PREFIX)


def guard_patterns(names: Any) -> tuple[re.Pattern[str], re.Pattern[str]]:
    """``(standalone, exempt)`` for ``names``. ``standalone`` is a standalone ``<prefix>``: not part of a longer
    word (``<prefix>DataHandler``). ``exempt`` is what any guarded file may still write: the harness's own session
    variable, the name ``SESSIONS_DIR_ENV`` holds, as a whole identifier; and a past task
    (``TaskNames.past_task_reference``). Anything else on either side of a ``<prefix>-<digits>`` makes it part of a
    name or a path, which is not exempt: ``review_<prefix>-17``, ``branch=<prefix>-17``, ``<prefix>-17:main``,
    ``<prefix>-17.story.md``, ``<prefix>-17.2.md``, ``<prefix>-17_notes.md``."""
    past = names.past_task_reference()
    exempt = re.compile(
        rf"(?<![A-Za-z0-9_]){re.escape(SESSIONS_DIR_ENV)}(?![A-Za-z0-9_])|{past.pattern}",
        past.flags,
    )
    return names.standalone_prefix(), exempt


# What a leak check looks for (<prefix>-556 D1): the sample's prefix, the process's default names, and the
# default prefix, which a script that writes it or a ``names()`` that fell back to it would leak.
LEAK_PATTERNS = (guard_patterns(PINNED_NAMES), guard_patterns(DEFAULT_NAMES))


def leaked_prefixes(text: str, *, exempt: bool) -> list[str]:
    """Every standalone occurrence in ``text`` of the sample's prefix and of the default prefix, in that order;
    with ``exempt``, each prefix's exempt forms (:func:`guard_patterns`) are removed first."""
    found: list[str] = []
    for standalone, exempt_forms in LEAK_PATTERNS:
        found += standalone.findall(exempt_forms.sub("", text) if exempt else text)
    return found


def _tn() -> Any:
    import task_names  # type: ignore[import-not-found]

    return task_names


# --------------------------------------------------------------------------- #
# AC-3 — the names, built
# --------------------------------------------------------------------------- #


@pytest.mark.default_prefix_values
def test_the_project_names_are_todays() -> None:
    """The default prefix is the harness's; the conftest answers the sample's names (<prefix>-556)."""
    names = _tn().names()
    assert _tn().PROJECT_PREFIX == "QS"
    assert names.prefix == "SMP"
    assert names.branch(519) == "SMP_519"
    assert names.ref(519) == "SMP-519"
    assert names.story_path(519) == "docs/stories/SMP-519.story.md"
    assert names.ledger_path(519) == "docs/stories/SMP-519.review_ledger.json"
    assert names.plan_review_path(519) == "docs/stories/SMP-519.plan-review.md"
    assert names.review_dir(519) == ".sph/review/SMP-519"
    assert names.subject(519, "a title") == "SMP-519: a title"
    assert names.session_name(519, "sph-plan", "split names") == "SMP_519 sph-plan split names"
    assert names.sessions_record(519) == "SMP_519.json"
    assert names.slice_opening(2, 519) == "Slice 2 of SMP-519"
    assert names.followup_opening(519) == "Follow-up of SMP-519"
    assert names.branch_glob() == "SMP_*"


def test_a_placeholder_is_an_issue_too() -> None:
    names = _tn().names()
    assert names.branch("<N>") == "SMP_<N>"
    assert names.ref("<parent>") == "SMP-<parent>"
    assert names.story_path("<parent>") == "docs/stories/SMP-<parent>.story.md"


def test_another_prefix_gives_every_name_with_it() -> None:
    names = _tn().TaskNames("ZZ")
    built = [
        names.branch(7),
        names.ref(7),
        names.story_path(7),
        names.ledger_path(7),
        names.plan_review_path(7),
        names.review_dir(7),
        names.subject(7, "x"),
        names.session_name(7, "sph-plan", "short"),
        names.sessions_record(7),
        names.slice_opening(1, 7),
        names.followup_opening(7),
        names.branch_glob(),
    ]
    assert all("ZZ" in name for name in built)
    assert [name for name in built if leaked_prefixes(name, exempt=False)] == []
    assert names.branch(7) == "ZZ_7"
    assert names.story_path(7) == "docs/stories/ZZ-7.story.md"


def test_task_names_loads_only_re() -> None:
    """The session guard imports it before its cheap checks, on every shell command: no heavy import."""
    probe = (
        "import sys; sys.path.insert(0, sys.argv[1]); import task_names; "
        "print(sorted(m for m in ('dataclasses', 'inspect', 'typing') if m in sys.modules))"
    )
    result = subprocess.run(
        [sys.executable, "-I", "-S", "-c", probe, str(HARNESS_SCRIPTS)], capture_output=True, text=True, check=True
    )
    assert result.stdout.strip() == "[]"


def test_task_names_is_immutable() -> None:
    names = _tn().TaskNames("ZZ")
    with pytest.raises(AttributeError):
        names.prefix = "SMP"
    with pytest.raises(AttributeError):
        names.other = 1
    assert names.prefix == "ZZ"


# --------------------------------------------------------------------------- #
# AC-3 — the names, read back
# --------------------------------------------------------------------------- #


def test_another_prefix_reads_back_its_own_names_only() -> None:
    names = _tn().TaskNames("ZZ")
    assert names.issue_from_branch("ZZ_7") == 7
    assert names.issue_from_branch("SMP_7") is None
    assert names.issue_from_dir("ZZ_7") == 7
    assert names.issue_from_dir("SMP_7") is None
    assert names.parse_session("ZZ_7 sph-plan short") == (7, "sph-plan")
    assert names.parse_session("SMP_7 sph-plan short") is None


def test_the_prefix_is_escaped_in_the_patterns() -> None:
    names = _tn().TaskNames("A.B")
    assert names.issue_from_branch("A.B_7") == 7
    assert names.issue_from_branch("AxB_7") is None


@pytest.mark.parametrize("name", ["SMP_519", "SMP_0", "SMP_007"])
def test_a_branch_gives_its_issue(name: str) -> None:
    assert _tn().names().issue_from_branch(name) == int(name[4:])
    assert _tn().names().issue_from_dir(name) == int(name[4:])


@pytest.mark.parametrize(
    "name",
    [
        "SMP_369_1",
        "SMP_",
        "SMP_²",
        "SMP_٣",
        "SMP_" + "9" * 5000,
        "trunk",
        "",
        "SMP-7",
        "smp_7",
        " SMP_7",
        "SMP_7 ",
        "SMP_+7",
    ],
)
def test_a_name_that_is_not_a_task_gives_none(name: str) -> None:
    names = _tn().names()
    assert names.issue_from_branch(name) is None
    assert names.issue_from_dir(name) is None
    assert names.parse_session(name + " sph-plan x") is None


@pytest.mark.parametrize(
    ("name", "parsed"),
    [
        ("SMP_466 sph-plan launch agents", (466, "sph-plan")),
        ("SMP_466 sph-implem", (466, "sph-implem")),
        ("SMP_466 sph-implem ", (466, "sph-implem")),
        ("SMP_466 sph-implem anything at all — here", (466, "sph-implem")),
    ],
)
def test_a_session_name_gives_its_issue_and_phase_word(name: str, parsed: tuple[int, str]) -> None:
    assert _tn().names().parse_session(name) == parsed


@pytest.mark.parametrize(
    "name",
    ["SMP_466", "SMP_466 ", "SMP_466  sph-plan", "SMP_466x sph-plan", "my SMP_466 sph-plan", "SMP_466\tsph-plan"],
)
def test_a_session_name_that_is_not_a_tasks_gives_none(name: str) -> None:
    assert _tn().names().parse_session(name) is None


def test_a_session_name_with_too_many_digits_gives_none() -> None:
    assert _tn().names().parse_session("SMP_" + "9" * 5000 + " sph-plan x") is None


# --------------------------------------------------------------------------- #
# <prefix>-545 D5, D12 — the prefix's patterns, for the guard and the ratchet
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize(
    ("text", "found"),
    [
        ("ZZ", "ZZ"),
        ("zz", "zz"),
        ("zZ", "zZ"),
        ("ZZ_SESSIONS_DIR", "ZZ"),
        ("zz-17", "zz"),
        ("Big zz", "zz"),
        ("a.ZZ/b", "ZZ"),
        ("ZZZ", None),
        ("ZZTop", None),
        ("aZZ", None),
        ("Z", None),
        ("acme", None),
    ],
)
def test_prefix_in_finds_the_standalone_prefix_in_any_case(text: str, found: str | None) -> None:
    """Review F-007: a term that holds the prefix would count its occurrences twice."""
    assert _tn().TaskNames("ZZ").prefix_in(text) == found


def test_prefix_in_is_ascii_case_only() -> None:
    """The Kelvin sign lowers to ``k``; the ratchet's ASCII matching never takes it for one."""
    assert _tn().TaskNames("KS").prefix_in("\u212aS") is None
    assert _tn().TaskNames("A.B").prefix_in("x a.b") == "a.b"
    assert _tn().TaskNames("A.B").prefix_in("axb") is None


@pytest.mark.parametrize(
    ("text", "found"),
    [
        ("the ZZ pipeline", ["ZZ"]),
        ("ZZ_17 and ZZ-17.story.md", ["ZZ", "ZZ"]),
        ("ZZ_SESSIONS_DIR", ["ZZ"]),
        ("ZZTop zz aZZ ZZ9", []),
        ("SMP_17", []),
    ],
)
def test_standalone_prefix_is_this_prefix_only(text: str, found: list[str]) -> None:
    assert _tn().TaskNames("ZZ").standalone_prefix().findall(text) == found


@pytest.mark.parametrize(
    ("text", "found"),
    [
        ("see ZZ-17", ["ZZ-17"]),
        ("(ZZ-17: x) `ZZ-18`; 'ZZ-19'", ["ZZ-17", "ZZ-18", "ZZ-19"]),
        ("ends ZZ-17. Then", ["ZZ-17"]),
        ("{# ZZ-17#}", ["ZZ-17"]),
        ("ZZ-17.story.md review_ZZ-17 ZZ-17:main zz-17", []),
        ("SMP-17", []),
    ],
)
def test_past_task_reference_is_this_prefix_only(text: str, found: list[str]) -> None:
    assert _tn().TaskNames("ZZ").past_task_reference().findall(text) == found


def test_the_prefix_is_escaped_in_the_guard_patterns() -> None:
    names = _tn().TaskNames("A.B")
    assert names.standalone_prefix().findall("A.B AxB") == ["A.B"]
    assert names.past_task_reference().findall("A.B-7 AxB-7") == ["A.B-7"]


def _same(one: re.Pattern[str], other: re.Pattern[str]) -> bool:
    return (one.pattern, one.flags) == (other.pattern, other.flags)


def test_the_guard_patterns_are_built_from_task_names() -> None:
    """AC-1, AC-10: the pinned names are the sample's, and the leak checks look for the sample's prefix and the
    default prefix (<prefix>-556 D1); the patterns of this installation's tree are checked in
    test_task_names_project.py (QS-547 D21)."""
    assert not {"STANDALONE", "EXEMPT"} & set(globals()), "every check builds its patterns from its names"
    other = _task_names_at_collection.TaskNames("AB")
    standalone, exempt = guard_patterns(other)
    assert standalone.pattern == other.standalone_prefix().pattern
    assert exempt.pattern.endswith("|" + other.past_task_reference().pattern)
    assert exempt.flags == other.past_task_reference().flags
    assert PINNED_NAMES.prefix == SAMPLE_PREFIX
    expected = (guard_patterns(SAMPLE_NAMES), guard_patterns(_tn().TaskNames(_tn().PROJECT_PREFIX)))
    assert len(LEAK_PATTERNS) == len(expected)
    for (standalone, exempt_forms), (want_standalone, want_exempt) in zip(LEAK_PATTERNS, expected, strict=True):
        assert _same(standalone, want_standalone)
        assert _same(exempt_forms, want_exempt)


@pytest.mark.real_task_names
def test_the_guard_reads_the_prefix_of_the_tree(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """AC-1: the setting of the tree it checks, with no git command and no state left in ``task_names``."""
    write_settings(tmp_path, {"project_prefix": "AB"})
    sentinel = object()
    with monkeypatch.context() as patch:
        patch.setattr(_task_names_at_collection, "_project", sentinel)
        _no_git(patch)
        names = guard_names(tmp_path)
        assert _task_names_at_collection._project is sentinel
    assert names.prefix == "AB"
    assert guard_names(tmp_path).prefix == _tn().names(main=tmp_path).prefix


def test_the_guard_falls_back_to_the_default_prefix(tmp_path: Path) -> None:
    """No settings file, or one without the key: the default prefix, as ``task_names.names`` gives."""
    assert guard_names(tmp_path).prefix == _task_names_at_collection.PROJECT_PREFIX
    write_settings(tmp_path, {"worktrees_dir": "../wt"})
    assert guard_names(tmp_path).prefix == _task_names_at_collection.PROJECT_PREFIX


def test_the_guard_refuses_settings_that_cannot_give_the_prefix(tmp_path: Path) -> None:
    path = write_settings(tmp_path, "not json")
    with pytest.raises(_project_settings_at_collection.SettingsError) as exc:
        guard_names(tmp_path)
    assert str(path) in str(exc.value)


def test_the_guard_flags_the_prefix_of_its_project(tmp_path: Path) -> None:
    """AC-2: a project whose prefix is ``AB`` has a guard that checks ``AB``."""
    write_settings(tmp_path, {"project_prefix": "AB"})
    path = tmp_path / "some_script.py"
    path.write_text('x = "AB_" + str(n)\n', encoding="utf-8")
    assert len(script_offences(path, guard_names(tmp_path))) == 1
    assert script_offences(path, PINNED_NAMES) == []


@pytest.mark.parametrize(
    ("text", "offends"),
    [
        ("AB_12", True),
        ("# the AB pipeline", True),
        ("review_AB-17", True),
        ("AB-17.story.md", True),
        ("AB_SESSIONS_DIR", True),
        (f"# AB reads {SESSIONS_DIR_ENV}", True),
        ("Cites AB-466.", False),
        ("(AB-17)", False),
        ("ABDataHandler", False),
        (f"{PINNED_NAMES.prefix}_12", False),
    ],
)
def test_the_guard_sees_another_prefix(text: str, offends: bool) -> None:
    """AC-3: the line table, under ``AB``."""
    assert bool(_offending_lines(text, _task_names_at_collection.TaskNames("AB"))) is offends


def test_the_guard_checks_take_the_names() -> None:
    """AC-3: the template and the shell checks follow the names they are given."""
    other = _task_names_at_collection.TaskNames("AB")
    for check in (template_offences, shell_offences):
        assert check("the AB pipeline", other) == ["the AB pipeline"]
        assert check("the AB pipeline", PINNED_NAMES) == []


def test_the_session_variable_is_exempt_by_its_name() -> None:
    """AC-4: the harness's own name, as a whole identifier, not one built from the prefix."""
    exempt = guard_patterns(_task_names_at_collection.TaskNames("AB"))[1]
    assert exempt.fullmatch(SESSIONS_DIR_ENV)
    assert not exempt.search("AB_SESSIONS_DIR")
    assert not exempt.search("MY_" + SESSIONS_DIR_ENV)
    assert not exempt.search(SESSIONS_DIR_ENV + "_OLD")


# --------------------------------------------------------------------------- #
# AC-4 — no other script writes the prefix
# --------------------------------------------------------------------------- #


def _offending_lines(text: str, names: Any) -> list[tuple[int, str]]:
    """Every line of ``text`` — code, string, docstring or comment — that holds a standalone prefix of ``names``
    once its exemptions are removed, with its number."""
    standalone, exempt = guard_patterns(names)
    return [(n, line) for n, line in enumerate(text.splitlines(), 1) if standalone.search(exempt.sub("", line))]


def script_offences(path: Path, names: Any) -> list[str]:
    """What ``path`` does that only ``task_names.py`` may do, one line each: every line that writes the
    prefix, docstrings and comments included, and every read of ``PROJECT_PREFIX`` or of a ``.prefix``."""
    text = path.read_text(encoding="utf-8")
    offences = [
        f"{path.name}:{n}: writes the prefix in {line.strip()[:60]!r}" for n, line in _offending_lines(text, names)
    ]
    for node in ast.walk(ast.parse(text)):
        if isinstance(node, ast.ImportFrom) and any(alias.name == "PROJECT_PREFIX" for alias in node.names):
            offences.append(f"{path.name}:{node.lineno}: imports PROJECT_PREFIX")
        elif isinstance(node, ast.Name) and node.id == "PROJECT_PREFIX":
            offences.append(f"{path.name}:{node.lineno}: reads PROJECT_PREFIX")
        elif isinstance(node, ast.Attribute) and node.attr == "PROJECT_PREFIX":
            offences.append(f"{path.name}:{node.lineno}: reads PROJECT_PREFIX")
        elif (
            isinstance(node, ast.Attribute)
            and node.attr == "prefix"
            and path.name != "render_agents.py"
            and not (isinstance(node.value, ast.Name) and node.value.id == "sys")
        ):
            offences.append(f"{path.name}:{node.lineno}: reads an attribute prefix")
    return offences


@pytest.mark.parametrize(
    ("source", "offends"),
    [
        ('x = "SMP_" + str(n)', True),
        ('x = f"SMP-{n}.story.md"', True),
        ('x = "the SMP pipeline"', True),
        ('"""A docstring with SMP_<N>."""', True),
        ("# a comment with SMP_<N>\nx = 1", True),
        ('"""Cites SMP-466."""', False),
        ('x = "docs/stories/SMP-17.story.md"', True),
        ('"""Writes SMP-17.review_ledger.json."""', True),
        ('"""Ends with SMP-466. Then more."""', False),
        ('"""Writes .sph/review/SMP-123/round.json."""', True),
        ('x = "docs/stories/SMP-17_notes.md"', True),
        ("# see SMP-17-plan.md\nx = 1", True),
        ('"""(SMP-466 C2, C3; SMP-519: D4)."""', False),
        ('x = ".sph/review/SMP-17"', True),
        ("# git worktree add ../SMP-17\nx = 1", True),
        ('x = "docs/stories/SMP-17*"', True),
        ('"""SMP-17~ and SMP-17#x."""', True),
        ('"""Cites SMP-17\u00e9."""', True),
        ("# see `SMP-466`; 'SMP-466'\nx = 1", False),
        ('x = "(SMP-332: a past task)"', False),
        ('x = "SMPDataHandler smp-sessions"', False),
        ("from task_names import PROJECT_PREFIX", True),
        ("from task_names import PROJECT_PREFIX as P\nx = P + '_7'", True),
        ("from task_names import names", False),
        ("x = PROJECT_PREFIX", True),
        ("x = task_names.PROJECT_PREFIX", True),
        ("x = names.prefix", True),
        ("x = sys.prefix", False),
        ('def f():\n    """SMP_<N> in a docstring."""\n    return "SMP_"', True),
        ('x = "review_SMP-17"', True),
        ('x = "worktree-SMP-17"', True),
        ('x = "branch=SMP-17"', True),
        ('x = "origin:SMP-17"', True),
        ('x = ".SMP-17"', True),
        ('glob("SMP-17.*")', True),
        ('x = "SMP-17._notes.md"', True),
        ('x = "SMP-17.2.md"', True),
        ('"""(SMP-466 C2, C3)."""', False),
        ('"""Cites SMP-466.)"""', False),
        ('x = "SMP-17:trunk"', True),
    ],
)
def test_the_script_guard_sees_what_it_must(tmp_path: Path, source: str, offends: bool) -> None:
    path = tmp_path / "some_script.py"
    path.write_text(source + "\n", encoding="utf-8")
    assert bool(script_offences(path, PINNED_NAMES)) is offends


@pytest.mark.parametrize(
    ("source", "offends"),
    [
        ("# reads SPH_SESSIONS_DIR\nx = 1", False),
        ('x = "SPH_SESSIONS_DIR"', False),
        ('x = "SPH_SESSIONS_DIRECTORY"', True),
        ("MY_SPH_SESSIONS_DIR = 1", True),
        ('x = os.environ["SPH_SESSIONS_DIR"]', False),
    ],
)
def test_the_script_guard_exempts_the_session_variable(tmp_path: Path, source: str, offends: bool) -> None:
    """The variable's name holds the prefix ``SPH``, so these rows run under its names."""
    path = tmp_path / "some_script.py"
    path.write_text(source + "\n", encoding="utf-8")
    assert bool(script_offences(path, VARIABLE_NAMES)) is offends


def test_the_script_guard_lets_render_agents_read_the_prefix(tmp_path: Path) -> None:
    path = tmp_path / "render_agents.py"
    path.write_text("x = names.prefix\n", encoding="utf-8")
    assert script_offences(path, PINNED_NAMES) == []


# --------------------------------------------------------------------------- #
# AC-5 — no template and no shell script writes the prefix
# --------------------------------------------------------------------------- #


def template_offences(text: str, names: Any) -> list[str]:
    """Every line of a template, Jinja comments included, that holds a standalone prefix of ``names`` once its
    exemptions are removed."""
    return [line for _, line in _offending_lines(text, names)]


def shell_offences(text: str, names: Any) -> list[str]:
    """Every line of a shell script, comments included, that holds a standalone prefix of ``names`` once its
    exemptions are removed."""
    return [line for _, line in _offending_lines(text, names)]


@pytest.mark.parametrize(
    ("text", "offends"),
    [
        ("the SMP pipeline", True),
        ("{# SMP-466: history #}\nplain", False),
        ("{#\n SMP-466\n#}\nplain", False),
        ("SMPDataHandler and smp-sessions", False),
        ("[[ project_prefix ]]_FINDINGS", False),
        ("SMP_FINDINGS", True),
        ("{# SMP_<N> #}\nplain", True),
        ("{#\n SMP_<N>\n#}", True),
        ("see SMP-466", False),
        ("{# docs/stories/SMP-17.story.md #}", True),
        ("{# .sph/review/SMP-17/ #}", True),
        ("{# see .sph/review/SMP-17 #}", True),
        ("{# review_SMP-17 #}", True),
        ("{# worktree-SMP-17 #}", True),
        ("{# branch=SMP-17 #}", True),
        ("{# origin:SMP-17 #}", True),
        ("{# SMP-17.* #}", True),
        ("{# SMP-17.2.md #}", True),
        ("{# SMP-17._notes.md #}", True),
        ("{# SMP-17#x #}", True),
        ("{# see SMP-466.#}", True),
        ("{#SMP-466 #}", True),
        ("{# see SMP-466#}", False),
        ("{# `SMP-466` and SMP-519: #}", False),
        ("{#\nSMP-466\n#}", False),
        ("{# SMP-17:x #}", True),
    ],
)
def test_the_template_guard_sees_what_it_must(text: str, offends: bool) -> None:
    assert bool(template_offences(text, PINNED_NAMES)) is offends


@pytest.mark.parametrize(
    ("text", "offends"),
    [
        ("{# reads SPH_SESSIONS_DIR #}", False),
        ("{# review_SPH_SESSIONS_DIR #}", True),
    ],
)
def test_the_template_guard_exempts_the_session_variable(text: str, offends: bool) -> None:
    """The variable's name holds the prefix ``SPH``, so these rows run under its names."""
    assert bool(template_offences(text, VARIABLE_NAMES)) is offends


@pytest.mark.parametrize(
    ("text", "offends"),
    [
        ("# Usage: SMP_<N>\necho ok", True),
        ("  # SMP_ in an indented comment", True),
        ("# SMP-514: history", False),
        ("# reads SMP-17.story.md", True),
        ("# under SMP-17/", True),
        ("# under ../SMP-17", True),
        ('branch="SMP_$1"', True),
        ("# see review_SMP-17", True),
        ("cd worktree-SMP-17", True),
        ("branch=SMP-17", True),
        ("git push origin:SMP-17", True),
        ("ls SMP-17.*", True),
        ("cp a SMP-17.2.md", True),
        ("cp a SMP-17._notes.md", True),
        ("# SMP-466. Then more", False),
        ("# (SMP-466 C2, C3)", False),
        ("SMP-466: history", False),
        ("git push origin SMP-17:trunk", True),
        ("# SMP-519:", False),
    ],
)
def test_the_shell_guard_sees_what_it_must(text: str, offends: bool) -> None:
    assert bool(shell_offences(text, PINNED_NAMES)) is offends


@pytest.mark.parametrize(
    ("text", "offends"),
    [
        ("# $SPH_SESSIONS_DIR", False),
        ("export SPH_SESSIONS_DIR_OLD=x", True),
        ('dir="${SPH_SESSIONS_DIR}/x"', False),
    ],
)
def test_the_shell_guard_exempts_the_session_variable(text: str, offends: bool) -> None:
    """The variable's name holds the prefix ``SPH``, so these rows run under its names."""
    assert bool(shell_offences(text, VARIABLE_NAMES)) is offends


# --------------------------------------------------------------------------- #
# QS-521 AC-4 — the names of a project, with the real read
# --------------------------------------------------------------------------- #


def _ps() -> Any:
    import project_settings  # type: ignore[import-not-found]

    return project_settings


def _no_git(monkeypatch: pytest.MonkeyPatch) -> None:
    def no_call(cmd: Any, *_a: Any, **_k: Any) -> Any:
        raise AssertionError(f"a command ran: {cmd}")

    monkeypatch.setattr(subprocess, "run", no_call)


def _no_read(monkeypatch: pytest.MonkeyPatch) -> None:
    def no_read(*_a: Any, **_k: Any) -> Any:
        raise AssertionError("the settings were read")

    monkeypatch.setattr(_ps(), "project_prefix", no_read)


@pytest.fixture
def zz_repo(git_main: Path) -> Path:
    """A real main checkout whose settings say ``ZZ``."""
    write_settings(git_main, {"project_prefix": "ZZ"})
    return git_main


@pytest.mark.real_task_names
@pytest.mark.parametrize("content", [None, {"worktrees_dir": "../wt"}])
def test_no_file_or_no_key_gives_the_default_names(git_main: Path, content: Any) -> None:
    if content is not None:
        write_settings(git_main, content)
    assert _tn().names(git_main).prefix == _tn().PROJECT_PREFIX
    assert _tn().names(main=git_main).prefix == _tn().PROJECT_PREFIX


@pytest.mark.real_task_names
def test_a_worktree_reads_its_main_checkout(zz_repo: Path) -> None:
    git_commit_all(zz_repo)
    work = zz_repo.parent / "ZZ_7"
    subprocess.run(["git", "-C", str(zz_repo), "worktree", "add", "-q", "-b", "ZZ_7", str(work)], check=True)
    write_settings(work, {"project_prefix": "YY"})
    assert _tn().names(work).prefix == "ZZ"
    assert _tn().names(work).branch(7) == "ZZ_7"


@pytest.mark.real_task_names
def test_main_runs_no_git_command(zz_repo: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _no_git(monkeypatch)
    assert _tn().names(main=zz_repo).prefix == "ZZ"


@pytest.mark.real_task_names
def test_a_directory_in_no_repository_gives_the_default_names(tmp_path: Path) -> None:
    plain = tmp_path / "plain"
    plain.mkdir()
    assert _tn().names(plain).prefix == _tn().PROJECT_PREFIX


@pytest.mark.real_task_names
def test_git_that_cannot_run_gives_the_default_names(zz_repo: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    def no_git(*_a: Any, **_k: Any) -> Any:
        raise FileNotFoundError("git")

    monkeypatch.setattr(subprocess, "run", no_git)
    _no_read(monkeypatch)
    assert _tn().names(zz_repo).prefix == _tn().PROJECT_PREFIX


@pytest.mark.real_task_names
@pytest.mark.parametrize("how", ["where", "main"])
def test_a_directory_that_does_not_exist_is_refused(tmp_path: Path, how: str) -> None:
    missing = tmp_path / "gone"
    with pytest.raises(_ps().DirectoryNotFound) as exc:
        _tn().names(missing) if how == "where" else _tn().names(main=missing)
    assert str(missing) in str(exc.value)
    assert _tn()._project is None


def _gone_cwd(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    gone = tmp_path / "gone-cwd"
    gone.mkdir()
    monkeypatch.chdir(gone)
    gone.rmdir()


@pytest.mark.real_task_names
def test_a_first_call_from_a_gone_directory_is_refused(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _gone_cwd(tmp_path, monkeypatch)
    with pytest.raises(_ps().DirectoryNotFound) as exc:
        _tn().names()
    assert "current directory" in str(exc.value)


@pytest.mark.real_task_names
def test_the_processs_project_survives_a_gone_directory(
    zz_repo: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    assert _tn().names(zz_repo).prefix == "ZZ"
    _gone_cwd(tmp_path, monkeypatch)
    assert _tn().names().prefix == "ZZ"


@pytest.mark.real_task_names
def test_the_first_call_sets_the_processs_project(
    zz_repo: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    assert _tn().names(zz_repo).prefix == "ZZ"
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    monkeypatch.chdir(elsewhere)
    _no_git(monkeypatch)
    _no_read(monkeypatch)
    assert _tn().names().prefix == "ZZ"


@pytest.mark.real_task_names
def test_a_first_call_outside_any_repository_sets_the_default_prefix(zz_repo: Path, tmp_path: Path) -> None:
    plain = tmp_path / "plain"
    plain.mkdir()
    assert _tn().names(plain).prefix == _tn().PROJECT_PREFIX
    assert _tn().names().prefix == _tn().PROJECT_PREFIX
    assert _tn().names(zz_repo).prefix == "ZZ"
    assert _tn().names(main=zz_repo).prefix == "ZZ"
    assert _tn().names().prefix == _tn().PROJECT_PREFIX


@pytest.mark.real_task_names
def test_a_first_call_without_argument_reads_the_current_directory(
    zz_repo: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(zz_repo)
    assert _tn().names().prefix == "ZZ"
    assert _tn()._project.prefix == "ZZ"


@pytest.mark.real_task_names
def test_a_call_that_raised_sets_nothing(git_main: Path) -> None:
    write_settings(git_main, "not json")
    with pytest.raises(_ps().SettingsError):
        _tn().names(git_main)
    assert _tn()._project is None
    write_settings(git_main, {"project_prefix": "ZZ"})
    assert _tn().names(git_main).prefix == "ZZ"


@pytest.mark.parametrize("value", GOOD_PREFIXES)
def test_every_valid_prefix_is_a_task_dir_shape(value: str) -> None:
    assert _tn().is_task_dir_shape(f"{value}_7")
    assert _ps()._PREFIX.fullmatch(value)


@pytest.mark.parametrize("value", [value for value in BAD_PREFIXES if isinstance(value, str)])
def test_every_rejected_prefix_is_no_task_dir_shape(value: str) -> None:
    assert not _tn().is_task_dir_shape(f"{value}_7")


@pytest.mark.parametrize("name", ["trunk", "SMP_", "SMP_7_1", "SMP-7", "sample-project", "SMP_7 ", "SMP_٣"])
def test_other_names_are_no_task_dir_shape(name: str) -> None:
    assert not _tn().is_task_dir_shape(name)


# --------------------------------------------------------------------------- #
# QS-521 AC-6 — require_names stops, and only a main calls it
# --------------------------------------------------------------------------- #


@pytest.mark.real_task_names
def test_require_names_answers_the_names(zz_repo: Path) -> None:
    assert _tn().require_names(zz_repo).prefix == "ZZ"
    assert _tn().require_names(main=zz_repo).prefix == "ZZ"


@pytest.mark.real_task_names
def test_require_names_stops_on_bad_settings(git_main: Path, capsys: pytest.CaptureFixture[str]) -> None:
    import json

    path = write_settings(git_main, {"project_prefix": "7x"})
    with pytest.raises(SystemExit) as exc:
        _tn().require_names(main=git_main)
    assert exc.value.code == 2
    out, err = capsys.readouterr()
    data = json.loads(out)
    assert data["error"] == "bad project settings"
    assert data["detail"].startswith(str(path))
    assert out == json.dumps(data, indent=2) + "\n"
    assert err == f"error: bad project settings: {data['detail']}\n"


@pytest.mark.real_task_names
def test_require_names_stops_on_a_missing_directory(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    import json

    with pytest.raises(SystemExit) as exc:
        _tn().require_names(tmp_path / "gone")
    assert exc.value.code == 2
    out, err = capsys.readouterr()
    assert json.loads(out)["error"] == "directory not found"
    assert str(tmp_path / "gone") in json.loads(out)["detail"]
    assert err.startswith("error: directory not found: ")


STOPPERS = ("require_names", "require_setting")


def require_names_offences(path: Path) -> list[str]:
    """The calls of ``require_names`` or ``require_setting`` (QS-540) in ``path`` that are not in a function named
    ``main``."""
    tree = ast.parse(path.read_text(encoding="utf-8"))
    offences: list[str] = []

    def visit(node: ast.AST, function: str | None) -> None:
        for child in ast.iter_child_nodes(node):
            if isinstance(child, ast.FunctionDef | ast.AsyncFunctionDef | ast.Lambda):
                visit(child, getattr(child, "name", "<lambda>"))
                continue
            if isinstance(child, ast.Call):
                func = child.func
                called = func.id if isinstance(func, ast.Name) else getattr(func, "attr", None)
                if called in STOPPERS and function != "main":
                    offences.append(f"{path.name}:{child.lineno}: {called} called in {function or 'the module'}")
            visit(child, function)

    visit(tree, None)
    return offences


def test_only_a_main_stops() -> None:
    """QS-521 D8: only a script's ``main`` prints the bad-settings error and exits."""
    scripts = sorted(HARNESS_SCRIPTS.rglob("*.py"))
    assert [line for path in scripts for line in require_names_offences(path)] == []
    assert any("require_names(" in path.read_text(encoding="utf-8") for path in scripts if path.name != "task_names.py")
    assert any(
        "require_setting(" in path.read_text(encoding="utf-8") for path in scripts if path.name != "task_base.py"
    )


@pytest.mark.parametrize(
    ("source", "offends"),
    [
        ("def main():\n    task_names.require_names()", False),
        ("def main():\n    require_names(main=x)", False),
        ("def helper():\n    task_names.require_names()", True),
        ("task_names.require_names()", True),
        ("def main():\n    def inner():\n        require_names()", True),
        ("def main():\n    f = lambda: require_names()", True),
        ("def helper():\n    task_names.names()", False),
        ("def main():\n    task_base.require_setting(m, n)", False),
        ("def helper():\n    task_base.require_setting(m, n)", True),
        ("task_base.require_setting(m, n)", True),
        ("def helper():\n    task_base.setting(m, n)", False),
    ],
)
def test_the_main_guard_sees_what_it_must(tmp_path: Path, source: str, offends: bool) -> None:
    path = tmp_path / "some_script.py"
    path.write_text(source + "\n", encoding="utf-8")
    assert bool(require_names_offences(path)) is offends


def test_the_fixture_answers_the_sample_without_reads(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    _no_git(monkeypatch)
    assert _tn().names(tmp_path / "anything").prefix == "SMP"
    assert _tn().names(main=tmp_path).prefix == "SMP"


# --------------------------------------------------------------------------- #
# QS-521 review round 1
# --------------------------------------------------------------------------- #


@pytest.mark.real_task_names
def test_every_reader_takes_the_main_checkout_git_lists(tmp_path: Path, git_main: Path) -> None:
    """F-003: the main checkout is the first worktree git lists, as the setup and the finish find it, not the
    parent of the git common dir. In a --separate-git-dir layout git lists the git directory itself."""
    project = tmp_path / "proj"
    (tmp_path / "elsewhere").mkdir()
    git_dir = tmp_path / "elsewhere" / "x.git"
    subprocess.run(["git", "init", "-q", f"--separate-git-dir={git_dir}", str(project)], check=True)
    (project / "sub").mkdir()
    listed = (
        subprocess.run(
            ["git", "-C", str(project), "worktree", "list", "--porcelain"], capture_output=True, text=True, check=True
        )
        .stdout.splitlines()[0]
        .removeprefix("worktree ")
    )
    assert _ps().main_checkout_of(project / "sub") == Path(listed).resolve() == git_dir.resolve()
    write_settings(git_dir, {"project_prefix": "ZZ"})
    assert _tn().names(project / "sub").prefix == "ZZ"
    assert _tn().names(main=Path(listed)).prefix == "ZZ"


@pytest.mark.real_task_names
def test_an_empty_path_is_the_current_directory(zz_repo: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """F-004: "" is ".", as ``Path("")`` is: not a directory that does not exist."""
    monkeypatch.chdir(zz_repo)
    assert _tn().names("").prefix == "ZZ"
    assert _tn().names(main="").prefix == "ZZ"


@pytest.mark.real_task_names
def test_an_existing_file_is_not_a_directory_not_found(zz_repo: Path) -> None:
    """F-004: only a path that does not exist is ``DirectoryNotFound``; a file is in no repository git can name."""
    path = zz_repo / "a-file"
    path.write_text("x")
    assert _tn().names(path).prefix == _tn().PROJECT_PREFIX


def test_stop_fields_label_the_two_errors() -> None:
    """F-008: one place chooses the stop's label."""
    ps = _ps()
    assert _tn().stop_fields(ps.SettingsError("x: bad")) == {"error": "bad project settings", "detail": "x: bad"}
    assert _tn().stop_fields(ps.DirectoryNotFound("y: gone")) == {"error": "directory not found", "detail": "y: gone"}


def test_stop_prints_the_stop_and_exits(capsys: pytest.CaptureFixture[str], tmp_path: Path) -> None:
    """Review F-006 of QS-540: the one stop of require_names and require_setting."""
    import json

    import project_settings  # type: ignore[import-not-found]

    assert _tn().stop(project_settings.SettingsError("/x/.sph/settings.json: broken")).code == 2
    out, err = capsys.readouterr()
    assert json.loads(out) == {"error": "bad project settings", "detail": "/x/.sph/settings.json: broken"}
    assert err == "error: bad project settings: /x/.sph/settings.json: broken\n"


def test_stop_with_prints_any_stop(capsys: pytest.CaptureFixture[str]) -> None:
    """Review F-015 of <prefix>-545: the one stop shape, for a script's own errors too."""
    import json

    assert _tn().stop_with("bad baseline", "/x/.sph/traces-baseline.json: not a JSON object").code == 2
    out, err = capsys.readouterr()
    assert json.loads(out) == {"error": "bad baseline", "detail": "/x/.sph/traces-baseline.json: not a JSON object"}
    assert err == "error: bad baseline: /x/.sph/traces-baseline.json: not a JSON object\n"

"""Tests for ``scripts/qs/task_names.py`` (QS-519): the one module that builds every task name.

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

REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPTS_QS = REPO_ROOT / "scripts" / "qs"
TEMPLATES = SCRIPTS_QS / "agent_templates"
WORKTREE_SETUP = REPO_ROOT / "scripts" / "worktree-setup.sh"

# A standalone ``QS``: not part of a longer word (``QSDataHandler``, ``qs-sessions``).
STANDALONE = re.compile(r"(?<![A-Za-z0-9])QS(?![A-Za-z0-9])")
# What a script may still write: the harness's own variable, and a past task.
EXEMPT = re.compile(r"QS_SESSIONS_DIR|QS-[0-9]+")


def _tn() -> Any:
    import task_names  # type: ignore[import-not-found]

    return task_names


# --------------------------------------------------------------------------- #
# AC-3 — the names, built
# --------------------------------------------------------------------------- #


def test_the_project_names_are_todays() -> None:
    names = _tn().names()
    assert _tn().PROJECT_PREFIX == "QS"
    assert names.prefix == "QS"
    assert names.branch(519) == "QS_519"
    assert names.ref(519) == "QS-519"
    assert names.story_path(519) == "docs/stories/QS-519.story.md"
    assert names.ledger_path(519) == "docs/stories/QS-519.review_ledger.json"
    assert names.plan_review_path(519) == "docs/stories/QS-519.plan-review.md"
    assert names.review_dir(519) == ".qs/review/QS-519"
    assert names.subject(519, "a title") == "QS-519: a title"
    assert names.session_name(519, "plan", "split names") == "QS_519 plan split names"
    assert names.sessions_record(519) == "QS_519.json"
    assert names.slice_opening(2, 519) == "Slice 2 of QS-519"
    assert names.followup_opening(519) == "Follow-up of QS-519"
    assert names.branch_glob() == "QS_*"


def test_a_placeholder_is_an_issue_too() -> None:
    names = _tn().names()
    assert names.branch("<N>") == "QS_<N>"
    assert names.ref("<parent>") == "QS-<parent>"
    assert names.story_path("<parent>") == "docs/stories/QS-<parent>.story.md"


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
        names.session_name(7, "plan", "short"),
        names.sessions_record(7),
        names.slice_opening(1, 7),
        names.followup_opening(7),
        names.branch_glob(),
    ]
    assert all("ZZ" in name for name in built)
    assert not any(STANDALONE.search(name) for name in built)
    assert names.branch(7) == "ZZ_7"
    assert names.story_path(7) == "docs/stories/ZZ-7.story.md"


def test_task_names_loads_only_re() -> None:
    """The session guard imports it before its cheap checks, on every shell command: no heavy import."""
    probe = (
        "import sys; sys.path.insert(0, sys.argv[1]); import task_names; "
        "print(sorted(m for m in ('dataclasses', 'inspect', 'typing') if m in sys.modules))"
    )
    result = subprocess.run(
        [sys.executable, "-I", "-S", "-c", probe, str(SCRIPTS_QS)], capture_output=True, text=True, check=True
    )
    assert result.stdout.strip() == "[]"


def test_task_names_is_immutable() -> None:
    names = _tn().TaskNames("ZZ")
    with pytest.raises(AttributeError):
        names.prefix = "QS"
    with pytest.raises(AttributeError):
        names._prefix = "QS"
    with pytest.raises(AttributeError):
        names.other = 1
    assert names.prefix == "ZZ"


# --------------------------------------------------------------------------- #
# AC-3 — the names, read back
# --------------------------------------------------------------------------- #


def test_another_prefix_reads_back_its_own_names_only() -> None:
    names = _tn().TaskNames("ZZ")
    assert names.issue_from_branch("ZZ_7") == 7
    assert names.issue_from_branch("QS_7") is None
    assert names.issue_from_dir("ZZ_7") == 7
    assert names.issue_from_dir("QS_7") is None
    assert names.parse_session("ZZ_7 plan short") == (7, "plan")
    assert names.parse_session("QS_7 plan short") is None


def test_the_prefix_is_escaped_in_the_patterns() -> None:
    names = _tn().TaskNames("A.B")
    assert names.issue_from_branch("A.B_7") == 7
    assert names.issue_from_branch("AxB_7") is None


@pytest.mark.parametrize("name", ["QS_519", "QS_0", "QS_007"])
def test_a_branch_gives_its_issue(name: str) -> None:
    assert _tn().names().issue_from_branch(name) == int(name[3:])
    assert _tn().names().issue_from_dir(name) == int(name[3:])


@pytest.mark.parametrize(
    "name",
    ["QS_369_1", "QS_", "QS_²", "QS_٣", "QS_" + "9" * 5000, "main", "", "QS-7", "qs_7", " QS_7", "QS_7 ", "QS_+7"],
)
def test_a_name_that_is_not_a_task_gives_none(name: str) -> None:
    names = _tn().names()
    assert names.issue_from_branch(name) is None
    assert names.issue_from_dir(name) is None
    assert names.parse_session(name + " plan x") is None


@pytest.mark.parametrize(
    ("name", "parsed"),
    [
        ("QS_466 plan launch agents", (466, "plan")),
        ("QS_466 implem", (466, "implem")),
        ("QS_466 implem ", (466, "implem")),
        ("QS_466 implem anything at all — here", (466, "implem")),
    ],
)
def test_a_session_name_gives_its_issue_and_phase_word(name: str, parsed: tuple[int, str]) -> None:
    assert _tn().names().parse_session(name) == parsed


@pytest.mark.parametrize(
    "name", ["QS_466", "QS_466 ", "QS_466  plan", "QS_466x plan", "my QS_466 plan", "QS_466\tplan"]
)
def test_a_session_name_that_is_not_a_tasks_gives_none(name: str) -> None:
    assert _tn().names().parse_session(name) is None


def test_a_session_name_with_too_many_digits_gives_none() -> None:
    assert _tn().names().parse_session("QS_" + "9" * 5000 + " plan x") is None


# --------------------------------------------------------------------------- #
# AC-4 — no other script writes the prefix
# --------------------------------------------------------------------------- #


def _docstrings(tree: ast.AST) -> set[int]:
    """The ids of the docstring nodes of ``tree``."""
    found = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Module | ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef) and node.body:
            first = node.body[0]
            if (
                isinstance(first, ast.Expr)
                and isinstance(first.value, ast.Constant)
                and isinstance(first.value.value, str)
            ):
                found.add(id(first.value))
    return found


def script_offences(path: Path) -> list[str]:
    """What ``path`` does that only ``task_names.py`` may do, one line each."""
    tree = ast.parse(path.read_text(encoding="utf-8"))
    docstrings = _docstrings(tree)
    offences = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Constant) and isinstance(node.value, str) and id(node) not in docstrings:
            if STANDALONE.search(EXEMPT.sub("", node.value)):
                offences.append(f"{path.name}:{node.lineno}: writes the prefix in {node.value[:60]!r}")
        elif isinstance(node, ast.ImportFrom) and any(alias.name == "PROJECT_PREFIX" for alias in node.names):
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


def test_no_script_writes_the_prefix() -> None:
    scripts = sorted(path for path in SCRIPTS_QS.rglob("*.py") if path.name != "task_names.py")
    assert scripts
    offences = [line for path in scripts for line in script_offences(path)]
    assert offences == []


@pytest.mark.parametrize(
    ("source", "offends"),
    [
        ('x = "QS_" + str(n)', True),
        ('x = f"QS-{n}.story.md"', True),
        ('x = "the QS pipeline"', True),
        ('"""A docstring with QS_<N>."""', False),
        ("# a comment with QS_<N>\nx = 1", False),
        ('x = "QS_SESSIONS_DIR"', False),
        ('x = "(QS-332: a past task)"', False),
        ('x = "QSDataHandler qs-sessions"', False),
        ("from task_names import PROJECT_PREFIX", True),
        ("from task_names import PROJECT_PREFIX as P\nx = P + '_7'", True),
        ("from task_names import names", False),
        ("x = PROJECT_PREFIX", True),
        ("x = task_names.PROJECT_PREFIX", True),
        ("x = names.prefix", True),
        ("x = sys.prefix", False),
        ('def f():\n    """QS_<N> in a docstring."""\n    return "QS_"', True),
    ],
)
def test_the_script_guard_sees_what_it_must(tmp_path: Path, source: str, offends: bool) -> None:
    path = tmp_path / "some_script.py"
    path.write_text(source + "\n", encoding="utf-8")
    assert bool(script_offences(path)) is offends


def test_the_script_guard_lets_render_agents_read_the_prefix(tmp_path: Path) -> None:
    path = tmp_path / "render_agents.py"
    path.write_text("x = names.prefix\n", encoding="utf-8")
    assert script_offences(path) == []


# --------------------------------------------------------------------------- #
# AC-5 — no template and no shell script writes the prefix
# --------------------------------------------------------------------------- #

_JINJA_COMMENT = re.compile(r"\{#.*?#\}", re.DOTALL)


def template_offences(text: str) -> list[str]:
    """The lines of a template, outside its Jinja comments, that hold a standalone ``QS``."""
    return [line for line in _JINJA_COMMENT.sub("", text).splitlines() if STANDALONE.search(line)]


def shell_offences(text: str) -> list[str]:
    """The lines of a shell script, outside its comments, that hold a standalone ``QS``."""
    return [line for line in text.splitlines() if not line.lstrip().startswith("#") and STANDALONE.search(line)]


def test_no_template_writes_the_prefix() -> None:
    templates = sorted(TEMPLATES.glob("*.j2"))
    assert templates
    offences = {path.name: template_offences(path.read_text(encoding="utf-8")) for path in templates}
    assert {name: lines for name, lines in offences.items() if lines} == {}
    assert shell_offences(WORKTREE_SETUP.read_text(encoding="utf-8")) == []


@pytest.mark.parametrize(
    ("text", "offends"),
    [
        ("the QS pipeline", True),
        ("{# QS-466: history #}\nplain", False),
        ("{#\n QS-466\n#}\nplain", False),
        ("QSDataHandler and qs-sessions", False),
        ("[[ project_prefix ]]_FINDINGS", False),
        ("QS_FINDINGS", True),
    ],
)
def test_the_template_guard_sees_what_it_must(text: str, offends: bool) -> None:
    assert bool(template_offences(text)) is offends


@pytest.mark.parametrize(
    ("text", "offends"),
    [
        ("# Usage: QS_<N>\necho ok", False),
        ("  # QS_ in an indented comment", False),
        ('branch="QS_$1"', True),
    ],
)
def test_the_shell_guard_sees_what_it_must(text: str, offends: bool) -> None:
    assert bool(shell_offences(text)) is offends

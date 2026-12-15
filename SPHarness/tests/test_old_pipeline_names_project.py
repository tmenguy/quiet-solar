"""This pipeline names nothing of the one it is built beside (QS-597 AC-2, D12).

A path of the old pipeline that this one still names works while both trees
are there, and fails the day the old one is removed. So no file of
``SPHarness/``, no ``sph-*`` slash command and not ``sph-harness.yml`` holds
one: its code and tests, its settings directory, its sessions directory, its
agents, its environment variables, its method pages, its commands. The
exceptions are the classifier, which knows every path of the repository, with
its test, and the module that tests both pipelines together.

Past-task references and the prefix are no names of the pipeline; nor is the
marker of the link blocks ``issue_links.py`` reads in old issue bodies. Every
form below is built from pieces, so that this module holds none.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest

from SPHarness.tests._paths import PROJECT_ROOT

pytestmark = pytest.mark.project_check

_OLD = "q" + "s"
_ENV = _OLD.upper()
_METHOD = "docs/" + "workflow"
_SETUP_SCRIPT = "scripts/" + "worktree-setup"
_WORKFLOW = "harness" + ".yml"
EXCEPTIONS = {
    "SPHarness/scripts/targets.py",
    "SPHarness/tests/test_targets.py",
    "SPHarness/tests/test_beside_the_old_pipeline_project.py",
}
_COMMANDS = "create-plan|diagnose-task|finish-task|implement-setup-task|implement-task|release|setup-task|what-next"
FORMS = {
    "its code or tests": rf"(?:scripts|tests)(?:[/.]|\"?\)? / \"){_OLD}(?![a-z0-9])",
    "its worktree script": rf"(?<!SPHarness/){_SETUP_SCRIPT}",
    "its settings directory": rf"\.{_OLD}(?![A-Za-z0-9_])",
    "its sessions directory": rf"{_OLD}-sessions",
    "an agent": rf"(?<![A-Za-z0-9_-]){_OLD}-(?!links\b)",
    "a name of its code": rf"(?<![A-Za-z0-9]){_OLD}_[a-z]",
    "an environment variable": rf"(?<![A-Za-z0-9]){_ENV}_[A-Z]",
    "a method page": rf"{_METHOD}/(?!project-)[a-z]",
    "its method directory, by segments": rf"\"{_METHOD.replace('/', chr(34) + ' / ' + chr(34))}\"(?! / \"project-)",
    "its workflow": rf"(?<!sph-){re.escape(_WORKFLOW)}",
    # Typed by a user: the phase names, with or without their slash, are values of --next-cmd.
    "a slash command": rf"(?<!`)`/(?:{_COMMANDS})\b",
}
_PATTERNS = {name: re.compile(form) for name, form in FORMS.items()}


def names_found(text: str) -> list[tuple[int, str]]:
    """``(line number, form)`` of each name of the old pipeline in ``text``."""
    return [
        (number, name)
        for number, line in enumerate(text.splitlines(), 1)
        for name, pattern in _PATTERNS.items()
        if pattern.search(line)
    ]


def guarded(root: Path) -> list[Path]:
    """Every file of this pipeline under ``root``, on disk; the caches Python and pytest write are skipped."""
    tree = [
        path
        for path in sorted((root / "SPHarness").rglob("*"))
        if path.is_file() and not {"__pycache__", ".pytest_cache"} & set(path.parts)
    ]
    commands = sorted((root / ".claude" / "commands").glob("sph-*.md"))
    return [*tree, *commands, root / ".github" / "workflows" / "sph-harness.yml"]


def test_no_file_names_the_old_pipeline() -> None:
    files = {path.relative_to(PROJECT_ROOT).as_posix(): path for path in guarded(PROJECT_ROOT)}
    assert files.keys() >= EXCEPTIONS
    found = [
        f"{rel}:{number}: {name}"
        for rel, path in files.items()
        if rel not in EXCEPTIONS
        for number, name in names_found(path.read_text(encoding="utf-8"))
    ]
    assert found == []


def test_the_guard_reads_every_kind_of_file() -> None:
    rels = {path.relative_to(PROJECT_ROOT).as_posix() for path in guarded(PROJECT_ROOT)}
    assert rels >= {
        "SPHarness/__init__.py",
        "SPHarness/pytest.ini",
        "SPHarness/docs/rules.md",
        "SPHarness/docs/lanes/bug-product.md",
        "SPHarness/scripts/coverage.ini",
        "SPHarness/scripts/worktree-setup.sh",
        "SPHarness/scripts/agent_templates/_macros.md.j2",
        "SPHarness/tests/launchers/test_sweep.py",
        ".claude/commands/sph-setup-task.md",
        ".github/workflows/sph-harness.yml",
    }


@pytest.mark.parametrize(
    "line",
    [
        f"python scripts/{_OLD}/verify.py",
        f'root / "scripts" / "{_OLD}" / "verify.py"',
        f'(Path("tests") / "{_OLD}")',
        f"from tests.{_OLD}._paths import x",
        f"bash {_SETUP_SCRIPT}.sh",
        f".{_OLD}/settings.json",
        f"'.{_OLD}'",
        f"${{WORKTREE_DIR}}/.{_OLD}/venv",
        f"<git common dir>/{_OLD}-sessions/",
        f"claude --agent {_OLD}-create-plan",
        f"glob('{_OLD}-*.md')",
        f"_{_OLD}_visible_content()",
        f"{_OLD}_launch_7.sh",
        f"{_ENV}_SESSIONS_DIR",
        f"${_ENV}_FAKE_GH_LOG",
        f"{_METHOD}/rules.md",
        f"{_METHOD}/lanes/bug-product.md",
        'ROOT / "docs"' + ' / "workflow" / "lanes"',
        f"`.github/workflows/{_WORKFLOW}`",
        "run `" + "/setup-task --issue 7`",
        "or by hand with `" + "/finish-task`.",
    ],
)
def test_a_name_of_the_old_pipeline_is_found(line: str) -> None:
    assert names_found(line)


@pytest.mark.parametrize(
    "line",
    [
        "python SPHarness/scripts/verify.py",
        "bash SPHarness/scripts/worktree-setup.sh",
        "scripts/worktree-step.sh",
        "tests/test_quality_gate.py",
        f"<!-- {_OLD}-links:start -->",
        f"({_ENV}-466 C2)",
        f"``{_ENV}_<N>``",
        f'PROJECT_PREFIX = "{_ENV}"',
        "[project-rules.md](../../docs/workflow/project-rules.md)",
        "`docs/workflow/project-*.md`",
        ".github/workflows/sph-harness.yml",
        "run `/sph-setup-task`",
        "``/create-plan`` and ``create-plan`` both give ``create-plan``",
    ],
)
def test_what_is_no_name_of_the_old_pipeline_passes(line: str) -> None:
    assert names_found(line) == []

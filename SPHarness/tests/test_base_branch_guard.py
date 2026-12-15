"""The guard of the base branch's literals (QS-540 D8, AC-8).

``main`` and ``master`` are written in ``SPHarness/scripts/project_settings.py`` only
(``DEFAULT_BASE_BRANCH``, ``ALWAYS_PROTECTED``): no other script under
``SPHarness/scripts/``, no agent template and not ``SPHarness/scripts/worktree-setup.sh`` hands them to git or ``gh``.
They take the task's base from ``task_base.py`` or the render variables
``base_branch`` / ``base_ref``.

Every line is read, comments and docstrings included. A line offends when it
holds ``origin/<B>``, the quoted literal ``"<B>"`` or ``'<B>'``, a range
``<B>..``, ``..<B>`` or ``...<B>``, or ``origin <B>``; in the shell script and
the templates, also the word ``git`` or ``gh`` together with the word ``<B>``
not followed by `` checkout`` ("the main checkout" is another notion).
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest

from SPHarness.tests._paths import AGENT_TEMPLATES, HARNESS_SCRIPTS, WORKTREE_SETUP, harness_relative
from SPHarness.tests._sample import SAMPLE_PREFIX

EXEMPT = ("project_settings.py",)

_B = r"(?:main|master)"
_LEFT = r"(?<![\w./-])"
_RIGHT = r"(?![\w-])"
ANYWHERE = (
    re.compile(rf"{_LEFT}origin/{_B}{_RIGHT}"),
    re.compile(rf"{_LEFT}[\"']{_B}[\"']"),
    re.compile(rf"(?<!\.)\.{{2,3}}{_B}{_RIGHT}"),
    re.compile(rf"{_LEFT}{_B}\.{{2,3}}"),
    re.compile(rf"{_LEFT}origin {_B}{_RIGHT}"),
)
TOOL = re.compile(rf"{_LEFT}(?:git|gh){_RIGHT}")
WORD = re.compile(rf"{_LEFT}{_B}{_RIGHT}(?! checkout)")


def offends(line: str, *, shell: bool) -> bool:
    """``line`` names the base branch as a literal; ``shell`` adds the git-or-gh rule of the shell script and
    the templates."""
    if any(pattern.search(line) for pattern in ANYWHERE):
        return True
    return shell and bool(TOOL.search(line)) and bool(WORD.search(line))


def offences(path: Path, *, shell: bool) -> list[str]:
    lines = path.read_text(encoding="utf-8").splitlines()
    return [
        f"{harness_relative(path)}:{n}: {line.strip()[:80]}"
        for n, line in enumerate(lines, 1)
        if offends(line, shell=shell)
    ]


def guarded() -> list[tuple[Path, bool]]:
    scripts = [(path, False) for path in sorted(HARNESS_SCRIPTS.rglob("*.py")) if path.name not in EXEMPT]
    templates = [(path, True) for path in sorted(AGENT_TEMPLATES.glob("*.j2"))]
    return [*scripts, *templates, (WORKTREE_SETUP, True)]


def test_the_tree_names_no_base_branch() -> None:
    """AC-8: the guard passes on the tree."""
    found = [line for path, shell in guarded() for line in offences(path, shell=shell)]
    assert found == []


def test_the_guard_reads_what_it_must() -> None:
    files = {harness_relative(path) for path, _ in guarded()}
    assert {"SPHarness/scripts/verify.py", "SPHarness/scripts/change_set.py"} <= files
    assert "SPHarness/scripts/launchers/claude.py" in files
    assert "SPHarness/scripts/agent_templates/_implement.md.j2" in files
    assert "SPHarness/scripts/worktree-setup.sh" in files
    assert "SPHarness/scripts/release.py" in files  # QS-579 AC-11: no longer exempt
    assert "SPHarness/scripts/project_settings.py" not in files


@pytest.mark.parametrize(
    "line",
    [
        'ref = "origin/main"',
        'run_git(["diff", "main...HEAD"])',
        "git fetch origin main",
        "git log HEAD..main",
        '["diff", "x...master"]',
        'PROTECTED = ("main", "master")',
        "if branch == 'master':",
        "# fetch so that origin/master is fresh",
        "git diff main..HEAD",
    ],
)
def test_the_guard_flags_a_literal(line: str) -> None:
    assert offends(line, shell=False)
    assert offends(line, shell=True)


def test_the_guard_flags_a_git_line_of_the_shell_script() -> None:
    line = 'if ! git -C "$MAIN_DIR" merge-base --is-ancestor "$BRANCH" main 2>/dev/null; then'
    assert offends(line, shell=True)
    assert not offends(line, shell=False)
    assert offends("run gh pr create --base master", shell=True)


@pytest.mark.parametrize(
    "line",
    [
        "the main checkout",
        "git -C the main checkout fetches",
        "Symlinks venv, config, and non-git packages from the main worktree.",
        "main_dir = get_main_worktree()",
        "def main() -> None:",
        "domain...",
        "the git main_dir",
        "git push origin mainline",
        "origin/maintenance",
        "a remain..der",
        f'branch = "{SAMPLE_PREFIX}_main"',
        "xorigin/main",
    ],
)
def test_the_guard_lets_through_what_is_no_base(line: str) -> None:
    assert not offends(line, shell=True)

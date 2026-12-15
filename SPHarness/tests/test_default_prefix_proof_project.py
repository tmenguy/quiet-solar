"""The proof: a script that writes the default prefix where it should read the settings fails a test (QS-557).

For each of six parts, a copy of the harness (``SPHarness/scripts/``,
``SPHarness/scripts/worktree-setup.sh``, ``SPHarness/tests/``, this installation's
``pytest.ini`` and an empty ``tests/__init__.py``) has one script changed to
write ``task_names.PROJECT_PREFIX``; the part's test modules run on it in a
nested pytest that stops at its first failure. The failed test then runs on
an unchanged copy, where it must pass: the failure comes from the change,
not from a broken copy.

Marked ``project_check``: the nested runs use this installation's
``pytest.ini`` (markers, ``--strict-markers``, ``pythonpath``), a file
outside the harness's trees. The module writes no default prefix: every
change is built from ``task_names.PROJECT_PREFIX``. Each part names its
script by its path in a string constant, so a change to that script selects
this module in ``--impacted`` (the subprocess closure).
"""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

import pytest
import task_names  # type: ignore[import-not-found]
from gate_helpers import failed_id_lines  # type: ignore[import-not-found]

from SPHarness.tests._paths import HARNESS_SCRIPTS, HARNESS_TESTS, PROJECT_ROOT, WORKTREE_SETUP

pytestmark = pytest.mark.project_check

_P = task_names.PROJECT_PREFIX
# What the changed Python scripts give instead of the names the settings give.
_DEFAULT_NAMES = "task_names.TaskNames(task_names.PROJECT_PREFIX)"
# The environment a nested run does not inherit: coverage's subprocess hooks and the gate's pytest options.
_DROPPED_ENV = ("COV_CORE_", "COVERAGE_", "PYTEST_")
_FAILED = "FAILED "


@dataclass(frozen=True)
class Part:
    """A part: the script changed in the copy (repository-relative), its anchor (a pattern) and what replaces
    each match, and the test modules run."""

    script: str
    anchor: str
    replacement: str
    modules: tuple[str, ...]


_PARTS = {
    "task names": Part(
        "SPHarness/scripts/task_names.py",
        re.escape("TaskNames(prefix or PROJECT_PREFIX)"),
        "TaskNames(PROJECT_PREFIX)",
        ("SPHarness/tests/test_task_names.py",),
    ),
    "setup": Part(
        "SPHarness/scripts/setup_task.py",
        r"task_names\.require_names\([^)]*\)",
        _DEFAULT_NAMES,
        ("SPHarness/tests/test_setup_task.py",),
    ),
    "worktree": Part(
        "SPHarness/scripts/worktree-setup.sh",
        re.escape('BRANCH="$1"'),
        f'BRANCH="{_P}_${{1##*_}}"',
        ("SPHarness/tests/test_worktree_setup.py",),
    ),
    "finish": Part(
        "SPHarness/scripts/finish_task.py",
        r"task_names\.names\(main=[^)]*\)",
        _DEFAULT_NAMES,
        ("SPHarness/tests/test_finish_task.py",),
    ),
    "review ledger": Part(
        "SPHarness/scripts/review_ledger.py",
        re.escape("task_names.names()"),
        _DEFAULT_NAMES,
        ("SPHarness/tests/test_review_ledger.py",),
    ),
    "sessions": Part(
        "SPHarness/scripts/launchers/sessions.py",
        re.escape("task_names.names()"),
        _DEFAULT_NAMES,
        ("SPHarness/tests/launchers/test_sessions.py", "SPHarness/tests/test_sweep_sessions.py"),
    ),
}


def changed(text: str, part: Part) -> str:
    """``text`` with every match of the part's anchor changed; the case fails naming the anchor when none."""
    result, count = re.subn(part.anchor, lambda _: part.replacement, text)
    if count == 0:
        pytest.fail(f"{part.script}: the proof's anchor {part.anchor!r} is no longer there: update the proof")
    return result


def _failed_ids(stdout: str) -> list[str]:
    """The node ids of the ``FAILED`` lines of pytest's short test summary (the gate's reader), in order."""
    lines = [line for line in failed_id_lines(stdout.splitlines()) if line.startswith(_FAILED)]
    return [line.removeprefix(_FAILED).split(" - ", 1)[0] for line in lines]


def _copy(root: Path) -> Path:
    """The harness, copied under ``root`` (no ``__pycache__``), with this installation's ``pytest.ini``."""
    skip = shutil.ignore_patterns("__pycache__", ".pytest_cache")
    shutil.copytree(HARNESS_SCRIPTS, root / "SPHarness" / "scripts", ignore=skip)
    shutil.copy2(WORKTREE_SETUP, root / "scripts" / WORKTREE_SETUP.name)
    shutil.copytree(HARNESS_TESTS, root / "SPHarness" / "tests", ignore=skip)
    (root / "tests" / "__init__.py").write_text("", encoding="utf-8")
    shutil.copy2(PROJECT_ROOT / "pytest.ini", root / "pytest.ini")
    return root


def _run(root: Path, targets: list[str]) -> subprocess.CompletedProcess[str]:
    """The nested pytest on ``targets``, in ``root``, stopping at its first failure."""
    env = {key: value for key, value in os.environ.items() if not key.startswith(_DROPPED_ENV)}
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    command = [sys.executable, "-m", "pytest", *targets, "-x", "-q", "-rf", "-p", "no:cacheprovider"]
    return subprocess.run(
        [*command, "--confcutdir=SPHarness/tests"], cwd=root, env=env, capture_output=True, text=True, check=False
    )


@pytest.mark.parametrize("name", list(_PARTS))
def test_a_script_that_writes_the_default_prefix_fails_a_test_of_its_part(tmp_path: Path, name: str) -> None:
    part = _PARTS[name]
    copy = _copy(tmp_path / "changed")
    script = copy / part.script
    script.write_text(changed(script.read_text(encoding="utf-8"), part), encoding="utf-8")

    run = _run(copy, list(part.modules))
    failed = _failed_ids(run.stdout)
    assert run.returncode == 1 and failed, f"no test of {name} failed:\n{run.stdout[-3000:]}\n{run.stderr[-3000:]}"

    control = _run(_copy(tmp_path / "unchanged"), failed[:1])
    assert control.returncode == 0, f"{failed[0]} fails on the unchanged copy too:\n{control.stdout[-3000:]}"


def test_an_anchor_no_longer_there_fails_the_case_with_its_name() -> None:
    part = _PARTS["review ledger"]
    with pytest.raises(pytest.fail.Exception, match=re.escape(repr(part.anchor))):
        changed("nothing to change\n", part)


def test_the_failed_tests_are_read_from_the_summary_only() -> None:
    """Review F-004: a captured line that starts with ``FAILED`` above pytest's summary is no failed test."""
    stdout = (
        "----- Captured stdout call -----\n"
        "FAILED SPHarness/tests/test_x.py::test_captured - printed by a test\n"
        "=========================== short test summary info ============================\n"
        "FAILED SPHarness/tests/test_x.py::test_real - AssertionError: x\n"
        "!!!!!!!!!!!!!!!!!!!!!!!!!! stopping after 1 failures !!!!!!!!!!!!!!!!!!!!!!!!!!!\n"
    )
    assert _failed_ids(stdout) == ["SPHarness/tests/test_x.py::test_real"]

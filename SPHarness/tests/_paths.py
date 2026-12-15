"""Where the harness's code and tests are, and where this installation is.

The one module under ``SPHarness/tests`` that computes the repository root
(``SPHarness/tests/test_project_check_guard.py`` enforces it). Import it only as
``from SPHarness.tests._paths import <names>``.

- ``HARNESS_SCRIPTS``, ``AGENT_TEMPLATES``, ``WORKTREE_SETUP`` and
  ``HARNESS_TESTS`` are the harness's code and its tests: reading them is
  a harness test.
- ``PROJECT_ROOT`` is this installation of the harness, the repository it
  is installed in. A test module that imports it reads the installation:
  it is marked ``project_check``, as a module-level ``pytestmark``.
"""

from __future__ import annotations

from pathlib import Path

_ROOT = Path(__file__).resolve().parents[2]

HARNESS_SCRIPTS = _ROOT / "SPHarness" / "scripts"
AGENT_TEMPLATES = HARNESS_SCRIPTS / "agent_templates"
WORKTREE_SETUP = _ROOT / "SPHarness" / "scripts" / "worktree-setup.sh"
HARNESS_TESTS = _ROOT / "SPHarness" / "tests"
PROJECT_ROOT = _ROOT


def harness_relative(path: Path) -> str:
    """The repository-relative POSIX path of a file of the harness's code or tests.

    Raises ``ValueError`` for a path outside ``HARNESS_SCRIPTS`` and
    ``HARNESS_TESTS`` that is not ``WORKTREE_SETUP``.
    """
    if path == WORKTREE_SETUP or path.is_relative_to(HARNESS_SCRIPTS) or path.is_relative_to(HARNESS_TESTS):
        return path.relative_to(_ROOT).as_posix()
    raise ValueError(f"{path} is not part of the harness's code or tests")

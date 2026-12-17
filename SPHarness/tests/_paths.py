"""Where the harness's files are, and where the project it is installed in is.

The one module under ``SPHarness/tests`` that computes the repository root
(``SPHarness/tests/test_project_check_guard.py`` enforces it). Import it only as
``from SPHarness.tests._paths import <names>``.

- ``HARNESS_DIR`` is ``SPHarness/`` itself; ``HARNESS_SCRIPTS``,
  ``AGENT_TEMPLATES``, ``WORKTREE_SETUP``, ``HARNESS_INSTALL``,
  ``HARNESS_TESTS``, ``HARNESS_DOCS`` and ``HARNESS_PYTEST_INI`` are files of it: reading them
  is a harness test. A test that needs the directory which holds
  ``SPHarness/`` takes the fixture ``harness_alone`` of the conftest.
- ``PROJECT_ROOT`` is the repository the harness is installed in. A test
  module that imports it checks that project: it is marked
  ``project_check``, as a module-level ``pytestmark``.
- ``no_project()`` says why such a test has nothing to check.
"""

from __future__ import annotations

from pathlib import Path

_ROOT = Path(__file__).resolve().parents[2]

HARNESS_DIR = _ROOT / "SPHarness"
HARNESS_SCRIPTS = HARNESS_DIR / "scripts"
AGENT_TEMPLATES = HARNESS_SCRIPTS / "agent_templates"
WORKTREE_SETUP = HARNESS_SCRIPTS / "worktree-setup.sh"
HARNESS_INSTALL = HARNESS_DIR / "install"
HARNESS_TESTS = HARNESS_DIR / "tests"
HARNESS_DOCS = HARNESS_DIR / "docs"
HARNESS_PYTEST_INI = HARNESS_DIR / "pytest.ini"
PROJECT_ROOT = _ROOT


def no_project() -> str | None:
    """Why there is no project around the harness, the reason a project check is skipped; ``None`` when there is one."""
    settings = PROJECT_ROOT / ".sph" / "settings.json"
    return None if settings.is_file() else f"no project here: {settings} does not exist"


def harness_relative(path: Path) -> str:
    """The repository-relative POSIX path of a file of the harness's code or tests.

    Raises ``ValueError`` for a path outside ``HARNESS_SCRIPTS`` and
    ``HARNESS_TESTS``.
    """
    if path.is_relative_to(HARNESS_SCRIPTS) or path.is_relative_to(HARNESS_TESTS):
        return path.relative_to(_ROOT).as_posix()
    raise ValueError(f"{path} is not part of the harness's code or tests")

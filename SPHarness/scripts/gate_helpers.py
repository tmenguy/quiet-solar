#!/usr/bin/env python3
"""Where the harness's code and tests are, how their pytest run starts, and an import resolver.

- :func:`import_base` and :func:`module_files` resolve a ``from … import …``
  to the files it can load; the project-check guard of the harness tests
  reads imports with them.
- :data:`HARNESS_CODE`, :data:`HARNESS_TESTS`, :data:`HARNESS_CONFCUTDIR` and :data:`HARNESS_SETTINGS`:
  where the harness's code and its tests live, and the flags that keep a project's conftest and its
  ``pytest.ini`` out of their pytest run; :data:`HARNESS_RERUN_HINT` and :func:`copy_rerun_hint`: how to
  rerun and debug the failing ones. ``verify.py`` uses them.
- :func:`copy_harness`: what the harness alone is, for the run of its tests with no project and for the tests
  that need such a tree.

Standard library only.
"""

from __future__ import annotations

import ast
import shlex
import shutil
from pathlib import Path

# The harness's code.
HARNESS_CODE = "SPHarness/scripts"
# The harness's tests, and their pytest run's cut-off: pytest loads a conftest only from `--confcutdir` down.
HARNESS_TESTS = "SPHarness/tests"
HARNESS_CONFCUTDIR = f"--confcutdir={HARNESS_TESTS}"
# The harness's own pytest settings, read in place of the project's; the root directory stays the tree's root, where
# the run starts, so that a node id reads `SPHarness/tests/…`.
HARNESS_SETTINGS = ("-c", "SPHarness/pytest.ini", "--rootdir=.")
# The failing ids are printed above it; it names no command for the whole directory. On the harness's interpreter: with
# no `-c`, pytest takes `SPHarness/pytest.ini`, which does not serve the plugins of a project's environment.
HARNESS_RERUN_HINT = (
    "rerun the failing ones: python SPHarness/scripts/verify.py --quick <their node ids>; "
    f"debug one: .sph/venv/bin/python -m pytest <node id> {HARNESS_CONFCUTDIR}"
)


def copy_harness(harness: Path, directory: Path) -> None:
    """Copy ``harness``, a tree's ``SPHarness/``, under its name into ``directory``: what git and the tools leave in it
    set aside, its links as they are, so that one that leads nowhere stops nothing."""
    skip = shutil.ignore_patterns("__pycache__", ".pytest_cache", ".git")
    shutil.copytree(harness, directory / harness.name, symlinks=True, ignore=skip)


def copy_rerun_hint(directory: str, python: str) -> str:
    """How to rerun a test that failed in ``directory``, a copy of ``SPHarness/`` alone, with the interpreter ``python``
    of the tree: there, since the same test may pass in the tree."""
    return (
        f"run in a copy of SPHarness/ alone; rerun one there: cd {shlex.quote(directory)} && "
        f"{shlex.quote(python)} -m pytest <node id> {HARNESS_CONFCUTDIR}"
    )


def import_base(node: ast.ImportFrom, module: Path, root: Path, package: str) -> tuple[Path, list[str]] | None:
    """Where ``from … import …`` in ``module`` looks: ``(directory, module parts)``, or ``None`` outside ``package``.

    A relative import counts from ``module``'s directory; an absolute one
    must start with ``package`` (dotted, ``""`` for top-level modules),
    which maps to ``root``.
    """
    if node.level:
        base = module.parent
        for _ in range(node.level - 1):
            base = base.parent
        return base, node.module.split(".") if node.module else []
    if not node.module:
        return None
    names = node.module.split(".")
    prefix = package.split(".") if package else []
    if names[: len(prefix)] != prefix:
        return None
    return root, names[len(prefix) :]


def module_files(base: Path, parts: list[str]) -> list[Path]:
    """The files that the module ``parts`` under ``base`` can be: ``<x>.py`` or ``<x>/__init__.py``."""
    if not parts:
        candidates = [base / "__init__.py"]
    else:
        target = base.joinpath(*parts)
        candidates = [target.with_suffix(".py"), target / "__init__.py"]
    return [candidate for candidate in candidates if candidate.is_file()]

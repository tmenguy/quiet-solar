#!/usr/bin/env python3
"""Helpers that a project's gate and the harness's tests share: an import resolver and pytest's failing ids.

- :func:`import_base` and :func:`module_files` resolve a ``from … import …``
  to the files it can load; the project-check guard of the harness tests
  reads imports with them.
- :func:`failed_id_lines` reads the failing tests from pytest's output.
- :data:`HARNESS_CODE`, :data:`HARNESS_TESTS`, :data:`HARNESS_CONFCUTDIR` and :data:`HARNESS_SETTINGS`:
  where the harness's code and its tests live, and the flags that keep a project's conftest and its
  ``pytest.ini`` out of their pytest run; :data:`HARNESS_RERUN_HINT`: how to rerun and debug the failing
  ones. ``verify.py --harness-tests`` and a project's gate use them.

The harness's tests import them from here, never from a project's gate.
Standard library only.
"""

from __future__ import annotations

import ast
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


def failed_id_lines(stdout_lines: list[str]) -> list[str]:
    """The ``FAILED `` and ``ERROR `` lines of pytest's short test summary, whole and in order.

    Only the lines after the separator holding ``short test summary info``
    (``-ra`` makes pytest write it): a captured log record before it
    (``ERROR    module:file.py:12 …``) is not a failing test.
    """
    ids: list[str] = []
    in_summary = False
    for raw in stdout_lines:
        line = raw.rstrip("\n")
        if not in_summary:
            in_summary = line.startswith("=") and "short test summary info" in line
        elif line.startswith(("FAILED ", "ERROR ")):
            ids.append(line)
    return ids

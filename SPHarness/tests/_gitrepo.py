"""A real-git fixture for the ``SPHarness/scripts/worktree-setup.sh`` tests, built on the sample project.

:func:`make_repo` builds the sample (``SPHarness/tests/_sample.py``: a bare
``origin`` on the base ``trunk``, its clone, the sample's settings, product
and git identity, git isolated in ``Repo.env`` and in the process
environment) and adds, tracked, a copy of ``SPHarness/scripts/worktree-setup.sh`` and a
``.gitignore``; then the untracked items a project's worktree step may
link or copy: ``venv/``, ``config/<x>``, ``.mypy_cache/`` and
``.testmondata``. Without a step, the script links and copies none of them
(QS-579).
"""

from __future__ import annotations

import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path

import pytest

from SPHarness.tests._paths import WORKTREE_SETUP
from SPHarness.tests._sample import SAMPLE_BASE, Sample, make_sample

BASH = "/bin/bash" if Path("/bin/bash").exists() else (shutil.which("bash") or "bash")

_TRACKED = {
    "SPHarness/scripts/worktree-setup.sh": WORKTREE_SETUP.read_text(encoding="utf-8"),
    ".gitignore": "venv\nvenv/\nconfig/\n.mypy_cache/\n.testmondata\n__pycache__/\n",
}


@dataclass
class Repo(Sample):
    """The sample, with the worktree script: :attr:`clone` is its main checkout."""

    @property
    def clone(self) -> Path:
        return self.main

    def setup(
        self, branch: str, directory: Path | str | None = None, base: str = SAMPLE_BASE, step: Path | None = None
    ) -> subprocess.CompletedProcess[str]:
        """The script for the task branch ``branch`` on ``base``, in ``directory`` (by default :attr:`worktrees`),
        given the project's worktree ``step`` when not ``None`` (QS-579)."""
        args = [branch, str(self.worktrees if directory is None else directory), base]
        return self.run(*args, *([] if step is None else [str(step)]))

    def run(self, *args: str) -> subprocess.CompletedProcess[str]:
        """The script with raw arguments."""
        return subprocess.run(
            [BASH, str(self.clone / "SPHarness" / "scripts" / "worktree-setup.sh"), *args],
            cwd=str(self.clone),
            env=self.env,
            capture_output=True,
            text=True,
            check=False,
        )


def make_repo(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Repo:
    """The sample under ``tmp_path``, plus the tracked script and ``.gitignore``, pushed; untracked seed sources."""
    sample = make_sample(tmp_path, monkeypatch, files=_TRACKED)
    repo = Repo(root=sample.root, origin=sample.origin, main=sample.main, env=sample.env, settings=sample.settings)
    clone = repo.clone

    # Untracked seed sources.
    (clone / "venv" / "bin").mkdir(parents=True)
    (clone / "venv" / "bin" / "python").write_text("#!/bin/sh\nexit 0\n")
    (clone / "config").mkdir()
    (clone / "config" / "secrets.yaml").write_text("x: 1\n")
    (clone / ".mypy_cache").mkdir()
    (clone / ".mypy_cache" / "cache.json").write_text("{}")
    (clone / ".testmondata").write_text("testmon")
    return repo

"""A real-git fixture for the ``scripts/worktree-setup.sh`` tests, built on the sample project.

:func:`make_repo` builds the sample (``tests/qs/_sample.py``: a bare
``origin`` on the base ``trunk``, its clone, the sample's settings, product
and git identity, git isolated in ``Repo.env`` and in the process
environment) and adds, tracked, a copy of ``scripts/worktree-setup.sh`` and a
``custom_components/quiet_solar`` package; then the untracked seed sources
``venv/``, ``config/<x>``, ``custom_components/<other>/``, ``.mypy_cache/``
and ``.testmondata``.
"""

from __future__ import annotations

import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path

import pytest

from tests.qs._paths import WORKTREE_SETUP
from tests.qs._sample import SAMPLE_BASE, make_sample

BASH = "/bin/bash" if Path("/bin/bash").exists() else (shutil.which("bash") or "bash")

# The worktree script links each untracked ``custom_components/<name>`` into a worktree's ``custom_components/``
# without creating it: only a tracked file under ``custom_components/`` makes it exist there (QS-557 D5).
_TRACKED = {
    "scripts/worktree-setup.sh": WORKTREE_SETUP.read_text(encoding="utf-8"),
    "custom_components/quiet_solar/__init__.py": '"""qs."""\n',
    ".gitignore": "venv\nvenv/\nconfig/\n.mypy_cache/\n.testmondata\ncustom_components/other\n__pycache__/\n",
}


@dataclass
class Repo:
    root: Path
    origin: Path
    clone: Path
    env: dict[str, str]

    @property
    def worktrees(self) -> Path:
        return self.clone.parent / f"{self.clone.name}-worktrees"

    def git(self, *args: str, cwd: Path | None = None, check: bool = True) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            ["git", *args],
            cwd=str(cwd or self.clone),
            env=self.env,
            capture_output=True,
            text=True,
            check=check,
        )

    def setup(
        self, branch: str, directory: Path | str | None = None, base: str = SAMPLE_BASE
    ) -> subprocess.CompletedProcess[str]:
        """The script for the task branch ``branch`` on ``base``, in ``directory`` (by default :attr:`worktrees`)."""
        return self.run(branch, str(self.worktrees if directory is None else directory), base)

    def run(self, *args: str) -> subprocess.CompletedProcess[str]:
        """The script with raw arguments."""
        return subprocess.run(
            [BASH, str(self.clone / "scripts" / "worktree-setup.sh"), *args],
            cwd=str(self.clone),
            env=self.env,
            capture_output=True,
            text=True,
            check=False,
        )


def make_repo(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Repo:
    """The sample under ``tmp_path``, plus the tracked script and package, pushed; untracked seed sources."""
    sample = make_sample(tmp_path, monkeypatch, files=_TRACKED)
    repo = Repo(root=sample.root, origin=sample.origin, clone=sample.main, env=sample.env)
    clone = repo.clone

    # Untracked seed sources.
    (clone / "venv" / "bin").mkdir(parents=True)
    (clone / "venv" / "bin" / "python").write_text("#!/bin/sh\nexit 0\n")
    (clone / "config").mkdir()
    (clone / "config" / "secrets.yaml").write_text("x: 1\n")
    (clone / "custom_components" / "other").mkdir()
    (clone / "custom_components" / "other" / "__init__.py").write_text("")
    (clone / ".mypy_cache").mkdir()
    (clone / ".mypy_cache" / "cache.json").write_text("{}")
    (clone / ".testmondata").write_text("testmon")
    return repo

"""This installation's own steps: the bricks ``worktree.sh`` and ``release.sh`` of ``scripts/project/`` (QS-579 D13).

The harness runs the generic part of the worktree setup and of the
release; this installation gives the rest in two bricks. These tests run
the real files: this installation's worktree brick on the sample's main
checkout and worktree, through ``SPHarness/scripts/worktree-setup.sh``, gives the links
and copies the script gave before it had a step; the release brick starts
``scripts/release-step.py``, which bumps the manifest's version and nothing
else.

Marked ``project_check`` (it runs files of the real repository outside the
harness) and ``default_prefix_values`` (it writes this installation's
product paths).
"""

from __future__ import annotations

import json
import subprocess
import sys
from collections.abc import Iterator
from pathlib import Path

import pytest

from SPHarness.tests._gitrepo import Repo, make_repo
from SPHarness.tests._paths import PROJECT_ROOT
from SPHarness.tests._sample import SAMPLE_BASE, SAMPLE_NAMES
from SPHarness.tests.conftest import write_brick, write_harness_python

pytestmark = [pytest.mark.project_check, pytest.mark.default_prefix_values]

WORKTREE_STEP = PROJECT_ROOT / "scripts" / "project" / "worktree.sh"
RELEASE_BRICK = PROJECT_ROOT / "scripts" / "project" / "release.sh"
RELEASE_STEP = PROJECT_ROOT / "scripts" / "release-step.py"
BRANCH = SAMPLE_NAMES.branch(42)
PACKAGES = Path("custom_components")
TRACKED = PACKAGES / "quiet_solar"
MANIFEST = TRACKED / "manifest.json"


@pytest.fixture
def repo(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[Repo]:
    yield make_repo(tmp_path, monkeypatch)


def _links_to_main(repo: Repo, wt: Path, *items: str) -> None:
    """Each item of the worktree is a symlink, with an absolute target, to the main checkout's item."""
    for item in items:
        assert (wt / item).is_symlink(), item
        assert Path((wt / item).readlink()).is_absolute()
        assert (wt / item).resolve() == (repo.clone / item).resolve()


@pytest.mark.parametrize("tracked_package", [False, True], ids=["no-tracked-package", "a-tracked-package"])
def test_the_worktree_step_links_and_copies_as_before(repo: Repo, tracked_package: bool) -> None:
    """AC-5: ``venv`` and the untracked ``config/`` items are linked, a tracked one is checked out; each
    untracked package is linked, the directory created when no tracked package puts it there, but the tracked
    package and ``__pycache__``; the two caches are copies, not links. The harness's own script links
    ``.sph/venv`` (QS-608 AC-7)."""
    (repo.clone / "config" / "configuration.yaml").write_text("tracked: true\n")
    repo.git("add", "-f", "config/configuration.yaml")
    if tracked_package:
        (repo.clone / TRACKED).mkdir(parents=True)
        (repo.clone / TRACKED / "__init__.py").write_text('"""The tracked package."""\n')
        repo.git("add", str(TRACKED))
    repo.git("commit", "-q", "-m", "tracked files")
    repo.git("push", "-q", "origin", SAMPLE_BASE)
    (repo.clone / PACKAGES / "other").mkdir(parents=True)
    (repo.clone / PACKAGES / "other" / "__init__.py").write_text("")
    (repo.clone / PACKAGES / "__pycache__").mkdir()
    (repo.clone / "config" / ".storage").mkdir()
    write_harness_python(repo.clone)
    write_brick(repo.clone, "worktree.sh", WORKTREE_STEP.read_text(encoding="utf-8"))

    res = repo.setup(BRANCH)
    assert res.returncode == 0, res.stdout + res.stderr
    wt = repo.worktrees / BRANCH
    _links_to_main(repo, wt, "venv", ".sph/venv", "config/secrets.yaml", "config/.storage", str(PACKAGES / "other"))
    assert (wt / "config" / "configuration.yaml").is_file()
    assert not (wt / "config" / "configuration.yaml").is_symlink()
    assert not (wt / PACKAGES / "__pycache__").exists()
    if tracked_package:
        assert (wt / TRACKED).is_dir()
        assert not (wt / TRACKED).is_symlink()
        assert (wt / TRACKED / "__init__.py").is_file()
    else:
        assert not (wt / TRACKED).exists()
    for cache in (".mypy_cache", ".testmondata"):
        assert (wt / cache).exists()
        assert not (wt / cache).is_symlink()
    assert (wt / ".testmondata").read_text() == "testmon"
    assert "To activate the venv: source venv/bin/activate" in res.stderr.splitlines()


def test_the_worktree_step_prints_the_activation_hint_last(repo: Repo, tmp_path: Path) -> None:
    """AC-5: run alone on a main checkout and a worktree, the hint is its last line; a missing cache warns. The
    step leaves the harness's environment to the harness's script (QS-608 AC-7)."""
    write_harness_python(repo.clone)
    (repo.clone / ".mypy_cache" / "cache.json").unlink()
    (repo.clone / ".mypy_cache").rmdir()
    wt = tmp_path / "wt"
    wt.mkdir()
    res = subprocess.run(
        ["bash", str(WORKTREE_STEP), str(repo.clone), str(wt)], cwd=wt, env=repo.env, capture_output=True, text=True
    )
    assert res.returncode == 0, res.stdout + res.stderr
    lines = res.stdout.splitlines()
    assert lines[-1] == "To activate the venv: source venv/bin/activate"
    assert "Warning: .mypy_cache absent in main worktree — first inner-loop run will be slower" in lines
    assert "Seeded .testmondata from main worktree" in lines
    assert not (wt / ".sph").exists()


@pytest.mark.parametrize("args", [[], ["<main>"], ["<main>", "<missing>"]])
def test_the_worktree_step_needs_two_directories(repo: Repo, tmp_path: Path, args: list[str]) -> None:
    given = [{"<main>": str(repo.clone), "<missing>": str(tmp_path / "missing")}[arg] for arg in args]
    res = subprocess.run(["bash", str(WORKTREE_STEP), *given], env=repo.env, capture_output=True, text=True)
    assert res.returncode == 2
    assert res.stderr.startswith("Usage: ")


def _release_step(cwd: Path, *args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run([sys.executable, str(RELEASE_STEP), *args], cwd=cwd, capture_output=True, text=True)


def test_the_release_step_bumps_the_version_and_nothing_else(tmp_path: Path) -> None:
    """AC-8: the manifest's ``version`` is the version given; every other byte of the file stays."""
    manifest = tmp_path / MANIFEST
    manifest.parent.mkdir(parents=True)
    before = '{\n  "domain": "x",\n  "requirements": ["a==1"],\n  "version":  "2026.1.1.0",\n  "z": 1\n}\n'
    manifest.write_text(before, encoding="utf-8")
    res = _release_step(tmp_path, "2026.12.15.3")
    assert res.returncode == 0, res.stdout + res.stderr
    after = manifest.read_text(encoding="utf-8")
    assert after == before.replace('"version":  "2026.1.1.0"', '"version": "2026.12.15.3"')
    assert json.loads(after)["version"] == "2026.12.15.3"


def test_the_release_brick_starts_the_step_in_its_checkout(tmp_path: Path) -> None:
    """The brick goes to the root of the checkout it is in, whatever the directory it is started from."""
    for source in (RELEASE_BRICK, RELEASE_STEP, PROJECT_ROOT / "scripts" / "brick-python.sh"):
        copy = tmp_path / source.relative_to(PROJECT_ROOT)
        copy.parent.mkdir(parents=True, exist_ok=True)
        copy.write_text(source.read_text(encoding="utf-8"), encoding="utf-8")
    manifest = tmp_path / MANIFEST
    manifest.parent.mkdir(parents=True)
    manifest.write_text('{"version": "1"}\n', encoding="utf-8")
    python = tmp_path / "venv" / "bin" / "python"
    python.parent.mkdir(parents=True)
    python.symlink_to(sys.executable)
    brick = tmp_path / RELEASE_BRICK.relative_to(PROJECT_ROOT)
    res = subprocess.run(["bash", str(brick), "2026.12.15.3"], cwd="/", capture_output=True, text=True)
    assert res.returncode == 0, res.stdout + res.stderr
    assert json.loads(manifest.read_text(encoding="utf-8")) == {"version": "2026.12.15.3"}


def test_the_release_step_fails_without_the_manifest(tmp_path: Path) -> None:
    res = _release_step(tmp_path, "2026.12.15.0")
    assert res.returncode == 1
    assert "manifest.json" in res.stderr


@pytest.mark.parametrize("args", [[], [""], ["a", "b"]])
def test_the_release_step_needs_one_version(tmp_path: Path, args: list[str]) -> None:
    res = _release_step(tmp_path, *args)
    assert res.returncode == 2
    assert res.stderr.startswith("Usage: ")

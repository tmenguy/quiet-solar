"""The sample project: what the in-process harness code sees by default.

Its prefix is ``SMP``, its base ``trunk``, its product ``src/sample/``, its
tests ``checks/`` (:data:`SAMPLE_PATHS`). The conftest's defaults answer its
names, base and paths (``SPHarness/tests/conftest.py``); a
test that needs a real repository builds one with :func:`make_sample` or
the ``sample`` fixture. Import it only as
``from SPHarness.tests._sample import <names>``.

- :data:`SAMPLE_NAMES` is ``task_names.TaskNames(SAMPLE_PREFIX)`` of the
  module imported at collection: for expected strings and module-level
  constants only. Names handed to in-process code are built at test time
  (:attr:`Sample.names`, or ``task_names.TaskNames(SAMPLE_PREFIX)``).
- :func:`make_sample` isolates git in the returned ``env`` and in the
  process environment, so in-process code that runs ``git`` reads no
  configuration of the developer.
- :data:`SAMPLE_BRICKS` are its bricks, for ``files``: in ``sh``, with
  no Python behind them; :data:`SAMPLE_ENTRY_FILES` its entry files.
- :func:`make_submodule` turns the ``SPHarness/`` of a built project into a
  submodule, from a local origin, which :func:`publish_harness` makes: no
  network.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pytest

from SPHarness.tests._paths import HARNESS_SCRIPTS

# The modules that build constants from SAMPLE_NAMES import it at collection, before the autouse fixture of
# conftest.py puts SPHarness/scripts on sys.path: it is put there here (idempotent with the fixture).
if str(HARNESS_SCRIPTS) not in sys.path:
    sys.path.insert(0, str(HARNESS_SCRIPTS))

import task_names  # type: ignore[import-not-found]  # noqa: E402

SAMPLE_PREFIX = "SMP"
SAMPLE_BASE = "trunk"
SAMPLE_PRODUCT = "src/sample"
SAMPLE_TESTS = "checks"
# The sample's paths, unlike a real project's: a factory file inside the product's tests, a build file at
# the root, written with the trailing `/` that means nothing, and `tools/`, which no sample has.
SAMPLE_PATHS: dict[str, list[str]] = {
    "shipped": [f"{SAMPLE_PRODUCT}/"],
    "product": [f"{SAMPLE_TESTS}/"],
    "factory": ["scripts/", "tools/", f"{SAMPLE_TESTS}/test_build.py", "build.cfg/", ".gitignore"],
    "neutral": ["README.md"],
}
SAMPLE_SETTINGS: dict[str, Any] = {
    "project_prefix": SAMPLE_PREFIX,
    "base_branch": SAMPLE_BASE,
    "paths": SAMPLE_PATHS,
}
SAMPLE_NAMES = task_names.TaskNames(SAMPLE_PREFIX)

# The sample's bricks: each adds a line, its name and its arguments, to the file $SAMPLE_LOG names; an unknown verb does
# nothing. The check fails while the worktree holds a file `broken`; a worktree takes `local.txt` from the main checkout.
_LOG = 'echo "$(basename "$0") $*" >>"$SAMPLE_LOG"'
SAMPLE_BRICKS = {
    "scripts/project/verify.sh": f"""\
case "$1" in
    check | test | test-impacted | test-all) {_LOG} ;;
    *) exit 2 ;;
esac
[ "$1" != check ] || [ ! -e broken ] || {{ echo "broken: remove it, then bash scripts/project/verify.sh check"; exit 1; }}
""",
    "scripts/project/worktree.sh": f"""{_LOG}
cp "$1/local.txt" "$2/local.txt"
""",
    "scripts/project/after_merge.sh": f"""{_LOG}
echo "The sample is refreshed."
""",
    "scripts/project/release.sh": f"""{_LOG}
echo "$1" >VERSION
""",
}


def _rule(heading: str) -> str:
    """A section of the sample's rules, which points to the method's."""
    return (
        f'\n## {heading}\n\nThe method\'s rule: [SPHarness/docs/rules.md](../../SPHarness/docs/rules.md) "{heading}".\n'
    )


# The pages every project has (``targets.REQUIRED_PAGES``); the sample holds none of the optional ones.
SAMPLE_PAGES = {
    "docs/project/context.md": "# The sample\n\nWhat it is.\n",
    "docs/project/rules.md": "# The sample's rules\n"
    + "".join(map(_rule, ("Lanes", "The quality gate", "Doc maintenance"))),
    "docs/product/principles.md": (
        "# The sample's principles\n\nWhat every task respects.\n\n"
        "1. **The sample writes only in its own directory.** Everything it keeps is under the directory it is started in.\n"
    ),
}

# The entry files, which no sample holds unless it is given them.
SAMPLE_ENTRY_FILES = {
    "AGENTS.md": "# The sample\n\nWhat it is.\n\n@SPHarness/docs/method.md\n",
    "CLAUDE.md": "@AGENTS.md\n",
}

SAMPLE_IDENTITY = ("Sample Author", "author@example.invalid")
_CLEARED = ("GIT_DIR", "GIT_WORK_TREE", "GIT_INDEX_FILE", "GIT_COMMON_DIR")


@dataclass
class Sample:
    """A built sample: a bare ``origin`` and its clone ``main``, the main checkout, on the base."""

    root: Path
    origin: Path
    main: Path
    env: dict[str, str]
    settings: dict[str, Any] = field(default_factory=dict)

    @property
    def prefix(self) -> str:
        return str(self.settings.get("project_prefix", SAMPLE_PREFIX))

    @property
    def names(self) -> Any:
        """The names of the tracked prefix, built from the ``task_names`` imported now."""
        import task_names as current  # type: ignore[import-not-found]  # noqa: PLC0415 - the current import

        return current.TaskNames(self.prefix)

    @property
    def base(self) -> str:
        return str(self.settings.get("base_branch", SAMPLE_BASE))

    @property
    def product(self) -> Path:
        return self.main / SAMPLE_PRODUCT

    @property
    def worktrees(self) -> Path:
        """The settings' default worktrees directory: ``<main>-worktrees``."""
        return self.main.parent / f"{self.main.name}-worktrees"

    def git(self, *args: str, cwd: Path | None = None, check: bool = True) -> subprocess.CompletedProcess[str]:
        """``git <args>`` in ``cwd`` (``main`` when ``None``), with :attr:`env`."""
        return subprocess.run(
            ["git", *args], cwd=str(cwd or self.main), env=self.env, capture_output=True, text=True, check=check
        )


def write_files(root: Path, files: dict[str, str]) -> None:
    """``files`` (path relative to ``root`` → text) under ``root``."""
    for relative, text in files.items():
        path = root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")


def write_sample_pages(root: Path) -> None:
    """:data:`SAMPLE_PAGES` under ``root``: a render in a bare directory needs them."""
    write_files(root, SAMPLE_PAGES)


def make_sample(
    root: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    settings: dict[str, Any] | None = None,
    files: dict[str, str] | None = None,
    empty: bool = False,
) -> Sample:
    """Build the sample under ``root``: ``origin.git`` (bare, on the base) and its clone ``repo``.

    One commit, pushed; ``empty``, it holds nothing. Else: ``.sph/settings.json`` (:data:`SAMPLE_SETTINGS`
    updated with ``settings``), ``src/sample/__init__.py``, ``README.md``,
    :data:`SAMPLE_PAGES` and ``files`` (repository-relative path → text).
    """
    root.mkdir(parents=True, exist_ok=True)
    root = root.resolve()
    tracked = {**SAMPLE_SETTINGS, **(settings or {})}
    base = str(tracked.get("base_branch", SAMPLE_BASE))
    home = root / "home"
    home.mkdir(exist_ok=True)
    gitconfig = root / "gitconfig"
    gitconfig.write_text(
        f"[user]\n\tname = {SAMPLE_IDENTITY[0]}\n\temail = {SAMPLE_IDENTITY[1]}\n"
        f"[init]\n\tdefaultBranch = {SAMPLE_BASE}\n[advice]\n\tdetachedHead = false\n"
        # A submodule from a local origin, which git refuses by default.
        '[protocol "file"]\n\tallow = always\n',
        encoding="utf-8",
    )
    isolation = {
        "GIT_CONFIG_GLOBAL": str(gitconfig),
        "GIT_CONFIG_NOSYSTEM": "1",
        "GIT_TERMINAL_PROMPT": "0",
        "HOME": str(home),
        "XDG_CONFIG_HOME": str(home / ".config"),
    }
    for key, value in isolation.items():
        monkeypatch.setenv(key, value)
    for key in _CLEARED:
        monkeypatch.delenv(key, raising=False)
    env = dict(os.environ)

    origin = root / "origin.git"
    main = root / "repo"
    subprocess.run(["git", "init", "-q", "--bare", "-b", base, str(origin)], env=env, check=True)
    subprocess.run(["git", "clone", "-q", str(origin), str(main)], env=env, check=True, capture_output=True)
    sample = Sample(root=root, origin=origin, main=main, env=env, settings=tracked)
    # An empty clone's HEAD follows init.defaultBranch, not the origin's: name the base.
    sample.git("checkout", "-q", "-B", base)

    content = {
        ".sph/settings.json": json.dumps(tracked, indent=2) + "\n",
        f"{SAMPLE_PRODUCT}/__init__.py": '"""The sample product."""\n',
        "README.md": "The sample project.\n",
        **SAMPLE_PAGES,
        **(files or {}),
    }
    if not empty:
        write_files(main, content)
    sample.git("add", "-A")
    sample.git("commit", "-q", "--allow-empty", "-m", "sample")
    sample.git("push", "-q", "-u", "origin", base)
    return sample


@dataclass
class HarnessOrigin:
    """The harness's own repository: its bare ``origin``, and ``clone``, where its versions are made, apart from every
    checkout of the project. It is on the base of the sample, which is a name like another there."""

    origin: Path
    clone: Path

    def git(self, *args: str, cwd: Path | None = None) -> str:
        """``git <args>`` in ``cwd`` (:attr:`clone` when ``None``), in the isolated environment of the process."""
        result = subprocess.run(["git", *args], cwd=str(cwd or self.clone), capture_output=True, text=True, check=True)
        return result.stdout.strip()

    def version(self, files: dict[str, str], *, branch: str = SAMPLE_BASE) -> str:
        """Publish a new version, ``files`` written over the last one, on ``branch``; its commit."""
        if branch != SAMPLE_BASE:
            known = self.git("branch", "--list", branch)
            self.git("checkout", "-q", *([] if known else ["-b"]), branch)
        write_files(self.clone, files)
        self.git("add", "-A")
        self.git("commit", "-q", "-m", "a version")
        self.git("push", "-q", "origin", branch)
        commit = self.git("rev-parse", "HEAD")
        self.git("checkout", "-q", SAMPLE_BASE)
        return commit

    def commit_inside(self, tree: Path) -> str:
        """Make a commit in the submodule of ``tree``, which nobody publishes; the commit."""
        inside = tree / "SPHarness"
        write_files(inside, {"mine.py": "mine\n"})
        self.git("add", "mine.py", cwd=inside)
        self.git("commit", "-q", "-m", "mine", cwd=inside)
        return self.git("rev-parse", "HEAD", cwd=inside)

    def recorded_elsewhere(self, commit: str, *, branch: str = SAMPLE_BASE) -> None:
        """``branch`` of the project's origin, beside the harness's, records ``commit``: pushed from another checkout,
        which holds no file of the submodule."""
        other = self.clone.parent / "elsewhere"
        if not other.exists():
            self.git("clone", "-q", str(self.origin.parent / "origin.git"), str(other), cwd=other.parent)
        self.git("fetch", "-q", "origin", cwd=other)
        self.git("checkout", "-q", "-B", branch, f"origin/{branch}", cwd=other)
        self.git("update-index", "--cacheinfo", f"160000,{commit},SPHarness", cwd=other)
        self.git("commit", "-q", "-m", "move the harness", cwd=other)
        self.git("push", "-q", "origin", branch, cwd=other)

    def drop(self, branch: str) -> None:
        """Delete ``branch`` on the origin: its commits stay there, on no branch."""
        self.git("push", "-q", "origin", "--delete", branch)

    def forget(self, branch: str) -> None:
        """:meth:`drop` ``branch``, and its commits with it: the origin answers, and has them no more."""
        self.drop(branch)
        self.git("gc", "-q", "--prune=now", cwd=self.origin)

    def gone(self) -> None:
        """The origin cannot be reached any more; :meth:`back` undoes it."""
        self.origin.rename(self.origin.with_suffix(".away"))

    def back(self) -> None:
        self.origin.with_suffix(".away").rename(self.origin)


def publish_harness(root: Path, content: Path) -> HarnessOrigin:
    """The harness's own repository, under ``root``: one commit, pushed, that holds the directory ``content``, which is
    moved there."""
    harness = HarnessOrigin(origin=root / "harness.git", clone=root / "harness")
    harness.git("init", "-q", "--bare", str(harness.origin), cwd=root)
    content.rename(harness.clone)
    harness.git("init", "-q")
    harness.git("remote", "add", "origin", str(harness.origin))
    harness.git("add", "-A")
    harness.git("commit", "-q", "-m", "the harness")
    harness.git("push", "-q", "-u", "origin", SAMPLE_BASE)
    return harness


def make_submodule(root: Path, main: Path) -> HarnessOrigin:
    """Turn the directory ``SPHarness/`` of the checkout ``main`` into a submodule, whose origin is under ``root``: one
    commit, pushed. It is added as ``SPHarness/docs/install.md`` says."""
    harness = publish_harness(root, main / "SPHarness")
    harness.git("rm", "-r", "-q", "--cached", "SPHarness", cwd=main)
    harness.git("submodule", "--quiet", "add", str(harness.origin), "SPHarness", cwd=main)
    harness.git("config", "-f", ".gitmodules", "submodule.SPHarness.fetchRecurseSubmodules", "false", cwd=main)
    harness.git("add", ".gitmodules", cwd=main)
    harness.git("commit", "-q", "-m", "the harness is a submodule", cwd=main)
    harness.git("push", "-q", cwd=main)
    return harness

"""Shared fixtures for the top-level ``SPHarness/tests/`` subtree.

Mirrors :mod:`SPHarness.tests.launchers.conftest`: inserts ``SPHarness/scripts/`` onto
``sys.path`` so ``next_step``, ``launchers.claude`` (etc.) can
be imported as top-level modules — matching how ``next_step.py`` and
``setup_task.py`` import them at runtime.

The inner ``SPHarness/tests/launchers/conftest.py`` keeps its own copy of this
pattern; both fixtures are idempotent (the ``added`` flag guards
against double-insertion / double-removal), so a test under
``SPHarness/tests/launchers/`` gets the same effective sys.path whether one
or both fixtures fire.

Robustness (review fix #01 should-fix #16): module purge uses
``Path.is_relative_to`` rather than naive substring matching so an
unrelated module whose ``__file__`` happens to contain the
``SPHarness/scripts/`` substring is not accidentally evicted. The
``sys.path`` removal is also guarded so a sibling fixture that
already popped the entry can't raise ``ValueError`` here.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
from collections.abc import Iterator
from pathlib import Path

import pytest

from SPHarness.tests._paths import HARNESS_SCRIPTS
from SPHarness.tests._sample import SAMPLE_BASE, SAMPLE_NAMES, SAMPLE_PREFIX, SAMPLE_PRODUCT, Sample, make_sample


@pytest.fixture(autouse=True)
def _temp_dir_is_tmp_path(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """What a script writes to the temp dir (the launcher's helper script) lands in ``tmp_path``.

    ``TMPDIR`` covers the scripts run as subprocesses; clearing the cached
    ``tempfile.tempdir`` makes the in-process ``gettempdir()`` read it too.
    """
    monkeypatch.setenv("TMPDIR", str(tmp_path))
    monkeypatch.setattr(tempfile, "tempdir", None)


@pytest.fixture(autouse=True)
def _working_directory_is_temporary(
    request: pytest.FixtureRequest, tmp_path_factory: pytest.TempPathFactory, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An unmarked test runs in a fresh empty directory, outside any repository (QS-557).

    Code that finds its repository from the process's working directory reads
    no checkout: a test that needs one builds a sample and moves into it. The
    directory is not ``tmp_path``, so what a script writes to its working
    directory stays out of the test's own tree. Function scope: module code,
    collection, and fixtures of a wider scope keep the invocation's working
    directory. A test marked ``project_check`` keeps it too.
    """
    if request.node.get_closest_marker("project_check") is None:
        monkeypatch.chdir(tmp_path_factory.mktemp("cwd"))


@pytest.fixture(autouse=True)
def _add_harness_scripts_to_syspath() -> Iterator[None]:
    """Make the ``SPHarness/scripts`` modules importable as top-level."""
    added = False
    path_str = str(HARNESS_SCRIPTS)
    # ``HARNESS_SCRIPTS`` is already resolved (``SPHarness/tests/_paths.py``), so
    # the per-module path comparison is symmetric with the fixture's setup.
    scripts_resolved = HARNESS_SCRIPTS
    if path_str not in sys.path:
        sys.path.insert(0, path_str)
        added = True

    # Snapshot modules originating from SPHarness/scripts/ so we can purge them
    # after the test and avoid cross-test pollution from module-level
    # state. Same idempotency caveat documented in the launchers
    # conftest applies.
    before = set(sys.modules)
    try:
        yield
    finally:
        new = set(sys.modules) - before
        for name in new:
            mod = sys.modules.get(name)
            mod_file = getattr(mod, "__file__", None)
            if not mod_file:
                continue
            # Resolve the module path and use ``is_relative_to`` so a
            # naive substring match can't evict unrelated modules
            # whose path happens to contain the harness's scripts path
            # string (review fix #01 should-fix #16).
            try:
                mod_path = Path(mod_file).resolve()
            except OSError, RuntimeError:
                continue
            if mod_path.is_relative_to(scripts_resolved):
                sys.modules.pop(name, None)
        # Guard the removal in case a parallel fixture already popped
        # the entry — without the guard, ``list.remove`` raises
        # ``ValueError`` and aborts teardown.
        if added and path_str in sys.path:
            sys.path.remove(path_str)


@pytest.fixture(autouse=True)
def _task_names_without_reads(
    request: pytest.FixtureRequest, _add_harness_scripts_to_syspath: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    """QS-521, QS-556: the process's project is forgotten, and the in-process ``task_names.names`` answers the
    sample project's names (``SPHarness/tests/_sample.py``) with no git command and no file read — unless the test
    carries the marker ``real_task_names``.

    The many tests that replace ``subprocess.run`` with a fake that refuses an unexpected git command stay
    as they are. A script a test runs as a subprocess reads the settings of the repository it runs in, a
    sample (QS-557).
    """
    import task_names  # type: ignore[import-not-found]

    monkeypatch.setattr(task_names, "_project", None)
    if request.node.get_closest_marker("real_task_names") is None:
        monkeypatch.setattr(task_names, "names", lambda where=None, *, main=None: task_names.TaskNames(SAMPLE_PREFIX))


@pytest.fixture(autouse=True)
def _task_base_without_reads(
    request: pytest.FixtureRequest, _add_harness_scripts_to_syspath: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    """QS-540, QS-556: the in-process ``task_base.setting`` answers the sample project's base with no file read
    and no git command — unless the test carries the marker ``real_task_base``. A script run as a subprocess
    reads the settings of the repository it runs in, a sample (QS-557)."""
    if request.node.get_closest_marker("real_task_base") is None:
        import task_base  # type: ignore[import-not-found]

        monkeypatch.setattr(task_base, "setting", lambda main, names: SAMPLE_BASE)


@pytest.fixture(autouse=True)
def _no_harness_build(
    request: pytest.FixtureRequest, _add_harness_scripts_to_syspath: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    """QS-589 review F-009: the in-process ``harness_env.ensure`` builds nothing and answers ready — unless the test
    carries the marker ``real_harness_build``. ``setup_task.main`` calls it, and a copy of the harness (the default
    prefix proof) has no environment: no test installs packages."""
    if request.node.get_closest_marker("real_harness_build") is None:
        import harness_env  # type: ignore[import-not-found]

        monkeypatch.setattr(harness_env, "ensure", lambda tree=None: None)


@pytest.fixture
def sample_product(
    request: pytest.FixtureRequest, _add_harness_scripts_to_syspath: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The scripts that hard-code this installation's product see the sample's, ``src/sample/`` (QS-573).

    ``targets.py``'s product list and its shipped paths (the package
    directory gives way to the sample's product, the other entries stay in
    order), until the test ends; ``check_doc_drift.py`` tracks what it
    classifies as product (QS-580). Not autouse: a test of a script's logic
    over one of these values requests it. In a test marked
    ``default_prefix_values``, which runs the logic on the real value, it
    changes nothing.
    """
    if request.node.get_closest_marker("default_prefix_values") is not None:
        return
    import targets  # type: ignore[import-not-found]

    product = f"{SAMPLE_PRODUCT}/"
    # The package directory is the first entry of the product list, the one outside the docs and the tests: read,
    # not written.
    package_dir = targets._PRODUCT_PREFIXES[0]
    assert not package_dir.startswith(("docs/", "tests/")), "targets.py's product list lost the package directory"
    for name in ("_PRODUCT_PREFIXES", "_SHIPPED_PREFIXES"):
        entries = getattr(targets, name)
        assert package_dir in entries, f"targets.{name} lost the package directory"
        monkeypatch.setattr(targets, name, tuple(product if entry == package_dir else entry for entry in entries))


@pytest.fixture
def sample(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Sample:
    """The sample project, built under ``<tmp>/sample`` (``SPHarness/tests/_sample.py``)."""
    return make_sample(tmp_path / "sample", monkeypatch)


@pytest.fixture
def sample_worktree(sample: Sample) -> Path:
    """A worktree of the sample, ``<sample root>/wt``, on ``feature``: a branch that is not a task branch, so a
    script run there looks up no issue."""
    worktree = sample.root / "wt"
    sample.git("worktree", "add", "-q", "-b", "feature", str(worktree))
    return worktree


# --------------------------------------------------------------------------- #
# QS-498 AC-17 — no test reaches a real session or the real sessions directory
# --------------------------------------------------------------------------- #

FAKE_CLAUDE_MARK = "QS-498 fake claude"
SESSION_VARIABLES = (
    "CLAUDE_CODE_SESSION_ID",
    "CLAUDE_CODE_BRIDGE_SESSION_ID",
    "CLAUDE_PROJECT_DIR",
    "CLAUDE_JOB_DIR",
    "CLAUDE_PID",
)
_FAKE_CLAUDE = f'''#!{sys.executable}
"""{FAKE_CLAUDE_MARK}: logs its call, answers ``agents``, ``rm`` and ``--bg``, does nothing else."""
import json, os, sys

log = os.environ.get("SPH_FAKE_CLAUDE_LOG")
if log:
    with open(log, "a", encoding="utf-8") as fh:
        fh.write(json.dumps(sys.argv[1:]) + "\\n")
args = sys.argv[1:]
if args[:1] == ["agents"]:
    answer = os.environ.get("SPH_FAKE_CLAUDE_AGENTS")
    print(open(answer, encoding="utf-8").read() if answer else "[]")
elif args[:1] == ["--bg"] and os.environ.get("SPH_FAKE_CLAUDE_BG"):
    print("backgrounded · " + os.environ["SPH_FAKE_CLAUDE_BG"] + " · " + args[args.index("-n") + 1])
elif args[:1] == ["rm"] and args[1:2] and args[1] in os.environ.get("SPH_FAKE_CLAUDE_RM_FAIL", "").split(","):
    print("error: the removal failed", file=sys.stderr)
    sys.exit(1)
'''


@pytest.fixture(scope="session")
def _fake_claude_bin(tmp_path_factory: pytest.TempPathFactory) -> Path:
    bin_dir = tmp_path_factory.mktemp("fake-claude-bin")
    script = bin_dir / "claude"
    script.write_text(_FAKE_CLAUDE, encoding="utf-8")
    script.chmod(0o755)
    return bin_dir


@pytest.fixture(autouse=True)
def _no_real_sessions(
    _fake_claude_bin: Path, tmp_path_factory: pytest.TempPathFactory, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``claude`` is a fake first on ``PATH``, the sessions directory is temporary, the session variables are unset.

    All through the environment, so that a script a test starts inherits it.
    """
    monkeypatch.setenv("PATH", f"{_fake_claude_bin}{os.pathsep}{os.environ.get('PATH', '')}")
    monkeypatch.setenv("SPH_SESSIONS_DIR", str(tmp_path_factory.mktemp("sph-sessions-dir")))
    for name in SESSION_VARIABLES:
        monkeypatch.delenv(name, raising=False)
    for name in ("SPH_FAKE_CLAUDE_LOG", "SPH_FAKE_CLAUDE_AGENTS", "SPH_FAKE_CLAUDE_RM_FAIL", "SPH_FAKE_CLAUDE_BG"):
        monkeypatch.delenv(name, raising=False)


class FakeClaude:
    """What the fake ``claude`` on ``PATH`` answers, and the calls it received."""

    def __init__(self, directory: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        self._log = directory / "claude-calls.jsonl"
        self._agents = directory / "claude-agents.json"
        self._monkeypatch = monkeypatch
        monkeypatch.setenv("SPH_FAKE_CLAUDE_LOG", str(self._log))

    def agents(self, answer: object) -> None:
        """``claude agents`` prints ``answer``: JSON for anything but a string, printed as it is."""
        self._agents.write_text(answer if isinstance(answer, str) else json.dumps(answer), encoding="utf-8")
        self._monkeypatch.setenv("SPH_FAKE_CLAUDE_AGENTS", str(self._agents))

    def background(self, session: str) -> None:
        """``claude --bg`` answers that it started the session ``session``; without it, it prints nothing."""
        self._monkeypatch.setenv("SPH_FAKE_CLAUDE_BG", session)

    def fail_rm(self, *ids: str) -> None:
        self._monkeypatch.setenv("SPH_FAKE_CLAUDE_RM_FAIL", ",".join(ids))

    def calls(self) -> list[list[str]]:
        if not self._log.exists():
            return []
        return [json.loads(line) for line in self._log.read_text(encoding="utf-8").splitlines()]


@pytest.fixture
def fake_claude(tmp_path_factory: pytest.TempPathFactory, monkeypatch: pytest.MonkeyPatch) -> FakeClaude:
    return FakeClaude(tmp_path_factory.mktemp("fake-claude"), monkeypatch)


# ---------------------------------------------------------------------------
# QS-514 — the project settings and a real main checkout
# ---------------------------------------------------------------------------


def write_settings(main: Path, content: str | bytes | dict, name: str = "settings.json") -> Path:
    """Write ``<main>/.sph/<name>``: a dict as JSON, a str as UTF-8 text, bytes as they are."""
    path = main / ".sph" / name
    path.parent.mkdir(parents=True, exist_ok=True)
    if isinstance(content, dict):
        content = json.dumps(content)
    if isinstance(content, bytes):
        path.write_bytes(content)
    else:
        path.write_text(content, encoding="utf-8")
    return path


def write_notice(main: Path, issue: int = 42, **changes: object) -> dict:
    """Leave the notice of an archived session of the sample's task ``issue`` for the next sweep of ``main``."""
    from launchers import sessions  # type: ignore[import-not-found]

    notice: dict = {
        "at": "2026-12-08T21:02:03+00:00",
        "issue": issue,
        "id": "bbbb2222",
        "phase": "implement-task",
        "title": f"SMP_{issue} sph-implem a b",
        "short_name": "a b",
        "worktree": str(main.parent / f"{main.name}-worktrees" / SAMPLE_NAMES.branch(issue)),
    }
    notice.update(changes)
    assert sessions.append_notice(sessions.sessions_dir(main), notice)
    return notice


def write_step(directory: Path, relative: str, body: str = "#!/bin/sh\nexit 0\n", mode: int = 0o755) -> Path:
    """Write the sample step ``<directory>/<relative>`` (QS-579), its parents created, with ``body`` and ``mode``
    (executable by default); return its path."""
    path = directory / relative
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(body, encoding="utf-8")
    path.chmod(mode)
    return path


def write_brick(tree: Path, name: str, body: str) -> Path:
    """Write the project's brick ``<tree>/scripts/project/<name>`` (QS-616): ``body``, with no first line and no
    executable bit, since the harness runs it with ``bash``; return its path."""
    return write_step(tree, f"scripts/project/{name}", f"{body}\n", mode=0o644)


# ---------------------------------------------------------------------------
# QS-589 — the harness's environment, .sph/venv
# ---------------------------------------------------------------------------


def write_harness_python(tree: Path, body: str | None = None) -> Path:
    """Write ``<tree>/.sph/venv/bin/python``, executable: ``body``, by default a wrapper of this interpreter, which
    has the harness's packages; return its path."""
    python = tree / ".sph" / "venv" / "bin" / "python"
    python.parent.mkdir(parents=True, exist_ok=True)
    python.write_text(body if body is not None else f'#!/bin/sh\nexec "{sys.executable}" "$@"\n', encoding="utf-8")
    python.chmod(0o755)
    return python


def harness_missing(tree: Path) -> str:
    """The missing-environment message for ``tree``'s harness interpreter."""
    python = tree / ".sph" / "venv" / "bin" / "python"
    return f"the harness's environment is missing: {python} — run: python3 SPHarness/scripts/harness_env.py --setup"


@pytest.fixture
def git_main(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """A real git main checkout ``<tmp>/real/repo``, under an isolated git configuration.

    ``HOME`` and ``XDG_CONFIG_HOME`` point at a temporary directory, so the
    developer's global excludes and config are never read (finding F11 of
    QS-311); the system config is skipped and the ``GIT_*`` overrides are
    cleared.
    """
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("XDG_CONFIG_HOME", str(home / ".config"))
    monkeypatch.setenv("GIT_CONFIG_NOSYSTEM", "1")
    for key in ("GIT_CONFIG_GLOBAL", "GIT_DIR", "GIT_WORK_TREE", "GIT_INDEX_FILE", "GIT_COMMON_DIR"):
        monkeypatch.delenv(key, raising=False)
    repo = tmp_path / "real" / "repo"
    repo.mkdir(parents=True)
    subprocess.run(["git", "init", "-q", str(repo)], check=True)
    return repo


def git_commit_all(repo: Path, message: str = "init") -> None:
    """Commit everything in ``repo``, as a fixed author."""
    subprocess.run(["git", "-C", str(repo), "add", "-A"], check=True)
    subprocess.run(
        [
            "git",
            "-C",
            str(repo),
            "-c",
            "user.name=t",
            "-c",
            "user.email=t@t",
            "commit",
            "-q",
            "--allow-empty",
            "-m",
            message,
        ],
        check=True,
    )

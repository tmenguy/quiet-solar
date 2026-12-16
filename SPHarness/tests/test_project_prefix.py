"""QS-521: every script stops on project settings that cannot give the prefix, before its first side effect.

Each script runs as a subprocess in a throwaway repository: a main checkout
``repo`` and its task worktree ``repo-worktrees/ZZ_7``, with a fake ``gh``
first on ``PATH`` that logs its calls. The settings that cannot give the
prefix are in the main checkout: a tracked file that is not JSON, or the key
in the local file (AC-6). A directory that does not exist stops the scripts
that are given one (D14). The helps work with a broken file (AC-10).
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

import pytest

from SPHarness.tests._paths import HARNESS_SCRIPTS
from SPHarness.tests.conftest import git_commit_all, write_settings

_FAKE_GH = f"""#!{sys.executable}
import json, os, sys
with open(os.environ["SPH_FAKE_GH_LOG"], "a", encoding="utf-8") as fh:
    fh.write(json.dumps(sys.argv[1:]) + "\\n")
sys.exit(1)
"""


@dataclass
class Repo:
    main: Path
    work: Path
    gh_log: Path
    env: dict[str, str]

    def run(self, script: str, *args: str, cwd: Path | None = None) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            [sys.executable, str(HARNESS_SCRIPTS / script), *args],
            cwd=str(cwd or self.work),
            env=self.env,
            capture_output=True,
            text=True,
            check=False,
        )

    def git(self, *args: str) -> str:
        return subprocess.run(
            ["git", "-C", str(self.main), *args], env=self.env, capture_output=True, text=True, check=True
        ).stdout

    def state(self) -> list[str]:
        """The branches, the worktrees and the working trees of the repository, and the pin of the worktree."""
        pin = self.work / ".claude" / "settings.local.json"
        return [
            self.git("branch", "--list"),
            self.git("worktree", "list", "--porcelain"),
            self.git("status", "--porcelain", "--untracked-files=all", "--ignored"),
            subprocess.run(
                ["git", "-C", str(self.work), "status", "--porcelain", "--untracked-files=all", "--ignored"],
                env=self.env,
                capture_output=True,
                text=True,
                check=True,
            ).stdout,
            str(pin.exists()),
        ]

    def gh_calls(self) -> list[list[str]]:
        if not self.gh_log.exists():
            return []
        return [json.loads(line) for line in self.gh_log.read_text(encoding="utf-8").splitlines()]


def _source() -> str:
    """A source the drift checker tracks, a product path of ``targets.py`` outside the code docs: read from the
    script, not written (QS-573 D5, QS-580 D8)."""
    import targets  # type: ignore[import-not-found]

    prefix = next(entry for entry in targets._PRODUCT_PREFIXES if entry != targets.CODE_DOCS_ROOT)
    return f"{prefix}foo.py"


@pytest.fixture
def repo(git_main: Path, tmp_path: Path) -> Repo:
    """``git_main`` with a commit, a doc of ``docs/product/`` covering :func:`_source`, and its worktree ``ZZ_7``."""
    source = _source()
    (git_main / "docs" / "product" / "concepts").mkdir(parents=True)
    (git_main / "docs" / "product" / "concepts" / "foo.md").write_text(
        f"---\ncovers:\n  - {source}\nlast_verified: 2026-12-01\n---\n# Foo\n", encoding="utf-8"
    )
    (git_main / source).parent.mkdir(parents=True)
    (git_main / source).write_text("# source\n", encoding="utf-8")
    git_commit_all(git_main)
    work = git_main.parent / "repo-worktrees" / "ZZ_7"
    subprocess.run(["git", "-C", str(git_main), "worktree", "add", "-q", "-b", "ZZ_7", str(work)], check=True)
    bin_dir = tmp_path / "fake-gh-bin"
    bin_dir.mkdir()
    (bin_dir / "gh").write_text(_FAKE_GH, encoding="utf-8")
    (bin_dir / "gh").chmod(0o755)
    gh_log = tmp_path / "gh-calls.jsonl"
    env = {**os.environ, "PATH": f"{bin_dir}{os.pathsep}{os.environ['PATH']}", "SPH_FAKE_GH_LOG": str(gh_log)}
    return Repo(main=git_main, work=work, gh_log=gh_log, env=env)


BAD = [
    pytest.param("settings.json", "not json", id="tracked-not-json"),
    pytest.param("settings.local.json", {"project_prefix": "ZZ"}, id="local-key"),
]


def _scripts(repo: Repo) -> list[tuple[str, list[str], Path | None]]:
    """Each script of the contract, with arguments that would make it work, and the directory it runs in."""
    work = str(repo.work)
    return [
        ("create_issue.py", ["--title", "T"], None),
        ("fetch_issue.py", ["--issue", "7"], None),
        ("split_task.py", ["--issue", "7"], None),
        ("next_step.py", ["--next-cmd", "/create-plan", "--work-dir", work, "--issue", "7", "--title", "T"], None),
        ("context.py", [], None),
        ("create_pr.py", ["--title", "T", "--summary", "S", "--issue", "7"], None),
        ("review_ledger.py", ["start-round", "--issue", "7"], None),
        ("cleanup_worktree.py", ["--work-dir", work, "--issue", "7", "--force"], repo.main),
        ("sweep_sessions.py", [], None),
        ("what_next.py", [], None),
        ("render_agents.py", ["--work-dir", work], None),
        ("check_doc_drift.py", ["--repo-root", str(repo.main), "--branch", "ZZ_7", "--paths", _source()], None),
        ("finish_task.py", ["--work-dir", work, "--wait", "0"], None),
    ]


SCRIPT_NAMES = [
    "create_issue.py",
    "fetch_issue.py",
    "split_task.py",
    "next_step.py",
    "context.py",
    "create_pr.py",
    "review_ledger.py",
    "cleanup_worktree.py",
    "sweep_sessions.py",
    "what_next.py",
    "render_agents.py",
    "check_doc_drift.py",
    "finish_task.py",
]


@pytest.mark.parametrize(("name", "content"), BAD)
@pytest.mark.parametrize("script", SCRIPT_NAMES)
def test_every_script_stops_before_its_first_side_effect(repo: Repo, script: str, name: str, content: object) -> None:
    """AC-6, AC-8: exit 2, the stop naming the file, no ``gh`` call, nothing changed in the repository."""
    path = write_settings(repo.main, content, name)
    before = repo.state()
    args, cwd = next((args, cwd) for each, args, cwd in _scripts(repo) if each == script)
    result = repo.run(script, *args, cwd=cwd)
    assert result.returncode == 2, (result.stdout, result.stderr)
    out = json.loads(result.stdout)
    assert out["error"] == "bad project settings"
    assert str(path) in out["detail"]
    if script == "finish_task.py":
        assert out["status"] == "error"
        assert str(path) in out["message"]
        assert result.stderr == ""
    else:
        assert f"error: bad project settings: {out['detail']}" in result.stderr
    assert repo.gh_calls() == []
    assert repo.state() == before
    assert repo.work.is_dir()


def test_every_script_of_the_contract_is_run() -> None:
    callers = sorted(
        path.name
        for path in HARNESS_SCRIPTS.glob("*.py")
        if "require_names(" in path.read_text(encoding="utf-8") and path.name != "task_names.py"
    )
    # setup_task.py is checked in-process (SPHarness/tests/test_setup_task.py); finish_task.py reads the names itself.
    assert sorted((set(SCRIPT_NAMES) - {"finish_task.py"}) | {"setup_task.py"}) == callers
    assert "task_names.names(main=" in (HARNESS_SCRIPTS / "finish_task.py").read_text(encoding="utf-8")


@pytest.mark.parametrize(
    ("script", "args"),
    [
        ("next_step.py", ["--next-cmd", "/create-plan", "--work-dir", "{gone}", "--issue", "7", "--title", "T"]),
        ("render_agents.py", ["--work-dir", "{gone}"]),
        ("review_ledger.py", ["start-round", "--issue", "7", "--root", "{gone}"]),
    ],
)
def test_a_directory_that_does_not_exist_stops_the_script(
    repo: Repo, tmp_path: Path, script: str, args: list[str]
) -> None:
    """D14: ``directory not found``, whose detail names the directory."""
    gone = str(tmp_path / "gone")
    result = repo.run(script, *(arg.replace("{gone}", gone) for arg in args))
    assert result.returncode == 2, (result.stdout, result.stderr)
    out = json.loads(result.stdout)
    assert out["error"] == "directory not found"
    assert gone in out["detail"]
    assert result.stderr.startswith("error: directory not found: ") or "\nerror: directory not found: " in result.stderr


def test_an_empty_next_cmd_keeps_its_exit_1(repo: Repo) -> None:
    write_settings(repo.main, "not json")
    result = repo.run("next_step.py", "--next-cmd", " ", "--work-dir", str(repo.work), "--issue", "7", "--title", "T")
    assert result.returncode == 1
    assert json.loads(result.stdout)["error"] == "empty next-cmd"


@pytest.mark.parametrize("script", ["check_doc_drift.py", "setup_task.py"])
def test_the_help_works_with_a_broken_settings_file(repo: Repo, script: str) -> None:
    """AC-10."""
    write_settings(repo.main, "not json")
    result = repo.run(script, "--help")
    assert result.returncode == 0, result.stderr
    assert result.stdout.startswith("usage:")


def _gone_cwd(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    gone = tmp_path / "gone-cwd"
    gone.mkdir()
    monkeypatch.chdir(gone)
    gone.rmdir()


@pytest.mark.real_task_names
@pytest.mark.parametrize("script", ["render_agents", "sweep_sessions"])
def test_a_gone_current_directory_stops_the_script(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], script: str
) -> None:
    """Review F-005 (D14): the stop, not a traceback, when the script's directory is the current one and it is gone."""
    import importlib

    module = importlib.import_module(script)
    monkeypatch.setattr(sys, "argv", [f"{script}.py"])
    _gone_cwd(tmp_path, monkeypatch)
    with pytest.raises(SystemExit) as exc:
        module.main([]) if script == "render_agents" else module.main()
    assert exc.value.code == 2
    out = json.loads(capsys.readouterr().out)
    assert out["error"] == "directory not found"
    assert "current directory" in out["detail"]


@pytest.mark.real_task_names
def test_a_gone_current_directory_stops_the_finish(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    import finish_task  # type: ignore[import-not-found]

    _gone_cwd(tmp_path, monkeypatch)
    assert finish_task.main(["--wait", "0"]) == 2
    out = json.loads(capsys.readouterr().out)
    assert out["status"] == "error"
    assert out["error"] == "directory not found"
    assert "current directory" in out["detail"]


# --------------------------------------------------------------------------- #
# QS-540 AC-6 — a base the settings cannot give stops the scripts that read it
# --------------------------------------------------------------------------- #

BAD_BASE = [
    pytest.param("settings.json", {"project_prefix": "ZZ", "base_branch": "a..b"}, id="tracked-bad-value"),
    pytest.param("settings.json", {"project_prefix": "ZZ", "base_branch": "ZZ_3"}, id="tracked-task-branch"),
    pytest.param("settings.local.json", {"base_branch": "main"}, id="local-key"),
]
BASE_READERS = ["create_pr.py", "review_ledger.py", "render_agents.py", "finish_task.py"]


@pytest.mark.parametrize(("name", "content"), BAD_BASE)
@pytest.mark.parametrize("script", BASE_READERS)
def test_every_base_reader_stops_before_its_first_side_effect(
    repo: Repo, script: str, name: str, content: object
) -> None:
    """QS-540 AC-6: exit 2 ``bad project settings`` naming the file, no ``gh`` call, nothing changed."""
    if name == "settings.local.json":
        write_settings(repo.main, {"project_prefix": "ZZ"})
    path = write_settings(repo.main, content, name)
    before = repo.state()
    args, cwd = next((args, cwd) for each, args, cwd in _scripts(repo) if each == script)
    result = repo.run(script, *args, cwd=cwd)
    assert result.returncode == 2, (result.stdout, result.stderr)
    out = json.loads(result.stdout)
    assert out["error"] == "bad project settings"
    assert out["detail"].startswith(str(path))
    assert repo.gh_calls() == []
    assert repo.state() == before


def test_every_base_reader_of_the_contract_is_run() -> None:
    callers = sorted(
        path.name
        for path in HARNESS_SCRIPTS.glob("*.py")
        if "require_setting(" in path.read_text(encoding="utf-8") and path.name != "task_base.py"
    )
    # setup_task.py is checked in-process (SPHarness/tests/test_setup_task.py); finish_task.py reads the setting itself.
    assert sorted((set(BASE_READERS) - {"finish_task.py"}) | {"setup_task.py"}) == callers
    assert "task_base.setting(main_dir, names)" in (HARNESS_SCRIPTS / "finish_task.py").read_text(encoding="utf-8")


def test_the_render_of_next_step_warns_on_a_bad_base(repo: Repo) -> None:
    """QS-540 AC-6: the render called by ``next_step.py`` fails, with its existing warning."""
    path = write_settings(repo.main, {"project_prefix": "ZZ", "base_branch": "a..b"})
    result = repo.run(
        "next_step.py", "--next-cmd", "/create-plan", "--work-dir", str(repo.work), "--issue", "7", "--title", "T"
    )
    assert "warning: agent render failed" in result.stderr
    assert str(path) in result.stderr

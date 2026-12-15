"""``change_set``: the gate's base, the base ladder, the change set, the task's issue and its labels.

Moved with their code from the project's gate tests (QS-580 D13), run on
the sample's names and base.
"""

from __future__ import annotations

import json
import subprocess
import time
from pathlib import Path
from typing import Any
from unittest.mock import patch

import pytest

from SPHarness.tests._sample import SAMPLE_BASE, SAMPLE_NAMES, SAMPLE_SETTINGS
from SPHarness.tests.conftest import git_commit_all, write_settings

FACTORY_TASK = ["kind:feature", "target:factory"]
PRODUCT_TASK = ["kind:bug", "target:product"]
ISSUE = 332
BRANCH = SAMPLE_NAMES.branch(ISSUE)


def _cp(returncode: int = 0, stdout: str = "", stderr: str = "") -> subprocess.CompletedProcess[str]:
    return subprocess.CompletedProcess(args=[], returncode=returncode, stdout=stdout, stderr=stderr)


@pytest.fixture
def cs(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Any:
    """The module, its repository a directory that is no git repository, its label cache in ``tmp_path``."""
    import change_set  # type: ignore[import-not-found]

    root = tmp_path / "root"
    root.mkdir()
    monkeypatch.setattr(change_set, "REPO_ROOT", root)
    monkeypatch.setattr(change_set, "LABEL_CACHE_FILE", tmp_path / ".lane_check_cache")
    monkeypatch.delenv("GITHUB_BASE_REF", raising=False)
    return change_set


# --------------------------------------------------------------------------- #
# is_ci
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        ("true", True),
        ("1", True),
        ("TRUE", True),
        ("  true ", True),
        ("yes", True),
        ("on", True),
        ("y", True),
        ("t", True),
        ("T", True),
        ("false", False),
        ("0", False),
        ("n", False),
        ("", False),
    ],
)
def test_ci_env(cs: Any, value: str, expected: bool, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("GITHUB_ACTIONS", raising=False)
    monkeypatch.setenv("CI", value)
    assert cs.is_ci() is expected


def test_ci_unset_is_false(cs: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("CI", raising=False)
    monkeypatch.delenv("GITHUB_ACTIONS", raising=False)
    assert cs.is_ci() is False


def test_github_actions_provider_var_honored(cs: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("CI", raising=False)
    monkeypatch.setenv("GITHUB_ACTIONS", "true")
    assert cs.is_ci() is True


# --------------------------------------------------------------------------- #
# run
# --------------------------------------------------------------------------- #


def test_run_maps_a_timeout_and_a_missing_executable_to_exit_codes(cs: Any) -> None:
    slow = cs.run(["python3", "-c", "import time, sys; print('partial', flush=True); time.sleep(5)"], timeout=0.5)
    assert slow.returncode == 124
    assert "timed out after 0.5s" in slow.stderr
    missing = cs.run(["no-such-executable-anywhere"])
    assert missing.returncode == 127


def test_run_keeps_a_timeouts_partial_stderr(cs: Any) -> None:
    def expire(cmd: list[str], **kwargs: Any) -> Any:
        raise subprocess.TimeoutExpired(cmd, 1.0, output=b"out", stderr="err")

    with patch.object(cs.subprocess, "run", side_effect=expire):
        result = cs.run(["x"], timeout=1.0)
    assert (result.returncode, result.stdout, result.stderr) == (124, "out", "err\ntimed out after 1.0s")
    assert cs._decode(None) == ""


# --------------------------------------------------------------------------- #
# The change set, against real git
# --------------------------------------------------------------------------- #


def _git(repo: Path, *args: str) -> str:
    """``git <args>`` in ``repo``, as the fixed author of ``git_commit_all``."""
    identity = ["-c", "user.name=t", "-c", "user.email=t@t"]
    return subprocess.run(["git", *identity, *args], cwd=str(repo), check=True, capture_output=True, text=True).stdout


@pytest.fixture
def repo(cs: Any, git_main: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """A repository on branch ``feature``, forked from the sample's base, with one doc edit (``git_main``: no git
    configuration of the developer is read)."""
    repo = git_main
    _git(repo, "checkout", "-q", "-b", SAMPLE_BASE)
    (repo / "docs").mkdir()
    (repo / "docs" / "a.md").write_text("base\n")
    (repo / "mod.py").write_text("A = 1\n")
    git_commit_all(repo, "base")
    _git(repo, "checkout", "-qb", "feature")
    (repo / "docs" / "a.md").write_text("edited\n")
    monkeypatch.setattr(cs, "REPO_ROOT", repo)
    monkeypatch.setattr(cs, "gate_base", lambda: SAMPLE_BASE)
    return repo


def _has_py(changed: list[str] | None) -> bool:
    assert changed is not None
    return any(p.endswith(".py") for p in changed)


def test_doc_only_change_has_no_python(cs: Any, repo: Path) -> None:
    assert cs.paths(untracked=True) == ["docs/a.md"]


def test_an_untracked_py_is_listed(cs: Any, repo: Path) -> None:
    (repo / "brand_new.py").write_text("def f():\n    return 1\n")
    assert _has_py(cs.paths(untracked=True))


def test_a_staged_only_py_is_listed(cs: Any, repo: Path) -> None:
    (repo / "mod.py").write_text("A = 2\n")
    _git(repo, "add", "mod.py")
    assert _has_py(cs.paths(untracked=True))


def test_an_unstaged_only_py_is_listed(cs: Any, repo: Path) -> None:
    (repo / "mod.py").write_text("A = 2\n")
    assert _has_py(cs.paths(untracked=True))


def test_a_committed_only_py_is_listed(cs: Any, repo: Path) -> None:
    (repo / "mod.py").write_text("A = 2\n")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-qm", "code")
    assert _has_py(cs.paths(untracked=True))


def test_a_deleted_py_is_listed(cs: Any, repo: Path) -> None:
    _git(repo, "rm", "-q", "mod.py")
    assert _has_py(cs.paths(untracked=True))


def test_a_py_matching_the_bases_content_is_listed(cs: Any, repo: Path) -> None:
    """The merge-base case: the base lands the same content; a two-dot diff would list nothing, the range
    ``base...HEAD`` does."""
    (repo / "mod.py").write_text("A = 2\n")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-qm", "feature change")
    _git(repo, "checkout", "-q", SAMPLE_BASE)
    (repo / "mod.py").write_text("A = 2\n")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-qm", "same content on the base")
    _git(repo, "checkout", "-q", "feature")
    assert "mod.py" not in _git(repo, "diff", "--name-only", SAMPLE_BASE)
    assert "mod.py" in _git(repo, "diff", "--name-only", f"{SAMPLE_BASE}...HEAD")
    assert _has_py(cs.paths(untracked=True))


def test_a_branch_behind_the_base_keeps_its_own_change_set(cs: Any, repo: Path) -> None:
    """The base's own commits since the fork stay out."""
    _git(repo, "add", "-A")
    _git(repo, "commit", "-qm", "doc edit")
    _git(repo, "checkout", "-q", SAMPLE_BASE)
    (repo / "other.py").write_text("B = 1\n")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-qm", "the base advances")
    _git(repo, "checkout", "-q", "feature")
    assert "other.py" in _git(repo, "diff", "--name-only", SAMPLE_BASE)
    assert cs.paths(untracked=True) == ["docs/a.md"]


NON_ASCII_PY = "tests/test_données.py"


def test_a_non_ascii_tracked_py_is_listed_unquoted(cs: Any, repo: Path) -> None:
    """``core.quotePath`` would C-quote it: a quoted path does not end in ``.py``."""
    (repo / "tests").mkdir()
    (repo / NON_ASCII_PY).write_text("def f():\n    return 1\n")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-qm", "non-ascii py")
    changed = cs.paths(untracked=True)
    assert changed is not None
    assert NON_ASCII_PY in changed, changed
    assert not any(p.startswith('"') for p in changed)


def test_a_non_ascii_untracked_py_is_listed_unquoted(cs: Any, repo: Path) -> None:
    (repo / "tests").mkdir()
    (repo / NON_ASCII_PY).write_text("def f():\n    return 1\n")
    changed = cs.paths(untracked=True)
    assert changed is not None and NON_ASCII_PY in changed


def test_quote_path_is_on_in_this_repository(repo: Path) -> None:
    """The premise of the two tests above: plain git quotes the path."""
    (repo / "tests").mkdir()
    (repo / NON_ASCII_PY).write_text("x = 1\n")
    assert "\\303\\251" in _git(repo, "ls-files", "--others", "--exclude-standard")


def test_a_path_with_a_newline_is_listed(cs: Any, repo: Path) -> None:
    weird = "tests/we\nird.py"
    (repo / "tests").mkdir()
    (repo / weird).write_text("y = 1\n")
    changed = cs.paths(untracked=True)
    assert changed is not None and weird in changed


def test_a_py_restored_in_the_working_tree_is_listed(cs: Any, repo: Path) -> None:
    """Changed in a commit, restored in the working tree: the committed range still holds it."""
    (repo / "mod.py").write_text("A = 1\n\n\ndef added():\n    return 2\n")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-qm", "add a function")
    (repo / "mod.py").write_text("A = 1\n")
    assert "mod.py" not in _git(repo, "diff", "--name-only", SAMPLE_BASE)
    assert _has_py(cs.paths(untracked=True))


def test_a_staged_py_restored_in_the_working_tree_is_listed(cs: Any, repo: Path) -> None:
    """Only the index holds it, and the next commit lands it."""
    mb = _git(repo, "merge-base", SAMPLE_BASE, "HEAD").strip()
    (repo / "mod.py").write_text("A = 2\n")
    _git(repo, "add", "mod.py")
    _git(repo, "restore", "--source", mb, "--worktree", "mod.py")
    assert "mod.py" not in _git(repo, "diff", "--name-only", mb)
    assert "mod.py" not in _git(repo, "diff", "--name-only", mb, "HEAD")
    assert "mod.py" in _git(repo, "diff", "--cached", "--name-only", mb)
    changed = cs.paths(untracked=True)
    assert changed is not None and "mod.py" in changed


def test_untracked_files_are_listed_only_on_request(cs: Any, repo: Path) -> None:
    (repo / "scratch.py").write_text("X = 1\n")
    (repo / "mod.py").write_text("A = 2\n")
    assert cs.paths(untracked=False) == ["docs/a.md", "mod.py"]
    assert cs.paths(untracked=True) == ["docs/a.md", "mod.py", "scratch.py"]


def test_the_committed_range_is_unioned_not_substituted(cs: Any, repo: Path) -> None:
    (repo / "unstaged.py").write_text("Z = 1\n")
    _git(repo, "add", "unstaged.py")
    changed = cs.paths(untracked=True)
    assert changed is not None and "unstaged.py" in changed


def test_origin_base_is_preferred_over_the_local_base(cs: Any, repo: Path) -> None:
    head = _git(repo, "rev-parse", SAMPLE_BASE).strip()
    _git(repo, "update-ref", f"refs/remotes/origin/{SAMPLE_BASE}", head)
    with patch.object(cs, "run", wraps=cs.run) as spy:
        cs.paths(untracked=True)
    verified = [c.args[0][3] for c in spy.call_args_list if c.args[0][:3] == ["git", "rev-parse", "--verify"]]
    assert verified == [f"origin/{SAMPLE_BASE}"]


@pytest.mark.parametrize(
    "failing",
    [
        ("git", "rev-parse", "--verify"),
        ("git", "merge-base"),
        ("git", "diff", "--name-only", "-z"),
        ("git", "ls-files"),
    ],
    ids=["base", "merge-base", "diff", "ls-files"],
)
def test_any_git_failure_fails_closed(cs: Any, failing: tuple[str, ...], monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(cs, "gate_base", lambda: SAMPLE_BASE)
    prefix = list(failing)

    def fake(cmd: list[str], *_a: Any, **_k: Any) -> subprocess.CompletedProcess[str]:
        if cmd[: len(prefix)] == prefix:
            return _cp(128, stderr="fatal: git said no")
        if cmd[:2] == ["git", "merge-base"]:
            return _cp(0, stdout="deadbeef\n")
        return _cp(0, stdout="")

    with patch.object(cs, "run", side_effect=fake):
        assert cs.paths(untracked=True) is None


@pytest.mark.parametrize("rung", ["committed", "index"])
def test_each_diff_rung_fails_closed_on_its_own(cs: Any, rung: str, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(cs, "gate_base", lambda: SAMPLE_BASE)

    def fake(cmd: list[str], *_a: Any, **_k: Any) -> subprocess.CompletedProcess[str]:
        if cmd[:2] == ["git", "merge-base"]:
            return _cp(0, stdout="deadbeef\n")
        if cmd[:2] == ["git", "diff"] and (cmd[-1] == "HEAD" if rung == "committed" else "--cached" in cmd):
            return _cp(128, stderr="fatal")
        return _cp(0, stdout="")

    with patch.object(cs, "run", side_effect=fake):
        assert cs.paths(untracked=True) is None


def test_every_listing_is_nul_delimited_and_without_renames(cs: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(cs, "gate_base", lambda: SAMPLE_BASE)
    seen: list[list[str]] = []

    def fake(cmd: list[str], *_a: Any, **_k: Any) -> subprocess.CompletedProcess[str]:
        seen.append(cmd)
        if cmd[:2] == ["git", "merge-base"]:
            return _cp(0, stdout="deadbeef\n")
        return _cp(0, stdout="")

    with patch.object(cs, "run", side_effect=fake):
        cs.paths(untracked=True)
    listing = [c for c in seen if c[:2] in (["git", "diff"], ["git", "ls-files"])]
    assert len(listing) == 4 and all("-z" in cmd for cmd in listing)
    diffs = [c for c in seen if c[:2] == ["git", "diff"]]
    assert len(diffs) == 3
    for cmd in diffs:
        assert cmd[:5] == ["git", "diff", "--name-only", "-z", "--no-renames"], cmd


def test_a_staged_rename_lists_the_source_path(cs: Any, repo: Path) -> None:
    (repo / "moved").mkdir()
    _git(repo, "mv", "mod.py", "moved/mod.py")
    staged = _git(repo, "-c", "diff.renames=true", "diff", "--name-only", "--cached", SAMPLE_BASE)
    assert "mod.py" not in staged.splitlines()
    changed = cs.paths(untracked=True)
    assert changed is not None and {"mod.py", "moved/mod.py"} <= set(changed)


def test_a_committed_rename_lists_the_source_path(cs: Any, repo: Path) -> None:
    (repo / "moved").mkdir()
    _git(repo, "mv", "mod.py", "moved/mod.py")
    _git(repo, "commit", "-qm", "move")
    committed = _git(repo, "-c", "diff.renames=true", "diff", "--name-only", f"{SAMPLE_BASE}...HEAD")
    assert "mod.py" not in committed.splitlines()
    changed = cs.paths(untracked=True)
    assert changed is not None and "mod.py" in changed


def test_an_empty_merge_base_fails_closed(cs: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(cs, "gate_base", lambda: SAMPLE_BASE)
    with patch.object(cs, "run", return_value=_cp(0, stdout="")):
        assert cs.paths(untracked=True) is None


def test_the_change_set_is_scoped_to_the_base(cs: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(cs, "gate_base", lambda: "integration")
    seen: list[list[str]] = []

    def fake(cmd: list[str], *_a: Any, **_k: Any) -> subprocess.CompletedProcess[str]:
        seen.append(cmd)
        if cmd[:3] == ["git", "rev-parse", "--verify"]:
            return _cp(0 if cmd[3] == "origin/integration" else 1)
        if cmd[:2] == ["git", "merge-base"]:
            return _cp(0, stdout="abc123\n")
        return _cp(0, stdout="a.py\0")

    with patch.object(cs, "run", side_effect=fake):
        assert cs.paths(untracked=False) == ["a.py"]
    assert ["git", "merge-base", "origin/integration", "HEAD"] in seen


# --------------------------------------------------------------------------- #
# The base ladder
# --------------------------------------------------------------------------- #


def _ladder(
    rev_parse: dict[str, int],
    *,
    upstream: tuple[int, str] = (1, ""),
    merge_base: tuple[int, str] = (1, ""),
    reachable: dict[str, int] | None = None,
) -> Any:
    reachable = reachable or {}

    def fake(cmd: list[str], *_a: Any, **_k: Any) -> subprocess.CompletedProcess[str]:
        if cmd[:3] == ["git", "rev-parse", "--verify"]:
            return _cp(rev_parse.get(cmd[3], 1))
        if cmd[:2] == ["git", "rev-parse"]:
            return _cp(upstream[0], stdout=upstream[1])
        if cmd[:2] == ["git", "merge-base"]:
            if cmd[3] == "HEAD":
                return _cp(reachable.get(cmd[2], 0))
            return _cp(merge_base[0], stdout=merge_base[1])
        raise AssertionError(f"unexpected cmd {cmd!r}")

    return fake


@pytest.mark.parametrize(
    ("refs", "kwargs", "expected"),
    [
        ({"origin/integration": 0, "integration": 0}, {}, "origin/integration"),
        ({"origin/integration": 1, "integration": 0}, {}, "integration"),
        ({}, {"upstream": (0, "origin/feature"), "merge_base": (0, "deadbeefcafe")}, "deadbeefcafe"),
        ({}, {}, None),
        ({}, {"upstream": (0, "origin/feature"), "merge_base": (1, "")}, None),
        ({"origin/integration": 0, "integration": 0}, {"reachable": {"origin/integration": 1}}, "integration"),
        ({"origin/integration": 0, "integration": 0}, {"reachable": {"origin/integration": 1, "integration": 1}}, None),
    ],
    ids=["origin", "local", "upstream", "none", "no-merge-base", "unreachable-origin", "nothing-reachable"],
)
def test_the_ladder_walks_the_base(
    cs: Any, monkeypatch: pytest.MonkeyPatch, refs: dict[str, int], kwargs: dict[str, Any], expected: str | None
) -> None:
    monkeypatch.setattr(cs, "gate_base", lambda: "integration")
    with patch.object(cs, "run", side_effect=_ladder(refs, **kwargs)):
        assert cs.base_ladder() == expected


def test_an_unreachable_ref_warns_unless_silenced(
    cs: Any, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(cs, "gate_base", lambda: "integration")
    router = _ladder({"origin/integration": 0, "integration": 0}, reachable={"origin/integration": 1})
    with patch.object(cs, "run", side_effect=router):
        cs.base_ladder()
        assert "no merge-base with HEAD" in capsys.readouterr().err
        cs.base_ladder(warn=False)
        assert capsys.readouterr().err == ""


# --------------------------------------------------------------------------- #
# The gate's base
# --------------------------------------------------------------------------- #


@pytest.fixture
def setting(cs: Any, monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    """The project's setting is ``beta-test``; a case may make it raise."""
    import project_settings  # type: ignore[import-not-found]
    import task_base  # type: ignore[import-not-found]

    state: dict[str, Any] = {"value": "beta-test", "error": None}

    def read(main: Any, names: Any) -> str:
        if state["error"] is not None:
            raise project_settings.SettingsError(state["error"])
        return state["value"]

    monkeypatch.setattr(task_base, "setting", read)
    monkeypatch.setattr(project_settings, "base_branch", lambda main: read(main, None))
    return state


def _task(cs: Any, labels: list[str] | None) -> Any:
    return (
        patch.object(cs, "task_issue", return_value=(7, SAMPLE_NAMES.branch(7))),
        patch.object(cs, "issue_labels", return_value=labels),
    )


@pytest.mark.usefixtures("setting")
class TestGateBase:
    def test_the_pr_base_in_ci_wins(self, cs: Any, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("GITHUB_BASE_REF", "integration")
        with patch.object(cs, "task_issue", side_effect=AssertionError("no label read in CI")):
            assert cs.gate_base() == "integration"

    def test_the_base_verify_hands_down_wins_after_the_pr_base(self, cs: Any, monkeypatch: pytest.MonkeyPatch) -> None:
        """QS-580 review F-011: a child of ``verify.py --commit`` takes the base its parent resolved, reading no label."""
        assert cs.BASE_ENV == "HARNESS_GATE_BASE"  # SPHarness/tests/conftest.py clears it by this name
        monkeypatch.setenv(cs.BASE_ENV, "handed-down")
        with patch.object(cs, "task_issue", side_effect=AssertionError("no label read")):
            assert cs.resolve_gate_base() == "handed-down"
        monkeypatch.setenv("GITHUB_BASE_REF", "integration")
        assert cs.resolve_gate_base() == "integration"
        monkeypatch.delenv("GITHUB_BASE_REF")
        monkeypatch.setenv(cs.BASE_ENV, " ")
        assert cs.resolve_gate_base() == "beta-test"

    def test_an_empty_pr_base_is_ignored(self, cs: Any, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("GITHUB_BASE_REF", "")
        assert cs.gate_base() == "beta-test"

    def test_the_label_of_a_task_branch(self, cs: Any) -> None:
        resolve, fetch = _task(cs, ["kind:feature", "target:factory", "base:integration"])
        with resolve, fetch:
            assert cs.gate_base() == "integration"

    @pytest.mark.parametrize("labels", [["kind:feature", "target:factory"], []])
    def test_no_label_gives_the_setting(self, cs: Any, labels: list[str], capsys: pytest.CaptureFixture[str]) -> None:
        resolve, fetch = _task(cs, labels)
        with resolve, fetch:
            assert cs.gate_base() == "beta-test"
        assert "warning" not in capsys.readouterr().err

    def test_a_branch_that_is_no_task_gives_the_setting(self, cs: Any) -> None:
        with patch.object(cs, "issue_labels", side_effect=AssertionError("no label read")):
            assert cs.gate_base() == "beta-test"

    @pytest.mark.parametrize(
        ("labels", "why"),
        [(None, "could not be read"), (["base:a", "base:b"], "base:a"), (["base:a..b"], "base:a..b")],
    )
    def test_unusable_labels_give_the_setting_with_a_warning(
        self, cs: Any, labels: list[str] | None, why: str, capsys: pytest.CaptureFixture[str]
    ) -> None:
        resolve, fetch = _task(cs, labels)
        with resolve, fetch:
            assert cs.gate_base() == "beta-test"
        err = capsys.readouterr().err
        assert "warning" in err and why in err and "origin/beta-test" in err

    def test_names_that_cannot_be_read_give_the_setting_with_a_warning(
        self, cs: Any, capsys: pytest.CaptureFixture[str]
    ) -> None:
        import project_settings  # type: ignore[import-not-found]

        with patch.object(cs, "task_issue", side_effect=project_settings.SettingsError("bad")):
            assert cs.gate_base() == "beta-test"
        assert "warning" in capsys.readouterr().err

    def test_an_unreadable_setting_gives_the_default_with_a_warning(
        self, cs: Any, setting: dict[str, Any], capsys: pytest.CaptureFixture[str]
    ) -> None:
        import project_settings  # type: ignore[import-not-found]

        default = project_settings.DEFAULT_BASE_BRANCH
        setting["error"] = "/x/.sph/settings.json: not valid JSON"
        assert cs.gate_base() == default
        err = capsys.readouterr().err
        assert "warning" in err and "not valid JSON" in err and f"origin/{default}" in err

    def test_a_label_wins_over_an_unreadable_setting(self, cs: Any, setting: dict[str, Any]) -> None:
        setting["error"] = "broken"
        resolve, fetch = _task(cs, ["base:integration"])
        with resolve, fetch:
            assert cs.gate_base() == "integration"

    def test_the_base_is_resolved_once(self, cs: Any, monkeypatch: pytest.MonkeyPatch) -> None:
        calls: list[int] = []

        def resolve() -> str:
            calls.append(1)
            return "integration"

        monkeypatch.setattr(cs, "resolve_gate_base", resolve)
        assert (cs.gate_base(), cs.gate_base()) == ("integration", "integration")
        assert calls == [1]


# --------------------------------------------------------------------------- #
# The task's issue
# --------------------------------------------------------------------------- #


def _branch(cs: Any, branch: str) -> Any:
    def fake(cmd: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        assert cmd == ["git", "branch", "--show-current"]
        return subprocess.CompletedProcess(cmd, 0, stdout=f"{branch}\n", stderr="")

    return patch.object(cs, "run", side_effect=fake)


def test_a_task_branch_resolves(cs: Any) -> None:
    with _branch(cs, SAMPLE_NAMES.branch(45)):
        assert cs.task_issue(None) == (45, SAMPLE_NAMES.branch(45))


def test_a_branch_that_is_no_task_resolves_to_none(cs: Any) -> None:
    with _branch(cs, SAMPLE_BASE):
        assert cs.task_issue(None) is None


@pytest.mark.parametrize(("ci", "override", "expected"), [(True, 45, 45), (False, 45, None), (True, None, None)])
def test_a_detached_head_takes_the_override_in_ci_only(cs: Any, ci: bool, override: int | None, expected: int) -> None:
    branch = None if override is None else SAMPLE_NAMES.branch(override)
    with _branch(cs, ""), patch.object(cs, "is_ci", return_value=ci):
        found = cs.task_issue(branch)
    assert found == (None if expected is None else (expected, SAMPLE_NAMES.branch(expected)))


@pytest.mark.parametrize("suffix", ["332_2", "1_000", "", "x2"])
def test_a_suffix_that_is_not_plain_digits_names_no_issue(cs: Any, suffix: str) -> None:
    """``int()`` reads ``332_2`` as 3322: the issue is ASCII digits matched in full."""
    with _branch(cs, f"{SAMPLE_NAMES.prefix}_{suffix}"):
        assert cs.task_issue(None) is None
    with _branch(cs, ""), patch.object(cs, "is_ci", return_value=True):
        assert cs.task_issue(f"{SAMPLE_NAMES.prefix}_332_2") is None


def _ci_branch(cs: Any) -> Any:
    """A detached CI checkout: ``git branch --show-current`` is empty and the override names the branch."""
    return _branch(cs, ""), patch.object(cs, "is_ci", return_value=True)


@pytest.mark.real_task_names
def test_the_prefix_is_the_settings_one(cs: Any) -> None:
    subprocess.run(["git", "init", "-q", str(cs.REPO_ROOT)], check=True)
    write_settings(cs.REPO_ROOT, SAMPLE_SETTINGS)
    run, ci = _ci_branch(cs)
    with run, ci:
        assert cs.task_issue(SAMPLE_NAMES.branch(7)) == (7, SAMPLE_NAMES.branch(7))
    write_settings(cs.REPO_ROOT, json.dumps({"project_prefix": "ZZ"}))
    run, ci = _ci_branch(cs)
    with run, ci:
        assert cs.task_issue("ZZ_7") == (7, "ZZ_7")
        assert cs.task_issue(SAMPLE_NAMES.branch(7)) is None


# --------------------------------------------------------------------------- #
# The labels and their cache
# --------------------------------------------------------------------------- #


def _gh(cs: Any, labels: list[str], calls: list[list[str]]) -> Any:
    def fake(cmd: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        calls.append(list(cmd))
        payload = json.dumps({"labels": [{"name": n} for n in labels]})
        return subprocess.CompletedProcess(cmd, 0, stdout=payload, stderr="")

    return patch.object(cs, "run", side_effect=fake)


def test_a_complete_declaration_is_cached_and_reused(cs: Any) -> None:
    calls: list[list[str]] = []
    with patch.object(cs, "is_ci", return_value=False), _gh(cs, FACTORY_TASK, calls):
        assert cs._read_labels(ISSUE, BRANCH) == FACTORY_TASK
        assert cs._read_labels(ISSUE, BRANCH) == FACTORY_TASK
    assert len(calls) == 1
    assert cs.LABEL_CACHE_FILE.exists()


def test_an_incomplete_declaration_is_never_cached(cs: Any) -> None:
    calls: list[list[str]] = []
    with patch.object(cs, "is_ci", return_value=False), _gh(cs, ["bug"], calls):
        assert cs._read_labels(ISSUE, BRANCH) == ["bug"]
        assert cs._read_labels(ISSUE, BRANCH) == ["bug"]
    assert len(calls) == 2
    assert not cs.LABEL_CACHE_FILE.exists()


def test_the_cache_is_keyed_on_issue_and_branch(cs: Any) -> None:
    calls: list[list[str]] = []
    with patch.object(cs, "is_ci", return_value=False), _gh(cs, FACTORY_TASK, calls):
        cs._read_labels(ISSUE, BRANCH)
        cs._read_labels(45, SAMPLE_NAMES.branch(45))
    assert len(calls) == 2


@pytest.mark.parametrize(
    "entry",
    [
        {"time": -1.0},
        {"time": 3600.0},
        {"time": "now"},
        {"labels": "kind:feature"},
        {"labels": [1, 2]},
        {"issue": 45},
    ],
    ids=["expired", "future", "no-time", "no-list", "no-strings", "another-issue"],
)
def test_an_unusable_cache_entry_is_read_again(cs: Any, entry: dict[str, Any]) -> None:
    now = time.time()
    record = {"issue": ISSUE, "branch": BRANCH, "labels": FACTORY_TASK, "time": now}
    record.update(entry)
    if isinstance(record["time"], float):
        record["time"] = now - cs.LABEL_CACHE_TTL_S - 1 if record["time"] < 0 else now + record["time"]
    cs.LABEL_CACHE_FILE.write_text(json.dumps(record))
    calls: list[list[str]] = []
    with patch.object(cs, "is_ci", return_value=False), _gh(cs, FACTORY_TASK, calls):
        cs._read_labels(ISSUE, BRANCH)
    assert len(calls) == 1


@pytest.mark.parametrize("content", ["not json", "[1]"])
def test_an_unreadable_cache_is_read_again(cs: Any, content: str) -> None:
    cs.LABEL_CACHE_FILE.write_text(content)
    calls: list[list[str]] = []
    with patch.object(cs, "is_ci", return_value=False), _gh(cs, FACTORY_TASK, calls):
        cs._read_labels(ISSUE, BRANCH)
    assert len(calls) == 1


def test_ci_bypasses_the_cache(cs: Any) -> None:
    cs.LABEL_CACHE_FILE.write_text(
        json.dumps({"issue": ISSUE, "branch": BRANCH, "labels": PRODUCT_TASK, "time": time.time()})
    )
    calls: list[list[str]] = []
    with patch.object(cs, "is_ci", return_value=True), _gh(cs, FACTORY_TASK, calls):
        assert cs._read_labels(ISSUE, BRANCH) == FACTORY_TASK
    assert len(calls) == 1


def test_a_cache_that_cannot_be_written_is_no_failure(cs: Any, tmp_path: Path) -> None:
    calls: list[list[str]] = []
    with (
        patch.object(cs, "LABEL_CACHE_FILE", tmp_path / "missing" / "cache"),
        patch.object(cs, "is_ci", return_value=False),
        _gh(cs, FACTORY_TASK, calls),
    ):
        assert cs._read_labels(ISSUE, BRANCH) == FACTORY_TASK


@pytest.mark.parametrize(
    ("rc", "stdout", "expected"),
    [
        (1, "", None),
        (124, "", None),
        (0, json.dumps({"labels": None}), []),
        (0, json.dumps({"labels": [{"id": 1}]}), None),
        (0, "null", None),
        (0, "[]", None),
        (0, "42", None),
        (0, "not json", None),
    ],
    ids=["gh-failure", "timeout", "null-labels", "entry-without-name", "null", "list", "number", "not-json"],
)
def test_what_gh_answers(cs: Any, rc: int, stdout: str, expected: list[str] | None) -> None:
    """``"labels": null`` is no labels, which the declaration check fails; anything unreadable is ``None``."""
    with (
        patch.object(cs, "is_ci", return_value=False),
        patch.object(cs, "run", return_value=subprocess.CompletedProcess([], rc, stdout=stdout, stderr="")),
    ):
        assert cs._read_labels(ISSUE, BRANCH) == expected


def test_gh_that_cannot_run_reads_no_labels(cs: Any) -> None:
    with patch.object(cs, "is_ci", return_value=False), patch.object(cs, "run", side_effect=OSError("no gh")):
        assert cs._read_labels(ISSUE, BRANCH) is None


def test_the_gh_call_is_bounded(cs: Any) -> None:
    seen: list[float | None] = []

    def fake(cmd: list[str], timeout: float | None = None, **kwargs: Any) -> subprocess.CompletedProcess[str]:
        seen.append(timeout)
        return subprocess.CompletedProcess(cmd, 0, stdout=json.dumps({"labels": []}), stderr="")

    with patch.object(cs, "is_ci", return_value=False), patch.object(cs, "run", side_effect=fake):
        cs._read_labels(ISSUE, BRANCH)
    assert seen == [cs.GH_TIMEOUT_S] and cs.GH_TIMEOUT_S > 0


def test_the_labels_are_read_once_per_process(cs: Any) -> None:
    """The base and the lane check share one ``gh issue view``, even uncached."""
    answer = _cp(0, stdout=json.dumps({"labels": [{"name": "base:integration"}]}))
    with patch.object(cs, "run", return_value=answer) as run:
        first = cs.issue_labels(7, SAMPLE_NAMES.branch(7))
        second = cs.issue_labels(7, SAMPLE_NAMES.branch(7))
    assert first == second == ["base:integration"]
    assert run.call_count == 1

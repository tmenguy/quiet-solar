"""``change_set``: the gate's base, the base ladder, the change set, the task's issue and its labels.

Moved with their code from the project's gate tests (QS-580 D13), run on
the sample's names and base.
"""

from __future__ import annotations

import json
import os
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


def _changed(cs: Any) -> list[str] | None:
    """The paths of the pre-commit run's change set."""
    changes = cs.fetched_changes()
    return None if changes is None else changes.paths


def _has_py(changed: list[str] | None) -> bool:
    assert changed is not None
    return any(p.endswith(".py") for p in changed)


def test_doc_only_change_has_no_python(cs: Any, repo: Path) -> None:
    assert _changed(cs) == ["docs/a.md"]


def test_an_untracked_py_is_listed(cs: Any, repo: Path) -> None:
    (repo / "brand_new.py").write_text("def f():\n    return 1\n")
    assert _has_py(_changed(cs))


def test_a_staged_only_py_is_listed(cs: Any, repo: Path) -> None:
    (repo / "mod.py").write_text("A = 2\n")
    _git(repo, "add", "mod.py")
    assert _has_py(_changed(cs))


def test_an_unstaged_only_py_is_listed(cs: Any, repo: Path) -> None:
    (repo / "mod.py").write_text("A = 2\n")
    assert _has_py(_changed(cs))


def test_a_committed_only_py_is_listed(cs: Any, repo: Path) -> None:
    (repo / "mod.py").write_text("A = 2\n")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-qm", "code")
    assert _has_py(_changed(cs))


def test_a_deleted_py_is_listed(cs: Any, repo: Path) -> None:
    _git(repo, "rm", "-q", "mod.py")
    assert _has_py(_changed(cs))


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
    assert _has_py(_changed(cs))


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
    assert _changed(cs) == ["docs/a.md"]


NON_ASCII_PY = "tests/test_données.py"


def test_a_non_ascii_tracked_py_is_listed_unquoted(cs: Any, repo: Path) -> None:
    """``core.quotePath`` would C-quote it: a quoted path does not end in ``.py``."""
    (repo / "tests").mkdir()
    (repo / NON_ASCII_PY).write_text("def f():\n    return 1\n")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-qm", "non-ascii py")
    changed = _changed(cs)
    assert changed is not None
    assert NON_ASCII_PY in changed, changed
    assert not any(p.startswith('"') for p in changed)


def test_a_non_ascii_untracked_py_is_listed_unquoted(cs: Any, repo: Path) -> None:
    (repo / "tests").mkdir()
    (repo / NON_ASCII_PY).write_text("def f():\n    return 1\n")
    changed = _changed(cs)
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
    changed = _changed(cs)
    assert changed is not None and weird in changed


def test_a_py_restored_in_the_working_tree_is_listed(cs: Any, repo: Path) -> None:
    """Changed in a commit, restored in the working tree: the committed range still holds it."""
    (repo / "mod.py").write_text("A = 1\n\n\ndef added():\n    return 2\n")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-qm", "add a function")
    (repo / "mod.py").write_text("A = 1\n")
    assert "mod.py" not in _git(repo, "diff", "--name-only", SAMPLE_BASE)
    assert _has_py(_changed(cs))


def test_a_staged_py_restored_in_the_working_tree_is_listed(cs: Any, repo: Path) -> None:
    """Only the index holds it, and the next commit lands it."""
    mb = _git(repo, "merge-base", SAMPLE_BASE, "HEAD").strip()
    (repo / "mod.py").write_text("A = 2\n")
    _git(repo, "add", "mod.py")
    _git(repo, "restore", "--source", mb, "--worktree", "mod.py")
    assert "mod.py" not in _git(repo, "diff", "--name-only", mb)
    assert "mod.py" not in _git(repo, "diff", "--name-only", mb, "HEAD")
    assert "mod.py" in _git(repo, "diff", "--cached", "--name-only", mb)
    changed = _changed(cs)
    assert changed is not None and "mod.py" in changed


def test_untracked_files_are_the_pre_commit_runs_only(cs: Any, repo: Path) -> None:
    (repo / "scratch.py").write_text("X = 1\n")
    (repo / "mod.py").write_text("A = 2\n")
    assert cs.paths() == ["docs/a.md", "mod.py"]
    assert _changed(cs) == ["docs/a.md", "mod.py", "scratch.py"]


def test_the_committed_range_is_unioned_not_substituted(cs: Any, repo: Path) -> None:
    (repo / "unstaged.py").write_text("Z = 1\n")
    _git(repo, "add", "unstaged.py")
    changed = _changed(cs)
    assert changed is not None and "unstaged.py" in changed


def test_origin_base_is_preferred_over_the_local_base(cs: Any, repo: Path) -> None:
    head = _git(repo, "rev-parse", SAMPLE_BASE).strip()
    _git(repo, "update-ref", f"refs/remotes/origin/{SAMPLE_BASE}", head)
    with patch.object(cs, "run", wraps=cs.run) as spy:
        _changed(cs)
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
        assert _changed(cs) is None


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
        assert _changed(cs) is None


def test_every_listing_is_nul_delimited_and_without_renames(cs: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(cs, "gate_base", lambda: SAMPLE_BASE)
    seen: list[list[str]] = []

    def fake(cmd: list[str], *_a: Any, **_k: Any) -> subprocess.CompletedProcess[str]:
        seen.append(cmd)
        if cmd[:2] == ["git", "merge-base"]:
            return _cp(0, stdout="deadbeef\n")
        return _cp(0, stdout="")

    with patch.object(cs, "run", side_effect=fake):
        _changed(cs)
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
    changed = _changed(cs)
    assert changed is not None and {"mod.py", "moved/mod.py"} <= set(changed)


def test_a_committed_rename_lists_the_source_path(cs: Any, repo: Path) -> None:
    (repo / "moved").mkdir()
    _git(repo, "mv", "mod.py", "moved/mod.py")
    _git(repo, "commit", "-qm", "move")
    committed = _git(repo, "-c", "diff.renames=true", "diff", "--name-only", f"{SAMPLE_BASE}...HEAD")
    assert "mod.py" not in committed.splitlines()
    changed = _changed(cs)
    assert changed is not None and "mod.py" in changed


def test_an_empty_merge_base_fails_closed(cs: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(cs, "gate_base", lambda: SAMPLE_BASE)
    with patch.object(cs, "run", return_value=_cp(0, stdout="")):
        assert _changed(cs) is None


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
        assert cs.paths() == ["a.py"]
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

        main = patch.object(project_settings, "main_checkout_of", return_value=Path("/x"))
        with main, patch.object(cs, "task_issue", side_effect=project_settings.SettingsError("bad")):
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


@pytest.mark.real_task_names
@pytest.mark.real_task_base
def test_the_base_in_no_repository_is_the_default_one(cs: Any, capsys: pytest.CaptureFixture[str]) -> None:
    """QS-620 AC-5: there is no prefix to read there, and the gate's base goes on without names."""
    import project_settings  # type: ignore[import-not-found]

    assert cs.resolve_gate_base() == project_settings.DEFAULT_BASE_BRANCH
    err = capsys.readouterr().err
    assert f"{cs.REPO_ROOT}: in no git repository" in err
    assert f"diffing against origin/{project_settings.DEFAULT_BASE_BRANCH}" in err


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


# --------------------------------------------------------------------------- #
# The fetch of the base and its ten-minute memory (from the project's gate, QS-616 D6)
# --------------------------------------------------------------------------- #


@pytest.fixture
def on_trunk(cs: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    """The base is the sample's, read from no label and no setting."""
    monkeypatch.setattr(cs, "gate_base", lambda: SAMPLE_BASE)


@pytest.mark.usefixtures("on_trunk")
class TestFetchedBase:
    """`fetched_base` fetches, then walks origin/trunk → trunk → upstream merge-base; every git call goes through
    `run`, which the tests patch."""

    @staticmethod
    def _router(
        rev_parse: dict[str, int],
        *,
        upstream: tuple[int, str] = (1, ""),
        merge_base: tuple[int, str] = (1, ""),
        reachable: dict[str, int] | None = None,
        git_path: tuple[int, str] = (1, ""),
        remote_url: tuple[int, str] = (0, "github"),
    ):
        """Build a `run` side_effect keyed on the git subcommand.

        `reachable` (NH2) maps a candidate ref → returncode for the
        `git merge-base <ref> HEAD` reachability probe; default 0
        (reachable) so the pre-NH2 tests keep passing unchanged.

        `remote_url` answers `git remote get-url origin`; the default matches the
        `_marker` helper's FETCH_HEAD content so the TTL can arm.

        `git_path` (QS-290 S-7) answers `git rev-parse --git-path FETCH_HEAD`.
        The default `(1, "")` means "no marker resolvable" → fetch exactly as
        before the TTL existed. Without this EXPLICIT arm an unmatched
        `--git-path` fell into the `@{u}` arm and passed only by luck.
        """
        reachable = reachable or {}

        def _side_effect(cmd: list[str], *_a, **_k) -> subprocess.CompletedProcess[str]:
            if cmd[:2] == ["git", "fetch"]:
                return _cp(0)
            if cmd[:3] == ["git", "rev-parse", "--git-path"]:
                return _cp(git_path[0], stdout=git_path[1])
            if cmd[:2] == ["git", "remote"]:
                return _cp(remote_url[0], stdout=remote_url[1])
            if cmd[:3] == ["git", "rev-parse", "--verify"]:
                return _cp(rev_parse.get(cmd[3], 1))
            if cmd[:2] == ["git", "rev-parse"]:  # @{u} upstream lookup
                return _cp(upstream[0], stdout=upstream[1])
            if cmd[:2] == ["git", "merge-base"]:
                # NH2 reachability probe is `merge-base <ref> HEAD`; the
                # upstream-path call is `merge-base HEAD <tracked>`.
                if cmd[3] == "HEAD":
                    return _cp(reachable.get(cmd[2], 0))
                return _cp(merge_base[0], stdout=merge_base[1])
            raise AssertionError(f"unexpected cmd {cmd!r}")

        return _side_effect

    def test_origin_main_wins(self, cs: Any, capsys: pytest.CaptureFixture[str]) -> None:
        with patch.object(cs, "run", side_effect=self._router({"origin/trunk": 0, "trunk": 0})):
            assert cs.fetched_base() == "origin/trunk"
        # review-fix NH2 (#05): the chosen base is announced for debuggability.
        assert "diff base: origin/trunk" in capsys.readouterr().err

    @staticmethod
    def _fetch_calls(mock_run) -> list:  # type: ignore[no-untyped-def]
        """Select the `git fetch` invocations by PREDICATE, not by index.

        QS-290 (S-7) put the `rev-parse --git-path FETCH_HEAD` TTL probe ahead
        of the fetch, so index 0 is no longer the fetch.
        """
        return [c for c in mock_run.call_args_list if c.args[0][:2] == ["git", "fetch"]]

    def test_fetches_origin_main_before_resolving_refs(self, cs: Any) -> None:
        with patch.object(cs, "run", side_effect=self._router({"origin/trunk": 0})) as mock_run:
            cs.fetched_base()
        argvs = [c.args[0] for c in mock_run.call_args_list]
        fetch_idx = argvs.index(["git", "fetch", "origin", "trunk"])
        verify_idx = next(i for i, a in enumerate(argvs) if a[:3] == ["git", "rev-parse", "--verify"])
        assert fetch_idx < verify_idx, argvs

    def test_falls_back_to_local_main(self, cs: Any) -> None:
        with patch.object(cs, "run", side_effect=self._router({"origin/trunk": 1, "trunk": 0})):
            assert cs.fetched_base() == "trunk"

    def test_falls_back_to_upstream_merge_base(self, cs: Any, capsys: pytest.CaptureFixture[str]) -> None:
        router = self._router(
            {"origin/trunk": 1, "trunk": 1},
            upstream=(0, "origin/feature"),
            merge_base=(0, "deadbeefcafe"),
        )
        with patch.object(cs, "run", side_effect=router):
            assert cs.fetched_base() == "deadbeefcafe"
        assert "diff base: deadbeefcafe" in capsys.readouterr().err

    def test_none_when_no_upstream(self, cs: Any) -> None:
        router = self._router({"origin/trunk": 1, "trunk": 1}, upstream=(1, ""))
        with patch.object(cs, "run", side_effect=router):
            assert cs.fetched_base() is None

    def test_none_when_merge_base_fails(self, cs: Any) -> None:
        router = self._router(
            {"origin/trunk": 1, "trunk": 1},
            upstream=(0, "origin/feature"),
            merge_base=(1, ""),
        )
        with patch.object(cs, "run", side_effect=router):
            assert cs.fetched_base() is None

    def test_fetch_is_bounded_by_timeout(self, cs: Any) -> None:
        """review-fix S1: the hot-path fetch must pass a subprocess timeout."""
        with patch.object(cs, "run", side_effect=self._router({"origin/trunk": 0})) as mock_run:
            cs.fetched_base()
        fetch_calls = self._fetch_calls(mock_run)
        assert len(fetch_calls) == 1, [c.args[0] for c in mock_run.call_args_list]
        assert fetch_calls[0].kwargs.get("timeout") == cs.FETCH_TIMEOUT_S

    def test_fetch_failure_emits_warning(self, cs: Any, capsys: pytest.CaptureFixture[str]) -> None:
        """review-fix S1: a non-zero/timed-out fetch warns so a stale base is observable."""

        def _side_effect(cmd: list[str], *_a, **_k) -> subprocess.CompletedProcess[str]:
            if cmd[:2] == ["git", "fetch"]:
                return _cp(124, stderr="timed out after 15.0s")  # simulate a hung remote
            if cmd[:3] == ["git", "rev-parse", "--verify"] and cmd[3] == "origin/trunk":
                return _cp(0)
            if cmd[:2] == ["git", "merge-base"]:  # NH2 reachability probe — reachable
                return _cp(0)
            return _cp(1)

        with patch.object(cs, "run", side_effect=_side_effect):
            base = cs.fetched_base()
        assert base == "origin/trunk"  # stale local origin/trunk still resolves
        assert "git fetch origin trunk` failed/timed out" in capsys.readouterr().err

    def test_skips_origin_main_without_merge_base(self, cs: Any, capsys: pytest.CaptureFixture[str]) -> None:
        """review-fix NH2: a resolvable but unreachable ref (shallow clone) is skipped."""
        router = self._router(
            {"origin/trunk": 0, "trunk": 0},
            reachable={"origin/trunk": 1},  # origin/trunk has no common ancestor
        )
        with patch.object(cs, "run", side_effect=router):
            assert cs.fetched_base() == "trunk"  # falls through to reachable trunk
        assert "no merge-base with HEAD" in capsys.readouterr().err

    def test_none_when_no_ref_is_reachable(self, cs: Any) -> None:
        """review-fix NH2: both refs resolve but neither is reachable, and no upstream → None."""
        router = self._router(
            {"origin/trunk": 0, "trunk": 0},
            reachable={"origin/trunk": 1, "trunk": 1},
            upstream=(1, ""),
        )
        with patch.object(cs, "run", side_effect=router):
            assert cs.fetched_base() is None


@pytest.mark.usefixtures("on_trunk")
class TestFetchTtl:
    """QS-290 (S-7, AC9): the pre-commit run TTL-caches its `git fetch origin trunk`.

    Repeat `.py` runs inside a 10-minute window skip the ~0.5 s (15 s-capped)
    fetch. Staleness direction is safe by construction: an older base yields a
    SUPERSET of changed lines, so a TTL hit can turn a PASS into a FAIL, never
    a FAIL into a PASS.
    """

    def _router(self, marker: Path | None, **kw):  # type: ignore[no-untyped-def]
        return TestFetchedBase._router(
            kw.pop("rev_parse", {"origin/trunk": 0}),
            git_path=(0, str(marker)) if marker is not None else (1, ""),
            **kw,
        )

    # --- the TTL must be armed only by a fetch of ORIGIN's base ---

    def test_marker_recording_another_remotes_main_still_fetches(self, cs: Any, tmp_path: Path) -> None:
        """`branch 'trunk' of <url>` carries the URL, and matching only the prefix
        accepted ANY remote's base. Verified in a two-remote clone: after
        `git fetch upstream trunk` the marker reads `branch 'trunk' of …/upstream`
        while `origin/trunk` — the ref the base ladder actually resolves — was
        never fetched and may be arbitrarily stale. That is the standard fork
        workflow (`origin` = fork, `upstream` = canonical), and the skip line
        claims `origin/trunk`, so the marker must support that claim.
        """
        marker = self._marker(tmp_path, age_seconds=1, content="beef\t\tbranch 'trunk' of https://host/upstream\n")
        router = self._router(marker, remote_url=(0, "https://host/fork"))
        with patch.object(cs, "run", side_effect=router) as mock_run:
            assert cs.fetched_base() == "origin/trunk"
        assert len(TestFetchedBase._fetch_calls(mock_run)) == 1

    def test_marker_recording_origins_main_skips(
        self, cs: Any, tmp_path: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        marker = self._marker(tmp_path, age_seconds=30, content="beef\t\tbranch 'trunk' of https://host/fork\n")
        router = self._router(marker, remote_url=(0, "https://host/fork"))
        with patch.object(cs, "run", side_effect=router) as mock_run:
            assert cs.fetched_base() == "origin/trunk"
        assert TestFetchedBase._fetch_calls(mock_run) == []
        assert "fetch skipped" in capsys.readouterr().err

    def test_dot_git_suffix_does_not_break_the_match(
        self, cs: Any, tmp_path: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        """git STRIPS a trailing `.git` when writing FETCH_HEAD but
        `git remote get-url origin` keeps it — verified on a GitHub clone
        (`…/repo.git` vs `…/repo`) and in a local clone with an explicit
        `.git` path. A naive equality check would therefore never match
        and would silently disable the TTL everywhere — the same
        feature-deleting trap that ruled out keying on `refs/remotes/origin/trunk`.
        """
        marker = self._marker(tmp_path, age_seconds=30, content="beef\t\tbranch 'trunk' of https://host/repo\n")
        router = self._router(marker, remote_url=(0, "https://host/repo.git"))
        with patch.object(cs, "run", side_effect=router) as mock_run:
            cs.fetched_base()
        assert TestFetchedBase._fetch_calls(mock_run) == []
        assert "fetch skipped" in capsys.readouterr().err

    @pytest.mark.parametrize(
        ("url", "recorded"),
        [
            ("git@host:o/repo.git", "host:o/repo"),
            ("ssh://git@host/o/repo.git", "ssh://host/o/repo"),
            ("https://user:secret@host/o/repo.git", "https://host/o/repo"),
            ("/srv/a@b/repo.git", "/srv/a@b/repo"),
        ],
    )
    def test_the_user_of_the_url_does_not_break_the_match(
        self, cs: Any, tmp_path: Path, url: str, recorded: str
    ) -> None:
        """Git drops it too when it writes FETCH_HEAD (QS-616 review F-004), seen with a real fetch of the three
        forms."""
        marker = self._marker(tmp_path, age_seconds=30, content=f"beef\t\tbranch 'trunk' of {recorded}\n")
        with patch.object(cs, "run", side_effect=self._router(marker, remote_url=(0, f"{url}\n"))) as mock_run:
            cs.fetched_base()
        assert TestFetchedBase._fetch_calls(mock_run) == []

    def test_unresolvable_origin_url_still_fetches(self, cs: Any, tmp_path: Path) -> None:
        """No `origin` remote at all (or any probe failure) → unknown → fetch."""
        marker = self._marker(tmp_path, age_seconds=30)
        router = self._router(marker, remote_url=(128, ""))
        with patch.object(cs, "run", side_effect=router) as mock_run:
            assert cs.fetched_base() == "origin/trunk"
        assert len(TestFetchedBase._fetch_calls(mock_run)) == 1

    def test_empty_origin_url_still_fetches(self, cs: Any, tmp_path: Path) -> None:
        marker = self._marker(tmp_path, age_seconds=30)
        router = self._router(marker, remote_url=(0, "  \n"))
        with patch.object(cs, "run", side_effect=router) as mock_run:
            assert cs.fetched_base() == "origin/trunk"
        assert len(TestFetchedBase._fetch_calls(mock_run)) == 1

    @staticmethod
    def _marker(
        tmp_path: Path,
        age_seconds: float,
        content: str = "deadbeef\t\tbranch 'trunk' of github\n",
    ) -> Path:
        marker = tmp_path / "FETCH_HEAD"
        marker.write_text(content)
        stamp = time.time() - age_seconds
        os.utime(marker, (stamp, stamp))
        return marker

    def test_marker_path_comes_from_git_rev_parse_git_path(self, cs: Any, tmp_path: Path) -> None:
        """AC9: the marker is resolved via git, never hardcoded — in a LINKED
        worktree `.git` is a FILE, so a literal `.git/FETCH_HEAD` would be a
        path under a non-directory and the TTL would silently never hit."""
        marker = self._marker(tmp_path, age_seconds=60)
        with patch.object(cs, "run", side_effect=self._router(marker)) as mock_run:
            cs.fetched_base()
        probes = [c.args[0] for c in mock_run.call_args_list if c.args[0][:2] == ["git", "rev-parse"]]
        assert ["git", "rev-parse", "--git-path", "FETCH_HEAD"] in probes, probes

    def test_inside_ttl_skips_fetch_and_emits_skip_line(
        self, cs: Any, tmp_path: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        marker = self._marker(tmp_path, age_seconds=180)
        with patch.object(cs, "run", side_effect=self._router(marker)) as mock_run:
            assert cs.fetched_base() == "origin/trunk"
        assert TestFetchedBase._fetch_calls(mock_run) == []
        err = capsys.readouterr().err
        assert "fetch skipped (origin/trunk fetched 3m ago)" in err, err

    def test_skip_line_renders_seconds_under_a_minute(
        self, cs: Any, tmp_path: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        marker = self._marker(tmp_path, age_seconds=12)
        with patch.object(cs, "run", side_effect=self._router(marker)):
            cs.fetched_base()
        assert "fetch skipped (origin/trunk fetched 12s ago)" in capsys.readouterr().err

    def test_outside_ttl_fetches(self, cs: Any, tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
        marker = self._marker(tmp_path, age_seconds=cs.FETCH_TTL_S + 5)
        with patch.object(cs, "run", side_effect=self._router(marker)) as mock_run:
            assert cs.fetched_base() == "origin/trunk"
        assert len(TestFetchedBase._fetch_calls(mock_run)) == 1
        assert "fetch skipped" not in capsys.readouterr().err

    def test_missing_marker_fetches(self, cs: Any, tmp_path: Path) -> None:
        absent = tmp_path / "FETCH_HEAD"  # never created
        with patch.object(cs, "run", side_effect=self._router(absent)) as mock_run:
            assert cs.fetched_base() == "origin/trunk"
        assert len(TestFetchedBase._fetch_calls(mock_run)) == 1

    def test_rev_parse_failure_fetches(self, cs: Any) -> None:
        """A failing `--git-path` probe → fetch exactly as before the TTL."""
        with patch.object(cs, "run", side_effect=self._router(None)) as mock_run:
            assert cs.fetched_base() == "origin/trunk"
        assert len(TestFetchedBase._fetch_calls(mock_run)) == 1

    def test_empty_git_path_stdout_fetches(self, cs: Any) -> None:
        """A zero-rc probe with empty stdout is unusable — fetch."""
        router = TestFetchedBase._router({"origin/trunk": 0}, git_path=(0, "  \n"))
        with patch.object(cs, "run", side_effect=router) as mock_run:
            assert cs.fetched_base() == "origin/trunk"
        assert len(TestFetchedBase._fetch_calls(mock_run)) == 1

    def test_fetch_failure_warning_survives_the_ttl_path(self, cs: Any, capsys: pytest.CaptureFixture[str]) -> None:
        """AC9: on the fetch-taken path the S1 stale-base warning is unchanged."""

        def _side_effect(cmd: list[str], *_a, **_k) -> subprocess.CompletedProcess[str]:
            if cmd[:3] == ["git", "rev-parse", "--git-path"]:
                return _cp(1)
            if cmd[:2] == ["git", "fetch"]:
                return _cp(124, stderr="timed out after 15.0s")
            if cmd[:3] == ["git", "rev-parse", "--verify"] and cmd[3] == "origin/trunk":
                return _cp(0)
            if cmd[:2] == ["git", "merge-base"]:
                return _cp(0)
            return _cp(1)

        with patch.object(cs, "run", side_effect=_side_effect):
            assert cs.fetched_base() == "origin/trunk"
        assert "git fetch origin trunk` failed/timed out" in capsys.readouterr().err

    def test_unresolvable_base_after_a_skip_retries_with_the_fetch(
        self, cs: Any, tmp_path: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        """AC9: if the base fails to resolve after a TTL-skipped fetch, retry
        ONCE with the fetch — the skip must never be the reason we give up."""
        marker = self._marker(tmp_path, age_seconds=60)
        state = {"fetched": False}

        def _side_effect(cmd: list[str], *_a, **_k) -> subprocess.CompletedProcess[str]:
            if cmd[:3] == ["git", "rev-parse", "--git-path"]:
                return _cp(0, stdout=str(marker))
            if cmd[:2] == ["git", "remote"]:
                return _cp(0, stdout="github")
            if cmd[:2] == ["git", "fetch"]:
                state["fetched"] = True
                return _cp(0)
            if cmd[:3] == ["git", "rev-parse", "--verify"]:
                # origin/trunk only becomes resolvable once the fetch has run.
                return _cp(0 if state["fetched"] and cmd[3] == "origin/trunk" else 1)
            if cmd[:2] == ["git", "rev-parse"]:
                return _cp(1)
            if cmd[:2] == ["git", "merge-base"]:
                return _cp(0)
            raise AssertionError(f"unexpected cmd {cmd!r}")

        with patch.object(cs, "run", side_effect=_side_effect) as mock_run:
            assert cs.fetched_base() == "origin/trunk"
        assert len(TestFetchedBase._fetch_calls(mock_run)) == 1, "exactly one retry fetch"
        err = capsys.readouterr().err
        assert "fetch skipped" in err, err

    def test_no_infinite_retry_when_the_fetch_cannot_help(self, cs: Any, tmp_path: Path) -> None:
        """The retry is bounded: an unresolvable base still returns None after
        exactly one extra fetch."""
        marker = self._marker(tmp_path, age_seconds=60)
        router = self._router(marker, rev_parse={"origin/trunk": 1, "trunk": 1}, upstream=(1, ""))
        with patch.object(cs, "run", side_effect=router) as mock_run:
            assert cs.fetched_base() is None
        assert len(TestFetchedBase._fetch_calls(mock_run)) == 1

    # --- A FAILED fetch must not read as freshness ---

    def test_zero_byte_marker_still_fetches(self, cs: Any, tmp_path: Path) -> None:
        """A failed fetch (offline / dropped VPN / hung remote) still bumps
        `FETCH_HEAD`'s mtime but TRUNCATES it to 0 bytes — verified against real
        git: rc=128, mtime advanced, size 0. Treating that as freshness
        suppressed the QS-276 S1 stale-base warning for the whole 10-minute
        window and never retried, even seconds after connectivity returned. The
        TTL would have turned an existing safety net OFF.
        """
        marker = self._marker(tmp_path, age_seconds=5, content="")
        with patch.object(cs, "run", side_effect=self._router(marker)) as mock_run:
            assert cs.fetched_base() == "origin/trunk"
        assert len(TestFetchedBase._fetch_calls(mock_run)) == 1

    def test_failed_fetch_warning_is_not_suppressed_on_the_next_run(
        self, cs: Any, tmp_path: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        """The consequence that actually bites: the S1 warning must keep firing
        run after run while the remote is unreachable."""
        marker = self._marker(tmp_path, age_seconds=5, content="")

        def _side_effect(cmd: list[str], *_a, **_k) -> subprocess.CompletedProcess[str]:
            if cmd[:3] == ["git", "rev-parse", "--git-path"]:
                return _cp(0, stdout=str(marker))
            if cmd[:2] == ["git", "remote"]:
                return _cp(0, stdout="github")
            if cmd[:2] == ["git", "fetch"]:
                return _cp(128, stderr="Could not read from remote repository.")
            if cmd[:3] == ["git", "rev-parse", "--verify"] and cmd[3] == "origin/trunk":
                return _cp(0)
            if cmd[:2] == ["git", "merge-base"]:
                return _cp(0)
            return _cp(1)

        with patch.object(cs, "run", side_effect=_side_effect):
            cs.fetched_base()
        assert "git fetch origin trunk` failed/timed out" in capsys.readouterr().err

    # --- The marker must record a fetch of the base ---

    def test_marker_recording_another_branch_still_fetches(self, cs: Any, tmp_path: Path) -> None:
        """`FETCH_HEAD` records the last fetch of *anything*. `gh pr checkout
        <n>`, `git fetch origin <other-branch>`, a tag fetch from an editor
        plugin — each rewrites the marker without advancing `origin/trunk`. So a
        fresh mtime alone cannot support the claim that origin/trunk is fresh.
        Verified against real git: `git fetch origin other` writes
        `branch 'other' of …`.
        """
        marker = self._marker(tmp_path, age_seconds=1, content="cafe1234\t\tbranch 'other' of /tmp/up\n")
        with patch.object(cs, "run", side_effect=self._router(marker)) as mock_run:
            assert cs.fetched_base() == "origin/trunk"
        assert len(TestFetchedBase._fetch_calls(mock_run)) == 1

    def test_marker_recording_main_among_several_refs_skips(
        self, cs: Any, tmp_path: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        """A bare `git fetch origin` brings trunk down too and marks the other
        refs `not-for-merge`; that IS a legitimate skip. Verified format:
        `<sha>\\tnot-for-merge\\tbranch 'other' of …`."""
        marker = self._marker(
            tmp_path,
            age_seconds=30,
            content=("aaaa1111\t\tbranch 'trunk' of github\nbbbb2222\tnot-for-merge\tbranch 'other' of github\n"),
        )
        with patch.object(cs, "run", side_effect=self._router(marker)) as mock_run:
            assert cs.fetched_base() == "origin/trunk"
        assert TestFetchedBase._fetch_calls(mock_run) == []
        assert "fetch skipped" in capsys.readouterr().err

    def test_main_only_as_not_for_merge_still_counts(self, cs: Any, tmp_path: Path) -> None:
        """trunk can appear flagged `not-for-merge` (e.g. fetched while on another
        branch). The ref still came down, so the skip is legitimate."""
        marker = self._marker(tmp_path, age_seconds=30, content="aaaa1111\tnot-for-merge\tbranch 'trunk' of github\n")
        with patch.object(cs, "run", side_effect=self._router(marker)) as mock_run:
            cs.fetched_base()
        assert TestFetchedBase._fetch_calls(mock_run) == []

    def test_unreadable_marker_still_fetches(self, cs: Any, tmp_path: Path) -> None:
        """A directory where the marker should be (or any read error) is unknown."""
        weird = tmp_path / "FETCH_HEAD"
        weird.mkdir()
        with patch.object(cs, "run", side_effect=self._router(weird)) as mock_run:
            assert cs.fetched_base() == "origin/trunk"
        assert len(TestFetchedBase._fetch_calls(mock_run)) == 1

    # --- A future mtime is unknown, not fresh ---

    def test_future_mtime_still_fetches(self, cs: Any, tmp_path: Path) -> None:
        """`max(0.0, now - mtime)` turned an impossible timestamp into age 0.0,
        so the fetch was skipped for the ENTIRE duration of the skew, not for 10
        minutes. Reproduces on an NTP step, VM suspend/resume, dual boot, or a
        network share whose server clock runs ahead. `None` — the module's
        established "unknown, do not skip" convention — is the right answer."""
        marker = self._marker(tmp_path, age_seconds=-3600)  # one hour in the FUTURE
        with patch.object(cs, "run", side_effect=self._router(marker)) as mock_run:
            assert cs.fetched_base() == "origin/trunk"
        assert len(TestFetchedBase._fetch_calls(mock_run)) == 1

    # --- No duplicate NH2 warning on the retry ---

    def test_shallow_clone_warning_is_not_duplicated_by_the_retry(
        self, cs: Any, tmp_path: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        """Skip → ladder warns and returns None → fetch → ladder walks again.

        The NH2 "no merge-base with HEAD (shallow clone?)" line must be emitted
        ONCE PER CANDIDATE REF (two here: `origin/trunk` and `trunk`) — i.e. only
        on the first walk. Before the fix the retry walked the ladder again and
        printed all of them a second time, for four lines total.
        """
        marker = self._marker(tmp_path, age_seconds=60)
        router = self._router(
            marker,
            rev_parse={"origin/trunk": 0, "trunk": 0},
            reachable={"origin/trunk": 1, "trunk": 1},
            upstream=(1, ""),
        )
        with patch.object(cs, "run", side_effect=router):
            assert cs.fetched_base() is None
        err = capsys.readouterr().err
        assert err.count("no merge-base with HEAD") == 2, (
            f"expected one warning per candidate ref on the FIRST walk only; got:\n{err}"
        )


# --------------------------------------------------------------------------- #
# The base and the paths together (QS-616 AC-3), against real git
# --------------------------------------------------------------------------- #


def test_the_changes_are_the_merge_base_and_every_path(cs: Any, repo: Path) -> None:
    """The base's later commits stay out; committed, staged, unstaged, untracked and deleted files, both sides of a
    move."""
    fork = _git(repo, "rev-parse", "HEAD").strip()
    _git(repo, "stash", "-q")
    _git(repo, "checkout", "-q", SAMPLE_BASE)
    (repo / "theirs.md").write_text("x\n")
    (repo / "gone.md").write_text("g\n")
    git_commit_all(repo, "the base moves on")
    _git(repo, "checkout", "-q", "feature")
    _git(repo, "stash", "pop", "-q")
    _git(repo, "mv", "mod.py", "moved.py")
    (repo / "committed.md").write_text("c\n")
    _git(repo, "add", "committed.md")
    _git(repo, "commit", "-qm", "one")
    (repo / "staged.md").write_text("s\n")
    _git(repo, "add", "staged.md")
    (repo / "committed.md").unlink()
    (repo / "new.md").write_text("n\n")
    changes = cs.fetched_changes()
    assert changes is not None
    assert changes.base == fork
    assert changes.paths == ["committed.md", "docs/a.md", "mod.py", "moved.py", "new.md", "staged.md"]


def test_no_base_gives_no_changes(cs: Any, repo: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(cs, "gate_base", lambda: "nowhere")
    assert cs.fetched_changes() is None


def test_a_git_failure_gives_no_changes(cs: Any, repo: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    real = cs.run

    def fake(cmd: list[str], *args: Any, **kwargs: Any) -> subprocess.CompletedProcess[str]:
        return _cp(1) if cmd[:2] == ["git", "ls-files"] else real(cmd, *args, **kwargs)

    monkeypatch.setattr(cs, "run", fake)
    assert cs.fetched_changes() is None

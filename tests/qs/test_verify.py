"""``verify.py``: the harness's one entry point to the project's verification (QS-580 AC-1, AC-2).

The project's commands are the setting ``verify`` of the tracked
``.qs/settings.json`` of the tree ``verify.py`` checks. Here that tree is a
directory of the test whose commands are a recorder: each records its argv,
its working directory and its interpreter, and exits with the code its
first argument names.
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from typing import Any
from unittest.mock import patch

import pytest

from tests.qs._paths import HARNESS_SCRIPTS
from tests.qs._sample import SAMPLE_NAMES, SAMPLE_SETTINGS, Sample
from tests.qs.conftest import write_settings

RECORDER = """\
import json, os, pathlib, sys
with open(pathlib.Path(__file__).parent / "calls.jsonl", "a", encoding="utf-8") as fh:
    fh.write(json.dumps({"argv": sys.argv[1:], "cwd": os.getcwd(), "python": sys.executable}) + "\\n")
print("recorded " + " ".join(sys.argv[1:]))
sys.exit(int(sys.argv[1]))
"""


class Tree:
    """The tree ``verify.py`` checks: its settings and the recorder its commands run."""

    def __init__(self, root: Path) -> None:
        self.root = root
        (root / "record.py").write_text(RECORDER, encoding="utf-8")

    def commands(self, **codes: int) -> dict[str, list[str]]:
        """A ``verify`` value: each run named in ``codes`` records itself and exits with its code."""
        return {key: ["python", "record.py", str(code), key] for key, code in codes.items()}

    def settings(self, verify: Any, **extra: Any) -> Path:
        return write_settings(self.root, {**SAMPLE_SETTINGS, "verify": verify, **extra})

    def calls(self) -> list[dict[str, Any]]:
        calls = self.root / "calls.jsonl"
        if not calls.exists():
            return []
        return [json.loads(line) for line in calls.read_text(encoding="utf-8").splitlines()]

    def argvs(self) -> list[list[str]]:
        return [call["argv"] for call in self.calls()]


@pytest.fixture
def vf(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Any:
    """``verify``, checking the tree ``<tmp>/tree``, whose label cache is there, on no task branch."""
    import change_set  # type: ignore[import-not-found]
    import verify  # type: ignore[import-not-found]

    root = tmp_path / "tree"
    root.mkdir()
    monkeypatch.setattr(verify, "REPO_ROOT", root)
    monkeypatch.setattr(change_set, "REPO_ROOT", root)
    monkeypatch.setattr(change_set, "LABEL_CACHE_FILE", root / ".lane_check_cache")
    monkeypatch.setattr(change_set, "task_issue", lambda branch_override=None: None)
    monkeypatch.delenv("GITHUB_STEP_SUMMARY", raising=False)
    return verify


def harness_python(root: Path) -> Path:
    """The tree's harness interpreter (QS-589): a wrapper of this one, which has the harness's packages."""
    python = root / ".qs" / "venv" / "bin" / "python"
    python.parent.mkdir(parents=True, exist_ok=True)
    python.write_text(f'#!/bin/sh\nexec "{sys.executable}" "$@"\n', encoding="utf-8")
    python.chmod(0o755)
    return python


@pytest.fixture
def tree(vf: Any) -> Tree:
    harness_python(vf.REPO_ROOT)
    return Tree(vf.REPO_ROOT)


def missing(root: Path) -> str:
    return (
        f"the harness's environment is missing: {root / '.qs' / 'venv' / 'bin' / 'python'}"
        " — run: python3 scripts/qs/harness_env.py --setup"
    )


# --------------------------------------------------------------------------- #
# AC-1 — each mode runs its command
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize("code", [0, 1, 3])
def test_quick_runs_the_command_with_the_paths(vf: Any, tree: Tree, code: int) -> None:
    tree.settings(tree.commands(quick=code))
    assert vf.main(["--quick", "tests/a.py", "tests/b.py::t"]) == code
    [call] = tree.calls()
    assert call["argv"] == [str(code), "quick", "tests/a.py", "tests/b.py::t"]
    assert Path(call["cwd"]) == tree.root
    assert Path(call["python"]) == Path(sys.executable)


@pytest.mark.parametrize("code", [0, 2])
def test_full_runs_the_command(vf: Any, tree: Tree, code: int) -> None:
    tree.settings(tree.commands(full=code))
    assert vf.main(["--full"]) == code
    assert tree.argvs() == [[str(code), "full"]]


def test_after_merge_runs_the_command_with_the_worktree(vf: Any, tree: Tree, tmp_path: Path) -> None:
    tree.settings(tree.commands(after_merge=0))
    assert vf.main(["--after-merge", str(tmp_path / "wt")]) == 0
    assert tree.argvs() == [["0", "after_merge", str(tmp_path / "wt")]]


def test_an_absent_after_merge_prints_nothing(vf: Any, tree: Tree, capfd: pytest.CaptureFixture[str]) -> None:
    tree.settings(tree.commands(quick=0, commit=0, full=0))
    assert vf.main(["--after-merge", "/somewhere"]) == 0
    assert capfd.readouterr() == ("", "")
    assert tree.calls() == []


def test_a_command_that_is_not_python_runs_as_given(vf: Any, tree: Tree) -> None:
    tree.settings({"full": [sys.executable, "record.py", "4", "as-given"]})
    assert vf.main(["--full"]) == 4
    assert tree.argvs() == [["4", "as-given"]]


def test_a_missing_executable_is_exit_127(vf: Any, tree: Tree, capsys: pytest.CaptureFixture[str]) -> None:
    tree.settings({"full": ["no-such-executable-anywhere", "x"]})
    assert vf.main(["--full"]) == 127
    assert "no-such-executable-anywhere" in capsys.readouterr().err


@pytest.mark.parametrize(
    ("argv", "key"),
    [(["--quick", "t"], "quick"), (["--commit"], "commit"), (["--full"], "full")],
)
def test_an_absent_command_exits_2_naming_the_file_and_the_key(
    vf: Any, tree: Tree, argv: list[str], key: str, capsys: pytest.CaptureFixture[str]
) -> None:
    path = tree.settings({"after_merge": ["python", "record.py", "0"]})
    with patch.object(vf.lane_check, "run", side_effect=AssertionError("no check before the settings are read")):
        assert vf.main(argv) == 2
    err = capsys.readouterr().err
    assert str(path) in err and f"verify.{key}" in err
    assert tree.calls() == []


def test_no_settings_file_exits_2_naming_the_file(vf: Any, tree: Tree, capsys: pytest.CaptureFixture[str]) -> None:
    assert vf.main(["--full"]) == 2
    err = capsys.readouterr().err
    assert str(tree.root / ".qs" / "settings.json") in err and "verify.full" in err


@pytest.mark.parametrize(("value", "key"), [("make", "verify"), ({"full": "make check"}, "verify.full")])
def test_a_bad_value_exits_2_naming_the_file_and_the_key(
    vf: Any, tree: Tree, value: Any, key: str, capsys: pytest.CaptureFixture[str]
) -> None:
    path = tree.settings(value)
    assert vf.main(["--full"]) == 2
    err = capsys.readouterr().err
    assert str(path) in err and key in err


def test_verify_in_the_local_file_exits_2_naming_it(vf: Any, tree: Tree, capsys: pytest.CaptureFixture[str]) -> None:
    tree.settings(tree.commands(full=0))
    local = write_settings(tree.root, {"verify": tree.commands(full=0)}, name="settings.local.json")
    assert vf.main(["--full"]) == 2
    assert f"{local}: verify cannot be set here" in capsys.readouterr().err
    assert tree.calls() == []


@pytest.mark.parametrize(
    "argv",
    [
        [],
        ["--full", "--commit"],
        ["--quick"],
        ["--full", "--branch", "x"],
        ["--commit", "--branch", "x"],
        ["--after-merge"],
        ["--nope"],
    ],
    ids=lambda argv: " ".join(argv) or "no-mode",
)
def test_usage_errors_exit_2(vf: Any, tree: Tree, argv: list[str], capsys: pytest.CaptureFixture[str]) -> None:
    tree.settings(tree.commands(quick=0, commit=0, full=0))
    with pytest.raises(SystemExit) as exc:
        vf.main(argv)
    assert exc.value.code == 2
    assert tree.calls() == []
    capsys.readouterr()


@pytest.mark.parametrize("path", ["", "/etc/passwd", "../outside"])
def test_quick_refuses_a_path_outside_the_tree(vf: Any, tree: Tree, path: str) -> None:
    tree.settings(tree.commands(quick=0))
    with pytest.raises(SystemExit) as exc:
        vf.main(["--quick", path])
    assert exc.value.code == 2
    assert tree.calls() == []


def test_the_settings_are_the_checked_trees_own(vf: Any, sample: Sample, sample_worktree: Path) -> None:
    """D6: a worktree's commands are its own tracked file's, not the main checkout's."""
    Tree(sample.main).settings(Tree(sample.main).commands(full=1))
    wt = Tree(sample_worktree)
    wt.settings(wt.commands(full=0))
    vf.REPO_ROOT = sample_worktree
    assert vf.main(["--full"]) == 0
    assert wt.argvs() == [["0", "full"]]
    assert Tree(sample.main).calls() == []


def test_verify_loads_on_a_bare_interpreter() -> None:
    """CI's lane-check job installs nothing: ``-S`` hides every third-party package."""
    result = subprocess.run(
        [sys.executable, "-S", str(HARNESS_SCRIPTS / "verify.py"), "--help"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    assert "--commit" in result.stdout


# --------------------------------------------------------------------------- #
# AC-2 — the pre-commit run: the lane check, doc drift, then the project's command
# --------------------------------------------------------------------------- #

DOC = "docs/agents/concepts/foo.md"
SOURCE = "tests/foo.py"


def _docs(tree: Tree) -> None:
    """A code doc covering ``tests/foo.py``, a product file for the real ``targets.py`` the checker runs with."""
    doc = tree.root / DOC
    doc.parent.mkdir(parents=True)
    doc.write_text(f"---\ncovers:\n  - {SOURCE}\nlast_verified: 2026-12-01\n---\n# Foo\n", encoding="utf-8")
    (tree.root / SOURCE).parent.mkdir(parents=True)
    (tree.root / SOURCE).write_text("# source\n", encoding="utf-8")


def test_commit_runs_the_checks_then_the_command(
    vf: Any, tree: Tree, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    tree.settings(tree.commands(commit=5))
    _docs(tree)
    order: list[str] = []
    real_lane = vf.lane_check.run

    def lane(branch_override: Any = None) -> int:
        order.append("lane")
        return real_lane(branch_override)

    def changed(*, untracked: bool) -> list[str]:
        order.append(f"paths untracked={untracked}")
        return [SOURCE, DOC]

    monkeypatch.setattr(vf.lane_check, "run", lane)
    monkeypatch.setattr(vf.change_set, "paths", changed)
    assert vf.main(["--commit"]) == 5
    assert order == ["lane", "paths untracked=True"]
    assert tree.argvs() == [["5", "commit"]]
    assert "[doc-drift] PASS" in capsys.readouterr().err


def test_commit_hands_its_base_to_the_command(vf: Any, tree: Tree, monkeypatch: pytest.MonkeyPatch) -> None:
    """QS-580 review F-011: the command reads the base verify.py resolved, not the issue's labels a second time."""
    (tree.root / "base.py").write_text(
        "import os, pathlib\n"
        f"pathlib.Path('base.txt').write_text(os.environ.get({vf.change_set.BASE_ENV!r}, 'none'))\n",
        encoding="utf-8",
    )
    tree.settings({"commit": ["python", "base.py"]})
    monkeypatch.setattr(vf.change_set, "paths", lambda **_k: [])
    monkeypatch.setattr(vf.change_set, "gate_base", lambda: "integration")
    assert vf.main(["--commit"]) == 0
    assert (tree.root / "base.txt").read_text(encoding="utf-8") == "integration"


def test_a_failed_lane_check_stops_before_the_command(
    vf: Any, tree: Tree, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    tree.settings(tree.commands(commit=0))
    monkeypatch.setattr(vf.lane_check, "check", lambda branch_override=None: vf.lane_check.LaneCheckResult("NO-LANE"))
    monkeypatch.setattr(vf.change_set, "paths", lambda **_k: pytest.fail("no doc drift after a failed lane check"))
    assert vf.main(["--commit"]) == 1
    assert tree.calls() == []
    err = capsys.readouterr().err
    assert "NO-LANE" in err
    assert err.splitlines()[-1] == "[verify] FAIL (lane check; the project's commit run was not started)"


def test_a_stale_doc_stops_before_the_command(
    vf: Any, tree: Tree, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    tree.settings(tree.commands(commit=0))
    _docs(tree)
    monkeypatch.setattr(vf.change_set, "paths", lambda **_k: [SOURCE])
    assert vf.main(["--commit"]) == 1
    assert tree.calls() == []
    err = capsys.readouterr().err.splitlines()
    assert f"[doc-drift] stale: {DOC} (sources: {SOURCE}; last_verified=2026-12-01)" in err
    assert f"[doc-drift]     Doc-OK: {DOC} — <why the doc stays true>" in err
    assert err[-2:] == ["[doc-drift] FAIL", "[verify] FAIL (doc drift; the project's commit run was not started)"]


def test_an_unknown_change_set_skips_doc_drift_and_runs_the_command(
    vf: Any, tree: Tree, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    tree.settings(tree.commands(commit=0))
    monkeypatch.setattr(vf.change_set, "paths", lambda **_k: None)
    assert vf.main(["--commit"]) == 0
    assert tree.argvs() == [["0", "commit"]]
    assert "[doc-drift] SKIP (the change set could not be computed)" in capsys.readouterr().err


def test_the_checker_runs_on_the_trees_harness_interpreter(vf: Any, tree: Tree) -> None:
    """QS-589 AC-5: the checker needs PyYAML; the tree's harness environment has it, whatever ``venv`` holds."""
    (tree.root / "venv" / "bin").mkdir(parents=True)
    (tree.root / "venv" / "bin" / "python").write_text("")
    assert vf._doc_drift_cmd(["a.py"], None)[0] == str(tree.root / ".qs" / "venv" / "bin" / "python")


def test_commit_fails_on_doc_drift_without_the_harness_environment(
    vf: Any, tree: Tree, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    """QS-589 AC-5, D11: the doc-drift check fails with the message; the project's command does not start."""
    tree.settings(tree.commands(commit=0))
    (tree.root / ".qs" / "venv" / "bin" / "python").unlink()
    monkeypatch.setattr(vf.change_set, "paths", lambda **_k: [SOURCE])
    assert vf.main(["--commit"]) == 1
    assert tree.calls() == []
    err = capsys.readouterr().err.splitlines()
    assert err[-3:] == [
        f"[doc-drift] {missing(tree.root)}",
        "[doc-drift] FAIL",
        "[verify] FAIL (doc drift; the project's commit run was not started)",
    ]


def test_the_checker_is_given_the_tree_and_the_branch(vf: Any, tree: Tree) -> None:
    cmd = vf._doc_drift_cmd(["a.py"], "feature")
    assert cmd[1:] == [
        str(HARNESS_SCRIPTS / "check_doc_drift.py"),
        "--repo-root",
        str(tree.root),
        "--branch",
        "feature",
        "--paths",
        "a.py",
    ]
    assert "--branch" not in vf._doc_drift_cmd(["a.py"], None)


# --------------------------------------------------------------------------- #
# The two checks alone, for CI
# --------------------------------------------------------------------------- #


def test_lane_check_forwards_the_branch_and_runs_no_command(
    vf: Any, tree: Tree, monkeypatch: pytest.MonkeyPatch
) -> None:
    branch = SAMPLE_NAMES.branch(45)
    seen: list[Any] = []

    def lane(branch_override: Any = None) -> int:
        seen.append(branch_override)
        return 1

    monkeypatch.setattr(vf.lane_check, "run", lane)
    assert vf.main(["--lane-check", "--branch", branch]) == 1
    assert vf.main(["--lane-check"]) == 1
    assert seen == [branch, None]
    assert tree.calls() == []


def test_doc_drift_checks_the_tracked_change_set_with_the_branch(
    vf: Any, tree: Tree, monkeypatch: pytest.MonkeyPatch, capfd: pytest.CaptureFixture[str]
) -> None:
    _docs(tree)
    asked: list[bool] = []

    def changed(*, untracked: bool) -> list[str]:
        asked.append(untracked)
        return [SOURCE]

    monkeypatch.setattr(vf.change_set, "paths", changed)
    assert vf.main(["--doc-drift", "--branch", "feature"]) == 1
    assert asked == [False]
    out = capfd.readouterr().out
    assert "--branch feature --paths tests/foo.py" in out.splitlines()[0]
    assert f"stale: {DOC}" in out
    assert out.splitlines()[-1] == "[doc-drift] FAIL (exit 1)"


def test_doc_drift_passes_a_clean_change_set(
    vf: Any, tree: Tree, monkeypatch: pytest.MonkeyPatch, capfd: pytest.CaptureFixture[str]
) -> None:
    _docs(tree)
    monkeypatch.setattr(vf.change_set, "paths", lambda **_k: [SOURCE, DOC])
    assert vf.main(["--doc-drift"]) == 0
    assert capfd.readouterr().out.splitlines()[-1] == "[doc-drift] PASS"


def test_doc_drift_fails_closed_when_git_cannot_give_the_change_set(
    vf: Any, tree: Tree, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(vf.change_set, "paths", lambda **_k: None)
    assert vf.main(["--doc-drift"]) == 1
    assert "[doc-drift] FAIL (the change set could not be computed: git failure)" in capsys.readouterr().out


def test_doc_drift_without_the_harness_environment_exits_2(
    vf: Any, tree: Tree, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """QS-589 AC-5, D11: the run cannot start: the message, exit 2."""
    (tree.root / ".qs" / "venv" / "bin" / "python").unlink()
    monkeypatch.setattr(vf.change_set, "paths", lambda **_k: [SOURCE])
    assert vf.main(["--doc-drift"]) == 2
    out, err = capsys.readouterr()
    assert err == f"{missing(tree.root)}\n"
    assert out == ""


def test_the_checks_read_no_settings(vf: Any, tree: Tree, monkeypatch: pytest.MonkeyPatch) -> None:
    """CI's checks run whatever the project's commands are."""
    tree.settings("not a command")
    monkeypatch.setattr(vf.lane_check, "run", lambda branch_override=None: 0)
    monkeypatch.setattr(vf.change_set, "paths", lambda **_k: [])
    assert vf.main(["--lane-check"]) == 0
    assert vf.main(["--doc-drift"]) == 0


# --------------------------------------------------------------------------- #
# QS-582 AC-1 — the harness tests, the harness's own command (CI's Harness tests job)
# --------------------------------------------------------------------------- #


class _Pytest:
    """``subprocess.run`` for ``--harness-tests``: records each call, exits with ``code``."""

    def __init__(self, code: int) -> None:
        self.code = code
        self.calls: list[tuple[list[str], dict[str, Any]]] = []

    def __call__(self, cmd: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        self.calls.append((cmd, kwargs))
        return subprocess.CompletedProcess(cmd, self.code)


@pytest.mark.parametrize("code", [0, 1, 5])
def test_harness_tests_run_tests_qs_on_their_own(
    vf: Any, tree: Tree, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], code: int
) -> None:
    tree.settings("not a command")  # it reads no setting
    run = _Pytest(code)
    monkeypatch.setattr(vf.subprocess, "run", run)
    monkeypatch.setenv("TZ", "Asia/Tokyo")
    assert vf.main(["--harness-tests"]) == code
    [(cmd, kwargs)] = run.calls
    python = str(tree.root / ".qs" / "venv" / "bin" / "python")
    assert cmd == [python, "-m", "pytest", "tests/qs", "--confcutdir=tests/qs", "-n", "auto"]
    assert Path(kwargs["cwd"]) == tree.root
    # The environment this process received, nothing of the project's added.
    assert kwargs.get("env") is None
    out = capsys.readouterr().out
    rerun = (
        "[harness] rerun the failing ones: python scripts/qs/verify.py --quick <their node ids>; "
        "debug one: pytest <node id> --confcutdir=tests/qs"
    )
    assert (out.splitlines()[-1:] == [rerun]) is (code != 0)
    assert (rerun in out) is (code != 0)


def test_harness_tests_without_the_harness_environment_exit_2(
    vf: Any, tree: Tree, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """QS-589 AC-5, D11: no fallback to the running interpreter."""
    (tree.root / ".qs" / "venv" / "bin" / "python").unlink()
    run = _Pytest(0)
    monkeypatch.setattr(vf.subprocess, "run", run)
    assert vf.main(["--harness-tests"]) == 2
    assert run.calls == []
    assert capsys.readouterr().err == f"{missing(tree.root)}\n"


@pytest.mark.parametrize("argv", [["--harness-tests", "--branch", "x"], ["--harness-tests", "--full"]])
def test_harness_tests_take_no_branch_and_no_other_mode(
    vf: Any, tree: Tree, monkeypatch: pytest.MonkeyPatch, argv: list[str], capsys: pytest.CaptureFixture[str]
) -> None:
    run = _Pytest(0)
    monkeypatch.setattr(vf.subprocess, "run", run)
    with pytest.raises(SystemExit) as exc:
        vf.main(argv)
    assert exc.value.code == 2
    assert run.calls == []
    capsys.readouterr()


def test_harness_tests_are_in_the_manual() -> None:
    result = subprocess.run(
        [sys.executable, "-S", str(HARNESS_SCRIPTS / "verify.py"), "--help"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert "--harness-tests" in result.stdout
    import verify  # type: ignore[import-not-found]

    assert "--harness-tests" in (verify.__doc__ or "")


def test_the_harness_tests_path_and_flag_have_one_definition() -> None:
    """QS-582 review F-001: verify.py takes them from gate_helpers, which the project's gate imports too."""
    import gate_helpers  # type: ignore[import-not-found]
    import verify  # type: ignore[import-not-found]

    assert (verify.HARNESS_TESTS, verify.HARNESS_CONFCUTDIR) == ("tests/qs", "--confcutdir=tests/qs")
    assert verify.HARNESS_TESTS is gate_helpers.HARNESS_TESTS
    assert verify.HARNESS_CONFCUTDIR is gate_helpers.HARNESS_CONFCUTDIR
    assert '"tests/qs"' not in (HARNESS_SCRIPTS / "verify.py").read_text(encoding="utf-8")

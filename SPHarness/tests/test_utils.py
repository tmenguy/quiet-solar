"""Tests for ``SPHarness/scripts/utils.py`` additions made by factory tasks (QS-340).

Factory-classified on purpose (``SPHarness/tests/``), like ``SPHarness/tests/test_sph_utils.py``,
the older tests of the same module (moved from ``tests/`` by QS-547).
"""

from __future__ import annotations

import subprocess
import sys
from typing import Any

import pytest


def test_run_env_is_merged_over_os_environ(monkeypatch: pytest.MonkeyPatch) -> None:
    """``env=`` overlays the given keys on ``os.environ`` — never replaces it."""
    import utils

    monkeypatch.setenv("SAMPLE_UTILS_BASE", "kept")
    monkeypatch.setenv("SAMPLE_UTILS_OVERRIDE", "old")
    result = utils.run(
        [
            sys.executable,
            "-c",
            "import os; print(os.environ['SAMPLE_UTILS_BASE'], "
            "os.environ['SAMPLE_UTILS_OVERRIDE'], os.environ['SAMPLE_UTILS_NEW'])",
        ],
        env={"SAMPLE_UTILS_OVERRIDE": "new", "SAMPLE_UTILS_NEW": "added"},
    )
    assert result.stdout.split() == ["kept", "new", "added"]


def test_run_without_env_passes_none(monkeypatch: pytest.MonkeyPatch) -> None:
    """The default keeps today's behaviour exactly: ``env=None`` (inherit)."""
    import utils

    seen: dict[str, Any] = {}

    def fake_run(cmd: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        seen.update(kwargs)
        return subprocess.CompletedProcess(cmd, 0, "", "")

    monkeypatch.setattr(utils.subprocess, "run", fake_run)
    utils.run(["true"])
    assert seen["env"] is None


@pytest.mark.parametrize(
    ("branch", "expected"),
    [
        ("SMP_369", 369),
        ("SMP_7", 7),
        ("SMP_369_1", None),  # #398: int() accepts "369_1" as 3691
        ("SMP_", None),
        ("SMP_abc", None),
        ("SMP_ 369", None),
        ("trunk", None),
    ],
)
def test_get_issue_from_branch_accepts_only_pure_digits(branch: str, expected: int | None) -> None:
    """Only ``<prefix>_<digits>`` names an issue, as in ``change_set.task_issue`` (#398)."""
    import utils

    assert utils.get_issue_from_branch(branch) == expected


def _gh_answers(
    monkeypatch: pytest.MonkeyPatch, stdout: str, returncode: int = 0
) -> list[tuple[list[str], dict[str, Any]]]:
    """Make ``utils.run`` answer every command with ``stdout``; return the recorded calls."""
    import utils

    calls: list[tuple[list[str], dict[str, Any]]] = []

    def fake_run(cmd: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        calls.append((list(cmd), kwargs))
        return subprocess.CompletedProcess(cmd, returncode, stdout, "gh: boom")

    monkeypatch.setattr(utils, "run", fake_run)
    return calls


def test_read_issue_reduces_labels_to_names_and_nulls_to_empty(monkeypatch: pytest.MonkeyPatch) -> None:
    import utils

    calls = _gh_answers(
        monkeypatch, '{"number": 7, "title": null, "body": null, "labels": [{"name": "kind:bug"}], "state": "OPEN"}'
    )

    out = utils.read_issue(7, "number,title,body,labels,state", stdin=subprocess.DEVNULL)

    assert out == {"number": 7, "title": "", "body": "", "labels": ["kind:bug"], "state": "OPEN"}
    [(cmd, kwargs)] = calls
    assert cmd == ["gh", "issue", "view", "7", "--json", "number,title,body,labels,state"]
    assert kwargs["stdin"] == subprocess.DEVNULL
    assert kwargs["check"] is False


def test_read_issue_defaults_to_the_labels_and_takes_null_labels(monkeypatch: pytest.MonkeyPatch) -> None:
    import utils

    calls = _gh_answers(monkeypatch, '{"labels": null}')

    assert utils.read_issue(7) == {"labels": []}
    assert calls[0][0][-1] == "labels"


@pytest.mark.parametrize(
    ("stdout", "returncode", "fields", "error"),
    [
        pytest.param("", 1, "labels", "Failed to fetch issue #7", id="gh-failed"),
        pytest.param("not json", 0, "labels", "Invalid JSON from gh CLI", id="unparseable"),
        pytest.param("[]", 0, "labels", "Invalid JSON from gh CLI", id="not-an-object"),
        pytest.param('{"labels": [null]}', 0, "labels", "Invalid JSON from gh CLI", id="malformed-label"),
        pytest.param('{"title": "t"}', 0, "number,title", "Invalid JSON from gh CLI", id="no-number"),
    ],
)
def test_read_issue_raises_on_an_unusable_answer(
    monkeypatch: pytest.MonkeyPatch, stdout: str, returncode: int, fields: str, error: str
) -> None:
    import utils

    _gh_answers(monkeypatch, stdout, returncode)

    with pytest.raises(utils.IssueReadError) as exc:
        utils.read_issue(7, fields)

    assert exc.value.error == error
    assert exc.value.detail == ("gh: boom" if returncode else stdout)


def test_table_cell_escapes_the_backslash_before_the_pipe() -> None:
    import utils

    assert utils.table_cell("a|b") == "a\\|b"
    assert utils.table_cell("a\\|b") == "a\\\\\\|b"


def test_git_common_dir_of_a_repository(tmp_path) -> None:
    """QS-466: the shared helper finds ``<repo>/.git`` from inside the repository."""
    import utils

    repo = tmp_path / "repo"
    (repo / "sub").mkdir(parents=True)
    subprocess.run(["git", "init", "-q", str(repo)], check=True)
    assert utils.git_common_dir(repo / "sub") == (repo / ".git").resolve()


def test_git_common_dir_is_none_for_a_missing_dir_or_outside_a_repo(tmp_path) -> None:
    import utils

    assert utils.git_common_dir(tmp_path / "missing") is None
    outside = tmp_path / "plain"
    outside.mkdir()
    (outside / ".git").write_text("not a gitdir pointer\n")
    assert utils.git_common_dir(outside) is None


def test_git_common_dir_is_none_when_git_cannot_run(tmp_path, monkeypatch: pytest.MonkeyPatch) -> None:
    import utils

    def no_git(*_a: Any, **_k: Any) -> Any:
        raise FileNotFoundError("git")

    monkeypatch.setattr(utils.subprocess, "run", no_git)
    assert utils.git_common_dir(tmp_path) is None

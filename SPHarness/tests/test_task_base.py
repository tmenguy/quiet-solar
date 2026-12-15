"""Tests for ``SPHarness/scripts/task_base.py`` (QS-540): a task's base branch.

The names are the sample project's (``SPHarness/tests/_sample.py``); the origin
checks run on its real bare origin and clone; the ``gh`` calls go to a fake
``utils.run_gh``.
"""

from __future__ import annotations

import json
import subprocess
from pathlib import Path
from typing import Any

import pytest

from SPHarness.tests._sample import SAMPLE_BASE, SAMPLE_PREFIX, make_sample
from SPHarness.tests.conftest import write_settings


def _tb() -> Any:
    import task_base  # type: ignore[import-not-found]

    return task_base


def _names() -> Any:
    import task_names  # type: ignore[import-not-found]

    return task_names.TaskNames(SAMPLE_PREFIX)


def _done(args: list[str], code: int = 0, stdout: str = "", stderr: str = "") -> subprocess.CompletedProcess[str]:
    return subprocess.CompletedProcess(args, code, stdout=stdout, stderr=stderr)


class FakeGh:
    """``utils.run_gh``: each call logged; answers from ``answers`` keyed on the first two arguments."""

    def __init__(self, answers: dict[tuple[str, str], Any] | None = None) -> None:
        self.calls: list[list[str]] = []
        self.answers = answers or {}

    def __call__(self, args: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        self.calls.append(list(args))
        answer = self.answers.get((args[0], args[1]), _done(args))
        if isinstance(answer, Exception):
            raise answer
        if callable(answer):
            return answer(args)
        return answer


@pytest.fixture
def gh(monkeypatch: pytest.MonkeyPatch) -> FakeGh:
    import utils  # type: ignore[import-not-found]

    fake = FakeGh()
    monkeypatch.setattr(utils, "run_gh", fake)
    return fake


# --------------------------------------------------------------------------- #
# Names and labels
# --------------------------------------------------------------------------- #


def test_the_label() -> None:
    assert _tb().LABEL_PREFIX == "base:"
    assert _tb().label("integration") == "base:integration"


@pytest.mark.parametrize("value", ["trunk", "main", "integration", "beta-test", "release_2", "feature/x"])
def test_a_good_base_has_no_problem(value: str) -> None:
    assert _tb().problem(value, _names()) is None


@pytest.mark.parametrize("value", ["SMP_12", "SMP_0", "a..b", "HEAD", "@", "-x", "@{-1}", "a,b", "a" * 46, None, ""])
def test_a_bad_base_has_a_problem(value: Any) -> None:
    assert _tb().problem(value, _names()) is not None


def test_a_task_branch_of_another_prefix_is_a_base() -> None:
    import task_names  # type: ignore[import-not-found]

    assert _tb().problem("SMP_12", task_names.TaskNames("ZZ")) is None
    assert "task branch" in _tb().problem("ZZ_3", task_names.TaskNames("ZZ"))


def test_from_labels() -> None:
    tb = _tb()
    assert tb.from_labels([], _names()) is None
    assert tb.from_labels(["kind:feature", "target:factory"], _names()) is None
    assert tb.from_labels(["kind:feature", "base:integration"], _names()) == "integration"


def test_two_base_labels_are_refused() -> None:
    tb = _tb()
    with pytest.raises(tb.TaskBaseError) as exc:
        tb.from_labels(["base:trunk", "base:integration"], _names())
    assert "base:trunk" in str(exc.value) and "base:integration" in str(exc.value)


@pytest.mark.parametrize("name", ["base:a..b", "base:SMP_12", "base:", "base:HEAD"])
def test_an_invalid_base_label_is_refused(name: str) -> None:
    tb = _tb()
    with pytest.raises(tb.TaskBaseError) as exc:
        tb.from_labels([name], _names())
    assert name in str(exc.value)


def test_of_task() -> None:
    tb = _tb()
    assert tb.of_task(None, "beta-test", _names()) == "beta-test"
    assert tb.of_task([], "beta-test", _names()) == "beta-test"
    assert tb.of_task(["base:integration"], "beta-test", _names()) == "integration"
    with pytest.raises(tb.TaskBaseError):
        tb.of_task(["base:x", "base:y"], SAMPLE_BASE, _names())


def test_protected() -> None:
    tb = _tb()
    assert tb.protected(SAMPLE_BASE) == frozenset({"main", "master", "trunk"})
    assert tb.protected("main") == frozenset({"main", "master"})
    assert tb.protected("beta-test") == frozenset({"main", "master", "beta-test"})
    assert tb.protected("beta-test", "integration") == frozenset({"main", "master", "beta-test", "integration"})
    assert tb.protected(SAMPLE_BASE, None) == frozenset({"main", "master", "trunk"})


# --------------------------------------------------------------------------- #
# The setting
# --------------------------------------------------------------------------- #


def test_the_fixture_answers_main_without_reads(tmp_path: Path) -> None:
    write_settings(tmp_path, "not json")
    assert _tb().setting(tmp_path, _names()) == "trunk"


@pytest.mark.real_task_base
def test_the_setting(tmp_path: Path) -> None:
    tb = _tb()
    assert tb.setting(None, _names()) == "main"
    assert tb.setting(tmp_path, _names()) == "main"
    write_settings(tmp_path, {"base_branch": "beta-test"})
    assert tb.setting(tmp_path, _names()) == "beta-test"


@pytest.mark.real_task_base
def test_a_task_shaped_setting_names_the_tracked_file(tmp_path: Path) -> None:
    import project_settings  # type: ignore[import-not-found]

    path = write_settings(tmp_path, {"base_branch": "SMP_12"})
    with pytest.raises(project_settings.SettingsError) as exc:
        _tb().setting(tmp_path, _names())
    assert str(exc.value).startswith(str(path))
    assert "task branch" in str(exc.value)


@pytest.mark.real_task_base
def test_require_setting_answers_the_setting(tmp_path: Path) -> None:
    write_settings(tmp_path, {"base_branch": "beta-test"})
    assert _tb().require_setting(tmp_path, _names()) == "beta-test"


@pytest.mark.real_task_base
@pytest.mark.parametrize("value", [None, "a..b", "SMP_12"])
def test_require_setting_stops_on_a_bad_setting(tmp_path: Path, capsys: pytest.CaptureFixture[str], value: Any) -> None:
    path = write_settings(tmp_path, {"base_branch": value})
    with pytest.raises(SystemExit) as exc:
        _tb().require_setting(tmp_path, _names())
    assert exc.value.code == 2
    out, err = capsys.readouterr()
    data = json.loads(out)
    assert data["error"] == "bad project settings"
    assert data["detail"].startswith(str(path))
    assert err == f"error: bad project settings: {data['detail']}\n"


@pytest.mark.real_task_base
def test_require_setting_names_the_local_file(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    path = write_settings(tmp_path, {"base_branch": "trunk"}, "settings.local.json")
    with pytest.raises(SystemExit):
        _tb().require_setting(tmp_path, _names())
    assert json.loads(capsys.readouterr().out)["detail"].startswith(str(path))


# --------------------------------------------------------------------------- #
# The label on GitHub
# --------------------------------------------------------------------------- #


def test_ensure_label_finds_the_exact_name(gh: FakeGh) -> None:
    gh.answers[("label", "list")] = _done([], stdout=json.dumps([{"name": "base:trunk-2"}, {"name": "base:trunk"}]))
    assert _tb().ensure_label("trunk") is None
    assert gh.calls == [["label", "list", "--search", "base:trunk", "--json", "name", "--limit", "100"]]


def test_ensure_label_creates_a_missing_label(gh: FakeGh) -> None:
    gh.answers[("label", "list")] = _done([], stdout=json.dumps([{"name": "base:trunk-2"}]))
    assert _tb().ensure_label("trunk") is None
    assert gh.calls[-1] == [
        "label",
        "create",
        "base:trunk",
        "--color",
        "0E8A16",
        "--description",
        "The task's base branch",
    ]


def test_ensure_label_takes_already_exists_for_success(gh: FakeGh) -> None:
    gh.answers[("label", "list")] = _done([], stdout="[]")
    gh.answers[("label", "create")] = _done([], 1, stderr='label with name "base:trunk" already exists')
    assert _tb().ensure_label("trunk") is None


def test_ensure_label_refuses_a_case_clash(gh: FakeGh) -> None:
    gh.answers[("label", "list")] = _done([], stdout=json.dumps([{"name": "Base:Trunk"}]))
    error = _tb().ensure_label("trunk")
    assert error is not None and "Base:Trunk" in error
    assert len(gh.calls) == 1


@pytest.mark.parametrize(
    ("answers", "expected"),
    [
        ({("label", "list"): _done([], 1, stderr="HTTP 401")}, "HTTP 401"),
        ({("label", "list"): OSError("no gh")}, "no gh"),
        ({("label", "list"): _done([], stdout="not json")}, "cannot be read"),
        ({("label", "list"): _done([], stdout="[{}]")}, "cannot be read"),
        ({("label", "list"): _done([], stdout="[]"), ("label", "create"): _done([], 1, stderr="HTTP 403")}, "HTTP 403"),
        ({("label", "list"): _done([], stdout="[]"), ("label", "create"): OSError("gone")}, "gone"),
    ],
)
def test_ensure_label_reports_a_failure(gh: FakeGh, answers: dict, expected: str) -> None:
    gh.answers.update(answers)
    error = _tb().ensure_label("trunk")
    assert error is not None and expected in error


@pytest.fixture
def labelled(gh: FakeGh) -> FakeGh:
    """The repository already has every base: label."""
    gh.answers[("label", "list")] = lambda args: _done(args, stdout=json.dumps([{"name": args[3]}]))
    return gh


def _edits(gh: FakeGh) -> list[list[str]]:
    return [call for call in gh.calls if call[:2] == ["issue", "edit"]]


def test_set_label_adds_and_removes(labelled: FakeGh) -> None:
    assert _tb().set_label("/w", 7, "integration", ["kind:bug", "base:trunk", "base:x"]) is None
    assert labelled.calls[0][:2] == ["label", "list"]
    assert _edits(labelled) == [
        [
            "issue",
            "edit",
            "7",
            "--add-label",
            "base:integration",
            "--remove-label",
            "base:trunk",
            "--remove-label",
            "base:x",
        ]
    ]


def test_set_label_adds_when_there_is_none(labelled: FakeGh) -> None:
    assert _tb().set_label(None, 7, "trunk", ["kind:bug"]) is None
    assert _edits(labelled) == [["issue", "edit", "7", "--add-label", "base:trunk"]]


def test_set_label_removes_a_second_label(labelled: FakeGh) -> None:
    assert _tb().set_label(None, 7, "trunk", ["base:trunk", "base:x"]) is None
    assert _edits(labelled) == [["issue", "edit", "7", "--add-label", "base:trunk", "--remove-label", "base:x"]]


def test_set_label_removes_a_label_of_another_case(labelled: FakeGh) -> None:
    """Review F-012: ``Base:integration`` is a base label too."""
    assert _tb().set_label(None, 7, "trunk", ["Base:integration"]) is None
    assert _edits(labelled) == [
        ["issue", "edit", "7", "--add-label", "base:trunk", "--remove-label", "Base:integration"]
    ]


def test_set_label_does_nothing_when_the_label_is_there(gh: FakeGh) -> None:
    assert _tb().unchanged(["kind:bug", "base:trunk"], "trunk")
    assert _tb().set_label(None, 7, "trunk", ["kind:bug", "base:trunk"]) is None
    assert gh.calls == []


def test_set_label_refuses_a_label_with_a_comma(gh: FakeGh) -> None:
    """Review F-011: ``gh`` splits ``--remove-label`` on commas; nothing is changed."""
    error = _tb().set_label(None, 7, "trunk", ["base:a,b", "b"])
    assert error is not None and "base:a,b" in error and "comma" in error
    assert gh.calls == []


def test_set_label_names_the_commands_when_the_label_cannot_be_made(gh: FakeGh) -> None:
    gh.answers[("label", "list")] = _done([], 1, stderr="HTTP 401")
    error = _tb().set_label(None, 7, "integration", ["base:trunk"])
    assert error is not None and "HTTP 401" in error
    assert "gh label create base:integration" in error
    assert "gh issue edit 7 --add-label base:integration --remove-label base:trunk" in error
    assert _edits(gh) == []


@pytest.mark.parametrize(("answer", "expected"), [(_done([], 1, stderr="HTTP 404"), "HTTP 404"), (OSError("x"), "x")])
def test_set_label_reports_a_failure(labelled: FakeGh, answer: Any, expected: str) -> None:
    labelled.answers[("issue", "edit")] = answer
    error = _tb().set_label(None, 7, "trunk", [])
    assert error is not None and expected in error
    assert "gh issue edit 7 --add-label base:trunk" in error


def test_edited() -> None:
    assert _tb().edited(["kind:bug", "base:x", "Base:y"], "trunk") == ["kind:bug", "base:trunk"]


@pytest.mark.parametrize("name", ["Base:integration", "BASE:trunk"])
def test_a_base_label_of_another_case_is_refused(name: str) -> None:
    """Review F-012: read as a base label, refused with the right spelling."""
    tb = _tb()
    with pytest.raises(tb.TaskBaseError) as exc:
        tb.from_labels([name], _names())
    assert name in str(exc.value) and "base:" in str(exc.value)


# --------------------------------------------------------------------------- #
# The branches on origin (real git)
# --------------------------------------------------------------------------- #


@pytest.fixture
def repo(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Any:
    made = make_sample(tmp_path, monkeypatch)
    made.git("push", "-q", "origin", f"{SAMPLE_BASE}:integration")
    made.git("branch", "SMP_9")
    made.git("push", "-q", "origin", f"{SAMPLE_BASE}:SMP_8")
    return made


def test_remote_heads_answers_several_branches_at_once(repo: Any) -> None:
    """Review F-009: one round trip for the task branch and the bases."""
    assert _tb().remote_heads(repo.main, ["SMP_8", "SMP_9", "integration", "trunk", "beta-test"]) == {
        "SMP_8",
        "integration",
        "trunk",
    }


def test_remote_heads_reports_git_errors(repo: Any) -> None:
    repo.git("remote", "set-url", "origin", str(repo.root / "missing.git"))
    assert isinstance(_tb().remote_heads(repo.main, ["trunk"]), str)


def test_local_branch(repo: Any, tmp_path: Path) -> None:
    tb = _tb()
    assert tb.local_branch(repo.main, "SMP_9") is True
    assert tb.local_branch(repo.main, "SMP_8") is False
    assert isinstance(tb.local_branch(tmp_path / "nowhere", "SMP_9"), str)


def test_git_that_cannot_run(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    import utils  # type: ignore[import-not-found]

    def broken(*args: Any, **kwargs: Any) -> Any:
        raise OSError("no git")

    monkeypatch.setattr(utils, "run_git", broken)
    assert "no git" in _tb().local_branch(tmp_path, "SMP_1")
    assert "no git" in _tb().remote_heads(tmp_path, ["SMP_1"])


@pytest.mark.real_task_base
def test_a_task_branch_of_issue_0_is_no_setting(tmp_path: Path) -> None:
    """Review F-017: the setting and problem() share one task-branch rule; the branch of issue 0 is a task's."""
    import project_settings  # type: ignore[import-not-found]

    write_settings(tmp_path, {"base_branch": "SMP_0"})
    with pytest.raises(project_settings.SettingsError):
        _tb().setting(tmp_path, _names())

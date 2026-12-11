"""Tests for ``scripts/qs/task_base.py`` (QS-540): a task's base branch.

The origin checks run on a real bare origin and clone (``tests/qs/_gitrepo.py``);
the ``gh`` calls go to a fake ``utils.run_gh``.
"""

from __future__ import annotations

import json
import subprocess
from pathlib import Path
from typing import Any

import pytest

from tests.qs._gitrepo import make_repo
from tests.qs.conftest import write_settings


def _tb() -> Any:
    import task_base  # type: ignore[import-not-found]

    return task_base


def _names() -> Any:
    import task_names  # type: ignore[import-not-found]

    return task_names.TaskNames("QS")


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


@pytest.mark.parametrize("value", ["main", "integration", "beta-test", "release_2", "feature/x"])
def test_a_good_base_has_no_problem(value: str) -> None:
    assert _tb().problem(value, _names()) is None


@pytest.mark.parametrize("value", ["QS_12", "a..b", "HEAD", "-x", "@{-1}", "a,b", "a" * 46, None, ""])
def test_a_bad_base_has_a_problem(value: Any) -> None:
    assert _tb().problem(value, _names()) is not None


def test_a_task_branch_of_another_prefix_is_a_base() -> None:
    import task_names  # type: ignore[import-not-found]

    assert _tb().problem("QS_12", task_names.TaskNames("ZZ")) is None
    assert "task branch" in _tb().problem("ZZ_3", task_names.TaskNames("ZZ"))


def test_from_labels() -> None:
    tb = _tb()
    assert tb.from_labels([], _names()) is None
    assert tb.from_labels(["kind:feature", "target:factory"], _names()) is None
    assert tb.from_labels(["kind:feature", "base:integration"], _names()) == "integration"


def test_two_base_labels_are_refused() -> None:
    tb = _tb()
    with pytest.raises(tb.TaskBaseError) as exc:
        tb.from_labels(["base:main", "base:integration"], _names())
    assert "base:main" in str(exc.value) and "base:integration" in str(exc.value)


@pytest.mark.parametrize("name", ["base:a..b", "base:QS_12", "base:", "base:HEAD"])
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
        tb.of_task(["base:x", "base:y"], "main", _names())


def test_protected() -> None:
    tb = _tb()
    assert tb.protected("main") == frozenset({"main", "master"})
    assert tb.protected("beta-test") == frozenset({"main", "master", "beta-test"})
    assert tb.protected("beta-test", "integration") == frozenset({"main", "master", "beta-test", "integration"})
    assert tb.protected("main", None) == frozenset({"main", "master"})


# --------------------------------------------------------------------------- #
# The setting
# --------------------------------------------------------------------------- #


def test_the_fixture_answers_main_without_reads(tmp_path: Path) -> None:
    write_settings(tmp_path, "not json")
    assert _tb().setting(tmp_path, _names()) == "main"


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

    path = write_settings(tmp_path, {"base_branch": "QS_12"})
    with pytest.raises(project_settings.SettingsError) as exc:
        _tb().setting(tmp_path, _names())
    assert str(exc.value).startswith(str(path))
    assert "task branch" in str(exc.value)


@pytest.mark.real_task_base
def test_require_setting_answers_the_setting(tmp_path: Path) -> None:
    write_settings(tmp_path, {"base_branch": "beta-test"})
    assert _tb().require_setting(tmp_path, _names()) == "beta-test"


@pytest.mark.real_task_base
@pytest.mark.parametrize("value", [None, "a..b", "QS_12"])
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
    path = write_settings(tmp_path, {"base_branch": "main"}, "settings.local.json")
    with pytest.raises(SystemExit):
        _tb().require_setting(tmp_path, _names())
    assert json.loads(capsys.readouterr().out)["detail"].startswith(str(path))


# --------------------------------------------------------------------------- #
# The label on GitHub
# --------------------------------------------------------------------------- #


def test_ensure_label_finds_the_exact_name(gh: FakeGh) -> None:
    gh.answers[("label", "list")] = _done([], stdout=json.dumps([{"name": "base:main-2"}, {"name": "base:main"}]))
    assert _tb().ensure_label("main") is None
    assert gh.calls == [["label", "list", "--search", "base:main", "--json", "name", "--limit", "100"]]


def test_ensure_label_creates_a_missing_label(gh: FakeGh) -> None:
    gh.answers[("label", "list")] = _done([], stdout=json.dumps([{"name": "base:main-2"}]))
    assert _tb().ensure_label("main") is None
    assert gh.calls[-1] == [
        "label",
        "create",
        "base:main",
        "--color",
        "0E8A16",
        "--description",
        "The task's base branch",
    ]


def test_ensure_label_takes_already_exists_for_success(gh: FakeGh) -> None:
    gh.answers[("label", "list")] = _done([], stdout="[]")
    gh.answers[("label", "create")] = _done([], 1, stderr='label with name "base:main" already exists')
    assert _tb().ensure_label("main") is None


def test_ensure_label_refuses_a_case_clash(gh: FakeGh) -> None:
    gh.answers[("label", "list")] = _done([], stdout=json.dumps([{"name": "Base:Main"}]))
    error = _tb().ensure_label("main")
    assert error is not None and "Base:Main" in error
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
    error = _tb().ensure_label("main")
    assert error is not None and expected in error


def test_set_label_adds_and_removes(gh: FakeGh) -> None:
    assert _tb().set_label("/w", 7, "integration", ["kind:bug", "base:main", "base:x"]) is None
    assert gh.calls == [
        [
            "issue",
            "edit",
            "7",
            "--add-label",
            "base:integration",
            "--remove-label",
            "base:main",
            "--remove-label",
            "base:x",
        ]
    ]


def test_set_label_adds_when_there_is_none(gh: FakeGh) -> None:
    assert _tb().set_label(None, 7, "main", ["kind:bug"]) is None
    assert gh.calls == [["issue", "edit", "7", "--add-label", "base:main"]]


def test_set_label_removes_a_second_label(gh: FakeGh) -> None:
    assert _tb().set_label(None, 7, "main", ["base:main", "base:x"]) is None
    assert gh.calls == [["issue", "edit", "7", "--add-label", "base:main", "--remove-label", "base:x"]]


def test_set_label_does_nothing_when_the_label_is_there(gh: FakeGh) -> None:
    assert _tb().set_label(None, 7, "main", ["kind:bug", "base:main"]) is None
    assert gh.calls == []


@pytest.mark.parametrize(("answer", "expected"), [(_done([], 1, stderr="HTTP 404"), "HTTP 404"), (OSError("x"), "x")])
def test_set_label_reports_a_failure(gh: FakeGh, answer: Any, expected: str) -> None:
    gh.answers[("issue", "edit")] = answer
    error = _tb().set_label(None, 7, "main", [])
    assert error is not None and expected in error


# --------------------------------------------------------------------------- #
# The branches on origin (real git)
# --------------------------------------------------------------------------- #


@pytest.fixture
def repo(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Any:
    made = make_repo(tmp_path)
    for key, value in made.env.items():
        monkeypatch.setenv(key, value)
    made.git("push", "-q", "origin", "main:integration")
    made.git("branch", "QS_9")
    made.git("push", "-q", "origin", "main:QS_8")
    return made


def test_on_origin(repo: Any) -> None:
    tb = _tb()
    assert tb.on_origin(repo.clone, "main") is None
    assert tb.on_origin(repo.clone, "integration") is None
    assert tb.on_origin(repo.clone, "beta-test") == "beta-test does not exist on origin"


def test_on_origin_reports_git_errors(repo: Any) -> None:
    repo.git("remote", "set-url", "origin", str(repo.root / "missing.git"))
    error = _tb().on_origin(repo.clone, "main")
    assert error is not None and "does not exist on origin" not in error


def test_branch_exists(repo: Any) -> None:
    tb = _tb()
    assert tb.branch_exists(repo.clone, "QS_9") is True
    assert tb.branch_exists(repo.clone, "QS_8") is True
    assert tb.branch_exists(repo.clone, "QS_7") is False


def test_branch_exists_reports_git_errors(repo: Any) -> None:
    repo.git("remote", "set-url", "origin", str(repo.root / "missing.git"))
    assert isinstance(_tb().branch_exists(repo.clone, "QS_7"), str)
    assert _tb().branch_exists(repo.clone, "QS_9") is True


def test_branch_exists_outside_a_repository(tmp_path: Path) -> None:
    assert isinstance(_tb().branch_exists(tmp_path, "QS_7"), str)


def test_git_that_cannot_run(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    import utils  # type: ignore[import-not-found]

    def broken(*args: Any, **kwargs: Any) -> Any:
        raise OSError("no git")

    monkeypatch.setattr(utils, "run_git", broken)
    assert "no git" in _tb().on_origin(tmp_path, "main")
    assert "no git" in _tb().branch_exists(tmp_path, "QS_1")


def test_branch_exists_when_only_ls_remote_cannot_run(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    import utils  # type: ignore[import-not-found]

    def git(args: list[str], **kwargs: Any) -> Any:
        if "ls-remote" in args:
            raise OSError("no network git")
        return _done(args, 1)

    monkeypatch.setattr(utils, "run_git", git)
    assert "no network git" in _tb().branch_exists(tmp_path, "QS_1")

"""Tests for ``scripts/qs/create_issue.py`` — the ``--labels`` passthrough.

QS-332 (review R2-06): the passthrough existed untested; the setup
agent's declare-at-birth path (D3 path 3) now depends on it, so it gets
its first pin. No script change was needed — these are characterization
tests.
"""

from __future__ import annotations

import json
import subprocess
from typing import Any

import pytest

from tests.qs._fake_github import FakeGitHub

_URL = "https://github.com/tmenguy/quiet-solar/issues/42\n"


def _run_main(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    argv: list[str],
) -> tuple[list[str], dict[str, Any]]:
    import create_issue
    import utils

    seen: list[str] = []

    def fake_run(cmd: list[str], **_kwargs: Any) -> subprocess.CompletedProcess[str]:
        seen.extend(cmd)
        return subprocess.CompletedProcess(args=cmd, returncode=0, stdout=_URL, stderr="")

    monkeypatch.setattr(utils, "run", fake_run)
    monkeypatch.setattr("sys.argv", ["create_issue.py", *argv])
    create_issue.main()
    return seen, json.loads(capsys.readouterr().out)


def test_labels_passthrough_reaches_gh(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    cmd, out = _run_main(
        monkeypatch,
        capsys,
        ["--title", "t", "--body", "b", "--labels", "kind:bug,target:product,scale:task"],
    )
    label_idx = cmd.index("--label")
    assert cmd[label_idx + 1] == "kind:bug,target:product,scale:task"
    assert out["issue_number"] == 42
    assert out["branch"] == "QS_42"


def test_no_labels_means_no_label_flag(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    cmd, _out = _run_main(monkeypatch, capsys, ["--title", "t"])
    assert "--label" not in cmd


# ---------------------------------------------------------------------------
# QS-467 — `--parent` / `--blocked-by`: the issue is created, then linked
# ---------------------------------------------------------------------------


_BLOCK_PARENT = "- Born from: #467"


def _run_linked(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    argv: list[str],
    fake: FakeGitHub,
) -> tuple[int, dict[str, Any]]:
    """Drive ``create_issue.main()`` on the stateful fake; return ``(exit code, JSON)``.

    Success must be an implicit return (AC-5, review round 1 F-014): a
    ``sys.exit(0)`` fails here instead of passing as code 0.
    """
    import create_issue
    import utils

    monkeypatch.setattr(utils, "run", fake)
    monkeypatch.setattr("sys.argv", ["create_issue.py", *argv])
    try:
        create_issue.main()
        code = 0
    except SystemExit as exc:
        assert exc.code not in (0, None), "success must return normally, not sys.exit(0)"
        code = int(exc.code)  # type: ignore[arg-type]
    return code, json.loads(capsys.readouterr().out)


def _fake() -> FakeGitHub:
    fake = FakeGitHub(next_number=500)
    fake.add(467)
    fake.add(471)
    return fake


def _statuses(out: dict[str, Any]) -> list[tuple[str, int, str]]:
    return [(link["type"], link["target"], link["status"]) for link in out["links"]]


def test_parent_and_blocked_by_are_linked(monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    fake = _fake()
    code, out = _run_linked(
        monkeypatch,
        capsys,
        ["--title", "t", "--body", "Follow-up of QS-467", "--parent", "467", "--blocked-by", "471"],
        fake,
    )

    assert code == 0
    assert out["issue_number"] == 500
    assert _statuses(out) == [("parent", 467, "added"), ("blocked_by", 471, "added")]
    assert out["text"] == "updated"
    verbs = [cmd[3] for cmd in fake.calls if cmd[:3] == ["gh", "api", "-X"]]
    assert verbs == ["POST", "POST", "PATCH"]
    body = fake.issue(500).body
    assert _BLOCK_PARENT in body
    assert "- Blocked by: #471" in body
    assert body.startswith("Follow-up of QS-467\n\n")


def test_parent_alone_is_linked(monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    fake = _fake()
    code, out = _run_linked(monkeypatch, capsys, ["--title", "t", "--parent", "467"], fake)

    assert code == 0
    assert _statuses(out) == [("parent", 467, "added")]
    assert out["text"] == "updated"
    assert fake.parent_of(500) == 467
    assert "Blocked by" not in fake.issue(500).body


def test_blocked_by_alone_is_linked(monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    fake = _fake()
    code, out = _run_linked(monkeypatch, capsys, ["--title", "t", "--blocked-by", "471"], fake)

    assert code == 0
    assert _statuses(out) == [("blocked_by", 471, "added")]
    assert out["text"] == "updated"
    assert fake.parent_of(500) is None
    assert "- Blocked by: #471" in fake.issue(500).body
    assert "Born from" not in fake.issue(500).body


def test_link_failure_exits_3_with_the_issue_number(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    fake = _fake()
    fake.refuse = {"post-blocker:471"}
    code, out = _run_linked(monkeypatch, capsys, ["--title", "t", "--parent", "467", "--blocked-by", "471"], fake)

    assert code == 3
    assert out["issue_number"] == 500
    assert _statuses(out) == [("parent", 467, "added"), ("blocked_by", 471, "failed")]
    assert out["text"] == "updated"
    assert _BLOCK_PARENT in fake.issue(500).body


@pytest.mark.parametrize("cause", ["link-error", "os-error"])
def test_linking_that_cannot_run_exits_3(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], cause: str
) -> None:
    import issue_links

    fake = _fake()
    if cause == "link-error":
        fake.refuse = {"read"}
    else:

        def boom(*_args: Any, **_kwargs: Any) -> list[dict[str, Any]]:
            raise OSError("gh vanished")

        monkeypatch.setattr(issue_links, "add_links", boom)
    code, out = _run_linked(monkeypatch, capsys, ["--title", "t", "--parent", "467", "--blocked-by", "471"], fake)

    assert code == 3
    assert out["issue_number"] == 500
    assert _statuses(out) == [("parent", 467, "failed"), ("blocked_by", 471, "failed")]
    assert all(link["detail"] for link in out["links"])
    assert out["text"] == "failed"
    assert fake.select("patch") == []


@pytest.mark.parametrize("cause", ["refused-write", "unreadable-read"])
def test_text_copy_failure_exits_3(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], cause: str
) -> None:
    fake = _fake()
    fake.refuse = {"patch"} if cause == "refused-write" else {"read-again"}
    code, out = _run_linked(monkeypatch, capsys, ["--title", "t", "--parent", "467"], fake)

    assert code == 3
    assert out["issue_number"] == 500
    assert _statuses(out) == [("parent", 467, "added")]
    assert out["text"] == "failed"


@pytest.mark.parametrize(
    "argv",
    [["--parent", "x"], ["--parent", "0"], ["--blocked-by", "471,-2"], ["--blocked-by", "a"]],
    ids=["parent-text", "parent-zero", "blocker-negative", "blocker-text"],
)
def test_bad_link_flag_is_refused_before_creation(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], argv: list[str]
) -> None:
    import create_issue
    import utils

    fake = _fake()
    monkeypatch.setattr(utils, "run", fake)
    monkeypatch.setattr("sys.argv", ["create_issue.py", "--title", "t", *argv])
    with pytest.raises(SystemExit) as exc:
        create_issue.main()

    assert exc.value.code == 2
    assert fake.calls == []


def test_output_without_link_flags_is_byte_identical(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    import create_issue
    import utils

    fake = _fake()
    monkeypatch.setattr(utils, "run", fake)
    monkeypatch.setattr("sys.argv", ["create_issue.py", "--title", "t", "--body", "b"])
    create_issue.main()

    expected = {
        "issue_number": 500,
        "url": "https://github.com/tmenguy/quiet-solar/issues/500",
        "branch": "QS_500",
        "title": "t",
    }
    assert capsys.readouterr().out == json.dumps(expected, indent=2) + "\n"
    assert fake.calls == [["gh", "issue", "create", "--title", "t", "--body", "b"]]


def test_a_vanishing_gh_mid_linking_keeps_the_added_link(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Review round 1 F-005: the parent link that was added is not reported as failed."""
    fake = _fake()
    fake.explode = {"post-blocker:471"}
    code, out = _run_linked(monkeypatch, capsys, ["--title", "t", "--parent", "467", "--blocked-by", "471"], fake)

    assert code == 3
    assert _statuses(out) == [("parent", 467, "added"), ("blocked_by", 471, "failed")]
    assert out["text"] == "updated"
    assert "- Born from: #467" in fake.issue(500).body


def test_repeated_blocked_by_flags_accumulate(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Review round 2 F-023: a repeated ``--blocked-by`` keeps every value."""
    fake = _fake()
    fake.add(472)
    code, out = _run_linked(monkeypatch, capsys, ["--title", "t", "--blocked-by", "471", "--blocked-by", "472"], fake)

    assert code == 0
    assert _statuses(out) == [("blocked_by", 471, "added"), ("blocked_by", 472, "added")]


# ---------------------------------------------------------------------------
# QS-472 — `create_linked`: the function `split_task.py` files a slice with
# ---------------------------------------------------------------------------


def _linked_fake(monkeypatch: pytest.MonkeyPatch) -> FakeGitHub:
    import utils

    fake = _fake()
    monkeypatch.setattr(utils, "run", fake)
    return fake


def test_create_linked_creates_labels_and_links(monkeypatch: pytest.MonkeyPatch) -> None:
    import create_issue

    fake = _linked_fake(monkeypatch)

    out = create_issue.create_linked(
        "Slice two", "Slice 2 of QS-467", ["kind:feature", "target:factory", "scale:task"], 467, [471]
    )

    assert out["issue_number"] == 500
    assert out["url"] == "https://github.com/tmenguy/quiet-solar/issues/500"
    assert out["branch"] == "QS_500"
    assert out["title"] == "Slice two"
    assert _statuses(out) == [("parent", 467, "added"), ("blocked_by", 471, "added")]
    assert out["text"] == "updated"
    [create] = fake.select("create")
    assert create[create.index("--label") + 1] == "kind:feature,target:factory,scale:task"
    assert fake.issue(500).labels == ["kind:feature", "target:factory", "scale:task"]
    assert fake.issue(500).body.startswith("Slice 2 of QS-467\n\n")


def test_create_linked_without_labels_emits_no_label_flag(monkeypatch: pytest.MonkeyPatch) -> None:
    import create_issue

    fake = _linked_fake(monkeypatch)

    out = create_issue.create_linked("t", "b", [], None, [])

    assert out == {
        "issue_number": 500,
        "url": "https://github.com/tmenguy/quiet-solar/issues/500",
        "branch": "QS_500",
        "title": "t",
    }
    assert fake.calls == [["gh", "issue", "create", "--title", "t", "--body", "b"]]


def test_create_linked_returns_the_error_of_a_refused_create(monkeypatch: pytest.MonkeyPatch) -> None:
    import create_issue

    fake = _linked_fake(monkeypatch)
    fake.refuse = {"create"}

    out = create_issue.create_linked("t", "b", ["kind:feature"], 467, [471])

    assert out == {"error": "Failed to create issue", "detail": "gh: could not create issue"}
    assert fake.select("post") == []


def test_create_linked_lets_a_vanishing_gh_propagate(monkeypatch: pytest.MonkeyPatch) -> None:
    import create_issue

    fake = _linked_fake(monkeypatch)
    fake.explode = {"create"}

    with pytest.raises(OSError, match="gh vanished during create"):
        create_issue.create_linked("t", "b", [], 467, [])


def test_create_linked_keeps_the_text_copy_stderr_line(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    import create_issue

    fake = _linked_fake(monkeypatch)
    fake.refuse = {"read-again"}

    out = create_issue.create_linked("t", "b", [], 467, [])

    assert _statuses(out) == [("parent", 467, "added")]
    assert out["text"] == "failed"
    assert capsys.readouterr().err.startswith("issue #500: the text copy of its links could not be written: ")


def test_main_error_output_and_exit_code_are_unchanged(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    import create_issue
    import utils

    fake = _fake()
    fake.refuse = {"create"}
    monkeypatch.setattr(utils, "run", fake)
    monkeypatch.setattr("sys.argv", ["create_issue.py", "--title", "t", "--parent", "467"])
    with pytest.raises(SystemExit) as exc:
        create_issue.main()

    assert exc.value.code == 1
    expected = {"error": "Failed to create issue", "detail": "gh: could not create issue"}
    assert capsys.readouterr().out == json.dumps(expected, indent=2) + "\n"

"""Tests for ``scripts/qs/issue_links.py`` — native issue links and their text copy (QS-467).

Every test patches ``utils.run`` and only ``utils.run`` with the stateful
fake of :mod:`tests.qs._fake_github`, so every ``gh`` call the module
makes is seen, in order.
"""

from __future__ import annotations

import json
import subprocess
from typing import Any

import pytest

from tests.qs._fake_github import STDERR_422, FakeGitHub, flag_of

START = "<!-- qs-links:start -->"
END = "<!-- qs-links:end -->"
HEADER = "**Links** — kept by the pipeline; GitHub's own links are the truth."


def _block(*lines: str, eol: str = "\n") -> str:
    return eol.join([START, HEADER, *lines, END])


@pytest.fixture
def gh(monkeypatch: pytest.MonkeyPatch) -> FakeGitHub:
    import utils  # type: ignore[import-not-found]

    fake = FakeGitHub()
    monkeypatch.setattr(utils, "run", fake)
    return fake


def _main(capsys: pytest.CaptureFixture[str], argv: list[str]) -> tuple[int, dict[str, Any]]:
    import issue_links  # type: ignore[import-not-found]

    rc = issue_links.main(argv)
    return rc, json.loads(capsys.readouterr().out)


def _statuses(out: dict[str, Any]) -> list[tuple[str, int, str]]:
    return [(link["type"], link["target"], link["status"]) for link in out["links"]]


# ---------------------------------------------------------------------------
# AC-1 / AC-2 — reading
# ---------------------------------------------------------------------------


def test_show_reports_parent_and_blockers(gh: FakeGitHub, capsys: pytest.CaptureFixture[str]) -> None:
    gh.add(467, state="CLOSED")
    gh.add(471, state="OPEN")
    gh.add(
        470,
        title="What's next",
        labels=["kind:feature", "target:factory", "scale:task"],
        parent=467,
        blocked_by=[471, 467],
        body="hidden",
    )

    rc, out = _main(capsys, ["show", "--issue", "470"])

    assert rc == 0
    assert out == {
        "issue": 470,
        "title": "What's next",
        "labels": ["kind:feature", "target:factory", "scale:task"],
        "parent": {"number": 467, "state": "closed"},
        "blocked_by": [{"number": 467, "state": "closed"}, {"number": 471, "state": "open"}],
    }
    [read] = gh.select("read")
    assert flag_of(read, "number=") == "-F"
    assert "number=470" in read
    assert flag_of(read, "owner=") == "-F"
    assert flag_of(read, "name=") == "-F"


def test_show_without_links(gh: FakeGitHub, capsys: pytest.CaptureFixture[str]) -> None:
    gh.add(12, title="Plain")

    rc, out = _main(capsys, ["show", "--issue", "12"])

    assert rc == 0
    assert out["parent"] is None
    assert out["blocked_by"] == []
    assert len(gh.select("read")) == 1


_GOOD_NODE = {
    "number": 5,
    "title": "t",
    "body": "b",
    "labels": {"nodes": []},
    "parent": None,
    "blockedBy": {"nodes": []},
}


@pytest.mark.parametrize(
    ("refuse", "answer"),
    [
        pytest.param({"read"}, None, id="non-zero-exit"),
        pytest.param(set(), "not json", id="unparseable"),
        pytest.param(set(), json.dumps({"errors": [{"message": "Field 'blockedBy' doesn't exist"}]}), id="errors"),
        pytest.param(set(), json.dumps({"data": {"repository": {"issue": None}}}), id="null-issue"),
        pytest.param(
            set(), json.dumps({"data": {"repository": {"issue": {"number": 5, "title": "t"}}}}), id="missing-key"
        ),
        pytest.param(
            set(),
            json.dumps({"data": {"repository": {"issue": {**_GOOD_NODE, "parent": {"number": "x", "state": "OPEN"}}}}}),
            id="wrong-shape",
        ),
    ],
)
def test_read_links_unusable_answer_raises_link_error(gh: FakeGitHub, refuse: set[str], answer: str | None) -> None:
    import issue_links  # type: ignore[import-not-found]

    gh.refuse = refuse
    gh.read_answer = answer
    with pytest.raises(issue_links.LinkError):
        issue_links.read_links(5)


def test_read_links_null_body_is_empty(gh: FakeGitHub) -> None:
    import issue_links  # type: ignore[import-not-found]

    gh.read_answer = json.dumps(
        {
            "data": {
                "repository": {
                    "issue": {**_GOOD_NODE, "title": None, "body": None, "labels": None, "blockedBy": {"nodes": None}}
                }
            }
        }
    )

    links = issue_links.read_links(5)

    assert links["body"] == ""
    assert links["title"] == ""
    assert links["labels"] == []
    assert links["blocked_by"] == []


def test_read_links_passes_stdin_through(gh: FakeGitHub) -> None:
    import issue_links  # type: ignore[import-not-found]

    gh.add(5)
    issue_links.read_links(5, stdin=subprocess.DEVNULL)

    assert gh.stdins == [subprocess.DEVNULL]


def test_read_links_lets_a_subprocess_exception_propagate(monkeypatch: pytest.MonkeyPatch) -> None:
    import issue_links  # type: ignore[import-not-found]

    import utils  # type: ignore[import-not-found]

    def boom(cmd: list[str], **_kwargs: Any) -> subprocess.CompletedProcess[str]:
        raise FileNotFoundError("gh")

    monkeypatch.setattr(utils, "run", boom)
    with pytest.raises(FileNotFoundError):
        issue_links.read_links(5)


@pytest.mark.parametrize("cause", ["link-error", "no-gh"])
def test_show_failure_exits_1(
    monkeypatch: pytest.MonkeyPatch, gh: FakeGitHub, capsys: pytest.CaptureFixture[str], cause: str
) -> None:
    import utils  # type: ignore[import-not-found]

    if cause == "link-error":
        gh.refuse = {"read"}
    else:

        def boom(cmd: list[str], **_kwargs: Any) -> subprocess.CompletedProcess[str]:
            raise FileNotFoundError("gh")

        monkeypatch.setattr(utils, "run", boom)

    rc, out = _main(capsys, ["show", "--issue", "5"])

    assert rc == 1
    assert set(out) == {"error", "detail"}


# ---------------------------------------------------------------------------
# AC-3 / AC-4 — writing the links
# ---------------------------------------------------------------------------


def test_add_posts_only_missing_links(gh: FakeGitHub, capsys: pytest.CaptureFixture[str]) -> None:
    gh.add(467)
    gh.add(471)
    gh.add(470, blocked_by=[471])

    rc, out = _main(capsys, ["add", "--issue", "470", "--parent", "467", "--blocked-by", "471,467"])

    assert rc == 0
    assert _statuses(out) == [("parent", 467, "added"), ("blocked_by", 471, "already"), ("blocked_by", 467, "added")]
    posts = gh.select("post")
    assert len(posts) == 2
    parent_post, blocker_post = posts
    # The child's own REST id goes to the parent's sub_issues route.
    assert parent_post[4] == "repos/{owner}/{repo}/issues/467/sub_issues"
    assert f"sub_issue_id={gh.issue(470).rest_id}" in parent_post
    assert flag_of(parent_post, "sub_issue_id=") == "-F"
    # The blocker's REST id goes to the issue's blocked_by route.
    assert blocker_post[4] == "repos/{owner}/{repo}/issues/470/dependencies/blocked_by"
    assert f"issue_id={gh.issue(467).rest_id}" in blocker_post
    assert flag_of(blocker_post, "issue_id=") == "-F"
    assert gh.parent_of(470) == 467
    assert sorted(gh.blockers_of(470)) == [467, 471]


def test_add_with_every_link_present_posts_nothing(gh: FakeGitHub, capsys: pytest.CaptureFixture[str]) -> None:
    gh.add(467)
    gh.add(470, parent=467, blocked_by=[467], body=_block("- Born from: #467", "- Blocked by: #467"))

    rc, out = _main(capsys, ["add", "--issue", "470", "--parent", "467", "--blocked-by", "467"])

    assert rc == 0
    assert _statuses(out) == [("parent", 467, "already"), ("blocked_by", 467, "already")]
    assert out["text"] == "unchanged"
    assert gh.select("post") == []
    assert gh.select("id") == []
    assert gh.select("patch") == []


def test_add_links_a_repeated_blocker_once(gh: FakeGitHub, capsys: pytest.CaptureFixture[str]) -> None:
    gh.add(10)
    gh.add(11)

    rc, out = _main(capsys, ["add", "--issue", "10", "--blocked-by", "11,11"])

    assert rc == 0
    assert _statuses(out) == [("blocked_by", 11, "added")]
    assert len(gh.select("post")) == 1


def test_add_refused_post_found_on_reread_is_already(gh: FakeGitHub, capsys: pytest.CaptureFixture[str]) -> None:
    gh.add(10)
    gh.add(11)
    gh.link_unseen(10, parent=11, blocker=11)
    gh.lagging = 1  # the first read misses both links; GitHub refuses the POSTs

    rc, out = _main(capsys, ["add", "--issue", "10", "--parent", "11", "--blocked-by", "11"])

    assert rc == 0
    assert _statuses(out) == [("parent", 11, "already"), ("blocked_by", 11, "already")]
    assert len(gh.select("post")) == 2


def test_add_continues_after_a_failed_post(gh: FakeGitHub, capsys: pytest.CaptureFixture[str]) -> None:
    gh.add(10)
    gh.add(11)
    gh.add(12)
    gh.refuse = {"post-parent"}

    rc, out = _main(capsys, ["add", "--issue", "10", "--parent", "11", "--blocked-by", "12"])

    assert rc == 1
    assert _statuses(out) == [("parent", 11, "failed"), ("blocked_by", 12, "added")]
    assert out["links"][0]["detail"] == STDERR_422


def test_add_failed_post_whose_reread_fails_is_failed(gh: FakeGitHub, capsys: pytest.CaptureFixture[str]) -> None:
    gh.add(10)
    gh.add(11)
    gh.refuse = {"post-parent", "read-again"}

    rc, out = _main(capsys, ["add", "--issue", "10", "--parent", "11"])

    assert rc == 1
    assert _statuses(out) == [("parent", 11, "failed")]
    assert out["links"][0]["detail"] == STDERR_422
    assert out["text"] == "failed"


def test_add_id_lookup_failure_fails_only_that_link(gh: FakeGitHub, capsys: pytest.CaptureFixture[str]) -> None:
    gh.add(10)
    gh.add(11)
    gh.add(12)
    gh.refuse = {"id:12"}

    rc, out = _main(capsys, ["add", "--issue", "10", "--parent", "11", "--blocked-by", "12"])

    assert rc == 1
    assert _statuses(out) == [("parent", 11, "added"), ("blocked_by", 12, "failed")]
    assert out["links"][1]["detail"] == "gh: Not Found (HTTP 404)"


def test_add_refuses_a_second_parent(gh: FakeGitHub, capsys: pytest.CaptureFixture[str]) -> None:
    gh.add(9)
    gh.add(11)
    gh.add(12)
    gh.add(10, parent=9)

    rc, out = _main(capsys, ["add", "--issue", "10", "--parent", "11", "--blocked-by", "12"])

    assert rc == 1
    assert _statuses(out) == [("parent", 11, "failed"), ("blocked_by", 12, "added")]
    assert out["links"][0]["detail"] == "already a sub-issue of #9"
    assert gh.parent_of(10) == 9
    assert all("sub_issues" not in cmd[4] for cmd in gh.select("post"))


@pytest.mark.parametrize(
    "argv",
    [
        pytest.param(["--issue", "10"], id="no-flag"),
        pytest.param(["--issue", "10", "--parent", "x"], id="non-integer"),
        pytest.param(["--issue", "10", "--blocked-by", "0"], id="zero"),
        pytest.param(["--issue", "10", "--parent", "10"], id="self-parent"),
        pytest.param(["--issue", "10", "--blocked-by", "11,10"], id="self-blocker"),
    ],
)
def test_add_refuses_bad_arguments(gh: FakeGitHub, argv: list[str]) -> None:
    import issue_links  # type: ignore[import-not-found]

    with pytest.raises(SystemExit) as exc:
        issue_links.main(["add", *argv])

    assert exc.value.code == 2
    assert gh.calls == []


@pytest.mark.parametrize("cause", ["link-error", "no-gh"])
def test_add_with_unreadable_links_writes_nothing(
    monkeypatch: pytest.MonkeyPatch, gh: FakeGitHub, capsys: pytest.CaptureFixture[str], cause: str
) -> None:
    import utils  # type: ignore[import-not-found]

    if cause == "link-error":
        gh.refuse = {"read"}
    else:

        def boom(cmd: list[str], **_kwargs: Any) -> subprocess.CompletedProcess[str]:
            raise FileNotFoundError("gh")

        monkeypatch.setattr(utils, "run", boom)

    rc, out = _main(capsys, ["add", "--issue", "10", "--parent", "11"])

    assert rc == 1
    assert set(out) == {"error", "detail"}
    assert gh.select("post") == []
    assert gh.select("patch") == []


# ---------------------------------------------------------------------------
# AC-15 — the text copy
# ---------------------------------------------------------------------------


def test_add_writes_the_text_copy(gh: FakeGitHub, capsys: pytest.CaptureFixture[str]) -> None:
    gh.add(467)
    gh.add(471)
    gh.add(470, body="Follow-up of QS-467\n\n## Why this exists\n\n`$x` @me\n")

    rc, out = _main(capsys, ["add", "--issue", "470", "--parent", "467", "--blocked-by", "471,467"])

    assert rc == 0
    assert out["text"] == "updated"
    [patch] = gh.select("patch")
    assert flag_of(patch, "body=") == "-f"
    assert patch.index("-X") < patch.index("-f")
    assert gh.issue(470).body == (
        "Follow-up of QS-467\n\n## Why this exists\n\n`$x` @me\n\n"
        + _block("- Born from: #467", "- Blocked by: #467, #471")
    )
    # The PATCH comes after the POSTs.
    families = [c for c in (cmd[3] if cmd[2] == "-X" else None for cmd in gh.calls) if c]
    assert families == ["POST", "POST", "POST", "PATCH"]


def test_text_copy_is_written_after_a_failed_link(gh: FakeGitHub, capsys: pytest.CaptureFixture[str]) -> None:
    gh.add(10, body="text")
    gh.add(11)
    gh.add(12)
    gh.refuse = {"post-blocker:12"}

    rc, out = _main(capsys, ["add", "--issue", "10", "--parent", "11", "--blocked-by", "12"])

    assert rc == 1
    assert out["text"] == "updated"
    assert gh.issue(10).body == "text\n\n" + _block("- Born from: #11")


def test_text_copy_includes_links_a_lagging_read_misses(gh: FakeGitHub, capsys: pytest.CaptureFixture[str]) -> None:
    gh.add(10, body="text")
    gh.add(11)
    gh.add(12)
    gh.lagging = 2  # the read made for the text copy does not show the new links yet

    rc, out = _main(capsys, ["add", "--issue", "10", "--parent", "11", "--blocked-by", "12"])

    assert rc == 0
    assert len(gh.select("read")) == 2
    assert out["text"] == "updated"
    assert gh.issue(10).body == "text\n\n" + _block("- Born from: #11", "- Blocked by: #12")


def test_text_copy_replaces_an_existing_block_in_place(gh: FakeGitHub, capsys: pytest.CaptureFixture[str]) -> None:
    gh.add(11)
    gh.add(12)
    body = "intro\n\n" + _block("- Born from: #11") + "\n\ntrailer kept\n"
    gh.add(10, parent=11, body=body)

    rc, out = _main(capsys, ["add", "--issue", "10", "--blocked-by", "12"])

    assert rc == 0
    assert out["text"] == "updated"
    assert gh.issue(10).body == "intro\n\n" + _block("- Born from: #11", "- Blocked by: #12") + "\n\ntrailer kept\n"


def test_text_copy_on_an_empty_body(gh: FakeGitHub, capsys: pytest.CaptureFixture[str]) -> None:
    gh.add(10)
    gh.add(11)

    rc, out = _main(capsys, ["add", "--issue", "10", "--parent", "11"])

    assert rc == 0
    assert gh.issue(10).body == _block("- Born from: #11")


@pytest.mark.parametrize("eol", ["\n", "\r\n"], ids=["lf", "crlf"])
def test_text_copy_in_line_is_not_rewritten(gh: FakeGitHub, capsys: pytest.CaptureFixture[str], eol: str) -> None:
    gh.add(11)
    body = f"intro{eol}{eol}" + _block("- Born from: #11", eol=eol) + f"{eol}"
    gh.add(10, parent=11, body=body)

    rc, out = _main(capsys, ["add", "--issue", "10", "--parent", "11"])

    assert rc == 0
    assert out["text"] == "unchanged"
    assert gh.select("patch") == []
    assert gh.issue(10).body == body


def test_crlf_body_gets_a_crlf_block_and_keeps_its_text(gh: FakeGitHub, capsys: pytest.CaptureFixture[str]) -> None:
    gh.add(11)
    gh.add(10, body="intro\r\nline two\r\n")

    rc, out = _main(capsys, ["add", "--issue", "10", "--parent", "11"])

    assert rc == 0
    assert gh.issue(10).body == "intro\r\nline two\r\n\r\n" + _block("- Born from: #11", eol="\r\n")


def test_marker_in_a_code_fence_is_not_the_block(gh: FakeGitHub, capsys: pytest.CaptureFixture[str]) -> None:
    import issue_links  # type: ignore[import-not-found]

    gh.add(11)
    quoted = "The format:\n\n```text\n" + _block("- Born from: #99") + "\n```\n"
    gh.add(10, body=quoted)

    assert issue_links.parse_links_block(quoted) is None
    rc, out = _main(capsys, ["add", "--issue", "10", "--parent", "11"])

    assert rc == 0
    assert out["text"] == "updated"
    assert gh.issue(10).body == quoted + "\n" + _block("- Born from: #11")


@pytest.mark.parametrize(
    "body",
    [
        pytest.param(f"intro\n{START}\n- Born from: #11\n", id="no-end"),
        pytest.param(f"intro\n- Born from: #11\n{END}\n", id="no-start"),
        pytest.param(_block("- Born from: someone"), id="unreadable-line"),
        pytest.param(_block("- Blocked by: nothing"), id="unreadable-blockers"),
    ],
)
def test_broken_block_is_not_rewritten(gh: FakeGitHub, capsys: pytest.CaptureFixture[str], body: str) -> None:
    import issue_links  # type: ignore[import-not-found]

    gh.add(11)
    gh.add(10, body=body)

    assert issue_links.parse_links_block(body) is None
    rc, out = _main(capsys, ["add", "--issue", "10", "--parent", "11"])

    assert rc == 1
    assert _statuses(out) == [("parent", 11, "added")]
    assert out["text"] == "failed"
    assert gh.select("patch") == []
    assert gh.issue(10).body == body


@pytest.mark.parametrize("cause", ["refused-write", "unreadable-read"])
def test_text_failure_keeps_the_link_results(gh: FakeGitHub, capsys: pytest.CaptureFixture[str], cause: str) -> None:
    gh.add(10)
    gh.add(11)
    gh.refuse = {"patch"} if cause == "refused-write" else {"read-again"}

    rc, out = _main(capsys, ["add", "--issue", "10", "--parent", "11"])

    assert rc == 1
    assert _statuses(out) == [("parent", 11, "added")]
    assert out["text"] == "failed"


def test_sync_rewrites_from_the_native_links(gh: FakeGitHub, capsys: pytest.CaptureFixture[str]) -> None:
    gh.add(11)
    gh.add(12, state="CLOSED")
    gh.add(10, parent=11, blocked_by=[12], body="intro\n\n" + _block("- Born from: #99"))

    rc, out = _main(capsys, ["sync", "--issue", "10"])

    assert rc == 0
    assert out == {"issue": 10, "links": [], "text": "updated"}
    assert gh.select("post") == []
    assert gh.issue(10).body == "intro\n\n" + _block("- Born from: #11", "- Blocked by: #12")


def test_sync_in_line_is_unchanged(gh: FakeGitHub, capsys: pytest.CaptureFixture[str]) -> None:
    gh.add(10, body="no links here")

    rc, out = _main(capsys, ["sync", "--issue", "10"])

    assert rc == 0
    assert out["text"] == "unchanged"
    assert gh.select("patch") == []


def test_sync_removes_the_block_of_an_unlinked_issue(gh: FakeGitHub, capsys: pytest.CaptureFixture[str]) -> None:
    gh.add(10, body="intro\n\n" + _block("- Born from: #11") + "\n")

    rc, out = _main(capsys, ["sync", "--issue", "10"])

    assert rc == 0
    assert out["text"] == "updated"
    assert gh.issue(10).body == "intro"


@pytest.mark.parametrize("cause", ["refused-write", "unreadable-links"])
def test_sync_failures_exit_1(gh: FakeGitHub, capsys: pytest.CaptureFixture[str], cause: str) -> None:
    gh.add(11)
    gh.add(10, parent=11)
    gh.refuse = {"patch"} if cause == "refused-write" else {"read"}

    rc, out = _main(capsys, ["sync", "--issue", "10"])

    assert rc == 1
    if cause == "refused-write":
        assert out == {"issue": 10, "links": [], "text": "failed"}
    else:
        assert set(out) == {"error", "detail"}


def test_parse_links_block_round_trip() -> None:
    import issue_links  # type: ignore[import-not-found]

    body = "intro\r\n\r\n" + _block("- Born from: #467", "- Blocked by: #471, #470", eol="\r\n")
    assert issue_links.parse_links_block(body) == {"parent": 467, "blocked_by": [470, 471]}
    assert issue_links.parse_links_block(_block("- Blocked by: #3")) == {"parent": None, "blocked_by": [3]}
    # The last complete block is the block.
    two = _block("- Born from: #1") + "\n\n" + _block("- Born from: #2")
    assert issue_links.parse_links_block(two) == {"parent": 2, "blocked_by": []}


@pytest.mark.parametrize(
    "body",
    [
        pytest.param("", id="empty"),
        pytest.param("no block at all", id="no-block"),
        pytest.param(f"{START}\n- Born from: #1\n", id="broken"),
        pytest.param(f"{END}\n" + _block("- Born from: #1"), id="end-before-start"),
    ],
)
def test_parse_links_block_without_or_with_a_broken_block(body: str) -> None:
    import issue_links  # type: ignore[import-not-found]

    assert issue_links.parse_links_block(body) is None


@pytest.mark.parametrize(
    ("body", "status"),
    [
        pytest.param("plain", "none", id="none"),
        pytest.param(_block("- Born from: #1"), "ok", id="ok"),
        pytest.param(f"{START}\n", "broken", id="broken"),
        pytest.param("```\n" + START + "\n```", "none", id="fenced"),
    ],
)
def test_links_block_status(body: str, status: str) -> None:
    import issue_links  # type: ignore[import-not-found]

    assert issue_links.links_block_status(body) == status

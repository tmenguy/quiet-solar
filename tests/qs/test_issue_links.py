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
    "repository": {"nameWithOwner": "tmenguy/quiet-solar"},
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


# ---------------------------------------------------------------------------
# Review round 1 (PR #474)
# ---------------------------------------------------------------------------


def test_unclosed_fence_is_closed_before_the_block(gh: FakeGitHub, capsys: pytest.CaptureFixture[str]) -> None:
    """F-002: an unclosed fence runs to the end of the body (CommonMark); the
    block is appended after a closing fence, and a second sync finds it."""
    import issue_links  # type: ignore[import-not-found]

    gh.add(11)
    gh.add(10, body="log:\n````text\ntruncated output\n")

    rc, out = _main(capsys, ["add", "--issue", "10", "--parent", "11"])

    assert rc == 0
    assert gh.issue(10).body == "log:\n````text\ntruncated output\n````\n\n" + _block("- Born from: #11")
    assert issue_links.links_block_status(gh.issue(10).body) == "ok"
    rc, out = _main(capsys, ["sync", "--issue", "10"])
    assert out["text"] == "unchanged"
    assert gh.issue(10).body.count(START) == 1


@pytest.mark.parametrize(
    "prefix",
    [
        pytest.param("```x = 1``` is the call\n\n", id="inline-code-is-not-a-fence"),
        pytest.param("```\n```python\nquoted\n```\n\n", id="info-string-does-not-close"),
        pytest.param(
            "````md\n```\n<!-- qs-links:start -->\n- Born from: #1\n<!-- qs-links:end -->\n```\n````\n\n",
            id="longer-fence-holds-a-shorter-one",
        ),
        pytest.param(
            "Example:\n\n    <!-- qs-links:start -->\n    - Born from: #1\n    <!-- qs-links:end -->\n\n",
            id="indented-code-block",
        ),
    ],
)
def test_fences_follow_commonmark(prefix: str) -> None:
    """F-002 / F-004: only the real block, outside every code block, is read."""
    import issue_links  # type: ignore[import-not-found]

    body = prefix + _block("- Born from: #7")
    assert issue_links.links_block_status(body) == "ok"
    assert issue_links.parse_links_block(body) == {"parent": 7, "blocked_by": []}
    assert issue_links.parse_links_block(prefix) is None


def test_a_vanishing_gh_fails_only_its_link(gh: FakeGitHub, capsys: pytest.CaptureFixture[str]) -> None:
    """F-005: an OSError in the middle of the run fails that link only; the
    link already added is reported and written to the text copy."""
    gh.add(10)
    gh.add(11)
    gh.add(12)
    gh.explode = {"post-blocker:12"}

    rc, out = _main(capsys, ["add", "--issue", "10", "--parent", "11", "--blocked-by", "12"])

    assert rc == 1
    assert _statuses(out) == [("parent", 11, "added"), ("blocked_by", 12, "failed")]
    assert "gh vanished" in out["links"][1]["detail"]
    assert out["text"] == "updated"
    assert "- Born from: #11" in gh.issue(10).body


def test_a_vanishing_gh_on_the_reread_fails_only_its_link(gh: FakeGitHub, capsys: pytest.CaptureFixture[str]) -> None:
    gh.add(10)
    gh.add(11)
    gh.add(12)
    gh.refuse = {"post-blocker:12"}
    gh.explode = {"read-again"}

    rc, out = _main(capsys, ["add", "--issue", "10", "--parent", "11", "--blocked-by", "12"])

    assert rc == 1
    assert _statuses(out) == [("parent", 11, "added"), ("blocked_by", 12, "failed")]
    assert out["links"][1]["detail"] == STDERR_422


def test_block_lines_are_read_case_insensitively() -> None:
    """F-008: a hand-edited case never makes a blocker disappear."""
    import issue_links  # type: ignore[import-not-found]

    body = f"{START}\n- BORN FROM: #3\n- blocked by: #9, #4\n{END}"
    assert issue_links.parse_links_block(body) == {"parent": 3, "blocked_by": [4, 9]}
    assert issue_links.links_block_status(f"{START}\n- blocked by: nobody\n{END}") == "broken"


def test_links_to_other_repositories_are_left_out(gh: FakeGitHub, capsys: pytest.CaptureFixture[str]) -> None:
    """F-009: a parent or blocker in another repository, or one the token
    cannot see, is not a link of this pipeline."""
    gh.add(900, repo="home-assistant/core")
    gh.add(901, repo="home-assistant/core")
    gh.add(12)
    gh.add(10, parent=900, blocked_by=[901, 12])
    gh.null_blocker = True

    rc, out = _main(capsys, ["show", "--issue", "10"])
    assert rc == 0
    assert out["parent"] is None
    assert out["blocked_by"] == [{"number": 12, "state": "open"}]

    rc, out = _main(capsys, ["sync", "--issue", "10"])
    assert out["text"] == "updated"
    assert gh.issue(10).body == _block("- Blocked by: #12")


def test_end_marker_followed_by_a_unicode_separator_is_never_glued(
    gh: FakeGitHub, capsys: pytest.CaptureFixture[str]
) -> None:
    """F-010: lines end at ``\\n`` only; a text glued to the end marker by a
    U+2028 makes the block broken — it is not rewritten into a worse one."""
    import issue_links  # type: ignore[import-not-found]

    body = f"x\n{START}\n- Born from: #1\n{END} tail\n"
    gh.add(1)
    gh.add(10, parent=2, body=body)
    gh.add(2)

    assert issue_links.links_block_status(body) == "broken"
    rc, out = _main(capsys, ["sync", "--issue", "10"])
    assert out["text"] == "failed"
    assert gh.issue(10).body == body


def test_other_separators_outside_the_block_are_kept(gh: FakeGitHub, capsys: pytest.CaptureFixture[str]) -> None:
    gh.add(11)
    gh.add(10, body="page one\x0cpage two same paragraph\n")

    rc, out = _main(capsys, ["add", "--issue", "10", "--parent", "11"])

    assert rc == 0
    assert gh.issue(10).body == "page one\x0cpage two same paragraph\n\n" + _block("- Born from: #11")


def test_body_edited_during_sync_is_not_overwritten(gh: FakeGitHub, capsys: pytest.CaptureFixture[str]) -> None:
    """F-011: the body is read again right before the write; an edit made
    in between wins, and the text copy is reported failed."""
    gh.add(11)
    gh.add(10, body="original")
    gh.concurrent_edit = "edited in the web UI"

    rc, out = _main(capsys, ["add", "--issue", "10", "--parent", "11"])

    assert rc == 1
    assert _statuses(out) == [("parent", 11, "added")]
    assert out["text"] == "failed"
    assert gh.select("patch") == []
    assert gh.issue(10).body == "edited in the web UI"


@pytest.mark.parametrize("how", ["refuse", "explode"])
def test_unreadable_body_before_the_write_fails_the_text(
    gh: FakeGitHub, capsys: pytest.CaptureFixture[str], how: str
) -> None:
    gh.add(11)
    gh.add(10, body="original")
    setattr(gh, how, {"body"})

    rc, out = _main(capsys, ["add", "--issue", "10", "--parent", "11"])

    assert rc == 1
    assert out["text"] == "failed"
    assert gh.select("patch") == []


def test_a_write_reads_the_body_once_more_before_it(gh: FakeGitHub, capsys: pytest.CaptureFixture[str]) -> None:
    gh.add(11)
    gh.add(10, body="original")

    _main(capsys, ["add", "--issue", "10", "--parent", "11"])

    assert len(gh.select("body")) == 1
    order = [cmd for cmd in gh.calls if cmd[:2] == ["gh", "api"] and cmd[2] != "graphql"]
    assert len(order[-2]) == 3  # the REST read …
    assert order[-1][3] == "PATCH"  # … right before the PATCH


# ---------------------------------------------------------------------------
# Review round 2 (PR #474)
# ---------------------------------------------------------------------------


def test_a_fence_opened_on_a_list_marker_line_is_seen() -> None:
    """F-019: ``- ```` opens a fence inside the list item; its closing fence
    is not read as a new opening one."""
    import issue_links  # type: ignore[import-not-found]

    body = "- Example:\n- ```\n  foo\n  ```\n\nText\n\n" + _block("- Born from: #5")
    assert issue_links.parse_links_block(body) == {"parent": 5, "blocked_by": []}
    numbered = "1. ```\n   foo\n   ```\n\n" + _block("- Born from: #6")
    assert issue_links.parse_links_block(numbered) == {"parent": 6, "blocked_by": []}


def test_a_fence_left_open_in_a_list_item_ends_with_the_item(
    gh: FakeGitHub, capsys: pytest.CaptureFixture[str]
) -> None:
    """F-020: no stray closing fence is appended — the item, and its fence,
    already ended (CommonMark)."""
    import issue_links  # type: ignore[import-not-found]

    gh.add(5)
    gh.add(10, body="- step\n  ```\n  code\n\nParagraph\n")

    rc, out = _main(capsys, ["add", "--issue", "10", "--parent", "5"])

    assert rc == 0
    assert gh.issue(10).body == "- step\n  ```\n  code\n\nParagraph\n\n" + _block("- Born from: #5")
    assert issue_links.links_block_status(gh.issue(10).body) == "ok"


def test_errors_on_links_the_token_cannot_see_are_ignored(gh: FakeGitHub, capsys: pytest.CaptureFixture[str]) -> None:
    """F-022: GitHub answers an invisible linked issue with a null node and
    an ``errors`` entry pointing at it; the rest of the answer is used."""
    node = {
        **_GOOD_NODE,
        "parent": None,
        "blockedBy": {"nodes": [None, {"number": 3, "state": "OPEN", "repository": _GOOD_NODE["repository"]}]},
    }
    gh.read_answer = json.dumps(
        {
            "data": {"repository": {"issue": node}},
            "errors": [
                {"type": "FORBIDDEN", "path": ["repository", "issue", "blockedBy", "nodes", 0], "message": "no access"},
                {"type": "NOT_FOUND", "path": ["repository", "issue", "parent"], "message": "no access"},
            ],
        }
    )

    rc, out = _main(capsys, ["show", "--issue", "5"])

    assert rc == 0
    assert out["parent"] is None
    assert out["blocked_by"] == [{"number": 3, "state": "open"}]


def test_an_error_elsewhere_in_the_answer_is_still_fatal(gh: FakeGitHub) -> None:
    import issue_links  # type: ignore[import-not-found]

    gh.read_answer = json.dumps(
        {
            "data": {"repository": {"issue": _GOOD_NODE}},
            "errors": [{"type": "FORBIDDEN", "path": ["repository", "issue", "body"], "message": "no"}],
        }
    )
    with pytest.raises(issue_links.LinkError):
        issue_links.read_links(5)


def test_repeated_blocked_by_flags_accumulate(gh: FakeGitHub, capsys: pytest.CaptureFixture[str]) -> None:
    """F-023: ``--blocked-by 3 --blocked-by 4`` links both."""
    gh.add(9)
    gh.add(3)
    gh.add(4)

    rc, out = _main(capsys, ["add", "--issue", "9", "--blocked-by", "3", "--blocked-by", "4,3"])

    assert rc == 0
    assert _statuses(out) == [("blocked_by", 3, "added"), ("blocked_by", 4, "added")]


@pytest.mark.parametrize("indent", [1, 2, 3])
def test_a_marker_indented_up_to_3_spaces_is_the_marker(indent: int) -> None:
    """F-030: only 4 spaces make indented code."""
    import issue_links  # type: ignore[import-not-found]

    pad = " " * indent
    body = f"{pad}{START}\n{HEADER}\n- Born from: #8\n{pad}{END}\n"
    assert issue_links.parse_links_block(body) == {"parent": 8, "blocked_by": []}


def test_a_tilde_fence_hides_a_quoted_block() -> None:
    import issue_links  # type: ignore[import-not-found]

    quoted = "~~~\n" + _block("- Born from: #1") + "\n```\n~~~\n\n"
    assert issue_links.parse_links_block(quoted) is None
    assert issue_links.parse_links_block(quoted + _block("- Born from: #2")) == {"parent": 2, "blocked_by": []}


def test_a_vanishing_gh_on_an_id_lookup_fails_only_its_link(gh: FakeGitHub, capsys: pytest.CaptureFixture[str]) -> None:
    gh.add(10)
    gh.add(11)
    gh.add(12)
    gh.explode = {"id:12"}

    rc, out = _main(capsys, ["add", "--issue", "10", "--parent", "11", "--blocked-by", "12"])

    assert rc == 1
    assert _statuses(out) == [("parent", 11, "added"), ("blocked_by", 12, "failed")]
    assert "gh vanished" in out["links"][1]["detail"]


# ---------------------------------------------------------------------------
# Review round 3 (PR #474)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("path", "blocked_by"),
    [
        pytest.param(["repository", "issue", "blockedBy"], None, id="the-whole-connection"),
        pytest.param(["repository", "issue", "blockedBy", "nodes"], {"nodes": None}, id="the-node-list"),
    ],
)
def test_an_error_on_the_whole_blocker_list_is_fatal(gh: FakeGitHub, path: list[str], blocked_by: Any) -> None:
    """F-032: only an error on one node means "a blocker the token cannot
    see"; an error on the list itself never reads as "no blockers"."""
    import issue_links  # type: ignore[import-not-found]

    gh.read_answer = json.dumps(
        {
            "data": {"repository": {"issue": {**_GOOD_NODE, "blockedBy": blocked_by}}},
            "errors": [{"type": "SERVICE_UNAVAILABLE", "path": path, "message": "timeout"}],
        }
    )
    with pytest.raises(issue_links.LinkError):
        issue_links.read_links(5)


@pytest.mark.parametrize(
    ("body", "parent"),
    [
        pytest.param(_block("- Born from: #467"), {"number": 467, "state": "unknown"}, id="text-copy-has-it"),
        pytest.param("no block", None, id="no-text-copy"),
        pytest.param(f"{START}\n- Born from: #467\n", None, id="broken-text-copy"),
    ],
)
def test_a_parent_answered_with_an_error_comes_from_the_text_copy(
    gh: FakeGitHub, capsys: pytest.CaptureFixture[str], body: str, parent: dict[str, Any] | None
) -> None:
    """F-033: a null parent with an error on it is a transient failure or an
    issue the token cannot see; the issue's own text copy (same answer)
    tells — the pipeline only writes links it can see."""
    gh.read_answer = json.dumps(
        {
            "data": {"repository": {"issue": {**_GOOD_NODE, "body": body, "parent": None}}},
            "errors": [{"type": "INTERNAL", "path": ["repository", "issue", "parent"], "message": "boom"}],
        }
    )

    rc, out = _main(capsys, ["show", "--issue", "5"])

    assert rc == 0
    assert out["parent"] == parent


def test_a_parent_from_the_text_copy_is_not_reposted(gh: FakeGitHub, capsys: pytest.CaptureFixture[str]) -> None:
    """F-033: the parent kept from the text copy counts as present."""
    gh.read_answer = json.dumps(
        {
            "data": {"repository": {"issue": {**_GOOD_NODE, "body": _block("- Born from: #467"), "parent": None}}},
            "errors": [{"type": "INTERNAL", "path": ["repository", "issue", "parent"], "message": "boom"}],
        }
    )

    rc, out = _main(capsys, ["add", "--issue", "5", "--parent", "467"])

    assert _statuses(out) == [("parent", 467, "already")]
    assert gh.select("post") == []
    assert gh.select("patch") == []


# ---------------------------------------------------------------------------
# Review round 4 (PR #474)
# ---------------------------------------------------------------------------


def _null_blocker_answer(body: str) -> str:
    """A blocker list holding #3 and one null node, with its errors entry."""
    repo = _GOOD_NODE["repository"]
    node = {
        **_GOOD_NODE,
        "body": body,
        "blockedBy": {"nodes": [{"number": 3, "state": "OPEN", "repository": repo}, None]},
    }
    return json.dumps(
        {
            "data": {"repository": {"issue": node}},
            "errors": [{"type": "INTERNAL", "path": ["repository", "issue", "blockedBy", "nodes", 1], "message": "x"}],
        }
    )


@pytest.mark.parametrize(
    ("body", "blocked_by"),
    [
        pytest.param(
            _block("- Blocked by: #3, #12"),
            [{"number": 3, "state": "open"}, {"number": 12, "state": "unknown"}],
            id="text-copy-names-it",
        ),
        pytest.param("no block", [{"number": 3, "state": "open"}], id="no-text-copy"),
    ],
)
def test_a_blocker_answered_with_an_error_comes_from_the_text_copy(
    gh: FakeGitHub, capsys: pytest.CaptureFixture[str], body: str, blocked_by: list[dict[str, Any]]
) -> None:
    """F-039: like the parent (F-033) — a transient failure keeps the
    blocker the pipeline wrote; a hidden issue, never written, stays out."""
    gh.read_answer = _null_blocker_answer(body)

    rc, out = _main(capsys, ["show", "--issue", "5"])

    assert rc == 0
    assert out["blocked_by"] == blocked_by


def test_a_blocker_from_the_text_copy_is_not_reposted(gh: FakeGitHub, capsys: pytest.CaptureFixture[str]) -> None:
    gh.read_answer = _null_blocker_answer(_block("- Blocked by: #3, #12"))

    rc, out = _main(capsys, ["add", "--issue", "5", "--blocked-by", "12"])

    assert _statuses(out) == [("blocked_by", 12, "already")]
    assert gh.select("post") == []

"""Tests for ``SPHarness/scripts/issue_links.py`` — native issue links.

Every test patches ``utils.run`` and only ``utils.run`` with the stateful
fake of :mod:`SPHarness.tests._fake_github`, so every ``gh`` call the module
makes is seen, in order.
"""

from __future__ import annotations

import json
import subprocess
from typing import Any

import pytest

from SPHarness.tests._fake_github import STDERR_422, FakeGitHub, flag_of

START = "<!-- qs-links:start -->"
END = "<!-- qs-links:end -->"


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


def _read(issue: int) -> dict[str, Any]:
    """The issue's links as :func:`issue_links.read_links` returns them, without the body."""
    import issue_links  # type: ignore[import-not-found]

    links = issue_links.read_links(issue)
    links.pop("body")
    return links


def _statuses(out: dict[str, Any]) -> list[tuple[str, int, str]]:
    return [(link["type"], link["target"], link["status"]) for link in out["links"]]


# ---------------------------------------------------------------------------
# AC-1 / AC-2 — reading
# ---------------------------------------------------------------------------


def test_read_reports_parent_and_blockers(gh: FakeGitHub, capsys: pytest.CaptureFixture[str]) -> None:
    gh.add(467, title="Native links", state="CLOSED")
    gh.add(471, title="Follow-ups", state="OPEN")
    gh.add(
        470,
        title="What's next",
        labels=["kind:feature", "target:factory"],
        parent=467,
        blocked_by=[471, 467],
        body="hidden",
    )

    out = _read(470)

    assert out == {
        "issue": 470,
        "title": "What's next",
        "labels": ["kind:feature", "target:factory"],
        "parent": {"number": 467, "state": "closed"},
        "blocked_by": [
            {
                "number": 467,
                "title": "Native links",
                "state": "closed",
                "state_reason": "completed",
                "closed_at": "2026-01-02T00:00:00Z",
            },
            {"number": 471, "title": "Follow-ups", "state": "open", "state_reason": "", "closed_at": None},
        ],
    }
    [read] = gh.select("read")
    assert flag_of(read, "number=") == "-F"
    assert "number=470" in read
    assert flag_of(read, "owner=") == "-F"
    assert flag_of(read, "name=") == "-F"


def test_read_without_links(gh: FakeGitHub, capsys: pytest.CaptureFixture[str]) -> None:
    gh.add(12, title="Plain")

    out = _read(12)

    assert out["parent"] is None
    assert out["blocked_by"] == []
    assert len(gh.select("read")) == 1


def _blocker_node(number: int, state: str = "OPEN", reason: str | None = None, **extra: Any) -> dict[str, Any]:
    """A raw GraphQL blocker node, as GitHub sends it (raw casing)."""
    return {
        "number": number,
        "title": f"Blocker {number}",
        "state": state,
        "stateReason": reason,
        "closedAt": None,
        "repository": {"nameWithOwner": "tmenguy/quiet-solar"},
        **extra,
    }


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
    # The links are GitHub's own: the issue's body is neither read again nor written.
    assert set(out) == {"issue", "links"}
    assert gh.select("body") == []
    assert gh.select("patch") == []


def test_add_with_every_link_present_posts_nothing(gh: FakeGitHub, capsys: pytest.CaptureFixture[str]) -> None:
    gh.add(467)
    gh.add(470, parent=467, blocked_by=[467])

    rc, out = _main(capsys, ["add", "--issue", "470", "--parent", "467", "--blocked-by", "467"])

    assert rc == 0
    assert _statuses(out) == [("parent", 467, "already"), ("blocked_by", 467, "already")]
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

    assert rc == 2
    assert set(out) == {"error", "detail"}
    assert gh.select("post") == []


# ---------------------------------------------------------------------------
# Failures in the middle of a run; links that are not this pipeline's
# ---------------------------------------------------------------------------


def test_a_vanishing_gh_fails_only_its_link(gh: FakeGitHub, capsys: pytest.CaptureFixture[str]) -> None:
    """An OSError in the middle of the run fails that link only; the link
    already added is reported."""
    gh.add(10)
    gh.add(11)
    gh.add(12)
    gh.explode = {"post-blocker:12"}

    rc, out = _main(capsys, ["add", "--issue", "10", "--parent", "11", "--blocked-by", "12"])

    assert rc == 1
    assert _statuses(out) == [("parent", 11, "added"), ("blocked_by", 12, "failed")]
    assert "gh vanished" in out["links"][1]["detail"]
    assert gh.parent_of(10) == 11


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


def test_links_to_other_repositories_are_left_out(gh: FakeGitHub, capsys: pytest.CaptureFixture[str]) -> None:
    """A parent or blocker in another repository is not a link of this pipeline."""
    gh.add(900, repo="home-assistant/core")
    gh.add(901, repo="home-assistant/core")
    gh.add(12)
    gh.add(10, parent=900, blocked_by=[901, 12])

    out = _read(10)
    assert out["parent"] is None
    assert out["blocked_by"] == [
        {"number": 12, "title": "An issue", "state": "open", "state_reason": "", "closed_at": None}
    ]


@pytest.mark.parametrize(
    ("blocker_nodes", "error_path"),
    [
        pytest.param([None], ["repository", "issue", "blockedBy", "nodes", 0], id="blocker-with-its-error"),
        pytest.param([None], None, id="null-blocker-alone"),
        pytest.param([], ["repository", "issue", "parent"], id="parent-with-its-error"),
    ],
)
def test_a_link_github_does_not_show_makes_the_links_unreadable(
    gh: FakeGitHub, blocker_nodes: list[Any], error_path: list[Any] | None
) -> None:
    """An issue the token cannot see, or a failure on one node: the link is
    never read as "no link"."""
    import issue_links  # type: ignore[import-not-found]

    answer: dict[str, Any] = {
        "data": {"repository": {"issue": {**_GOOD_NODE, "blockedBy": {"nodes": [_blocker_node(3), *blocker_nodes]}}}}
    }
    if error_path is not None:
        answer["errors"] = [{"type": "INTERNAL", "path": error_path, "message": "x"}]
    gh.read_answer = json.dumps(answer)

    with pytest.raises(issue_links.LinkError):
        issue_links.read_links(5)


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
    """``--blocked-by 3 --blocked-by 4`` links both."""
    gh.add(9)
    gh.add(3)
    gh.add(4)

    rc, out = _main(capsys, ["add", "--issue", "9", "--blocked-by", "3", "--blocked-by", "4,3"])

    assert rc == 0
    assert _statuses(out) == [("blocked_by", 3, "added"), ("blocked_by", 4, "added")]


def test_a_vanishing_gh_on_an_id_lookup_fails_only_its_link(gh: FakeGitHub, capsys: pytest.CaptureFixture[str]) -> None:
    gh.add(10)
    gh.add(11)
    gh.add(12)
    gh.explode = {"id:12"}

    rc, out = _main(capsys, ["add", "--issue", "10", "--parent", "11", "--blocked-by", "12"])

    assert rc == 1
    assert _statuses(out) == [("parent", 11, "added"), ("blocked_by", 12, "failed")]
    assert "gh vanished" in out["links"][1]["detail"]


@pytest.mark.parametrize(
    ("path", "blocked_by"),
    [
        pytest.param(["repository", "issue", "blockedBy"], None, id="the-whole-connection"),
        pytest.param(["repository", "issue", "blockedBy", "nodes"], {"nodes": None}, id="the-node-list"),
    ],
)
def test_an_error_on_the_whole_blocker_list_is_fatal(gh: FakeGitHub, path: list[str], blocked_by: Any) -> None:
    """An error on the list itself never reads as "no blockers"."""
    import issue_links  # type: ignore[import-not-found]

    gh.read_answer = json.dumps(
        {
            "data": {"repository": {"issue": {**_GOOD_NODE, "blockedBy": blocked_by}}},
            "errors": [{"type": "SERVICE_UNAVAILABLE", "path": path, "message": "timeout"}],
        }
    )
    with pytest.raises(issue_links.LinkError):
        issue_links.read_links(5)


# ---------------------------------------------------------------------------
# QS-470 — blocker titles and close reasons; the bulk read of open issues
# ---------------------------------------------------------------------------


def test_read_links_blocker_carries_title_and_state_reason(gh: FakeGitHub) -> None:
    """AC-9: ``state_reason`` is lower case for a closed blocker, ``""`` for
    an open one whatever GitHub sends, and ``""`` for a closed one GitHub
    answers ``null`` for (an old issue — it counts as done)."""
    import issue_links  # type: ignore[import-not-found]

    nodes = [
        _blocker_node(1, "CLOSED", "NOT_PLANNED", closedAt="2026-12-02T10:00:00Z"),
        _blocker_node(2, "CLOSED", "DUPLICATE"),
        _blocker_node(3, "CLOSED", None),
        _blocker_node(4, "OPEN", None),
        _blocker_node(5, "OPEN", "REOPENED"),
        _blocker_node(6, "CLOSED", "COMPLETED"),
    ]
    gh.read_answer = json.dumps({"data": {"repository": {"issue": {**_GOOD_NODE, "blockedBy": {"nodes": nodes}}}}})

    links = issue_links.read_links(5)

    assert links["blocked_by"] == [
        {
            "number": 1,
            "title": "Blocker 1",
            "state": "closed",
            "state_reason": "not_planned",
            "closed_at": "2026-12-02T10:00:00Z",
        },
        {"number": 2, "title": "Blocker 2", "state": "closed", "state_reason": "duplicate", "closed_at": None},
        {"number": 3, "title": "Blocker 3", "state": "closed", "state_reason": "", "closed_at": None},
        {"number": 4, "title": "Blocker 4", "state": "open", "state_reason": "", "closed_at": None},
        {"number": 5, "title": "Blocker 5", "state": "open", "state_reason": "", "closed_at": None},
        {"number": 6, "title": "Blocker 6", "state": "closed", "state_reason": "completed", "closed_at": None},
    ]
    assert gh.select("read")[0][4].startswith("query=")
    assert "stateReason" in gh.select("read")[0][4]


@pytest.mark.parametrize(
    "node",
    [
        pytest.param({k: v for k, v in _blocker_node(3).items() if k != "title"}, id="no-title"),
        pytest.param({k: v for k, v in _blocker_node(3).items() if k != "stateReason"}, id="no-state-reason"),
        pytest.param(_blocker_node(3, "CLOSED", 7), id="reason-not-a-string"),
        pytest.param({k: v for k, v in _blocker_node(3).items() if k != "closedAt"}, id="no-closed-at"),
    ],
)
def test_read_links_blocker_node_is_read_strictly(gh: FakeGitHub, node: dict[str, Any]) -> None:
    import issue_links  # type: ignore[import-not-found]

    gh.read_answer = json.dumps({"data": {"repository": {"issue": {**_GOOD_NODE, "blockedBy": {"nodes": [node]}}}}})
    with pytest.raises(issue_links.LinkError):
        issue_links.read_links(5)


def test_read_open_issues_pages(gh: FakeGitHub) -> None:
    """AC-8: page 1 without a cursor, then ``-f cursor=<endCursor>`` until
    ``hasNextPage`` is false; newest first; owner/name as ``-F``."""
    import issue_links  # type: ignore[import-not-found]

    for number in range(1, 6):
        gh.add(number, title=f"Issue {number}", created_at=f"2026-12-0{number}T09:00:00Z")
    gh.add(9, state="CLOSED")
    gh.page_size = 2

    issues = issue_links.read_open_issues()

    assert [issue["number"] for issue in issues] == [5, 4, 3, 2, 1]
    first, second, third = gh.select("bulk")
    assert not any(arg.startswith("cursor=") for arg in first)
    assert flag_of(second, "cursor=") == "-f"
    assert "cursor=2" in second
    assert "cursor=4" in third
    assert flag_of(first, "owner=") == "-F"
    assert flag_of(first, "name=") == "-F"
    assert "first:100" in first[4]
    assert issues[0] == {
        "number": 5,
        "title": "Issue 5",
        "created_at": "2026-12-05T09:00:00Z",
        "labels": [],
        "parent": None,
        "blocked_by": [],
        "hidden_blockers": 0,
    }


def test_read_open_issues_other_repo(gh: FakeGitHub) -> None:
    """AC-8: a parent or blocker in another repository is not a link of
    this pipeline; blockers are sorted by number."""
    import issue_links  # type: ignore[import-not-found]

    gh.add(900, repo="home-assistant/core", state="CLOSED")
    gh.add(901, repo="home-assistant/core", state="CLOSED")
    gh.add(467, title="Parent", state="CLOSED")
    gh.add(13, title="B13", state="CLOSED", closed_at="2026-12-04T10:00:00Z")
    gh.add(12, title="B12", state="OPEN")
    gh.add(10, title="Child", labels=["kind:feature"], parent=467, blocked_by=[13, 901, 12])
    gh.add(11, parent=900)

    issues = {issue["number"]: issue for issue in issue_links.read_open_issues()}

    assert issues[10]["parent"] == {"number": 467, "title": "Parent"}
    assert issues[10]["labels"] == ["kind:feature"]
    assert issues[10]["blocked_by"] == [
        {"number": 12, "title": "B12", "state": "open", "state_reason": "", "closed_at": None},
        {
            "number": 13,
            "title": "B13",
            "state": "closed",
            "state_reason": "completed",
            "closed_at": "2026-12-04T10:00:00Z",
        },
    ]
    assert issues[11]["parent"] is None


def _bulk_answer(nodes: list[Any], errors: list[Any] | None = None, *, more: bool = False, cursor: Any = "c1") -> str:
    connection = {"pageInfo": {"hasNextPage": more, "endCursor": cursor}, "nodes": nodes}
    answer: dict[str, Any] = {"data": {"repository": {"issues": connection}}}
    if errors is not None:
        answer["errors"] = errors
    return json.dumps(answer)


def _open_node(number: int, **extra: Any) -> dict[str, Any]:
    return {
        "number": number,
        "title": f"Issue {number}",
        "createdAt": "2026-12-01T00:00:00Z",
        "repository": {"nameWithOwner": "tmenguy/quiet-solar"},
        "labels": {"nodes": []},
        "parent": None,
        "blockedBy": {"nodes": []},
        **extra,
    }


def test_read_open_issues_hidden_links_are_not_fatal(gh: FakeGitHub) -> None:
    """AC-8 / W15: a hidden parent is dropped; a hidden blocker is counted
    and kept out of ``blocked_by`` — the numbered blocker next to it stays."""
    import issue_links  # type: ignore[import-not-found]

    blocker = _blocker_node(3, "CLOSED", "COMPLETED", closedAt="2026-12-02T00:00:00Z")
    nodes = [_open_node(20), _open_node(21, parent=None, blockedBy={"nodes": [blocker, None]})]
    errors = [
        {"type": "NOT_FOUND", "path": ["repository", "issues", "nodes", 0, "parent"], "message": "hidden"},
        {
            "type": "FORBIDDEN",
            "path": ["repository", "issues", "nodes", 1, "blockedBy", "nodes", 1],
            "message": "hidden",
        },
    ]
    gh.bulk_answers = [_bulk_answer(nodes, errors)]

    issues = issue_links.read_open_issues()

    assert issues[0]["parent"] is None
    assert issues[0]["hidden_blockers"] == 0
    assert issues[1]["hidden_blockers"] == 1
    assert [ref["number"] for ref in issues[1]["blocked_by"]] == [3]


@pytest.mark.parametrize(
    ("refuse", "answer"),
    [
        pytest.param({"bulk"}, None, id="non-zero-exit"),
        pytest.param(set(), "not json", id="unparseable"),
        pytest.param(
            set(),
            _bulk_answer([_open_node(20)], [{"type": "X", "path": ["repository", "issues", "nodes", 0, "title"]}]),
            id="error-elsewhere",
        ),
        pytest.param(
            set(),
            _bulk_answer([_open_node(20)], [{"type": "X", "path": ["repository", "issues", "nodes", 0, "blockedBy"]}]),
            id="error-on-a-whole-blocker-list",
        ),
        pytest.param(
            set(), _bulk_answer([_open_node(20)], [{"type": "X", "message": "boom"}]), id="error-without-path"
        ),
        pytest.param(
            set(),
            _bulk_answer(
                [
                    _open_node(
                        20,
                        blockedBy={
                            "nodes": [
                                {k: v for k, v in _blocker_node(3, "CLOSED", "COMPLETED").items() if k != "closedAt"}
                            ]
                        },
                    )
                ]
            ),
            id="blocker-without-closedAt",
        ),
        pytest.param(set(), json.dumps({"data": {"repository": None}}), id="null-repository"),
        pytest.param(set(), _bulk_answer([_open_node(20)], more=True, cursor=None), id="next-page-without-cursor"),
        pytest.param(set(), json.dumps({"data": {}, "errors": "nope"}), id="errors-not-a-list"),
    ],
)
def test_read_open_issues_other_error_is_fatal(gh: FakeGitHub, refuse: set[str], answer: str | None) -> None:
    import issue_links  # type: ignore[import-not-found]

    gh.refuse = refuse
    gh.bulk_answers = None if answer is None else [answer]
    with pytest.raises(issue_links.LinkError):
        issue_links.read_open_issues()


def test_read_open_issues_lets_a_subprocess_exception_propagate(gh: FakeGitHub) -> None:
    import issue_links  # type: ignore[import-not-found]

    gh.explode = {"bulk"}
    with pytest.raises(OSError):
        issue_links.read_open_issues()


def test_read_open_issues_normalises_state(gh: FakeGitHub) -> None:
    """AC-8: raw GitHub casing (``CLOSED``, ``NOT_PLANNED``) is normalised
    as in ``read_links``; an open blocker's reason is ``""``."""
    import issue_links  # type: ignore[import-not-found]

    nodes = [
        _open_node(
            20,
            blockedBy={
                "nodes": [
                    _blocker_node(3, "CLOSED", "NOT_PLANNED", closedAt="2026-12-02T00:00:00Z"),
                    _blocker_node(4, "OPEN", "REOPENED", closedAt=None),
                ]
            },
        )
    ]
    gh.bulk_answers = [_bulk_answer(nodes)]

    [issue] = issue_links.read_open_issues()

    assert issue["blocked_by"] == [
        {
            "number": 3,
            "title": "Blocker 3",
            "state": "closed",
            "state_reason": "not_planned",
            "closed_at": "2026-12-02T00:00:00Z",
        },
        {"number": 4, "title": "Blocker 4", "state": "open", "state_reason": "", "closed_at": None},
    ]


# ---------------------------------------------------------------------------
# QS-472 — fenced lines, retitle-and-mark, removing a link
# ---------------------------------------------------------------------------

MARKER = "> Narrowed to slice 1 — the later slices are its sub-issues (story SMP-10, section Split)."


def test_fenced_lines_flags_the_delimiter_lines() -> None:
    import issue_links  # type: ignore[import-not-found]

    lines = ["a\n", "```text\n", "## Split\n", "```\n", "b\n"]
    assert issue_links.fenced_lines(lines) == [False, True, True, True, False]
    assert issue_links.fenced_lines([]) == []


def test_fenced_lines_follows_a_list_item_fence() -> None:
    import issue_links  # type: ignore[import-not-found]

    lines = ["- step\n", "- ```\n", "  foo\n", "  ```\n", "\n", "Text\n"]
    assert issue_links.fenced_lines(lines) == [False, True, True, True, False, False]


def test_fenced_lines_takes_lines_without_their_ending() -> None:
    import issue_links  # type: ignore[import-not-found]

    assert issue_links.fenced_lines(["a", "```", "## Split", "```", "b"]) == [False, True, True, True, False]


@pytest.mark.parametrize(
    ("body", "expected"),
    [
        pytest.param("Original text\n", MARKER + "\n\nOriginal text\n", id="lf"),
        pytest.param("Original\r\ntext\r\n", MARKER + "\r\n\r\nOriginal\r\ntext\r\n", id="crlf"),
        pytest.param("", MARKER, id="empty"),
    ],
)
def test_retitle_and_mark_writes_title_and_marker_in_one_patch(gh: FakeGitHub, body: str, expected: str) -> None:
    import issue_links  # type: ignore[import-not-found]

    gh.add(10, title="Old title", body=body)

    result = issue_links.retitle_and_mark(10, "Slice one", MARKER, known_title="Old title", known_body=body)

    assert result == {"retitled": True, "marked": True, "status": "updated", "detail": ""}
    [patch] = gh.select("patch")
    assert "title=Slice one" in patch
    assert flag_of(patch, "title=") == "-f"
    assert flag_of(patch, "body=") == "-f"
    assert gh.issue(10).title == "Slice one"
    assert gh.issue(10).body == expected
    assert len(gh.select("body")) == 1  # read once more right before the write


def test_retitle_and_mark_with_nothing_to_do_makes_no_call(gh: FakeGitHub) -> None:
    import issue_links  # type: ignore[import-not-found]

    body = MARKER + "\n\nOriginal text\n"
    gh.add(10, title="Slice one", body=body)

    result = issue_links.retitle_and_mark(10, "Slice one", MARKER, known_title="Slice one", known_body=body)

    assert result == {"retitled": False, "marked": False, "status": "unchanged", "detail": ""}
    assert gh.calls == []


@pytest.mark.parametrize("what", ["title", "marker"])
def test_retitle_and_mark_patches_both_fields_when_one_differs(gh: FakeGitHub, what: str) -> None:
    import issue_links  # type: ignore[import-not-found]

    marked = MARKER + "\r\n\r\nOriginal text"
    body = marked if what == "title" else "Original text"
    title = "Old title" if what == "title" else "Slice one"
    gh.add(10, title=title, body=body)

    result = issue_links.retitle_and_mark(10, "Slice one", MARKER, known_title=title, known_body=body)

    assert result["status"] == "updated"
    assert (result["retitled"], result["marked"]) == (what == "title", what == "marker")
    [patch] = gh.select("patch")
    assert "title=Slice one" in patch
    assert gh.issue(10).body.count(MARKER) == 1
    assert gh.issue(10).body.startswith(MARKER)
    if what == "title":
        assert gh.issue(10).body == marked


def test_retitle_and_mark_refuses_a_body_edited_meanwhile(gh: FakeGitHub) -> None:
    import issue_links  # type: ignore[import-not-found]

    gh.add(10, title="Old title", body="Original text")
    gh.concurrent_edit = "edited in the web UI"

    result = issue_links.retitle_and_mark(10, "Slice one", MARKER, known_title="Old title", known_body="Original text")

    assert result == {
        "retitled": False,
        "marked": False,
        "status": "failed",
        "detail": "its body was edited meanwhile",
    }
    assert gh.select("patch") == []
    assert gh.issue(10).title == "Old title"


@pytest.mark.parametrize(
    ("how", "key", "detail"),
    [
        ("refuse", "body", "its body could not be read again"),
        ("explode", "body", "gh vanished during body"),
        ("refuse", "patch", "gh: Forbidden (HTTP 403)"),
        ("explode", "patch", "gh vanished during patch"),
    ],
)
def test_retitle_and_mark_never_raises_the_errors_it_expects(gh: FakeGitHub, how: str, key: str, detail: str) -> None:
    import issue_links  # type: ignore[import-not-found]

    gh.add(10, title="Old title", body="Original text")
    setattr(gh, how, {key})

    result = issue_links.retitle_and_mark(10, "Slice one", MARKER, known_title="Old title", known_body="Original text")

    assert (result["retitled"], result["marked"], result["status"]) == (False, False, "failed")
    assert result["detail"] == detail
    assert gh.issue(10).title == "Old title"
    assert gh.issue(10).body == "Original text"


def test_remove_deletes_the_link(gh: FakeGitHub, capsys: pytest.CaptureFixture[str]) -> None:
    gh.add(12)
    gh.add(13)
    gh.add(10, body="Text", blocked_by=[12, 13])

    rc, out = _main(capsys, ["remove", "--issue", "10", "--blocked-by", "13"])

    assert rc == 0
    assert out == {"issue": 10, "links": [{"type": "blocked_by", "target": 13, "status": "removed", "detail": ""}]}
    [delete] = gh.select("delete")
    assert delete == [
        "gh",
        "api",
        "-X",
        "DELETE",
        f"repos/{{owner}}/{{repo}}/issues/10/dependencies/blocked_by/{gh.issue(13).rest_id}",
    ]
    assert gh.blockers_of(10) == [12]
    assert gh.issue(10).body == "Text"


def test_remove_of_a_missing_link_is_absent_and_writes_nothing(
    gh: FakeGitHub, capsys: pytest.CaptureFixture[str]
) -> None:
    gh.add(12)
    gh.add(13)
    gh.add(10, blocked_by=[12])

    rc, out = _main(capsys, ["remove", "--issue", "10", "--blocked-by", "13"])

    assert rc == 0
    assert _statuses(out) == [("blocked_by", 13, "absent")]
    assert gh.select("delete") == []
    assert gh.select("patch") == []
    assert gh.select("id") == []


@pytest.mark.parametrize(
    ("how", "key"),
    [("refuse", "delete-blocker:12"), ("explode", "delete-blocker:12"), ("refuse", "id:12"), ("explode", "id:12")],
)
def test_remove_failure_exits_1_and_keeps_the_link(
    gh: FakeGitHub, capsys: pytest.CaptureFixture[str], how: str, key: str
) -> None:
    gh.add(12)
    gh.add(10, blocked_by=[12])
    setattr(gh, how, {key})

    rc, out = _main(capsys, ["remove", "--issue", "10", "--blocked-by", "12"])

    assert rc == 1
    assert _statuses(out) == [("blocked_by", 12, "failed")]
    assert out["links"][0]["detail"]
    assert gh.blockers_of(10) == [12]


@pytest.mark.parametrize("how", ["refuse", "explode"])
def test_remove_with_unreadable_links_writes_nothing(
    gh: FakeGitHub, capsys: pytest.CaptureFixture[str], how: str
) -> None:
    gh.add(12)
    gh.add(10, blocked_by=[12])
    setattr(gh, how, {"read"})

    rc, out = _main(capsys, ["remove", "--issue", "10", "--blocked-by", "12"])

    assert rc == 2
    assert out["error"] == "issue links could not be read"
    assert gh.select("delete") == []


@pytest.mark.parametrize(
    "argv",
    [
        ["remove", "--issue", "10"],
        ["remove", "--issue", "10", "--blocked-by", "x"],
        ["remove", "--issue", "10", "--blocked-by", "10"],
        ["remove", "--issue", "10", "--parent", "11", "--blocked-by", "12"],
    ],
    ids=["no-blocker", "blocker-text", "itself", "parent"],
)
def test_remove_refuses_bad_arguments(gh: FakeGitHub, argv: list[str]) -> None:
    import issue_links  # type: ignore[import-not-found]

    with pytest.raises(SystemExit) as exc:
        issue_links.main(argv)

    assert exc.value.code == 2
    assert gh.calls == []


# ---------------------------------------------------------------------------
# strip-text-copy — the block older runs wrote into the issue's body
# ---------------------------------------------------------------------------


def _block(*lines: str, eol: str = "\n") -> str:
    return eol.join([START, "**Links** — kept by the pipeline; GitHub's own links are the truth.", *lines, END])


@pytest.mark.parametrize(
    ("body", "stripped"),
    [
        pytest.param("Text\n\n" + _block("- Born from: #11"), "Text", id="at-the-end"),
        pytest.param(_block("- Born from: #11") + "\n", "", id="alone"),
        pytest.param(
            "intro\n\n" + _block("- Blocked by: #12") + "\n\ntrailer kept\n",
            "intro\n\ntrailer kept\n",
            id="in-the-middle",
        ),
        pytest.param("intro\r\n\r\n" + _block("- Born from: #11", eol="\r\n") + "\r\n", "intro", id="crlf"),
        pytest.param(
            "log:\n````text\ntruncated\n````\n\n   " + _block("- Born from: #11"),
            "log:\n````text\ntruncated\n````",
            id="indented-marker",
        ),
    ],
)
def test_strip_text_copy_removes_the_block(body: str, stripped: str) -> None:
    import issue_links  # type: ignore[import-not-found]

    text, removed = issue_links.strip_text_copy(body)

    assert text == stripped
    assert len(removed) == 1
    assert removed[0].lstrip().startswith(START)
    assert removed[0].endswith(END)


@pytest.mark.parametrize(
    "body",
    [
        pytest.param("no block at all\n", id="no-block"),
        pytest.param("The format:\n\n```text\n" + _block("- Born from: #99") + "\n```\n", id="quoted-in-a-fence"),
        pytest.param("- step\n- ~~~\n  " + START + "\n  " + END + "\n  ~~~\n", id="quoted-in-a-list-item-fence"),
        pytest.param("    " + START + "\n    - Born from: #1\n    " + END + "\n", id="indented-code"),
        pytest.param(f"intro\n{START}\n- Born from: #11\n", id="start-without-end"),
        pytest.param(f"intro\n- Born from: #11\n{END}\n", id="end-without-start"),
    ],
)
def test_strip_text_copy_leaves_everything_else_alone(body: str) -> None:
    import issue_links  # type: ignore[import-not-found]

    assert issue_links.strip_text_copy(body) == (body, [])


def test_strip_text_copy_prints_and_writes_nothing_without_apply(
    gh: FakeGitHub, capsys: pytest.CaptureFixture[str]
) -> None:
    body = "Text\n\n" + _block("- Born from: #11", "- Blocked by: #12")
    gh.add(10, body=body)

    rc, out = _main(capsys, ["strip-text-copy", "--issue", "10"])

    assert rc == 0
    assert out == {"issue": 10, "removed": [_block("- Born from: #11", "- Blocked by: #12")], "applied": False}
    assert gh.select("patch") == []
    assert gh.issue(10).body == body


def test_strip_text_copy_apply_edits_the_body(gh: FakeGitHub, capsys: pytest.CaptureFixture[str]) -> None:
    gh.add(10, body="Text\n\n" + _block("- Born from: #11"))

    rc, out = _main(capsys, ["strip-text-copy", "--issue", "10", "--apply"])

    assert rc == 0
    assert out["applied"] is True
    [patch] = gh.select("patch")
    assert flag_of(patch, "body=") == "-f"
    assert gh.issue(10).body == "Text"


def test_strip_text_copy_apply_without_a_block_writes_nothing(
    gh: FakeGitHub, capsys: pytest.CaptureFixture[str]
) -> None:
    gh.add(10, body="Text")

    rc, out = _main(capsys, ["strip-text-copy", "--issue", "10", "--apply"])

    assert rc == 0
    assert out == {"issue": 10, "removed": [], "applied": False}
    assert gh.select("patch") == []


@pytest.mark.parametrize("key", ["body", "patch"])
@pytest.mark.parametrize("how", ["refuse", "explode"])
def test_strip_text_copy_github_failure_exits_2(
    gh: FakeGitHub, capsys: pytest.CaptureFixture[str], how: str, key: str
) -> None:
    body = "Text\n\n" + _block("- Born from: #11")
    gh.add(10, body=body)
    setattr(gh, how, {key})

    rc, out = _main(capsys, ["strip-text-copy", "--issue", "10", "--apply"])

    assert rc == 2
    assert set(out) == {"error", "detail"}
    assert gh.issue(10).body == body


def test_filed_already_adopts_by_title_parent_and_opening(monkeypatch: pytest.MonkeyPatch) -> None:
    """Same title, no other parent, the expected first line: lowest first; an unreadable body is returned."""
    import issue_links  # type: ignore[import-not-found]

    bodies = {5: "Slice 2 of SMP-1\n\nbrief", 3: "Slice 2 of SMP-1", 7: "Other opening", 9: "Slice 2 of SMP-1"}

    def read_links(number: int) -> dict[str, Any]:
        if number == 11:
            raise issue_links.LinkError("unreadable")
        return {"body": bodies[number]}

    monkeypatch.setattr(issue_links, "read_links", read_links)
    open_issues = [
        {"number": 5, "title": "T", "parent": None},
        {"number": 3, "title": "T", "parent": {"number": 1}},
        {"number": 7, "title": "T", "parent": None},
        {"number": 9, "title": "T", "parent": {"number": 2}},
        {"number": 4, "title": "Other", "parent": None},
        {"number": 1, "title": "T", "parent": None},
        {"number": 11, "title": "T", "parent": None},
    ]

    found, failed = issue_links.filed_already(open_issues, "T", "Slice 2 of SMP-1", 1)

    assert found == [3, 5]
    assert [number for number, _exc in failed] == [11]

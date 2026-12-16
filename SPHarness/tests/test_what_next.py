"""Tests for ``SPHarness/scripts/what_next.py`` — the issues worth starting, and why (QS-470).

The ranking and the table are tested through ``rank`` / ``render_table``
on hand-built issues (the shape of ``issue_links.read_open_issues``);
``main`` and ``in_progress_branches`` through the stateful fake of
:mod:`SPHarness.tests._fake_github`, which stands in for ``utils.run``.
"""

from __future__ import annotations

import json
import re
import subprocess
from typing import Any

import pytest

from SPHarness.tests._fake_github import FakeGitHub

TASK = ["kind:feature", "target:factory"]
BUG = ["kind:bug", "target:product"]
NOW = "2026-12-10T12:00:00Z"


def _blocker(
    number: int, state: str = "closed", reason: str = "completed", closed: str | None = None
) -> dict[str, Any]:
    if state == "closed" and closed is None:
        closed = "2026-12-01T00:00:00Z"
    return {
        "number": number,
        "title": f"Blocker {number}",
        "state": state,
        "state_reason": reason if state == "closed" else "",
        "closed_at": closed if state == "closed" else None,
    }


def _issue(
    number: int,
    *,
    title: str | None = None,
    labels: list[str] | None = None,
    created: str = "2026-12-01T00:00:00Z",
    parent: dict[str, Any] | None = None,
    blockers: list[dict[str, Any]] | None = None,
    hidden: int = 0,
) -> dict[str, Any]:
    return {
        "number": number,
        "title": title if title is not None else f"Issue {number}",
        "created_at": created,
        "labels": TASK if labels is None else labels,
        "parent": parent,
        "blocked_by": blockers or [],
        "hidden_blockers": hidden,
    }


def _rank(issues: list[dict[str, Any]], in_progress: set[int] | None = None, unblocked_by: int | None = None):
    import what_next  # type: ignore[import-not-found]

    return what_next.rank(issues, set() if in_progress is None else in_progress, unblocked_by, NOW)


@pytest.fixture
def gh(monkeypatch: pytest.MonkeyPatch) -> FakeGitHub:
    import what_next  # type: ignore[import-not-found]

    import utils  # type: ignore[import-not-found]

    fake = FakeGitHub()
    monkeypatch.setattr(utils, "run", fake)
    monkeypatch.setattr(what_next, "_now", lambda: NOW)
    return fake


def _main(capsys: pytest.CaptureFixture[str], argv: list[str]) -> tuple[int, str]:
    import what_next  # type: ignore[import-not-found]

    rc = what_next.main(argv)
    return rc, capsys.readouterr().out


# ---------------------------------------------------------------------------
# AC-1 — Unblocked, still blocked, hidden blockers
# ---------------------------------------------------------------------------


def test_unblocked_order_and_still_blocked() -> None:
    issues = [
        _issue(10, blockers=[_blocker(1, closed="2026-12-03T00:00:00Z"), _blocker(2, closed="2026-12-05T00:00:00Z")]),
        _issue(11, blockers=[_blocker(3, closed="2026-12-07T00:00:00Z")]),
        _issue(12, blockers=[_blocker(4, closed="2026-12-05T00:00:00Z")]),
        _issue(13, title="Waiting", blockers=[_blocker(5, state="open"), _blocker(6), _blocker(7, state="unknown")]),
    ]

    result = _rank(issues)

    assert [entry["number"] for entry in result["unblocked"]] == [11, 12, 10]
    first = result["unblocked"][0]
    assert first["unblocked_at"] == "2026-12-07T00:00:00Z"
    assert first["unblocked_by"] == [3]
    assert result["unblocked"][2]["unblocked_by"] == [2]
    assert result["still_blocked"] == [
        {"number": 13, "title": "Waiting", "open_blockers": [5, 7], "hidden_blockers": 0},
    ]
    assert result["roots"] == []
    assert result["warnings"] == []
    assert set(result) == {"unblocked", "roots", "still_blocked", "pick", "warnings"}


def test_hidden_blocker_keeps_issue_blocked() -> None:
    issues = [
        _issue(20, blockers=[_blocker(1)], hidden=1),
        _issue(21, hidden=2),
    ]

    result = _rank(issues)

    assert result["unblocked"] == []
    assert result["roots"] == []
    assert result["still_blocked"] == [
        {"number": 20, "title": "Issue 20", "open_blockers": [], "hidden_blockers": 1},
        {"number": 21, "title": "Issue 21", "open_blockers": [], "hidden_blockers": 2},
    ]
    assert result["warnings"] == [
        "#20 has a blocker this token cannot see",
        "#21 has a blocker this token cannot see",
    ]
    assert result["pick"] is None


# ---------------------------------------------------------------------------
# AC-2 — Roots
# ---------------------------------------------------------------------------


def test_roots_cap_and_in_progress() -> None:
    import what_next  # type: ignore[import-not-found]

    assert what_next.ROOTS_CAP == 5
    parent = {"number": 467, "title": "Recipe search"}
    issues = [_issue(n, created=f"2026-11-{n:02d}T00:00:00Z") for n in range(1, 10)]
    issues.append(_issue(30, created="2026-11-30T00:00:00Z", parent=parent))

    result = _rank(issues, in_progress={8, 2})

    # 30, 9, 8 (in progress, not counted), 7, 6, 5 — then 2, in progress, wherever it falls.
    assert [entry["number"] for entry in result["roots"]] == [30, 9, 8, 7, 6, 5, 2]
    by_number = {entry["number"]: entry for entry in result["roots"]}
    assert by_number[30]["parent"] == parent
    assert by_number[30]["why"] == "free follow-up, filed 2026-11-30"
    assert by_number[9]["why"] == "filed 2026-11-09"
    assert by_number[8]["in_progress"] is True
    assert by_number[9]["in_progress"] is False
    assert by_number[8]["why"] == "filed 2026-11-08 · 🔧 in progress (branch SMP_8)"
    assert by_number[9]["unblocked_at"] is None
    assert by_number[9]["unblocked_by"] == []
    assert by_number[9]["abandoned_blockers"] == []
    assert by_number[9]["created_at"] == "2026-11-09T00:00:00Z"
    assert (by_number[9]["lane"], by_number[9]["kind"], by_number[9]["target"]) == (
        "feature-factory",
        "feature",
        "factory",
    )


def test_no_issue_left_out_for_its_labels() -> None:
    """QS-473 (AC-10, C11): an open issue is listed whatever its labels —
    a former ``scale:epic`` one, an undeclared one."""
    issues = [
        _issue(321, labels=["scale:epic", "target:product"]),
        _issue(322, labels=["scale:epic", "target:factory"], blockers=[_blocker(1)]),
        _issue(324, labels=[]),
    ]

    result = _rank(issues)

    assert [entry["number"] for entry in result["unblocked"]] == [322]
    assert sorted(entry["number"] for entry in result["roots"]) == [321, 324]


# ---------------------------------------------------------------------------
# AC-3 — abandoned blockers
# ---------------------------------------------------------------------------


def test_abandoned_marker() -> None:
    issues = [
        _issue(40, blockers=[_blocker(1, reason="not_planned", closed="2026-12-02T00:00:00Z"), _blocker(2)]),
        _issue(41, blockers=[_blocker(3, reason="duplicate")]),
        _issue(42, blockers=[_blocker(4, reason="completed")]),
        _issue(43, blockers=[_blocker(5, reason="")]),
    ]

    result = {entry["number"]: entry for entry in _rank(issues)["unblocked"]}

    assert result[40]["abandoned_blockers"] == [1]
    assert result[40]["why"] == "unblocked by #1 on 2026-12-02 · ⚠ blocker #1 closed as not planned"
    for number in (41, 42, 43):
        assert result[number]["abandoned_blockers"] == []
        assert "⚠" not in result[number]["why"]


# ---------------------------------------------------------------------------
# AC-4 — pick
# ---------------------------------------------------------------------------


def test_pick() -> None:
    issues = [
        _issue(50, blockers=[_blocker(1, closed="2026-12-09T00:00:00Z")]),  # in progress
        _issue(51, blockers=[_blocker(2, reason="not_planned", closed="2026-12-08T00:00:00Z")]),  # abandoned
        _issue(52, labels=["target:factory"], blockers=[_blocker(3, closed="2026-12-07T00:00:00Z")]),  # no lane
        _issue(53, labels=BUG, blockers=[_blocker(4, closed="2026-12-06T00:00:00Z")]),
        _issue(54, blockers=[_blocker(5, closed="2026-12-05T00:00:00Z")]),
        _issue(60, created="2026-12-09T23:00:00Z"),  # a root is never picked
    ]

    assert _rank(issues, in_progress={50})["pick"] == 53
    assert _rank(issues[:3], in_progress={50})["pick"] is None
    assert _rank([issues[-1]])["pick"] is None


def test_pick_null_when_branches_unread() -> None:
    import what_next  # type: ignore[import-not-found]

    issues = [_issue(53, blockers=[_blocker(4)]), _issue(54)]

    result = what_next.rank(issues, None, None, NOW)

    assert result["pick"] is None
    assert all(entry["in_progress"] is False for entry in result["unblocked"] + result["roots"])


# ---------------------------------------------------------------------------
# AC-5 — --unblocked-by
# ---------------------------------------------------------------------------


def test_unblocked_by_counts_n_closed() -> None:
    issues = [
        _issue(471, blockers=[_blocker(470, state="open")]),
        _issue(472, blockers=[_blocker(470, state="open"), _blocker(9, state="open")]),
        _issue(473, blockers=[_blocker(8)]),
        _issue(474),
        _issue(475, blockers=[_blocker(470, state="open")]),
    ]

    result = _rank(issues, in_progress={475}, unblocked_by=470)

    assert [entry["number"] for entry in result["unblocked"]] == [475, 471]
    assert result["unblocked"][1]["unblocked_at"] == NOW
    assert result["unblocked"][1]["unblocked_by"] == [470]
    assert result["unblocked"][1]["why"] == "unblocked by #470 on 2026-12-10"
    assert result["unblocked"][0]["why"] == "unblocked by #470 on 2026-12-10 · 🔧 in progress (branch SMP_475)"
    assert result["roots"] == []
    assert result["still_blocked"] == []
    assert result["pick"] is None


def test_unblocked_by_names_later_blockers() -> None:
    issues = [
        _issue(
            480,
            blockers=[
                _blocker(470, closed="2026-12-05T00:00:00Z"),
                _blocker(471, closed="2026-12-06T00:00:00Z"),
                _blocker(472, closed="2026-12-04T00:00:00Z"),
                _blocker(473, closed="2026-12-07T00:00:00Z"),
            ],
        )
    ]

    [entry] = _rank(issues, unblocked_by=470)["unblocked"]

    assert entry["unblocked_by"] == [470, 471, 473]
    assert entry["unblocked_at"] == "2026-12-07T00:00:00Z"
    assert entry["why"] == "unblocked by #470, #471 and #473 on 2026-12-07"


def test_unblocked_by_warnings_scope() -> None:
    issues = [
        _issue(481, blockers=[_blocker(470, state="open")], hidden=1),
        _issue(482, blockers=[_blocker(9)], hidden=1),
    ]

    result = _rank(issues, unblocked_by=470)

    assert result["unblocked"] == []
    assert result["still_blocked"] == []
    assert result["warnings"] == ["#481 has a blocker this token cannot see"]


# ---------------------------------------------------------------------------
# AC-6 — the table
# ---------------------------------------------------------------------------

HEADER = "| # | Issue | Type | Parent | Why now |\n|---|---|---|---|---|"


def test_table_format() -> None:
    import what_next  # type: ignore[import-not-found]

    parent = {"number": 467, "title": "Recipe search | order"}
    issues = [
        _issue(
            471, title="Shopping list | printed", parent=parent, blockers=[_blocker(470, closed="2026-12-08T09:00:00Z")]
        ),
        _issue(
            480,
            labels=BUG,
            blockers=[_blocker(479, closed="2026-12-07T00:00:00Z"), _blocker(478, reason="not_planned")],
        ),
        _issue(482, labels=["target:product"], created="2026-12-06T00:00:00Z", parent={"number": 475, "title": "P"}),
        _issue(466, title="Week menu", created="2026-12-03T00:00:00Z"),
    ]
    result = _rank(issues, in_progress={466})

    table = what_next.render_table(result, None)

    assert table == (
        "### Unblocked\n"
        f"{HEADER}\n"
        "| #471 | Shopping list \\| printed | feature · factory | #467 Recipe search \\| order | unblocked by #470 on 2026-12-08 |\n"
        "| #480 | Issue 480 | bug · product | — | unblocked by #479 on 2026-12-07 · ⚠ blocker #478 closed as not planned |\n"
        "\n"
        "### Roots\n"
        f"{HEADER}\n"
        "| #482 | Issue 482 | ? | #475 P | free follow-up, filed 2026-12-06 |\n"
        "| #466 | Week menu | feature · factory | — | filed 2026-12-03 · 🔧 in progress (branch SMP_466) |"
    )
    # entry.why is the "Why now" cell, unescaped.
    for entry in result["unblocked"] + result["roots"]:
        assert f"| {entry['why'].replace('|', chr(92) + '|')} |" in table


def test_table_why_cell_is_escaped() -> None:
    import what_next  # type: ignore[import-not-found]

    result = _rank([_issue(5)])
    result["roots"][0]["why"] = "a | b"

    assert "| a \\| b |" in what_next.render_table(result, None)


def test_table_leaves_out_an_empty_section() -> None:
    import what_next  # type: ignore[import-not-found]

    only_roots = what_next.render_table(_rank([_issue(5)]), None)
    only_unblocked = what_next.render_table(_rank([_issue(6, blockers=[_blocker(1)])]), None)

    assert "### Unblocked" not in only_roots
    assert only_roots.startswith("### Roots\n")
    assert "### Roots" not in only_unblocked
    assert only_unblocked.startswith("### Unblocked\n")


def test_table_trailing_lines() -> None:
    import what_next  # type: ignore[import-not-found]

    one = _rank([_issue(5), _issue(6, blockers=[_blocker(1, state="open")])])
    assert what_next.render_table(one, None).endswith("\n\n1 issue is still waiting on a blocker.")

    two = _rank([_issue(6, blockers=[_blocker(1, state="open")]), _issue(7, hidden=1)])
    assert what_next.render_table(two, None) == (
        "No issue is ready to start.\n\n"
        "2 issues are still waiting on a blocker.\n\n"
        "#7 has a blocker this token cannot see"
    )

    none = _rank([])
    assert what_next.render_table(none, None) == "No issue is ready to start."
    assert "still waiting" not in what_next.render_table(_rank([_issue(5)]), None)

    merged = _rank([_issue(9)], unblocked_by=470)
    merged["warnings"].append("could not read the branches")
    assert what_next.render_table(merged, 470) == "This merge unblocked no issue.\n\ncould not read the branches"


def test_text_flag(gh: FakeGitHub, capsys: pytest.CaptureFixture[str]) -> None:
    gh.add(5, title="Root", labels=TASK, created_at="2026-12-03T00:00:00Z")

    rc, out = _main(capsys, ["--text"])

    assert rc == 0
    assert out == "### Roots\n" + HEADER + "\n| #5 | Root | feature · factory | — | filed 2026-12-03 |\n"

    gh.refuse = {"bulk"}
    rc, out = _main(capsys, ["--text"])
    assert rc == 2
    assert set(json.loads(out)) == {"error", "detail"}

    rc, out = _main(capsys, ["--text", "--unblocked-by", "x"])
    assert rc == 2
    assert set(json.loads(out)) == {"error", "detail"}


# ---------------------------------------------------------------------------
# AC-7 — failures, branches, arguments
# ---------------------------------------------------------------------------


def test_main_list_mode_json(gh: FakeGitHub, capsys: pytest.CaptureFixture[str]) -> None:
    gh.add(470, state="CLOSED", closed_at="2026-12-08T00:00:00Z")
    gh.add(471, title="Next", labels=TASK, blocked_by=[470])
    gh.add(472, labels=TASK, blocked_by=[471])
    gh.branches = ["SMP_471", "trunk"]

    rc, out = _main(capsys, [])

    assert rc == 0
    result = json.loads(out)
    assert list(result) == ["unblocked", "roots", "still_blocked", "pick", "table", "warnings"]
    assert [entry["number"] for entry in result["unblocked"]] == [471]
    assert result["unblocked"][0]["in_progress"] is True
    assert result["pick"] is None
    assert result["still_blocked"] == [
        {"number": 472, "title": "An issue", "open_blockers": [471], "hidden_blockers": 0}
    ]
    [ls_remote] = gh.select("ls_remote")
    assert ls_remote == ["git", "ls-remote", "--heads", "origin", "refs/heads/SMP_*"]


def test_main_unblocked_by_mode(gh: FakeGitHub, capsys: pytest.CaptureFixture[str]) -> None:
    gh.add(470, labels=TASK)  # still open on GitHub, merged a second ago
    gh.add(471, title="Next", labels=TASK, blocked_by=[470])
    gh.add(9, labels=TASK)

    rc, out = _main(capsys, ["--unblocked-by", "470", "--text"])

    assert rc == 0
    assert "| #471 | Next | feature · factory | — | unblocked by #470 on 2026-12-10 |" in out
    assert "#9" not in out
    assert len(gh.select("ls_remote")) == 1


@pytest.mark.parametrize("how", ["refuse", "explode", "subprocess"])
def test_read_failures(
    monkeypatch: pytest.MonkeyPatch, gh: FakeGitHub, capsys: pytest.CaptureFixture[str], how: str
) -> None:
    import issue_links  # type: ignore[import-not-found]

    if how == "refuse":
        gh.refuse = {"bulk"}
    elif how == "explode":
        gh.explode = {"bulk"}
    else:

        def boom() -> list[dict[str, Any]]:
            raise subprocess.TimeoutExpired("gh", 30)

        monkeypatch.setattr(issue_links, "read_open_issues", boom)

    rc, out = _main(capsys, [])

    assert rc == 2
    result = json.loads(out)
    assert set(result) == {"error", "detail"}
    assert result["detail"]


@pytest.mark.parametrize("how", ["refuse", "explode"])
def test_branch_read_failure_only_warns(gh: FakeGitHub, capsys: pytest.CaptureFixture[str], how: str) -> None:
    gh.add(470, state="CLOSED")
    gh.add(471, labels=TASK, blocked_by=[470])
    setattr(gh, how, {"ls-remote"})

    rc, out = _main(capsys, [])

    assert rc == 0
    result = json.loads(out)
    assert result["pick"] is None
    [warning] = result["warnings"]
    assert warning.startswith("could not read the branches on origin: ")
    assert warning.endswith("; nothing is marked in progress")
    assert result["table"].endswith("\n\n" + warning)


def test_in_progress_branches_parses_ls_remote(gh: FakeGitHub) -> None:
    import what_next  # type: ignore[import-not-found]

    gh.branches = ["SMP_470", "SMP_12", "SMP_abc", "SMP_47x", "trunk", "SMP_", "feature/SMP_99"]

    numbers, warning = what_next.in_progress_branches()

    assert numbers == {470, 12}
    assert warning is None
    assert gh.calls == [["git", "ls-remote", "--heads", "origin", "refs/heads/SMP_*"]]


def test_in_progress_branches_skips_malformed_lines(monkeypatch: pytest.MonkeyPatch) -> None:
    import what_next  # type: ignore[import-not-found]

    import utils  # type: ignore[import-not-found]

    def fake(cmd: list[str], **_kwargs: Any) -> subprocess.CompletedProcess[str]:
        return subprocess.CompletedProcess(cmd, 0, "garbage\nabc\trefs/heads/SMP_7\n\n", "")

    monkeypatch.setattr(utils, "run", fake)

    assert what_next.in_progress_branches() == ({7}, None)


@pytest.mark.parametrize(
    "argv",
    [
        pytest.param(["--unblocked-by", "x"], id="non-integer"),
        pytest.param(["--unblocked-by", "0"], id="zero"),
        pytest.param(["--bogus"], id="unknown-flag"),
    ],
)
def test_bad_arguments(gh: FakeGitHub, capsys: pytest.CaptureFixture[str], argv: list[str]) -> None:
    rc, out = _main(capsys, argv)

    assert rc == 2
    assert set(json.loads(out)) == {"error", "detail"}
    assert gh.calls == []


def test_now_is_github_utc_format() -> None:
    import what_next  # type: ignore[import-not-found]

    assert re.fullmatch(r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}Z", what_next._now())


def test_a_blocker_without_a_close_time() -> None:
    """GitHub always sends ``closedAt`` for a closed issue; a null one still ranks, last."""
    blocker = {**_blocker(1), "closed_at": None}
    issues = [_issue(70, blockers=[blocker]), _issue(71, blockers=[_blocker(2)])]

    result = _rank(issues)

    assert [entry["number"] for entry in result["unblocked"]] == [71, 70]
    assert result["unblocked"][1]["unblocked_at"] is None
    assert result["unblocked"][1]["unblocked_by"] == [1]
    assert result["unblocked"][1]["why"] == "unblocked by #1 on an unknown date"


def test_table_cell_escapes_a_backslash_before_a_pipe() -> None:
    """F-002: ``a\\|b`` must not turn into ``a\\\\|b`` — an escaped backslash
    followed by a real column separator."""
    import what_next  # type: ignore[import-not-found]

    result = _rank([_issue(5, title="a\\|b", parent={"number": 4, "title": "p\\q"})])
    row = what_next.render_table(result, None).splitlines()[-1]

    assert row.startswith("| #5 | a\\\\\\|b | feature · factory | #4 p\\\\q | ")


def test_why_parts_order_with_every_marker() -> None:
    """F-007: reason, then the ⚠ markers, then 🔧 in progress."""
    issues = [_issue(90, blockers=[_blocker(1, reason="not_planned", closed="2026-12-02T00:00:00Z")])]

    [entry] = _rank(issues, in_progress={90})["unblocked"]

    assert entry["why"] == (
        "unblocked by #1 on 2026-12-02 · ⚠ blocker #1 closed as not planned · 🔧 in progress (branch SMP_90)"
    )

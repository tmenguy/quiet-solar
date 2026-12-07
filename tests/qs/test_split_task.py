"""Tests for ``scripts/qs/split_task.py`` — split a task into linked issues (QS-472).

Every test patches ``utils.run`` with the stateful fake of
:mod:`tests.qs._fake_github`, so every ``gh`` call is seen, in order. The
story is a file under ``tmp_path``, served by a patched ``find_story_file``.
"""

from __future__ import annotations

import json
import re
import subprocess
from pathlib import Path
from typing import Any
from unittest.mock import patch

import pytest

from tests.qs._fake_github import FakeGitHub

N = 472
LABELS = "kind:feature,target:factory"
MARKER = f"> Narrowed to slice 1 — the later slices are its sub-issues (story QS-{N}, section Split)."
ROWS = [
    ("1 — Slice one", f"#{N}", "the first part", "—"),
    ("2 — Slice two", "(to file)", "the second part", f"#{N}"),
    ("3 — Slice three", "(to file)", "the third part", "slice 2"),
]
PROSE = 'Too big for one PR. The issue was opened as "Original title".'


def _brief(k: int, title: str, labels: str = f"`{LABELS}`") -> str:
    return (
        f"### Brief of slice {k} — {title}\n\n"
        f"Labels: {labels}\n\n"
        f"#### Why this exists\n\nWhy {k}.\n\n"
        f"#### Scope\n\n- scope {k}\n\n"
        f"#### Done when\n\n- done {k}\n"
    )


BRIEFS = [_brief(2, "Slice two"), _brief(3, "Slice three")]


def _story(
    rows: list[tuple[str, str, str, str]] | None = None,
    briefs: list[str] | None = None,
    prose: str = PROSE,
    heading: str = "## Split",
) -> str:
    table = ["| Slice | Issue | Delivers | Blocked by |", "|---|---|---|---|"]
    table += [f"| {' | '.join(row)} |" for row in (ROWS if rows is None else rows)]
    parts = [
        "# QS-472 — Original title",
        "## Task breakdown\n\n1. Something.",
        f"{heading}\n\n{prose}",
        "\n".join(table),
        *(BRIEFS if briefs is None else briefs),
        "## Out of scope\n\nNothing.",
    ]
    return "\n\n".join(part.strip("\n") for part in parts) + "\n"


def _filed(story: str, numbers: dict[int, int]) -> str:
    """``story`` with the issue number of each slice written into its row, as the agent does."""
    for k, number in numbers.items():
        story, count = re.subn(rf"(?m)^(\| {k} — [^|]*\| )\(to file\)", rf"\g<1>#{number}", story)
        assert count == 1, k
    return story


@pytest.fixture
def gh(monkeypatch: pytest.MonkeyPatch) -> FakeGitHub:
    import utils  # type: ignore[import-not-found]

    fake = FakeGitHub(next_number=500)
    fake.add(N, title="Original title", body="Original request\n", labels=LABELS.split(","))
    monkeypatch.setattr(utils, "run", fake)
    return fake


def _run(capsys: pytest.CaptureFixture[str], tmp_path: Path, story: str | None, *args: str) -> tuple[int, Any]:
    import split_task  # type: ignore[import-not-found]

    path = tmp_path / "story.md"
    if story is not None:
        path.write_text(story, encoding="utf-8")
    with patch.object(split_task, "find_story_file", return_value=path if story is not None else None):
        try:
            rc = split_task.main(["--issue", str(N), *args])
        except SystemExit as exc:  # argparse
            return int(exc.code), None  # type: ignore[arg-type]
    return rc, json.loads(capsys.readouterr().out)


def _writes(gh: FakeGitHub) -> list[list[str]]:
    return [cmd for family in ("create", "post", "patch", "delete") for cmd in gh.select(family)]


def _after_first_create(gh: FakeGitHub, **switches: Any) -> None:
    """Set the fake's switches once its first creation has succeeded."""
    original = gh._on_create

    def on_create(cmd: list[str]) -> subprocess.CompletedProcess[str]:
        result = original(cmd)
        for name, value in switches.items():
            setattr(gh, name, value)
        return result

    gh._on_create = on_create  # type: ignore[method-assign]


def _steps(out: dict[str, Any]) -> list[tuple[str, Any, Any]]:
    return [(entry["step"], entry["slice"], entry["issue"]) for entry in out["failed"]]


def _slices(out: dict[str, Any]) -> list[tuple[int, int, str]]:
    return [(entry["slice"], entry["issue"], entry["status"]) for entry in out["slices"]]


# ---------------------------------------------------------------------------
# AC-1 — the parser and `--check`
# ---------------------------------------------------------------------------


def test_check_prints_the_parsed_plan_without_any_gh_call(
    gh: FakeGitHub, capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    rc, out = _run(capsys, tmp_path, _story(), "--check")

    assert rc == 0
    assert gh.calls == []
    assert set(out) == {"issue", "title", "split_hash", "follow_ups", "slices", "order"}
    assert out["issue"] == N
    assert out["title"] == "Slice one"
    assert re.fullmatch(r"[0-9a-f]{12}", out["split_hash"])
    assert out["follow_ups"] == []
    assert out["order"] == [2, 3]
    assert out["slices"] == [
        {
            "slice": 2,
            "title": "Slice two",
            "labels": ["kind:feature", "target:factory"],
            "body": (
                f"Slice 2 of QS-{N}\n\n## Why this exists\n\nWhy 2.\n\n## Scope\n\n- scope 2\n\n## Done when\n\n- done 2"
            ),
            "blocked_by": f"#{N}",
            "issue": None,
        },
        {
            "slice": 3,
            "title": "Slice three",
            "labels": ["kind:feature", "target:factory"],
            "body": (
                f"Slice 3 of QS-{N}\n\n## Why this exists\n\nWhy 3.\n\n## Scope\n\n- scope 3\n\n## Done when\n\n- done 3"
            ),
            "blocked_by": 2,
            "issue": None,
        },
    ]


def test_check_reads_issue_numbers_follow_ups_and_the_chain_order(
    gh: FakeGitHub, capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    rows = [
        ROWS[0],
        ("2 — Slice two", "#500", "the second part", "slice 3"),
        ("3 — Slice three", "(to file)", "the third part", f"#{N}"),
    ]
    prose = PROSE + "\n\nFollow-ups handed over: #481, #482"
    briefs = [_brief(2, "Slice two", "`kind:feature`, `target:product`"), BRIEFS[1]]

    rc, out = _run(capsys, tmp_path, _story(rows, briefs, prose), "--check")

    assert rc == 0
    assert out["order"] == [3, 2]
    assert out["follow_ups"] == [481, 482]
    assert [(s["slice"], s["issue"], s["blocked_by"]) for s in out["slices"]] == [(2, 500, 3), (3, None, f"#{N}")]
    assert out["slices"][0]["labels"] == ["kind:feature", "target:product"]


def _hash(capsys: pytest.CaptureFixture[str], tmp_path: Path, story: str) -> str:
    rc, out = _run(capsys, tmp_path, story, "--check")
    assert rc == 0, out
    return out["split_hash"]


def test_split_hash_is_stable_and_follows_the_section(
    gh: FakeGitHub, capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    base = _hash(capsys, tmp_path, _story())

    assert _hash(capsys, tmp_path, _story()) == base
    # Writing the issue numbers after a run does not change it …
    assert _hash(capsys, tmp_path, _filed(_story(), {2: 500, 3: 501})) == base
    # … and neither does the story outside the section.
    assert _hash(capsys, tmp_path, _story().replace("1. Something.", "1. Something else.")) == base
    # An edit to a brief, a title, a `Blocked by` cell or the pick changes it.
    edited_brief = _story(briefs=[BRIEFS[0].replace("Why 2.", "Why two."), BRIEFS[1]])
    retitled = _story().replace("Slice three", "Slice 3")
    reordered = _story(
        [
            ROWS[0],
            ("2 — Slice two", "(to file)", "the second part", "slice 3"),
            ("3 — Slice three", "(to file)", "the third part", f"#{N}"),
        ]
    )
    picked = _story(prose=PROSE + "\n\nFollow-ups handed over: #481")
    hashes = {_hash(capsys, tmp_path, story) for story in (edited_brief, retitled, reordered, picked)}
    assert len(hashes) == 4
    assert base not in hashes


def _three(first: str, second: str, third: str) -> list[tuple[str, str, str, str]]:
    return [
        ROWS[0],
        ("2 — Slice two", "(to file)", "the second part", second),
        ("3 — Slice three", "(to file)", "the third part", third),
    ] + ([("4 — Slice four", "(to file)", "the fourth part", first)] if first else [])


_HEADINGS = "#### Why this exists\n\nw\n\n#### Scope\n\ns\n\n#### Done when\n\nd\n"
_HEAD3 = "### Brief of slice 3 — Slice three\n\n"

MALFORMED = {
    "no-section": _story(heading="## Splitting"),
    "section-only-in-a-fence": _story().replace("## Split\n", "```md\n## Split\n```\n"),
    "two-sections": _story() + "\n## Split\n\nAgain.\n",
    "no-table": _story().replace("| Slice | Issue | Delivers | Blocked by |", "| Slice | Issue | What | Blocked by |"),
    "no-separator-row": _story().replace("|---|---|---|---|\n", ""),
    "row-with-5-cells": _story().replace("| the third part |", "| the third | part |"),
    "no-slice-1-row": _story(ROWS[1:]),
    "no-later-row": _story(ROWS[:1], []),
    # Review F-014: one issue cannot be two slices.
    "same-issue-in-two-rows": _story(
        [
            ROWS[0],
            ("2 — Slice two", "#500", "the second part", f"#{N}"),
            ("3 — Slice three", "#500", "the third part", "slice 2"),
        ]
    ),
    # Review F-015: a fence left open would pour the rest of the story into the last brief.
    "open-fence-in-the-last-brief": _story(briefs=[BRIEFS[0], BRIEFS[1] + "\n```python\nnever closed\n"]),
    "open-fence-in-the-prose": _story(prose=PROSE + "\n\n~~~text\nnever closed"),
    "duplicate-slice-id": _story([*ROWS, ("3 — Slice three", "(to file)", "again", "slice 3")]),
    "slice-id-0": _story([*ROWS[:2], ("0 — Slice three", "(to file)", "x", "slice 2")], [BRIEFS[0], _brief(0, "S")]),
    "slice-cell-without-title": _story([*ROWS[:2], ("3", "(to file)", "x", "slice 2")]),
    "row-without-brief": _story(briefs=BRIEFS[:1]),
    "brief-without-row": _story(briefs=[*BRIEFS, _brief(4, "Slice four")]),
    "brief-of-slice-1": _story(briefs=[*BRIEFS, _brief(1, "Slice one")]),
    "brief-twice": _story(briefs=[*BRIEFS, BRIEFS[1]]),
    "title-mismatch": _story(briefs=[BRIEFS[0], _brief(3, "Slice 3")]),
    "bad-issue-cell": _story([*ROWS[:2], ("3 — Slice three", "to file", "x", "slice 2")]),
    "issue-cell-is-the-task": _story([*ROWS[:2], ("3 — Slice three", f"#{N}", "x", "slice 2")]),
    "row-1-issue-is-not-the-task": _story([("1 — Slice one", "#471", "x", "—"), *ROWS[1:]]),
    "row-1-is-blocked": _story([("1 — Slice one", f"#{N}", "x", f"#{N}"), *ROWS[1:]]),
    "bad-blocked-by-cell": _story(_three("", f"#{N}", "after slice 2")),
    "blocked-by-another-issue": _story(_three("", "#471", "slice 2")),
    "blocked-by-slice-1": _story(_three("", f"#{N}", "slice 1")),
    "blocked-by-an-unknown-slice": _story(_three("", f"#{N}", "slice 9")),
    "non-brief-heading": _story(briefs=[*BRIEFS, "### Notes\n\nFree text."]),
    "bad-follow-ups-value": _story(prose=PROSE + "\n\nFollow-ups handed over: 481"),
    "empty-follow-ups-value": _story(prose=PROSE + "\n\nFollow-ups handed over:"),
    "follow-ups-line-in-bold": _story(prose=PROSE + "\n\n**Follow-ups handed over:** #481, #482"),
    "follow-ups-line-as-a-bullet": _story(prose=PROSE + "\n\n- Follow-ups handed over: #481"),
    "follow-ups-line-indented": _story(prose=PROSE + "\n\n  Follow-ups handed over: #481"),
    "follow-ups-line-in-another-case": _story(prose=PROSE + "\n\nfollow-ups handed over: #481"),
    "follow-ups-line-inside-a-sentence": _story(prose=PROSE + " Follow-ups handed over: #481"),
    "two-follow-ups-lines": _story(prose=PROSE + "\n\nFollow-ups handed over: none\nFollow-ups handed over: #481"),
    "two-rows-blocked-by-the-task": _story(_three("", f"#{N}", f"#{N}")),
    "no-row-blocked-by-the-task": _story(_three("", "slice 3", "slice 2")),
    "a-cycle": _story(_three("slice 3", f"#{N}", "slice 4"), [*BRIEFS, _brief(4, "Slice four")]),
    "a-slice-blocks-two-rows": _story(_three("slice 2", f"#{N}", "slice 2"), [*BRIEFS, _brief(4, "Slice four")]),
    "a-row-blocked-by-itself": _story(_three("", f"#{N}", "slice 3")),
    "no-labels": _story(briefs=[BRIEFS[0], _HEAD3 + _HEADINGS]),
    "labels-after-two-blank-lines": _story(briefs=[BRIEFS[0], _HEAD3 + f"\nLabels: {LABELS}\n\n" + _HEADINGS]),
    "labels-without-a-target": _story(briefs=[BRIEFS[0], _brief(3, "Slice three", "kind:feature")]),
    "labels-with-two-targets": _story(
        briefs=[BRIEFS[0], _brief(3, "Slice three", "kind:feature,target:factory,target:product")]
    ),
    "labels-of-a-bug": _story(briefs=[BRIEFS[0], _brief(3, "Slice three", "kind:bug,target:factory")]),
    "labels-without-a-kind": _story(briefs=[BRIEFS[0], _brief(3, "Slice three", "target:factory,scale:epic")]),
    "text-before-the-first-heading": _story(
        briefs=[BRIEFS[0], BRIEFS[1].replace("#### Why this exists", "Intro.\n\n#### Why this exists")]
    ),
    "missing-heading": _story(briefs=[BRIEFS[0], BRIEFS[1].replace("#### Scope\n", "")]),
    "extra-heading": _story(briefs=[BRIEFS[0], BRIEFS[1] + "\n#### Notes\n\nn\n"]),
    "headings-out-of-order": _story(
        briefs=[BRIEFS[0], BRIEFS[1].replace("#### Scope", "#### X").replace("#### Done when", "#### Scope")]
    ),
}


@pytest.mark.parametrize(
    "labels",
    ["kind:feature,target:factory", "kind:feature,target:factory,scale:task", "target:product, kind:feature"],
)
@pytest.mark.parametrize("extra", ["", "\nRefs #12\n"], ids=["plain", "with-refs"])
def test_brief_labels_two_axes(
    gh: FakeGitHub, capsys: pytest.CaptureFixture[str], tmp_path: Path, labels: str, extra: str
) -> None:
    """QS-473 (AC-9, C10): a brief's labels are a two-axis declaration
    holding ``kind:feature`` — ``scale:task`` neither required nor refused —
    and a ``Refs #N`` in its text is accepted."""
    rc, _out = _run(capsys, tmp_path, _story(briefs=[BRIEFS[0], _brief(3, "Slice three", labels) + extra]), "--check")
    assert rc == 0
    rc, _out = _run(capsys, tmp_path, _story(briefs=[BRIEFS[0], _brief(3, "Slice three", "kind:bug,target:factory")]), "--check")
    assert rc != 0


@pytest.mark.parametrize("name", sorted(MALFORMED))
def test_check_refuses_a_malformed_section(
    gh: FakeGitHub, capsys: pytest.CaptureFixture[str], tmp_path: Path, name: str
) -> None:
    rc, out = _run(capsys, tmp_path, MALFORMED[name], "--check")

    assert rc == 2, out
    assert set(out) == {"error", "detail"}
    assert out["detail"]
    assert gh.calls == []


def test_a_closed_fence_at_the_end_of_the_story_is_not_an_open_one(
    gh: FakeGitHub, capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    """Review F-015: only a fence that is never closed is refused."""
    closed = BRIEFS[1] + "\n```python\nprint('closed')\n```\n"
    story = _story(briefs=[BRIEFS[0], closed]).replace("## Out of scope\n\nNothing.\n", "")
    assert story.rstrip().endswith("```")

    rc, out = _run(capsys, tmp_path, story, "--check")

    assert rc == 0, out
    assert out["slices"][1]["body"].endswith("```python\nprint('closed')\n```")
    # A fence left open in a later section is not the section's business.
    later = _story() + "\n## Notes\n\n```text\nnever closed\n"
    rc, out = _run(capsys, tmp_path, later, "--check")
    assert rc == 0, out
    assert "never closed" not in json.dumps(out)


def test_check_refuses_a_missing_story(gh: FakeGitHub, capsys: pytest.CaptureFixture[str], tmp_path: Path) -> None:
    rc, out = _run(capsys, tmp_path, None, "--check")

    assert rc == 2
    assert set(out) == {"error", "detail"}
    assert gh.calls == []


def test_a_brief_keeps_fenced_headings_deeper_headings_and_other_issues(
    gh: FakeGitHub, capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    tail = (
        "\n##### Detail\n\nSee #467 and QS-471.\n\n"
        "```markdown\n## Split\n### Brief of slice 9 — no\n#### Scope\nLabels: x\n| 7 — x | #1 | y | #2 |\n```\n"
    )
    story = _story(briefs=[BRIEFS[0] + tail, BRIEFS[1]])

    rc, out = _run(capsys, tmp_path, story, "--check")

    assert rc == 0, out
    body = out["slices"][0]["body"]
    assert body.endswith(tail.rstrip("\n"))
    assert body.count("\n## ") == 4  # the three headings, and the fenced line left as it is
    assert "#### Scope\nLabels: x" in body
    assert "##### Detail" in body


def test_check_reads_the_story_of_the_issue_by_default(
    gh: FakeGitHub, capsys: pytest.CaptureFixture[str], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import split_task  # type: ignore[import-not-found]

    import utils  # type: ignore[import-not-found]

    monkeypatch.setattr(utils, "get_repo_root", lambda: tmp_path)
    assert split_task.main(["--issue", str(N), "--check"]) == 2
    assert "story" in json.loads(capsys.readouterr().out)["error"]

    stories = tmp_path / "docs" / "stories"
    stories.mkdir(parents=True)
    (stories / f"QS-{N}.story.md").write_text(_story(), encoding="utf-8")

    assert split_task.main(["--issue", str(N), "--check"]) == 0
    assert json.loads(capsys.readouterr().out)["order"] == [2, 3]


@pytest.mark.parametrize("argv", [["--check", "--handover"], ["--issue", "0"], ["--nope"]])
def test_bad_arguments_exit_2(
    gh: FakeGitHub, capsys: pytest.CaptureFixture[str], tmp_path: Path, argv: list[str]
) -> None:
    rc, out = _run(capsys, tmp_path, _story(), *argv)

    assert (rc, out) == (2, None)
    assert gh.calls == []


# ---------------------------------------------------------------------------
# AC-2 — a real run
# ---------------------------------------------------------------------------


def _block(*lines: str, eol: str = "\n") -> str:
    header = "**Links** — kept by the pipeline; GitHub's own links are the truth."
    return eol.join(["<!-- qs-links:start -->", header, *lines, "<!-- qs-links:end -->"])


def test_run_files_the_chain_then_retitles_the_task(
    gh: FakeGitHub, capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    briefs = [BRIEFS[0], _brief(3, "Slice three", "kind:feature, target:product")]

    rc, out = _run(capsys, tmp_path, _story(briefs=briefs))

    assert rc == 0, out
    assert out == {
        "issue": N,
        "title": "Slice one",
        "started": True,
        "retitle": "updated",
        "retitled": True,
        "marked": True,
        "slices": [
            {
                "slice": 2,
                "issue": 500,
                "title": "Slice two",
                "status": "created",
                "duplicates": [],
                "links": [
                    {"type": "parent", "target": N, "status": "added", "detail": ""},
                    {"type": "blocked_by", "target": N, "status": "added", "detail": ""},
                ],
                "text": "updated",
            },
            {
                "slice": 3,
                "issue": 501,
                "title": "Slice three",
                "status": "created",
                "duplicates": [],
                "links": [
                    {"type": "parent", "target": N, "status": "added", "detail": ""},
                    {"type": "blocked_by", "target": 500, "status": "added", "detail": ""},
                ],
                "text": "updated",
            },
        ],
        "handed_over": [],
        "failed": [],
    }
    two, three = gh.issue(500), gh.issue(501)
    assert (two.title, three.title) == ("Slice two", "Slice three")
    assert two.labels == ["kind:feature", "target:factory"]
    assert three.labels == ["kind:feature", "target:product"]
    assert two.body == (
        f"Slice 2 of QS-{N}\n\n## Why this exists\n\nWhy 2.\n\n## Scope\n\n- scope 2\n\n## Done when\n\n- done 2\n\n"
        + _block(f"- Born from: #{N}", f"- Blocked by: #{N}")
    )
    assert three.body.startswith(f"Slice 3 of QS-{N}\n\n## Why this exists\n")
    assert three.body.endswith(_block(f"- Born from: #{N}", "- Blocked by: #500"))
    assert (gh.parent_of(500), gh.blockers_of(500)) == (N, [N])
    assert (gh.parent_of(501), gh.blockers_of(501)) == (N, [500])
    # The task changes only once its slices exist, in one PATCH.
    task_patches = [cmd for cmd in gh.select("patch") if cmd[4].endswith(f"/{N}")]
    assert len(task_patches) == 1
    assert "title=Slice one" in task_patches[0]
    assert gh.calls.index(task_patches[0]) > gh.calls.index(gh.select("create")[-1])
    assert gh.issue(N).title == "Slice one"
    assert gh.issue(N).body == MARKER + "\n\nOriginal request\n"


def test_run_keeps_the_line_ending_of_the_task_body(
    gh: FakeGitHub, capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    gh.issue(N).body = "Original\r\nrequest\r\n"

    rc, _out = _run(capsys, tmp_path, _story())

    assert rc == 0
    assert gh.issue(N).body == MARKER + "\r\n\r\nOriginal\r\nrequest\r\n"


# ---------------------------------------------------------------------------
# AC-3 — re-runs and failures
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("numbers_written", [True, False], ids=["by-number", "by-title"])
def test_a_re_run_after_a_complete_run_writes_nothing(
    gh: FakeGitHub, capsys: pytest.CaptureFixture[str], tmp_path: Path, numbers_written: bool
) -> None:
    rc, _out = _run(capsys, tmp_path, _story())
    assert rc == 0
    gh.calls.clear()
    story = _filed(_story(), {2: 500, 3: 501}) if numbers_written else _story()

    rc, out = _run(capsys, tmp_path, story)

    assert rc == 0, out
    assert _writes(gh) == []
    assert _slices(out) == [(2, 500, "adopted"), (3, 501, "adopted")]
    assert [link["status"] for entry in out["slices"] for link in entry["links"]] == ["already"] * 4
    assert [entry["text"] for entry in out["slices"]] == ["unchanged", "unchanged"]
    assert (out["retitle"], out["retitled"], out["marked"], out["started"]) == ("unchanged", False, False, True)
    assert out["failed"] == []


@pytest.mark.parametrize(
    "switch",
    [{"fail_create_at": 2}, {"explode": {"create"}}, {"create_answer": "created, but no URL\n"}],
    ids=["non-zero", "os-error", "unparseable-url"],
)
def test_a_failed_creation_after_one_stops_before_the_retitle(
    gh: FakeGitHub, capsys: pytest.CaptureFixture[str], tmp_path: Path, switch: dict[str, Any]
) -> None:
    _after_first_create(gh, **switch)

    rc, out = _run(capsys, tmp_path, _story())

    assert rc == 3
    assert _slices(out) == [(2, 500, "created")]
    assert _steps(out) == [("create", 3, None)]
    assert out["failed"][0]["detail"]
    assert (out["retitle"], out["retitled"], out["marked"], out["started"]) == ("not-reached", False, False, True)
    assert out["handed_over"] == []
    assert gh.issue(N).title == "Original title"
    assert gh.issue(N).body == "Original request\n"


def test_a_re_run_after_a_failed_creation_adopts_and_goes_on(
    gh: FakeGitHub, capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    gh.fail_create_at = 2
    rc, _out = _run(capsys, tmp_path, _story())
    assert rc == 3
    gh.fail_create_at = None

    rc, out = _run(capsys, tmp_path, _filed(_story(), {2: 500}))

    assert rc == 0, out
    assert _slices(out) == [(2, 500, "adopted"), (3, 501, "created")]
    assert gh.blockers_of(501) == [500]
    assert out["retitle"] == "updated"
    assert gh.issue(N).body.startswith(MARKER)


def test_a_failed_first_creation_leaves_github_untouched(
    gh: FakeGitHub, capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    gh.refuse = {"create"}

    rc, out = _run(capsys, tmp_path, _story())

    assert rc == 1
    assert out["started"] is False
    assert out["slices"] == []
    assert _steps(out) == [("create", 2, None)]
    assert out["retitle"] == "not-reached"
    assert _writes(gh) == gh.select("create")
    assert gh.issue(N).title == "Original title"
    assert gh.issue(N).body == "Original request\n"


def test_a_first_creation_with_an_unparseable_url_counts_as_started(
    gh: FakeGitHub, capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    """``gh`` created the issue; only its number is unknown — never a plain drop."""
    gh.create_answer = "created, but no URL\n"

    rc, out = _run(capsys, tmp_path, _story())

    assert rc == 3
    assert out["started"] is True
    assert _steps(out) == [("create", 2, None)]


@pytest.mark.parametrize("how", ["refuse", "explode"])
def test_started_is_true_when_the_read_of_a_re_run_fails(
    gh: FakeGitHub, capsys: pytest.CaptureFixture[str], tmp_path: Path, how: str
) -> None:
    gh.fail_create_at = 2
    rc, _out = _run(capsys, tmp_path, _story())
    assert rc == 3
    gh.calls.clear()
    setattr(gh, how, {f"read:{N}"})

    rc, out = _run(capsys, tmp_path, _filed(_story(), {2: 500}))

    assert rc == 1
    assert out["started"] is True
    assert set(out) == {"issue", "title", "started", "retitle", "retitled", "marked", "slices", "handed_over", "failed"}
    assert _steps(out) == [("read", None, N)]
    assert out["retitle"] == "not-reached"
    assert _writes(gh) == []


@pytest.mark.parametrize(
    ("story", "started"),
    [
        (_filed(MALFORMED["row-without-brief"], {2: 500}), True),
        (MALFORMED["row-without-brief"], None),
        (MALFORMED["no-section"], None),
        (None, None),
        # Review F-018: every malformed form with a filed row says `true` — two sections,
        # and a fence left open after the table, included.
        (_filed(MALFORMED["two-sections"], {2: 500}), True),
        (MALFORMED["two-sections"], None),
        (_filed(MALFORMED["open-fence-in-the-last-brief"], {3: 501}), True),
    ],
    ids=[
        "malformed-with-a-number",
        "malformed",
        "no-section",
        "no-story",
        "two-sections-with-a-number",
        "two-sections",
        "open-fence-with-a-number",
    ],
)
def test_a_real_run_stopped_before_github_reports_started(
    gh: FakeGitHub, capsys: pytest.CaptureFixture[str], tmp_path: Path, story: str | None, started: bool | None
) -> None:
    rc, out = _run(capsys, tmp_path, story)

    assert rc == 2
    assert set(out) == {"error", "detail", "started"}
    assert out["started"] is started
    assert gh.calls == []


@pytest.mark.parametrize("key", ["bulk", f"read:{N}"])
def test_started_is_unknown_when_a_first_read_fails(
    gh: FakeGitHub, capsys: pytest.CaptureFixture[str], tmp_path: Path, key: str
) -> None:
    gh.refuse = {key}

    rc, out = _run(capsys, tmp_path, _story())

    assert rc == 1
    assert out["started"] is None
    assert [entry["step"] for entry in out["failed"]] == ["read"]
    assert _writes(gh) == []


def test_a_failed_candidate_read_exits_1_without_a_write(
    gh: FakeGitHub, capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    gh.add(480, title="Slice three", body=f"Slice 3 of QS-{N}\n", parent=N)
    gh.explode = {"read:480"}

    rc, out = _run(capsys, tmp_path, _story())

    assert rc == 1
    assert _steps(out) == [("read", 3, 480)]
    assert out["started"] is None
    assert out["slices"] == []
    assert _writes(gh) == []


def test_a_filed_slice_is_adopted_by_its_number(
    gh: FakeGitHub, capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    # Slice 2: closed, no parent (its parent link failed), retitled by hand — its first line says what it is.
    gh.add(480, title="Renamed by hand", body=f"Slice 2 of QS-{N}\n\ntext\n", state="CLOSED")
    # Slice 3: its body was rewritten — its title says what it is.
    gh.add(481, title="Slice three", body="Rewritten.\n", parent=N)

    rc, out = _run(capsys, tmp_path, _filed(_story(), {2: 480, 3: 481}))

    assert rc == 0, out
    assert _slices(out) == [(2, 480, "adopted"), (3, 481, "adopted")]
    assert gh.select("create") == []
    assert (gh.parent_of(480), gh.blockers_of(480)) == (N, [N])
    assert (gh.parent_of(481), gh.blockers_of(481)) == (N, [480])
    # A filed brief is frozen: adoption rewrites neither the title nor the text.
    assert gh.issue(480).title == "Renamed by hand"
    assert gh.issue(481).body.startswith("Rewritten.\n")


def test_a_closed_issue_is_never_the_last_slice(
    gh: FakeGitHub, capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    """Review F-002: the hand-over to a closed last slice would hold nothing."""
    gh.add(600, title="Waits for the task", blocked_by=[N])
    gh.add(481, title="Slice three", body=f"Slice 3 of QS-{N}\n", parent=N, state="CLOSED", state_reason="NOT_PLANNED")

    rc, out = _run(capsys, tmp_path, _filed(_story(), {3: 481}))

    assert rc == 1
    assert _steps(out) == [("adopt", 3, 481)]
    assert "closed" in out["failed"][0]["detail"]
    assert out["started"] is True
    assert out["slices"] == []
    assert _writes(gh) == []  # slice 2, earlier in the chain, is not created
    assert gh.blockers_of(600) == [N]


def test_a_filed_slice_that_was_itself_split_is_adopted(
    gh: FakeGitHub, capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    marker_of_480 = "> Narrowed to slice 1 — the later slices are its sub-issues (story QS-480, section Split)."
    gh.add(480, title="A narrower title", body=f"{marker_of_480}\r\n\r\nSlice 2 of QS-{N}\r\n\r\ntext", parent=N)

    rc, out = _run(capsys, tmp_path, _filed(_story(), {2: 480}))

    assert rc == 0, out
    assert _slices(out) == [(2, 480, "adopted"), (3, 500, "created")]


@pytest.mark.parametrize(
    "setup",
    [
        {"title": "Slice three", "body": f"Slice 3 of QS-{N}\n", "parent": 467},
        {"title": "Something else", "body": "Something else.\n", "parent": N},
        {"title": "Slice two", "body": f"Slice 2 of QS-{N}\n", "parent": N},
        {"title": "Other", "body": "> Narrowed to slice 1 — x\n\nSlice 3 of QS-471\n", "parent": N},
    ],
    ids=["another-parent", "not-a-slice", "another-slice", "slice-of-another-task"],
)
def test_a_number_that_is_not_the_slice_stops_before_any_write(
    gh: FakeGitHub, capsys: pytest.CaptureFixture[str], tmp_path: Path, setup: dict[str, Any]
) -> None:
    gh.add(467)
    gh.add(481, **setup)

    rc, out = _run(capsys, tmp_path, _filed(_story(), {3: 481}))

    assert rc == 1
    assert _steps(out) == [("adopt", 3, 481)]
    assert out["started"] is True
    assert out["slices"] == []
    assert _writes(gh) == []  # slice 2, earlier in the chain, is not created


def test_a_bad_follow_up_pick_stops_before_any_write(
    gh: FakeGitHub, capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    gh.add(610, title="Free follow-up", parent=N)  # a sub-issue, not blocked by the task
    gh.add(611, title="Someone else's", parent=467, blocked_by=[N])  # blocked, not a sub-issue
    gh.add(612, title="Closed", parent=N, blocked_by=[N], state="CLOSED")
    prose = PROSE + "\n\nFollow-ups handed over: #610, #611, #612, #699"

    rc, out = _run(capsys, tmp_path, _story(prose=prose))

    assert rc == 1
    assert _steps(out) == [
        ("hand-over", None, 610),
        ("hand-over", None, 611),
        ("hand-over", None, 612),
        ("hand-over", None, 699),
    ]
    assert out["started"] is False
    assert _writes(gh) == []


def test_a_slice_of_the_chain_is_never_a_picked_follow_up(
    gh: FakeGitHub, capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    gh.add(480, title="Slice two", body=f"Slice 2 of QS-{N}\n", parent=N, blocked_by=[N])
    prose = PROSE + "\n\nFollow-ups handed over: #480"

    rc, out = _run(capsys, tmp_path, _story(prose=prose))

    assert rc == 1
    assert _steps(out) == [("hand-over", None, 480)]
    assert _writes(gh) == []


def test_adoption_by_title_needs_the_first_line(
    gh: FakeGitHub, capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    gh.add(480, title="Slice two", body="An unrelated issue with the same title.\n")
    gh.add(481, title="Slice two", body=f"Slice 2 of QS-{N}\n", parent=467)  # another task's child
    gh.add(482, title="Slice two", body=f"Slice 2 of QS-{N}\n", state="CLOSED")  # not in the open list

    rc, out = _run(capsys, tmp_path, _story())

    assert rc == 0, out
    assert _slices(out) == [(2, 500, "created"), (3, 501, "created")]
    assert [number for number in (480, 481, 482) if gh.parent_of(number) == N] == []


def test_adoption_by_title_takes_the_lowest_number_and_lists_the_others(
    gh: FakeGitHub, capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    for number in (483, 481, 482):
        gh.add(number, title="Slice two", body=f"Slice 2 of QS-{N}\n\ntext\n", parent=N if number != 482 else None)

    rc, out = _run(capsys, tmp_path, _story())

    assert rc == 0, out
    assert _slices(out) == [(2, 481, "adopted"), (3, 500, "created")]
    assert out["slices"][0]["duplicates"] == [482, 483]
    assert gh.blockers_of(500) == [481]
    assert gh.blockers_of(482) == []


def test_a_failed_link_is_recorded_and_the_run_goes_on(
    gh: FakeGitHub, capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    gh.refuse = {f"post-blocker:{N}"}

    rc, out = _run(capsys, tmp_path, _story())

    assert rc == 3
    assert _slices(out) == [(2, 500, "created"), (3, 501, "created")]
    assert _steps(out) == [("link", 2, 500)]
    assert out["retitle"] == "updated"
    assert gh.blockers_of(501) == [500]


def test_a_text_copy_that_raises_is_recorded_and_the_run_goes_on(
    gh: FakeGitHub, capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    gh.explode = {"patch"}

    rc, out = _run(capsys, tmp_path, _story())

    assert rc == 3
    assert _slices(out) == [(2, 500, "created"), (3, 501, "created")]
    assert _steps(out) == [("text", 2, 500), ("text", 3, 501), ("retitle", None, N)]
    assert out["retitle"] == "failed"
    assert out["started"] is True


def test_a_failure_in_a_run_that_writes_nothing_exits_1(
    gh: FakeGitHub, capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    """The twin of the two tests above: every slice adopted, every link there."""
    rc, _out = _run(capsys, tmp_path, _story())
    assert rc == 0
    gh.issue(501).body = f"Slice 3 of QS-{N}\n\nIts text copy was removed by hand.\n"
    gh.calls.clear()
    gh.explode = {"patch"}

    rc, out = _run(capsys, tmp_path, _filed(_story(), {2: 500, 3: 501}))

    assert rc == 1
    assert _steps(out) == [("text", 3, 501)]
    assert [link["status"] for entry in out["slices"] for link in entry["links"]] == ["already"] * 4
    assert out["retitle"] == "unchanged"
    assert out["started"] is True


@pytest.mark.parametrize("how", ["refuse", "explode"])
def test_an_adopted_slice_whose_links_cannot_be_read_is_recorded(
    gh: FakeGitHub, capsys: pytest.CaptureFixture[str], tmp_path: Path, how: str
) -> None:
    gh.add(480, title="Slice two", body=f"Slice 2 of QS-{N}\n", parent=N, blocked_by=[N])
    reads = {"count": 0}
    original = gh._on_read

    def on_read(cmd: list[str]) -> subprocess.CompletedProcess[str]:
        if "number=480" in cmd:
            reads["count"] += 1
            if reads["count"] == 2:  # the read of step 1 passed; `add_links` reads again
                setattr(gh, how, {"read:480"})
        return original(cmd)

    gh._on_read = on_read  # type: ignore[method-assign]

    rc, out = _run(capsys, tmp_path, _filed(_story(), {2: 480}))

    assert rc == 3
    assert _slices(out) == [(2, 480, "adopted"), (3, 500, "created")]
    assert _steps(out) == [("link", 2, 480), ("link", 2, 480), ("text", 2, 480)]
    assert [link["status"] for link in out["slices"][0]["links"]] == ["failed", "failed"]
    assert out["slices"][0]["text"] == "failed"


def test_a_refused_retitle_is_recorded_and_stops_before_the_hand_over(
    gh: FakeGitHub, capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    gh.add(600, title="Waits for the task", blocked_by=[N])
    gh.concurrent_edit = "edited in the web UI"
    gh.concurrent_edit_on = N

    rc, out = _run(capsys, tmp_path, _story())

    assert rc == 3
    assert _slices(out) == [(2, 500, "created"), (3, 501, "created")]
    assert _steps(out) == [("retitle", None, N)]
    assert (out["retitle"], out["retitled"], out["marked"]) == ("failed", False, False)
    assert out["handed_over"] == []
    assert gh.blockers_of(600) == [N]
    assert gh.issue(N).title == "Original title"


@pytest.mark.parametrize("marked", [False, True])
def test_a_bug_never_splits(gh: FakeGitHub, capsys: pytest.CaptureFixture[str], tmp_path: Path, marked: bool) -> None:
    gh.issue(N).labels = ["kind:bug", "target:factory"]
    if marked:
        gh.issue(N).body = MARKER + "\n\nOriginal request\n"

    rc, out = _run(capsys, tmp_path, _story())

    assert rc == 2
    assert set(out) == {"error", "detail", "started"}
    assert "bug" in out["error"]
    assert out["started"] is (True if marked else None)
    assert _writes(gh) == []
    assert gh.select("bulk") == []


# ---------------------------------------------------------------------------
# AC-4 — the hand-over
# ---------------------------------------------------------------------------


def _waiting(gh: FakeGitHub) -> None:
    gh.add(467, title="The parent task")
    gh.add(600, title="Waits, no parent", blocked_by=[N])
    gh.add(601, title="Waits, another parent", parent=467, blocked_by=[N], body="Text\n")
    gh.add(602, title="Waits for something else", blocked_by=[467])
    gh.add(603, title="Waited, closed", blocked_by=[N], state="CLOSED")
    gh.add(610, title="Follow-up, picked", parent=N, blocked_by=[N])
    gh.add(611, title="Follow-up, not picked", parent=N, blocked_by=[N])
    gh.add(612, title="Follow-up, free", parent=N)
    gh.add(613, title="Follow-up, closed", parent=N, blocked_by=[N], state="CLOSED")


def test_the_last_slice_is_handed_over(gh: FakeGitHub, capsys: pytest.CaptureFixture[str], tmp_path: Path) -> None:
    _waiting(gh)
    prose = PROSE + "\n\nFollow-ups handed over: #610"

    rc, out = _run(capsys, tmp_path, _story(prose=prose))

    assert rc == 0, out
    assert out["handed_over"] == [
        {
            "issue": number,
            "links": [{"type": "blocked_by", "target": 501, "status": "added", "detail": ""}],
            "text": "updated",
        }
        for number in (600, 601, 610)
    ]
    assert gh.blockers_of(600) == [N, 501]  # links are only added
    assert gh.blockers_of(601) == [N, 501]
    assert gh.blockers_of(610) == [N, 501]
    assert gh.issue(601).body == "Text\n\n" + _block("- Born from: #467", f"- Blocked by: #{N}, #501")
    for untouched, blockers in ((602, [467]), (603, [N]), (611, [N]), (612, []), (613, [N])):
        assert gh.blockers_of(untouched) == blockers
    assert gh.blockers_of(500) == [N]  # the chain's own slices are never handed over
    assert gh.blockers_of(501) == [500]


@pytest.mark.parametrize("prose", [PROSE, PROSE + "\n\nFollow-ups handed over: none"], ids=["no-line", "none"])
def test_no_follow_up_is_handed_over_without_a_pick(
    gh: FakeGitHub, capsys: pytest.CaptureFixture[str], tmp_path: Path, prose: str
) -> None:
    _waiting(gh)

    rc, out = _run(capsys, tmp_path, _story(prose=prose))

    assert rc == 0, out
    assert [entry["issue"] for entry in out["handed_over"]] == [600, 601]
    assert gh.blockers_of(610) == [N]
    assert gh.blockers_of(611) == [N]


def test_an_adopted_slice_without_a_parent_is_not_handed_over(
    gh: FakeGitHub, capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    """Blocked by the task, not a sub-issue of it — but a slice of the chain."""
    gh.add(480, title="Slice two", body=f"Slice 2 of QS-{N}\n", blocked_by=[N])

    rc, out = _run(capsys, tmp_path, _filed(_story(), {2: 480}))

    assert rc == 0, out
    assert out["handed_over"] == []
    assert gh.blockers_of(480) == [N]


def test_a_failed_hand_over_is_recorded_and_the_run_goes_on(
    gh: FakeGitHub, capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    _waiting(gh)
    gh.refuse = {"post-blocker:501"}  # the last slice is posted as a blocker by the hand-over only

    rc, out = _run(capsys, tmp_path, _story())

    assert rc == 3
    assert _steps(out) == [("hand-over", None, 600), ("hand-over", None, 601)]
    assert [entry["issue"] for entry in out["handed_over"]] == [600, 601]
    assert out["retitle"] == "updated"


def test_a_re_run_whose_only_failure_is_a_hand_over_link_exits_1(
    gh: FakeGitHub, capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    rc, _out = _run(capsys, tmp_path, _story())
    assert rc == 0
    gh.add(600, title="Waits, no parent", blocked_by=[N])
    gh.calls.clear()
    gh.explode = {"read:600"}

    rc, out = _run(capsys, tmp_path, _filed(_story(), {2: 500, 3: 501}))

    assert rc == 1
    assert _steps(out) == [("hand-over", None, 600), ("hand-over", None, 600)]
    assert out["handed_over"][0]["text"] == "failed"
    assert _writes(gh) == []


def test_handover_previews_both_groups_and_writes_nothing(
    gh: FakeGitHub, capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    _waiting(gh)
    gh.add(480, title="Slice two", body=f"Slice 2 of QS-{N}\n", blocked_by=[N])
    gh.add(481, title="Slice three", body=f"Slice 3 of QS-{N}\n", parent=N, blocked_by=[N])

    rc, out = _run(capsys, tmp_path, _filed(_story(), {2: 480, 3: 481}), "--handover")

    assert rc == 0
    assert out == {
        "issue": N,
        "handed_over": [
            {"issue": 600, "title": "Waits, no parent"},
            {"issue": 601, "title": "Waits, another parent"},
        ],
        "follow_ups": [
            {"issue": 610, "title": "Follow-up, picked"},
            {"issue": 611, "title": "Follow-up, not picked"},
        ],
    }
    assert gh.calls == gh.select("bulk")


@pytest.mark.parametrize("story", [None, MALFORMED["no-section"]], ids=["no-story", "no-section"])
def test_handover_works_without_a_split(
    gh: FakeGitHub, capsys: pytest.CaptureFixture[str], tmp_path: Path, story: str | None
) -> None:
    _waiting(gh)

    rc, out = _run(capsys, tmp_path, story, "--handover")

    assert rc == 0
    assert [entry["issue"] for entry in out["handed_over"]] == [600, 601]
    assert [entry["issue"] for entry in out["follow_ups"]] == [610, 611]
    assert "started" not in out


def test_handover_refuses_a_malformed_split(gh: FakeGitHub, capsys: pytest.CaptureFixture[str], tmp_path: Path) -> None:
    rc, out = _run(capsys, tmp_path, MALFORMED["row-without-brief"], "--handover")

    assert rc == 2
    assert set(out) == {"error", "detail"}
    assert gh.calls == []


@pytest.mark.parametrize("how", ["refuse", "explode"])
def test_handover_read_failure_exits_1(
    gh: FakeGitHub, capsys: pytest.CaptureFixture[str], tmp_path: Path, how: str
) -> None:
    setattr(gh, how, {"bulk"})

    rc, out = _run(capsys, tmp_path, _story(), "--handover")

    assert rc == 1
    assert set(out) == {"error", "detail"}


def test_handover_reads_the_story_of_the_issue_by_default(
    gh: FakeGitHub, capsys: pytest.CaptureFixture[str], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import split_task  # type: ignore[import-not-found]

    import utils  # type: ignore[import-not-found]

    monkeypatch.setattr(utils, "get_repo_root", lambda: tmp_path)
    gh.add(600, title="Waits, no parent", blocked_by=[N])

    assert split_task.main(["--issue", str(N), "--handover"]) == 0
    assert [entry["issue"] for entry in json.loads(capsys.readouterr().out)["handed_over"]] == [600]


# ---------------------------------------------------------------------------
# AC-5 — a second split
# ---------------------------------------------------------------------------


def test_a_second_split_inserts_the_new_slice_right_after_slice_1(
    gh: FakeGitHub, capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    rc, _out = _run(capsys, tmp_path, _story())
    assert rc == 0
    gh.add(600, title="Waits, no parent", blocked_by=[N, 501])  # handed over by the first split
    gh.calls.clear()
    rows = [
        ROWS[0],
        ("2 — Slice two", "#500", "the second part", "slice 4"),
        ("3 — Slice three", "#501", "the third part", "slice 2"),
        ("4 — Slice four", "(to file)", "peeled off slice 1", f"#{N}"),
    ]
    story = _story(rows, [*BRIEFS, _brief(4, "Slice four")])

    rc, out = _run(capsys, tmp_path, story)

    assert rc == 0, out
    assert _slices(out) == [(4, 502, "created"), (2, 500, "adopted"), (3, 501, "adopted")]
    assert (gh.parent_of(502), gh.blockers_of(502)) == (N, [N])
    assert gh.blockers_of(500) == [N, 502]  # the first slice already filed waits for the new one
    assert gh.blockers_of(501) == [500]
    assert gh.issue(500).body.endswith(_block(f"- Born from: #{N}", f"- Blocked by: #{N}, #502"))
    assert out["retitle"] == "unchanged"
    assert gh.select("create")[0][gh.select("create")[0].index("--title") + 1] == "Slice four"
    assert [entry["links"][0]["status"] for entry in out["handed_over"]] == ["already"]

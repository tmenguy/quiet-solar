"""Tests for ``scripts/qs/create_pr.py`` — the Lane note (QS-332 B5).

Machine-owned, no agent involvement: a cross-target diff injects a
``## Lane note`` section recomputed from ``targets.classify`` — never
relayed from gate output. The PR body always holds ``Fixes #<issue>``
and never a ``Refs`` line of the script's own (QS-473 C6).
"""

from __future__ import annotations

import json
import subprocess
from typing import Any

import pytest

PR_URL = "https://github.com/tmenguy/quiet-solar/pull/99\n"

GIT_BRANCH = ["git", "branch", "--show-current"]
GIT_PUSH = ["git", "push", "-u"]
GIT_DIFF = ["git", "diff", "--name-only"]
GH_PR_LIST = ["gh", "pr", "list"]
GH_PR_CREATE = ["gh", "pr", "create"]
GH_ISSUE_VIEW = ["gh", "issue", "view"]


def _make_fake_run(
    *,
    issue_body: str = "",
    issue_labels: list[str] | None = None,
    changed_files: list[str] | None = None,
    issue_view_rc: int = 0,
    null_labels: bool = False,
):
    """Return ``(fake_run, seen)``; ``seen`` records every command.

    ``null_labels`` emits a literal JSON ``"labels": null`` (what the API
    can actually return), which is NOT the same as an empty list — see
    the review-fix #03 test below.
    """
    seen: list[list[str]] = []

    def fake_run(cmd: list[str], **_kwargs: Any) -> subprocess.CompletedProcess[str]:
        seen.append(list(cmd))
        head = cmd[:3]
        if head == GIT_BRANCH:
            return subprocess.CompletedProcess(cmd, 0, stdout="QS_42\n", stderr="")
        if head == GH_PR_LIST:
            return subprocess.CompletedProcess(cmd, 0, stdout="[]", stderr="")
        if head == GIT_PUSH:
            return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")
        if head == GIT_DIFF:
            return subprocess.CompletedProcess(
                cmd, 0, stdout="\n".join(changed_files or []) + "\n", stderr=""
            )
        if head == GH_ISSUE_VIEW:
            payload = json.dumps(
                {
                    "body": issue_body,
                    "labels": None
                    if null_labels
                    else [{"name": name} for name in (issue_labels or [])],
                }
            )
            return subprocess.CompletedProcess(
                cmd, issue_view_rc, stdout=payload, stderr=""
            )
        if head == GH_PR_CREATE:
            return subprocess.CompletedProcess(cmd, 0, stdout=PR_URL, stderr="")
        raise AssertionError(f"unexpected command: {cmd}")

    return fake_run, seen


def _created_body(seen: list[list[str]]) -> str:
    create = next(cmd for cmd in seen if cmd[:3] == GH_PR_CREATE)
    return create[create.index("--body") + 1]


def _run_main(monkeypatch: pytest.MonkeyPatch, fake_run, argv: list[str] | None = None) -> None:
    import create_pr
    import utils

    monkeypatch.setattr(utils, "run", fake_run)
    monkeypatch.setattr(
        "sys.argv",
        ["create_pr.py", "--title", "t", "--summary", "- s", "--risk", "LOW", *(argv or [])],
    )
    create_pr.main()


def _expected_plain_body() -> str:
    """Today's body, byte-for-byte, for issue 42 / summary '- s' / risk LOW."""
    risk_lines = [
        "- [ ] CRITICAL (solver, constraints, charger budgeting)",
        "- [ ] HIGH (load base, constants, orchestration)",
        "- [ ] MEDIUM (device-specific: car, person, battery, solar)",
        "- [x] LOW (platforms, UI, docs)",
    ]
    return f"""## Summary
- s

Fixes #42

## Testing
- [x] Tests added/updated for new behavior
- [x] 100% coverage verified
- [x] No flaky tests introduced

## Code quality
- [x] Ruff passes (lint + format)
- [x] MyPy passes
- [x] No new `# type: ignore` or `noqa` without justification

## Risk assessment
{chr(10).join(risk_lines)}

---
Generated with [Claude Code](https://claude.com/claude-code)"""


def test_no_crossing_body_is_byte_identical_to_today(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    fake_run, seen = _make_fake_run(
        issue_body="plain brief",
        issue_labels=["kind:feature", "target:factory"],
        changed_files=["scripts/qs/targets.py", "docs/workflow/lanes/bug-product.md"],
    )
    _run_main(monkeypatch, fake_run)
    assert _created_body(seen) == _expected_plain_body()
    assert json.loads(capsys.readouterr().out)["pr_number"] == 99


@pytest.mark.parametrize(
    "labels",
    [
        ["kind:feature", "target:factory"],
        ["kind:feature", "target:factory", "scale:task"],
        ["target:factory", "scale:epic"],
    ],
    ids=["two-labels", "with-scale-task", "with-scale-epic"],
)
def test_body_never_adds_refs(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], labels: list[str]
) -> None:
    """QS-473 (AC-5, C6): a ``Refs #N`` in the issue body adds nothing —
    the PR body holds ``Fixes #<issue>`` and no ``Refs``; no issue is
    refused for its labels, and a ``scale:*`` label changes nothing."""
    fake_run, seen = _make_fake_run(
        issue_body="intro\n\nRefs #321\n\n### Parent epic\n\n#321\n",
        issue_labels=labels,
        changed_files=["scripts/qs/targets.py"],
    )
    _run_main(monkeypatch, fake_run)
    body = _created_body(seen)
    assert body == _expected_plain_body()
    assert "Refs" not in body
    assert json.loads(capsys.readouterr().out)["pr_number"] == 99


def test_crossing_diff_injects_lane_note(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    fake_run, seen = _make_fake_run(
        issue_body="",
        issue_labels=["kind:feature", "target:factory"],
        changed_files=[
            "scripts/qs/targets.py",
            "custom_components/quiet_solar/solver.py",
            "tests/test_solver.py",
            "docs/stories/QS-42.story.md",  # neutral — never listed
        ],
    )
    _run_main(monkeypatch, fake_run)
    body = _created_body(seen)
    assert "## Lane note" in body
    assert "custom_components/quiet_solar/solver.py" in body
    assert "tests/test_solver.py" in body
    assert "docs/stories/QS-42.story.md" not in body


def test_no_crossing_means_no_lane_note(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    fake_run, seen = _make_fake_run(
        issue_body="",
        issue_labels=["kind:bug", "target:product"],
        changed_files=["custom_components/quiet_solar/solver.py", "tests/test_solver.py"],
    )
    _run_main(monkeypatch, fake_run)
    assert "## Lane note" not in _created_body(seen)


def test_null_labels_degrade_to_no_lane_note(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Review-fix #03: a ``"labels": null`` response is valid JSON; it
    degrades to no declared target — no Lane note — and the PR is
    otherwise intact."""
    fake_run, seen = _make_fake_run(
        null_labels=True,
        changed_files=["custom_components/quiet_solar/solver.py"],
    )
    _run_main(monkeypatch, fake_run)
    body = _created_body(seen)
    assert body == _expected_plain_body()
    assert "## Lane note" not in body


@pytest.mark.parametrize("raw", ["null", "[]", "42"])
def test_non_dict_issue_json_degrades_to_todays_body(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], raw: str
) -> None:
    """Review-fix #04: a non-dict top-level value makes `data.get(...)`
    raise `AttributeError`, which was not in the except tuple — it
    escaped as a raw traceback instead of the degrade path."""
    import create_pr
    import utils

    def fake_run(cmd: list[str], **_kwargs: Any) -> subprocess.CompletedProcess[str]:
        head = cmd[:3]
        if head == GIT_BRANCH:
            return subprocess.CompletedProcess(cmd, 0, stdout="QS_42\n", stderr="")
        if head == GH_PR_LIST:
            return subprocess.CompletedProcess(cmd, 0, stdout="[]", stderr="")
        if head == GIT_PUSH:
            return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")
        if head == GIT_DIFF:
            return subprocess.CompletedProcess(cmd, 0, stdout="scripts/qs/x.py\n", stderr="")
        if head == GH_ISSUE_VIEW:
            return subprocess.CompletedProcess(cmd, 0, stdout=raw, stderr="")
        if head == GH_PR_CREATE:
            return subprocess.CompletedProcess(cmd, 0, stdout=PR_URL, stderr="")
        raise AssertionError(f"unexpected command: {cmd}")

    seen: list[list[str]] = []
    orig = fake_run

    def recording(cmd: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        seen.append(list(cmd))
        return orig(cmd, **kwargs)

    _run_main(monkeypatch, recording)
    assert _created_body(seen) == _expected_plain_body()


def test_issue_view_failure_degrades_to_todays_body(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """A failing ``gh issue view`` must not block the PR — no note."""
    fake_run, seen = _make_fake_run(
        issue_view_rc=1,
        changed_files=["custom_components/quiet_solar/solver.py"],
    )
    _run_main(monkeypatch, fake_run)
    assert _created_body(seen) == _expected_plain_body()


def test_issue_lookup_happens_once_and_reads_the_labels_only(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """The one ``gh issue view`` call (it feeds the Lane note) asks for the
    labels only, and precedes the PR lookup and the push."""
    fake_run, seen = _make_fake_run(
        issue_body="Refs #321\n",
        issue_labels=["kind:feature", "target:factory"],
        changed_files=["scripts/qs/x.py"],
    )
    _run_main(monkeypatch, fake_run)
    views = [c for c in seen if c[:3] == GH_ISSUE_VIEW]
    assert len(views) == 1
    assert views[0][views[0].index("--json") + 1] == "labels"
    heads = [c[:3] for c in seen]
    assert heads.index(GH_ISSUE_VIEW) < heads.index(GH_PR_LIST) < heads.index(GIT_PUSH)
    assert "Refs" not in _created_body(seen)

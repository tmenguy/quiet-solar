"""Tests for ``SPHarness/scripts/create_pr.py`` — the PR body and the Lane note (QS-332 B5).

Machine-owned, no agent involvement: a cross-target diff injects a
``## Lane note`` section recomputed from ``targets.classify`` — never
relayed from gate output. The PR body always holds ``Fixes #<issue>``
and the story link, and never a ``Refs`` line of the script's own
(QS-473 C6), nor a ticked check (QS-572 D15).
"""

from __future__ import annotations

import json
import subprocess
from pathlib import Path
from typing import Any

import pytest

from SPHarness.tests._sample import SAMPLE_NAMES, SAMPLE_PRODUCT, SAMPLE_TESTS, Sample
from SPHarness.tests.conftest import write_settings

PR_URL = "https://github.com/tmenguy/quiet-solar/pull/99\n"

GIT_BRANCH = ["git", "branch", "--show-current"]
GIT_TOP = ["git", "rev-parse", "--show-toplevel"]
GIT_PUSH = ["git", "push", "-u"]
GIT_DIFF = ["git", "diff", "--name-only"]
GH_PR_LIST = ["gh", "pr", "list"]
GH_PR_CREATE = ["gh", "pr", "create"]
GH_ISSUE_VIEW = ["gh", "issue", "view"]
# A product file of the sample.
PRODUCT_FILE = f"{SAMPLE_PRODUCT}/module.py"
TEST_FILE = f"{SAMPLE_TESTS}/test_module.py"


def _make_fake_run(
    *,
    issue_body: str = "",
    issue_labels: list[str] | None = None,
    changed_files: list[str] | None = None,
    issue_view_rc: int = 0,
    null_labels: bool = False,
    tree: str = "/worktree",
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
            return subprocess.CompletedProcess(cmd, 0, stdout="SMP_42\n", stderr="")
        if head == GH_PR_LIST:
            return subprocess.CompletedProcess(cmd, 0, stdout="[]", stderr="")
        if head == GIT_PUSH:
            return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")
        if head == GIT_DIFF:
            return subprocess.CompletedProcess(cmd, 0, stdout="\n".join(changed_files or []) + "\n", stderr="")
        if head == GH_ISSUE_VIEW:
            payload = json.dumps(
                {
                    "body": issue_body,
                    "labels": None if null_labels else [{"name": name} for name in (issue_labels or [])],
                }
            )
            return subprocess.CompletedProcess(cmd, issue_view_rc, stdout=payload, stderr="")
        if head == GH_PR_CREATE:
            return subprocess.CompletedProcess(cmd, 0, stdout=PR_URL, stderr="")
        if head == GIT_TOP:
            return subprocess.CompletedProcess(cmd, 0, stdout=f"{tree}\n", stderr="")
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
        ["create_pr.py", "--title", "t", "--summary", "- s", *(argv or [])],
    )
    create_pr.main()


def _expected_plain_body(issue: int = 42) -> str:
    """The body, byte-for-byte, for ``issue`` / summary '- s': the summary, the issue and story lines, the footer."""
    return f"""## Summary
- s

Fixes #{issue}
Story: {SAMPLE_NAMES.story_path(issue)}

---
Generated with [Claude Code](https://claude.com/claude-code)"""


def test_no_crossing_body_is_the_summary_and_the_links(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """QS-572 AC-4: no testing, code-quality or risk section; the output has no ``risks``."""
    fake_run, seen = _make_fake_run(
        issue_body="plain brief",
        issue_labels=["kind:feature", "target:factory"],
        changed_files=["SPHarness/scripts/targets.py", "SPHarness/docs/lanes/bug-product.md"],
    )
    _run_main(monkeypatch, fake_run)
    body = _created_body(seen)
    assert body == _expected_plain_body()
    assert "[x]" not in body and "Risk" not in body
    out = json.loads(capsys.readouterr().out)
    assert out["pr_number"] == 99 and "risks" not in out


def test_the_story_line_follows_the_issue_flag(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """QS-572 AC-4: ``--issue`` names the issue and the story, on any branch."""
    fake_run, seen = _make_fake_run(issue_labels=["kind:feature", "target:factory"], changed_files=["a.py"])

    def run(cmd: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        if cmd[:3] == GIT_BRANCH:
            seen.append(list(cmd))
            return subprocess.CompletedProcess(cmd, 0, stdout="some-branch\n", stderr="")
        return fake_run(cmd, **kwargs)

    _run_main(monkeypatch, run, ["--issue", "17"])
    assert _created_body(seen) == _expected_plain_body(17)


def test_risk_is_no_longer_a_flag(monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    fake_run, seen = _make_fake_run(issue_labels=["kind:feature", "target:factory"])
    with pytest.raises(SystemExit) as exc:
        _run_main(monkeypatch, fake_run, ["--risk", "LOW"])
    assert exc.value.code == 2
    assert seen == []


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
        changed_files=["SPHarness/scripts/targets.py"],
    )
    _run_main(monkeypatch, fake_run)
    body = _created_body(seen)
    assert body == _expected_plain_body()
    assert "Refs" not in body
    assert json.loads(capsys.readouterr().out)["pr_number"] == 99


def test_crossing_diff_injects_lane_note(monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    fake_run, seen = _make_fake_run(
        issue_body="",
        issue_labels=["kind:feature", "target:factory"],
        changed_files=[
            "SPHarness/scripts/targets.py",
            PRODUCT_FILE,
            TEST_FILE,
            "docs/stories/SMP-42.story.md",  # neutral — never listed
        ],
    )
    _run_main(monkeypatch, fake_run)
    body = _created_body(seen)
    assert "## Lane note" in body
    assert body.startswith(_expected_plain_body().split("---")[0] + "## Lane note\n")
    assert PRODUCT_FILE in body
    assert TEST_FILE in body
    assert "docs/stories/SMP-42.story.md" not in body.split("## Lane note")[1]  # the story line is above


def test_no_crossing_means_no_lane_note(monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    fake_run, seen = _make_fake_run(
        issue_body="",
        issue_labels=["kind:bug", "target:product"],
        changed_files=[PRODUCT_FILE, TEST_FILE],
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
        changed_files=[PRODUCT_FILE],
    )
    _run_main(monkeypatch, fake_run)
    body = _created_body(seen)
    assert body == _expected_plain_body()
    assert "## Lane note" not in body


@pytest.mark.parametrize("raw", ["null", "[]", "42"])
def test_non_dict_issue_json_stops_before_the_push(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], raw: str
) -> None:
    """Review-fix #04: a non-dict top-level value is an issue that cannot be read, never a raw traceback.
    QS-540 D16: the task's base is then unknown: exit 2, nothing pushed."""

    def fake_run(cmd: list[str], **_kwargs: Any) -> subprocess.CompletedProcess[str]:
        head = cmd[:3]
        if head == GIT_BRANCH:
            return subprocess.CompletedProcess(cmd, 0, stdout="SMP_42\n", stderr="")
        if head == GIT_TOP:
            return subprocess.CompletedProcess(cmd, 0, stdout="/worktree\n", stderr="")
        if head == GH_PR_LIST:
            return subprocess.CompletedProcess(cmd, 0, stdout="[]", stderr="")
        if head == GIT_PUSH:
            return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")
        if head == GIT_DIFF:
            return subprocess.CompletedProcess(cmd, 0, stdout="SPHarness/scripts/x.py\n", stderr="")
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

    with pytest.raises(SystemExit) as exc:
        _run_main(monkeypatch, recording)
    assert exc.value.code == 2
    assert json.loads(capsys.readouterr().out)["error"] == "the task's base is unknown"
    assert not any(cmd[:3] in (GIT_PUSH, GH_PR_CREATE) for cmd in seen)


def test_issue_view_failure_stops_before_the_push(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """QS-540 D16, AC-7: a failing ``gh issue view`` leaves the task's base unknown: exit 2, nothing pushed."""
    fake_run, seen = _make_fake_run(
        issue_view_rc=1,
        changed_files=[PRODUCT_FILE],
    )
    with pytest.raises(SystemExit) as exc:
        _run_main(monkeypatch, fake_run)
    assert exc.value.code == 2
    out = json.loads(capsys.readouterr().out)
    assert out["error"] == "the task's base is unknown"
    assert out["detail"]
    assert not any(cmd[:3] in (GIT_PUSH, GH_PR_CREATE) for cmd in seen)


def test_issue_lookup_happens_once_and_reads_the_labels_only(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """The one ``gh issue view`` call (it feeds the Lane note) asks for the
    labels only, and precedes the PR lookup and the push."""
    fake_run, seen = _make_fake_run(
        issue_body="Refs #321\n",
        issue_labels=["kind:feature", "target:factory"],
        changed_files=["SPHarness/scripts/x.py"],
    )
    _run_main(monkeypatch, fake_run)
    views = [c for c in seen if c[:3] == GH_ISSUE_VIEW]
    assert len(views) == 1
    assert views[0][views[0].index("--json") + 1] == "labels"
    heads = [c[:3] for c in seen]
    assert heads.index(GH_ISSUE_VIEW) < heads.index(GH_PR_LIST) < heads.index(GIT_PUSH)
    assert "Refs" not in _created_body(seen)


# --------------------------------------------------------------------------- #
# QS-540 — the PR goes to the task's base
# --------------------------------------------------------------------------- #


def _created(seen: list[list[str]]) -> list[str]:
    return next(cmd for cmd in seen if cmd[:3] == GH_PR_CREATE)


def test_the_pr_goes_to_main_by_default(monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    """AC-1: no ``base:`` label: the project's setting (the sample's ``trunk``) is ``--base`` and the diff is against
    ``origin/<setting>``."""
    fake_run, seen = _make_fake_run(issue_labels=["kind:feature", "target:factory"], changed_files=["a.py"])
    _run_main(monkeypatch, fake_run)
    create = _created(seen)
    assert create[create.index("--base") + 1] == "trunk"
    assert ["git", "diff", "--name-only", "origin/trunk...HEAD"] in seen


def test_the_pr_goes_to_the_labelled_base(monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    """AC-3: ``base:integration`` gives ``--base integration`` and the diff against ``origin/integration``."""
    fake_run, seen = _make_fake_run(
        issue_labels=["kind:feature", "target:factory", "base:integration"], changed_files=["a.py"]
    )
    _run_main(monkeypatch, fake_run)
    create = _created(seen)
    assert create[create.index("--base") + 1] == "integration"
    assert ["git", "diff", "--name-only", "origin/integration...HEAD"] in seen


def test_the_setting_is_the_base_of_an_unlabelled_task(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    import task_base

    monkeypatch.setattr(task_base, "setting", lambda main, names: "beta-test")
    fake_run, seen = _make_fake_run(issue_labels=["kind:feature", "target:factory"], changed_files=["a.py"])
    _run_main(monkeypatch, fake_run)
    create = _created(seen)
    assert create[create.index("--base") + 1] == "beta-test"


@pytest.mark.parametrize("labels", [["base:a", "base:b"], ["base:a..b"]])
def test_bad_base_labels_stop_before_the_push(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], labels: list[str]
) -> None:
    """AC-7: two ``base:`` labels or an invalid one: exit 2, nothing pushed."""
    fake_run, seen = _make_fake_run(issue_labels=["kind:feature", "target:factory", *labels])
    with pytest.raises(SystemExit) as exc:
        _run_main(monkeypatch, fake_run)
    assert exc.value.code == 2
    out = json.loads(capsys.readouterr().out)
    assert out["error"] == "the task's base is unknown"
    assert labels[0] in out["detail"]
    assert not any(cmd[:3] in (GIT_PUSH, GH_PR_CREATE) for cmd in seen)


def test_an_existing_pr_is_reported_first(monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    """AC-7: unreadable labels do not hide the PR that already exists."""
    fake_run, seen = _make_fake_run(issue_view_rc=1)

    def run(cmd: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        if cmd[:3] == GH_PR_LIST:
            seen.append(list(cmd))
            return subprocess.CompletedProcess(cmd, 0, stdout=json.dumps([{"number": 7, "url": "u"}]), stderr="")
        return fake_run(cmd, **kwargs)

    _run_main(monkeypatch, run)
    out = json.loads(capsys.readouterr().out)
    assert (out["pr_number"], out["already_existed"]) == (7, True)


def test_no_issue_takes_the_setting(monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    """AC-7: no ``--issue`` and a branch that is not a task's: ``--base <setting>``, no issue read."""
    import task_base

    monkeypatch.setattr(task_base, "setting", lambda main, names: "beta-test")
    fake_run, seen = _make_fake_run(changed_files=["a.py"])

    def run(cmd: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        if cmd[:3] == GIT_BRANCH:
            seen.append(list(cmd))
            return subprocess.CompletedProcess(cmd, 0, stdout="some-branch\n", stderr="")
        return fake_run(cmd, **kwargs)

    _run_main(monkeypatch, run)
    create = _created(seen)
    assert create[create.index("--base") + 1] == "beta-test"
    assert not any(cmd[:3] == GH_ISSUE_VIEW for cmd in seen)
    assert "Fixes" not in _created_body(seen)


@pytest.mark.real_task_base
def test_a_bad_setting_stops_before_any_call(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], git_main: Any
) -> None:
    """AC-6: exit 2 ``bad project settings``, before the push or any ``gh`` call."""
    path = write_settings(git_main, {"base_branch": "a..b"})
    monkeypatch.chdir(git_main)
    fake_run, seen = _make_fake_run(issue_labels=["kind:feature", "target:factory"])
    with pytest.raises(SystemExit) as exc:
        _run_main(monkeypatch, fake_run)
    assert exc.value.code == 2
    out = json.loads(capsys.readouterr().out)
    assert out["error"] == "bad project settings"
    assert out["detail"].startswith(str(path))
    assert not any(cmd[0] == "gh" or cmd[:3] == GIT_PUSH for cmd in seen)


# --------------------------------------------------------------------------- #
# QS-620 — the paths of the worktree
# --------------------------------------------------------------------------- #


@pytest.mark.real_paths
@pytest.mark.parametrize("content", [None, {"paths": {"product": "src"}}])
def test_paths_that_cannot_be_used_stop_before_the_push(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], tmp_path: Path, content: Any
) -> None:
    """QS-620 AC-2: exit 2 naming the worktree's file, no gh call and no push."""
    if content is not None:
        write_settings(tmp_path, content)
    fake_run, seen = _make_fake_run(issue_labels=["kind:feature", "target:factory"], tree=str(tmp_path))
    with pytest.raises(SystemExit) as exc:
        _run_main(monkeypatch, fake_run)
    assert exc.value.code == 2
    out = json.loads(capsys.readouterr().out)
    assert out["error"] == "bad project settings"
    assert out["detail"].startswith(f"{tmp_path / '.sph' / 'settings.json'}: paths")
    assert seen == [GIT_TOP]


@pytest.mark.real_paths
def test_the_lane_note_reads_the_paths_of_the_worktree(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], sample: Sample, sample_worktree: Path
) -> None:
    """QS-620 AC-3: run from a directory of the worktree, whose setting differs from the main checkout's."""
    write_settings(sample_worktree, {**sample.settings, "paths": {"shipped": ["lib/"], "factory": ["src/"]}})
    (sample_worktree / "lib").mkdir()
    monkeypatch.chdir(sample_worktree / "lib")
    fake_run, seen = _make_fake_run(
        issue_labels=["kind:feature", "target:factory"],
        changed_files=["lib/a.py", PRODUCT_FILE],
        tree=str(sample_worktree),
    )
    _run_main(monkeypatch, fake_run)
    note = _created_body(seen).partition("## Lane note")[2]
    assert "- `lib/a.py`" in note
    assert PRODUCT_FILE not in note

"""Tests for ``scripts/qs/setup_task.py`` — declaration validation (QS-332 B2).

The truth table lives in ``test_targets.py``; these pin only the wiring:
``setup_task`` refuses an undeclared/inconsistent issue BEFORE any
branch/worktree work, with the shape-aware backfill command carrying the
real issue number.
"""

from __future__ import annotations

import json
import subprocess
from typing import Any

import pytest


def _gh_labels_response(labels: list[str]) -> str:
    return json.dumps({"labels": [{"name": name} for name in labels]})


def _make_fake_run(labels: list[str] | None, *, gh_rc: int = 0):
    """Return ``(fake_run, seen_cmds)``; ``labels=None`` + ``gh_rc`` fakes a gh failure."""
    seen: list[list[str]] = []

    def fake_run(cmd: list[str], **_kwargs: Any) -> subprocess.CompletedProcess[str]:
        seen.append(list(cmd))
        if cmd[:3] == ["gh", "issue", "view"]:
            return subprocess.CompletedProcess(
                args=cmd,
                returncode=gh_rc,
                stdout=_gh_labels_response(labels or []),
                stderr="" if gh_rc == 0 else "boom",
            )
        raise AssertionError(f"unexpected command after refusal: {cmd}")

    return fake_run, seen


@pytest.mark.parametrize(
    ("next_cmd", "expected"),
    [
        ("create-plan", "create-plan"),
        ("/create-plan", "create-plan"),
        ("/decompose-epic", "decompose-epic"),
        ("//decompose-epic", "/decompose-epic"),  # stays refused
    ],
)
def test_phase_strips_exactly_one_leading_slash(next_cmd: str, expected: str) -> None:
    """N7: one shared normaliser for the three former inline slices."""
    import setup_task

    assert setup_task._phase(next_cmd) == expected


def test_complete_task_declaration_passes(monkeypatch: pytest.MonkeyPatch) -> None:
    import setup_task

    import utils

    fake_run, _seen = _make_fake_run(["kind:feature", "target:factory", "scale:task"])
    monkeypatch.setattr(utils, "run", fake_run)
    setup_task.check_declaration(332)  # returns without exiting


def test_epic_declaration_validates_as_itself(monkeypatch: pytest.MonkeyPatch) -> None:
    """An epic-shaped declaration is not asked to grow a kind (story D3).

    Declaration validity and the epic *worktree* refusal are deliberately
    separate steps: the declaration IS valid — what an epic must not get
    is a branch/worktree (see the epic-refusal tests below).
    """
    import setup_task

    import utils

    fake_run, _seen = _make_fake_run(["scale:epic", "target:product", "pinned"])
    monkeypatch.setattr(utils, "run", fake_run)
    setup_task.check_declaration(321)


# ---------------------------------------------------------------------------
# Review-fix #04 (must-fix): epic ⇒ NO branch, NO worktree
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "argv_extra", [[], ["--no-worktree"]], ids=["worktree", "no-worktree"]
)
def test_epic_issue_is_refused_before_any_git_work(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    argv_extra: list[str],
) -> None:
    """The epic model (QS-321): "No implement phase; no branch, worktree,
    or PR" — an epic's output is a rationale doc on `main` + child issues.

    Machine-enforced here rather than prompt-obeyed, and enforced for
    `--no-worktree` too: that flag still cuts a BRANCH, which the model
    also forbids. The fake raises on any non-`gh` command, so this also
    proves nothing git-side ran.
    """
    import setup_task

    import utils

    fake_run, seen = _make_fake_run(["scale:epic", "target:factory"])
    monkeypatch.setattr(utils, "run", fake_run)
    monkeypatch.setattr("sys.argv", ["setup_task.py", "321", *argv_extra])

    with pytest.raises(SystemExit) as exc:
        setup_task.main()
    assert exc.value.code == 1
    assert all(cmd[0] == "gh" for cmd in seen)

    out = json.loads(capsys.readouterr().out)
    assert out["scale"] == "epic"
    assert "worktree" in out["error"]
    # Actionable: says what an epic DOES produce instead.
    assert "child" in out["detail"]


def test_task_issue_is_not_refused_as_an_epic(monkeypatch: pytest.MonkeyPatch) -> None:
    """The guard is scale-specific — a task passes it untouched."""
    import setup_task

    import utils

    fake_run, _seen = _make_fake_run(["kind:bug", "target:product", "scale:task"])
    monkeypatch.setattr(utils, "run", fake_run)
    labels = setup_task.check_declaration(42)
    setup_task.refuse_if_epic(42, labels)  # returns without exiting


def test_check_declaration_returns_the_labels(monkeypatch: pytest.MonkeyPatch) -> None:
    """The epic guard reuses `check_declaration`'s already-fetched labels
    — no second `gh` call on the setup path."""
    import setup_task

    import utils

    fake_run, seen = _make_fake_run(["kind:feature", "target:factory", "scale:task"])
    monkeypatch.setattr(utils, "run", fake_run)
    labels = setup_task.check_declaration(332)
    assert labels == ["kind:feature", "target:factory", "scale:task"]
    assert len([c for c in seen if c[:3] == ["gh", "issue", "view"]]) == 1


def test_undeclared_issue_refuses_with_backfill_command(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    import setup_task

    import utils

    fake_run, _seen = _make_fake_run(["bug"])
    monkeypatch.setattr(utils, "run", fake_run)
    with pytest.raises(SystemExit) as exc:
        setup_task.check_declaration(42)
    assert exc.value.code == 1
    out = json.loads(capsys.readouterr().out)
    assert "error" in out
    assert set(out["missing"]) == {"kind", "target", "scale"}
    # Shape-aware, actionable, with the REAL issue number substituted.
    assert "gh issue edit 42 --add-label" in out["detail"]
    assert "<N>" not in out["detail"]


def test_conflicting_declaration_refuses(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    import setup_task

    import utils

    fake_run, _seen = _make_fake_run(
        ["kind:bug", "target:product", "target:factory", "scale:task"]
    )
    monkeypatch.setattr(utils, "run", fake_run)
    with pytest.raises(SystemExit) as exc:
        setup_task.check_declaration(42)
    assert exc.value.code == 1
    assert "target" in json.loads(capsys.readouterr().out)["missing"]


def test_null_labels_reports_the_declaration_error_not_invalid_json(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Review-fix #03: a valid-JSON response with ``"labels": null`` hit
    the broad ``except TypeError`` and reported the misleading "Invalid
    JSON from gh CLI". It is valid JSON — the honest verdict is the
    ordinary missing-declaration refusal, with its actionable backfill
    command."""
    import setup_task

    import utils

    def fake_run(cmd: list[str], **_kwargs: Any) -> subprocess.CompletedProcess[str]:
        assert cmd[:3] == ["gh", "issue", "view"]
        return subprocess.CompletedProcess(
            args=cmd, returncode=0, stdout=json.dumps({"labels": None}), stderr=""
        )

    monkeypatch.setattr(utils, "run", fake_run)
    with pytest.raises(SystemExit) as exc:
        setup_task.check_declaration(42)
    assert exc.value.code == 1
    out = json.loads(capsys.readouterr().out)
    assert "Invalid JSON" not in out["error"]
    assert "no complete lane declaration" in out["error"]
    assert "gh issue edit 42 --add-label" in out["detail"]


@pytest.mark.parametrize("raw", ["null", "[]", "42"])
def test_non_dict_json_refuses_with_the_structured_error(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], raw: str
) -> None:
    """Review-fix #04: a non-dict top-level value raised `AttributeError`
    out of the except tuple as a raw traceback."""
    import setup_task

    import utils

    def fake_run(cmd: list[str], **_kwargs: Any) -> subprocess.CompletedProcess[str]:
        return subprocess.CompletedProcess(args=cmd, returncode=0, stdout=raw, stderr="")

    monkeypatch.setattr(utils, "run", fake_run)
    with pytest.raises(SystemExit) as exc:
        setup_task.check_declaration(42)
    assert exc.value.code == 1
    assert "error" in json.loads(capsys.readouterr().out)


def test_gh_failure_refuses(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    import setup_task

    import utils

    fake_run, _seen = _make_fake_run(None, gh_rc=1)
    monkeypatch.setattr(utils, "run", fake_run)
    with pytest.raises(SystemExit) as exc:
        setup_task.check_declaration(42)
    assert exc.value.code == 1
    assert "error" in json.loads(capsys.readouterr().out)


def test_main_refuses_before_any_git_work(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """The declaration check is enforcement BY CONSTRUCTION: it runs before
    the fetch/branch/worktree machinery, so a refused issue never touches
    git (the fake raises on any non-``gh issue view`` command).
    """
    import setup_task

    import utils

    fake_run, seen = _make_fake_run([])
    monkeypatch.setattr(utils, "run", fake_run)
    monkeypatch.setattr("sys.argv", ["setup_task.py", "42", "--no-worktree"])
    with pytest.raises(SystemExit) as exc:
        setup_task.main()
    assert exc.value.code == 1
    assert all(cmd[0] == "gh" for cmd in seen)
    assert "gh issue edit 42 --add-label" in json.loads(capsys.readouterr().out)["detail"]


# ---------------------------------------------------------------------------
# QS-357: the render hook fails loudly at worktree birth
# ---------------------------------------------------------------------------


def _fake_run_success(labels: list[str]):
    """A fake ``run`` that answers the gh label lookup and every git call OK."""

    def fake_run(cmd: list[str], **_kwargs: Any) -> subprocess.CompletedProcess[str]:
        if cmd[:3] == ["gh", "issue", "view"]:
            return subprocess.CompletedProcess(cmd, 0, _gh_labels_response(labels), "")
        return subprocess.CompletedProcess(cmd, 0, "", "")

    return fake_run


def test_render_import_error_fails_loudly(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], tmp_path
) -> None:
    """A missing ``jinja2`` (function-local ImportError) → JSON error + exit 1."""
    import sys

    import setup_task

    import utils

    monkeypatch.setattr(utils, "run", _fake_run_success(["kind:feature", "target:factory", "scale:task"]))
    monkeypatch.setattr(setup_task, "get_main_worktree", lambda: tmp_path)
    monkeypatch.setitem(sys.modules, "render_agents", None)  # import → ImportError
    monkeypatch.setattr("sys.argv", ["setup_task.py", "42", "--no-worktree", "--title", "T"])

    with pytest.raises(SystemExit) as exc:
        setup_task.main()
    assert exc.value.code == 1
    out = json.loads(capsys.readouterr().out)
    assert out["error"] == "agent render failed"
    assert "render_agents.py --work-dir" in out["detail"]
    assert "next_step.py --next-cmd create-plan" in out["detail"]


def test_render_render_error_fails_loudly(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], tmp_path
) -> None:
    """A ``RenderError`` from ``render_all`` → JSON error + exit 1."""
    import render_agents
    import setup_task

    import utils

    def _boom(*_a: Any, **_k: Any) -> None:
        raise render_agents.RenderError("boom")

    monkeypatch.setattr(utils, "run", _fake_run_success(["kind:feature", "target:factory", "scale:task"]))
    monkeypatch.setattr(setup_task, "get_main_worktree", lambda: tmp_path)
    monkeypatch.setattr(render_agents, "render_all", _boom)
    monkeypatch.setattr("sys.argv", ["setup_task.py", "42", "--no-worktree", "--title", "T"])

    with pytest.raises(SystemExit) as exc:
        setup_task.main()
    assert exc.value.code == 1
    out = json.loads(capsys.readouterr().out)
    assert out["error"] == "agent render failed"
    assert "boom" in out["detail"]


# ---------------------------------------------------------------------------
# QS-358: setup_task forwards the labels' lane to the launcher
# ---------------------------------------------------------------------------


def test_setup_task_passes_labels_lane(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], tmp_path
) -> None:
    import render_agents
    import setup_task
    import targets

    import utils

    labels = ["kind:bug", "target:product", "scale:task"]
    seen: dict = {}

    class CapturingLauncher:
        @staticmethod
        def build_payload(*_args: Any, **kwargs: Any) -> dict:
            seen.update(kwargs)
            return {"tool": "fake"}

    monkeypatch.setattr(utils, "run", _fake_run_success(labels))
    monkeypatch.setattr(setup_task, "get_main_worktree", lambda: tmp_path)
    monkeypatch.setattr(render_agents, "render_all", lambda *a, **k: [])
    monkeypatch.setitem(setup_task.LAUNCHERS, "claude-code", CapturingLauncher)
    monkeypatch.setattr(
        "sys.argv",
        ["setup_task.py", "42", "--no-worktree", "--title", "T", "--harness", "claude-code"],
    )

    setup_task.main()
    assert seen["lane"] == targets.parse_axes(labels)["lane"] == "bug-product"
    out = json.loads(capsys.readouterr().out)
    assert out["tool"] == "fake"
    # QS-470 AC-12: the success JSON carries the two link keys (the fake
    # answers the GraphQL read with an empty stdout: links unread).
    assert out["links_text"] == "unread"
    assert out["links_warning"]


# ---------------------------------------------------------------------------
# QS-340: the epic × factory lane gets a short-lived docs-only worktree
# ---------------------------------------------------------------------------

_EPIC_FACTORY = ["target:factory", "scale:epic"]


@pytest.mark.parametrize("next_cmd", ["/decompose-epic", "decompose-epic"])
def test_epic_factory_with_decompose_epic_is_allowed(next_cmd: str) -> None:
    import setup_task

    setup_task.refuse_if_epic(340, _EPIC_FACTORY, next_cmd)  # returns without exiting


@pytest.mark.parametrize(
    ("labels", "next_cmd", "no_worktree"),
    [
        (_EPIC_FACTORY, "/create-plan", False),
        (_EPIC_FACTORY, "//decompose-epic", False),
        (["target:product", "scale:epic"], "/decompose-epic", False),
        (_EPIC_FACTORY, "/decompose-epic", True),
    ],
    ids=["wrong-next-cmd", "double-slash", "product-epic", "no-worktree"],
)
def test_epic_refusals(
    capsys: pytest.CaptureFixture[str],
    labels: list[str],
    next_cmd: str,
    no_worktree: bool,
) -> None:
    import setup_task

    with pytest.raises(SystemExit) as exc:
        setup_task.refuse_if_epic(340, labels, next_cmd, no_worktree=no_worktree)
    assert exc.value.code == 1
    out = json.loads(capsys.readouterr().out)
    assert out["scale"] == "epic"
    assert "worktree" in out["error"]
    assert "child" in out["detail"]
    assert "### Parent epic" in out["detail"]
    assert "#339" in out["detail"]


@pytest.mark.parametrize("next_cmd", ["/decompose-epic", "decompose-epic"])
@pytest.mark.parametrize(
    "labels",
    [
        ["kind:feature", "target:factory", "scale:task"],
        ["kind:bug", "target:product", "scale:task"],
    ],
    ids=["feature-factory", "bug-product"],
)
def test_decompose_epic_refused_for_a_non_epic_issue(
    capsys: pytest.CaptureFixture[str], labels: list[str], next_cmd: str
) -> None:
    """S6: a non-epic task routed to decompose-epic is refused before any git work."""
    import setup_task

    with pytest.raises(SystemExit) as exc:
        setup_task.refuse_decompose_epic_for_wrong_lane(42, labels, next_cmd)
    assert exc.value.code == 1
    out = json.loads(capsys.readouterr().out)
    assert "decompose-epic" in out["error"]
    assert out["lane"] != "epic-factory"
    assert "epic × factory" in out["detail"]


@pytest.mark.parametrize("next_cmd", ["/decompose-epic", "decompose-epic"])
def test_decompose_epic_allowed_for_epic_factory(next_cmd: str) -> None:
    """S6: the epic × factory lane still passes the non-epic guard."""
    import setup_task

    setup_task.refuse_decompose_epic_for_wrong_lane(340, _EPIC_FACTORY, next_cmd)


@pytest.mark.parametrize("next_cmd", ["/create-plan", "create-plan", "/implement-task"])
def test_non_decompose_next_cmd_is_never_touched_by_the_guard(next_cmd: str) -> None:
    """S6: the guard only concerns ``decompose-epic``; other phases pass through."""
    import setup_task

    setup_task.refuse_decompose_epic_for_wrong_lane(
        42, ["kind:feature", "target:factory", "scale:task"], next_cmd
    )


def test_epic_default_next_cmd_is_refused_through_main(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """``main`` forwards ``--next-cmd`` / ``--no-worktree`` to the guard."""
    import setup_task

    import utils

    fake_run, seen = _make_fake_run(_EPIC_FACTORY)
    monkeypatch.setattr(utils, "run", fake_run)
    monkeypatch.setattr(
        "sys.argv", ["setup_task.py", "340", "--next-cmd", "/decompose-epic", "--no-worktree"]
    )
    with pytest.raises(SystemExit) as exc:
        setup_task.main()
    assert exc.value.code == 1
    assert all(cmd[0] == "gh" for cmd in seen)


@pytest.mark.parametrize("next_cmd", ["/decompose-epic", "decompose-epic"])
def test_fail_render_remedy_carries_the_real_next_cmd(
    capsys: pytest.CaptureFixture[str], next_cmd: str
) -> None:
    import setup_task

    with pytest.raises(SystemExit) as exc:
        setup_task._fail_render(ImportError("no jinja2"), "/wd", 340, "T", next_cmd)
    assert exc.value.code == 1
    detail = json.loads(capsys.readouterr().out)["detail"]
    assert "next_step.py --next-cmd decompose-epic --work-dir /wd" in detail
    assert "--next-cmd /decompose-epic" not in detail


def test_render_failure_remedy_uses_the_passed_next_cmd(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], tmp_path
) -> None:
    import sys

    import setup_task

    import utils

    monkeypatch.setattr(utils, "run", _fake_run_success(["kind:bug", "target:product", "scale:task"]))
    monkeypatch.setattr(setup_task, "get_main_worktree", lambda: tmp_path)
    monkeypatch.setitem(sys.modules, "render_agents", None)
    monkeypatch.setattr(
        "sys.argv",
        ["setup_task.py", "42", "--no-worktree", "--title", "T", "--next-cmd", "/diagnose-task"],
    )
    with pytest.raises(SystemExit):
        setup_task.main()
    assert "next_step.py --next-cmd diagnose-task" in json.loads(capsys.readouterr().out)["detail"]


# ---------------------------------------------------------------------------
# QS-470: the blocker checks and the text-copy repair, before any git command
# ---------------------------------------------------------------------------

_TASK = ["kind:feature", "target:factory", "scale:task"]


def _composite_run(gh: Any, labels: list[str], *, git_ok: bool):
    """Labels from ``gh issue view``; GraphQL / REST / PATCH from the fake
    GitHub; git answered OK — or raising, to prove no git command ran."""
    git_seen: list[list[str]] = []

    def fake_run(cmd: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        if cmd[:3] == ["gh", "issue", "view"]:
            return subprocess.CompletedProcess(cmd, 0, _gh_labels_response(labels), "")
        if cmd[0] == "gh":
            return gh(cmd, **kwargs)
        git_seen.append(list(cmd))
        if not git_ok:
            raise AssertionError(f"a git command ran before the blocker check: {cmd}")
        return subprocess.CompletedProcess(cmd, 0, "", "")

    return fake_run, git_seen


def _run_setup(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Any,
    gh: Any,
    argv_extra: list[str],
    *,
    git_ok: bool,
) -> list[list[str]]:
    import render_agents
    import setup_task

    import utils

    fake_run, git_seen = _composite_run(gh, _TASK, git_ok=git_ok)
    monkeypatch.setattr(utils, "run", fake_run)

    def main_worktree() -> Any:
        # F-006: `get_main_worktree` is the first git call of `main` — a
        # stop must come before it.
        if not git_ok:
            raise AssertionError("get_main_worktree ran before the blocker check")
        return tmp_path

    monkeypatch.setattr(setup_task, "get_main_worktree", main_worktree)
    monkeypatch.setattr(render_agents, "render_all", lambda *a, **k: [])
    monkeypatch.setattr(
        "sys.argv",
        ["setup_task.py", "42", "--no-worktree", "--title", "T", "--harness", "claude-code", *argv_extra],
    )
    setup_task.main()
    return git_seen


@pytest.fixture
def github() -> Any:
    from tests.qs._fake_github import FakeGitHub

    return FakeGitHub()


def _block(*lines: str) -> str:
    return "\n".join(["<!-- qs-links:start -->", "**Links** — kept by the pipeline; GitHub's own links are the truth.", *lines, "<!-- qs-links:end -->"])


def test_open_blocker_stops_before_git(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], tmp_path: Any, github: Any
) -> None:
    """AC-10: exit 3 with the ``open_blockers`` object, before any git command."""
    github.add(41, title="First slice")
    github.add(42, blocked_by=[41], body=_block("- Blocked by: #41"))

    with pytest.raises(SystemExit) as exc:
        _run_setup(monkeypatch, tmp_path, github, [], git_ok=False)

    assert exc.value.code == 3
    assert json.loads(capsys.readouterr().out) == {
        "stop": "open_blockers",
        "issue": 42,
        "blockers": [{"number": 41, "title": "First slice", "state": "open", "state_reason": "", "closed_at": None}],
        "warning": "",
    }


def test_open_blocker_stop_lists_abandoned(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], tmp_path: Any, github: Any
) -> None:
    """AC-10: the open-blocker stop lists the open, unknown and abandoned
    blockers — never a blocker that is done."""
    github.add(39, title="Done", state="CLOSED")
    github.add(40, title="Dropped", state="CLOSED", state_reason="NOT_PLANNED", closed_at="2026-12-03T08:00:00Z")
    github.add(41, title="Open")
    github.add(42, blocked_by=[39, 40, 41], body=_block("- Blocked by: #39, #40, #41"))

    with pytest.raises(SystemExit) as exc:
        _run_setup(monkeypatch, tmp_path, github, [], git_ok=False)

    assert exc.value.code == 3
    out = json.loads(capsys.readouterr().out)
    assert out["stop"] == "open_blockers"
    assert [ref["number"] for ref in out["blockers"]] == [40, 41]
    # F-005: the stop object carries the close time, so the agent only prints.
    assert out["blockers"][0] == {
        "number": 40,
        "title": "Dropped",
        "state": "closed",
        "state_reason": "not_planned",
        "closed_at": "2026-12-03T08:00:00Z",
    }


def test_unknown_blocker_stops(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], tmp_path: Any, github: Any
) -> None:
    """A blocker taken from the text copy (state ``unknown``): a doubt keeps it."""
    body = _block("- Blocked by: #3, #12")
    node = {
        "number": 42, "title": "t", "body": body, "repository": {"nameWithOwner": "tmenguy/quiet-solar"},
        "labels": {"nodes": []}, "parent": None,
        "blockedBy": {"nodes": [None]},
    }
    github.read_answer = json.dumps({
        "data": {"repository": {"issue": node}},
        "errors": [{"type": "INTERNAL", "path": ["repository", "issue", "blockedBy", "nodes", 0], "message": "x"}],
    })

    with pytest.raises(SystemExit) as exc:
        _run_setup(monkeypatch, tmp_path, github, [], git_ok=False)

    assert exc.value.code == 3
    out = json.loads(capsys.readouterr().out)
    assert out["stop"] == "open_blockers"
    assert [(ref["number"], ref["state"]) for ref in out["blockers"]] == [(3, "unknown"), (12, "unknown")]


def test_abandoned_blocker_stops(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], tmp_path: Any, github: Any
) -> None:
    """AC-11: every blocker closed, one as ``not_planned`` → the abandoned stop."""
    github.add(39, title="Done", state="CLOSED")
    github.add(40, title="Dropped", state="CLOSED", state_reason="NOT_PLANNED")
    github.add(38, title="Dup", state="CLOSED", state_reason="DUPLICATE")
    github.add(42, blocked_by=[38, 39, 40], body=_block("- Blocked by: #38, #39, #40"))

    with pytest.raises(SystemExit) as exc:
        _run_setup(monkeypatch, tmp_path, github, [], git_ok=False)

    assert exc.value.code == 3
    assert json.loads(capsys.readouterr().out) == {
        "stop": "abandoned_blockers",
        "issue": 42,
        "blockers": [
            {
                "number": 40,
                "title": "Dropped",
                "state": "closed",
                "state_reason": "not_planned",
                "closed_at": "2026-01-02T00:00:00Z",
            }
        ],
        "warning": "",
    }


@pytest.mark.parametrize("reason", ["NOT_PLANNED", None], ids=["abandoned", "open"])
def test_despite_blockers_goes_on(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    tmp_path: Any,
    github: Any,
    reason: str | None,
) -> None:
    """AC-10: ``--despite-blockers`` skips both stops; setup goes on to git."""
    if reason is None:
        github.add(41)
    else:
        github.add(41, state="CLOSED", state_reason=reason)
    github.add(42, blocked_by=[41], body=_block("- Blocked by: #41"))

    git_seen = _run_setup(monkeypatch, tmp_path, github, ["--despite-blockers"], git_ok=True)

    out = json.loads(capsys.readouterr().out)
    assert out["links_text"] == "unchanged"
    assert out["links_warning"] == ""
    assert git_seen


def test_closed_blockers_go_on(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], tmp_path: Any, github: Any
) -> None:
    github.add(41, state="CLOSED")
    github.add(42, blocked_by=[41], body=_block("- Blocked by: #41"))

    git_seen = _run_setup(monkeypatch, tmp_path, github, [], git_ok=True)

    assert json.loads(capsys.readouterr().out)["links_text"] == "unchanged"
    assert git_seen


@pytest.mark.parametrize("how", ["refuse", "explode", "subprocess"])
def test_links_unread(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    tmp_path: Any,
    github: Any,
    how: str,
) -> None:
    """AC-12: links that cannot be read → ``unread`` with a warning; setup goes on (W9)."""
    import issue_links

    if how == "refuse":
        github.refuse = {"read"}
    elif how == "explode":
        github.explode = {"read"}
    else:

        def boom(*_a: Any, **_k: Any) -> Any:
            raise subprocess.TimeoutExpired("gh", 30)

        monkeypatch.setattr(issue_links, "read_links", boom)

    git_seen = _run_setup(monkeypatch, tmp_path, github, [], git_ok=True)

    out = json.loads(capsys.readouterr().out)
    assert out["links_text"] == "unread"
    assert out["links_warning"]
    assert git_seen
    assert github.select("patch") == []


def test_links_text_repaired(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    tmp_path: Any,
    github: Any,
    pauses: list[float],
) -> None:
    """AC-12 / W10: a stale text copy is brought back in line, before the check."""
    github.add(41, state="CLOSED")
    github.add(42, blocked_by=[41], body="intro\n\n" + _block("- Blocked by: #99"))

    _run_setup(monkeypatch, tmp_path, github, [], git_ok=True)

    out = json.loads(capsys.readouterr().out)
    assert out["links_text"] == "updated"
    assert out["links_warning"] == ""
    assert github.issue(42).body == "intro\n\n" + _block("- Blocked by: #41")
    # The copy named #99, which the read did not show: read once more first.
    assert len(pauses) == 1


@pytest.mark.parametrize("how", ["failed", "oserror", "subprocess", "link-error"])
def test_links_repair_failure_never_stops(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    tmp_path: Any,
    github: Any,
    how: str,
) -> None:
    """AC-12 / W10: a failed repair is reported, and setup goes on."""
    import issue_links

    github.add(41, state="CLOSED")
    github.add(42, blocked_by=[41], body="intro")
    if how == "failed":
        github.refuse = {"patch"}
    else:
        error = {
            "oserror": OSError("gh vanished"),
            "subprocess": subprocess.TimeoutExpired("gh", 30),
            "link-error": issue_links.LinkError("boom"),
        }[how]

        def boom(*_a: Any, **_k: Any) -> Any:
            raise error

        monkeypatch.setattr(issue_links, "sync_text", boom)

    git_seen = _run_setup(monkeypatch, tmp_path, github, [], git_ok=True)

    out = json.loads(capsys.readouterr().out)
    assert out["links_text"] == "failed"
    assert out["links_warning"] == (
        "the text copy of the links could not be repaired — run "
        "`python scripts/qs/issue_links.py sync --issue 42` to see why"
    )
    assert git_seen


def test_repair_failure_does_not_skip_the_blocker_check(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], tmp_path: Any, github: Any
) -> None:
    github.add(41)
    github.add(42, blocked_by=[41], body="intro")
    github.refuse = {"patch"}

    with pytest.raises(SystemExit) as exc:
        _run_setup(monkeypatch, tmp_path, github, [], git_ok=False)

    assert exc.value.code == 3



@pytest.fixture
def pauses(monkeypatch: pytest.MonkeyPatch) -> list[float]:
    import setup_task

    seen: list[float] = []
    monkeypatch.setattr(setup_task.time, "sleep", seen.append)
    return seen


def test_a_lagging_read_is_read_again(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    tmp_path: Any,
    github: Any,
    pauses: list[float],
) -> None:
    """F-003: a blocker link written seconds ago (``create_issue.py`` writes
    the link and the copy) that the first read lags behind: the copy names
    it, so the links are read once more — setup stops on it, and the copy
    is never stripped of it."""
    import setup_task

    github.add(41, title="Just linked")
    body = "intro\n\n" + _block("- Blocked by: #41")
    github.add(42, body=body)
    github.link_unseen(42, blocker=41)
    github.lagging = 1  # only the first read misses the link

    with pytest.raises(SystemExit) as exc:
        _run_setup(monkeypatch, tmp_path, github, [], git_ok=False)

    assert exc.value.code == 3
    out = json.loads(capsys.readouterr().out)
    assert [(ref["number"], ref["state"]) for ref in out["blockers"]] == [(41, "open")]
    assert pauses == [setup_task.LAG_PAUSE_SECONDS]
    assert github.issue(42).body == body
    assert github.select("patch") == []


def test_a_copy_in_line_is_not_read_twice(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    tmp_path: Any,
    github: Any,
    pauses: list[float],
) -> None:
    github.add(41, state="CLOSED")
    github.add(42, blocked_by=[41], body=_block("- Blocked by: #41"))

    _run_setup(monkeypatch, tmp_path, github, [], git_ok=True)

    assert pauses == []
    assert json.loads(capsys.readouterr().out)["links_text"] == "unchanged"


def test_a_failed_second_read_keeps_the_first(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    tmp_path: Any,
    github: Any,
    pauses: list[float],
) -> None:
    """F-010: a failed re-read never throws the first, successful read away —
    the repair and the check still run on it, with a warning (with
    ``--despite-blockers``: the copy-only #41 would stop it — F-012)."""
    github.add(42, body=_block("- Blocked by: #41"))
    github.refuse = {"read-again"}

    git_seen = _run_setup(monkeypatch, tmp_path, github, ["--despite-blockers"], git_ok=True)

    out = json.loads(capsys.readouterr().out)
    # The repair reads the links once more, which fails too.
    assert out["links_text"] == "failed"
    assert "could not be read again" in out["links_warning"]
    assert "issue_links.py sync --issue 42" in out["links_warning"]
    assert git_seen


def test_a_failed_second_read_still_stops_on_an_open_blocker(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    tmp_path: Any,
    github: Any,
    pauses: list[float],
) -> None:
    """F-010: the first read showed an open native blocker — setup stops on it."""
    github.add(41, title="Open")
    github.add(42, blocked_by=[41], body=_block("- Blocked by: #41, #43"))
    github.refuse = {"read-again"}

    with pytest.raises(SystemExit) as exc:
        _run_setup(monkeypatch, tmp_path, github, [], git_ok=False)

    assert exc.value.code == 3
    out = json.loads(capsys.readouterr().out)
    assert out["stop"] == "open_blockers"
    # F-012: #43, named by the copy only, is a doubt and joins the stop.
    assert [(ref["number"], ref["state"]) for ref in out["blockers"]] == [(41, "open"), (43, "unknown")]
    assert len(pauses) == 1


def test_a_failed_second_read_stops_on_a_copy_only_blocker(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    tmp_path: Any,
    github: Any,
    pauses: list[float],
) -> None:
    """F-012: the copy names #43, the first read lagged, the re-read failed:
    #43 could be neither confirmed nor ruled out — a doubt keeps it."""
    github.add(40, title="Done", state="CLOSED")
    github.add(42, blocked_by=[40], body=_block("- Blocked by: #40, #43"))
    github.refuse = {"read-again"}

    with pytest.raises(SystemExit) as exc:
        _run_setup(monkeypatch, tmp_path, github, [], git_ok=False)

    assert exc.value.code == 3
    out = json.loads(capsys.readouterr().out)
    assert out["stop"] == "open_blockers"
    assert out["blockers"] == [
        {"number": 43, "title": "", "state": "unknown", "state_reason": "", "closed_at": None},
    ]
    # F-016: the stop says why #43 is unknown — a read that failed.
    assert "could not be read again" in out["warning"]


def _flaky_second_read(monkeypatch: pytest.MonkeyPatch) -> list[int]:
    """Make only the 2nd ``read_links`` call fail (the lag re-read)."""
    import issue_links

    real = issue_links.read_links
    calls: list[int] = []

    def flaky(issue: int, **kwargs: Any) -> Any:
        calls.append(issue)
        if len(calls) == 2:
            raise issue_links.LinkError("HTTP 502")
        return real(issue, **kwargs)

    monkeypatch.setattr(issue_links, "read_links", flaky)
    return calls


def test_a_later_read_rules_out_an_unverified_blocker(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    tmp_path: Any,
    github: Any,
    pauses: list[float],
) -> None:
    """F-018: the re-read failed, a later read works and does not show #43:
    it settles the doubt — the copy was stale, setup goes on and the repair
    drops #43 from the copy."""
    github.add(40, title="Done", state="CLOSED")
    github.add(42, blocked_by=[40], body="intro\n\n" + _block("- Blocked by: #40, #43"))
    calls = _flaky_second_read(monkeypatch)

    git_seen = _run_setup(monkeypatch, tmp_path, github, [], git_ok=True)

    out = json.loads(capsys.readouterr().out)
    assert out["links_text"] == "updated"
    assert out["links_warning"] == ""
    assert github.issue(42).body == "intro\n\n" + _block("- Blocked by: #40")
    assert len(calls) == 4  # first read, failed re-read, the settling read, the repair's read
    assert git_seen


def test_a_later_read_confirms_an_unverified_blocker(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    tmp_path: Any,
    github: Any,
    pauses: list[float],
) -> None:
    """F-018: the later read shows #43, open: the stop names it with its real
    state and title, not as unknown."""
    github.add(43, title="Real blocker")
    body = "intro\n\n" + _block("- Blocked by: #43")
    github.add(42, body=body)
    github.link_unseen(42, blocker=43)
    github.lagging = 1  # only the first read misses the link
    _flaky_second_read(monkeypatch)

    with pytest.raises(SystemExit) as exc:
        _run_setup(monkeypatch, tmp_path, github, [], git_ok=False)

    assert exc.value.code == 3
    out = json.loads(capsys.readouterr().out)
    assert [(ref["number"], ref["state"], ref["title"]) for ref in out["blockers"]] == [(43, "open", "Real blocker")]
    assert out["warning"] == ""
    assert github.issue(42).body == body


def test_an_unverified_blocker_stays_in_the_copy_when_no_read_works(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    tmp_path: Any,
    github: Any,
    pauses: list[float],
) -> None:
    """F-012 / F-014 still hold when every later read fails: #43 is unknown
    and the copy keeps it."""
    github.add(40, title="Done", state="CLOSED")
    body = "intro\n\n" + _block("- Blocked by: #40, #43")
    github.add(42, blocked_by=[40], body=body)
    github.refuse = {"read-again"}

    with pytest.raises(SystemExit) as exc:
        _run_setup(monkeypatch, tmp_path, github, [], git_ok=False)

    assert exc.value.code == 3
    out = json.loads(capsys.readouterr().out)
    assert [(ref["number"], ref["state"]) for ref in out["blockers"]] == [(43, "unknown")]
    assert github.issue(42).body == body

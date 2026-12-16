"""Tests for ``SPHarness/scripts/setup_task.py``.

The declaration truth table lives in ``test_targets.py``; these pin the
wiring: refusals come before any branch or worktree work, the next phase
follows the lane, and the script prints the text the user reads.
"""

from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path
from typing import Any

import pytest

from SPHarness.tests._sample import SAMPLE_BASE, Sample
from SPHarness.tests.conftest import write_harness_python, write_settings


@pytest.fixture(autouse=True)
def _records(tmp_path_factory: pytest.TempPathFactory, monkeypatch: pytest.MonkeyPatch) -> Path:
    """QS-466: the session record of every setup lands in a temporary directory, never in a real ``.git``."""
    from launchers import sessions

    records = tmp_path_factory.mktemp("sph-sessions")
    monkeypatch.setattr(sessions, "record_path", lambda _work_dir, issue: records / f"SMP_{issue}.json")
    return records


class BaseWorld:
    """QS-540: what ``task_base`` answers the setup — the branches on origin, the local task branches — and the
    label calls it received (``("ensure", base)``, and ``("set", issue, base, labels)`` for an edit that changes
    something, as ``task_base.set_label`` decides)."""

    def __init__(self) -> None:
        self.origin = {SAMPLE_BASE, "integration", "beta-test", "release_2"}
        self.branches: set[str] = set()
        self.calls: list[tuple] = []
        self.label_error: str | None = None
        self.origin_error: str | None = None
        self.branch_error: str | None = None
        self.on_ensure: Any = None

    def local_branch(self, where: Any, branch: str) -> bool | str:
        self.calls.append(("local_branch", branch))
        return self.branch_error if self.branch_error is not None else branch in self.branches

    def remote_heads(self, where: Any, branches: list[str]) -> set[str] | str:
        self.calls.append(("remote_heads", tuple(branches)))
        if self.origin_error is not None:
            return self.origin_error
        return {branch for branch in branches if branch in self.origin}

    def ensure_label(self, base: str) -> str | None:
        if self.on_ensure is not None:
            self.on_ensure()
        self.calls.append(("ensure", base))
        return self.label_error

    def set_label(self, where: Any, issue: int, base: str, labels: list[str]) -> str | None:
        import task_base

        if task_base.unchanged(labels, base):
            return None
        self.calls.append(("set", issue, base, list(labels)))
        return self.label_error

    def label_calls(self) -> list[tuple]:
        return [call for call in self.calls if call[0] in ("ensure", "set")]


@pytest.fixture(autouse=True)
def base_world(monkeypatch: pytest.MonkeyPatch) -> BaseWorld:
    """QS-540: the origin checks and the label calls of the setup are answered here; a case changes the world."""
    import project_settings
    import task_base

    world = BaseWorld()
    for name in ("local_branch", "remote_heads", "ensure_label", "set_label"):
        monkeypatch.setattr(task_base, name, getattr(world, name))
    monkeypatch.setattr(project_settings, "subprocess", _RealRefFormat(subprocess.run))
    return world


class _RealRefFormat:
    """``subprocess`` as ``project_settings`` sees it: ``git check-ref-format`` (the base name check) always runs
    for real, every other call goes to ``subprocess.run`` as the test has it, faked or not."""

    def __init__(self, real_run: Any) -> None:
        self._real_run = real_run

    def __getattr__(self, name: str) -> Any:
        return getattr(subprocess, name)

    def run(self, cmd: list[str], **kwargs: Any) -> Any:
        if cmd[:2] == ["git", "check-ref-format"]:
            return self._real_run(cmd, **kwargs)
        return subprocess.run(cmd, **kwargs)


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


def test_complete_task_declaration_passes(monkeypatch: pytest.MonkeyPatch) -> None:
    import setup_task

    import utils

    fake_run, _seen = _make_fake_run(["kind:feature", "target:factory"])
    monkeypatch.setattr(utils, "run", fake_run)
    setup_task.check_declaration(332)  # returns without exiting


def test_check_declaration_returns_the_labels(monkeypatch: pytest.MonkeyPatch) -> None:
    """`main` reuses `check_declaration`'s already-fetched labels (the
    render context, the launcher's lane) — no second `gh` call."""
    import setup_task

    import utils

    fake_run, seen = _make_fake_run(["kind:feature", "target:factory"])
    monkeypatch.setattr(utils, "run", fake_run)
    labels, _title = setup_task.check_declaration(332)
    assert labels == ["kind:feature", "target:factory"]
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
    assert set(out["missing"]) == {"kind", "target"}
    # Actionable, with the REAL issue number substituted.
    assert "gh issue edit 42 --add-label" in out["detail"]
    assert "<N>" not in out["detail"]


def test_conflicting_declaration_refuses(monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    import setup_task

    import utils

    fake_run, _seen = _make_fake_run(["kind:bug", "target:product", "target:factory"])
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
        return subprocess.CompletedProcess(args=cmd, returncode=0, stdout=json.dumps({"labels": None}), stderr="")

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


def test_gh_failure_refuses(monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    import setup_task

    import utils

    fake_run, _seen = _make_fake_run(None, gh_rc=1)
    monkeypatch.setattr(utils, "run", fake_run)
    with pytest.raises(SystemExit) as exc:
        setup_task.check_declaration(42)
    assert exc.value.code == 1
    assert "error" in json.loads(capsys.readouterr().out)


def test_main_refuses_before_any_git_work(monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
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
# The render hook fails loudly at worktree birth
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

    monkeypatch.setattr(utils, "run", _fake_run_success(["kind:feature", "target:factory"]))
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

    monkeypatch.setattr(utils, "run", _fake_run_success(["kind:feature", "target:factory"]))
    monkeypatch.setattr(setup_task, "get_main_worktree", lambda: tmp_path)
    monkeypatch.setattr(render_agents, "render_all", _boom)
    monkeypatch.setattr("sys.argv", ["setup_task.py", "42", "--no-worktree", "--title", "T"])

    with pytest.raises(SystemExit) as exc:
        setup_task.main()
    assert exc.value.code == 1
    out = json.loads(capsys.readouterr().out)
    assert out["error"] == "agent render failed"
    assert "boom" in out["detail"]


def test_a_missing_required_page_stops_the_setup(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], sample: Sample
) -> None:
    """QS-617 AC-5: a project without its rules gets an error that names the page, and no agent."""
    import setup_task

    import utils

    (sample.main / "docs/project/rules.md").unlink()
    monkeypatch.setattr(utils, "run", _fake_run_success(["kind:feature", "target:factory"]))
    monkeypatch.setattr(setup_task, "get_main_worktree", lambda: sample.main)
    monkeypatch.setattr("sys.argv", ["setup_task.py", "42", "--no-worktree", "--title", "T"])

    with pytest.raises(SystemExit) as exc:
        setup_task.main()
    assert exc.value.code == 1
    out = json.loads(capsys.readouterr().out)
    assert out["error"] == "agent render failed"
    assert f"required page missing in {sample.main}: docs/project/rules.md" in out["detail"]
    assert not (sample.main / ".claude").exists()


# ---------------------------------------------------------------------------
# setup_task forwards the labels' lane to the launcher
# ---------------------------------------------------------------------------


def test_setup_task_passes_labels_lane(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], tmp_path
) -> None:
    import render_agents
    import setup_task
    import targets

    import utils

    labels = ["kind:bug", "target:product"]
    seen: dict = {}

    def build_payload(*_args: Any, **kwargs: Any) -> dict:
        seen.update(kwargs)
        return {"launch_error": None, "message": "fake"}

    monkeypatch.setattr(utils, "run", _fake_run_success(labels))
    monkeypatch.setattr(setup_task, "get_main_worktree", lambda: tmp_path)
    monkeypatch.setattr(render_agents, "render_all", lambda *a, **k: [])
    monkeypatch.setattr(setup_task.claude_launcher, "build_payload", build_payload)
    monkeypatch.setattr(
        "sys.argv",
        ["setup_task.py", "42", "--no-worktree", "--title", "T"],
    )

    setup_task.main()
    assert seen["lane"] == targets.parse_axes(labels)["lane"] == "bug-product"
    out = json.loads(capsys.readouterr().out)
    assert out["launch_error"] is None
    # The success JSON carries the link warning (the fake answers the
    # GraphQL read with an empty stdout: links unread).
    assert out["links_warning"]


def test_two_label_declaration_is_enough(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], tmp_path
) -> None:
    """QS-473 (AC-6): an issue declared by ``kind:*`` + ``target:*`` alone —
    no ``scale:*`` label — is set up."""
    import render_agents
    import setup_task

    import utils

    monkeypatch.setattr(utils, "run", _fake_run_success(["kind:feature", "target:factory"]))
    monkeypatch.setattr(setup_task, "get_main_worktree", lambda: tmp_path)
    monkeypatch.setattr(render_agents, "render_all", lambda *a, **k: [])
    monkeypatch.setattr(
        "sys.argv",
        ["setup_task.py", "42", "--no-worktree", "--title", "T"],
    )
    setup_task.main()
    out = json.loads(capsys.readouterr().out)
    assert "error" not in out
    assert out["branch"] == "SMP_42"


# ---------------------------------------------------------------------------
# An unknown `--next-cmd` is refused before any gh or git call
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("next_cmd", ["made-up-phase", "//create-plan"])
def test_unknown_phase_is_refused_before_any_call(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    next_cmd: str,
) -> None:
    """An unknown phase prints the error JSON and exits 1 with no ``gh``
    and no git call — both seams (``utils.run`` and the
    ``worktree-setup.sh`` subprocess) raise."""
    import setup_task
    from launchers.phases import PHASE_TO_AGENT

    import utils

    def no_call(cmd: list[str], **_kwargs: Any) -> subprocess.CompletedProcess[str]:
        raise AssertionError(f"a command ran before the phase check: {cmd}")

    monkeypatch.setattr(utils, "run", no_call)
    monkeypatch.setattr(setup_task.subprocess, "run", no_call)
    monkeypatch.setattr(setup_task, "get_main_worktree", lambda: (_ for _ in ()).throw(AssertionError("git")))
    monkeypatch.setattr("sys.argv", ["setup_task.py", "42", "--next-cmd", next_cmd])
    with pytest.raises(SystemExit) as exc:
        setup_task.main()
    assert exc.value.code == 1
    out = json.loads(capsys.readouterr().out)
    assert out == {
        "error": f"unknown phase '{next_cmd}' — refusing to set up",
        "detail": "known phases: " + ", ".join(sorted(PHASE_TO_AGENT)),
    }


@pytest.mark.parametrize("next_cmd", ["/diagnose-task", "diagnose-task"])
def test_fail_render_remedy_carries_the_real_next_cmd(capsys: pytest.CaptureFixture[str], next_cmd: str) -> None:
    import setup_task

    with pytest.raises(SystemExit) as exc:
        setup_task._fail_render(ImportError("no jinja2"), "/wd", 340, "T", next_cmd)
    assert exc.value.code == 1
    detail = json.loads(capsys.readouterr().out)["detail"]
    assert "next_step.py --next-cmd diagnose-task --work-dir /wd" in detail
    assert "--next-cmd /diagnose-task" not in detail


def test_render_failure_remedy_uses_the_passed_next_cmd(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], tmp_path
) -> None:
    import sys

    import setup_task

    import utils

    monkeypatch.setattr(utils, "run", _fake_run_success(["kind:bug", "target:product"]))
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
# The blocker checks, before any git command
# ---------------------------------------------------------------------------

_TASK = ["kind:feature", "target:factory"]


def _composite_run(gh: Any, labels: list[str], *, git_ok: bool):
    """Labels from ``gh issue view``; the GraphQL read from the fake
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
        # F-006: nothing is created before a stop. In this branch-only setup
        # `get_main_worktree` is the first git call of `main`, so a stop comes
        # before it; with a worktree, that read-only call comes first, for the
        # settings check (QS-514).
        if not git_ok:
            raise AssertionError("get_main_worktree ran before the blocker check")
        return tmp_path

    monkeypatch.setattr(setup_task, "get_main_worktree", main_worktree)
    monkeypatch.setattr(render_agents, "render_all", lambda *a, **k: [])
    monkeypatch.setattr(
        "sys.argv",
        ["setup_task.py", "42", "--no-worktree", "--title", "T", *argv_extra],
    )
    setup_task.main()
    return git_seen


@pytest.fixture
def github() -> Any:
    from SPHarness.tests._fake_github import FakeGitHub

    return FakeGitHub()


def test_open_blocker_stops_before_git(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], tmp_path: Any, github: Any
) -> None:
    """AC-10: exit 3 with the ``open_blockers`` object, before any git command."""
    github.add(41, title="First slice")
    github.add(42, blocked_by=[41])

    with pytest.raises(SystemExit) as exc:
        _run_setup(monkeypatch, tmp_path, github, [], git_ok=False)

    assert exc.value.code == 3
    out = json.loads(capsys.readouterr().out)
    assert out.pop("message").startswith("#41 — First slice — open")
    assert out == {
        "stop": "open_blockers",
        "issue": 42,
        "blockers": [{"number": 41, "title": "First slice", "state": "open", "state_reason": "", "closed_at": None}],
    }


def test_open_blocker_stop_lists_abandoned(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], tmp_path: Any, github: Any
) -> None:
    """AC-10: the open-blocker stop lists the open and abandoned blockers —
    never a blocker that is done."""
    github.add(39, title="Done", state="CLOSED")
    github.add(40, title="Dropped", state="CLOSED", state_reason="NOT_PLANNED", closed_at="2026-12-03T08:00:00Z")
    github.add(41, title="Open")
    github.add(42, blocked_by=[39, 40, 41])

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


def test_abandoned_blocker_stops(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], tmp_path: Any, github: Any
) -> None:
    """AC-11: every blocker closed, one as ``not_planned`` → the abandoned stop."""
    github.add(39, title="Done", state="CLOSED")
    github.add(40, title="Dropped", state="CLOSED", state_reason="NOT_PLANNED")
    github.add(38, title="Dup", state="CLOSED", state_reason="DUPLICATE")
    github.add(42, blocked_by=[38, 39, 40])

    with pytest.raises(SystemExit) as exc:
        _run_setup(monkeypatch, tmp_path, github, [], git_ok=False)

    assert exc.value.code == 3
    out = json.loads(capsys.readouterr().out)
    assert "gh issue reopen 40, then /sph-setup-task --issue 40" in out.pop("message")
    assert out == {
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
    github.add(42, blocked_by=[41])

    git_seen = _run_setup(monkeypatch, tmp_path, github, ["--despite-blockers"], git_ok=True)

    out = json.loads(capsys.readouterr().out)
    assert out["links_warning"] == ""
    assert git_seen


def test_closed_blockers_go_on(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], tmp_path: Any, github: Any
) -> None:
    """Only GitHub's links count: an old text copy in the body, naming an
    open issue, is neither followed nor rewritten."""
    github.add(41, state="CLOSED")
    github.add(43)
    body = "intro\n\n<!-- qs-links:start -->\n- Blocked by: #41, #43\n<!-- qs-links:end -->"
    github.add(42, blocked_by=[41], body=body)

    git_seen = _run_setup(monkeypatch, tmp_path, github, [], git_ok=True)

    out = json.loads(capsys.readouterr().out)
    assert out["links_warning"] == ""
    assert "links_text" not in out
    assert git_seen
    assert len(github.select("read")) == 1
    assert github.select("patch") == []
    assert github.issue(42).body == body


@pytest.mark.parametrize("how", ["refuse", "explode", "subprocess"])
def test_links_unread(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    tmp_path: Any,
    github: Any,
    how: str,
) -> None:
    """AC-12: links that cannot be read → a warning; setup goes on."""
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
    assert "no blocker was checked" in out["links_warning"]
    assert git_seen


# ---------------------------------------------------------------------------
# The next phase, the user's text, the issue sources (--new, --auto)
# ---------------------------------------------------------------------------


def _fake_world(gh: Any, labels: list[str]):
    """``gh issue view`` answers ``labels``; other gh calls and ``git ls-remote``
    go to the fake GitHub; any other git command succeeds."""

    def fake_run(cmd: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        if cmd[:3] == ["gh", "issue", "view"]:
            return subprocess.CompletedProcess(cmd, 0, _gh_labels_response(labels), "")
        if cmd[0] == "gh" or cmd[:2] == ["git", "ls-remote"]:
            return gh(cmd, **kwargs)
        return subprocess.CompletedProcess(cmd, 0, "", "")

    return fake_run


def _main(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Any, gh: Any, labels: list[str], argv: list[str], *, run: Any = None
) -> dict:
    """Run ``main``; return the ``build_payload`` kwargs. ``run`` replaces the fake world of ``utils.run``."""
    import render_agents
    import setup_task

    import utils

    seen: dict = {}

    def build_payload(*args: Any, **kwargs: Any) -> dict:
        seen.update(kwargs, issue=args[1])
        return {"agent": "sph-x", "launch_error": None, "message": "HANDOFF"}

    monkeypatch.setattr(utils, "run", run or _fake_world(gh, labels))
    monkeypatch.setattr(setup_task, "get_main_worktree", lambda: tmp_path)
    monkeypatch.setattr(render_agents, "render_all", lambda *a, **k: [])
    monkeypatch.setattr(setup_task.claude_launcher, "build_payload", build_payload)
    monkeypatch.setattr("sys.argv", ["setup_task.py", *argv])
    setup_task.main()
    return seen


@pytest.mark.parametrize(
    ("labels", "expected"),
    [(["kind:bug", "target:product"], "/diagnose-task"), (["kind:bug", "target:factory"], "/create-plan")],
)
def test_next_phase_follows_the_lane(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    tmp_path: Any,
    github: Any,
    labels: list[str],
    expected: str,
) -> None:
    github.add(42)
    seen = _main(monkeypatch, tmp_path, github, labels, ["42", "--no-worktree"])
    assert seen["next_cmd"] == expected
    out = json.loads(capsys.readouterr().out)
    assert out["message"].startswith("Task #42 set up.")


@pytest.mark.parametrize(
    "argv",
    [
        [],
        ["42", "--auto"],
        ["--auto", "--no-worktree"],
        ["--auto", "--despite-blockers"],
        ["--new", "--title", "T"],
    ],
)
def test_usage_errors_exit_2_before_any_call(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], argv: list[str]
) -> None:
    import setup_task

    import utils

    def no_call(cmd: list[str], **_kwargs: Any) -> Any:
        raise AssertionError(f"a command ran: {cmd}")

    monkeypatch.setattr(utils, "run", no_call)
    monkeypatch.setattr("sys.argv", ["setup_task.py", *argv])
    with pytest.raises(SystemExit) as exc:
        setup_task.main()
    assert exc.value.code == 2
    assert json.loads(capsys.readouterr().out)["error"] == "bad arguments"


def test_new_refuses_an_incomplete_lane_before_gh(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], tmp_path: Any, github: Any
) -> None:
    body = tmp_path / "body.md"
    body.write_text("text", encoding="utf-8")
    with pytest.raises(SystemExit) as exc:
        _main(
            monkeypatch,
            tmp_path,
            github,
            [],
            ["--new", "--title", "T", "--body-file", str(body), "--labels", "kind:bug"],
        )
    assert exc.value.code == 2
    assert json.loads(capsys.readouterr().out)["missing"] == ["target"]
    assert github.select("create") == []


def test_new_files_the_issue_then_sets_it_up(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], tmp_path: Any, github: Any
) -> None:
    body = tmp_path / "body.md"
    body.write_text("the user's text\nverbatim", encoding="utf-8")
    labels = ["kind:feature", "target:factory"]
    seen = _main(
        monkeypatch,
        tmp_path,
        github,
        labels,
        ["--new", "--title", "T", "--body-file", str(body), "--labels", ",".join(labels), "--no-worktree"],
    )
    created = github.issue(seen["issue"])
    assert (created.title, created.body, created.labels) == (
        "T",
        "the user's text\nverbatim",
        [*labels, f"base:{SAMPLE_BASE}"],
    )
    assert json.loads(capsys.readouterr().out)["branch"] == f"SMP_{seen['issue']}"


def test_auto_with_nothing_to_start_stops(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], tmp_path: Any, github: Any
) -> None:
    with pytest.raises(SystemExit) as exc:
        _main(monkeypatch, tmp_path, github, [], ["--auto"])
    assert exc.value.code == 3
    out = json.loads(capsys.readouterr().out)
    assert out["stop"] == "nothing_to_start"
    assert out["message"]


def test_auto_sets_up_the_pick(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], tmp_path: Any, github: Any
) -> None:
    github.add(41, state="CLOSED", closed_at="2026-12-01T00:00:00Z")
    github.add(42, title="Next", labels=_TASK, blocked_by=[41])
    import setup_task

    monkeypatch.setattr(setup_task.subprocess, "run", lambda cmd, **_k: subprocess.CompletedProcess(cmd, 0, "", ""))
    monkeypatch.setattr(setup_task, "check_worktrees_dir", lambda _main: tmp_path)
    seen = _main(monkeypatch, tmp_path, github, _TASK, ["--auto"])
    assert seen["issue"] == 42
    assert json.loads(capsys.readouterr().out)["message"].startswith("Auto-picked #42 — unblocked by #41")


# ---------------------------------------------------------------------------
# QS-466 — the setup starts the next phase's session
# ---------------------------------------------------------------------------


def _worktree_setup(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Any,
    claude: Any = None,
    *,
    stdout: str = "",
    stderr: str = "",
    returncode: int = 0,
    calls: list[list[str]] | None = None,
    settings: bool = False,
) -> Path:
    """``worktree-setup.sh`` exits ``returncode`` printing ``stdout`` and ``stderr``, and the worktree is ``tmp_path/<prefix>_<N>``;
    ``claude`` answers ``claude`` calls. ``calls`` records the script's command lines; with ``settings`` the
    worktrees directory comes from the real settings check (QS-514), not ``tmp_path``."""
    import setup_task

    def fake_subprocess_run(cmd: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        if cmd[:1] == ["claude"]:
            if claude is not None:
                return claude(cmd, **kwargs)
            if cmd[1:2] == ["agents"]:  # QS-498: the sweep's listing, with nothing listed
                return subprocess.CompletedProcess(cmd, 0, "[]", "")
            raise AssertionError(f"unexpected claude call {cmd}")
        if calls is not None and cmd[:1] == ["bash"]:
            calls.append(list(cmd))
        return subprocess.CompletedProcess(cmd, returncode, stdout, stderr)

    monkeypatch.setattr(setup_task.subprocess, "run", fake_subprocess_run)
    if not settings:
        monkeypatch.setattr(setup_task, "check_worktrees_dir", lambda _main: tmp_path)
    return tmp_path / "SMP_42"


def test_setup_starts_the_next_session(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], tmp_path: Any, github: Any
) -> None:
    """AC-9: the session is launched with the short name given; the launch text follows the header."""
    github.add(42, labels=_TASK)
    _worktree_setup(monkeypatch, tmp_path)
    seen = _main(monkeypatch, tmp_path, github, _TASK, ["42", "--short-name", "import old recipes"])
    assert seen["launch"] is True
    assert seen["short_name"] == "import old recipes"
    assert seen["next_cmd"] == "/create-plan"
    out = json.loads(capsys.readouterr().out)
    assert out["message"].startswith("Task #42 set up.")
    assert out["message"].endswith("\n\nHANDOFF")
    assert out["launch_error"] is None
    assert out["agent"] == "sph-x"


def test_no_worktree_starts_nothing(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], tmp_path: Any, github: Any
) -> None:
    github.add(42, labels=_TASK)
    seen = _main(monkeypatch, tmp_path, github, _TASK, ["42", "--no-worktree", "--short-name", "a b"])
    assert seen["launch"] is False
    out = json.loads(capsys.readouterr().out)
    assert "HANDOFF" not in out["message"]
    assert out["launch_error"] is None


def test_a_failed_launch_does_not_fail_the_setup(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], tmp_path: Any, github: Any
) -> None:
    """The real launcher, a ``claude --bg`` that fails: the setup ends normally with ``launch_error``."""
    import render_agents
    import setup_task

    import utils

    github.add(42, labels=_TASK)
    work_dir = _worktree_setup(
        monkeypatch, tmp_path, claude=lambda cmd, **_k: subprocess.CompletedProcess(cmd, 1, "", "error: no --bg\n")
    )
    work_dir.mkdir()
    monkeypatch.setattr(utils, "run", _fake_world(github, _TASK))
    monkeypatch.setattr(setup_task, "get_main_worktree", lambda: tmp_path)
    monkeypatch.setattr(render_agents, "render_all", lambda *a, **k: [])
    monkeypatch.setattr(setup_task.claude_launcher, "_warn_if_cli_below_floor", lambda: None)
    monkeypatch.setattr("sys.argv", ["setup_task.py", "42", "--short-name", "a b"])
    setup_task.main()  # no SystemExit: exit 0
    out = json.loads(capsys.readouterr().out)
    assert out["launch_error"] == "error: no --bg"
    assert "\n\nThe session did not start: error: no --bg\n" in out["message"]


def test_setup_prints_no_hand_off_text(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], tmp_path: Any, github: Any, _records: Path
) -> None:
    """AC-8: the real launcher; none of the old keys, no ``/tmp/sph_launch_<N>.sh``."""
    import tempfile

    import render_agents
    import setup_task

    import utils

    def claude(cmd: list[str], **_k: Any) -> subprocess.CompletedProcess[str]:
        if cmd[1] == "--bg":
            return subprocess.CompletedProcess(cmd, 0, "backgrounded · abcd1234 · SMP_42 sph-plan a b\n", "")
        return subprocess.CompletedProcess(cmd, 0, "[]", "")

    before = set(Path(tempfile.gettempdir()).glob("sph_launch_*"))
    github.add(42, labels=_TASK)
    _worktree_setup(monkeypatch, tmp_path, claude=claude).mkdir()
    monkeypatch.setattr(utils, "run", _fake_world(github, _TASK))
    monkeypatch.setattr(setup_task, "get_main_worktree", lambda: tmp_path)
    monkeypatch.setattr(render_agents, "render_all", lambda *a, **k: [])
    monkeypatch.setattr(setup_task.claude_launcher, "_warn_if_cli_below_floor", lambda: None)
    monkeypatch.setattr("sys.argv", ["setup_task.py", "42", "--short-name", "a b"])
    setup_task.main()
    out = json.loads(capsys.readouterr().out)
    assert not {"new_context", "same_context", "handoff_text"} & set(out)
    # F-021: C5's five keys, the two of the pin included.
    assert {"agent", "phase_agent_pinned", "phase_model", "launch_error", "message"} <= set(out)
    assert out["agent"] == "sph-create-plan"
    assert out["phase_agent_pinned"] is False  # no agent file in the fake worktree
    assert out["phase_model"]
    assert 'Started "SMP_42 sph-plan a b" (session abcd1234).' in out["message"]
    assert set(Path(tempfile.gettempdir()).glob("sph_launch_*")) == before
    assert json.loads((_records / "SMP_42.json").read_text())["sessions"][0]["id"] == "abcd1234"


@pytest.mark.parametrize(("no_worktree", "launch"), [(False, True), (True, False)])
def test_the_render_remedy_launches(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    tmp_path: Any,
    github: Any,
    _records: Path,
    no_worktree: bool,
    launch: bool,
) -> None:
    """D22: the remedy after a failed render carries ``--launch`` (not for a branch-only setup),
    and the short name given is already stored for the session it starts."""
    import sys

    import setup_task

    import utils

    github.add(42, labels=_TASK)
    _worktree_setup(monkeypatch, tmp_path)
    monkeypatch.setattr(utils, "run", _fake_world(github, _TASK))
    monkeypatch.setattr(setup_task, "get_main_worktree", lambda: tmp_path)
    monkeypatch.setitem(sys.modules, "render_agents", None)
    argv = ["setup_task.py", "42", "--short-name", " import   old recipes "]
    monkeypatch.setattr("sys.argv", argv + (["--no-worktree"] if no_worktree else []))
    with pytest.raises(SystemExit) as exc:
        setup_task.main()
    assert exc.value.code == 1
    detail = json.loads(capsys.readouterr().out)["detail"]
    assert detail.endswith(" --launch") is launch
    assert "for the launcher" not in detail
    assert json.loads((_records / "SMP_42.json").read_text())["short_name"] == "import old recipes"


def test_a_new_worktree_forgets_the_sessions_of_an_earlier_setup(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], tmp_path: Any, github: Any, _records: Path
) -> None:
    """F-007: a worktree removed without the finish left its sessions recorded; the new setup does not
    take them for this task's, and says how to remove them (it removes nothing itself)."""
    from launchers import sessions

    old = sessions.empty()
    old["short_name"] = "old name"
    sessions.add_session(old, phase="create-plan", id="aaaa1111", session_id=None, title="SMP_42 sph-plan old name")
    sessions.save(_records / "SMP_42.json", old)
    github.add(42, labels=_TASK)
    _worktree_setup(monkeypatch, tmp_path)
    _main(monkeypatch, tmp_path, github, _TASK, ["42", "--short-name", "new name"])
    record = json.loads((_records / "SMP_42.json").read_text())
    assert record == {"short_name": "new name", "sessions": []}
    message = json.loads(capsys.readouterr().out)["message"]
    assert (
        "  Warning:   an earlier setup of #42 left a session that may still run: "
        "SMP_42 sph-plan old name (claude rm aaaa1111)"
    ) in message


def test_a_branch_only_setup_keeps_the_record(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], tmp_path: Any, github: Any, _records: Path
) -> None:
    from launchers import sessions

    old = sessions.empty()
    sessions.add_session(old, phase="create-plan", id="aaaa1111", session_id=None, title="SMP_42 sph-plan x")
    sessions.save(_records / "SMP_42.json", old)
    github.add(42, labels=_TASK)
    _main(monkeypatch, tmp_path, github, _TASK, ["42", "--no-worktree"])
    assert len(json.loads((_records / "SMP_42.json").read_text())["sessions"]) == 1
    assert "earlier setup" not in json.loads(capsys.readouterr().out)["message"]


def test_a_setup_rerun_on_an_existing_worktree_keeps_its_sessions(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], tmp_path: Any, github: Any, _records: Path
) -> None:
    """F-012: the worktree was already there (worktree-setup.sh exits 0, "already set up"): its recorded
    sessions are this task's, kept for the already-running check."""
    from launchers import sessions

    live = sessions.empty()
    sessions.add_session(live, phase="create-plan", id="aaaa1111", session_id=None, title="SMP_42 sph-plan a b")
    sessions.save(_records / "SMP_42.json", live)
    github.add(42, labels=_TASK)
    kept = f"Worktree {tmp_path}/SMP_42 already set up on SMP_42 tracking origin/SMP_42.\n"
    _worktree_setup(monkeypatch, tmp_path, stdout=kept).mkdir()  # the script reports it "already set up"
    _main(monkeypatch, tmp_path, github, _TASK, ["42", "--short-name", "a b"])
    assert [s["id"] for s in json.loads((_records / "SMP_42.json").read_text())["sessions"]] == ["aaaa1111"]
    assert "earlier setup" not in json.loads(capsys.readouterr().out)["message"]


def test_a_rebuilt_worktree_forgets_the_sessions_of_an_earlier_setup(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], tmp_path: Any, github: Any, _records: Path
) -> None:
    """QS-501 AC-1: the directory existed, but worktree-setup.sh rebuilt it (exit 0, no early-return
    line): a fresh worktree, so the recorded sessions are forgotten and named. A commit subject
    holding "already set up" in git's output does not count as the early-return line."""
    from launchers import sessions

    old = sessions.empty()
    sessions.add_session(old, phase="create-plan", id="aaaa1111", session_id=None, title="SMP_42 sph-plan old")
    sessions.save(_records / "SMP_42.json", old)
    github.add(42, labels=_TASK)
    rebuilt = (
        f"Worktree {tmp_path}/SMP_42 exists but is in a partial state\n"
        "HEAD is now at abc1234 a worktree already set up keeps its sessions\n"
    )
    # The directory exists before the run: the condition the pre-fix exists() check misread.
    _worktree_setup(monkeypatch, tmp_path, stdout=rebuilt).mkdir()
    _main(monkeypatch, tmp_path, github, _TASK, ["42", "--short-name", "a b"])
    assert json.loads((_records / "SMP_42.json").read_text())["sessions"] == []
    message = json.loads(capsys.readouterr().out)["message"]
    assert (
        "  Warning:   an earlier setup of #42 left a session that may still run: SMP_42 sph-plan old (claude rm aaaa1111)"
    ) in message


@pytest.mark.parametrize("state", ["absent", "worktree", "no-git", "unreadable"])
def test_a_failed_worktree_setup_forgets_the_sessions_only_when_the_worktree_was_absent(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    tmp_path: Any,
    github: Any,
    _records: Path,
    state: str,
) -> None:
    """QS-501 F-001: worktree-setup.sh exits 1 after it built a fresh worktree (a failed push): a worktree
    that was absent before the run makes the recorded sessions an earlier setup's, forgotten and named in
    the error, so a re-run after a fix by hand does not keep them. A worktree that existed is left alone.
    QS-517 F-011: a directory without `.git` held no worktree, so it counts as absent; QS-517 F-012: an
    unreadable one cannot be told, so it counts as a worktree."""
    if state == "unreadable" and os.geteuid() == 0:
        pytest.skip("root reads any directory")
    from launchers import sessions

    old = sessions.empty()
    old["short_name"] = "old name"
    sessions.add_session(old, phase="create-plan", id="aaaa1111", session_id=None, title="SMP_42 sph-plan old")
    sessions.save(_records / "SMP_42.json", old)
    github.add(42, labels=_TASK)
    work_dir = _worktree_setup(monkeypatch, tmp_path, stdout="Error: git push failed\n", returncode=1)
    if state != "absent":
        work_dir.mkdir()
    if state in ("worktree", "unreadable"):
        (work_dir / ".git").write_text("gitdir: elsewhere\n")
    if state == "unreadable":
        work_dir.chmod(0)
    try:
        with pytest.raises(SystemExit) as exc:
            _main(monkeypatch, tmp_path, github, _TASK, ["42", "--short-name", "new name"])
    finally:
        if state == "unreadable":
            work_dir.chmod(0o755)
    assert exc.value.code == 1
    out = json.loads(capsys.readouterr().out)
    assert out["error"] == "Worktree setup failed"
    record = json.loads((_records / "SMP_42.json").read_text())
    warning = "an earlier setup of #42 left a session that may still run: SMP_42 sph-plan old (claude rm aaaa1111)"
    if state in ("worktree", "unreadable"):
        assert record == old
        assert "earlier setup" not in out["detail"]
    else:
        assert record == {"short_name": "old name", "sessions": []}
        assert out["detail"] == f"Error: git push failed. Warning: {warning}"


@pytest.mark.parametrize(
    ("stdout", "forgotten"),
    [
        ("Worktree /w/SMP_42 exists but is in a partial state\nRemoving tracked worktree to recover...\n", True),
        (
            "Directory /w/SMP_42 exists but is not a tracked git worktree.\nRemoving stale directory to recover...\n",
            True,
        ),
        ("Error: /w/SMP_42 has uncommitted changes, stashes, or non-git content.\n", False),
        ("HEAD is now at abc1234 Removing stale directory to recover...\n", False),
        (
            "Worktree /w/SMP_42 exists but is in a partial state\nRemoving tracked worktree to recover...\n"
            "Error: 'git worktree remove --force' failed on /w/SMP_42.\n",
            False,
        ),
    ],
)
def test_a_failed_setup_that_rebuilt_an_existing_worktree_forgets_the_sessions(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    tmp_path: Any,
    github: Any,
    _records: Path,
    stdout: str,
    forgotten: bool,
) -> None:
    """QS-501 F-003: the worktree existed, the script removed it to rebuild it, then failed (a push): the
    sessions are an earlier setup's. A refusal, or a failed `git worktree remove --force` (QS-504), leaves
    the worktree alone and keeps them."""
    from launchers import sessions

    old = sessions.empty()
    sessions.add_session(old, phase="create-plan", id="aaaa1111", session_id=None, title="SMP_42 sph-plan old")
    sessions.save(_records / "SMP_42.json", old)
    github.add(42, labels=_TASK)
    work_dir = _worktree_setup(monkeypatch, tmp_path, stdout=stdout + "Error: git push failed\n", returncode=1)
    work_dir.mkdir()
    (work_dir / ".git").write_text("gitdir: elsewhere\n")  # a worktree (QS-517 F-011)
    with pytest.raises(SystemExit):
        _main(monkeypatch, tmp_path, github, _TASK, ["42"])
    detail = json.loads(capsys.readouterr().out)["detail"]
    sessions_left = json.loads((_records / "SMP_42.json").read_text())["sessions"]
    assert (sessions_left == []) is forgotten
    assert ("(claude rm aaaa1111)" in detail) is forgotten


def test_a_failed_worktree_setup_with_no_record_writes_none(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], tmp_path: Any, github: Any, _records: Path
) -> None:
    """QS-501 F-001: with nothing to forget, the failure path creates no record."""
    github.add(42, labels=_TASK)
    _worktree_setup(monkeypatch, tmp_path, stdout="Error: git push failed\n", returncode=1)
    with pytest.raises(SystemExit):
        _main(monkeypatch, tmp_path, github, _TASK, ["42"])
    assert json.loads(capsys.readouterr().out)["detail"] == "Error: git push failed"
    assert not (_records / "SMP_42.json").exists()


@pytest.mark.parametrize(
    ("stdout", "kept"),
    [
        ("Worktree /w/SMP_42 already set up on SMP_42 tracking origin/SMP_42.\n", True),
        ("Worktree /w/SMP_42 already set up on SMP_42 tracking origin/SMP_42.\r\n", True),
        ("HEAD is now at abc1234 x\u2028Worktree y already set up on SMP_42 tracking origin/SMP_42.\n", False),
        ("HEAD is now at abc1234 x\x0bWorktree y already set up on SMP_42 tracking origin/SMP_42.\n", False),
        ("Worktree /w/SMP_42 already set up on SMP_43 tracking origin/SMP_43.\n", False),
        ("", False),
    ],
)
def test_worktree_kept_reads_whole_newline_separated_lines(stdout: str, kept: bool) -> None:
    """QS-501 F-002: only ``\\n`` (with an optional ``\\r``) ends a line; a commit subject holding another
    line separator cannot forge the early-return line."""
    import setup_task

    assert setup_task._worktree_kept(stdout, "SMP_42") is kept


def test_the_stale_sessions_are_named_when_the_render_fails(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], tmp_path: Any, github: Any, _records: Path
) -> None:
    """F-014: the forgotten sessions' ids reach the user on the failure path too."""
    import sys

    import setup_task
    from launchers import sessions

    import utils

    old = sessions.empty()
    sessions.add_session(old, phase="create-plan", id="aaaa1111", session_id=None, title="SMP_42 sph-plan old")
    sessions.save(_records / "SMP_42.json", old)
    github.add(42, labels=_TASK)
    _worktree_setup(monkeypatch, tmp_path)
    monkeypatch.setattr(utils, "run", _fake_world(github, _TASK))
    monkeypatch.setattr(setup_task, "get_main_worktree", lambda: tmp_path)
    monkeypatch.setitem(sys.modules, "render_agents", None)
    monkeypatch.setattr("sys.argv", ["setup_task.py", "42"])
    with pytest.raises(SystemExit):
        setup_task.main()
    detail = json.loads(capsys.readouterr().out)["detail"]
    assert (
        "an earlier setup of #42 left a session that may still run: SMP_42 sph-plan old (claude rm aaaa1111)" in detail
    )


# ---------------------------------------------------------------------------
# QS-498 — the setup sweeps the sessions whose worktree is gone
# ---------------------------------------------------------------------------


def _old_session(tmp_path: Any) -> dict:
    """A session of an earlier setup of #42, whose worktree (under the main checkout ``tmp_path``) was removed."""
    worktree = tmp_path.parent / f"{tmp_path.name}-worktrees" / "SMP_42"
    return {"id": "aaaa1111", "kind": "background", "name": "SMP_42 sph-plan old name", "cwd": str(worktree)}


def _claude_listing(entries: Any, seen: list[list[str]]):
    def claude(cmd: list[str], **_k: Any) -> subprocess.CompletedProcess[str]:
        seen.append(list(cmd))
        if cmd[1:2] == ["agents"]:
            return subprocess.CompletedProcess(cmd, 0, entries if isinstance(entries, str) else json.dumps(entries), "")
        return subprocess.CompletedProcess(cmd, 0, "", "")

    return claude


def test_setup_sweeps_before_the_worktree_is_created(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], tmp_path: Any, github: Any
) -> None:
    """AC-7: after the fetch, before ``worktree-setup.sh``; the lines are ``Sessions:`` header lines."""
    import setup_task

    github.add(42, labels=_TASK)
    order: list[str] = []
    listing = _claude_listing([_old_session(tmp_path)], [])

    def claude(cmd: list[str], **_k: Any) -> Any:
        order.append(" ".join(cmd[:2]))
        return listing(cmd)

    _worktree_setup(monkeypatch, tmp_path, claude=claude)
    real_fake = setup_task.subprocess.run

    def tracking(cmd: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        if cmd[:1] == ["bash"]:
            order.append("worktree-setup.sh")
        return real_fake(cmd, **kwargs)

    monkeypatch.setattr(setup_task.subprocess, "run", tracking)
    _main(monkeypatch, tmp_path, github, _TASK, ["42", "--short-name", "a b"])
    assert order[:3] == ["claude agents", "claude rm", "worktree-setup.sh"]
    message = json.loads(capsys.readouterr().out)["message"]
    assert "\n  Sessions:  Removed a session whose worktree is gone: SMP_42 sph-plan old name (aaaa1111).\n" in message


def test_a_branch_only_setup_sweeps_too(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], tmp_path: Any, github: Any, fake_claude: Any
) -> None:
    fake_claude.agents([_old_session(tmp_path)])
    github.add(42, labels=_TASK)
    _main(monkeypatch, tmp_path, github, _TASK, ["42", "--no-worktree"])
    assert ["rm", "aaaa1111"] in fake_claude.calls()
    assert "  Sessions:  Removed a session" in json.loads(capsys.readouterr().out)["message"]


def test_an_earlier_session_is_removed_and_not_warned_about(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], tmp_path: Any, github: Any, _records: Path
) -> None:
    """AC-7: the session of an earlier setup is removed and leaves the record: no "may still run" warning."""
    from launchers import sessions

    old = sessions.empty()
    old["short_name"] = "old name"
    sessions.add_session(old, phase="create-plan", id="aaaa1111", session_id=None, title="SMP_42 sph-plan old name")
    sessions.save(_records / "SMP_42.json", old)
    github.add(42, labels=_TASK)
    seen: list[list[str]] = []
    _worktree_setup(monkeypatch, tmp_path, claude=_claude_listing([_old_session(tmp_path)], seen))
    _main(monkeypatch, tmp_path, github, _TASK, ["42", "--short-name", "new name"])
    assert ["claude", "rm", "aaaa1111"] in seen
    assert json.loads((_records / "SMP_42.json").read_text()) == {"short_name": "new name", "sessions": []}
    message = json.loads(capsys.readouterr().out)["message"]
    assert "may still run" not in message
    assert "Sessions:  Removed a session whose worktree is gone: SMP_42 sph-plan old name (aaaa1111)." in message


def test_a_failed_render_still_shows_the_sweep_lines(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], tmp_path: Any, github: Any
) -> None:
    """AC-7: the render fails after the sweep: its lines are in the error's ``detail``."""
    import sys

    import setup_task

    import utils

    github.add(42, labels=_TASK)
    _worktree_setup(monkeypatch, tmp_path, claude=_claude_listing([_old_session(tmp_path)], []))
    monkeypatch.setattr(utils, "run", _fake_world(github, _TASK))
    monkeypatch.setattr(setup_task, "get_main_worktree", lambda: tmp_path)
    monkeypatch.setitem(sys.modules, "render_agents", None)
    monkeypatch.setattr("sys.argv", ["setup_task.py", "42"])
    with pytest.raises(SystemExit):
        setup_task.main()
    detail = json.loads(capsys.readouterr().out)["detail"]
    assert detail.endswith("\nSessions: Removed a session whose worktree is gone: SMP_42 sph-plan old name (aaaa1111).")


@pytest.mark.parametrize("failure", ["branch", "worktree"])
def test_the_other_failures_show_the_sweep_lines(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], tmp_path: Any, github: Any, failure: str
) -> None:
    """R2-15: "Failed to create branch" and "Worktree setup failed" carry the lines too."""
    import render_agents
    import setup_task

    import utils

    github.add(42, labels=_TASK)
    _worktree_setup(monkeypatch, tmp_path, claude=_claude_listing([_old_session(tmp_path)], []))
    world = _fake_world(github, _TASK)

    def run(cmd: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        if cmd[:2] == ["git", "branch"]:
            return subprocess.CompletedProcess(cmd, 128, "", "fatal: not a valid object name")
        return world(cmd, **kwargs)

    def worktree_setup(cmd: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        if cmd[:1] == ["bash"]:
            return subprocess.CompletedProcess(cmd, 1, "", "worktree-setup.sh: no origin/trunk")
        return claude_run(cmd, **kwargs)

    claude_run = setup_task.subprocess.run
    monkeypatch.setattr(setup_task.subprocess, "run", worktree_setup)
    monkeypatch.setattr(utils, "run", run)
    monkeypatch.setattr(setup_task, "get_main_worktree", lambda: tmp_path)
    monkeypatch.setattr(render_agents, "render_all", lambda *a, **k: [])
    monkeypatch.setattr("sys.argv", ["setup_task.py", "42", *(["--no-worktree"] if failure == "branch" else [])])
    with pytest.raises(SystemExit) as exc:
        setup_task.main()
    assert exc.value.code == 1
    out = json.loads(capsys.readouterr().out)
    assert out["error"] == ("Failed to create branch" if failure == "branch" else "Worktree setup failed")
    assert out["detail"].endswith(
        "\nSessions: Removed a session whose worktree is gone: SMP_42 sph-plan old name (aaaa1111)."
    )


def test_a_sweep_that_cannot_list_does_not_fail_the_setup(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], tmp_path: Any, github: Any
) -> None:
    """AC-10: exit 0, the same keys, no ``Sessions:`` line; the listing is a ``warning:`` on stderr."""
    github.add(42, labels=_TASK)
    _worktree_setup(monkeypatch, tmp_path, claude=_claude_listing("{not json", []))
    _main(monkeypatch, tmp_path, github, _TASK, ["42", "--short-name", "a b"])  # no SystemExit: exit 0
    captured = capsys.readouterr()
    out = json.loads(captured.out)
    assert "Sessions:" not in out["message"]
    assert out["message"].endswith("\n\nHANDOFF")
    assert "warning: the running sessions could not be read (its output is not JSON)" in captured.err


# ---------------------------------------------------------------------------
# QS-514 — the worktrees directory comes from the project settings
# ---------------------------------------------------------------------------


def _nothing_runs(monkeypatch: pytest.MonkeyPatch, main: Path, listing: str | None = None) -> list[list[str]]:
    """Only ``get_main_worktree`` answers (``main``) and ``git … check-ignore`` (the settings check) runs for real;
    with ``listing``, ``git … worktree list --porcelain`` answers it too (QS-518: the "can be created" check comes
    after it). Any other command, gh or git, fails the test. Returns the listing calls made."""
    import setup_task

    import utils

    real_run = subprocess.run
    listed: list[list[str]] = []

    def no_call(cmd: list[str], **kwargs: Any) -> Any:
        if cmd[:1] == ["git"] and "check-ignore" in cmd:
            return real_run(cmd, **kwargs)
        if listing is not None and cmd[:1] == ["git"] and cmd[-3:] == ["worktree", "list", "--porcelain"]:
            listed.append(list(cmd))
            return subprocess.CompletedProcess(cmd, 0, listing, "")
        raise AssertionError(f"a command ran before the settings check: {cmd}")

    monkeypatch.setattr(utils, "run", no_call)
    monkeypatch.setattr(setup_task.subprocess, "run", no_call)
    monkeypatch.setattr(setup_task, "get_main_worktree", lambda: main)
    return listed


@pytest.mark.parametrize(
    "argv",
    [["42"], ["--auto"], ["--new", "--title", "T", "--body-file", "b.md", "--labels", "kind:feature,target:factory"]],
)
@pytest.mark.parametrize("name", ["settings.json", "settings.local.json"])
def test_bad_settings_stop_before_anything_is_created(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], tmp_path: Path, argv: list[str], name: str
) -> None:
    """AC-4: exit 2 naming the file, before any issue, branch or worktree — a re-run on an existing task included."""
    import setup_task

    path = write_settings(tmp_path, {"worktrees_dir": None}, name)
    _nothing_runs(monkeypatch, tmp_path)
    monkeypatch.setattr("sys.argv", ["setup_task.py", *argv])
    with pytest.raises(SystemExit) as exc:
        setup_task.main()
    assert exc.value.code == 2
    out = json.loads(capsys.readouterr().out)
    assert out["error"] == "bad project settings"
    assert str(path) in out["detail"]


@pytest.mark.parametrize("listed", [False, True])
def test_unusable_directory_stops_the_setup(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], git_main: Path, listed: bool
) -> None:
    """AC-8: a directory inside the main checkout that git does not ignore stops the setup, with the line to add.
    QS-518 AC-3: a re-run that would keep a worktree git lists is stopped too, before the listing is asked for."""
    import setup_task

    write_settings(git_main, {"worktrees_dir": "tasks/{project}"})
    listing = None
    if listed:
        kept = git_main.parent / "old" / "SMP_42"
        kept.mkdir(parents=True)
        listing = _listing(git_main, kept)
    asked = _nothing_runs(monkeypatch, git_main, listing)
    monkeypatch.setattr("sys.argv", ["setup_task.py", "42"])
    with pytest.raises(SystemExit) as exc:
        setup_task.main()
    assert exc.value.code == 2
    out = json.loads(capsys.readouterr().out)
    assert out["error"] == "worktrees directory not usable"
    assert "/tasks/repo/" in out["detail"]
    assert asked == []


def test_the_ignore_check_asks_about_a_task_worktree(git_main: Path) -> None:
    """QS-519 D7: git is asked about the worktree of a task (the branch of issue 0), so a rule for the task
    directories alone is enough; a rule for another prefix is not."""
    import setup_task

    write_settings(git_main, {"worktrees_dir": "wt"})
    (git_main / ".gitignore").write_text("/wt/SMP_*\n")
    assert setup_task.check_worktrees_dir(git_main) == git_main / "wt"
    (git_main / ".gitignore").write_text("/wt/ZZ_*\n")
    with pytest.raises(SystemExit) as exc:
        setup_task.check_worktrees_dir(git_main)
    assert exc.value.code == 2


@pytest.mark.parametrize(
    "case",
    [
        pytest.param(
            "file",
            marks=pytest.mark.skipif(hasattr(os, "geteuid") and os.geteuid() == 0, reason="root writes anywhere"),
        ),
        pytest.param("name-too-long"),
    ],
)
def test_a_directory_that_cannot_be_created_stops_the_setup(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], tmp_path: Path, case: str
) -> None:
    """Review F-023: an unwritable worktrees directory stops the setup before any issue is filed. QS-518 AC-5:
    so does one with a component over 255 bytes."""
    import setup_task

    main = tmp_path / "repo"
    main.mkdir()
    if case == "file":
        (tmp_path / "file").write_text("x")
        culprit, expected = tmp_path / "file", str(tmp_path / "file")
    else:
        culprit, expected = tmp_path / ("x" * 256), "cannot be looked at ("
    write_settings(main, {"worktrees_dir": str(culprit / "wt")})
    _nothing_runs(monkeypatch, main)
    monkeypatch.setattr(
        "sys.argv", ["setup_task.py", "--new", "--title", "T", "--body-file", "b.md", "--labels", ",".join(_TASK)]
    )
    with pytest.raises(SystemExit) as exc:
        setup_task.main()
    assert exc.value.code == 2
    out = json.loads(capsys.readouterr().out)
    assert out["error"] == "worktrees directory not usable"
    assert expected in out["detail"]


def _with_worktree_list(gh: Any, labels: list[str], listing: str):
    base = _fake_world(gh, labels)

    def fake_run(cmd: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        if cmd[:1] == ["git"] and cmd[-3:] == ["worktree", "list", "--porcelain"]:
            return subprocess.CompletedProcess(cmd, 0, listing, "")
        return base(cmd, **kwargs)

    return fake_run


def _listing(main: Path, worktree: Path | None) -> str:
    """``git worktree list --porcelain`` with the main checkout, then ``worktree`` on branch SMP_42 when given."""
    text = f"worktree {main}\nHEAD abc\nbranch refs/heads/{SAMPLE_BASE}\n"
    if worktree is not None:
        text += f"\nworktree {worktree}\nHEAD abc\nbranch refs/heads/SMP_42\n"
    return text


@pytest.mark.parametrize("argv", [["42"], ["--auto"]])
def test_a_kept_worktree_is_checked_in_its_own_directory(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    tmp_path: Path,
    github: Any,
    argv: list[str],
) -> None:
    """QS-518 AC-1: a re-run that keeps the worktree git lists as SMP_42 is not refused because the settings
    directory cannot be created: only the listed worktree's parent is checked, and the script gets it."""
    github.add(41, state="CLOSED", closed_at="2026-12-01T00:00:00Z")  # --auto picks an issue a close unblocked
    github.add(42, labels=_TASK, blocked_by=[41])
    main = tmp_path / "repo"
    main.mkdir()
    blocker = tmp_path / "file"
    blocker.write_text("x")
    write_settings(main, {"worktrees_dir": str(blocker / "wt")})
    kept = tmp_path / "old" / "SMP_42"
    kept.mkdir(parents=True)
    (kept / ".git").write_text("gitdir: elsewhere\n")  # a worktree (QS-517)
    calls: list[list[str]] = []
    _worktree_setup(monkeypatch, main, calls=calls, settings=True)
    seen = _main(monkeypatch, main, github, _TASK, argv, run=_with_worktree_list(github, _TASK, _listing(main, kept)))
    assert seen["issue"] == 42
    assert calls[-1][-2:] == [str(tmp_path / "old"), SAMPLE_BASE]
    assert json.loads(capsys.readouterr().out)["worktree_path"] == str(kept)


_UNUSABLE_CASES = [
    pytest.param("file", "other", id="file-listed-under-another-name"),
    pytest.param("file", None, id="file-not-listed"),
    pytest.param("long", None, id="name-too-long"),
    pytest.param(
        "read-only",
        None,
        id="read-only-with-an-unlisted-folder",
        marks=pytest.mark.skipif(hasattr(os, "geteuid") and os.geteuid() == 0, reason="root writes anywhere"),
    ),
]


@pytest.mark.parametrize(("case", "listed_name"), _UNUSABLE_CASES)
def test_a_settings_directory_that_would_be_used_is_checked(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    tmp_path: Path,
    case: str,
    listed_name: str | None,
) -> None:
    """QS-518 AC-2: when the settings directory would hold the worktree, it must be creatable; only the
    ``worktree list`` call runs before the stop."""
    import setup_task

    main = tmp_path / "repo"
    main.mkdir()
    if case == "file":
        (tmp_path / "file").write_text("x")
        directory = tmp_path / "file" / "wt"
    elif case == "long":
        directory = tmp_path / ("x" * 256) / "wt"
    else:
        directory = tmp_path / "wt"
        (directory / "SMP_42").mkdir(parents=True)
        directory.chmod(0o500)
    write_settings(main, {"worktrees_dir": str(directory)})
    listed = None if listed_name is None else tmp_path / "old" / listed_name
    asked = _nothing_runs(monkeypatch, main, _listing(main, listed))
    monkeypatch.setattr("sys.argv", ["setup_task.py", "42"])
    try:
        with pytest.raises(SystemExit) as exc:
            setup_task.main()
    finally:
        if case == "read-only":
            directory.chmod(0o700)
    assert exc.value.code == 2
    out = json.loads(capsys.readouterr().out)
    assert out["error"] == "worktrees directory not usable"
    assert str(directory) in out["detail"]
    assert len(asked) == 1


@pytest.mark.parametrize(
    "folder",
    [
        pytest.param("gone", id="folder-gone-under-a-file"),
        pytest.param(
            "kept",
            id="kept-folder-under-a-read-only-parent",
            marks=pytest.mark.skipif(hasattr(os, "geteuid") and os.geteuid() == 0, reason="root writes anywhere"),
        ),
    ],
)
def test_a_listed_worktree_whose_parent_cannot_be_created_is_checked(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], tmp_path: Path, folder: str
) -> None:
    """QS-518 review F-002: a kept worktree (QS-517: it holds its `.git`) under a read-only parent stops the
    setup, worktree-setup.sh may have to rebuild it there; the detail names that parent. QS-517: a worktree git
    lists as SMP_42 whose folder is gone follows the settings, so the settings directory is the one checked and
    named (this case was QS-518 AC-2b, which checked the gone folder's parent)."""
    import setup_task

    main = tmp_path / "repo"
    main.mkdir()
    settings_dir = tmp_path / "wt"
    if folder == "gone":
        (tmp_path / "file").write_text("x")
        settings_dir = tmp_path / "file" / "wt"
        parent = tmp_path / "old"
        checked = settings_dir
    else:
        parent = tmp_path / "old"
        (parent / "SMP_42").mkdir(parents=True)
        (parent / "SMP_42" / ".git").write_text("gitdir: elsewhere\n")
        parent.chmod(0o500)
        checked = parent
    write_settings(main, {"worktrees_dir": str(settings_dir)})
    asked = _nothing_runs(monkeypatch, main, _listing(main, parent / "SMP_42"))
    monkeypatch.setattr("sys.argv", ["setup_task.py", "42"])
    try:
        with pytest.raises(SystemExit) as exc:
            setup_task.main()
    finally:
        if folder == "kept":
            parent.chmod(0o700)
    assert exc.value.code == 2
    out = json.loads(capsys.readouterr().out)
    assert out["error"] == "worktrees directory not usable"
    assert f"the worktrees directory {checked} cannot be created" in out["detail"]
    assert len(asked) == 1


def test_setup_uses_the_configured_worktrees_dir(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], tmp_path: Path, github: Any
) -> None:
    """AC-5: the script gets the directory the settings give; the worktree reported is in it."""
    github.add(42, labels=_TASK)
    write_settings(tmp_path, {"worktrees_dir": "../wt/{project}"})
    write_settings(tmp_path, {"worktrees_dir": str(tmp_path.parent / "local" / "{project}")}, "settings.local.json")
    calls: list[list[str]] = []
    _worktree_setup(monkeypatch, tmp_path, calls=calls, settings=True)
    _main(monkeypatch, tmp_path, github, _TASK, ["42"])
    expected = tmp_path.parent / "local" / tmp_path.name
    assert calls == [
        ["bash", str(tmp_path / "SPHarness" / "scripts" / "worktree-setup.sh"), "SMP_42", str(expected), SAMPLE_BASE]
    ]
    out = json.loads(capsys.readouterr().out)
    assert out["worktree_path"] == str(expected / "SMP_42")
    assert f"  Worktree:  {expected / 'SMP_42'}" in out["message"]


@pytest.mark.parametrize(
    "content",
    ["not json", {"worktrees_dir": None}, "[" * 1_000_000 + "]" * 1_000_000],
    # Short ids (review F-027): the id lands in PYTEST_CURRENT_TEST, and a 2 MB one stops every subprocess (E2BIG).
    ids=["not-json", "null-dir", "too-deep"],
)
def test_bad_settings_never_stop_a_branch_only_setup(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], tmp_path: Path, github: Any, content: Any
) -> None:
    """AC-5 (review F-009): a branch-only setup does not check the settings, and its sweep, which reads them,
    falls back on the default directory instead of stopping."""
    import setup_task

    github.add(42, labels=_TASK)
    write_settings(tmp_path, content, "settings.local.json")
    monkeypatch.setattr(
        setup_task, "check_worktrees_dir", lambda _main: (_ for _ in ()).throw(AssertionError("checked"))
    )
    _main(monkeypatch, tmp_path, github, _TASK, ["42", "--no-worktree"])
    out = json.loads(capsys.readouterr().out)
    assert out["worktree_path"] == str(tmp_path)
    assert "sweep of the ghost sessions stopped" not in out["message"]


def _listed_elsewhere(main: Path, old: Path, listed_name: str) -> str:
    """The porcelain listing of ``main``, ``SMP_41`` and a worktree on ``SMP_42`` at ``old/listed_name``."""
    return (
        f"worktree {main}\nHEAD abc\nbranch refs/heads/{SAMPLE_BASE}\n\n"
        f"worktree {old / 'SMP_41'}\nHEAD abc\nbranch refs/heads/SMP_41\n\n"
        f"worktree {old / listed_name}\nHEAD abc\nbranch refs/heads/SMP_42\n"
    )


@pytest.mark.parametrize(
    ("listed_name", "state", "kept"),
    [
        ("SMP_42", "worktree", True),
        ("other-name", "worktree", False),
        ("SMP_42", "gone", False),
        ("SMP_42", "no-git", False),
        ("SMP_42", "unreadable", True),
    ],
)
def test_existing_worktree_wins_over_the_settings(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    tmp_path: Path,
    github: Any,
    listed_name: str,
    state: str,
    kept: bool,
) -> None:
    """AC-9: a worktree git lists for <prefix>_<N>, in a directory named <prefix>_<N>, stays the task's whatever the settings
    say — while it holds its `.git` (QS-517 AC-5): one deleted, or recreated without it, follows the settings.
    An unreadable one cannot be told and is kept (F-012): the script stops on its permissions."""
    if state == "unreadable" and os.geteuid() == 0:
        pytest.skip("root reads any directory")
    github.add(42, labels=_TASK)
    main, old, new = tmp_path / "main", tmp_path / "old-place", tmp_path / "new-place"
    if state != "gone":
        (old / listed_name).mkdir(parents=True)
    if state in ("worktree", "unreadable"):
        (old / listed_name / ".git").write_text("gitdir: elsewhere\n")
    if state == "unreadable":
        (old / listed_name).chmod(0)
    write_settings(main, {"worktrees_dir": str(new)})
    calls: list[list[str]] = []
    _worktree_setup(monkeypatch, main, calls=calls, settings=True)
    listing = _listed_elsewhere(main, old, listed_name)
    try:
        _main(monkeypatch, main, github, _TASK, ["42"], run=_with_worktree_list(github, _TASK, listing))
    finally:
        if state == "unreadable":
            (old / listed_name).chmod(0o755)
    expected = old if kept else new
    assert calls[-1][-2:] == [str(expected), SAMPLE_BASE]
    assert json.loads(capsys.readouterr().out)["worktree_path"] == str(expected / "SMP_42")


def test_the_unlock_hint_reaches_the_detail(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], tmp_path: Any, github: Any
) -> None:
    """QS-517 AC-5: the script refuses a locked deleted worktree; its stderr hint is the error's detail."""
    github.add(42, labels=_TASK)
    hint = (
        "fatal: cannot remove a locked working tree\n"
        "Error: could not remove the registration of worktree /x/SMP_42.\n"
        "If it is locked because its volume is not mounted, mount it and re-run the setup.\n"
        "Otherwise unlock it, and the re-run will drop it and rebuild the worktree:\n"
        "  git worktree unlock /x/SMP_42\n"
    )
    stdout = "Worktree /x/SMP_42 is listed by git but its directory is gone.\nRemoving its registration to recover...\n"
    _worktree_setup(monkeypatch, tmp_path, stdout=stdout, stderr=hint, returncode=1)
    with pytest.raises(SystemExit) as exc:
        _main(monkeypatch, tmp_path, github, _TASK, ["42"])
    assert exc.value.code == 1
    out = json.loads(capsys.readouterr().out)
    assert out["error"] == "Worktree setup failed"
    assert "  git worktree unlock /x/SMP_42" in out["detail"]


# ---------------------------------------------------------------------------
# QS-521 — the project's prefix
# ---------------------------------------------------------------------------


@pytest.mark.real_task_names
def test_another_prefix_names_every_part_of_the_setup(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], git_main: Path, github: Any, _records: Path
) -> None:
    """AC-5: with ``ZZ`` settings and the real read, the branch, the worktree, the session and its record say ZZ."""
    import render_agents
    import setup_task
    import task_names
    from launchers import sessions

    import utils
    from SPHarness.tests.test_task_names import leaked_prefixes

    write_settings(git_main, {"project_prefix": "ZZ"})
    monkeypatch.setattr(sessions, "record_path", lambda _w, issue: _records / task_names.names().sessions_record(issue))
    launched: list[list[str]] = []

    def claude(cmd: list[str], **_k: Any) -> subprocess.CompletedProcess[str]:
        if cmd[1] == "--bg":
            launched.append(list(cmd))
            return subprocess.CompletedProcess(cmd, 0, "backgrounded · abcd1234 · ZZ_42 sph-plan a b\n", "")
        return subprocess.CompletedProcess(cmd, 0, "[]", "")

    github.add(42, labels=_TASK)
    calls: list[list[str]] = []
    _worktree_setup(monkeypatch, git_main, claude=claude, calls=calls, settings=True)
    worktrees = git_main.parent / "repo-worktrees"
    (worktrees / "ZZ_42").mkdir(parents=True)
    monkeypatch.setattr(utils, "run", _fake_world(github, _TASK))
    monkeypatch.setattr(setup_task, "get_main_worktree", lambda: git_main)
    monkeypatch.setattr(render_agents, "render_all", lambda *a, **k: [])
    monkeypatch.setattr(setup_task.claude_launcher, "_warn_if_cli_below_floor", lambda: None)
    monkeypatch.setattr("sys.argv", ["setup_task.py", "42", "--short-name", "a b"])
    setup_task.main()
    raw = capsys.readouterr().out
    out = json.loads(raw)
    assert calls == [
        ["bash", str(git_main / "SPHarness" / "scripts" / "worktree-setup.sh"), "ZZ_42", str(worktrees), SAMPLE_BASE]
    ]
    assert out["branch"] == "ZZ_42"
    assert out["worktree_path"].endswith("ZZ_42")
    assert any("ZZ_42 sph-plan a b" in arg for arg in launched[0])
    assert json.loads((_records / "ZZ_42.json").read_text())["sessions"][0]["title"] == "ZZ_42 sph-plan a b"
    assert leaked_prefixes(raw, exempt=True) == []


_BAD_PREFIX = [
    pytest.param("settings.json", "not json", id="tracked-not-json"),
    pytest.param("settings.json", {"project_prefix": "7x"}, id="tracked-bad-value"),
    pytest.param("settings.json", {"base_branch": "trunk"}, id="tracked-no-key"),
    pytest.param("settings.local.json", {"project_prefix": "ZZ"}, id="local-key"),
]


@pytest.mark.real_task_names
@pytest.mark.parametrize(("name", "content"), _BAD_PREFIX)
@pytest.mark.parametrize(
    "argv",
    [
        ["42"],
        ["42", "--no-worktree"],
        ["--new", "--title", "T", "--body-file", "b.md", "--labels", "kind:feature,target:factory"],
        ["--new", "--title", "T", "--body-file", "b.md", "--labels", "kind:feature,target:factory", "--no-worktree"],
        ["--auto"],
    ],
    ids=["issue", "issue-branch-only", "new", "new-branch-only", "auto"],
)
def test_a_prefix_the_settings_cannot_give_stops_every_setup(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    tmp_path: Path,
    github: Any,
    argv: list[str],
    name: str,
    content: Any,
) -> None:
    """AC-6: exit 2, the stop naming the file, no issue filed and no git command — a branch-only setup included."""
    import setup_task

    import utils

    main = tmp_path / "repo"
    main.mkdir()
    path = write_settings(main, content, name)
    github.add(42, labels=_TASK)
    fake_run, git_seen = _composite_run(github, _TASK, git_ok=False)
    monkeypatch.setattr(utils, "run", fake_run)
    monkeypatch.setattr(setup_task, "get_main_worktree", lambda: main)
    monkeypatch.setattr(
        setup_task.subprocess, "run", lambda cmd, **_k: (_ for _ in ()).throw(AssertionError(f"ran {cmd}"))
    )
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr("sys.argv", ["setup_task.py", *argv])
    with pytest.raises(SystemExit) as exc:
        setup_task.main()
    assert exc.value.code == 2
    out, err = capsys.readouterr()
    data = json.loads(out)
    assert data["error"] == "bad project settings"
    assert data["detail"].startswith(str(path))
    assert err.startswith("error: bad project settings: ")
    assert git_seen == []
    assert github.select("create") == []


@pytest.mark.real_paths
@pytest.mark.parametrize("content", [None, {"base_branch": "trunk"}, {"paths": {"product": ["/src"]}}], ids=str)
@pytest.mark.parametrize(
    "argv",
    [
        ["42"],
        ["42", "--no-worktree"],
        ["--new", "--title", "T", "--body-file", "b.md", "--labels", "kind:feature,target:factory"],
        ["--new", "--title", "T", "--body-file", "b.md", "--labels", "kind:feature,target:factory", "--no-worktree"],
        ["--auto"],
    ],
    ids=["issue", "issue-branch-only", "new", "new-branch-only", "auto"],
)
def test_paths_that_cannot_be_used_stop_every_setup(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    tmp_path: Path,
    github: Any,
    argv: list[str],
    content: Any,
) -> None:
    """QS-620 AC-2: every setup renders the agents, a branch-only one the main checkout's: exit 2 naming the main
    checkout's file, no issue filed and no git command."""
    import setup_task

    import utils

    main = tmp_path / "repo"
    main.mkdir()
    if content is not None:
        write_settings(main, content)
    github.add(42, labels=_TASK)
    fake_run, git_seen = _composite_run(github, _TASK, git_ok=False)
    monkeypatch.setattr(utils, "run", fake_run)
    monkeypatch.setattr(setup_task, "get_main_worktree", lambda: main)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr("sys.argv", ["setup_task.py", *argv])
    with pytest.raises(SystemExit) as exc:
        setup_task.main()
    assert exc.value.code == 2
    data = json.loads(capsys.readouterr().out)
    assert data["error"] == "bad project settings"
    assert data["detail"].startswith(f"{main / '.sph' / 'settings.json'}: paths")
    assert git_seen == []
    assert github.select("create") == []


# ---------------------------------------------------------------------------
# QS-540 — the task's base
# ---------------------------------------------------------------------------


def _recording_world(gh: Any, labels: list[str], seen: list[list[str]]):
    world = _fake_world(gh, labels)

    def fake_run(cmd: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        seen.append(list(cmd))
        return world(cmd, **kwargs)

    return fake_run


def _base_main(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Any, github: Any, labels: list[str], argv: list[str]
) -> tuple[dict, list[list[str]], dict]:
    """``_main`` with ``labels`` on issue 42; returns the payload kwargs, the commands run and the render kwargs."""
    import render_agents

    github.add(42, labels=labels)
    seen: list[list[str]] = []
    rendered: dict = {}
    real = render_agents.build_render_context

    def build(*args: Any, **kwargs: Any) -> dict:
        rendered.update(kwargs)
        return real(*args, **kwargs)

    monkeypatch.setattr(render_agents, "build_render_context", build)
    payload = _main(monkeypatch, tmp_path, github, labels, argv, run=_recording_world(github, labels, seen))
    return payload, seen, rendered


def _refused(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    tmp_path: Any,
    github: Any,
    labels: list[str],
    argv: list[str],
    world: BaseWorld,
    code: int = 2,
) -> dict:
    """The setup stops with ``code``: no issue filed or labelled, no git fetch, no branch."""
    seen: list[list[str]] = []
    github.add(42, labels=labels)
    with pytest.raises(SystemExit) as exc:
        _main(monkeypatch, tmp_path, github, labels, argv, run=_recording_world(github, labels, seen))
    assert exc.value.code == code
    assert not any(cmd[:2] == ["git", "fetch"] or cmd[:2] == ["git", "branch"] for cmd in seen)
    assert github.select("create") == []
    assert world.label_calls() == []
    return json.loads(capsys.readouterr().out)


def test_the_default_base_labels_the_issue_and_cuts_from_origin_main(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    tmp_path: Any,
    github: Any,
    base_world: BaseWorld,
) -> None:
    """AC-1: the base checked on origin, the label made and put on the issue, the branch cut from the base on origin."""
    _payload, seen, rendered = _base_main(monkeypatch, tmp_path, github, _TASK, ["42", "--no-worktree"])
    assert ("remote_heads", ("SMP_42", SAMPLE_BASE)) in base_world.calls
    assert base_world.label_calls() == [("set", 42, SAMPLE_BASE, _TASK)]
    assert ["git", "branch", "SMP_42", f"origin/{SAMPLE_BASE}"] in seen
    assert rendered["labels"] == [*_TASK, f"base:{SAMPLE_BASE}"]
    assert rendered["setting"] == SAMPLE_BASE
    out = json.loads(capsys.readouterr().out)
    assert out["base"] == SAMPLE_BASE
    assert "Base:" not in out["message"]


def test_the_checks_come_before_the_fetch(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Any, github: Any, base_world: BaseWorld
) -> None:
    """D6: the branch, the base on origin (one round trip, review F-009) and the label, before ``git fetch``."""
    order: list[str] = []

    def recorded(name: str) -> Any:
        method = getattr(base_world, name)

        def call(*args: Any) -> Any:
            order.append(name)
            return method(*args)

        return call

    for name in ("local_branch", "remote_heads", "set_label"):
        monkeypatch.setattr("task_base." + name, recorded(name))
    github.add(42, labels=_TASK)

    def run(cmd: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        if cmd[:2] == ["git", "fetch"]:
            order.append("fetch")
        return _fake_world(github, _TASK)(cmd, **kwargs)

    _main(monkeypatch, tmp_path, github, _TASK, ["42", "--no-worktree"], run=run)
    assert order == ["local_branch", "remote_heads", "set_label", "fetch"]


def test_a_labelled_issue_is_not_edited(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Any, github: Any, base_world: BaseWorld
) -> None:
    labels = [*_TASK, f"base:{SAMPLE_BASE}"]
    _base_main(monkeypatch, tmp_path, github, labels, ["42", "--no-worktree"])
    assert base_world.label_calls() == []


def test_the_base_option(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    tmp_path: Any,
    github: Any,
    base_world: BaseWorld,
) -> None:
    """AC-3: ``--base integration`` replaces the setting's base label, cuts from ``origin/integration``, and says so."""
    labels = [*_TASK, f"base:{SAMPLE_BASE}"]
    _payload, seen, rendered = _base_main(
        monkeypatch, tmp_path, github, labels, ["42", "--no-worktree", "--base", "integration"]
    )
    assert base_world.label_calls() == [("set", 42, "integration", labels)]
    assert ["git", "branch", "SMP_42", "origin/integration"] in seen
    assert rendered["labels"] == [*_TASK, "base:integration"]
    out = json.loads(capsys.readouterr().out)
    assert out["base"] == "integration"
    lines = out["message"].splitlines()
    branch_line = next(i for i, line in enumerate(lines) if line.startswith("  Branch:"))
    assert lines[branch_line + 1] == "  Base:      integration"


def test_the_base_option_replaces_two_labels_without_a_branch(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Any, github: Any, base_world: BaseWorld
) -> None:
    labels = [*_TASK, "base:x", "base:y"]
    _base_main(monkeypatch, tmp_path, github, labels, ["42", "--no-worktree", "--base", "integration"])
    assert ("set", 42, "integration", labels) in base_world.calls


def test_a_label_without_a_branch_gives_the_base(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    tmp_path: Any,
    github: Any,
    base_world: BaseWorld,
) -> None:
    labels = [*_TASK, "base:integration"]
    _payload, seen, _rendered = _base_main(monkeypatch, tmp_path, github, labels, ["42", "--no-worktree"])
    assert ["git", "branch", "SMP_42", "origin/integration"] in seen
    assert json.loads(capsys.readouterr().out)["base"] == "integration"


def test_the_worktree_script_gets_the_base(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Any, github: Any, base_world: BaseWorld
) -> None:
    calls: list[list[str]] = []
    _worktree_setup(monkeypatch, tmp_path, calls=calls)
    _base_main(monkeypatch, tmp_path, github, _TASK, ["42", "--base", "integration"])
    assert calls == [
        ["bash", str(tmp_path / "SPHarness" / "scripts" / "worktree-setup.sh"), "SMP_42", str(tmp_path), "integration"]
    ]


def test_the_setting_is_the_default_base(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    tmp_path: Any,
    github: Any,
    base_world: BaseWorld,
) -> None:
    """AC-2: with the setting ``beta-test``, no ``Base:`` line (it is the setting's)."""
    import task_base

    monkeypatch.setattr(task_base, "setting", lambda main, names: "beta-test")
    _payload, seen, _r = _base_main(monkeypatch, tmp_path, github, _TASK, ["42", "--no-worktree"])
    assert base_world.label_calls() == [("set", 42, "beta-test", _TASK)]
    assert ["git", "branch", "SMP_42", "origin/beta-test"] in seen
    out = json.loads(capsys.readouterr().out)
    assert out["base"] == "beta-test"
    assert "Base:" not in out["message"]


def test_new_labels_the_issue_at_creation(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    tmp_path: Any,
    github: Any,
    base_world: BaseWorld,
) -> None:
    """AC-1, AC-3: the label is made before ``gh issue create``, and joins the labels of the new issue."""
    body = tmp_path / "body.md"
    body.write_text("text", encoding="utf-8")
    base_world.on_ensure = lambda: assert_no_create(github)
    seen = _main(
        monkeypatch,
        tmp_path,
        github,
        [*_TASK, "base:integration"],
        [
            "--new",
            "--title",
            "T",
            "--body-file",
            str(body),
            "--labels",
            ",".join(_TASK),
            "--no-worktree",
            "--base",
            "integration",
        ],
    )
    assert github.issue(seen["issue"]).labels == [*_TASK, "base:integration"]
    assert ("remote_heads", ("integration",)) in base_world.calls
    assert base_world.calls[:2] == [("remote_heads", ("integration",)), ("ensure", "integration")]
    assert [call for call in base_world.calls if call[0] == "local_branch"] == []
    assert json.loads(capsys.readouterr().out)["base"] == "integration"


def assert_no_create(github: Any) -> None:
    assert github.select("create") == []


@pytest.mark.parametrize("base", ["beta-x", "a..b", "HEAD", "-x", "@{-1}", "a,b", "a" * 46, "SMP_12", ""])
@pytest.mark.parametrize("new", [False, True])
def test_a_bad_base_option_is_refused(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    tmp_path: Any,
    github: Any,
    base_world: BaseWorld,
    base: str,
    new: bool,
) -> None:
    """AC-5: exit 2 ``bad base branch``, with nothing filed, labelled, fetched or cut."""
    body = tmp_path / "body.md"
    body.write_text("text", encoding="utf-8")
    argv = (["--new", "--title", "T", "--body-file", str(body), "--labels", ",".join(_TASK)] if new else ["42"]) + [
        "--no-worktree",
        f"--base={base}",
    ]
    out = _refused(monkeypatch, capsys, tmp_path, github, _TASK, argv, base_world)
    assert out["error"] == "bad base branch"


def test_release_2_is_a_base(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], tmp_path: Any, github: Any
) -> None:
    _base_main(monkeypatch, tmp_path, github, _TASK, ["42", "--no-worktree", "--base", "release_2"])
    assert json.loads(capsys.readouterr().out)["base"] == "release_2"


@pytest.mark.parametrize(("labels", "named"), [(_TASK, SAMPLE_BASE), ([*_TASK, "base:beta-test"], "beta-test")])
def test_an_existing_branch_keeps_its_base(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    tmp_path: Any,
    github: Any,
    base_world: BaseWorld,
    labels: list[str],
    named: str,
) -> None:
    """AC-5: a ``--base`` that differs from the base of an existing branch (its label, else the setting)."""
    base_world.branches.add("SMP_42")
    out = _refused(
        monkeypatch, capsys, tmp_path, github, labels, ["42", "--no-worktree", "--base", "integration"], base_world
    )
    assert out["error"] == "bad base branch"
    assert named in out["detail"]


def test_an_existing_branch_with_its_base_goes_on(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Any, github: Any, base_world: BaseWorld
) -> None:
    base_world.branches.add("SMP_42")
    labels = [*_TASK, "base:integration"]
    _base_main(monkeypatch, tmp_path, github, labels, ["42", "--no-worktree", "--base", "integration"])
    assert base_world.label_calls() == []


def test_an_existing_branch_with_no_label_gets_the_setting(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Any, github: Any, base_world: BaseWorld
) -> None:
    base_world.branches.add("SMP_42")
    _base_main(monkeypatch, tmp_path, github, _TASK, ["42", "--no-worktree"])
    assert base_world.label_calls() == [("set", 42, SAMPLE_BASE, _TASK)]


@pytest.mark.parametrize("branch", [True, False])
@pytest.mark.parametrize("labels", [[*_TASK, "base:x", "base:y"], [*_TASK, "base:a..b"]])
def test_bad_labels_are_refused(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    tmp_path: Any,
    github: Any,
    base_world: BaseWorld,
    labels: list[str],
    branch: bool,
) -> None:
    """AC-5: two ``base:`` labels or an invalid one, with a branch, or without a branch and without ``--base``."""
    if branch:
        base_world.branches.add("SMP_42")
    out = _refused(monkeypatch, capsys, tmp_path, github, labels, ["42", "--no-worktree"], base_world)
    assert out["error"] == "bad base branch"
    assert "base:" in out["detail"]


def test_a_base_label_missing_on_origin_names_the_remedy(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    tmp_path: Any,
    github: Any,
    base_world: BaseWorld,
) -> None:
    base_world.branches.add("SMP_42")
    labels = [*_TASK, "base:gone"]
    out = _refused(monkeypatch, capsys, tmp_path, github, labels, ["42", "--no-worktree"], base_world)
    assert out["error"] == "bad base branch"
    assert "gone does not exist on origin" in out["detail"]
    assert "base:" in out["detail"] and "label" in out["detail"]


@pytest.mark.parametrize("which", ["origin", "branch"])
def test_origin_that_cannot_be_read_stops(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    tmp_path: Any,
    github: Any,
    base_world: BaseWorld,
    which: str,
) -> None:
    setattr(base_world, f"{which}_error", "fatal: could not read from remote")
    out = _refused(monkeypatch, capsys, tmp_path, github, _TASK, ["42", "--no-worktree"], base_world, code=1)
    assert out["error"] == "could not read origin"
    assert "could not read from remote" in out["detail"]


def test_new_with_a_base_origin_cannot_read(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    tmp_path: Any,
    github: Any,
    base_world: BaseWorld,
) -> None:
    body = tmp_path / "body.md"
    body.write_text("text", encoding="utf-8")
    base_world.origin_error = "fatal: no network"
    argv = ["--new", "--title", "T", "--body-file", str(body), "--labels", ",".join(_TASK), "--no-worktree"]
    out = _refused(monkeypatch, capsys, tmp_path, github, _TASK, argv, base_world, code=1)
    assert out["error"] == "could not read origin"


@pytest.mark.parametrize("new", [False, True])
def test_a_label_that_cannot_be_made_stops(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    tmp_path: Any,
    github: Any,
    base_world: BaseWorld,
    new: bool,
) -> None:
    body = tmp_path / "body.md"
    body.write_text("text", encoding="utf-8")
    base_world.label_error = "gh label create failed: HTTP 403"
    argv = (["--new", "--title", "T", "--body-file", str(body), "--labels", ",".join(_TASK)] if new else ["42"]) + [
        "--no-worktree"
    ]
    seen: list[list[str]] = []
    github.add(42, labels=_TASK)
    with pytest.raises(SystemExit) as exc:
        _main(monkeypatch, tmp_path, github, _TASK, argv, run=_recording_world(github, _TASK, seen))
    assert exc.value.code == 1
    out = json.loads(capsys.readouterr().out)
    assert out["error"] == "Failed to label the task's base"
    assert "HTTP 403" in out["detail"]
    assert github.select("create") == []
    assert not any(cmd[:2] == ["git", "fetch"] for cmd in seen)


def test_new_checks_the_lane_and_the_body_before_the_base(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    tmp_path: Any,
    github: Any,
    base_world: BaseWorld,
) -> None:
    argv = [
        "--new",
        "--title",
        "T",
        "--body-file",
        str(tmp_path / "missing.md"),
        "--labels",
        ",".join(_TASK),
        "--no-worktree",
        "--base",
        "nowhere",
    ]
    with pytest.raises(SystemExit) as exc:
        _main(monkeypatch, tmp_path, github, _TASK, argv)
    assert exc.value.code == 2
    assert json.loads(capsys.readouterr().out)["error"] == "the body file could not be read"
    assert base_world.calls == []


def test_new_keeps_one_base_label(monkeypatch: pytest.MonkeyPatch, tmp_path: Any, github: Any) -> None:
    body = tmp_path / "body.md"
    body.write_text("text", encoding="utf-8")
    seen = _main(
        monkeypatch,
        tmp_path,
        github,
        _TASK,
        [
            "--new",
            "--title",
            "T",
            "--body-file",
            str(body),
            "--labels",
            ",".join([*_TASK, "base:other"]),
            "--no-worktree",
        ],
    )
    assert github.issue(seen["issue"]).labels == [*_TASK, f"base:{SAMPLE_BASE}"]


_BAD_BASE = [
    pytest.param("settings.json", {"base_branch": None}, id="tracked-null"),
    pytest.param("settings.json", {"base_branch": "HEAD"}, id="tracked-head"),
    pytest.param("settings.local.json", {"base_branch": SAMPLE_BASE}, id="local-key"),
]


@pytest.mark.real_task_base
@pytest.mark.parametrize(("name", "content"), _BAD_BASE)
@pytest.mark.parametrize(
    "argv",
    [
        ["42"],
        ["42", "--no-worktree"],
        ["--new", "--title", "T", "--body-file", "b.md", "--labels", "kind:feature,target:factory"],
        ["--new", "--title", "T", "--body-file", "b.md", "--labels", "kind:feature,target:factory", "--no-worktree"],
    ],
    ids=["issue", "issue-branch-only", "new", "new-branch-only"],
)
def test_a_bad_base_setting_stops_every_setup(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    tmp_path: Path,
    github: Any,
    base_world: BaseWorld,
    argv: list[str],
    name: str,
    content: Any,
) -> None:
    """AC-6: exit 2 naming the file, before anything is created, with and without ``--no-worktree``."""
    import setup_task

    import utils

    main = tmp_path / "repo"
    main.mkdir()
    path = write_settings(main, content, name)
    github.add(42, labels=_TASK)
    fake_run, git_seen = _composite_run(github, _TASK, git_ok=False)
    monkeypatch.setattr(utils, "run", fake_run)
    monkeypatch.setattr(setup_task, "get_main_worktree", lambda: main)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr("sys.argv", ["setup_task.py", *argv])
    with pytest.raises(SystemExit) as exc:
        setup_task.main()
    assert exc.value.code == 2
    data = json.loads(capsys.readouterr().out)
    assert data["error"] == "bad project settings"
    assert data["detail"].startswith(str(path))
    assert git_seen == []
    assert github.select("create") == []
    assert base_world.calls == []


def test_a_branch_on_origin_only_keeps_its_base(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    tmp_path: Any,
    github: Any,
    base_world: BaseWorld,
) -> None:
    """AC-5 (review F-026): the task branch exists on origin only — it keeps its base all the same."""
    base_world.origin.add("SMP_42")
    out = _refused(
        monkeypatch, capsys, tmp_path, github, _TASK, ["42", "--no-worktree", "--base", "integration"], base_world
    )
    assert out["error"] == "bad base branch"
    assert SAMPLE_BASE in out["detail"]
    assert ("local_branch", "SMP_42") in base_world.calls


@pytest.mark.parametrize("given", ["Base:integration", "BASE:x", "base:y"])
def test_new_drops_a_base_label_of_any_case(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Any, github: Any, given: str
) -> None:
    """Review F-016: one base label at creation, whatever the case of the one given in --labels."""
    body = tmp_path / "body.md"
    body.write_text("text", encoding="utf-8")
    seen = _main(
        monkeypatch,
        tmp_path,
        github,
        _TASK,
        ["--new", "--title", "T", "--body-file", str(body), "--labels", ",".join([*_TASK, given]), "--no-worktree"],
    )
    assert github.issue(seen["issue"]).labels == [*_TASK, f"base:{SAMPLE_BASE}"]


# ---------------------------------------------------------------------------
# QS-616 AC-5 — the project's worktree brick, which worktree-setup.sh runs
# ---------------------------------------------------------------------------


def test_the_script_runs_without_the_harness_environment(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], tmp_path: Path, github: Any
) -> None:
    """The brick inherits the script's environment; the script gets no argument about the brick."""
    import setup_task

    github.add(42, labels=_TASK)
    venv = write_harness_python(tmp_path).parent.parent
    monkeypatch.setenv("PATH", os.pathsep.join([str(venv / "bin"), os.environ["PATH"]]))
    monkeypatch.setenv("VIRTUAL_ENV", str(venv))
    _worktree_setup(monkeypatch, tmp_path)
    fake = setup_task.subprocess.run
    seen: list[tuple[list[str], dict[str, str]]] = []

    def run(cmd: list[str], **kwargs: Any) -> Any:
        if cmd[:1] == ["bash"]:
            seen.append((cmd, kwargs["env"]))
        return fake(cmd, **kwargs)

    monkeypatch.setattr(setup_task.subprocess, "run", run)
    _main(monkeypatch, tmp_path, github, _TASK, ["42"])
    [(cmd, env)] = seen
    script = tmp_path / "SPHarness" / "scripts" / "worktree-setup.sh"
    assert cmd == ["bash", str(script), "SMP_42", str(tmp_path), SAMPLE_BASE]
    assert "VIRTUAL_ENV" not in env
    assert str(venv / "bin") not in env["PATH"].split(os.pathsep)


def test_a_failed_step_is_in_the_detail(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], tmp_path: Path, github: Any
) -> None:
    """D14: the script writes git's lines and the step-failure line on stderr; the detail holds both."""
    github.add(42, labels=_TASK)
    failure = "Error: the project's worktree step failed (exit 3): /m/scripts/project/worktree.sh"
    _worktree_setup(
        monkeypatch,
        tmp_path,
        stdout="Creating worktree...\nRunning the project's worktree step: /m/scripts/project/worktree.sh\n",
        stderr=f"Preparing worktree (new branch 'SMP_42')\nthe step says why\n{failure}\n",
        returncode=1,
    )
    with pytest.raises(SystemExit) as exc:
        _main(monkeypatch, tmp_path, github, _TASK, ["42"])
    assert exc.value.code == 1
    out = json.loads(capsys.readouterr().out)
    assert out["error"] == "Worktree setup failed"
    assert failure in out["detail"]
    assert "the step says why" in out["detail"]

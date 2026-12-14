"""Tests for ``scripts/qs/next_step.py`` invoked as a subprocess.

``next_step.py`` is stdlib-only and must work from any CWD (AC-9). The
phase-name → agent-name resolution is a static dict — no filesystem
scan, no ``Path.cwd()`` — so running from ``/tmp`` resolves the same as
running from a worktree.

The runs start outside any repository; their ``--work-dir`` is a worktree of
the sample project on a branch that is not a task branch (no issue lookup), so
the names the script builds are the sample's (QS-557 D6).
"""

from __future__ import annotations

import json
import shlex
import subprocess
import sys
from pathlib import Path

import pytest

from tests.qs._paths import HARNESS_SCRIPTS
from tests.qs._sample import SAMPLE_NAMES, make_sample

NEXT_STEP_PY = HARNESS_SCRIPTS / "next_step.py"


def _work_dir(tmp_path: Path) -> str:
    """An existing work dir, outside any repository: a directory that does not exist stops the script (QS-521 D14).

    For the runs that stop before the script reads a project."""
    work = tmp_path / "work"
    work.mkdir(exist_ok=True)
    return str(work)


@pytest.fixture
def work_dir(tmp_path_factory: pytest.TempPathFactory, monkeypatch: pytest.MonkeyPatch) -> str:
    """A worktree of the sample on a branch that is not a task branch, outside the run's working directory."""
    sample = make_sample(tmp_path_factory.mktemp("sample"), monkeypatch)
    worktree = sample.root / "wt"
    sample.git("worktree", "add", "-q", "-b", "feature", str(worktree))
    return str(worktree)


def _title_in(message: str, phase: str, issue: int, short_name: str) -> bool:
    """The manual command of ``message`` names the session of the sample's prefix (``-n <title>``)."""
    from launchers import claude as claude_launcher  # type: ignore[import-not-found]

    session = SAMPLE_NAMES.session_name(issue, claude_launcher.phase_word(phase), short_name)
    return f"-n {shlex.quote(session)}" in message


def _run(args: list[str], *, cwd: str) -> subprocess.CompletedProcess[str]:
    """Run ``next_step.py`` with the given args, in ``cwd`` (a temporary directory: never the repository)."""
    return subprocess.run(
        [sys.executable, str(NEXT_STEP_PY), *args],
        capture_output=True,
        text=True,
        cwd=cwd,
    )


def test_valid_phase_emits_payload_and_exits_zero(tmp_path: Path, work_dir: str) -> None:
    """Valid phase → JSON payload on stdout, exit 0. CWD-independent."""
    result = _run(
        [
            "--next-cmd",
            "create-plan",
            "--work-dir",
            work_dir,
            "--issue",
            "42",
            "--title",
            "Fix bug",
        ],
        cwd=str(tmp_path),  # outside the repo — AC-9
    )
    assert result.returncode == 0, result.stderr
    payload = json.loads(result.stdout)
    assert payload["agent"] == "qs-create-plan"
    assert payload["launch_error"] is None
    assert payload["message"].startswith("Not started.")
    assert "Start the create-plan phase." in payload["message"]
    assert _title_in(payload["message"], "create-plan", 42, "fix bug")


def _fake_claude(tmp_path: Path, bg_exit: int) -> tuple[dict[str, str], Path]:
    """A ``claude`` first on ``PATH``, the real ``PATH`` after it (git stays reachable); it logs its argv."""
    import os

    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    log = tmp_path / "claude.log"
    script = bin_dir / "claude"
    script.write_text(
        "#!/bin/sh\n"
        f'echo "$@" >> "{log}"\n'
        'case "$1" in\n'
        '  --version) echo "9.9.999 (Claude Code)" ;;\n'
        f'  --bg) echo "error: Remote Control is not enabled" >&2; exit {bg_exit} ;;\n'
        '  agents) echo "[]" ;;\n'
        "esac\n"
    )
    script.chmod(0o755)
    return {**os.environ, "PATH": f"{bin_dir}{os.pathsep}{os.environ['PATH']}"}, log


def test_a_failed_launch_exits_zero(tmp_path: Path, work_dir: str) -> None:
    """QS-466 AC-5: ``--launch`` whose ``claude --bg`` fails is exit 0, a ``launch_error`` and the manual command."""
    env, log = _fake_claude(tmp_path, bg_exit=1)
    result = subprocess.run(
        [
            sys.executable,
            str(NEXT_STEP_PY),
            "--next-cmd",
            "implement-task",
            "--work-dir",
            work_dir,
            "--issue",
            "42",
            "--title",
            "Fix bug",
            "--launch",
        ],
        capture_output=True,
        text=True,
        cwd=str(tmp_path),
        env=env,
    )
    assert result.returncode == 0, result.stderr
    payload = json.loads(result.stdout)
    assert payload["launch_error"] == "error: Remote Control is not enabled"
    assert payload["message"].startswith("The session did not start: error: Remote Control is not enabled\n")
    assert f"cd {work_dir} && claude --bg --agent qs-implement-task" in payload["message"]
    assert _title_in(payload["message"], "implement-task", 42, "fix bug")
    assert any(line.startswith("--bg --agent qs-implement-task") for line in log.read_text().splitlines())


def test_without_launch_the_cli_starts_nothing(tmp_path: Path, work_dir: str) -> None:
    env, log = _fake_claude(tmp_path, bg_exit=0)
    result = subprocess.run(
        [
            sys.executable,
            str(NEXT_STEP_PY),
            "--next-cmd",
            "implement-task",
            "--work-dir",
            work_dir,
            "--issue",
            "42",
            "--title",
            "Fix bug",
        ],
        capture_output=True,
        text=True,
        cwd=str(tmp_path),
        env=env,
    )
    assert result.returncode == 0, result.stderr
    assert "--bg" not in (log.read_text() if log.exists() else "")
    assert _title_in(json.loads(result.stdout)["message"], "implement-task", 42, "fix bug")


def test_slash_form_accepted_for_back_compat(tmp_path: Path, work_dir: str) -> None:
    """Slash form continues to work — old callers pass ``/create-plan``."""
    result = _run(
        [
            "--next-cmd",
            "/create-plan",
            "--work-dir",
            work_dir,
            "--issue",
            "42",
            "--title",
            "Fix bug",
        ],
        cwd=str(tmp_path),
    )
    assert result.returncode == 0, result.stderr
    payload = json.loads(result.stdout)
    assert payload["agent"] == "qs-create-plan"
    assert _title_in(payload["message"], "create-plan", 42, "fix bug")


def test_unknown_phase_emits_error_json_and_exits_nonzero(tmp_path: Path, work_dir: str) -> None:
    """Unknown phase → JSON error on stdout, non-zero exit."""
    result = _run(
        [
            "--next-cmd",
            "bogus-phase",
            "--work-dir",
            work_dir,
            "--issue",
            "42",
            "--title",
            "Fix bug",
        ],
        cwd=str(tmp_path),
    )
    assert result.returncode != 0
    payload = json.loads(result.stdout)
    assert payload["error"] == "unknown phase"
    assert payload["value"] == "bogus-phase"
    assert "create-plan" in payload["known"]
    assert "release" in payload["known"]


@pytest.mark.parametrize(
    "phase",
    [
        "setup-task",
        "create-plan",
        "implement-task",
        "implement-setup-task",
        "diagnose-task",
        "finish-task",
        "release",
    ],
)
def test_every_known_phase_resolves(phase: str, tmp_path: Path, work_dir: str) -> None:
    """Every known phase resolves end-to-end via the CLI."""
    result = _run(
        [
            "--next-cmd",
            phase,
            "--work-dir",
            work_dir,
            "--issue",
            "42",
            "--title",
            "Title",
        ],
        cwd=str(tmp_path),
    )
    assert result.returncode == 0, result.stderr
    payload = json.loads(result.stdout)
    assert payload["agent"] == f"qs-{phase}"
    assert _title_in(payload["message"], phase, 42, "title")


@pytest.mark.parametrize("bad_work_dir", ["", "   ", "\t"])
def test_next_step_rejects_empty_work_dir(
    tmp_path: Path,
    bad_work_dir: str,
) -> None:
    """Empty / whitespace ``--work-dir`` exits 2 via parser.error."""
    result = _run(
        [
            "--next-cmd",
            "create-plan",
            "--work-dir",
            bad_work_dir,
            "--issue",
            "42",
            "--title",
            "T",
        ],
        cwd=str(tmp_path),
    )
    assert result.returncode == 2, result.stderr


@pytest.mark.parametrize("bad_next_cmd", ["", "   ", "\t"])
def test_empty_or_whitespace_next_cmd_rejected(bad_next_cmd: str, tmp_path: Path) -> None:
    """Empty / whitespace-only --next-cmd → JSON error + exit 1."""
    result = _run(
        [
            "--next-cmd",
            bad_next_cmd,
            "--work-dir",
            _work_dir(tmp_path),
            "--issue",
            "42",
            "--title",
            "Title",
        ],
        cwd=str(tmp_path),
    )
    assert result.returncode == 1
    payload = json.loads(result.stdout)
    assert payload["error"] == "empty next-cmd"
    assert payload["value"] == bad_next_cmd


# ---------------------------------------------------------------------------
# QS-357: the render hook warns and continues (never breaks a handoff)
# ---------------------------------------------------------------------------


def test_render_import_error_warns_and_still_emits_payload(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    """A missing ``jinja2`` (ImportError) → stderr warning + normal payload."""
    import next_step

    monkeypatch.setitem(sys.modules, "render_agents", None)  # import → ImportError
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "next_step.py",
            "--next-cmd",
            "create-plan",
            "--work-dir",
            str(tmp_path),
            "--issue",
            "42",
            "--title",
            "T",
        ],
    )
    with pytest.raises(SystemExit) as exc:
        next_step.main()
    assert exc.value.code == 0
    cap = capsys.readouterr()
    assert "agent render failed" in cap.err
    assert json.loads(cap.out)["agent"] == "qs-create-plan"


def test_render_render_error_warns_and_still_emits_payload(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    """A ``RenderError`` → stderr warning + normal payload."""
    import next_step
    import render_agents

    def _boom(*_a: object, **_k: object) -> None:
        raise render_agents.RenderError("boom")

    monkeypatch.setattr(render_agents, "render_all", _boom)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "next_step.py",
            "--next-cmd",
            "create-plan",
            "--work-dir",
            str(tmp_path),
            "--issue",
            "42",
            "--title",
            "T",
        ],
    )
    with pytest.raises(SystemExit) as exc:
        next_step.main()
    assert exc.value.code == 0
    cap = capsys.readouterr()
    assert "agent render failed" in cap.err
    assert json.loads(cap.out)["agent"] == "qs-create-plan"


def _handoff_argv(work_dir: str) -> list[str]:
    return [
        "next_step.py",
        "--next-cmd",
        "create-plan",
        "--work-dir",
        work_dir,
        "--issue",
        "42",
        "--title",
        "T",
    ]


def test_render_warns_on_unbound_facts(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    """QS-357 review-fix #01 S1: warn when the handoff render is task-agnostic
    (branch does not resolve to a <prefix>_<N> issue) despite a known --issue."""
    import next_step
    import render_agents

    ctx = {"facts_state": "unbound"}
    monkeypatch.setattr(render_agents, "build_render_context", lambda *a, **k: ctx)
    monkeypatch.setattr(render_agents, "render_all", lambda *a, **k: [])
    monkeypatch.setattr(sys, "argv", _handoff_argv(str(tmp_path)))

    with pytest.raises(SystemExit) as exc:
        next_step.main()
    assert exc.value.code == 0
    cap = capsys.readouterr()
    assert "task-agnostic" in cap.err
    assert json.loads(cap.out)["agent"] == "qs-create-plan"


def test_handoff_survives_load_time_template_error(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    """QS-357 review-fix #02 S3 (real path, folds N8): a load-time template
    error at handoff is funneled through RenderError → stderr warning +
    payload still emitted with exit 0 (handoff-survives-render-failure)."""
    import next_step
    import render_agents

    tdir = tmp_path / "tpl"
    tdir.mkdir()
    (tdir / "_base.md.j2").write_text("[% block body %][% endblock %]\n")
    (tdir / "qs-bad.md.j2").write_text('[% extends "_base.md.j2" %][% block body %][[ 1 + [% endblock %]')
    monkeypatch.setattr(render_agents, "_default_templates_dir", lambda wd: tdir)
    monkeypatch.setattr(sys, "argv", _handoff_argv(str(tmp_path)))

    with pytest.raises(SystemExit) as exc:
        next_step.main()
    assert exc.value.code == 0
    cap = capsys.readouterr()
    assert "agent render failed" in cap.err
    assert json.loads(cap.out)["agent"] == "qs-create-plan"


def test_handoff_survives_non_utf8_template(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    """QS-357 review-fix #03 M1 (handoff side): a non-UTF-8 template at
    handoff funnels through RenderError → stderr warning + payload, exit 0."""
    import next_step
    import render_agents

    tdir = tmp_path / "tpl"
    tdir.mkdir()
    (tdir / "_base.md.j2").write_text("[% block body %][% endblock %]\n")
    (tdir / "qs-bad.md.j2").write_bytes(b'[% extends "_base.md.j2" %][% block body %]\xff\xfe[% endblock %]')
    monkeypatch.setattr(render_agents, "_default_templates_dir", lambda wd: tdir)
    monkeypatch.setattr(sys, "argv", _handoff_argv(str(tmp_path)))

    with pytest.raises(SystemExit) as exc:
        next_step.main()
    assert exc.value.code == 0
    cap = capsys.readouterr()
    assert "agent render failed" in cap.err
    assert json.loads(cap.out)["agent"] == "qs-create-plan"


# --------------------------------------------------------------------------- #
# QS-358 — the handoff forwards the render context's lane to the launcher
# --------------------------------------------------------------------------- #


def _capturing_build_payload(seen: dict):
    def build_payload(*_args: object, **kwargs: object) -> dict:
        seen.update(kwargs)
        return {"launch_error": None, "message": "y"}

    return build_payload


def test_handoff_passes_render_context_lane(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    import next_step
    import render_agents

    ctx = {"facts_state": "bound", "lane": "bug-factory"}
    monkeypatch.setattr(render_agents, "build_render_context", lambda *a, **k: ctx)
    monkeypatch.setattr(render_agents, "render_all", lambda *a, **k: [])
    seen: dict = {}
    monkeypatch.setattr(next_step.claude_launcher, "build_payload", _capturing_build_payload(seen))
    monkeypatch.setattr(sys, "argv", _handoff_argv(str(tmp_path)))

    with pytest.raises(SystemExit) as exc:
        next_step.main()
    assert exc.value.code == 0
    assert seen["lane"] == "bug-factory"


def test_handoff_passes_no_lane_after_render_error(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    import next_step
    import render_agents

    def _boom(*_a: object, **_k: object) -> None:
        raise render_agents.RenderError("boom")

    monkeypatch.setattr(render_agents, "build_render_context", _boom)
    seen: dict = {}
    monkeypatch.setattr(next_step.claude_launcher, "build_payload", _capturing_build_payload(seen))
    monkeypatch.setattr(sys, "argv", _handoff_argv(str(tmp_path)))

    with pytest.raises(SystemExit) as exc:
        next_step.main()
    assert exc.value.code == 0
    assert "lane" in seen
    assert seen["lane"] is None


@pytest.mark.parametrize(("flag", "expected"), [([], False), (["--launch"], True)])
def test_launch_flag_is_passed_to_the_launcher(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, flag: list[str], expected: bool
) -> None:
    """QS-466 C5: ``--launch`` reaches ``build_payload``; without it nothing is started."""
    import next_step
    import render_agents

    monkeypatch.setattr(render_agents, "build_render_context", lambda *a, **k: {"facts_state": "bound", "lane": None})
    monkeypatch.setattr(render_agents, "render_all", lambda *a, **k: [])
    seen: dict = {}
    monkeypatch.setattr(next_step.claude_launcher, "build_payload", _capturing_build_payload(seen))
    monkeypatch.setattr(sys, "argv", [*_handoff_argv(str(tmp_path)), *flag])
    with pytest.raises(SystemExit) as exc:
        next_step.main()
    assert exc.value.code == 0
    assert seen["launch"] is expected

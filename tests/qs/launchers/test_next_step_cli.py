"""Tests for ``scripts/qs/next_step.py`` invoked as a subprocess.

``next_step.py`` is stdlib-only and must work from any CWD (AC-9). The
phase-name → agent-name resolution is a static dict — no filesystem
scan, no ``Path.cwd()`` — so running from ``/tmp`` resolves the same as
running from a worktree.
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

SCRIPTS_QS = Path(__file__).resolve().parents[3] / "scripts" / "qs"
NEXT_STEP_PY = SCRIPTS_QS / "next_step.py"


def _run(args: list[str], *, cwd: str | None = None) -> subprocess.CompletedProcess[str]:
    """Run ``next_step.py`` with the given args."""
    return subprocess.run(
        [sys.executable, str(NEXT_STEP_PY), *args],
        capture_output=True,
        text=True,
        cwd=cwd or str(SCRIPTS_QS),
    )


def test_valid_phase_emits_payload_and_exits_zero(tmp_path: Path) -> None:
    """Valid phase → JSON payload on stdout, exit 0. CWD-independent."""
    result = _run(
        [
            "--next-cmd", "create-plan",
            "--work-dir", "/tmp/work",
            "--issue", "42",
            "--title", "Fix bug",
        ],
        cwd=str(tmp_path),  # outside the repo — AC-9
    )
    assert result.returncode == 0, result.stderr
    payload = json.loads(result.stdout)
    assert payload["agent"] == "qs-create-plan"
    assert payload["same_context"] == "create-plan"
    assert payload["new_context"].startswith("sh ")


def test_claude_payload_carries_handoff_text(tmp_path: Path) -> None:
    """The handoff JSON carries ``handoff_text``."""
    result = _run(
        [
            "--next-cmd", "finish-task",
            "--work-dir", "/tmp/work",
            "--issue", "372",
            "--title", "Fix bug",
        ],
        cwd=str(tmp_path),
    )
    assert result.returncode == 0, result.stderr
    payload = json.loads(result.stdout)
    assert payload["new_context"] in payload["handoff_text"]


def test_slash_form_accepted_for_back_compat(tmp_path: Path) -> None:
    """Slash form continues to work — old callers pass ``/create-plan``."""
    result = _run(
        [
            "--next-cmd", "/create-plan",
            "--work-dir", "/tmp/work",
            "--issue", "42",
            "--title", "Fix bug",
        ],
        cwd=str(tmp_path),
    )
    assert result.returncode == 0, result.stderr
    payload = json.loads(result.stdout)
    assert payload["agent"] == "qs-create-plan"


def test_unknown_phase_emits_error_json_and_exits_nonzero(tmp_path: Path) -> None:
    """Unknown phase → JSON error on stdout, non-zero exit."""
    result = _run(
        [
            "--next-cmd", "bogus-phase",
            "--work-dir", "/tmp/work",
            "--issue", "42",
            "--title", "Fix bug",
        ],
        cwd=str(tmp_path),
    )
    assert result.returncode != 0
    payload = json.loads(result.stdout)
    assert payload["error"] == "unknown phase"
    assert payload["value"] == "bogus-phase"
    assert "create-plan" in payload["known"]
    assert "release" in payload["known"]


@pytest.mark.parametrize("phase", [
    "setup-task",
    "create-plan",
    "implement-task",
    "implement-setup-task",
    "diagnose-task",
    "finish-task",
    "release",
])
def test_every_known_phase_resolves(phase: str, tmp_path: Path) -> None:
    """Every known phase resolves end-to-end via the CLI."""
    result = _run(
        [
            "--next-cmd", phase,
            "--work-dir", "/tmp/work",
            "--issue", "42",
            "--title", "Title",
        ],
        cwd=str(tmp_path),
    )
    assert result.returncode == 0, result.stderr
    payload = json.loads(result.stdout)
    assert payload["agent"] == f"qs-{phase}"




@pytest.mark.parametrize("bad_work_dir", ["", "   ", "\t"])
def test_next_step_rejects_empty_work_dir(
    tmp_path: Path, bad_work_dir: str,
) -> None:
    """Empty / whitespace ``--work-dir`` exits 2 via parser.error."""
    result = _run(
        [
            "--next-cmd", "create-plan",
            "--work-dir", bad_work_dir,
            "--issue", "42",
            "--title", "T",
        ],
        cwd=str(tmp_path),
    )
    assert result.returncode == 2, result.stderr


@pytest.mark.parametrize("bad_next_cmd", ["", "   ", "\t"])
def test_empty_or_whitespace_next_cmd_rejected(bad_next_cmd: str, tmp_path: Path) -> None:
    """Empty / whitespace-only --next-cmd → JSON error + exit 1."""
    result = _run(
        [
            "--next-cmd", bad_next_cmd,
            "--work-dir", "/tmp/work",
            "--issue", "42",
            "--title", "Title",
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
        sys, "argv",
        [
            "next_step.py", "--next-cmd", "create-plan", "--work-dir", str(tmp_path),
            "--issue", "42", "--title", "T",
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
        sys, "argv",
        [
            "next_step.py", "--next-cmd", "create-plan", "--work-dir", str(tmp_path),
            "--issue", "42", "--title", "T",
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
        "next_step.py", "--next-cmd", "create-plan", "--work-dir", work_dir,
        "--issue", "42", "--title", "T",
    ]


def test_render_warns_on_unbound_facts(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    """QS-357 review-fix #01 S1: warn when the handoff render is task-agnostic
    (branch does not resolve to a QS_<N> issue) despite a known --issue."""
    import next_step
    import render_agents

    ctx = {"facts_state": "unbound", "lane_protocol_state": "no_lane"}
    monkeypatch.setattr(render_agents, "build_render_context", lambda *a, **k: ctx)
    monkeypatch.setattr(render_agents, "render_all", lambda *a, **k: [])
    monkeypatch.setattr(sys, "argv", _handoff_argv(str(tmp_path)))

    with pytest.raises(SystemExit) as exc:
        next_step.main()
    assert exc.value.code == 0
    cap = capsys.readouterr()
    assert "task-agnostic" in cap.err
    assert json.loads(cap.out)["agent"] == "qs-create-plan"


def test_render_degradation_warnings_are_independent(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    """QS-357 review-fix #01 N1: each render-degradation reason surfaces
    independently — an ``elif`` chain would suppress the second."""
    import next_step
    import render_agents

    ctx = {"facts_state": "lookup_failed", "lane_protocol_state": "file_missing"}
    monkeypatch.setattr(render_agents, "build_render_context", lambda *a, **k: ctx)
    monkeypatch.setattr(render_agents, "render_all", lambda *a, **k: [])
    monkeypatch.setattr(sys, "argv", _handoff_argv(str(tmp_path)))

    with pytest.raises(SystemExit) as exc:
        next_step.main()
    assert exc.value.code == 0
    err = capsys.readouterr().err
    assert "lookup_failed task facts" in err
    assert "lane protocol" in err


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
    (tdir / "qs-bad.md.j2").write_text(
        '[% extends "_base.md.j2" %][% block body %][[ 1 + [% endblock %]'
    )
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
    (tdir / "qs-bad.md.j2").write_bytes(
        b'[% extends "_base.md.j2" %][% block body %]\xff\xfe[% endblock %]'
    )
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
        return {"same_context": "x", "new_context": "y"}

    return build_payload


def test_handoff_passes_render_context_lane(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    import next_step
    import render_agents

    ctx = {"facts_state": "bound", "lane_protocol_state": "inlined", "lane": "bug-factory"}
    monkeypatch.setattr(render_agents, "build_render_context", lambda *a, **k: ctx)
    monkeypatch.setattr(render_agents, "render_all", lambda *a, **k: [])
    seen: dict = {}
    monkeypatch.setattr(next_step.claude_launcher, "build_payload", _capturing_build_payload(seen))
    monkeypatch.setattr(sys, "argv", _handoff_argv(str(tmp_path)))

    with pytest.raises(SystemExit) as exc:
        next_step.main()
    assert exc.value.code == 0
    assert seen["lane"] == "bug-factory"


def test_handoff_passes_no_lane_after_render_error(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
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

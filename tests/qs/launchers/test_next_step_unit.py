"""In-process unit tests for ``scripts/qs/next_step.py``.

Subprocess tests in ``test_next_step_cli.py`` cover the happy path and
JSON error contract. These tests verify behaviour that's awkward to
exercise via subprocess — specifically, the narrowing of the
``except`` clause to ``UnknownPhaseError`` only.

Importing ``next_step`` in-process is safe under the launcher conftest
which adds ``scripts/qs/`` to ``sys.path`` and tears it down per-test.
"""

from __future__ import annotations

import sys

import pytest


def _set_argv(monkeypatch: pytest.MonkeyPatch, next_cmd: str = "create-plan") -> None:
    """Install a minimal valid sys.argv for ``next_step.main()``."""
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "next_step.py",
            "--next-cmd", next_cmd,
            "--work-dir", "/tmp/work",
            "--issue", "1",
            "--title", "Title",
        ],
    )


def test_next_step_propagates_non_phase_value_error(monkeypatch: pytest.MonkeyPatch) -> None:
    """A non-phase ``ValueError`` from build_payload propagates uncaught.

    Only ``UnknownPhaseError`` is caught; everything else propagates (a
    non-zero exit with the original traceback) instead of being
    misreported as 'unknown phase'.
    """
    import next_step  # type: ignore[import-not-found]

    def build_payload(*_args: object, **_kwargs: object) -> dict:
        raise ValueError("totally unrelated failure mode")

    monkeypatch.setattr(next_step.claude_launcher, "build_payload", build_payload)
    _set_argv(monkeypatch)

    with pytest.raises(ValueError) as excinfo:
        next_step.main()

    # The original message survives — proving we did not silently
    # rewrite it as 'unknown phase'.
    assert "unrelated failure mode" in str(excinfo.value)


def test_next_step_catches_unknown_phase_error(monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    """``UnknownPhaseError`` is caught and JSON-formatted as exit 1."""
    import json

    import next_step  # type: ignore[import-not-found]
    from launchers.phases import UnknownPhaseError  # type: ignore[import-not-found]

    def build_payload(*_args: object, **_kwargs: object) -> dict:
        raise UnknownPhaseError("synthetic-bad", ["a", "b"])

    monkeypatch.setattr(next_step.claude_launcher, "build_payload", build_payload)
    _set_argv(monkeypatch)

    with pytest.raises(SystemExit) as excinfo:
        next_step.main()
    assert excinfo.value.code == 1

    out = capsys.readouterr().out
    payload = json.loads(out)
    assert payload["error"] == "unknown phase"
    assert payload["value"] == "synthetic-bad"
    assert payload["known"] == ["a", "b"]


def test_next_step_catches_model_policy_error(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], tmp_path: object
) -> None:
    """``ModelPolicyError`` is JSON-formatted as exit 1, not a traceback."""
    import json

    import next_step  # type: ignore[import-not-found]
    from launchers import claude as claude_launcher  # type: ignore[import-not-found]

    def _no_row(_lane: object, stem: str) -> str:
        raise claude_launcher.models.ModelPolicyError(stem)

    monkeypatch.setattr(claude_launcher.models, "resolve", _no_row)
    _set_argv(monkeypatch)
    # Keep the render prelude's side effects inside tmp_path.
    argv = list(sys.argv)
    argv[argv.index("--work-dir") + 1] = str(tmp_path)
    monkeypatch.setattr(sys, "argv", argv)

    with pytest.raises(SystemExit) as excinfo:
        next_step.main()
    assert excinfo.value.code == 1

    payload = json.loads(capsys.readouterr().out)
    assert payload["error"] == "no model policy row"
    assert payload["value"] == "qs-create-plan"
    assert "qs-create-plan" in payload["detail"]


def test_next_step_exits_zero_on_happy_path(monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    """The launcher's payload is printed as is, with exit 0."""
    import json

    import next_step  # type: ignore[import-not-found]

    def build_payload(*_args: object, **_kwargs: object) -> dict:
        return {"same_context": "x", "new_context": "y"}

    monkeypatch.setattr(next_step.claude_launcher, "build_payload", build_payload)
    _set_argv(monkeypatch)

    with pytest.raises(SystemExit) as excinfo:
        next_step.main()
    assert excinfo.value.code == 0

    assert json.loads(capsys.readouterr().out) == {"same_context": "x", "new_context": "y"}

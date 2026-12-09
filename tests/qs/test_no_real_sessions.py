"""QS-498 AC-17: no test of ``tests/qs`` can reach a real session or the repository's own sessions directory."""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
from pathlib import Path

from tests.qs.conftest import FAKE_CLAUDE_MARK, SESSION_VARIABLES

REPO_ROOT = Path(__file__).resolve().parents[2]


def _child(code: str) -> str:
    """What a Python child process prints: it inherits the test's environment."""
    result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    return result.stdout.strip()


def test_claude_is_a_fake_also_in_a_child_process() -> None:
    found = _child("import shutil; print(shutil.which('claude'))")
    assert found == shutil.which("claude")
    assert FAKE_CLAUDE_MARK in Path(found).read_text(encoding="utf-8")
    listing = _child(
        "import subprocess; print(subprocess.run(['claude', 'agents', '--json', '--all'], "
        "capture_output=True, text=True).stdout)"
    )
    assert json.loads(listing) == []


def test_the_sessions_directory_is_temporary_also_in_a_child_process() -> None:
    code = (
        f"import sys; sys.path.insert(0, {str(REPO_ROOT / 'scripts' / 'qs')!r}); "
        "from launchers import sessions; "
        f"print(sessions.sessions_dir({str(REPO_ROOT)!r}))"
    )
    directory = Path(_child(code))
    real = Path(
        _child(
            f"import subprocess; print(subprocess.run(['git', '-C', {str(REPO_ROOT)!r}, "
            "'rev-parse', '--path-format=absolute', '--git-common-dir'], "
            "capture_output=True, text=True).stdout)"
        )
    )
    assert not directory.resolve().is_relative_to(real.resolve())
    assert not directory.resolve().is_relative_to(REPO_ROOT.resolve())


def test_the_session_variables_are_cleared() -> None:
    code = f"import os; print([os.environ.get(name) for name in {list(SESSION_VARIABLES)!r}])"
    assert _child(code) == str([None] * len(SESSION_VARIABLES))

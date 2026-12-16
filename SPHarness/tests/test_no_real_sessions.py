"""QS-498 AC-17: no test of ``SPHarness/tests`` can reach a real session or the repository's own sessions directory."""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
from pathlib import Path

from SPHarness.tests._paths import HARNESS_SCRIPTS
from SPHarness.tests._sample import Sample
from SPHarness.tests.conftest import FAKE_CLAUDE_MARK, SESSION_VARIABLES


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


def test_the_session_variables_are_cleared() -> None:
    code = f"import os; print([os.environ.get(name) for name in {list(SESSION_VARIABLES)!r}])"
    assert _child(code) == str([None] * len(SESSION_VARIABLES))


def test_the_sessions_directory_is_temporary_also_in_a_child_process(sample: Sample) -> None:
    """Asked for a repository, a child process gets no directory of that repository's, its git directory included."""
    code = (
        f"import sys; sys.path.insert(0, {str(HARNESS_SCRIPTS)!r}); "
        "from launchers import sessions; "
        f"print(sessions.sessions_dir({str(sample.main)!r}))"
    )
    directory = Path(_child(code))
    assert not directory.resolve().is_relative_to(sample.root)
    without = code.replace("import sys;", "import os, sys; del os.environ['SPH_SESSIONS_DIR'];", 1)
    assert Path(_child(without)).resolve().is_relative_to(sample.main / ".git"), "the sample proves nothing"

"""QS-498 AC-17, on this installation: a child process cannot reach the repository's own sessions directory.

Split from ``test_no_real_sessions.py`` (QS-547 D6): it reads the real
repository's git common dir.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from SPHarness.tests._paths import HARNESS_SCRIPTS, PROJECT_ROOT
from SPHarness.tests.test_no_real_sessions import _child

pytestmark = pytest.mark.project_check


def test_the_sessions_directory_is_temporary_also_in_a_child_process() -> None:
    code = (
        f"import sys; sys.path.insert(0, {str(HARNESS_SCRIPTS)!r}); "
        "from launchers import sessions; "
        f"print(sessions.sessions_dir({str(PROJECT_ROOT)!r}))"
    )
    directory = Path(_child(code))
    real = Path(
        _child(
            f"import subprocess; print(subprocess.run(['git', '-C', {str(PROJECT_ROOT)!r}, "
            "'rev-parse', '--path-format=absolute', '--git-common-dir'], "
            "capture_output=True, text=True).stdout)"
        )
    )
    assert not directory.resolve().is_relative_to(real.resolve())
    assert not directory.resolve().is_relative_to(PROJECT_ROOT.resolve())

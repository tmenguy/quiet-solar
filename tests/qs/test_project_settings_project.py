"""This installation's shipped settings, ``.qs/settings.json`` (QS-514 AC-1).

Split from ``test_project_settings.py`` (QS-547 D6): it reads the shipped
file.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from tests.qs._paths import PROJECT_ROOT
from tests.qs.conftest import write_settings
from tests.qs.test_project_settings import _ps

pytestmark = pytest.mark.project_check


@pytest.fixture
def main(tmp_path: Path) -> Path:
    """A main checkout named ``repo``, without settings."""
    repo = tmp_path / "work" / "repo"
    repo.mkdir(parents=True)
    return repo


def test_shipped_settings_keep_todays_directory(main: Path) -> None:
    shipped = PROJECT_ROOT / ".qs" / "settings.json"
    data = json.loads(shipped.read_text(encoding="utf-8"))
    assert {key: value for key, value in data.items() if key not in ("project_terms", "verify")} == {
        "worktrees_dir": "../{project}-worktrees",
        "project_prefix": "QS",
        "base_branch": "main",
    }
    terms = _ps().project_terms(PROJECT_ROOT)  # <prefix>-545 D11: the list itself is the project's, not pinned here
    assert terms
    assert terms == data["project_terms"]
    write_settings(main, shipped.read_text(encoding="utf-8"))
    assert _ps().worktrees_dir(main) == main.parent / "repo-worktrees"
    assert _ps().project_prefix(main) == "QS"
    assert _ps().base_branch(main) == "main"


def test_the_shipped_verify_commands_are_the_gates() -> None:
    """QS-580 Contracts: the four runs of the contract are the project's gate at ``scripts/quality_gate.py``."""
    gate = ["python", "scripts/quality_gate.py"]
    assert {key: _ps().verify_command(PROJECT_ROOT, key) for key in _ps().VERIFY_KEYS} == {
        "quick": [*gate, "--quick"],
        "commit": [*gate, "--impacted"],
        "full": gate,
        "after_merge": [*gate, "--after-merge"],
    }
    assert (PROJECT_ROOT / "scripts" / "quality_gate.py").is_file()

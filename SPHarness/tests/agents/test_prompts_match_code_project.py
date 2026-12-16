"""The project's slash commands against the code they drive, and the project's files that a prompt names.

The same rules on the rendered agents are in ``test_prompts_match_code.py``.
"""

from __future__ import annotations

import pytest

from SPHarness.tests._paths import PROJECT_ROOT
from SPHarness.tests.agents._rendered import collapsed
from SPHarness.tests.agents.test_prompts_match_code import (
    _PATH_RE,
    agent_prompts,
    asks_to_close,
    check_the_close,
    finish_handoffs,
    unknown_flags,
)

pytestmark = pytest.mark.project_check


def _commands() -> dict[str, str]:
    """Every slash command of the harness, by name."""
    directory = PROJECT_ROOT / ".claude" / "commands"
    texts = {f"commands/{path.name}": path.read_text(encoding="utf-8") for path in sorted(directory.glob("sph-*.md"))}
    assert texts, "no slash command found: the scan is broken"
    return texts


def test_paths_named_in_the_prompts_exist() -> None:
    """Those of the agents and of the commands: the project's pages and scripts, and the harness's files."""
    prompts = {**agent_prompts(), **_commands()}
    named = {(name, path) for name, text in prompts.items() for path in _PATH_RE.findall(text)}
    assert [path for _, path in named if path.startswith("docs/project/")], "no path found: the scan is broken"
    missing = sorted(f"{name}: {path}" for name, path in named if not (PROJECT_ROOT / path).exists())
    assert not missing, "\n".join(missing)


def test_flags_the_commands_pass_to_the_scripts_exist() -> None:
    assert unknown_flags(_commands()) == []


def test_no_command_hands_off_the_finish() -> None:
    """QS-466 AC-11: the finish runs as a sub-agent."""
    assert finish_handoffs(_commands()) == []


def test_no_command_asks_to_close_the_session() -> None:
    """QS-614 AC-7: the question has one sensible answer; the session closes itself, or stays open."""
    assert asks_to_close(_commands()) == []


def test_the_finish_command_resets_its_shell_then_closes_the_session() -> None:
    """QS-536 AC-1, AC-2, QS-614 AC-7."""
    check_the_close(_commands()["commands/sph-finish-task.md"])


def test_the_finish_command_shows_no_raw_json() -> None:
    """QS-614 review F-002: the command keeps its one shot: each other status is printed as text, then it stops."""
    text = collapsed(_commands()["commands/sph-finish-task.md"])
    for fragment in (
        "never print the JSON itself",
        "`question`: print `question`, with the `run` command of each of the `answers`, and stop",
        "`blocked`: print what the sub-agent said above the block, then `message`, and stop",
        "`error`: print `message`, and stop",
    ):
        assert fragment in text, fragment

"""Shape of the harness's slash commands, ``.claude/commands/sph-*.md``.

Only the shape: the file exists, has a description, takes the user's request
once, and names the agent whose protocol it runs. What a command says is
free to change.
"""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from SPHarness.tests._paths import PROJECT_ROOT

import render_agents  # type: ignore[import-not-found]  # isort: skip

pytestmark = pytest.mark.project_check

COMMANDS_DIR = PROJECT_ROOT / ".claude" / "commands"


def _commands() -> list[Path]:
    return sorted(COMMANDS_DIR.glob("sph-*.md"))


def test_every_phase_has_a_command() -> None:
    from launchers.phases import PHASE_TO_AGENT  # type: ignore[import-not-found]

    assert set(PHASE_TO_AGENT.values()) <= {path.stem for path in _commands()}


def test_command_shape() -> None:
    assert _commands()
    for path in _commands():
        text = path.read_text(encoding="utf-8")
        assert text.startswith("---\n"), path.name
        frontmatter = yaml.safe_load(text[4 : text.index("\n---\n", 4)])
        assert frontmatter["description"].strip(), path.name
        # Claude Code substitutes every occurrence: a second one would paste the
        # user's text into the middle of an instruction.
        assert text.count("$ARGUMENTS") == 1, path.name
        if path.stem in render_agents.ORCHESTRATORS:
            assert path.stem in text, path.name


def test_setup_runs_in_the_session_that_receives_it() -> None:
    """QS-466 AC-20: /sph-setup-task runs the setup in this session, so that it can ask; no sub-agent."""
    text = (COMMANDS_DIR / "sph-setup-task.md").read_text(encoding="utf-8")
    assert ".claude/agents/sph-setup-task.md" in text
    assert "without the `Agent` tool" in text
    assert "subagent" not in text.lower()

"""Tool grants and permissions in the rendered agents' frontmatter.

Who may ask the user, who may write, who may spawn sub-agents: these are
read from the frontmatter, never from the prompt text. The registry
(``render_agents.ORCHESTRATORS`` / ``SUBAGENTS``) says which agents exist.
"""

from __future__ import annotations

import pytest
import yaml

from tests.qs.agents._rendered import agents_dir

import render_agents  # type: ignore[import-not-found]  # isort: skip

PLANNERS = ("qs-create-plan", "qs-diagnose-task")
IMPLEMENT_AGENTS = ("qs-implement-task", "qs-implement-setup-task")
# The agents that talk to the user: they hold the question tool, nobody else does.
# QS-466: setup asks its one question too; qs-finish-task, which usually runs as a
# sub-agent, the reviewers and qs-release do not hold it.
INTERACTIVE_AGENTS = (*PLANNERS, *IMPLEMENT_AGENTS, "qs-setup-task")
VERIFIER = "qs-review-finding-verifier"
# Sub-agents that read the repository and must not change it.
READ_ONLY_REVIEWERS = (
    "qs-plan-concrete-planner",
    "qs-plan-dev-proxy",
    "qs-plan-premise-checker",
    "qs-plan-scope-guardian",
    "qs-plan-slice-auditor",
    VERIFIER,
)
# The code reviewers that read the repo around the diff: ``Bash`` runs the brief's diff command.
REPO_CODE_REVIEWERS = ("qs-review-correctness-hunter", "qs-review-fit-auditor")
ALL_AGENTS = sorted(render_agents.ORCHESTRATORS | render_agents.SUBAGENTS)


def _frontmatter(stem: str) -> dict:
    text = (agents_dir() / f"{stem}.md").read_text(encoding="utf-8")
    return yaml.safe_load(text[4 : text.find("\n---\n", 4)])


def _claude_tools(stem: str) -> set[str]:
    return {tool.strip() for tool in str(_frontmatter(stem).get("tools", "")).split(",")}


@pytest.mark.parametrize("stem", READ_ONLY_REVIEWERS)
def test_reviewers_that_read_the_repo_cannot_change_it(stem: str) -> None:
    assert _claude_tools(stem) == {"Read", "Glob", "Grep"}


def test_question_tool_is_held_by_the_interactive_agents_only() -> None:
    assert set(INTERACTIVE_AGENTS) <= render_agents.ORCHESTRATORS
    assert {"qs-finish-task", "qs-release"} <= render_agents.ORCHESTRATORS - set(INTERACTIVE_AGENTS)
    for stem in ALL_AGENTS:
        assert ("AskUserQuestion" in _claude_tools(stem)) is (stem in INTERACTIVE_AGENTS), stem


def test_artifact_tool_is_held_by_the_planners_only() -> None:
    for stem in ALL_AGENTS:
        assert ("Artifact" in _claude_tools(stem)) is (stem in PLANNERS), stem


@pytest.mark.parametrize("stem", IMPLEMENT_AGENTS)
def test_implement_agents_can_spawn_the_reviewers(stem: str) -> None:
    assert "Agent" in _claude_tools(stem)


@pytest.mark.parametrize("stem", REPO_CODE_REVIEWERS)
def test_new_code_reviewers_hold_the_hunters_tools(stem: str) -> None:
    assert _claude_tools(stem) == {"Bash", "Read", "Grep", "Glob"}
    assert _claude_tools(stem) == _claude_tools("qs-review-edge-case-hunter")

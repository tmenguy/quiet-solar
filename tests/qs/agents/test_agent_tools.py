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
INTERACTIVE_AGENTS = (*PLANNERS, *IMPLEMENT_AGENTS)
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
ALL_AGENTS = sorted(render_agents.ORCHESTRATORS | render_agents.SUBAGENTS)


def _frontmatter(harness: str, stem: str) -> dict:
    text = (agents_dir(harness) / f"{stem}.md").read_text(encoding="utf-8")
    return yaml.safe_load(text[4 : text.find("\n---\n", 4)])


def _claude_tools(stem: str) -> set[str]:
    return {tool.strip() for tool in str(_frontmatter("claude", stem).get("tools", "")).split(",")}


# ---------------------------------------------------------------------------
# Claude
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("stem", READ_ONLY_REVIEWERS)
def test_reviewers_that_read_the_repo_cannot_change_it(stem: str) -> None:
    assert _claude_tools(stem) == {"Read", "Glob", "Grep"}


def test_question_tool_is_held_by_the_interactive_agents_only() -> None:
    assert set(INTERACTIVE_AGENTS) <= render_agents.ORCHESTRATORS
    for stem in ALL_AGENTS:
        assert ("AskUserQuestion" in _claude_tools(stem)) is (stem in INTERACTIVE_AGENTS), stem


def test_artifact_tool_is_held_by_the_planners_only() -> None:
    for stem in ALL_AGENTS:
        assert ("Artifact" in _claude_tools(stem)) is (stem in PLANNERS), stem


@pytest.mark.parametrize("stem", IMPLEMENT_AGENTS)
def test_implement_agents_can_spawn_the_reviewers(stem: str) -> None:
    assert "Agent" in _claude_tools(stem)


# ---------------------------------------------------------------------------
# OpenCode — the same grants as permission keys; this block leaves with the harness
# ---------------------------------------------------------------------------

_READ_ONLY_BASH = {"*": "ask", "grep *": "allow", "rg *": "allow", "ls *": "allow", "wc *": "allow"}


@pytest.mark.parametrize("stem", READ_ONLY_REVIEWERS)
def test_opencode_reviewers_that_read_the_repo_cannot_change_it(stem: str) -> None:
    permission = _frontmatter("opencode", stem)["permission"]
    assert permission["edit"] == "deny"
    assert permission["bash"] == ({"*": "deny"} if stem == VERIFIER else _READ_ONLY_BASH)


def test_opencode_question_permission_is_held_by_the_interactive_agents_only() -> None:
    for stem in ALL_AGENTS:
        permission = _frontmatter("opencode", stem)["permission"]
        assert (permission.get("question") == "allow") is (stem in INTERACTIVE_AGENTS), stem
        assert "question" not in (permission.get("bash") or {}), stem


def test_opencode_has_no_artifact_permission() -> None:
    for stem in ALL_AGENTS:
        permission = _frontmatter("opencode", stem)["permission"]
        keys = list(permission) + list(permission.get("bash") or {})
        assert not [key for key in keys if "artifact" in key.lower()], stem


@pytest.mark.parametrize("stem", IMPLEMENT_AGENTS)
def test_opencode_implement_agents_can_run_the_review_loop(stem: str) -> None:
    bash = _frontmatter("opencode", stem)["permission"]["bash"]
    for pattern in (
        "git merge-base*",
        "gh pr comment *",
        "python scripts/qs/*",
        "git push*",
        "git commit *",
        "gh issue list *",
    ):
        assert bash.get(pattern) == "allow", pattern
    assert bash["*"] == "ask"


@pytest.mark.parametrize("stem", PLANNERS)
def test_opencode_planners_can_search_issues_and_read_main(stem: str) -> None:
    bash = _frontmatter("opencode", stem)["permission"]["bash"]
    assert bash.get("gh issue list *") == "allow"
    assert bash.get("git show *") == "allow"


def test_opencode_only_finish_task_may_merge() -> None:
    """``gh pr merge`` is allowed for ``qs-finish-task`` alone, and ``--admin`` still asks.

    OpenCode applies the last matching rule, so the ``--admin`` rule comes after the allow.
    """
    for stem in ALL_AGENTS:
        bash = _frontmatter("opencode", stem)["permission"].get("bash") or {}
        if stem != "qs-finish-task":
            assert bash.get("gh pr merge *") != "allow", stem
            continue
        rules = list(bash)
        assert bash["gh pr merge *"] == "allow"
        assert bash["gh pr merge *--admin*"] == "ask"
        assert rules.index("gh pr merge *") < rules.index("gh pr merge *--admin*")

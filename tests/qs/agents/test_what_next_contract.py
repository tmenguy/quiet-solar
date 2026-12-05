"""QS-470 AC-13 / AC-14: the agents and commands that carry "what next".

- ``qs-setup-task`` (both harnesses): the ``--auto`` step, the
  ``{{despite_blockers}}`` placeholder in the column-0 step-2 fence, the
  exit-3 stop with the commands of W8, the ``links_text`` line — and no
  question tool.
- ``qs-finish-task`` (both harnesses): ``what_next.py --unblocked-by`` on a
  merged PR only, in its own fence before the ``MAIN_DIR=`` fence, its
  failure handled, and the "What this merge unblocked" block.
- ``.claude/commands/what-next.md`` runs inline, read-only;
  ``.claude/settings.json`` allows ``what_next.py``.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import pytest

from tests.qs.agents._rendered import agents_dir

REPO_ROOT = Path(__file__).resolve().parents[3]
COMMANDS = REPO_ROOT / ".claude" / "commands"
HARNESSES = ["claude", "opencode"]

_COL0_BASH = re.compile(r"^```bash\n(.*?)\n^```$", re.DOTALL | re.MULTILINE)
_ANY_BASH = re.compile(r"^[ \t]*```bash\n(.*?)\n^[ \t]*```$", re.DOTALL | re.MULTILINE)


def _flat(text: str) -> str:
    return " ".join(text.split())


def _body(harness: str, name: str) -> str:
    return (agents_dir(harness) / f"{name}.md").read_text(encoding="utf-8")


def _section(body: str, start: str, end: str) -> str:
    begin = body.index(start)
    return body[begin : body.index(end, begin + len(start))]


# --------------------------------------------------------------------------- #
# qs-setup-task
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize("harness", HARNESSES)
def test_setup_task_input_names_the_new_flags(harness: str) -> None:
    body = _body(harness, "qs-setup-task")
    section = _flat(_section(body, "## Input", "## Steps"))
    assert "`--auto`" in section
    assert "`--despite-blockers`" in section
    # F-004: the usage errors apply to every request, not only in step 0.
    assert "`--despite-blockers` without `--issue N` is a usage error" in section
    # F-001: an issue set up with --no-worktree is never marked in progress.
    assert "`--auto` with `--no-worktree` is a usage error" in section


@pytest.mark.parametrize("harness", HARNESSES)
def test_setup_task_auto_step(harness: str) -> None:
    body = _body(harness, "qs-setup-task")
    assert body.index("### 0. `--auto`") < body.index("### 1. Obtain the GitHub issue")
    step = _flat(_section(body, "### 0. `--auto`", "### 1. Obtain the GitHub issue"))
    assert "python scripts/qs/what_next.py" in step
    # The usage error: --auto excludes --issue, --plan and a free-text subject
    # (stated under Input, where it applies to every request — F-004).
    assert "usage errors are under Input" in step
    section = _flat(_section(body, "## Input", "## Steps"))
    assert "`--auto` with `--issue`, `--plan` or a free-text subject" in section
    # The failure branch.
    assert "`error`" in step and "`detail`" in step
    # The pick: null branch.
    assert "`pick`" in step and "null" in step
    assert "nothing unblocked to start automatically" in step
    assert "auto-picked #" in step


@pytest.mark.parametrize("harness", HARNESSES)
def test_setup_task_step2_fence_carries_the_placeholder(harness: str) -> None:
    body = _body(harness, "qs-setup-task")
    fences = [f for f in _COL0_BASH.findall(body) if "scripts/qs/setup_task.py" in f]
    assert len(fences) == 1
    [line] = [ln for ln in fences[0].splitlines() if "setup_task.py" in ln]
    assert "--harness" in line
    assert line.rstrip().endswith("{{despite_blockers}}")
    assert "`{{despite_blockers}}` is `--despite-blockers` when the request has it, otherwise nothing" in _flat(body)


@pytest.mark.parametrize("harness", HARNESSES)
def test_setup_task_exit_3_block(harness: str) -> None:
    body = _body(harness, "qs-setup-task")
    block = _flat(_section(body, "**Exit 3", "Capture `worktree_path`"))
    assert "not a failure" in block
    assert "`open_blockers`" in block and "`abandoned_blockers`" in block
    for line in ("— open", "closed as not planned on", "not visible here (state unknown)"):
        assert line in block, line
    # F-005: the date comes from the stop object; the agent only prints.
    assert "`closed_at`" in block
    # F-016: the stop's `warning` (why a blocker is unknown) is printed.
    assert "`warning`" in block
    assert "gh issue view" not in block
    assert "wait for #M to be done" in block
    if harness == "claude":
        assert "`/setup-task --issue N --despite-blockers`" in block
        assert "`/setup-task --issue M`" in block
    else:
        assert "activate `qs-setup-task` with `--issue N --despite-blockers`" in block
        assert "activate `qs-setup-task` with `--issue M`" in block
    assert "#N was written to come after #M, which was closed without being done (not planned)." in block
    assert '`gh issue close N --reason "not planned"`' in block
    assert "`gh issue reopen M`" in block
    assert "one line per abandoned blocker" in block
    assert "asks nothing" in block or "ask nothing" in block
    # The pins of test_orchestrator_handoff.py: no `Fallback` line here.
    raw = _section(body, "**Exit 3", "Capture `worktree_path`")
    assert not any(ln.lstrip().startswith("Fallback") for ln in raw.splitlines())


@pytest.mark.parametrize("harness", HARNESSES)
def test_setup_task_links_text_line(harness: str) -> None:
    flat = _flat(_body(harness, "qs-setup-task"))
    assert "`links_text` is `failed` or `unread`" in flat
    assert "`links_warning`" in flat


@pytest.mark.parametrize("harness", HARNESSES)
def test_setup_task_asks_no_new_question(harness: str) -> None:
    body = _body(harness, "qs-setup-task")
    flat = _flat(body)
    assert "AskUserQuestion" not in body
    assert "the single lane/epic question" in flat
    assert "exit 3 from `setup_task.py` is a stop for the user's decision, not a failure" in flat
    # The printed gh commands are for the user to run, never run by the agent.
    assert "never run them yourself" in flat


def test_setup_task_opencode_permissions_have_no_question() -> None:
    """F-008: OpenCode's question tool is a ``question`` permission key."""
    body = _body("opencode", "qs-setup-task")
    frontmatter = body.split("\n---", 2)[0] if body.startswith("---") else body.split("---", 2)[1]
    assert "permission:" in frontmatter
    assert not re.search(r"^\s*question\s*:", frontmatter, re.MULTILINE)


def test_setup_task_claude_tools_have_no_question_tool() -> None:
    body = _body("claude", "qs-setup-task")
    tools = next(line for line in body.splitlines() if line.startswith("tools:"))
    assert "AskUserQuestion" not in tools


# --------------------------------------------------------------------------- #
# qs-finish-task
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize("harness", HARNESSES)
def test_finish_task_runs_unblocked_by_in_its_own_fence(harness: str) -> None:
    body = _body(harness, "qs-finish-task")
    fences = _ANY_BASH.findall(body)
    mine = [i for i, f in enumerate(fences) if "what_next.py --unblocked-by" in f]
    main_dir = [i for i, f in enumerate(fences) if 'MAIN_DIR="$(git worktree list' in f]
    assert len(mine) == 1 and len(main_dir) == 1
    assert mine[0] < main_dir[0]
    assert fences[mine[0]].strip() == "python scripts/qs/what_next.py --unblocked-by {{issue}}"


@pytest.mark.parametrize("harness", HARNESSES)
def test_finish_task_runs_it_only_on_a_merged_pr(harness: str) -> None:
    flat = _flat(_body(harness, "qs-finish-task"))
    assert "only when the PR is merged" in flat
    assert "never on the closed-unmerged path" in flat


@pytest.mark.parametrize("harness", HARNESSES)
def test_finish_task_report_block(harness: str) -> None:
    body = _body(harness, "qs-finish-task")
    flat = _flat(body)
    assert "What this merge unblocked:" in flat
    assert "`table` verbatim" in flat
    if harness == "claude":
        assert "To start one, from the main checkout: `/setup-task --issue <N>`" in flat
    else:
        assert "To start one, from the main checkout: activate `qs-setup-task` with `--issue <N>`" in flat
    # The block comes after the report's text fence (a table does not render in it).
    report = body.index("✅ PR #{{pr_number}} merged into main.")
    assert body.index("What this merge unblocked:") > report
    # A failure is one warning line; it never blocks the cleanup.
    assert "never blocks the cleanup" in flat


# --------------------------------------------------------------------------- #
# /what-next and the settings
# --------------------------------------------------------------------------- #


def test_what_next_command() -> None:
    text = (COMMANDS / "what-next.md").read_text(encoding="utf-8")
    flat = _flat(text)
    assert text.startswith("---\ndescription: ")
    assert "Do not call the `Agent` tool" in flat
    assert "python scripts/qs/what_next.py" in flat
    assert "`error`" in flat and "`detail`" in flat
    assert "`table` verbatim" in flat
    assert "`/setup-task --issue <N>`" in flat
    assert "`/setup-task --auto`" in flat
    assert "claude --agent qs-setup-task" in flat
    assert "Start nothing" in flat


def test_claude_settings_allow_what_next() -> None:
    settings = json.loads((REPO_ROOT / ".claude" / "settings.json").read_text(encoding="utf-8"))
    allow = settings["permissions"]["allow"]
    assert "Bash(python scripts/qs/what_next.py:*)" in allow
    assert "Bash(python **/scripts/qs/what_next.py:*)" in allow


def test_setup_and_finish_commands_name_the_new_outcomes() -> None:
    text = (COMMANDS / "setup-task.md").read_text(encoding="utf-8")
    setup = _flat(text)
    assert "`--auto`" in setup
    assert "blocker" in setup
    # F-009: the one-line description names both too.
    description = next(line for line in text.splitlines() if line.startswith("description:"))
    assert "--auto" in description
    assert "blocker" in description
    finish = _flat((COMMANDS / "finish-task.md").read_text(encoding="utf-8"))
    assert "what this merge unblocked" in finish

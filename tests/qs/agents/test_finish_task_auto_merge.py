"""QS-485: ``finish-task`` waits for CI and merges without asking when green.

- AC-7 — the rendered ``qs-finish-task`` body, both harnesses: the
  ``pr_ready.py`` wait, the ``--match-head-commit`` merge, the 30-minute
  question, the ``--admin`` escape hatch, the renumbered Case B and the new
  hard rule; the old "Ready to merge" question is gone.
- AC-8 — OpenCode permissions: ``gh pr merge`` allowed for ``qs-finish-task``
  only, ``--admin`` still asks.
- AC-9 — ``.claude/settings.json`` allows ``pr_ready.py``.
- AC-10 — ``docs/workflow/phase-protocols.md``, section ``finish-task``.
- AC-12 — ``.claude/commands/finish-task.md``.
- AC-14 — ``docs/workflow/harness.md``, the pinned-session bullet.
- AC-15 — ``qs-diagnose-task`` stops when closing a superseded fix PR fails.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import pytest

from tests.qs.agents._rendered import agents_dir

REPO_ROOT = Path(__file__).resolve().parents[3]
HARNESSES = ["claude", "opencode"]

WAIT_CMD = 'python scripts/qs/pr_ready.py --pr {{pr_number}} --work-dir "{{worktree}}" --wait 180'
CHECK_CMD = 'python scripts/qs/pr_ready.py --pr {{pr_number}} --work-dir "{{worktree}}" --wait 0'
MERGE_CMD = "gh pr merge {{pr_number}} --merge --match-head-commit <head_sha>"
ADMIN_CMD = "gh pr merge {{pr_number}} --merge --admin --match-head-commit <head_sha>"
QUESTION = "CI is still running after 10 waits (about 30 minutes). Keep waiting, stop, or merge anyway?"
HARD_RULE = "Launching `finish-task` on an open PR is the merge authorization"

CROSS_REFS = {
    "claude": {
        "present": [
            "skip to step 5",
            "`yes` → step 5",
            "continue to step 3",
            "merged at step 4, or `state: MERGED` at step 2",
            "step-5 `table`",
            "On a step-5 failure",
        ],
        "absent": ["skip to step 6", "`yes` → step 6", "step-6 `table`"],
        "carve_out": "Case B step 5",
        "old_carve_out": "Case B step 6",
    },
    "opencode": {
        "present": [
            "skip to step 4",
            "`yes` → step 4",
            "continue to step 2",
            "merged at step 3, or `state: MERGED` at step 1",
            "step-4 `table`",
            "On a step-4 failure",
        ],
        "absent": ["skip to step 5", "`yes` → step 5", "step-5 `table`"],
        "carve_out": "Case B step 4",
        "old_carve_out": "Case B step 5",
    },
}


def _flat(text: str) -> str:
    return " ".join(text.split())


def _rendered(harness: str, name: str) -> str:
    return (agents_dir(harness) / f"{name}.md").read_text(encoding="utf-8")


def _split(text: str) -> tuple[str, str]:
    """``(frontmatter, body)`` of a rendered agent file."""
    match = re.match(r"\A---\n(.*?)\n---\n(.*)\Z", text, re.DOTALL)
    assert match, "no frontmatter"
    return match.group(1), match.group(2)


def _section(text: str, start: str, end: str) -> str:
    begin = text.index(start)
    return text[begin : text.index(end, begin + len(start))]


def _description(frontmatter: str) -> str:
    match = re.search(r"^description: >-\n((?:  .*\n?)+)", frontmatter, re.MULTILINE)
    assert match, "no folded description"
    return _flat(match.group(1))


# --------------------------------------------------------------------------- #
# AC-7 — the rendered qs-finish-task
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize("harness", HARNESSES)
def test_finish_task_body_waits_and_merges(harness: str) -> None:
    _front, body = _split(_rendered(harness, "qs-finish-task"))
    flat = _flat(body)
    for needle in (WAIT_CMD, CHECK_CMD, MERGE_CMD, ADMIN_CMD, "300000", QUESTION, HARD_RULE):
        assert needle in flat, needle
    for choice in ("`keep waiting`", "`stop and leave everything as it is`", "`merge anyway`"):
        assert choice in flat, choice
    assert "If no answer can be received in this session, stop and report the three ways on." in flat
    assert "once per `finish-task` run" in flat
    # The old question and the old intro are gone.
    assert '"Ready to merge PR' not in flat
    assert "(if a PR exists and the user authorizes)" not in flat
    assert "No merge without explicit user authorization" not in flat
    # The wait is this phase's own job, run by the script.
    assert "foreground" in flat


@pytest.mark.parametrize("harness", HARNESSES)
def test_finish_task_case_b_cross_references(harness: str) -> None:
    _front, body = _split(_rendered(harness, "qs-finish-task"))
    case_b = _flat(_section(body, "### Case B", "## Hard rules"))
    refs = CROSS_REFS[harness]
    assert '"Force-delete and lose this work? (yes / no)"' in case_b
    for needle in refs["present"]:
        assert needle in case_b, needle
    for needle in refs["absent"]:
        assert needle not in case_b, needle
    flat = _flat(body)
    assert refs["carve_out"] in flat
    assert refs["old_carve_out"] not in flat


@pytest.mark.parametrize("harness", HARNESSES)
def test_finish_task_case_b_step_order(harness: str) -> None:
    """The wait comes before the merge, the merge before the post-merge steps."""
    _front, body = _split(_rendered(harness, "qs-finish-task"))
    case_b = _section(body, "### Case B", "## Hard rules")
    wait = case_b.index(WAIT_CMD)
    merge = case_b.index(MERGE_CMD)
    unblocked = case_b.index("python scripts/qs/what_next.py --unblocked-by {{issue}}")
    assert wait < merge < unblocked
    # The merged path runs the local check before any cleanup.
    assert case_b.index(CHECK_CMD) < unblocked
    numbering = re.findall(r"^(\d+)\. ", case_b, re.MULTILINE)
    expected = 8 if harness == "claude" else 7
    assert numbering == [str(n) for n in range(1, expected + 1)]


@pytest.mark.parametrize("harness", HARNESSES)
def test_finish_task_description(harness: str) -> None:
    front, _body = _split(_rendered(harness, "qs-finish-task"))
    description = _description(front)
    assert "with user authorization" not in description
    assert "waits for its CI and merges it as soon as everything is green" in description
    assert "launching it is the merge authorization" in description


@pytest.mark.parametrize("harness", HARNESSES)
def test_finish_task_merged_path_guards_local_work(harness: str) -> None:
    _front, body = _split(_rendered(harness, "qs-finish-task"))
    case_b = _flat(_section(body, "### Case B", "## Hard rules"))
    assert "`uncommitted`" in case_b and "`unpushed`" in case_b
    assert "`merged`" in case_b
    hard_rules = _flat(body[body.index("## Hard rules") :])
    assert "merged" in hard_rules and "what would be lost" in hard_rules


# --------------------------------------------------------------------------- #
# AC-8 — OpenCode permissions
# --------------------------------------------------------------------------- #


def test_opencode_merge_permissions() -> None:
    front, _body = _split(_rendered("opencode", "qs-finish-task"))
    lines = front.splitlines()
    allow = [i for i, ln in enumerate(lines) if ln.strip() == '"gh pr merge *": allow']
    admin = [i for i, ln in enumerate(lines) if ln.strip() == '"gh pr merge *--admin*": ask']
    assert len(allow) == 1 and len(admin) == 1
    # OpenCode uses the last matching rule: the --admin ask must come after.
    assert allow[0] < admin[0]
    others = [p for p in agents_dir("opencode").glob("*.md") if p.name != "qs-finish-task.md"]
    assert others
    for path in others:
        text = path.read_text(encoding="utf-8")
        assert not re.search(r'"gh pr merge \*":\s*allow', text), path.name


# --------------------------------------------------------------------------- #
# AC-9 — the Claude settings
# --------------------------------------------------------------------------- #


def test_settings_allow_pr_ready() -> None:
    settings = json.loads((REPO_ROOT / ".claude" / "settings.json").read_text(encoding="utf-8"))
    allow = settings["permissions"]["allow"]
    assert "Bash(python scripts/qs/pr_ready.py:*)" in allow
    assert "Bash(python **/scripts/qs/pr_ready.py:*)" in allow


# --------------------------------------------------------------------------- #
# AC-10 — phase-protocols.md
# --------------------------------------------------------------------------- #


def test_phase_protocols_finish_section() -> None:
    text = (REPO_ROOT / "docs" / "workflow" / "phase-protocols.md").read_text(encoding="utf-8")
    section = _flat(_section(text, "## `finish-task`", "## `release`"))
    assert "pr_ready.py" in section
    assert "--match-head-commit" in section
    assert HARD_RULE in section
    assert "Ask user for explicit merge authorization" not in section
    assert "No merge without explicit user authorization" not in section
    assert ".testmondata.seed.log" in section
    assert "quality_gate.py --seed-testmon-status" in section


# --------------------------------------------------------------------------- #
# AC-12 — the slash command
# --------------------------------------------------------------------------- #


def test_slash_command_text() -> None:
    text = (REPO_ROOT / ".claude" / "commands" / "finish-task.md").read_text(encoding="utf-8")
    description = next(line for line in text.splitlines() if line.startswith("description:"))
    assert description == (
        "description: Callable any time. If a PR exists, wait for CI and merge it as soon as it is green "
        "(launching it is the authorization), then clean up. Otherwise just clean up the worktree + remote branch."
    )
    flat = _flat(re.sub(r"(?m)^\s*>\s?", "", text))
    assert "Ready to merge PR #N?" not in flat
    assert "(with auth)" not in flat
    # The stops and the 30-minute question.
    for needle in ("red check", "draft", "conflict", "local work", "GitHub unreadable", "30 minutes"):
        assert needle in flat, needle
    assert "merges only on green CI, or with `--admin` on your explicit words" in flat
    # Pinned elsewhere, kept.
    for needle in ("Preferred entry", "claude --agent qs-", "degraded fallback", "Claude Desktop", "QS-175"):
        assert needle in flat, needle
    assert "what this merge unblocked" in flat


# --------------------------------------------------------------------------- #
# AC-14 — harness.md, the pinned-session bullet
# --------------------------------------------------------------------------- #


def test_harness_doc_pinned_session() -> None:
    text = (REPO_ROOT / "docs" / "workflow" / "harness.md").read_text(encoding="utf-8")
    bullet = _flat(_section(text, "- **Headless and bare CLI runs are pinned too.**", "\n- **"))
    assert "waits for CI, merges the PR without asking once it is green, and removes the worktree" in bullet
    assert "**Pass `--agent` explicitly in any automation.**" in bullet


# --------------------------------------------------------------------------- #
# AC-15 — qs-diagnose-task, superseded fix PR
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize("harness", HARNESSES)
def test_diagnose_stops_when_close_fails(harness: str) -> None:
    _front, body = _split(_rendered(harness, "qs-diagnose-task"))
    paragraph = _flat(_section(body, "**Superseded fix PR (exits 2/3).**", "## Commit and hand off"))
    assert "If `gh pr close` exits non-zero, STOP before the handoff" in paragraph
    assert "would merge it once its CI is green" in paragraph
    assert "merging the superseded fix without asking" in paragraph
    assert "offering to merge" not in _flat(body)
    lane = _flat((REPO_ROOT / "docs" / "workflow" / "lanes" / "bug-product.md").read_text(encoding="utf-8"))
    assert "offering to merge" not in lane
    assert "merging the superseded fix without asking" in lane

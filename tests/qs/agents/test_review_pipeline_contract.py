"""QS-453 / QS-455 — review pipeline contract: the loop, the verifier, the reviewers.

QS-455 moved the code review into the implement session: the two implement
agents carry one shared ``review_loop`` macro, and the ``qs-review-task`` /
``qs-verify-task`` orchestrators are gone. This file pins the prompt text
of that loop (AC-8), of the ``qs-review-finding-verifier`` sub-agent and of
the reviewers (AC-11), and that nothing names a removed phase any more
(AC-10). Behaviour beyond the prompt text — every rule of the loop — is the
ledger script's job (``tests/qs/test_review_ledger.py``).
"""

from __future__ import annotations

import json
import re
import subprocess
from pathlib import Path

import pytest
import yaml

from tests.qs.agents._rendered import REPO_ROOT, agents_dir

import models  # type: ignore[import-not-found]  # isort: skip
import render_agents  # type: ignore[import-not-found]  # isort: skip
import review_ledger  # type: ignore[import-not-found]  # isort: skip

_HARNESSES = ("claude", "opencode")
_MODES = ("unbound", "bound")
_IMPLEMENT = ("qs-implement-task.md", "qs-implement-setup-task.md")
_VERIFIER = "qs-review-finding-verifier"
_REVIEWERS = (
    "qs-review-blind-hunter",
    "qs-review-edge-case-hunter",
    "qs-review-acceptance-auditor",
    "qs-review-regression-proof",
    "qs-review-coderabbit",
)
_REMOVED = ("qs-review-task", "qs-verify-task")
_BASH_FENCE_RE = re.compile(r"^ *```bash\n(.*?)\n^ *```$", re.DOTALL | re.MULTILINE)
_LEDGER_EXCLUDE = "':(exclude)docs/stories/*.review_ledger.json'"
_SEVERITIES = ("must-fix", "should-fix", "nice-to-have")
_BUCKETS = (
    "Discuss",
    "FLIP-FLOP",
    "Unverified",
    "Dropped by verifier",
    "Late should-fix",
    "Blocking",
    "Nice-to-have",
)


def _body(harness: str, filename: str, mode: str = "unbound") -> str:
    return (agents_dir(harness, mode) / filename).read_text(encoding="utf-8")


def _frontmatter(text: str) -> dict:
    end = text.find("\n---\n", 4)
    return yaml.safe_load(text[4:end])


def _section(body: str, heading: str) -> str:
    """Text from the column-0 ``heading`` up to the next column-0 heading of the same or a higher level."""
    match = re.search(rf"^{re.escape(heading)}$", body, re.MULTILINE)
    assert match, f"missing column-0 heading {heading!r}"
    level = len(heading) - len(heading.lstrip("#"))
    rest = body[match.end() :]
    nxt = re.search(rf"^#{{2,{level}}} ", rest, re.MULTILINE)
    return rest[: nxt.start()] if nxt else rest


def _norm(text: str) -> str:
    return " ".join(text.split())


# --------------------------------------------------------------------------- #
# The verifier sub-agent (QS-453 AC-1, QS-455 AC-11)
# --------------------------------------------------------------------------- #


def test_verifier_registered_as_deep_subagent() -> None:
    assert _VERIFIER in render_agents.SUBAGENTS
    assert models.resolve(None, _VERIFIER) == "deep"


def test_verifier_claude_tools_are_read_only() -> None:
    fm = _frontmatter(_body("claude", f"{_VERIFIER}.md"))
    assert {t.strip() for t in fm["tools"].split(",")} == {"Read", "Grep", "Glob", "LSP"}


def test_verifier_opencode_permissions_deny_edit_and_bash() -> None:
    fm = _frontmatter(_body("opencode", f"{_VERIFIER}.md"))
    assert fm["mode"] == "subagent"
    assert fm["hidden"] is True
    assert fm["permission"]["edit"] == "deny"
    assert fm["permission"]["bash"] == {"*": "deny"}


def _verifier_example(body: str) -> dict:
    example = re.search(r"^```json\n(.*?)\n^```$", body, re.DOTALL | re.MULTILINE)
    assert example, "missing literal example object"
    return json.loads(example.group(1))


@pytest.mark.parametrize("harness", _HARNESSES)
def test_verifier_body_has_key_table_and_literal_example(harness: str) -> None:
    body = _body(harness, f"{_VERIFIER}.md")
    for row in (
        "| `mode` |",
        "| `checks[].ref` / `.status` |",
        "| `findings[].verdict` |",
        "| `findings[].evidence` |",
        "| `findings[].reproduces_when` |",
        "| `findings[].graded` |",
        "| `findings[].needs_user` |",
        "| `findings[].relation` |",
        "| `findings[].note` |",
        "| `dropped` |",
    ):
        assert row in body, row
    assert "severity_action" not in body  # derived by `add` since QS-455, never an input
    obj = _verifier_example(body)
    assert set(obj) == {"mode", "checks", "findings", "dropped"}
    assert set(obj["findings"][0]) == {
        "key",
        "source",
        "severity",
        "where",
        "title",
        "verdict",
        "evidence",
        "reproduces_when",
        "graded",
        "needs_user",
        "relation",
        "note",
    }
    assert "[[" not in body.split("\n---\n", 1)[1]


@pytest.mark.parametrize("harness", _HARNESSES)
def test_verifier_literal_example_is_accepted_by_add(harness: str) -> None:
    """The example the verifier copies from passes the ledger's own validation."""
    obj = _verifier_example(_body(harness, f"{_VERIFIER}.md"))
    snapshot = {check["ref"]: {"state": "accepted"} for check in obj["checks"]}
    review_ledger._validate(obj, snapshot, [f["key"] for f in obj["findings"]])
    assert obj["dropped"] == []


@pytest.mark.parametrize("harness", _HARNESSES)
def test_verifier_contract(harness: str) -> None:
    """AC-11: the severity grid (C-7), ``graded``, ``needs_user``, ``dropped``, and the C-11 inputs."""
    body = _body(harness, f"{_VERIFIER}.md")
    flat = _norm(body)
    # C-7 — the grid, one row per severity, in order.
    rows = re.findall(r"^ *\| `(must-fix|should-fix|nice-to-have)` \| (.+) \|$", body, re.MULTILINE)
    assert [sev for sev, _ in rows] == list(_SEVERITIES)
    grid = dict(rows)
    assert "`CONFIRMED`" in grid["must-fix"] and "normal use" in grid["must-fix"]
    assert "acceptance criterion or Contract" in grid["must-fix"]
    assert "does not claim to handle" in grid["should-fix"]
    assert "no concrete scenario" in grid["nice-to-have"]
    # QS-479 C6 — "confirmed but harmless" has a level, and the sentence is its whole definition.
    assert "or a harmless one: the user is asked before anything happens and nothing is lost" in grid["nice-to-have"]
    after_grid = flat[flat.index("| `nice-to-have` |") :][:1100]
    assert "whatever the reviewer reported" in after_grid and "before the `should-fix` row" in after_grid
    assert "following the text as written" in after_grid
    assert "is no concrete scenario" in after_grid
    # QS-479 C1 — the check round: no fan-out, and the PR description (QS-481: given in every round).
    intro = flat[: flat.index("## Input")]
    assert "`check` round" in intro and "no fan-out" in intro
    inputs = flat[flat.index("## Input") : flat.index("## What to do")]
    assert "`check` round" in inputs and "the PR description" in inputs
    assert "a fix may live there" in inputs and "Only that round gets it" not in inputs  # review fix F-002
    # QS-481 AC-2 — the PR description in every round, and a PR claim about code is not evidence.
    assert "`full`, `delta`, `check` or `coderabbit`" in inputs
    assert "A claim there that code changed is not evidence" in inputs
    assert "In a `check` round the orchestrator also pastes" not in inputs
    step1 = flat[flat.index("1. **Checks.**") : flat.index("2. **Verdicts.**")]
    assert "a quote of the PR description" in step1
    assert "| `checks[].evidence` | yes | no | `file:line`, or a quote of the PR description |" in body
    # C-9 — graded is final, in both directions.
    assert "`graded`" in flat and "both directions" in flat
    # C-11 — needs_user's three triggers.
    assert "`needs_user: true`" in flat
    for trigger in ("`[discuss]`", "`Contracts`", "acceptance criterion", "differ in observable behaviour"):
        assert trigger in flat, trigger
    # C-11 — the two new inputs.
    assert "story path" in flat
    assert "raw output" in flat and "verbatim" in flat
    # C-9 / DEC-21 — dropped.
    assert "`dropped`" in flat
    # The grid is the verifier's alone: no reviewer or implement agent renders it.
    for other in (*_REVIEWERS, "qs-implement-task", "qs-implement-setup-task"):
        assert "does not claim to handle" not in _body(harness, f"{other}.md"), other


@pytest.mark.parametrize("harness", _HARNESSES)
def test_edge_case_hunter_skips_agent_text(harness: str) -> None:
    """QS-479 D11: in a delta round the hunter reviews code and skips agent text."""
    flat = _norm(_body(harness, "qs-review-edge-case-hunter.md"))
    at = flat.index("skips agent text")
    sentence = flat[flat.rindex(". ", 0, at) : flat.index(". ", at)]
    assert "delta round" in sentence
    for path in ("`docs/`", "`scripts/qs/agent_templates/`"):
        assert path in sentence, path
    assert flat.count("skips agent text") == 1  # a full round reads agent text


# --------------------------------------------------------------------------- #
# The loop in the implement agents (AC-8)
# --------------------------------------------------------------------------- #

_LOOP_COMMANDS = (
    "review_ledger.py next-round --issue {{issue}}",
    "review_ledger.py triage --issue {{issue}}",
    "review_ledger.py set --issue {{issue}} --id <F-x> --to accepted",
    "review_ledger.py set --issue {{issue}} --id <F-x> --to rejected --by user",
    "review_ledger.py check-round --issue {{issue}}",
    "review_ledger.py add --issue {{issue}} --keys",
    "review_ledger.py cap --issue {{issue}} --decision",
    "review_ledger.py show --issue {{issue}} --format md",
    "gh pr comment {{pr_number}}",
    # QS-471: the follow-up offer of `done`.
    "review_ledger.py followups --issue {{issue}}",
    "review_ledger.py followup --issue {{issue}} --key",
)
_ACTIONS = ("review", "triage", "fix-then-review", "done", "ask-user")
_INPUT_TABLE = {
    "qs-review-blind-hunter": ("PR number", "the delta diff text, pasted"),
    "qs-review-edge-case-hunter": ("PR number + worktree", "+ `base` + the ledger exclude pathspec"),
    "qs-review-acceptance-auditor": ("PR number + story path", "—"),
    "qs-review-regression-proof": ("PR number + story path + `explained`", "—"),
    # Review fix F-006: CodeRabbit can be in a delta roster ("CodeRabbit again"), same inputs.
    "qs-review-coderabbit": (None, "the same"),
}


@pytest.mark.parametrize("mode", _MODES)
@pytest.mark.parametrize("harness", _HARNESSES)
@pytest.mark.parametrize("filename", _IMPLEMENT)
def test_loop_contract(harness: str, filename: str, mode: str) -> None:
    body = _body(harness, filename, mode)
    flat = _norm(body)
    loop = _section(body, "### 6. Review loop")

    # Every ledger command of the loop, and the PR comment.
    for command in _LOOP_COMMANDS:
        assert command in loop, command
    lane = "feature-factory" if mode == "bound" else "{{lane}}"
    assert f"review_ledger.py start-round --issue {{{{issue}}}} --head <head> --lane {lane} <flags>" in loop
    assert "<<'QS_LEDGER'" in loop and '--keys ""' in loop
    assert "[--coderabbit <ok|unavailable>] [--coderabbit-wait <N>]" in loop  # review fix F-007: optional flags

    # One section per action `next-round` can return — and nothing else decides.
    headings = re.findall(r"^#### Action `([a-z-]+)`$", loop, re.MULTILINE)
    assert headings == list(_ACTIONS)
    assert set(headings) == {"review", "triage", "fix-then-review", "done", "ask-user"}
    assert "STOP and show the JSON" in _norm(loop)

    # The flags the user's requests and the ask-user answers map to.
    for flag in ("`--force-full`", "`--coderabbit`", "`cap --decision extend`", "`cap --decision finish"):
        assert flag in _norm(loop), flag
    for reason in ("`cap`", "`unverified`", "`coderabbit`"):
        assert f"- {reason} —" in _norm(_section(loop, "#### Action `ask-user`")), reason
    assert "sleep <coderabbit_wait>" in loop

    # QS-479 AC-5 — the check round, the cap question, and the note of a follow-up.
    review = _norm(_section(loop, "#### Action `review`"))
    assert "a `check` round" in review
    spawn = review[review.index("3. **Spawn the reviewers.**") : review.index("4. **Consolidate.**")]
    assert "a `check` round" in spawn and "no reviewer" in spawn
    audit = review[review.index("**Doc-maintenance audit.**") : review.index("5. **Verify.**")]
    assert "`check` round" in audit and "skip this audit" in audit
    verify = review[review.index("5. **Verify.**") : review.index("6. **Record.**")]
    assert "a `check` round" in verify and "the PR description" in verify
    # Review fix F-002: every round gets it (QS-481) — a fix may be in the PR body in part only.
    assert "a fix may live there" in verify
    assert "When that diff is empty" not in verify and "only that round gets it" not in verify
    # QS-481 AC-1 — the PR description is pasted in every round, before the check-round paragraph.
    cmd = "gh pr view {{pr_number}} --json body --jq .body"
    no_fan_out = verify.index("In a `check` round there was no fan-out")
    assert verify.count(cmd) == 1
    assert verify.index(cmd) < no_fan_out
    assert verify.index("in every round") < no_fan_out
    assert "in every round" in verify[verify.index(cmd) :][:80]
    assert "a non-null `reason` → report it" in review
    ask = _norm(_section(loop, "#### Action `ask-user`"))
    cap = ask[ask.index("- `cap` —") : ask.index("- `unverified` —")]
    for token in ("`tally`", "`recommended` is `extend`", "stop here", '"finish (recommended)"'):
        assert token in cap, token
    assert "`recommended`" in _norm(loop[: loop.index("#### Action `review`")])
    done = _norm(_section(loop, "#### Action `done`"))
    drafts = done[done.index("3. **Print the drafts**") : done.index("4. Ask **one** question")]
    assert "its `note`" in drafts

    # One push per round: the ledger commit waits for the fix.
    triage = _section(loop, "#### Action `triage`")
    assert "no push yet" in triage
    assert "git push" not in triage
    commits = [f for f in _BASH_FENCE_RE.findall(triage) if "git commit" in f]
    assert len(commits) == 1 and 'git commit -m "QS-{{issue}}: review round <R>"' in commits[0]
    assert commits[0].count("review_ledger.json") >= 2  # add + the commit's own pathspec
    fix = _section(loop, "#### Action `fix-then-review`")
    assert "QS-{{issue}}: fix review round <R>" in _norm(fix)
    assert "git push origin {{branch}}" in fix

    # The reviewer-input table: the roster's inputs, per round mode.
    rows = {
        agent: (full.strip(), delta.strip())
        for agent, full, delta in re.findall(r"^ *\| `(qs-review-[a-z-]+)` \| (.+?) \| (.+?) \|$", loop, re.MULTILINE)
    }
    assert set(rows) == set(_INPUT_TABLE)
    for agent, (full, delta) in _INPUT_TABLE.items():
        assert rows[agent][1] == delta, agent
        if full is not None:
            assert rows[agent][0] == full, agent
    assert "`poll` or `trigger`" in rows["qs-review-coderabbit"][0]
    assert "`already_read`" in rows["qs-review-coderabbit"][0] and "`coderabbit_read`" in rows["qs-review-coderabbit"][0]
    assert "git diff --name-only <rounds[0].head>..<head>" in loop  # `explained` (C-20)
    assert "Spawn **exactly** the agents listed in `roster`" in flat
    assert f"`{_VERIFIER}` **once**" in flat
    assert "re-spawned **once**" in flat

    # The doc-maintenance audit, uncapped form.
    assert "gh pr diff {{pr_number}} --name-only" in loop
    assert "`orchestrator:doc-maintenance`" in loop

    # Resume: an open PR skips the implementation.
    resume = flat[flat.index("**Resume (QS-455).**") :][:400]
    assert "`pr_number` is not null" in resume and "review loop" in resume
    assert flat.index("**Resume (QS-455).**") < flat.index("### 1. Load context")
    assert "re-run `python scripts/qs/context.py` and capture `pr_number`" in flat

    # The hand-off is finish-task, after the loop.
    assert body.index("### 6. Review loop") < body.index("### 7. Hand off to finish-task")
    assert '--next-cmd "finish-task"' in _section(body, "### 7. Hand off to finish-task")

    # Gone: the wait before the gate, the fix-plan step, the review hand-off.
    for gone in (
        "Ready to run the quality gate?",
        "latest_review_fix",
        "fix plan",
        "### 1b.",
        "review-task",
        "verify-task",
        "existing_session_prompt",
        "stale_fix_plans",
        "story_review_fix",
    ):
        assert gone not in body, gone
    assert "[[" not in body and "[%" not in body


@pytest.mark.parametrize("filename", _IMPLEMENT)
def test_implement_agents_can_run_loop(filename: str) -> None:
    """AC-8: the implement agents hold the permissions the loop needs, on both harnesses."""
    claude = _frontmatter(_body("claude", filename))
    assert "Agent" in {t.strip() for t in claude["tools"].split(",")}
    bash = _frontmatter(_body("opencode", filename))["permission"]["bash"]
    for pattern in (
        "git merge-base*",
        "gh pr comment *",
        "python scripts/qs/*",
        "git push*",
        "git commit *",
        "gh issue list *",  # QS-471: the follow-up offer looks for an issue that already exists
    ):
        assert bash.get(pattern) == "allow", pattern
    assert bash["*"] == "ask"


@pytest.mark.parametrize("harness", _HARNESSES)
@pytest.mark.parametrize("filename", _IMPLEMENT)
def test_loop_names_every_ledger_rule_holder_not_the_rules(harness: str, filename: str) -> None:
    """DEC-4: the rules live in ``review_ledger.py``. The loop text names no bucket default, no
    roster per lane and no round arithmetic — it reads them from the JSON."""
    loop = _section(_body(harness, filename), "### 6. Review loop")
    # Only the three user buckets are named (they are what `triage` returns in `user`).
    for bucket in ("Dropped by verifier", "Blocking", "Nice-to-have"):
        assert bucket not in loop, bucket
    assert "bug-product" not in loop
    assert not re.search(r"round (?:≥|>=|≤|<=) ?\d", loop)
    # QS-479: the late-round rules and the check round are read from the JSON too.
    assert not re.search(r"[Ff]rom round \d", loop)
    assert "text-only" not in loop


@pytest.mark.parametrize("harness", _HARNESSES)
@pytest.mark.parametrize("filename", _IMPLEMENT)
def test_loop_actions_match_the_ledger(harness: str, filename: str) -> None:
    """Every action ``_next_action`` can return has its section, and no section is orphaned."""
    source = (REPO_ROOT / "scripts" / "qs" / "review_ledger.py").read_text(encoding="utf-8")
    start = source.index("def _next_action(")
    returned = set(re.findall(r'return out\("([a-z-]+)"', source[start : source.index("def _next(", start)]))
    loop = _section(_body(harness, filename), "### 6. Review loop")
    assert returned == set(re.findall(r"^#### Action `([a-z-]+)`$", loop, re.MULTILINE))
    assert list(review_ledger._BUCKET_DEFAULTS) == list(_BUCKETS)


@pytest.mark.parametrize("harness", _HARNESSES)
@pytest.mark.parametrize("filename", _IMPLEMENT)
def test_implement_git_add_excludes_ledger(harness: str, filename: str) -> None:
    """A ``git add`` that stages code paths never takes the ledger along; the loop's own
    ledger-only ``git add`` is the one line that stages it."""
    adds = [
        line.strip()
        for fence in _BASH_FENCE_RE.findall(_body(harness, filename))
        for line in fence.splitlines()
        if line.strip().startswith("git add ")
    ]
    code_adds = [line for line in adds if line != 'git add "docs/stories/QS-{{issue}}.review_ledger.json"']
    assert code_adds, "no implementation git add line"
    assert len(adds) - len(code_adds) == 1, "exactly one ledger-only git add (the loop's)"
    for line in code_adds:
        assert _LEDGER_EXCLUDE in line, line


# --------------------------------------------------------------------------- #
# Reviewers (QS-453 AC-7, QS-455 AC-11)
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize("harness", _HARNESSES)
def test_blind_hunter_is_muzzled(harness: str) -> None:
    body = _body(harness, "qs-review-blind-hunter.md")
    for gone in ("Suspicious comments", "Style/lint violations", "#### nice-to-have", "≤2 lines"):
        assert gone not in body, gone
    assert "Reproduces when:" in body


@pytest.mark.parametrize("harness", _HARNESSES)
@pytest.mark.parametrize(
    "agent", ["qs-review-edge-case-hunter", "qs-review-acceptance-auditor", "qs-review-regression-proof"]
)
def test_reviewers_render_discuss(harness: str, agent: str) -> None:
    """C-14: three reviewers may tag a finding ``[discuss]``; severity sections are unchanged."""
    body = _body(harness, f"{agent}.md")
    assert "`[discuss]`" in body
    assert "must-fix" in body and "should-fix" in body


@pytest.mark.parametrize("harness", _HARNESSES)
def test_reviewers_without_discuss(harness: str) -> None:
    """The diff-only reviewer and the CodeRabbit wrapper have no decision to raise."""
    for agent in ("qs-review-blind-hunter", "qs-review-coderabbit"):
        assert "[discuss]" not in _body(harness, f"{agent}.md"), agent


@pytest.mark.parametrize("harness", _HARNESSES)
def test_acceptance_auditor_audits_contracts(harness: str) -> None:
    flat = _norm(_body(harness, "qs-review-acceptance-auditor.md"))
    assert "`Contracts`" in flat
    assert "deviation" in flat and "must-fix" in flat


@pytest.mark.parametrize("harness", _HARNESSES)
def test_regression_proof_uses_explained_paths(harness: str) -> None:
    """C-20: the files a review fix touched come from the orchestrator, not from fix plans."""
    body = _body(harness, "qs-review-regression-proof.md")
    flat = _norm(body)
    assert "+ `explained`" in flat  # an input, passed by the orchestrator
    assert "paths passed as `explained`" in flat  # … and what audit (c) counts as explained
    assert "docs/stories/QS-<N>.review_ledger.json" in flat
    assert "story_review_fix" not in body


@pytest.mark.parametrize("harness", _HARNESSES)
def test_coderabbit_parses_coderabbit_authored_only(harness: str) -> None:
    assert "authored by CodeRabbit" in _norm(_body(harness, "qs-review-coderabbit.md"))


@pytest.mark.parametrize("harness", _HARNESSES)
def test_coderabbit_modes(harness: str) -> None:
    """C-18: ``poll`` never posts; ``trigger`` posts once; the first output line is a status."""
    body = _body(harness, "qs-review-coderabbit.md")
    flat = _norm(body)
    assert "`mode`" in flat and "`poll`" in flat and "`trigger`" in flat
    poll = flat[flat.index("**`poll`**") : flat.index("**`trigger`**")]
    assert "never post" in poll
    assert "@coderabbitai review" not in poll
    trigger = flat[flat.index("**`trigger`**") :][:500]
    assert "`@coderabbitai review`" in trigger and "once" in trigger
    assert "`CodeRabbit: ok`" in flat
    assert "`CodeRabbit: unavailable (<reason>)`" in flat
    assert "; retry in <N> min" in flat
    assert "Next included review available in <N> minutes" in flat
    # The old should-fix fallback finding is gone.
    assert "CodeRabbit unavailable" not in body
    assert "### [should-fix] CodeRabbit" not in body


@pytest.mark.parametrize("harness", _HARNESSES)
@pytest.mark.parametrize("agent", [*_REVIEWERS, _VERIFIER])
def test_review_subagents_name_the_implement_agents(harness: str, agent: str) -> None:
    """D5: the six code-review sub-agents are spawned by the implement agents now."""
    body = _body(harness, f"{agent}.md")
    for removed in _REMOVED:
        assert removed not in body, removed
    assert "story_review_fix" not in body
    assert "qs-implement-task" in body


# --------------------------------------------------------------------------- #
# Removals (C-16, AC-10)
# --------------------------------------------------------------------------- #

_G1 = (
    r"review-task|verify-task|latest_review_fix|next_review_fix_path|find_latest_review_fix"
    r"|fix[-_]plan[-_]path|existing_session_prompt|story_review_fix|stale_fix_plans"
)
_G2 = r"4 global|global four|4-reviewer|Ready to run the quality gate"
_AC10_PATHS = (
    "scripts/qs",
    ".claude/commands",
    ".claude/settings.json",
    "opencode.json",
    "docs/workflow",
    "docs/agents",
    "CLAUDE.md",
    "AGENTS.md",
)


@pytest.mark.parametrize("pattern", [_G1, _G2], ids=["G1", "G2"])
def test_removed_phases_are_gone(pattern: str) -> None:
    """AC-10: no tracked pipeline file names a removed phase, flag, helper or count."""
    tracked = subprocess.run(
        ["git", "ls-files", "-z", "--", *_AC10_PATHS], cwd=REPO_ROOT, capture_output=True, text=True, check=True
    ).stdout.split("\0")
    regex = re.compile(pattern)
    hits = []
    for rel in filter(None, tracked):
        path = REPO_ROOT / rel
        if not path.is_file():  # deleted in the working tree, not yet committed
            continue
        try:
            text = path.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            continue
        hits += [f"{rel}:{n}: {line.strip()}" for n, line in enumerate(text.splitlines(), 1) if regex.search(line)]
    assert not hits, "\n".join(hits)


@pytest.mark.parametrize("harness", _HARNESSES)
def test_removed_orchestrators_are_not_rendered(harness: str) -> None:
    rendered = {p.stem for p in agents_dir(harness).glob("*.md")}
    assert not rendered & set(_REMOVED)
    assert not set(_REMOVED) & (render_agents.ORCHESTRATORS | render_agents.LANE_AWARE | models.STEMS)
    for name in ("review-task", "verify-task"):
        assert not (REPO_ROOT / ".claude" / "commands" / f"{name}.md").exists()
        assert not (REPO_ROOT / "scripts" / "qs" / "agent_templates" / f"qs-{name}.md.j2").exists()


# --------------------------------------------------------------------------- #
# Permissions
# --------------------------------------------------------------------------- #


def test_claude_settings_allow_review_ledger() -> None:
    allow = json.loads((REPO_ROOT / ".claude" / "settings.json").read_text(encoding="utf-8"))["permissions"]["allow"]
    assert "Bash(python scripts/qs/review_ledger.py:*)" in allow
    assert "Bash(python **/scripts/qs/review_ledger.py:*)" in allow


def test_claude_settings_allow_issue_links() -> None:
    """QS-467 AC-10: the links script, and `git show` (D20 — project-wide on Claude)."""
    allow = json.loads((REPO_ROOT / ".claude" / "settings.json").read_text(encoding="utf-8"))["permissions"]["allow"]
    assert "Bash(python scripts/qs/issue_links.py:*)" in allow
    assert "Bash(python **/scripts/qs/issue_links.py:*)" in allow
    assert "Bash(git show:*)" in allow


def test_claude_settings_allow_split_task() -> None:
    """QS-472 AC-14 (C7): both forms of the split script."""
    allow = json.loads((REPO_ROOT / ".claude" / "settings.json").read_text(encoding="utf-8"))["permissions"]["allow"]
    assert "Bash(python scripts/qs/split_task.py:*)" in allow
    assert "Bash(python **/scripts/qs/split_task.py:*)" in allow


def test_paths_exist() -> None:
    assert Path(REPO_ROOT / "scripts" / "qs" / "review_ledger.py").is_file()


# --------------------------------------------------------------------------- #
# Review fixes, round 1 (QS-455 PR 456)
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize("harness", _HARNESSES)
@pytest.mark.parametrize("filename", _IMPLEMENT)
def test_fix_f001_a_fix_without_a_commit_forces_a_review(harness: str, filename: str) -> None:
    """F-001: a fix that commits nothing (a PR-body edit) must not leave ``next-round``
    answering ``fix-then-review`` forever."""
    fix = _norm(_section(_section(_body(harness, filename), "### 6. Review loop"), "#### Action `fix-then-review`"))
    clause = fix[fix.index("commits nothing") :][:400]
    # Round 2 (F-018): the dedicated flag — `--force-full` is refused while fixes are not committed.
    assert "the action `review` with `--fixed-no-commit`" in clause
    assert "PR body" in clause


@pytest.mark.parametrize("harness", _HARNESSES)
@pytest.mark.parametrize("filename", _IMPLEMENT)
def test_fix_f007_add_flag_errors_are_not_verifier_errors(harness: str, filename: str) -> None:
    """F-007: an error about ``add``'s own flags is fixed and retried — it never burns the
    verifier re-ask and the fallback."""
    loop = _norm(_section(_body(harness, filename), "### 6. Review loop"))
    flags = loop.index("names a `--coderabbit` flag")
    assert "fix the flags and run `add` again" in loop[flags:][:300]
    assert flags < loop.index("any other exit 1 on the verifier's object")


@pytest.mark.parametrize("harness", _HARNESSES)
@pytest.mark.parametrize("filename", _IMPLEMENT)
def test_fix_f011_launch_it_now_does_not_wait(harness: str, filename: str) -> None:
    """F-011: the wait belongs to the ``review`` that ``next-round`` itself answered."""
    loop = _section(_body(harness, filename), "### 6. Review loop")
    step1 = _norm(_section(loop, "#### Action `review`"))[:500]
    assert "When `next-round` itself answered `review` with a `coderabbit_wait`" in step1
    ask = _norm(_section(loop, "#### Action `ask-user`"))
    now = ask[ask.index('"launch it now"') :][:200]
    assert "with `--coderabbit`" in now and "without waiting" in now


@pytest.mark.parametrize("harness", _HARNESSES)
def test_fix_f004_f005_coderabbit_trigger_reads_before_it_posts(harness: str) -> None:
    """F-005: in ``trigger`` mode an unread review already on the PR is read, not asked again.
    F-004: a rate-limit comment older than the request does not end the wait."""
    flat = _norm(_body(harness, "qs-review-coderabbit.md"))
    assert "`already_read`" in flat
    unread = flat[flat.index("`already_read` is `no`") :][:400]
    assert "do not post" in unread and "CodeRabbit: ok" in unread
    limit = flat[flat.index("posted a rate-limit comment") :][:200]
    assert "newer than your request" in limit


@pytest.mark.parametrize("harness", _HARNESSES)
def test_fix_f008_completeness_walk_follows_the_document_template(harness: str) -> None:
    """F-008: on a diagnosis story the walk does not report sections its template does
    not define (QS-473: there is no epic document any more)."""
    flat = _norm(_body(harness, "qs-plan-concrete-planner.md"))
    walk = flat[flat.index("**Completeness**") :]
    assert "only when the document has" in walk
    assert "diagnosis story" in walk and "not a finding" in walk
    assert "epic" not in walk


# --------------------------------------------------------------------------- #
# Review fixes, round 2 (QS-455 PR 456)
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize("harness", _HARNESSES)
@pytest.mark.parametrize("filename", _IMPLEMENT)
def test_fix_f015_done_always_pushes(harness: str, filename: str) -> None:
    """F-015: ``triage`` leaves its ledger commit unpushed, so ``done`` pushes in every case —
    not only when it had a ledger change of its own to commit."""
    done = _norm(_section(_section(_body(harness, filename), "### 6. Review loop"), "#### Action `done`"))
    step1 = done[: done.index("2. **Offer the follow-ups**")]
    assert "Then `git push origin {{branch}}` in every case" in step1
    assert "then `git push origin {{branch}}`." not in step1  # the old push, inside the "if dirty" clause


@pytest.mark.parametrize("harness", _HARNESSES)
@pytest.mark.parametrize("filename", _IMPLEMENT)
def test_fix_f016_f022_a_resumed_done_runs_but_posts_its_comment_once(harness: str, filename: str) -> None:
    """F-016 then F-022 (the user's option B): a resumed session runs ``done`` in full — the
    commit and the push are idempotent — and only the PR comment is skipped, when the PR already
    carries it. No Resume exception: ``done`` may never have run (a crash after triage's commit)."""
    body = _body(harness, filename)
    flat = _norm(body)
    resume = flat[flat.index("**Resume (QS-455).**") : flat.index("**Lane (QS-332).**")]
    assert "do not run the action `done` again" not in resume
    assert "safe to run again" in resume
    done = _norm(_section(_section(body, "### 6. Review loop"), "#### Action `done`"))
    step2 = done[done.index("4. Post **one** PR comment") :]
    already = step2[step2.index("unless the PR already carries it") :][:500]
    assert "gh pr view {{pr_number}} --json comments" in step2
    assert "`Review loop: <R> round(s)`" in already
    assert step2.index("gh pr view {{pr_number}} --json comments") < step2.index("gh pr comment {{pr_number}}")


@pytest.mark.parametrize("harness", _HARNESSES)
@pytest.mark.parametrize("filename", _IMPLEMENT)
def test_fix_f017_f018_f019_start_round_answers_are_named(harness: str, filename: str) -> None:
    """Every new ``start-round`` exit has a named way out — never the catch-all STOP for a
    state the loop itself can produce."""
    loop = _norm(_section(_body(harness, filename), "### 6. Review loop"))
    assert '"is recorded but not committed"' in loop
    unfixed = loop[loop.index('"has accepted findings that are not fixed yet"') :][:300]
    assert "`fix-then-review`" in unfixed
    assert "`--fixed-no-commit`" in loop
    assert "redoing it" in loop


def test_start_round_errors_named_in_the_loop_exist_in_the_ledger() -> None:
    source = (REPO_ROOT / "scripts" / "qs" / "review_ledger.py").read_text(encoding="utf-8")
    for phrase in (
        "is recorded but not committed",
        "has accepted findings that are not fixed yet",
        "committed unfinished",
        "recovery decisions are not committed yet",
    ):
        assert phrase in source, phrase


# --------------------------------------------------------------------------- #
# QS-471 — the implement agents file their follow-ups as linked issues
# --------------------------------------------------------------------------- #


def _done(harness: str, filename: str, mode: str = "unbound") -> str:
    return _section(_section(_body(harness, filename, mode), "### 6. Review loop"), "#### Action `done`")


@pytest.mark.parametrize("mode", _MODES)
@pytest.mark.parametrize("harness", _HARNESSES)
@pytest.mark.parametrize("filename", _IMPLEMENT)
def test_done_offers_followups(harness: str, filename: str, mode: str) -> None:
    """AC-4: the C5 ``done`` — push, offer, file, comment, hand off, in that order."""
    raw = _done(harness, filename, mode)
    done = _norm(raw)
    steps = [
        done.index(f"{n}. {head}")
        for n, head in enumerate(
            (
                "If `git status --porcelain` lists the ledger",
                "**Offer the follow-ups**",
                "**File** every `pending` record",
                "Post **one** PR comment",
                "Hand off to `finish-task`",
            ),
            start=1,
        )
    ]
    assert steps == sorted(steps)
    offer = done[steps[1] : steps[2]]
    file_ = done[steps[2] : steps[3]]
    # Step 1 pushes in every case, before the question (D6).
    assert "`git push origin {{branch}}` in every case" in done[: steps[1]]
    # Step 2 — the offer.
    assert "review_ledger.py followups --issue {{issue}}" in offer
    for why in ("`late-should-fix`", "`unfixed-at-stop`", "`discovery`"):
        assert why in offer, why
    pending = offer[offer.index("is `pending` and not `stale`") :][:200]
    assert "not asked again" in pending and "step 3" in pending
    assert "`malformed`" in offer and "information only" in offer
    assert "you recommend, you never decide" in offer
    assert "gh issue list --state open --search" in offer
    for token in (
        "Follow-up of QS-{{issue}}",
        "`## Why this exists`",
        "`## Scope`",
        "`## Done when`",
        "Never write the links block",
        "`target`",
        "`context.py`",
        "`kind:bug`",
    ):
        assert token in offer, token
    # QS-473: no `Refs` ban and no `scale:*` label any more.
    assert "Refs #" not in offer and "scale:" not in offer
    assert '"file the <k> (recommended)" / "not yet"' in offer
    assert '"confirm the drops (recommended)" / "not yet"' in offer
    assert "**one** question" in offer
    assert "review_ledger.py followup --issue {{issue}} --key <K> --outcome" in offer
    for outcome in ("`pending`", "`not-yet`", "`dropped`"):
        assert outcome in offer, outcome
    assert '`--also ""`' in offer and "'\\''" in offer
    assert "QS-{{issue}}: follow-ups" in offer and "no push yet" in offer
    # Step 3 — filing.
    assert "Run `followups` again" in file_
    assert "print it — no question" in file_
    assert "'\"<title>\" in:title'" in file_
    assert "issue_links.py add --issue <X> --parent {{issue}}" in file_
    assert "create_issue.py --title '<title>' --labels '<labels>' --parent {{issue}}" in file_
    assert "<<'QS_BODY'" in raw
    assert "never its exit code alone" in file_
    for exit_ in ("exit 0 or exit 3", "adopted issue", "exit 1", "exit 2"):
        assert exit_ in file_, exit_
    assert "--outcome filed --number <X>" in file_ and "--outcome failed --reason" in file_
    assert "`git push origin {{branch}}` when steps 2–3 committed anything" in file_
    # Step 4 — the posted-comment check stays before the comment.
    comment = done[steps[3] :]
    assert comment.index("gh pr view {{pr_number}} --json comments") < comment.index("gh pr comment {{pr_number}}")
    # No column-0 heading inside the loop (``_section`` cuts there).
    loop = _section(_body(harness, filename, mode), "### 6. Review loop")
    headings = re.findall(r"^#{1,4} .*$", loop, re.MULTILINE)
    assert headings == [f"#### Action `{a}`" for a in _ACTIONS] + ["#### On the user's request"]


@pytest.mark.parametrize("harness", _HARNESSES)
@pytest.mark.parametrize("filename", _IMPLEMENT)
def test_done_comment_lists_filed_followups(harness: str, filename: str) -> None:
    """AC-5: the comment's follow-up line is C6; the stop note comes from ``closed``."""
    done = _norm(_done(harness, filename))
    comment = done[done.index("4. Post **one** PR comment") :]
    assert (
        "Follow-ups: <keys → #X, … | none>; not filed: <keys (not yet | dropped: <reason> | failed: <reason>), … | none>."
        in comment
    )
    assert "`F-017+D-1 → #X`" in comment
    assert "`recorded`" in comment and "`closed`" in comment
    assert "Follow-ups (should-fix found from round 3 on, not fixed)" not in done
    assert "the IDs left `accepted`" not in done
    assert "The follow-ups are the findings `triage` put in" not in done


@pytest.mark.parametrize("harness", _HARNESSES)
@pytest.mark.parametrize("filename", _IMPLEMENT)
def test_implement_records_discoveries(harness: str, filename: str) -> None:
    """AC-6: a discovery is a C3 entry, written with the code and checked by ``followups``."""
    body = _body(harness, filename)
    step2 = "### 2. TDD implementation (dev-env)" if "setup" in filename else "### 2. TDD implementation"
    fix = _section(_section(body, "### 6. Review loop"), "#### Action `fix-then-review`")
    for where in (_section(body, step2), fix):
        flat = _norm(where)
        for token in ("Found during implementation", "D-<n>", "review_ledger.py followups"):
            assert token in flat, token
        assert "Blocked by #{{issue}} | Free" in flat
        assert "`malformed`" in flat
    # In fix-then-review, the paragraph comes before the fix is committed.
    assert _norm(fix).index("Found during implementation") < _norm(fix).index("Commit the fix")


@pytest.mark.parametrize("harness", _HARNESSES)
@pytest.mark.parametrize("filename", _IMPLEMENT)
def test_implement_resume_and_rule_on_followups(harness: str, filename: str) -> None:
    """AC-4: the Resume paragraph and the hard rule of both implement agents."""
    flat = _norm(_body(harness, filename))
    resume = flat[flat.index("**Resume (QS-455).**") : flat.index("**Lane (QS-332).**")]
    assert "files the `pending` ones without asking again" in resume
    assert "offers the follow-ups" in resume
    rules = _norm(_section(_body(harness, filename), "## Hard rules"))
    assert "never file an issue without the user's yes" in rules
    assert "the pre-sort recommends, it never decides a finding" in rules


def test_docs_describe_done_followups() -> None:
    """AC-9: the workflow docs describe the offer."""
    docs = REPO_ROOT / "docs" / "workflow"
    review = _norm((docs / "adversarial-review.md").read_text(encoding="utf-8"))
    row = review[review.index("| `done` |") :][:600]
    assert "follow-up offer" in row
    assert "offered as a linked issue at the end of the loop" in review
    assert "listed as a follow-up in the PR comment" not in review
    protocols = _norm((docs / "phase-protocols.md").read_text(encoding="utf-8"))
    done = protocols[protocols.index("- `done` —") :][:500]
    assert "follow-up offer" in done
    assert "may file follow-up issues through `create_issue.py`, only on the user's yes" in protocols
    overview = (docs / "overview.md").read_text(encoding="utf-8")
    impl = [line for line in overview.splitlines() if line.strip().startswith("impl[")]
    assert len(impl) == 1 and "follow-up offer" in impl[0]  # review fix F-019: the implement node
    bug = _norm((docs / "lanes" / "bug-product.md").read_text(encoding="utf-8"))
    assert "unrelated work found on the way is a discovery" in bug


@pytest.mark.parametrize("harness", _HARNESSES)
@pytest.mark.parametrize("filename", _IMPLEMENT)
def test_fix_f007_f008_f010_done_filing_guards(harness: str, filename: str) -> None:
    """Review fixes of PR 478: F-010 an uncommitted story stops the offer; F-008 only one exact-title match is
    adopted; F-007 the second ledger commit runs once, and only when the ledger is dirty."""
    done = _norm(_done(harness, filename))
    offer = done[done.index("2. **Offer the follow-ups**") : done.index("3. **File** every `pending` record")]
    dirty = offer[: offer.index("review_ledger.py followups --issue {{issue}}")]
    assert "lists anything besides the ledger" in dirty and "STOP" in dirty
    file_ = done[done.index("3. **File** every `pending` record") : done.index("4. Post **one** PR comment")]
    assert "Exactly one found → adopt" in file_
    several = file_[file_.index("Several found") :][:300]
    assert "--outcome failed" in several and "tell the user" in several
    last = file_[file_.index("4. Once every `pending` record is done") :]
    assert "if `git status --porcelain` lists the ledger" in last


@pytest.mark.parametrize("harness", _HARNESSES)
@pytest.mark.parametrize("filename", _IMPLEMENT)
def test_fix_f007_f014_f018_done_round_2(harness: str, filename: str) -> None:
    """Review fixes of PR 478, round 2: F-007 step 2.6 commits only a dirty ledger; F-014 a closed loop is
    reviewed again after the commit; F-018 a discovery-only target is `product` or `factory`."""
    done = _norm(_done(harness, filename))
    offer = done[done.index("2. **Offer the follow-ups**") : done.index("3. **File** every `pending` record")]
    step26 = offer[offer.index("6. If `git status --porcelain` lists the ledger") :]
    assert "commit it alone" in step26
    dirty = offer[: offer.index("review_ledger.py followups --issue {{issue}}")]
    closed = dirty[dirty.index("closed") :][:300]
    assert "the action `review` with `--force-full`" in closed
    assert "`product` or `factory`, by where the work lands" in offer
    assert "main discovery's area" not in offer


@pytest.mark.parametrize("harness", _HARNESSES)
@pytest.mark.parametrize("filename", _IMPLEMENT)
def test_fix_f021_f022_done_round_3(harness: str, filename: str) -> None:
    """Review fixes of PR 478, round 3: F-021 the forced round after a stop is an ordinary review;
    F-022 the pre-sort never groups discoveries that land in different areas."""
    done = _norm(_done(harness, filename))
    offer = done[done.index("2. **Offer the follow-ups**") : done.index("3. **File** every `pending` record")]
    dirty = offer[: offer.index("review_ledger.py followups --issue {{issue}}")]
    assert "an ordinary review round" in dirty and "may ask the round cap again" in dirty
    assert "never group items that land in different areas" in offer  # F-023: findings too
    assert "a finding lands in the task's own `target`" in offer
    regroup = offer[offer.index("may regroup items that have no record yet") :][:300]
    assert "across areas is refused" in regroup  # F-025: the user's regroup too
    refused = offer[offer.index("across areas is refused") :][:700]  # F-027: the rest of that answer
    assert "the answer's other overrides still apply" in refused
    assert "separate drafts" in refused and "ask the one question again for those items only" in refused
    assert "only the items from the other area are pulled out" in refused  # F-029
    assert "counts as reopening it" in refused  # F-030

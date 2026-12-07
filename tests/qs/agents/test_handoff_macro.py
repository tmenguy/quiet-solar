"""QS-372 — the handoff is written once (``_macros.md.j2::handoff``) and the
implement variant is routed by the declared target (``implement_routing``).

- AC2: every Claude handoff site prints the launcher's ``handoff_text``
  verbatim, passes the right ``--next-cmd``, and carries the generated
  "Before running" sentence; the GUI prose no longer lives in the agents.
- AC3: every OpenCode handoff site carries the canonical auto-execute
  contract, clause by clause and in order.
- AC4: create-plan routes the implement variant from ``target`` and STOPs
  with a stable message when it is unusable.
- AC5: no path-list routing phrase survives in any rendered orchestrator
  (unbound + bound renders, both harnesses) or in ``.claude/commands``.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest

from tests.qs.agents._rendered import REPO_ROOT, agents_dir

import render_agents  # type: ignore[import-not-found]  # isort: skip

_HARNESSES = ("claude", "opencode")

# The closed list of handoff sites, in file order: the ``--next-cmd`` each
# passes. QS-455: the implement phases hand off to finish-task (the review
# loop runs inside them); the review / verify orchestrators and the fix-plan
# handoff variant (``fix_plan`` / ``rerun``) are gone.
_SITES: dict[str, list[str]] = {
    "qs-create-plan.md": ["{{NEXT_PHASE}}"],
    "qs-diagnose-task.md": ["{{NEXT_PHASE}}"],
    "qs-implement-task.md": ["finish-task"],
    "qs-implement-setup-task.md": ["finish-task"],
}

_VERBATIM = "`handoff_text` **verbatim**"
_BEFORE_RUNNING = "**Before running** — substitute"
_NEXT_CMD_RE = re.compile(r'--next-cmd "([^"]+)"')
_BASH_FENCE_RE = re.compile(r"^```bash\n(.*?)\n^```$", re.DOTALL | re.MULTILINE)


def _norm(text: str) -> str:
    return " ".join(text.split())


def _body(harness: str, filename: str, mode: str = "unbound") -> str:
    return (agents_dir(harness, mode) / filename).read_text(encoding="utf-8")


def _paragraphs(body: str) -> list[str]:
    return re.split(r"\n[ \t]*\n", body)


def _before_running(body: str) -> list[str]:
    return [p for p in _paragraphs(body) if p.startswith(_BEFORE_RUNNING)]


# --------------------------------------------------------------------------- #
# AC2
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize("filename", sorted(_SITES))
def test_claude_sites_print_handoff_text_verbatim(filename: str) -> None:
    """One "print ``handoff_text`` verbatim" instruction per handoff site."""
    body = _body("claude", filename)
    assert body.count(_VERBATIM) == len(_SITES[filename])


@pytest.mark.parametrize("harness", _HARNESSES)
@pytest.mark.parametrize("filename", sorted(_SITES))
def test_sites_pass_the_expected_next_cmd(harness: str, filename: str) -> None:
    """Each site's ``--next-cmd`` matches §3, and every callsite fence is at column 0."""
    body = _body(harness, filename)
    fences = [f for f in _BASH_FENCE_RE.findall(body) if "scripts/qs/next_step.py" in f]
    got = [m for f in fences for m in _NEXT_CMD_RE.findall(f)]
    assert got == _SITES[filename]
    # No indented (list-nested) next_step.py invocation left behind.
    indented = [
        line for line in body.splitlines()
        if "python scripts/qs/next_step.py" in line and line[:1].isspace()
    ]
    assert not indented, f"{filename}: indented next_step.py callsite(s): {indented}"


@pytest.mark.parametrize("harness", _HARNESSES)
@pytest.mark.parametrize("filename", sorted(_SITES))
def test_sites_carry_the_generated_before_running_sentence(
    harness: str, filename: str,
) -> None:
    """The macro-generated sentence names every placeholder of its site."""
    paras = _before_running(_body(harness, filename))
    assert len(paras) == len(_SITES[filename])
    for para, next_cmd in zip(paras, _SITES[filename], strict=True):
        text = _norm(para)
        for placeholder in ("{{worktree}}", "{{issue}}", "{{title}}"):
            assert f"`{placeholder}`" in text
        for placeholder in ("{{fix_plan_path}}", "{{pr_number}}"):
            assert f"`{placeholder}`" not in text
        clause = f"substitute `{next_cmd}` with the value you resolved above"
        assert (clause in text) is next_cmd.startswith("{{"), text


@pytest.mark.parametrize("filename", sorted(_SITES))
def test_claude_sites_carry_no_gui_prose(filename: str) -> None:
    """The GUI block and its stale-pin rule now live in ``launchers/claude.py``."""
    body = _body("claude", filename)
    assert "[Claude Code GUI]" not in body
    assert "On `false` the worktree may still carry" not in _norm(body)


@pytest.mark.parametrize("filename", sorted(_SITES))
def test_claude_sites_stop_on_launcher_error(filename: str) -> None:
    """AC6 (4) + S1: a non-zero exit, no JSON, an ``error`` key, or a missing
    ``handoff_text`` all make the Claude agent STOP (OpenCode parity)."""
    text = _norm(_body("claude", filename))
    expected = (
        "If the command exits non-zero or prints no JSON, if the JSON "
        "contains an `error` key, or if it has no `handoff_text`, STOP and "
        "print the raw output verbatim."
    )
    assert text.count(expected) == len(_SITES[filename])
    # S1: the error-key STOP is still semantically present at every site.
    assert text.count("contains an `error` key") == len(_SITES[filename])
    # S1: every Claude site carries the ``handoff_text``-missing STOP.
    assert text.count("or if it has no `handoff_text`, STOP") == len(_SITES[filename])


@pytest.mark.parametrize("harness", _HARNESSES)
@pytest.mark.parametrize("filename", sorted(_SITES))
def test_no_site_carries_the_fix_plan_variant(harness: str, filename: str) -> None:
    """QS-455: no site passes a fix plan, pastes a prompt into a running session, or asks for a re-run."""
    body = _body(harness, filename)
    for gone in (
        "--fix-plan-path",
        "--pr-number",
        "existing_session_prompt",
        "Already running an implementation session?",
        "to verify.",
    ):
        assert gone not in body, gone


@pytest.mark.parametrize("filename", ["qs-implement-task.md", "qs-implement-setup-task.md"])
def test_implement_agents_capture_worktree(filename: str) -> None:
    """The generated sentence names ``{{worktree}}``, so the implement agents must capture it."""
    for harness in _HARNESSES:
        paras = [p for p in _paragraphs(_body(harness, filename)) if p.startswith("Capture `issue`")]
        assert len(paras) == 1
        assert "`worktree`" in paras[0]
        assert "`pr_number`" in _norm(paras[0]) and "`lane`" in _norm(paras[0])
        assert "`target`" in _norm(paras[0])  # QS-471: the follow-up labels take the task's target


# --------------------------------------------------------------------------- #
# AC3
# --------------------------------------------------------------------------- #

_FAILURE_MODES = (
    "``agent_file_missing``",
    "``agent_file_unreadable``",
    "``agent_file_empty``",
    "``worktree_invalid``",
    "``fallback_cli``",
    "``fallback_unavailable``",
    "``session_orphaned``",
)
_SECTION_END = "``scripts/qs/spawn_session.py``)."


def _opencode_sections(filename: str) -> list[str]:
    """Slice each OpenCode handoff section: "Before running" → the failure-mode list."""
    body = _body("opencode", filename)
    starts = [m.start() for m in re.finditer(re.escape(_BEFORE_RUNNING), body)]
    sections = []
    for start in starts:
        end = body.index(_SECTION_END, start) + len(_SECTION_END)
        sections.append(body[start:end])
    return sections


def _clauses(next_cmd: str) -> list[str]:
    return [
        _BEFORE_RUNNING,
        "--harness opencode",
        "Parse the JSON output of ``next_step.py``.",
        "**If `next_step.py` exits non-zero or prints no JSON, or its JSON "
        "has no `new_context`**, STOP",
        "**If the `next_step.py` JSON contains an `error` key**, STOP",
        "Otherwise capture the ``new_context`` string",
        "**Run `new_context` via the Bash tool**",
        "python scripts/qs/spawn_session.py --agent qs-<phase>",
        "Do NOT extract only the prompt",
        "Do NOT strip ``--agent qs-<phase>``",
        "POST /session/<id>/prompt_async",
        "**If the Bash tool returns an error before producing any JSON output**",
        "The success contract is **binary**:",
        '``status == "session_created"``',
        "equals `qs-` followed by the phase name passed to `--next-cmd` "
        f"(here: `qs-{next_cmd}`)",
        f"[OK] Next phase session created: qs-{next_cmd}",
        "(visible in the OpenCode session list on the left)",
        "**Anything else**",
        *_FAILURE_MODES,
        _SECTION_END,
    ]


@pytest.mark.parametrize("filename", sorted(_SITES))
def test_opencode_sites_carry_the_contract_in_order(filename: str) -> None:
    """Every §2 OpenCode clause appears, in order, in each handoff section."""
    sections = _opencode_sections(filename)
    assert len(sections) == len(_SITES[filename])
    for section, site in zip(sections, _SITES[filename], strict=True):
        text = _norm(section)
        pos = 0
        for clause in _clauses(site):
            found = text.find(_norm(clause), pos)
            assert found >= 0, f"{filename} site {site}: missing/out of order: {clause!r}"
            pos = found + 1


@pytest.mark.parametrize("filename", sorted(_SITES))
def test_opencode_banner_lines_are_indented_inside_the_report(filename: str) -> None:
    """``[OK]`` banner lines sit inside the list-item report (2-space indent)."""
    body = _body("opencode", filename)
    ok_lines = [line for line in body.splitlines() if "[OK]" in line]
    for line in ok_lines:
        if line.lstrip().startswith("[OK]"):
            assert line.startswith("  [OK]"), line


@pytest.mark.parametrize("filename", sorted(_SITES))
def test_opencode_lsp_section_survives(filename: str) -> None:
    """The OpenCode LSP section is present once, outside any handoff section."""
    body = _body("opencode", filename)
    assert body.count("## Code intelligence (LSP)") == 1
    last_end = body.rindex(_SECTION_END)
    assert body.index("## Code intelligence (LSP)") > last_end


# --------------------------------------------------------------------------- #
# AC4
# --------------------------------------------------------------------------- #

_STOP_PREFIX = "Cannot pick the implement variant:"


@pytest.mark.parametrize("harness", _HARNESSES)
@pytest.mark.parametrize(("filename", "var"), [("qs-create-plan.md", "NEXT_PHASE")])
def test_implement_variant_routes_by_declared_target(
    harness: str, filename: str, var: str,
) -> None:
    raw = _body(harness, filename)
    text = _norm(raw)
    assert "Route by the **declared target** (QS-321" in text
    assert "re-run `python scripts/qs/context.py`" in text
    assert f"`factory` → `{var} = implement-setup-task`" in text
    assert f"`product` → `{var} = implement-task`" in text
    # S1 (#03): the gh-lookup-failure STOP is checked FIRST, before the
    # label STOP, and carries the stable prefix.
    # N1 (#04): the message blames context.py / gh (not the issue lookup alone).
    lookup_stop = (
        f"{_STOP_PREFIX} the context.py / gh lookup failed — retry, or tell me "
        "which variant to run."
    )
    assert lookup_stop in text
    # N1 (#04): if issue is null, say so instead of suggesting a retry.
    assert (
        "(If `issue` is null — the branch carries no `QS_<N>` issue number — "
        "say so instead of suggesting a retry.)"
    ) in text
    # S1 (#04): the lookup STOP defers routing/wait to the wait paragraph.
    assert (
        "Do **not** print the label message or commands below; then wait for "
        "the user as described in the last paragraph."
    ) in text
    # S2: the label STOP message literal (still carrying the stable prefix).
    label_stop = (
        f"{_STOP_PREFIX} issue #{{{{issue}}}} has no single target:* label. "
        "Label it with exactly one of target:factory or target:product "
        "(see the commands below), or tell me which variant to run."
    )
    assert label_stop in text
    # S1 (#03): the lookup-failure STOP precedes the label STOP.
    assert text.index(lookup_stop) < text.index(label_stop)
    # S1 (#03): the "degraded gh lookup" wording no longer routes into the
    # label STOP.
    assert "or a degraded `gh` lookup" not in text
    # N1 (#03): the reader is told to substitute the issue number.
    assert (
        "(substitute `{{issue}}` with the issue number from `context.py` in "
        "the messages and commands below)"
    ) in text
    # M1: the agent prints the commands to the user but must not run them —
    # picking a label itself is the QS-321-forbidden inference.
    assert "Do NOT run any of them yourself" in text
    assert "Then apply exactly one" not in text
    # S2/M1: two separate, concrete, runnable add-label commands, each in its
    # own bash fence — copying one fence never applies both labels.
    assert "gh issue edit {{issue}} --add-label target:factory" in text
    assert "gh issue edit {{issue}} --add-label target:product" in text
    assert " or target:product)" not in text
    add_fences = [f for f in _BASH_FENCE_RE.findall(raw) if "--add-label" in f]
    assert len(add_fences) == 2
    for fence in add_fences:
        assert not ("target:factory" in fence and "target:product" in fence)
    # M1: both --remove-label remedies are concrete labels; the non-pasteable
    # `target:<wrong>` placeholder (a shell redirect) is gone.
    assert "gh issue edit {{issue}} --remove-label target:factory" in text
    assert "gh issue edit {{issue}} --remove-label target:product" in text
    assert "target:<wrong>" not in text
    # M1: a hard context.py failure (non-zero exit / no JSON) is now covered.
    assert "If `context.py` exits non-zero / prints no JSON" in text
    assert "the `gh` lookup" in text
    # N2 (#03) + S2 (#04): the wait loop accepts slash-prefixed variants and
    # the factory/product aliases, and assigns the bare name (drops any `/`).
    assert (
        "if they name `implement-task` / `implement-setup-task` (with or "
        "without a leading `/`), or `factory` / `product` (map `factory` → "
        "`implement-setup-task`, `product` → `implement-task`), use it "
        "(assign the bare name — drop any leading `/`); any other answer → "
        "ask again"
    ) in text
    # S1 (#04): the wait loop covers both STOPs and an explicit "retry".
    assert (
        "After printing (either STOP), wait for the user: if they say to "
        "retry or report adding a label, re-run `context.py` and route again"
    ) in text
    # Bare phase names only — never a slash-form assignment.
    assert f"`{var} = /implement" not in text


# --------------------------------------------------------------------------- #
# AC5
# --------------------------------------------------------------------------- #

_PATH_ROUTING_PHRASES = (
    "If **all** are in",
    "if all touched files are in",
    "If **every** touched file is under",
    "chosen by file scope",
    "chosen by the file scope",
    "based on the file paths in its task breakdown",
    "Inspect the file paths your task breakdown will touch",
)

# ``_rendered`` has put ``scripts/qs`` on ``sys.path``.
_ORCHESTRATOR_FILES = sorted(f"{stem}.md" for stem in render_agents.ORCHESTRATORS)


def test_orchestrator_file_list_is_populated() -> None:
    # QS-455: the review and verify phases are gone; QS-473: so is
    # decompose-epic — 7 orchestrators.
    assert len(_ORCHESTRATOR_FILES) == 7


@pytest.mark.parametrize("mode", ["unbound", "bound"])
@pytest.mark.parametrize("harness", _HARNESSES)
@pytest.mark.parametrize("filename", _ORCHESTRATOR_FILES)
def test_no_path_list_routing_in_rendered_orchestrators(
    mode: str, harness: str, filename: str,
) -> None:
    text = _norm(_body(harness, filename, mode))
    hits = [p for p in _PATH_ROUTING_PHRASES if p in text]
    assert not hits, f"{harness}/{mode}/{filename}: path-list routing phrase(s) {hits}"


@pytest.mark.parametrize(
    "command", sorted((REPO_ROOT / ".claude" / "commands").glob("*.md")), ids=lambda p: p.name,
)
def test_no_path_list_routing_in_slash_commands(command: Path) -> None:
    text = _norm(command.read_text(encoding="utf-8"))
    hits = [p for p in _PATH_ROUTING_PHRASES if p in text]
    assert not hits, f"{command.name}: path-list routing phrase(s) {hits}"

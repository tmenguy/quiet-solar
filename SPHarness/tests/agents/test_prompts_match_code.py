"""Cross-checks between the prompts and the code they drive.

A prompt may be reworded freely; what it names must exist. Each test here
compares the rendered agents against the scripts, never against a
sentence written in the test. The tests that also read this
installation's slash commands or files are in
``test_prompts_match_code_project.py`` (QS-547 D6).
"""

from __future__ import annotations

import inspect
import json
import re

import pytest

from SPHarness.tests.agents._rendered import agents_dir, collapsed, section

import review_ledger  # type: ignore[import-not-found]  # isort: skip
import targets  # type: ignore[import-not-found]  # isort: skip

IMPLEMENT_AGENTS = ("sph-implement-task", "sph-implement-setup-task")
VERIFIER = "sph-review-finding-verifier"

# A repository path written out in full. A placeholder (`<lane>`, `{{issue}}`)
# stops the match before its extension, so only concrete paths are checked.
_PATH_RE = re.compile(r"(?<![\w./-])((?:SPHarness|scripts|docs)/[\w./-]+\.(?:py|sh|md))(?!\.?\w)")
# A script call and the rest of its command, up to the end of the line or of the command.
_CALL_RE = re.compile(r"SPHarness/scripts/(\w+)\.py((?:\\\n|[^\n`|;&)#])*)")
_FLAG_RE = re.compile(r"(?<![\w-])--[a-z][a-z0-9-]*")
# The paths an implement agent commits: the one ``git add`` line of its step 4.
_STAGING_RE = re.compile(r"^git add (.*?) ':\(exclude\)", re.MULTILINE)


@pytest.mark.parametrize("stem", IMPLEMENT_AGENTS)
def test_implement_agents_name_every_action_of_the_review_loop(stem: str) -> None:
    """Whatever ``review_ledger.py next-round`` can answer, the agent that runs the loop knows."""
    actions = set(re.findall(r'return out\("([a-z-]+)"', inspect.getsource(review_ledger._next_action)))
    assert actions, "no action found: the scan is broken"
    text = (agents_dir() / f"{stem}.md").read_text(encoding="utf-8")
    assert not {action for action in actions if f"`{action}`" not in text}


def test_verifier_example_is_accepted_by_the_ledger() -> None:
    """The JSON object the verifier is told to copy passes ``review_ledger.py add``'s validation."""
    text = (agents_dir() / f"{VERIFIER}.md").read_text(encoding="utf-8")
    example = re.search(r"^```json\n(.*?)\n^```$", text, re.DOTALL | re.MULTILINE)
    assert example, "the verifier prompt has no JSON example"
    obj = json.loads(example.group(1))
    snapshot = {check["ref"]: {"state": "accepted"} for check in obj["checks"]}
    review_ledger._validate(obj, snapshot, [finding["key"] for finding in obj["findings"]])


def test_every_rostered_reviewer_is_a_rendered_agent() -> None:
    stems = {
        stem
        for bug in (False, True)
        for mode in ("full", "delta")
        for n in (1, 2, 3)
        for stem in review_ledger._roster(bug, mode, n)
    }
    assert stems, "no reviewer found: the scan is broken"
    assert not sorted(stem for stem in stems if not (agents_dir() / f"{stem}.md").is_file())


@pytest.mark.parametrize("stem", IMPLEMENT_AGENTS)
def test_implement_agents_pass_create_pr_only_the_flags_it_accepts(stem: str) -> None:
    """QS-572 AC-4: every flag the agent passes to ``create_pr.py`` is one of its parser's."""
    import create_pr  # type: ignore[import-not-found]

    accepted = {opt for action in create_pr.build_parser()._actions for opt in action.option_strings}
    text = (agents_dir() / f"{stem}.md").read_text(encoding="utf-8")
    calls = [rest for script, rest in _CALL_RE.findall(text) if script == "create_pr"]
    assert calls, "no create_pr.py call found: the scan is broken"
    passed = {flag for rest in calls for flag in _FLAG_RE.findall(rest)}
    assert passed and not sorted(passed - accepted)


def test_verifier_names_every_scenario_exempt_reviewer() -> None:
    """Step 3 of the verifier (grading) names every reviewer ``add`` lets go without a scenario."""
    text = (agents_dir() / f"{VERIFIER}.md").read_text(encoding="utf-8")
    grade = section(text, "3. **Grade.**", "4. **Decisions")
    assert not sorted(name for name in review_ledger.SCENARIO_EXEMPT if f"`{name}`" not in grade)


@pytest.mark.parametrize("stem", IMPLEMENT_AGENTS)
def test_implement_agents_name_every_scenario_exempt_reviewer(stem: str) -> None:
    """The consolidation step gives a merged entry the exempt reviewer's name as ``source``."""
    text = (agents_dir() / f"{stem}.md").read_text(encoding="utf-8")
    consolidate = section(text, "3. **Consolidate.**", "4. **Verify.**")
    assert not sorted(name for name in review_ledger.SCENARIO_EXEMPT if f"`{name}`" not in consolidate)


def test_verifier_judges_every_evidence_line_of_the_fit_auditor() -> None:
    """Every evidence line the fit auditor may write has its row in step 2 of the verifier."""
    fit = (agents_dir() / "sph-review-fit-auditor.md").read_text(encoding="utf-8")
    labels = re.findall(r"^\| `([A-Z][a-z]+(?: [a-z]+)?):", fit, re.MULTILINE)
    assert len(labels) == 6, labels
    text = (agents_dir() / f"{VERIFIER}.md").read_text(encoding="utf-8")
    verdicts = section(text, "2. **Verdicts.**", "3. **Grade.**")
    assert not [label for label in labels if f"`{label}:`" not in verdicts]


PLANNERS = ("sph-create-plan", "sph-diagnose-task")
FINISH_OFFERERS = (*IMPLEMENT_AGENTS, "sph-diagnose-task")


def test_the_planners_can_launch_the_implement_phase() -> None:
    """QS-466 AC-11, QS-523 AC-9: FINALIZE calls next_step.py with --launch, without asking; the user may opt out."""
    from launchers.phases import PHASE_WORD  # type: ignore[import-not-found]

    for stem in PLANNERS:
        text = (agents_dir() / f"{stem}.md").read_text(encoding="utf-8")
        calls = [rest for script, rest in _CALL_RE.findall(text) if script == "next_step"]
        assert calls, stem
        assert all("--launch" in _FLAG_RE.findall(rest) for rest in calls), stem
        assert f"Start the {PHASE_WORD['implement-task']} session?" not in text, stem
        handoff = " ".join(text[text.index("### Commit and hand off") :].split())
        assert "start the next phase" in handoff, stem


@pytest.mark.parametrize("stem", FINISH_OFFERERS)
def test_the_finish_statuses_are_known_to_its_callers(stem: str) -> None:
    """QS-466 AC-21: every status finish_task.py ends a sub-agent's run on is acted on by the caller."""
    import finish_task  # type: ignore[import-not-found]

    final = set(finish_task.EXIT_CODES) - {"waiting"}
    assert final == {"done", "question", "blocked", "error"}
    text = (agents_dir() / f"{stem}.md").read_text(encoding="utf-8")
    for status in final:
        assert f"- **`{status}`**" in text, (stem, status)
    for key in ("`answers`", "`run`", "`close_session`", "Close this session?"):
        assert key in text, (stem, key)


def test_the_finish_states_its_answer_format() -> None:
    """QS-466 AC-21: sph-finish-task, run as a sub-agent, ends with the JSON object in one fenced block."""
    text = (agents_dir() / "sph-finish-task.md").read_text(encoding="utf-8")
    assert "## Run as a sub-agent" in text
    assert "fenced `json` block" in text
    assert "Never\nask the user" in text or "Never ask the user" in text


def _staged_paths(stem: str) -> list[str]:
    """The paths of the one ``git add`` line of an implement agent."""
    text = (agents_dir() / f"{stem}.md").read_text(encoding="utf-8")
    lines = _STAGING_RE.findall(text)
    assert len(lines) == 1, f"{stem}: expected one staging line, found {lines}"
    return lines[0].split()


def test_the_product_implement_agent_stages_every_product_tree() -> None:
    """QS-487 AC-1: the product agent stages product or neutral paths, and every product tree of ``targets.py``."""
    staged = _staged_paths("sph-implement-task")
    assert not [path for path in staged if targets.classify(path) not in ("product", "neutral")]
    missing = [
        prefix
        for prefix in targets._PRODUCT_PREFIXES
        if not any(path.startswith(prefix) or prefix.startswith(path) for path in staged)
    ]
    assert not missing, f"product trees not staged by sph-implement-task: {missing}"


def test_the_product_implement_agent_may_edit_what_it_stages() -> None:
    """QS-487 AC-2: every product tree the product agent stages is in its edit scope."""
    text = (agents_dir() / "sph-implement-task.md").read_text(encoding="utf-8")
    scope = section(text, "**Edit scope.**", "**Docs.**")
    staged = [path for path in _staged_paths("sph-implement-task") if targets.classify(path) == "product"]
    assert staged, "no product path staged: the scan is broken"
    assert not [path for path in staged if f"`{path}`" not in scope]


def test_the_factory_implement_agent_keeps_docs() -> None:
    """QS-487 AC-3: the factory agent still stages ``docs/`` and still may edit it."""
    assert "docs/" in _staged_paths("sph-implement-setup-task")
    text = (agents_dir() / "sph-implement-setup-task.md").read_text(encoding="utf-8")
    assert "`docs/`" in section(text, "**Edit scope.**", "**Discoveries.**")


def test_the_setup_agent_passes_the_base_through() -> None:
    """QS-540 AC-10: ``--base`` reaches the script, and the one question names the base."""
    text = (agents_dir() / "sph-setup-task.md").read_text(encoding="utf-8")
    calls = [rest for script, rest in _CALL_RE.findall(text) if script == "setup_task"]
    assert any("--base" in _FLAG_RE.findall(rest) for rest in calls)
    assert "on base `<base>`" in section(text, "## 2. Ask once", "## 3. Run the setup")


@pytest.mark.parametrize("stem", IMPLEMENT_AGENTS)
def test_fix_then_finish_never_opens_a_round(stem: str) -> None:
    """QS-572 review F-005: a factory task's last fix that leaves no commit goes straight to ``cap --decision fixed``:
    ``start-round`` would refuse the round ``--fixed-no-commit`` asks for."""
    text = collapsed((agents_dir() / f"{stem}.md").read_text(encoding="utf-8"))
    finish = text[text.index("Action `fix-then-finish`") :]
    finish = finish[: finish.index("--decision fixed")]
    assert "no commit" in finish and "`--fixed-no-commit`" in finish

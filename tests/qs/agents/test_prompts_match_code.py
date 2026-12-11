"""Cross-checks between the prompts and the code they drive.

A prompt may be reworded freely; what it names must exist. Each test here
compares the rendered agents or the slash commands against the scripts,
never against a sentence written in the test.
"""

from __future__ import annotations

import inspect
import json
import re

import pytest

from tests.qs.agents._rendered import REPO_ROOT, agents_dir, section

import review_ledger  # type: ignore[import-not-found]  # isort: skip
import targets  # type: ignore[import-not-found]  # isort: skip

IMPLEMENT_AGENTS = ("qs-implement-task", "qs-implement-setup-task")
VERIFIER = "qs-review-finding-verifier"

# A repository path written out in full. A placeholder (`<lane>`, `{{issue}}`)
# stops the match before its extension, so only concrete paths are checked.
_PATH_RE = re.compile(r"(?<![\w./-])((?:scripts|docs)/[\w./-]+\.(?:py|sh|md))(?!\.?\w)")
# A script call and the rest of its command, up to the end of the line or of the command.
_CALL_RE = re.compile(r"scripts/qs/(\w+)\.py((?:\\\n|[^\n`|;&)#])*)")
_FLAG_RE = re.compile(r"(?<![\w-])--[a-z][a-z0-9-]*")
# The paths an implement agent commits: the one ``git add`` line of its step 4.
_STAGING_RE = re.compile(r"^git add (.*?) ':\(exclude\)", re.MULTILINE)


def _prompts() -> dict[str, str]:
    """Every rendered agent and every slash command, by name."""
    texts = {path.name: path.read_text(encoding="utf-8") for path in sorted(agents_dir().glob("*.md"))}
    for path in sorted((REPO_ROOT / ".claude" / "commands").glob("*.md")):
        texts[f"commands/{path.name}"] = path.read_text(encoding="utf-8")
    return texts


def test_paths_named_in_the_prompts_exist() -> None:
    missing = sorted(
        f"{name}: {path}"
        for name, text in _prompts().items()
        for path in _PATH_RE.findall(text)
        if not (REPO_ROOT / path).exists()
    )
    assert not missing, "\n".join(missing)


def test_flags_passed_to_the_scripts_exist() -> None:
    """A flag written after ``scripts/qs/<name>.py`` is one that script defines."""
    unknown = set()
    checked = 0
    for name, text in _prompts().items():
        for script, rest in _CALL_RE.findall(text):
            path = REPO_ROOT / "scripts" / "qs" / f"{script}.py"
            if not path.is_file():
                continue  # reported by the test above
            source = path.read_text(encoding="utf-8")
            for flag in _FLAG_RE.findall(rest):
                checked += 1
                if f'"{flag}"' not in source:
                    unknown.add(f"{name}: {script}.py {flag}")
    assert checked, "no script call found: the scan is broken"
    assert not unknown, "\n".join(sorted(unknown))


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
    stems = {stem for bug in (False, True) for mode in ("full", "delta") for stem in review_ledger._roster(bug, mode)}
    assert stems, "no reviewer found: the scan is broken"
    assert not sorted(stem for stem in stems if not (agents_dir() / f"{stem}.md").is_file())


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
    fit = (agents_dir() / "qs-review-fit-auditor.md").read_text(encoding="utf-8")
    labels = re.findall(r"^\| `([A-Z][a-z]+(?: [a-z]+)?):", fit, re.MULTILINE)
    assert len(labels) == 6, labels
    text = (agents_dir() / f"{VERIFIER}.md").read_text(encoding="utf-8")
    verdicts = section(text, "2. **Verdicts.**", "3. **Grade.**")
    assert not [label for label in labels if f"`{label}:`" not in verdicts]


PLANNERS = ("qs-create-plan", "qs-diagnose-task")
FINISH_OFFERERS = (*IMPLEMENT_AGENTS, "qs-diagnose-task")
CLOSE_ASKERS = (*(f"{stem}.md" for stem in (*FINISH_OFFERERS, "qs-finish-task")), "commands/finish-task.md")


def _close_askers() -> dict[str, str]:
    """The prompts that ask "Close this session?", whitespace-collapsed, by name."""
    prompts = _prompts()
    return {name: " ".join(prompts[name].split()) for name in CLOSE_ASKERS}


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


def test_the_finish_is_offered_not_handed_off() -> None:
    """QS-466 AC-11: no prompt hands off to finish-task with next_step.py; the finish runs as a sub-agent."""
    handing_off = sorted(name for name, text in _prompts().items() if re.search(r'--next-cmd\s+"?/?finish-task', text))
    assert not handing_off, handing_off
    for stem in FINISH_OFFERERS:
        text = (agents_dir() / f"{stem}.md").read_text(encoding="utf-8")
        assert "Finish the task?" in text, stem
        assert "`qs-finish-task`" in text, stem
        assert "scripts/qs/finish_task.py" in text, stem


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
    """QS-466 AC-21: qs-finish-task, run as a sub-agent, ends with the JSON object in one fenced block."""
    text = (agents_dir() / "qs-finish-task.md").read_text(encoding="utf-8")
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
    staged = _staged_paths("qs-implement-task")
    assert not [path for path in staged if targets.classify(path) not in ("product", "neutral")]
    missing = [
        prefix
        for prefix in targets._PRODUCT_PREFIXES
        if not any(path.startswith(prefix) or prefix.startswith(path) for path in staged)
    ]
    assert not missing, f"product trees not staged by qs-implement-task: {missing}"


def test_the_product_implement_agent_may_edit_what_it_stages() -> None:
    """QS-487 AC-2: every product tree the product agent stages is in its edit scope."""
    text = (agents_dir() / "qs-implement-task.md").read_text(encoding="utf-8")
    scope = section(text, "**Edit scope.**", "**Docs.**")
    staged = [path for path in _staged_paths("qs-implement-task") if targets.classify(path) == "product"]
    assert staged, "no product path staged: the scan is broken"
    assert not [path for path in staged if f"`{path}`" not in scope]


def test_the_factory_implement_agent_keeps_docs() -> None:
    """QS-487 AC-3: the factory agent still stages ``docs/`` and still may edit it."""
    assert "docs/" in _staged_paths("qs-implement-setup-task")
    text = (agents_dir() / "qs-implement-setup-task.md").read_text(encoding="utf-8")
    assert "`docs/`" in section(text, "**Edit scope.**", "**Discoveries.**")


def test_keep_it_open_says_when_the_session_goes() -> None:
    """QS-498 AC-24: where "Close this session?" is asked, "Keep it open" prints the sentence of the finish's case."""
    import finish_task  # type: ignore[import-not-found]

    assert set(finish_task.KEPT_OPEN) == {"removed", "kept"}
    for name, text in _close_askers().items():
        assert "Close this session?" in text, name
        for sentence in finish_task.KEPT_OPEN.values():
            assert sentence in text, (name, sentence)


def test_the_session_resets_its_shell_before_the_close() -> None:
    """QS-536 AC-1, AC-2: the shell reset comes before "Close this session?", and no prompt runs the close twice."""
    import finish_task  # type: ignore[import-not-found]

    reset = " ".join(finish_task.SHELL_RESET.split())
    for name, text in _close_askers().items():
        assert reset in text, name
        assert text.index(reset) < text.index("Close this session?"), name
        for retry in ("run `close_session` again", "run it again, unchanged", "twice if the first Bash command"):
            assert retry not in text, (name, retry)


def test_the_setup_agent_passes_the_base_through() -> None:
    """QS-540 AC-10: ``--base`` reaches the script, and the one question names the base."""
    text = (agents_dir() / "qs-setup-task.md").read_text(encoding="utf-8")
    calls = [rest for script, rest in _CALL_RE.findall(text) if script == "setup_task"]
    assert any("--base" in _FLAG_RE.findall(rest) for rest in calls)
    assert "on base `<base>`" in section(text, "## 2. Ask once", "## 3. Run the setup")

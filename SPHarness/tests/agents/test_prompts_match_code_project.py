"""Cross-checks between the prompts and the code they drive, slash commands included.

Split from ``test_prompts_match_code.py`` (QS-547 D6): these tests read
this installation's ``.claude/commands`` or check paths against its tree.
"""

from __future__ import annotations

import re

import pytest

from SPHarness.tests._paths import HARNESS_SCRIPTS, PROJECT_ROOT
from SPHarness.tests.agents._rendered import agents_dir, section
from SPHarness.tests.agents.test_prompts_match_code import _CALL_RE, _FLAG_RE, _PATH_RE, FINISH_OFFERERS

pytestmark = pytest.mark.project_check


def _prompts() -> dict[str, str]:
    """Every rendered agent and every slash command of the harness, by name."""
    texts = {path.name: path.read_text(encoding="utf-8") for path in sorted(agents_dir().glob("*.md"))}
    for path in sorted((PROJECT_ROOT / ".claude" / "commands").glob("sph-*.md")):
        texts[f"commands/{path.name}"] = path.read_text(encoding="utf-8")
    return texts


def test_paths_named_in_the_prompts_exist() -> None:
    named = {(name, path) for name, text in _prompts().items() for path in _PATH_RE.findall(text)}
    assert [path for _, path in named if path.startswith("SPHarness/")], "no path found: the scan is broken"
    missing = sorted(f"{name}: {path}" for name, path in named if not (PROJECT_ROOT / path).exists())
    assert not missing, "\n".join(missing)


def test_flags_passed_to_the_scripts_exist() -> None:
    """A flag written after ``SPHarness/scripts/<name>.py`` is one that script defines."""
    unknown = set()
    checked = 0
    for name, text in _prompts().items():
        for script, rest in _CALL_RE.findall(text):
            path = HARNESS_SCRIPTS / f"{script}.py"
            if not path.is_file():
                continue  # reported by the test above
            source = path.read_text(encoding="utf-8")
            for flag in _FLAG_RE.findall(rest):
                checked += 1
                if f'"{flag}"' not in source:
                    unknown.add(f"{name}: {script}.py {flag}")
    assert checked, "no script call found: the scan is broken"
    assert not unknown, "\n".join(sorted(unknown))


CLOSERS = (*(f"{stem}.md" for stem in FINISH_OFFERERS), "commands/sph-finish-task.md")


def _one_line(name: str) -> str:
    """The prompt ``name``, whitespace-collapsed."""
    return " ".join(_prompts()[name].split())


def test_the_finish_is_offered_not_handed_off() -> None:
    """QS-466 AC-11: no prompt hands off to finish-task with next_step.py; the finish runs as a sub-agent."""
    handing_off = sorted(name for name, text in _prompts().items() if re.search(r'--next-cmd\s+"?/?finish-task', text))
    assert not handing_off, handing_off
    for stem in FINISH_OFFERERS:
        text = (agents_dir() / f"{stem}.md").read_text(encoding="utf-8")
        assert "Finish the task?" in text, stem
        assert "`sph-finish-task`" in text, stem
        assert "SPHarness/scripts/finish_task.py" in text, stem


def test_no_prompt_asks_to_close_the_session() -> None:
    """QS-614 AC-7: the question has one sensible answer; the session closes itself, or stays open."""
    asking = [name for name, text in _prompts().items() if re.search(r"close this session\?|keep it open", text, re.I)]
    assert not asking, asking


@pytest.mark.parametrize("name", CLOSERS)
def test_the_session_resets_its_shell_then_closes_itself(name: str) -> None:
    """QS-536 AC-1, AC-2, QS-614 AC-7: the report, the shell reset, then the close when there is a command for it;
    no prompt runs the close twice."""
    import finish_task  # type: ignore[import-not-found]

    text = _one_line(name)
    reset = " ".join(finish_task.SHELL_RESET.split())
    assert reset in text
    done = text[text.index(reset) + len(reset) :]
    assert done.startswith(" Then, when `close_session` is not `null`, run it, without asking; when it is `null`, stop")
    for retry in ("run `close_session` again", "run it again, unchanged", "twice if the first Bash command"):
        assert retry not in text, retry


def test_the_finish_agent_never_closes_a_session() -> None:
    """QS-614 AC-7, D14: a sub-agent leaves the reset and the close to the session that spawned it; run by hand, it
    resets its shell and stops."""
    import finish_task  # type: ignore[import-not-found]

    raw = _prompts()["sph-finish-task.md"]
    reset = " ".join(finish_task.SHELL_RESET.split())
    sub_agent = " ".join(section(raw, "## Run as a sub-agent", "## The loop").split())
    assert "however you were spawned" in sub_agent
    assert "never run the shell reset nor `close_session`" in sub_agent
    assert reset not in sub_agent
    loop = " ".join(section(raw, "## The loop", "## Merge anyway").split())
    assert f"{reset} Then stop: you never run `close_session`" in loop

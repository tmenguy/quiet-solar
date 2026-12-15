"""Cross-checks between the prompts and the code they drive, slash commands included.

Split from ``test_prompts_match_code.py`` (QS-547 D6): these tests read
this installation's ``.claude/commands`` or check paths against its tree.
"""

from __future__ import annotations

import re

import pytest

from SPHarness.tests._paths import HARNESS_SCRIPTS, PROJECT_ROOT
from SPHarness.tests.agents._rendered import agents_dir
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


CLOSE_ASKERS = (*(f"{stem}.md" for stem in (*FINISH_OFFERERS, "sph-finish-task")), "commands/sph-finish-task.md")


def _close_askers() -> dict[str, str]:
    """The prompts that ask "Close this session?", whitespace-collapsed, by name."""
    prompts = _prompts()
    return {name: " ".join(prompts[name].split()) for name in CLOSE_ASKERS}


def test_the_finish_is_offered_not_handed_off() -> None:
    """QS-466 AC-11: no prompt hands off to finish-task with next_step.py; the finish runs as a sub-agent."""
    handing_off = sorted(name for name, text in _prompts().items() if re.search(r'--next-cmd\s+"?/?finish-task', text))
    assert not handing_off, handing_off
    for stem in FINISH_OFFERERS:
        text = (agents_dir() / f"{stem}.md").read_text(encoding="utf-8")
        assert "Finish the task?" in text, stem
        assert "`sph-finish-task`" in text, stem
        assert "SPHarness/scripts/finish_task.py" in text, stem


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
        # The ask is the last mention: QS-596's routine-question list names it earlier.
        assert text.index(reset) < text.rindex("Close this session?"), name
        for retry in ("run `close_session` again", "run it again, unchanged", "twice if the first Bash command"):
            assert retry not in text, (name, retry)

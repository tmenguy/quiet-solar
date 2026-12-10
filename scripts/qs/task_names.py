"""Every task name of the pipeline, built from the project's prefix (QS-519).

A task is GitHub issue ``#<N>``; its names come from the prefix of the
project, ``QS`` here: the branch and worktree directory ``QS_<N>``, the
reference ``QS-<N>`` of its story, ledger and plan-review files, of its
commit subjects and of its openings, the session name
``QS_<N> <phase word> <short name>`` and the sessions record
``QS_<N>.json``. This module is the only one that writes the prefix:
every script, the worktree script and the agent templates take their names
from :func:`names`, and the guard tests of ``tests/qs/test_task_names.py``
keep it so.

The reverse — the issue from a branch, a directory or a session name —
never raises: a name that is not a task's gives ``None``. The number is
ASCII digits only.

Standard library only, and no sibling import: every script, both
launchers and the per-command session guard import it.
"""

from __future__ import annotations

import re

PROJECT_PREFIX = "QS"
STORY_DIR = "docs/stories"
REVIEW_DIR = ".qs/review"


def _number(text: str) -> int | None:
    """``int(text)``, or ``None`` for a number ``int()`` refuses (too many digits)."""
    try:
        return int(text)
    except ValueError:
        return None


class TaskNames:
    """The task names of a project whose prefix is ``prefix``; immutable.

    An ``issue`` is a number, or a placeholder such as ``"<N>"``: the names
    are then the forms a message or a template writes. The prefix is not
    validated here; it is escaped in the patterns. A plain class, not a
    dataclass: the session guard imports this module on every shell command.
    """

    __slots__ = ("_prefix",)

    def __init__(self, prefix: str) -> None:
        object.__setattr__(self, "_prefix", prefix)

    def __setattr__(self, name: str, value: object) -> None:
        raise AttributeError(f"TaskNames is immutable: cannot set {name}")

    @property
    def prefix(self) -> str:
        """The project's prefix."""
        return self._prefix

    # -- built ---------------------------------------------------------------

    def branch(self, issue: int | str) -> str:
        """The task branch, also the name of its worktree directory: ``QS_<N>``."""
        return f"{self.prefix}_{issue}"

    def ref(self, issue: int | str) -> str:
        """The task's reference: ``QS-<N>``."""
        return f"{self.prefix}-{issue}"

    def story_path(self, issue: int | str) -> str:
        """The story, relative to the repository: ``docs/stories/QS-<N>.story.md``."""
        return f"{STORY_DIR}/{self.ref(issue)}.story.md"

    def ledger_path(self, issue: int | str) -> str:
        """The review ledger: ``docs/stories/QS-<N>.review_ledger.json``."""
        return f"{STORY_DIR}/{self.ref(issue)}.review_ledger.json"

    def plan_review_path(self, issue: int | str) -> str:
        """The plan-review record: ``docs/stories/QS-<N>.plan-review.md``."""
        return f"{STORY_DIR}/{self.ref(issue)}.plan-review.md"

    def review_dir(self, issue: int | str) -> str:
        """The code review's working directory: ``.qs/review/QS-<N>``."""
        return f"{REVIEW_DIR}/{self.ref(issue)}"

    def subject(self, issue: int | str, text: str) -> str:
        """A commit subject or a PR title: ``QS-<N>: <text>``."""
        return f"{self.ref(issue)}: {text}"

    def session_name(self, issue: int | str, phase_word: str, short_name: str) -> str:
        """A session's name: ``QS_<N> <phase word> <short name>``."""
        return f"{self.branch(issue)} {phase_word} {short_name}"

    def sessions_record(self, issue: int | str) -> str:
        """The file name of the task's sessions record: ``QS_<N>.json``."""
        return f"{self.branch(issue)}.json"

    def slice_opening(self, k: int | str, issue: int | str) -> str:
        """The opening of a slice's issue: ``Slice <k> of QS-<N>``."""
        return f"Slice {k} of {self.ref(issue)}"

    def followup_opening(self, issue: int | str) -> str:
        """The opening of a follow-up's issue: ``Follow-up of QS-<N>``."""
        return f"Follow-up of {self.ref(issue)}"

    def branch_glob(self) -> str:
        """The glob of the task branches: ``QS_*``."""
        return f"{self.prefix}_*"

    # -- read back -----------------------------------------------------------

    def issue_from_branch(self, name: str) -> int | None:
        """The issue of the task branch ``name``, matched in full, or ``None``."""
        match = re.fullmatch(rf"{re.escape(self._prefix)}_([0-9]+)", name)
        return None if match is None else _number(match.group(1))

    def issue_from_dir(self, name: str) -> int | None:
        """The issue of the worktree directory named ``name``, or ``None``."""
        return self.issue_from_branch(name)

    def parse_session(self, name: str) -> tuple[int, str] | None:
        """``(issue, phase word)`` of a session name, matched from its start, or ``None``.

        The branch name, a space, a word without spaces, then a space or the
        end of the name; any text may follow.
        """
        match = re.match(rf"{re.escape(self._prefix)}_([0-9]+) (\S+)(?: |$)", name)
        if match is None:
            return None
        issue = _number(match.group(1))
        return None if issue is None else (issue, match.group(2))


def names() -> TaskNames:
    """The task names of this project."""
    return TaskNames(PROJECT_PREFIX)

"""Every task name of the pipeline, built from the project's prefix (QS-519, QS-521).

A task is GitHub issue ``#<N>``; its names come from the prefix of the
project, the required setting ``project_prefix`` of the tracked
``.sph/settings.json`` of its main checkout: the branch and worktree directory ``<prefix>_<N>``, the
reference ``<prefix>-<N>`` of its story, ledger and plan-review files, of its
commit subjects and of its openings, the session name
``<prefix>_<N> <phase word> <short name>`` and the sessions record
``<prefix>_<N>.json``. This module is the only one that builds a name from
the prefix: every script, the worktree script and the agent templates take
their names from :func:`names`, and the guard tests of ``SPHarness/tests/test_task_names.py``
keep it so.

The reverse — the issue from a branch, a directory or a session name —
never raises: a name that is not a task's gives ``None``. The number is
ASCII digits only.

:func:`names` raises ``project_settings.SettingsError`` and never exits;
only a script's ``main`` calls :func:`require_names`, which stops the
script with exit 2 (the guard ``test_only_a_main_stops`` keeps it so).

Standard library only. ``project_settings`` is its one sibling import,
inside :func:`names` and :func:`require_names`: every script, both
launchers and the per-command session guard import this module, which
stays light to load.
"""

from __future__ import annotations

import os
import re

STORY_DIR = "docs/stories"
REVIEW_DIR = ".sph/review"

# The branch or worktree directory of a task under some prefix; project_settings checks a prefix the same way.
_TASK_DIR_SHAPE = re.compile(r"[A-Za-z][A-Za-z0-9]{0,15}_[0-9]+")

# The process's project: the names the first call of names() that returned gave.
_project: TaskNames | None = None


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

    __slots__ = ("prefix",)
    prefix: str

    def __init__(self, prefix: str) -> None:
        object.__setattr__(self, "prefix", prefix)

    def __setattr__(self, name: str, value: object) -> None:
        raise AttributeError(f"TaskNames is immutable: cannot set {name}")

    # -- built ---------------------------------------------------------------

    def branch(self, issue: int | str) -> str:
        """The task branch, also the name of its worktree directory: ``<prefix>_<N>``."""
        return f"{self.prefix}_{issue}"

    def ref(self, issue: int | str) -> str:
        """The task's reference: ``<prefix>-<N>``."""
        return f"{self.prefix}-{issue}"

    def story_path(self, issue: int | str) -> str:
        """The story, relative to the repository: ``docs/stories/<prefix>-<N>.story.md``."""
        return f"{STORY_DIR}/{self.ref(issue)}.story.md"

    def ledger_path(self, issue: int | str) -> str:
        """The review ledger: ``docs/stories/<prefix>-<N>.review_ledger.json``."""
        return f"{STORY_DIR}/{self.ref(issue)}.review_ledger.json"

    def plan_review_path(self, issue: int | str) -> str:
        """The plan-review record: ``docs/stories/<prefix>-<N>.plan-review.md``."""
        return f"{STORY_DIR}/{self.ref(issue)}.plan-review.md"

    def review_dir(self, issue: int | str) -> str:
        """The code review's working directory: ``.sph/review/<prefix>-<N>``."""
        return f"{REVIEW_DIR}/{self.ref(issue)}"

    def subject(self, issue: int | str, text: str) -> str:
        """A commit subject or a PR title: ``<prefix>-<N>: <text>``."""
        return f"{self.ref(issue)}: {text}"

    def session_name(self, issue: int | str, phase_word: str, short_name: str) -> str:
        """A session's name: ``<prefix>_<N> <phase word> <short name>``."""
        return f"{self.branch(issue)} {phase_word} {short_name}"

    def sessions_record(self, issue: int | str) -> str:
        """The file name of the task's sessions record: ``<prefix>_<N>.json``."""
        return f"{self.branch(issue)}.json"

    def slice_opening(self, k: int | str, issue: int | str) -> str:
        """The opening of a slice's issue: ``Slice <k> of <prefix>-<N>``."""
        return f"Slice {k} of {self.ref(issue)}"

    def followup_opening(self, issue: int | str) -> str:
        """The opening of a follow-up's issue: ``Follow-up of <prefix>-<N>``."""
        return f"Follow-up of {self.ref(issue)}"

    def branch_glob(self) -> str:
        """The glob of the task branches: ``<prefix>_*``."""
        return f"{self.prefix}_*"

    # -- the prefix in a text (the guard of SPHarness/tests/test_task_names.py, project_traces.py) ---------------

    def prefix_in(self, text: str) -> str | None:
        """The prefix as ``text`` writes it where no ASCII letter or digit touches it, in any ASCII case (the
        Kelvin sign is no ``k``); ``None`` when ``text`` holds no such prefix. A term of the project that holds
        one would count its occurrences twice (``project_settings.project_terms``)."""
        found = re.search(rf"(?<![A-Za-z0-9]){re.escape(self.prefix)}(?![A-Za-z0-9])", text, re.IGNORECASE | re.ASCII)
        return None if found is None else found.group(0)

    def standalone_prefix(self) -> re.Pattern[str]:
        """The prefix, case-sensitive, that no ASCII letter or digit touches: not inside ``<prefix>DataHandler``."""
        return re.compile(rf"(?<![A-Za-z0-9]){re.escape(self.prefix)}(?![A-Za-z0-9])")

    def past_task_reference(self) -> re.Pattern[str]:
        """A past task cited in its reference form ``<prefix>-<digits>``, delimited on both sides; no flag.

        Before it: the start of the text, whitespace, ``(``, a quote or a
        backtick. After it: the end of the text, whitespace,
        ``, ; ) ' "``, a backtick, a ``:`` that whitespace or the end
        follows, the Jinja-comment close ``#}``, or a ``.`` that one of
        those (not ``#}``) follows. Anything else on either side makes it
        part of a name or a path: ``review_<prefix>-17``,
        ``<prefix>-17:main``, ``<prefix>-17.story.md``.
        """
        return re.compile(rf"""(?<![^\s('"`]){re.escape(self.prefix)}-[0-9]+(?=\.?(?:$|[\s,;)'"`]|:(?=\s|$))|#\}})""")

    # -- read back -----------------------------------------------------------

    def issue_from_branch(self, name: str) -> int | None:
        """The issue of the task branch ``name``, matched in full, or ``None``."""
        match = re.fullmatch(rf"{re.escape(self.prefix)}_([0-9]+)", name)
        return None if match is None else _number(match.group(1))

    def issue_from_dir(self, name: str) -> int | None:
        """The issue of the worktree directory named ``name``, or ``None``."""
        return self.issue_from_branch(name)

    def parse_session(self, name: str) -> tuple[int, str] | None:
        """``(issue, phase word)`` of a session name, matched from its start, or ``None``.

        The branch name, a space, a word without spaces, then a space or the
        end of the name; any text may follow.
        """
        match = re.match(rf"{re.escape(self.prefix)}_([0-9]+) (\S+)(?: |$)", name)
        if match is None:
            return None
        issue = _number(match.group(1))
        return None if issue is None else (issue, match.group(2))


def names(where: str | os.PathLike[str] | None = None, *, main: str | os.PathLike[str] | None = None) -> TaskNames:
    """The task names of a project; raises ``project_settings.SettingsError``, never exits.

    ``main`` given, it is the main checkout itself and no git command runs;
    ``where`` given, the main checkout of the repository it is in. With
    neither, the process's project: the names the first call of the
    process that returned gave, whatever its arguments; before one
    returned, the repository of the current directory. A directory that
    does not exist (the current one included, before the process's
    project is set) raises ``project_settings.DirectoryNotFound``; one that
    git places in no repository raises too, with no file read. The prefix is
    the one the main checkout's settings give, and raises when they give
    none. A call that raised sets nothing.
    """
    global _project  # noqa: PLW0603 - one project per process
    if where is None and main is None and _project is not None:
        return _project
    import project_settings  # type: ignore[import-not-found]  # noqa: PLC0415 - keep the import of this module light

    if main is not None:
        root: str | os.PathLike[str] = _existing(main)
    else:
        if where is None:
            try:
                where = os.getcwd()
            except FileNotFoundError:
                raise project_settings.DirectoryNotFound("the current directory no longer exists") from None
        placed = project_settings.main_checkout_of(_existing(where))
        if placed is None:
            raise project_settings.SettingsError(
                f"{os.path.abspath(where)}: in no git repository: the prefix of the task names is read from a "
                "repository's settings"
            )
        root = placed
    found = TaskNames(project_settings.project_prefix(root))
    if _project is None:
        _project = found
    return found


def _existing(directory: str | os.PathLike[str]) -> str:
    """``directory`` (``""`` is ``"."``, as for :class:`pathlib.Path`), or ``DirectoryNotFound`` naming it when
    nothing exists there; an existing path that is not a directory is left to git, which places it nowhere."""
    import project_settings  # type: ignore[import-not-found]  # noqa: PLC0415 - already loaded by names()

    path = os.fspath(directory) or "."
    if not os.path.exists(path):
        raise project_settings.DirectoryNotFound(f"{path}: directory not found")
    return path


def stop_fields(exc: Exception) -> dict[str, str]:
    """The ``error`` and ``detail`` of the stop for the ``project_settings.SettingsError`` ``exc``."""
    import project_settings  # type: ignore[import-not-found]  # noqa: PLC0415

    error = "directory not found" if isinstance(exc, project_settings.DirectoryNotFound) else "bad project settings"
    return {"error": error, "detail": str(exc)}


def require_names(
    where: str | os.PathLike[str] | None = None, *, main: str | os.PathLike[str] | None = None
) -> TaskNames:
    """:func:`names`; on a ``SettingsError``, print the stop and exit 2. Only a script's ``main`` calls it.

    The stop is ``{"error": "bad project settings", "detail": <message>}``
    on stdout (``"directory not found"`` for a ``DirectoryNotFound``), as
    ``utils.output_json`` prints it, and ``error: <error>: <message>`` on
    stderr.
    """
    import project_settings  # type: ignore[import-not-found]  # noqa: PLC0415

    try:
        return names(where, main=main)
    except project_settings.SettingsError as exc:
        raise stop(exc) from None


def stop(exc: Exception) -> SystemExit:
    """Print the stop of the ``project_settings.SettingsError`` ``exc``; return the exit 2 for the caller to
    raise. Only a script's ``main`` path reaches it (``require_names``, ``task_base.require_setting``,
    and ``project_traces.main`` and ``release.main``, which return its ``.code``).

    ``{"error", "detail"}`` (:func:`stop_fields`) on stdout, as
    ``utils.output_json`` prints it, and ``error: <error>: <detail>`` on
    stderr.
    """
    return stop_with(**stop_fields(exc))


def stop_with(error: str, detail: str) -> SystemExit:
    """Print the stop ``{"error": error, "detail": detail}`` on stdout, as ``utils.output_json`` prints it, and
    ``error: <error>: <detail>`` on stderr; return the exit 2 for the caller to raise. :func:`stop`'s shape, for
    a script's own errors (``project_traces.main``)."""
    import json  # noqa: PLC0415
    import sys  # noqa: PLC0415

    print(json.dumps({"error": error, "detail": detail}, indent=2))  # utils imports this module
    print(f"error: {error}: {detail}", file=sys.stderr)
    return SystemExit(2)


def is_task_dir_shape(name: str) -> bool:
    """``name`` could be the branch or the worktree directory of a task under some prefix; reads nothing."""
    return _TASK_DIR_SHAPE.fullmatch(name) is not None

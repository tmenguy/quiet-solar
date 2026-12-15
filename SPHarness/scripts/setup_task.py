#!/usr/bin/env python3
"""Set a task up: issue, branch, worktree, agents, and the next phase's session.

Usage::

    python SPHarness/scripts/setup_task.py <issue_number> [--title "..."]
    python SPHarness/scripts/setup_task.py --new --title "..." --body-file F --labels kind:K,target:T
    python SPHarness/scripts/setup_task.py --auto
        [--short-name "two or three words"] [--no-worktree] [--next-cmd "/create-plan"] [--despite-blockers]
        [--base <branch>]

The issue is an existing one, a new one (``--new``: the body is read
from ``--body-file``, the labels must declare the lane), or the one
``what_next.py`` picks (``--auto``). The next phase follows the lane:
``diagnose-task`` for ``bug-product``, ``create-plan`` for every other
lane, unless ``--next-cmd`` names one.

An unknown ``--next-cmd`` is refused before any ``gh`` or git call.
With a worktree, the project settings (``.sph/settings.json``, QS-514) are
read and the worktrees directory checked next, before any issue, branch
or worktree is created. The project's prefix (QS-521) is read from the
main checkout's tracked file by every setup: with a worktree, just before
the worktrees directory is checked; without one, for ``--new`` before the
issue is filed, and for an existing issue after the lane and blocker
checks, before ``git fetch``. A tracked file that cannot give the prefix,
or the key ``project_prefix`` in the local file, stops every setup there
with exit 2 (``bad project settings``). Otherwise bad settings never stop
a branch-only setup (``--no-worktree``): it does not check the worktrees
directory, and its sweep falls back on the default one. A setup that
needs a worktree reads the setting ``worktree_step`` (QS-579) right after
the worktrees directory, with the same stop; it hands the step to
``worktree-setup.sh``, which runs it in a new or rebuilt worktree. A
branch-only setup does not read it. The worktree is
``<prefix>_<N>`` in the
directory the settings give, unless git already lists one for branch
``<prefix>_<N>`` in a directory of that name: that one is kept, wherever it is,
while it holds its ``.git`` (QS-517: one deleted, or recreated without it,
is rebuilt in the settings' directory, ``worktree-setup.sh`` clearing its
registration).
Whether the directory the worktree is in, or will be created in, can be
created is checked on that directory only (QS-518): with ``--new`` on the
settings directory, before the issue is filed; otherwise right after git
is asked for the listed worktree, still before anything is created, on
the kept worktree's parent when there is one, since the script may
rebuild it there.
The task's base branch (QS-540) is read with the prefix: the setting
``base_branch`` (exit 2 ``bad project settings`` when it cannot be used).
``--base <branch>`` gives the task another base. The base is checked on
origin before any issue is filed or labelled and before ``git fetch``,
then recorded as the issue's one ``base:<branch>`` label (the label is
created in the repository when missing). For ``--new`` the label joins
the issue's labels at creation. For an existing issue, whose task branch
may already exist (locally or on origin): with the branch, its base is
its issue's ``base:`` label, else the setting, and a different ``--base``
is refused; without it, the base is ``--base``, else the label, else the
setting, and every other ``base:`` label is replaced. A bad name, a base
missing on origin, a mismatch or unusable labels exit 2 (``bad base
branch``); origin that cannot be read exits 1 (``could not read
origin``), a label that cannot be made or set exits 1 (``Failed to label
the task's base``). The branch and the worktree start from
``origin/<base>``.

Before any branch or worktree, the issue's blockers are checked: an open
blocker, or one closed as "not planned", stops the setup for the user's
decision, unless ``--despite-blockers``.

After the fetch, before any branch or worktree, the repository is swept
(QS-498): the background sessions whose worktree is gone are removed,
each said by a ``Sessions:`` line of the message (of an error's
``detail`` on a failure that follows).

Once the worktree exists, the next phase's session is started in the
background (``launchers/claude.py``): running this script is the user's
yes to it. Its title ends with ``--short-name`` (else the name stored for
the task, else the issue title's first three words), which is stored for
the later hand-offs. ``--no-worktree`` starts nothing.

Output: JSON. Every outcome but a failure carries ``message``, the text
to show the user as it is. On success it also carries the worktree path,
the branch, its ``base``, ``links_warning`` (``""``, or why the issue's links could
not be read: no blocker was checked) and the launcher's keys:
``agent``, ``phase_agent_pinned``, ``phase_model``, ``launch_error``
(why the session did not start, else ``null``: a failed launch is still
exit 0).

Exit codes: 0 = done; 1 = a failure (a JSON ``error``, an incomplete
lane declaration included, with its ``missing`` axes); 2 = bad
arguments or project settings (``bad project settings``, ``worktrees
directory not usable``, ``bad base branch``); 3 = stopped for the user's decision (a JSON ``{"stop",
"message", ...}``: ``open_blockers`` and ``abandoned_blockers`` carry
``issue`` and ``blockers``; ``nothing_to_start`` is an ``--auto`` with
no pick).
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

import create_issue  # type: ignore[import-not-found]
import harness_env  # type: ignore[import-not-found]
import issue_links  # type: ignore[import-not-found]
import project_settings  # type: ignore[import-not-found]
import targets  # type: ignore[import-not-found]
import task_base  # type: ignore[import-not-found]
import task_names  # type: ignore[import-not-found]
import what_next  # type: ignore[import-not-found]
from launchers import claude as claude_launcher  # type: ignore[import-not-found]
from launchers import sessions  # type: ignore[import-not-found]
from launchers.phases import (  # type: ignore[import-not-found]
    UnknownPhaseError,
    phase_name,
    resolve_agent_for_next_cmd,
)

from utils import (  # type: ignore[import-not-found]
    IssueReadError,
    get_main_worktree,
    output_json,
    read_issue,
    run_git,
    worktree_of_branch,
)

_LINK_ERRORS = (issue_links.LinkError, OSError, subprocess.SubprocessError)


def check_declaration(issue: int) -> tuple[list[str], str]:
    """Refuse to proceed unless ``issue`` carries a complete lane declaration.

    Returns the issue's label names and title, so the caller renders the
    agents and picks the lane without a second ``gh`` call. The validity
    rule lives in :func:`targets.validate_declaration`; the refusal's
    ``detail`` carries the exact ``gh issue edit`` commands.
    """
    try:
        data = read_issue(issue, "labels,title")
    except IssueReadError as exc:
        output_json({"error": exc.error, "detail": exc.detail})
        sys.exit(1)

    labels = data["labels"]
    ok, missing, message = targets.validate_declaration(labels)
    if not ok:
        output_json(
            {
                "error": f"issue #{issue} has no complete lane declaration — refusing to proceed",
                "missing": missing,
                "detail": message.replace("<N>", str(issue)),
            }
        )
        sys.exit(1)
    return labels, data["title"]


def next_phase(lane: str | None) -> str:
    """The phase after setup: the bug × product lane diagnoses first."""
    return "/diagnose-task" if lane == "bug-product" else "/create-plan"


def blocker_message(kind: str, issue: int, blockers: list[dict]) -> str:
    """What to tell the user on a blocker stop: the blockers and each way forward."""
    abandoned = [ref for ref in blockers if ref["state_reason"] == "not_planned"]
    lines = []
    for ref in blockers:
        if ref in abandoned:
            closed = (ref["closed_at"] or "")[:10] or "an unknown date"
            lines.append(f"#{ref['number']} — {ref['title']} — closed as not planned on {closed}")
        else:
            lines.append(f"#{ref['number']} — {ref['title']} — open")
    lines.append("")
    for ref in abandoned:
        lines.append(
            f"#{issue} was written to come after #{ref['number']}, which was closed without being done (not planned)."
        )
    if kind == "open_blockers":
        waiting = ", ".join(f"#{ref['number']}" for ref in blockers if ref not in abandoned)
        lines.append(f"- wait for {waiting} to be done")
    if abandoned:
        lines.append(f'- close this task: gh issue close {issue} --reason "not planned"')
    lines.append(f"- set it up anyway: /sph-setup-task --issue {issue} --despite-blockers")
    for ref in abandoned:
        number = ref["number"]
        lines.append(
            f"- reopen #{number} and set it up first: gh issue reopen {number}, then /sph-setup-task --issue {number}"
        )
    return "\n".join(lines)


def _stop(kind: str, issue: int, blockers: list[dict]) -> None:
    output_json(
        {
            "stop": kind,
            "issue": issue,
            "blockers": [
                {key: ref[key] for key in ("number", "title", "state", "state_reason", "closed_at")} for ref in blockers
            ],
            "message": blocker_message(kind, issue, blockers),
        }
    )
    sys.exit(3)


def check_links(issue: int, despite: bool) -> str:
    """Check the issue's blockers, before anything is created; return ``links_warning``.

    When the links cannot be read, the warning says why and setup goes
    on: no blocker was checked. Otherwise the warning is ``""`` and,
    unless ``despite``: an open blocker prints the ``open_blockers`` stop
    object (the open and the abandoned blockers) and exits 3; else a
    blocker closed as ``not_planned`` prints the ``abandoned_blockers``
    stop object and exits 3.
    """
    try:
        links = issue_links.read_links(issue)
    except _LINK_ERRORS as exc:
        return f"the links of #{issue} could not be read ({str(exc) or repr(exc)}); no blocker was checked"
    if not despite:
        blockers = links["blocked_by"]
        abandoned = [ref for ref in blockers if ref["state_reason"] == "not_planned"]
        if any(ref["state"] != "closed" for ref in blockers):
            _stop("open_blockers", issue, [ref for ref in blockers if ref["state"] != "closed" or ref in abandoned])
        if abandoned:
            _stop("abandoned_blockers", issue, abandoned)
    return ""


def check_worktrees_dir(main_dir: Path) -> Path:
    """The worktrees directory the settings of ``main_dir`` give, checked (QS-514); called before anything is
    created. Stops with exit 2 when the settings cannot be read, or name a directory inside the main checkout
    that git does not ignore. Whether it can be created is checked only when a worktree is created in it
    (:func:`check_creatable`, QS-518)."""
    try:
        directory = project_settings.worktrees_dir(main_dir)
    except project_settings.SettingsError as exc:
        output_json({"error": "bad project settings", "detail": str(exc)})
        sys.exit(2)
    problem = project_settings.unignored_problem(main_dir, directory, task_names.names().branch(0))
    if problem is not None:
        output_json({"error": "worktrees directory not usable", "detail": problem})
        sys.exit(2)
    return directory


def check_worktree_step(main_dir: Path) -> Path | None:
    """The project's worktree step the settings of ``main_dir`` name (QS-579), ``None`` when none; called before
    anything is created. Stops with exit 2 (``bad project settings``, the stop ``task_names.stop`` prints) when
    the setting cannot be used."""
    try:
        return project_settings.worktree_step(main_dir)
    except project_settings.SettingsError as exc:
        raise task_names.stop(exc) from None


def check_creatable(directory: Path) -> None:
    """Stop with exit 2 when ``directory``, where a worktree will be created, cannot be created (review F-023)."""
    problem = project_settings.uncreatable_problem(directory)
    if problem is not None:
        output_json({"error": "worktrees directory not usable", "detail": problem})
        sys.exit(2)


def pick_auto() -> tuple[int, str]:
    """The issue ``what_next.py`` picks, and why; exit 3 when there is none."""
    try:
        issues = issue_links.read_open_issues()
    except _LINK_ERRORS as exc:
        output_json({"error": "the open issues could not be read", "detail": str(exc) or repr(exc)})
        sys.exit(1)
    in_progress, warning = what_next.in_progress_branches()
    result = what_next.rank(issues, in_progress, None, what_next._now())
    if warning:
        result["warnings"].append(warning)
    pick = result["pick"]
    if pick is None:
        table = what_next.render_table(result, None)
        output_json({"stop": "nothing_to_start", "message": f"{table}\n\nNothing unblocked to start automatically."})
        sys.exit(3)
    why = next(entry["why"] for entry in result["unblocked"] if entry["number"] == pick)
    return pick, why


def read_new(body_file: str, labels: list[str]) -> str:
    """The body of the new issue; an incomplete lane or an unreadable body file exits 2, before any ``gh`` call."""
    ok, missing, message = targets.validate_declaration(labels)
    if not ok:
        output_json({"error": "--labels does not declare one lane", "missing": missing, "detail": message})
        sys.exit(2)
    try:
        return Path(body_file).read_text(encoding="utf-8")
    except OSError as exc:
        output_json({"error": "the body file could not be read", "detail": str(exc)})
        sys.exit(2)


def create_new(title: str, body: str, labels: list[str]) -> int:
    """File the new issue, whose body and lane :func:`read_new` checked."""
    out = create_issue.create_linked(title, body, labels, None, [])
    if "error" in out:
        output_json(out)
        sys.exit(1)
    return out["issue_number"]


def _bad_base(detail: str) -> None:
    output_json({"error": "bad base branch", "detail": detail})
    sys.exit(2)


def check_base_name(base: str | None, names: task_names.TaskNames) -> None:
    """Exit 2 ``bad base branch`` when ``--base`` is given and is not a usable base name (D2)."""
    if base is not None and (problem := task_base.problem(base, names)) is not None:
        _bad_base(f"--base {base}: {problem}")


def check_on_origin(main_dir: Path, base: str) -> None:
    """Exit 2 when ``base`` is not a branch of origin, 1 when origin cannot be read (D6)."""
    heads = task_base.remote_heads(main_dir, [base])
    if isinstance(heads, str):
        output_json({"error": "could not read origin", "detail": heads})
        sys.exit(1)
    if base not in heads:
        _bad_base(f"{base} does not exist on origin")


def _labelled(error: str | None) -> None:
    if error is not None:
        output_json({"error": "Failed to label the task's base", "detail": error})
        sys.exit(1)


def resolve_base(
    main_dir: Path, issue: int, branch: str, labels: list[str], given: str | None, setting: str, names: Any
) -> tuple[str, list[str]]:
    """The base of an existing issue's task (D4), checked on origin and recorded as its label (D6); returns it and
    the issue's labels as edited. Origin is asked once, for the task branch and every base D4 may pick (review
    F-009). Every refusal comes before any change."""
    try:
        labelled, label_error = task_base.from_labels(labels, names), None
    except task_base.TaskBaseError as exc:
        labelled, label_error = None, f"#{issue}: {exc}"
    local = task_base.local_branch(main_dir, branch)
    candidates = list(dict.fromkeys(name for name in (branch, given, labelled, setting) if name))
    heads = task_base.remote_heads(main_dir, candidates) if not isinstance(local, str) else local
    if isinstance(heads, str):
        output_json({"error": "could not read origin", "detail": heads})
        sys.exit(1)
    exists = local is True or branch in heads
    remedy = ""
    if exists or given is None:
        if label_error is not None:
            _bad_base(label_error)
        base = labelled or setting
        if exists:
            if given is not None and given != base:
                _bad_base(f"the branch {branch} exists, and its base is {base}, not {given}")
            remedy = (
                f"; the branch {branch} exists: give issue #{issue} the base:<branch> label of the branch it was cut"
                f" from (gh issue edit {issue} --add-label base:<branch> --remove-label {task_base.label(base)})"
            )
    else:
        base = given
    if base not in heads:
        _bad_base(f"{base} does not exist on origin{remedy}")
    _labelled(task_base.set_label(main_dir, issue, base, labels))
    return base, task_base.edited(labels, base)


def _with_sessions(detail: str, swept: list[str]) -> str:
    """An error's ``detail``, followed by the sweep's lines."""
    return "\n".join([detail, *(f"Sessions: {line}" for line in swept)])


def _fail_render(
    exc: Exception,
    work_dir: str,
    issue: int,
    title: str,
    next_cmd: str,
    *,
    launch: bool = True,
    warnings: list[str] | None = None,
    swept: list[str] | None = None,
) -> None:
    """Emit the JSON render-failure error and exit 1.

    The branch/worktree already exist, so the remedy is to render by hand
    and then hand off from the existing worktree; the ``detail`` names both
    commands, with the real next phase. The hand-off carries ``--launch``
    (the user already agreed to the session), except for a branch-only
    setup, which starts none.
    """
    phase = phase_name(next_cmd)
    output_json(
        {
            "error": "agent render failed",
            "detail": _with_sessions(
                f"{exc}. Remedy: python SPHarness/scripts/render_agents.py --work-dir "
                f"{work_dir}, then python SPHarness/scripts/next_step.py --next-cmd "
                f"{phase} --work-dir {work_dir} --issue {issue} --title "
                f"{title!r}"
                + (" --launch" if launch else "")
                + "".join(f". Warning: {line}" for line in warnings or []),
                swept or [],
            ),
        }
    )
    sys.exit(1)


def _prepare_record(work_dir: str, issue: int, given: str | None, title: str, *, new_worktree: bool) -> list[str]:
    """Store the task's short name before the render, so a remedy run after a failed render still has it.

    A new worktree means that the sessions still recorded belong to an
    earlier setup of the issue, whose worktree was removed without the
    finish: they are forgotten — otherwise the launch would take one of
    them for this task's — and returned as warning lines, with the command
    that removes each. Nothing is removed here.
    """
    path = sessions.record_path(work_dir, issue)
    if path is None:
        return []
    with sessions.locked(path):
        record = sessions.load(path)
        sessions.resolve_short_name(record, given, title)
        stale = record["sessions"] if new_worktree else []
        if stale:
            record["sessions"] = []
        sessions.save(path, record)
    return _stale_warnings(issue, stale)


def _forget_sessions(work_dir: str, issue: int) -> list[str]:
    """Forget the sessions still recorded for ``issue`` and return their warning lines.

    For a failed setup whose worktree was absent before the run, or removed
    by the run to rebuild it: those sessions are an earlier setup's, and a
    re-run after a fix by hand would find the worktree "already set up" and
    keep them. The short name is left as it is; with nothing to forget,
    nothing is written.
    """
    path = sessions.record_path(work_dir, issue)
    if path is None or not path.exists():
        return []
    with sessions.locked(path):
        record = sessions.load(path)
        stale = record["sessions"]
        if stale:
            record["sessions"] = []
            sessions.save(path, record)
    return _stale_warnings(issue, stale)


def _stale_warnings(issue: int, stale: list[dict]) -> list[str]:
    return [
        f"an earlier setup of #{issue} left a session that may still run: {entry['title']} (claude rm {entry['id']})"
        for entry in stale
    ]


def _worktree_kept(stdout: str, branch: str) -> bool:
    """worktree-setup.sh left the worktree as it was: it printed its early-return line.

    A whole line is matched: on the create and rebuild paths git prints
    commit subjects to stdout (``HEAD is now at <sha> <subject>``).
    """
    suffix = f" already set up on {branch} tracking origin/{branch}."
    return any(line.startswith("Worktree ") and line.endswith(suffix) for line in _lines(stdout))


def _holds_git(path: Path) -> bool:
    """Whether ``path`` holds a worktree: its ``.git`` exists (QS-517). An unreadable directory cannot be told
    and counts as holding one: ``worktree-setup.sh`` stops on its permissions, and nothing is taken for gone."""
    if path.is_dir() and not os.access(path, os.R_OK | os.X_OK):
        return True
    return (path / ".git").exists()


_RECOVERY_LINES = ("Removing tracked worktree to recover...", "Removing stale directory to recover...")
_REMOVAL_FAILED = ("Error: 'git worktree remove --force' failed on ", ".")


def _worktree_rebuilt(stdout: str) -> bool:
    """worktree-setup.sh removed the existing worktree to rebuild it: it printed one of its recovery lines,
    and not the line saying the removal failed (the worktree may then still be there).

    Read on a failed run: once removed, the worktree is fresh even if the
    script then fails, so the recorded sessions are an earlier setup's.
    """
    lines = _lines(stdout)
    prefix, suffix = _REMOVAL_FAILED
    if any(line.startswith(prefix) and line.endswith(suffix) for line in lines):
        return False
    return any(line in _RECOVERY_LINES for line in lines)


def _lines(stdout: str) -> list[str]:
    """The lines of the script's output. Split on "\n" only: splitlines() also splits on separators a
    commit subject can hold."""
    return [line.removesuffix("\r") for line in stdout.split("\n")]


def _usage_error(args: argparse.Namespace) -> str | None:
    if sum([args.issue_number is not None, args.new, args.auto]) != 1:
        return "give exactly one of: an issue number, --new, --auto"
    if args.new and not (args.title and args.body_file and args.labels):
        return "--new needs --title, --body-file and --labels"
    if args.auto and args.no_worktree:
        return "--auto with --no-worktree: a branch-only setup is not pushed, so a later --auto would pick it again"
    if args.despite_blockers and args.issue_number is None:
        return "--despite-blockers needs an issue number"
    return None


def main() -> None:
    parser = argparse.ArgumentParser(description="Set a task up: issue, branch, worktree, next phase's session")
    parser.add_argument("issue_number", type=int, nargs="?", default=None, help="An existing GitHub issue")
    parser.add_argument("--new", action="store_true", help="File a new issue first")
    parser.add_argument("--auto", action="store_true", help="Set up the issue what_next.py picks")
    parser.add_argument("--title", default=None, help="Issue title")
    parser.add_argument("--body-file", default=None, help="With --new: the issue body")
    parser.add_argument("--labels", default="", help="With --new: comma-separated labels, the lane included")
    parser.add_argument("--no-worktree", action="store_true", help="Branch only, no worktree, no session")
    parser.add_argument(
        "--short-name",
        default=None,
        help="Two or three words that end the task's session titles (<task branch> <phase word> <short name>)",
    )
    parser.add_argument("--next-cmd", default=None, help="The next phase; by default it follows the lane")
    parser.add_argument(
        "--despite-blockers",
        action="store_true",
        help="Set the issue up even when a blocker is open or was closed as not planned.",
    )
    parser.add_argument(
        "--base",
        default=None,
        help="The task's base branch, when it is not the project's setting base_branch; it must exist on origin.",
    )
    args = parser.parse_args()

    problem = _usage_error(args)
    if problem:
        output_json({"error": "bad arguments", "detail": problem})
        sys.exit(2)

    # QS-589 D5, D12: the task's sessions run on the harness's environment: build it when the main checkout has
    # none (once per machine), then, on an interpreter without jinja2, re-run on it — before anything is created,
    # since the render below is fatal once the worktree exists.
    problem = harness_env.ensure()
    if problem is not None:
        output_json({"error": "the harness's environment could not be built", "detail": problem})
        sys.exit(1)
    missing = harness_env.reach("jinja2")
    if missing is not None:
        output_json({"error": "the harness's environment is missing", "detail": missing})
        sys.exit(1)

    # An unknown phase would cut a worktree for a launcher that cannot be built.
    if args.next_cmd is not None:
        try:
            resolve_agent_for_next_cmd(args.next_cmd)
        except UnknownPhaseError as exc:
            output_json(
                {
                    "error": f"unknown phase '{exc.value}' — refusing to set up",
                    "detail": "known phases: " + ", ".join(sorted(exc.known)),
                }
            )
            sys.exit(1)

    # QS-514, QS-521: bad settings stop every setup that needs a worktree, before anything is created; a
    # tracked file that cannot give the prefix stops every setup, a branch-only one before its first change.
    # Whether the directory can be created is checked below, only where a worktree will be created (QS-518).
    main_dir: Path | None = None
    names: task_names.TaskNames | None = None
    setting: str | None = None
    worktrees: Path | None = None
    step: Path | None = None
    if not args.no_worktree or args.new:
        main_dir = get_main_worktree()
        names = task_names.require_names(main=main_dir)
        setting = task_base.require_setting(main_dir, names)
        check_base_name(args.base, names)
    if not args.no_worktree:
        assert main_dir is not None
        worktrees = check_worktrees_dir(main_dir)
        step = check_worktree_step(main_dir)

    header: list[str] = []
    base: str | None = None
    if args.auto:
        issue, why = pick_auto()
        header.append(f"Auto-picked #{issue} — {why}")
    elif args.new:
        assert main_dir is not None and setting is not None  # read for every --new
        if worktrees is not None:
            # A brand-new issue has no worktree yet: its directory is checked once, before the issue is filed.
            check_creatable(worktrees)
        given = args.labels.split(",")
        body = read_new(args.body_file, [name for name in given if not task_base.is_base_label(name)])
        # QS-540 D6: the base exists on origin and its label in the repository before the issue is filed.
        base = args.base or setting
        check_on_origin(main_dir, base)
        _labelled(task_base.ensure_label(base))
        issue = create_new(args.title, body, task_base.edited(given, base))
    else:
        issue = args.issue_number

    work: Path | None = None
    if main_dir is not None and worktrees is not None:
        assert names is not None  # read with main_dir when a worktree is wanted
        branch = names.branch(issue)
        # A worktree git already lists for the branch, under its own name, is the task's wherever it is, while
        # it holds its .git: the settings place the new ones (QS-514) and those that lost it (QS-517: deleted,
        # or recreated since). Asked here, read-only, before anything is created: the directory the worktree
        # is in, or will be created or rebuilt in, must be creatable (QS-518).
        listed = worktree_of_branch(branch, main_dir)
        work = worktrees / branch
        if listed is not None and listed.name == branch and _holds_git(listed):
            work = listed
        if not args.new:
            check_creatable(work.parent)

    labels, issue_title = check_declaration(issue)
    links_warning = check_links(issue, args.despite_blockers)
    lane = targets.parse_axes(labels)["lane"] or None
    next_cmd = args.next_cmd or next_phase(lane)

    if main_dir is None:
        # A branch-only setup of an existing issue: after the lane and blocker checks, before git fetch.
        main_dir = get_main_worktree()
        names = task_names.require_names(main=main_dir)
        setting = task_base.require_setting(main_dir, names)
        check_base_name(args.base, names)
    assert names is not None and setting is not None
    branch = names.branch(issue)
    if base is None:
        # QS-540 D4, D6: an existing issue's base, checked and labelled before git fetch.
        base, labels = resolve_base(main_dir, issue, branch, labels, args.base, setting, names)
    run_git(["fetch", "origin"], cwd=str(main_dir))
    # Before the worktree: a session left by an earlier setup of this issue
    # is removed and leaves the record, so it is not taken for this task's.
    swept = claude_launcher.sweep_and_warn(main_dir)

    worktree_kept = False
    if args.no_worktree:
        result = run_git(["branch", branch, f"origin/{base}"], cwd=str(main_dir), check=False)
        if result.returncode != 0 and "already exists" not in result.stderr:
            output_json({"error": "Failed to create branch", "detail": _with_sessions(result.stderr.strip(), swept)})
            sys.exit(1)
        work_dir = str(main_dir)
    else:
        # The worktree worked out, and its directory checked, before anything was created.
        assert work is not None  # set with main_dir when a worktree is wanted
        # Absent before the run, the worktree is fresh whatever the script answers:
        # a path without .git held none (QS-517 F-011: the script may remove a
        # directory recreated there). A failed run also made it fresh when it had
        # removed it to rebuild it.
        worktree_absent = not _holds_git(work)
        setup_script = main_dir / "SPHarness" / "scripts" / "worktree-setup.sh"
        result = subprocess.run(
            ["bash", str(setup_script), branch, str(work.parent), base, *([] if step is None else [str(step)])],
            capture_output=True,
            text=True,
            cwd=str(main_dir),
        )
        if result.returncode != 0:
            fresh = worktree_absent or _worktree_rebuilt(result.stdout)
            stale_sessions = _forget_sessions(str(main_dir), issue) if fresh else []
            output_json(
                {
                    "error": "Worktree setup failed",
                    "detail": _with_sessions(
                        (result.stderr.strip() or result.stdout.strip())
                        + "".join(f". Warning: {line}" for line in stale_sessions),
                        swept,
                    ),
                }
            )
            sys.exit(1)
        # The script keeps a worktree only when it is already set up; every
        # other exit 0 built a new one, so the recorded sessions are an earlier setup's.
        worktree_kept = _worktree_kept(result.stdout, branch)
        work_dir = str(work)

    title = args.title or issue_title or f"Issue #{issue}"
    new_worktree = not args.no_worktree and not worktree_kept
    stale_sessions = _prepare_record(work_dir, issue, args.short_name, title, new_worktree=new_worktree)

    # The branch and worktree exist now, so a render failure is fatal: a
    # session would open with no or stale agents. The import is local so a
    # missing jinja2 is caught here.
    try:
        import render_agents  # noqa: PLC0415

        render_context = render_agents.build_render_context(
            work_dir,
            issue=issue,
            title=title,
            labels=labels,
            fetch=False,
            names=names,
            setting=setting,
        )
        render_agents.render_all(work_dir, context=render_context)
    except ImportError as exc:
        _fail_render(
            exc, work_dir, issue, title, next_cmd, launch=not args.no_worktree, warnings=stale_sessions, swept=swept
        )
    except render_agents.RenderError as exc:
        _fail_render(
            exc, work_dir, issue, title, next_cmd, launch=not args.no_worktree, warnings=stale_sessions, swept=swept
        )

    # The lane feeds the pin's effortLevel. A branch-only setup starts no
    # session and prints no launch text.
    launcher_payload = claude_launcher.build_payload(
        work_dir,
        issue,
        title,
        next_cmd=next_cmd,
        lane=lane,
        short_name=args.short_name,
        launch=not args.no_worktree,
    )

    header += [
        f"Task #{issue} set up.",
        f"  Worktree:  {work_dir}",
        f"  Branch:    {branch}" + ("" if args.no_worktree else "  (HEAD already checked out)"),
    ]
    if base != setting:
        header.append(f"  Base:      {base}")
    if links_warning:
        header.append(f"  Warning:   {links_warning}")
    header += [f"  Warning:   {line}" for line in stale_sessions]
    header += [f"  Sessions:  {line}" for line in swept]
    message = "\n".join(header)
    if not args.no_worktree:
        message += "\n\n" + launcher_payload["message"]

    output_json(
        {
            "issue_number": issue,
            "branch": branch,
            "base": base,
            "worktree_path": work_dir,
            "no_worktree": args.no_worktree,
            "links_warning": links_warning,
            **launcher_payload,
            "message": message,
        }
    )


if __name__ == "__main__":
    main()

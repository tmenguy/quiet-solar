#!/usr/bin/env python3
"""Finish a task: merge its PR once CI is green, then clean up.

Usage::

    python SPHarness/scripts/finish_task.py [--work-dir PATH] [--wait SECONDS]
        [--merge-anyway] [--discard-local-work] [--keep-worktree] [--cleanup-closed-pr]

Run it from the task's worktree, and run it again until it says ``done``.
Each run reads the branch, its PR and the worktree, does every step it can,
and stops at the first point that needs a wait, the user's decision or a
fix. Nothing is removed on a doubt: an unreadable GitHub, local work not in
the PR, a path that is not provably this repository's worktree all stop the
run with everything in place.

What a run does, by the state it finds:

- **an open PR** — waits for CI up to ``--wait`` seconds (``pr_ready.py``
  is the wait and the verdict). ``ready``: merges exactly the validated
  head (``gh pr merge --merge --match-head-commit``), then cleans up.
  ``pending``: ``waiting``; after :data:`ASK_AFTER_S` of waiting on the
  same head, and again at each multiple of it, a ``question`` instead.
  A failed check, a draft, a conflict, local work: ``blocked``. When
  GitHub refuses the merge, the PR is read once more: merged meanwhile is
  the clean-up, a new commit is a new wait, anything else ``blocked``.
- **a merged PR** — the clean-up: the issue's base label set to the PR's
  base (``baseRefName``) and, when that base is not the repository's
  default branch, the issue closed (GitHub's ``Fixes #N``
  closes it only on a merge into the default branch); what the merge
  unblocked (``what_next.py``); the main checkout fast-forwarded to
  ``origin/<base>`` when it is on the PR's base, its ``SPHarness/`` brought
  to the recorded commit when it is a submodule (``harness_submodule.py``;
  a warning when it holds work or git fails, which also says what did not
  run when it holds no script), its agents rendered, the project's
  after-merge step run there; the remote branch deleted, the worktree
  removed. A failed label or close is a warning that names the command to
  run by hand.
- **no PR, or a PR closed unmerged** — the task is abandoned: the remote
  branch is deleted and the worktree removed, after a ``question`` when the
  PR was closed or the worktree holds local work.

The protected branches — ``main``, ``master``, the project's setting
``base_branch`` and, once a PR exists, its base — are never taken for a
task branch nor deleted on origin.

The project's after-merge step: the main checkout's own
``verify.py --after-merge <worktree>``, run there with its harness
interpreter, runs the project's brick ``after_merge.sh`` (a baseline
refresh, for one; ``bricks.py``); its last non-empty line is reported,
nothing when it prints nothing, and a failure is a warning.

The flags are the user's decisions, passed back on the next run:

- ``--merge-anyway``: merge without waiting for green checks (with
  ``--admin`` when they are not green). Never without the user's explicit
  words. A draft, a conflict or local work still block.
- ``--discard-local-work``: remove the worktree although it holds
  uncommitted files or commits that are not on GitHub.
- ``--keep-worktree``: after a merge, do everything but remove the worktree.
- ``--cleanup-closed-pr``: clean up although the PR was closed unmerged.

Output: one JSON object, every key always present. ``status`` is ``done``,
``waiting`` (run ``run`` again), ``question`` (ask ``question``; each of
``answers`` carries the command to ``run`` for it, or ``null`` to stop),
``blocked`` (something to fix first) or ``error`` (GitHub or git could not
be read, bad arguments, a clean-up step failed: nothing more was touched).
``message`` is the text for the user; ``done`` lists what this run changed;
``failed`` the failed checks (``name``, ``link``); ``pr`` and ``pr_url``
the PR.

The clean-up runs in this order: the remote branch is
deleted; the sessions the pipeline started for the task (``claude rm``,
the record of ``launchers/sessions.py``) are removed, except the one this
run is in (``launchers.claude.is_current_session``, which holds across
``/clear``); the worktree is removed (or kept); the record is deleted, at
the path computed before the removal; then the run sweeps the
repository: every background session whose worktree is gone is
removed — this task's sessions started by hand included — and each is a
line of ``done``. After the removal nothing runs in the worktree or
reads the prefix again. ``close_session`` is the command that removes
the session this run is in (``claude rm <id>``), for that session to run
without asking: the run is ``done``, the worktree is removed
and the report holds nothing to act on (:func:`_close_command`); else
``null``, and the session stays open. When the worktree is kept,
``message`` ends with the command that removes the session. A removal
that fails is a warning in ``done``. The guard states of the record's
sessions are deleted, that one's included. When the worktree cannot be
removed, the run ends ``error`` with the record kept, holding only the
sessions not removed: the rerun removes no session twice and still finds
its own.

Project settings that cannot give the prefix or the base,
read from the main checkout before the issue is read from the branch, end
the run ``error``
before anything: the object then also carries ``error`` (``bad project
settings``, or ``directory not found``) and ``detail``, and nothing is
printed on stderr.

Exit codes: 0 done · 1 blocked · 2 error · 3 question · 4 waiting.
"""

from __future__ import annotations

import argparse
import json
import os
import shlex
import subprocess
import sys
import time
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cleanup_worktree  # type: ignore[import-not-found]
import harness_env  # type: ignore[import-not-found]
import harness_submodule  # type: ignore[import-not-found]
import issue_links  # type: ignore[import-not-found]
import pr_ready  # type: ignore[import-not-found]
import project_settings  # type: ignore[import-not-found]
import targets  # type: ignore[import-not-found]
import task_base  # type: ignore[import-not-found]
import task_names  # type: ignore[import-not-found]
import what_next  # type: ignore[import-not-found]

# Imported here, never inside ``_remove_sessions`` or ``_delete_record``: by
# then the worktree this script was loaded from may be removed.
from launchers import claude as claude_launcher  # type: ignore[import-not-found]
from launchers import sessions  # type: ignore[import-not-found]

from utils import IssueReadError, output_json, read_issue, run, run_gh, run_git  # type: ignore[import-not-found]
from utils import last_line as _last_line  # type: ignore[import-not-found]

WAIT_S = 180
ASK_AFTER_S = 1800
EXIT_CODES = {"done": 0, "blocked": 1, "error": 2, "question": 3, "waiting": 4}

# The prompts that act on a ``done`` finish carry this sentence word
# for word, before they run ``close_session``;
# SPHarness/tests/agents/test_prompts_match_code.py checks it. This module
# does not use it.
SHELL_RESET = (
    "When `done` has `Worktree removed: …`, Claude Code refuses this session's "
    "next Bash command, whatever it is, then moves its shell to the home "
    "directory: right after printing `message`, before any other tool call, "
    "run `true` once, expect that refusal, and say nothing about it."
)

_BLOCKER_ADVICE = {
    "uncommitted": "commit and push the local files, or drop them",
    "unpushed": "push the local commits, or drop them",
    "harness-unpushed": (
        f"commits inside {harness_submodule.NAME}/ are on no branch of its origin: push them to a branch of its "
        f"origin, or move {harness_submodule.NAME}/ to a commit that is on one"
    ),
    "draft": "mark the PR ready (gh pr ready {pr})",
    "conflict": "merge origin/{base} into the branch in the implement session, {then}and push",
}


def _now() -> float:
    return time.time()


@dataclass
class Task:
    work_dir: Path
    main_dir: Path
    branch: str
    issue: int
    # The project's default base, the setting base_branch.
    setting: str


class Stop(Exception):
    """The run ends here with this status and message."""

    def __init__(self, status: str, message: str) -> None:
        super().__init__(message)
        self.status = status
        self.message = message


class SettingsStop(Stop):
    """The project settings cannot give the task's names: the run ends ``error`` with ``error`` and
    ``detail``, the two keys of the stop the other scripts print (``task_names.stop_fields``)."""

    def __init__(self, exc: Exception) -> None:
        self.fields = task_names.stop_fields(exc)
        super().__init__("error", f"{self.fields['error']}: {self.fields['detail']}. Nothing was touched.")


class _BadArguments(Exception):
    pass


class _Parser(argparse.ArgumentParser):
    def error(self, message: str) -> Any:  # type: ignore[override]
        raise _BadArguments(message)


def _non_negative(value: str) -> int:
    number = int(value)
    if number < 0:
        raise argparse.ArgumentTypeError(f"must be ≥ 0, got {value}")
    return number


def _git(cwd: Path, *args: str) -> subprocess.CompletedProcess[str]:
    return run_git(["-C", str(cwd), *args], check=False)


def _result(
    status: str,
    message: str,
    *,
    pr: dict[str, Any] | None = None,
    done: Sequence[str] = (),
    run_again: str | None = None,
    question: str | None = None,
    answers: Sequence[dict[str, Any]] = (),
    failed: Sequence[dict[str, Any]] = (),
    close_session: str | None = None,
) -> dict[str, Any]:
    return {
        "status": status,
        "message": message,
        "done": list(done),
        "run": run_again,
        "question": question,
        "answers": list(answers),
        "failed": list(failed),
        "pr": pr["number"] if pr else None,
        "pr_url": pr["url"] if pr else None,
        "close_session": close_session,
    }


def _command(task: Task, args: argparse.Namespace, *extra: str) -> str:
    """The command of this run, plus ``extra`` flags, for the next one."""
    flags = [
        flag
        for flag, given in (
            ("--merge-anyway", args.merge_anyway),
            ("--discard-local-work", args.discard_local_work),
            ("--keep-worktree", args.keep_worktree),
            ("--cleanup-closed-pr", args.cleanup_closed_pr),
        )
        if given or flag in extra
    ]
    wait = [] if args.wait == WAIT_S else ["--wait", str(args.wait)]
    return shlex.join(["python", "SPHarness/scripts/finish_task.py", "--work-dir", str(task.work_dir), *wait, *flags])


# --------------------------------------------------------------------------- #
# What the run works on
# --------------------------------------------------------------------------- #


def resolve_task(work_dir: str | None) -> Task:
    """The worktree, its branch and the main checkout; refuse what is not a task's worktree."""
    try:
        start = Path(work_dir or os.getcwd())
    except FileNotFoundError:
        raise SettingsStop(project_settings.DirectoryNotFound("the current directory no longer exists")) from None
    top = _git(start, "rev-parse", "--show-toplevel") if start.is_dir() else None
    if top is None or top.returncode != 0 or not top.stdout.strip():
        raise Stop("error", f"{start} is not a git work tree")
    worktree = Path(top.stdout.strip())
    listing = _git(worktree, "worktree", "list", "--porcelain")
    mains = [line[len("worktree ") :] for line in listing.stdout.splitlines() if line.startswith("worktree ")]
    if listing.returncode != 0 or not mains:
        raise Stop("error", f"the main checkout of {worktree} could not be found: {_last_line(listing)}")
    main_dir = Path(mains[0])
    if worktree.resolve() == main_dir.resolve():
        raise Stop("error", f"{worktree} is the main checkout: run finish-task in the task's worktree")
    # The names of the run, read once from the main checkout; the first call sets the process's project.
    try:
        names = task_names.names(main=main_dir)
        setting = task_base.setting(main_dir, names)
    except project_settings.SettingsError as exc:
        raise SettingsStop(exc) from None
    branch = _git(worktree, "branch", "--show-current").stdout.strip()
    issue = names.issue_from_branch(branch) if branch else None
    if branch in task_base.protected(setting) or issue is None:
        raise Stop(
            "error",
            f"the worktree is on '{branch or 'a detached HEAD'}', not on a task branch {names.branch('<N>')}",
        )
    return Task(work_dir=worktree, main_dir=main_dir, branch=branch, issue=issue, setting=setting)


def find_pr(task: Task) -> dict[str, Any] | None:
    """The branch's PR (``number``, ``url``, ``base``): the open one, else the last merged, else the last closed.

    A failed read stops the run: it must never be taken for "no PR", which
    would abandon the task.
    """
    result = run_gh(
        ["pr", "list", "--head", task.branch, "--state", "all", "--json", "number,url,state,baseRefName"],
        check=False,
        cwd=str(task.work_dir),
    )
    try:
        prs = json.loads(result.stdout) if result.returncode == 0 else None
    except json.JSONDecodeError, TypeError:
        prs = None
    if not isinstance(prs, list) or not all(isinstance(pr, dict) and "number" in pr for pr in prs):
        raise Stop("error", f"the PR of {task.branch} could not be read from GitHub: {_last_line(result)}")
    for state in ("OPEN", "MERGED", "CLOSED"):
        for pr in prs:
            if pr.get("state") == state:
                return {"number": pr["number"], "url": pr.get("url"), "base": pr.get("baseRefName") or ""}
    return None


def _local_work(task: Task, base: str) -> dict[str, Any]:
    """What only this worktree holds: uncommitted lines, commits that are on no branch of origin, and commits of the
    submodule ``SPHarness/`` that are on no branch of its own, but for what ``base`` already records."""
    status = _git(task.work_dir, "status", "--porcelain")
    count = _git(task.work_dir, "rev-list", "--count", "HEAD", "--not", "--remotes=origin")
    if status.returncode != 0 or count.returncode != 0:
        raise Stop(
            "error", f"the worktree's state could not be read: {_last_line(status if status.returncode else count)}"
        )
    try:
        inside = pr_ready.harness_unpushed(str(task.work_dir), "HEAD", f"origin/{base}", branch=base)
    except harness_submodule.GitError as exc:
        raise Stop("error", f"the worktree's state could not be read: {exc}") from None
    return {
        "uncommitted": [line.strip() for line in status.stdout.splitlines() if line.strip()],
        "unpushed": int(count.stdout.strip() or 0),
        "harness_unpushed": inside,
    }


def _shown(lines: list[str]) -> str:
    return ", ".join(lines[:10]) + (", …" if len(lines) > 10 else "")


def _describe_local(task: Task, local: dict[str, Any]) -> str:
    parts = []
    if local["uncommitted"]:
        parts.append(f"{len(local['uncommitted'])} uncommitted or untracked file(s) ({_shown(local['uncommitted'])})")
    if local["unpushed"]:
        parts.append(f"{local['unpushed']} commit(s) that are not on GitHub")
    if local["harness_unpushed"]:
        parts.append(harness_submodule.describe(task.work_dir, local["harness_unpushed"]))
    return " and ".join(parts)


# --------------------------------------------------------------------------- #
# The clean-up steps
# --------------------------------------------------------------------------- #


def _delete_remote_branch(task: Task, done: list[str], pr_base: str | None = None) -> None:
    if task.branch in task_base.protected(task.setting, pr_base):
        raise Stop("error", f"refusing to delete the protected branch {task.branch}")
    probe = _git(task.main_dir, "ls-remote", "--exit-code", "--heads", "origin", task.branch)
    if probe.returncode == 2:
        return
    if probe.returncode != 0:
        raise Stop("error", f"origin could not be read, so the remote branch was not deleted: {_last_line(probe)}")
    push = _git(task.main_dir, "push", "origin", "--delete", task.branch)
    if push.returncode != 0:
        raise Stop("error", f"the remote branch {task.branch} could not be deleted: {_last_line(push)}")
    done.append(f"Remote branch {task.branch} deleted.")


def _remove_worktree(task: Task, done: list[str]) -> None:
    # The process leaves the directory it is about to delete.
    os.chdir(task.main_dir)
    error = cleanup_worktree.remove_worktree(task.work_dir)
    if task.work_dir.exists():
        raise Stop("error", f"the worktree could not be removed: {error}")
    if error:
        _git(task.main_dir, "worktree", "prune")
    done.append(f"Worktree removed: {task.work_dir}")


def _unblocked(task: Task) -> str:
    """What the merge of this task unblocked, as text; never stops the clean-up."""
    try:
        issues = issue_links.read_open_issues()
        in_progress, warning = what_next.in_progress_branches()
        result = what_next.rank(issues, in_progress, task.issue, what_next._now())
        if warning:
            result["warnings"].append(warning)
        table = what_next.render_table(result, task.issue)
    except Exception as exc:  # noqa: BLE001 — a report line, never worth stopping the clean-up
        return f"What this merge unblocked could not be read: {str(exc) or repr(exc)}"
    text = f"What this merge unblocked:\n\n{table}"
    if result["unblocked"]:
        text += "\n\nTo start one, from the main checkout: /sph-setup-task --issue <N>"
    return text


def _update_main(task: Task, base: str, done: list[str]) -> bool:
    """Fast-forward the main checkout to ``origin/<base>``, the merged PR's base, when it is on that branch, then bring
    its submodule ``SPHarness/`` to the recorded commit; False when it is not there afterwards."""
    fetch = _git(task.main_dir, "fetch", "origin")
    if fetch.returncode != 0:
        done.append(f"Warning: origin could not be fetched in the main checkout ({_last_line(fetch)}).")
        return False
    branch = _git(task.main_dir, "branch", "--show-current").stdout.strip()
    if not base or branch != base:
        done.append(f"Warning: the main checkout is on '{branch}', not on {base}: it was left as it is.")
        return False
    merge = _git(task.main_dir, "merge", "--ff-only", f"origin/{base}")
    if merge.returncode != 0:
        done.append(f"Warning: the main checkout could not be fast-forwarded to origin/{base} ({_last_line(merge)}).")
        return False
    done.append(f"Main checkout fast-forwarded to origin/{base}.")
    harness = harness_submodule.update(task.main_dir)
    if harness is not None and harness.done:
        done.append(harness.text)
    elif harness is not None:
        skipped = (
            " — the agents were not rendered and the project's after-merge step did not run: once "
            f"{harness_submodule.NAME}/ is filled, run python SPHarness/scripts/render_agents.py there."
        )
        done.append(f"Warning: {harness.text}{'' if _main_script(task, 'render_agents.py') else skipped}")
    return True


def _record_base(task: Task, pr: dict[str, Any], done: list[str]) -> None:
    """After a merge: the issue's base label is the PR's base, and the issue is closed when that base is not
    the repository's default branch, where ``Fixes #N`` does not close it. Never stops the clean-up: each failure
    is a ``Warning:`` line that names the command to run by hand."""
    base, issue = pr["base"], task.issue
    problem = task_base.problem(base, task_names.names())
    if problem is not None:
        done.append(
            f"Warning: the PR's base {base!r} is not a base this pipeline uses ({problem}): the issue's base label "
            f"was not set and #{issue} was not closed."
        )
        return
    wanted = task_base.label(base)
    edit = f"gh issue edit {issue} --add-label {wanted}"
    close_args = ["issue", "close", str(issue), "--comment", f"Merged into {base} by #{pr['number']}."]
    close = shlex.join(["gh", *close_args])
    try:
        data = read_issue(issue, "state,labels")
    except (IssueReadError, OSError) as exc:
        done.append(
            f"Warning: issue #{issue} could not be read ({exc}): label it by hand ({edit}, removing any other base: "
            f"label) and, when {base} is not the repository's default branch and the issue is still open, close it "
            f"({close})."
        )
        return
    error = task_base.set_label(task.main_dir, issue, base, data["labels"])
    if error is not None:
        done.append(f"Warning: {error}.")
    elif not task_base.unchanged(data["labels"], base):
        done.append(f"Issue #{issue} labelled {wanted}.")
    # An issue already closed — by Fixes #N on the default branch — needs no default branch read.
    if data["state"].upper() != "OPEN":
        return
    default = run_gh(["repo", "view", "--json", "defaultBranchRef"], check=False, cwd=str(task.main_dir))
    try:
        name = json.loads(default.stdout)["defaultBranchRef"]["name"] if default.returncode == 0 else None
    except ValueError, TypeError, KeyError:
        name = None
    if not isinstance(name, str) or not name:
        done.append(
            f"Warning: the repository's default branch could not be read ({_last_line(default)}): when it is not "
            f"{base} and #{issue} is still open, run {close}."
        )
        return
    if name == base:
        return
    closed = run_gh(close_args, check=False, cwd=str(task.main_dir))
    if closed.returncode != 0:
        done.append(f"Warning: issue #{issue} could not be closed ({_last_line(closed)}): run {close}.")
        return
    done.append(f"Issue #{issue} closed: merged into {base}.")


def _main_script(task: Task, name: str) -> Path | None:
    """The script ``name`` of the main checkout's harness; ``None`` when it is not there, and its step does not run."""
    script = task.main_dir / "SPHarness" / "scripts" / name
    return script if script.is_file() else None


def _main_python(task: Task, step: str, done: list[str]) -> str | None:
    """The main checkout's harness interpreter; ``None`` and a ``Warning:`` line that skips ``step``
    when it is missing."""
    try:
        return harness_env.python(task.main_dir)
    except harness_env.Missing as exc:
        done.append(f"Warning: {step} was skipped: {exc}.")
        return None


def _render_main(task: Task, done: list[str]) -> None:
    """Render main's agents with main's own renderer: the merge may have brought newer templates."""
    script = _main_script(task, "render_agents.py")
    if script is None:
        return
    python = _main_python(task, "the render of main's agents", done)
    if python is None:
        return
    result = run([python, str(script), "--work-dir", str(task.main_dir)], check=False, cwd=str(task.main_dir))
    if result.returncode == 0:
        done.append("Agents rendered on main.")
    else:
        done.append(
            f"Warning: the agents could not be rendered on main ({_last_line(result)}); "
            "run python SPHarness/scripts/render_agents.py there."
        )


def _after_merge(task: Task, done: list[str]) -> None:
    """Run the project's after-merge step in the main checkout, with the worktree's path."""
    script = _main_script(task, "verify.py")
    if script is None:
        return
    python = _main_python(task, "the after-merge step", done)
    if python is None:
        return
    result = run([python, str(script), "--after-merge", str(task.work_dir)], check=False, cwd=str(task.main_dir))
    if result.returncode != 0:
        command = f"python SPHarness/scripts/verify.py --after-merge {task.work_dir}"
        done.append(f"Warning: the after-merge step failed ({_last_line(result)}): {command}, in the main checkout.")
        return
    lines = [line.strip() for line in (result.stdout or "").splitlines() if line.strip()]
    if lines:
        done.append(lines[-1])


def _touches_shipped(task: Task, pr: dict[str, Any], done: list[str]) -> bool:
    """The PR changes a path ``targets.Classes`` calls shipped with the main checkout's setting ``paths``, the
    worktree being about to go; ``False`` when the files are unreadable, and with a ``Warning:`` line when the setting
    is.

    GitHub's list of the PR's files, every page: it has no limit of lines, and a merged PR keeps it.
    """
    files = f"repos/{{owner}}/{{repo}}/pulls/{pr['number']}/files?per_page=100"
    result = run_gh(
        ["api", "--paginate", files, "--jq", ".[].filename"],
        check=False,
        cwd=str(task.main_dir),
    )
    if result.returncode != 0:
        return False
    try:
        classes = targets.Classes(task.main_dir)
        return any(classes.is_shipped(line.strip()) for line in result.stdout.splitlines())
    except project_settings.SettingsError as exc:
        done.append(f"Warning: whether a release ships this change could not be told: bad project settings ({exc}).")
        return False


def _remove_sessions(task: Task, done: list[str]) -> tuple[Path | None, str | None]:
    """Remove the sessions the pipeline started for the task, but the one this run is in; return the record's
    path and that session's id.

    Called before the worktree is removed. The session this
    run is in (``launchers.claude.is_current_session``: its job directory,
    or ``CLAUDE_CODE_SESSION_ID``) is kept: it prints the report, and
    ``close_session`` removes it. Each removal, or why it failed, is a line of ``done``. The
    guard state of every session of the record is deleted, the own one's
    included. The record then keeps only the sessions not
    removed, so that a rerun after a failed worktree removal removes no
    session twice and still finds its own. The path is ``None`` when there
    is no record, or one that cannot be used: it is kept, being the only
    list of the task's sessions. Never stops the run.
    """
    path = sessions.record_path(task.main_dir, task.issue)
    if path is None or not path.exists():
        return None, None
    record, problem = sessions.read(path)
    if problem is not None:
        # Kept, not deleted: it is the only list of the task's sessions.
        done.append(
            f"Warning: the session record {path} could not be used ({problem}), so no session was removed: "
            "list the task's sessions with claude agents and remove each with claude rm <id>."
        )
        return None, None
    own = None
    others = []
    for entry in record["sessions"]:
        if claude_launcher.is_current_session(entry["id"]):
            own = entry["id"]
        else:
            others.append(entry)
    # In parallel: each ``claude rm`` may take its whole timeout, and the
    # finish runs under the caller's command timeout.
    errors = claude_launcher.remove_sessions([entry["id"] for entry in others])
    for entry in record["sessions"]:
        # The guard's files sit beside the record (``sessions.sessions_dir``).
        sessions.forget_guard_state(path.parent, entry["id"])
    removed = set()
    for entry, error in zip(others, errors, strict=True):
        if error is None:
            removed.add(entry["id"])
            done.append(f"Session removed: {entry['title']}.")
        else:
            done.append(
                f"Warning: the session {entry['title']} could not be removed ({error}); "
                f"remove it with claude rm {entry['id']}."
            )
    # Under the record's lock, from its current content: a hand-off may have added a session meanwhile.
    sessions.drop_sessions(path, removed)
    return path, own


def _delete_record(path: Path | None, done: list[str]) -> None:
    """Delete the task's session record, at the path :func:`_remove_sessions` computed before the worktree went."""
    if path is None:
        return
    try:
        path.unlink(missing_ok=True)
    except OSError as exc:
        done.append(f"Warning: the session record {path} could not be deleted ({exc}).")


def _remove_command(session: str) -> str:
    return f"claude rm {session}"


def _close_command(own: str | None, done: Sequence[str]) -> str | None:
    """The command that closes ``own``, the session of a run that removed the worktree; ``None`` to leave it open.

    It stays open when there is no such session, or when the report holds something to act on: a
    warning, or the notice of an archived session with the command that starts its phase again, shown only once.
    """
    if own is None or any(line.startswith("Warning:") or claude_launcher.RESTART_HINT in line for line in done):
        return None
    return _remove_command(own)


# --------------------------------------------------------------------------- #
# The paths
# --------------------------------------------------------------------------- #


def _stopped(stop: Stop, so_far: list[str], pr: dict[str, Any] | None, done: list[str]) -> dict[str, Any]:
    """A clean-up step failed: say what was done before it, and that a rerun picks up from there."""
    lines = [*so_far, f"Then it stopped: {stop.message}.", "Run finish-task again once this is fixed."]
    return _result(stop.status, "\n".join(lines), pr=pr, done=done)


def abandon(task: Task, args: argparse.Namespace, pr: dict[str, Any] | None) -> dict[str, Any]:
    """No PR, or a PR closed unmerged: delete the remote branch and remove the worktree."""
    local = _local_work(task, (pr["base"] if pr else "") or task.setting)
    facts: list[str] = []
    needed: list[str] = []
    if pr is not None:
        facts.append(f"PR #{pr['number']} was closed without being merged.")
        if not args.cleanup_closed_pr:
            needed.append("--cleanup-closed-pr")
    else:
        facts.append(f"{task.branch} has no PR.")
    if any(local.values()):
        # The project's own commits stay on the local branch; the submodule's go with the worktree.
        lost = ["the uncommitted files"] if local["uncommitted"] else []
        if local["harness_unpushed"] and not harness_submodule.is_empty(task.work_dir):
            lost.append(f"the commits inside {harness_submodule.NAME}/")
        loss = f": removing it loses {' and '.join(lost)}" if lost else ""
        facts.append(f"The worktree holds {_describe_local(task, local)}{loss}.")
        if not args.discard_local_work:
            needed.append("--discard-local-work")
    if needed:
        question = " ".join(facts) + " Remove the worktree and the remote branch?"
        answers = [{"answer": "yes", "run": _command(task, args, *needed)}, {"answer": "no", "run": None}]
        return _result("question", question, pr=pr, question=question, answers=answers)
    done: list[str] = []
    try:
        _delete_remote_branch(task, done, pr["base"] if pr else None)
        record, own = _remove_sessions(task, done)
        _remove_worktree(task, done)
    except Stop as stop:
        return _stopped(stop, [facts[0], *done], pr, done)
    _delete_record(record, done)
    done.extend(claude_launcher.sweep_and_warn(task.main_dir))
    return _result(
        "done",
        "\n".join([facts[0], *done, f"The local branch {task.branch} is kept."]),
        pr=pr,
        done=done,
        close_session=_close_command(own, done),
    )


def after_merge(
    task: Task, args: argparse.Namespace, pr: dict[str, Any], local: dict[str, Any], done: list[str]
) -> dict[str, Any]:
    """The PR is merged: everything that follows, in the order that keeps a rerun possible."""
    holds_work = any(local.values())
    if holds_work and not (args.discard_local_work or args.keep_worktree):
        question = (
            f"PR #{pr['number']} is merged, but the worktree holds {_describe_local(task, local)} that are not in it. "
            "Remove the worktree and lose this work?"
        )
        answers = [
            {"answer": "yes", "run": _command(task, args, "--discard-local-work")},
            {"answer": "no, keep the worktree", "run": _command(task, args, "--keep-worktree")},
        ]
        return _result("question", question, pr=pr, done=done, question=question, answers=answers)

    base = pr["base"]
    merged = f"PR #{pr['number']} is merged into {base}."
    # Before the report: it sees the close.
    _record_base(task, pr, done)
    unblocked = _unblocked(task)
    if _update_main(task, base, done):
        _render_main(task, done)
        _after_merge(task, done)
    # release.py ships the project's base, the setting base_branch.
    release = base == task.setting and _touches_shipped(task, pr, done)
    try:
        _delete_remote_branch(task, done, base)
        record, own = _remove_sessions(task, done)
        if args.keep_worktree:
            done.append(f"Worktree kept, with its local work: {task.work_dir}")
        else:
            _remove_worktree(task, done)
    except Stop as stop:
        return _stopped(stop, [merged, *done], pr, done)

    _delete_record(record, done)
    done.extend(claude_launcher.sweep_and_warn(task.main_dir))
    parts = ["\n".join([merged, *done]), unblocked]
    if release:
        parts.append(
            "Production code was merged: run /sph-release from the main checkout "
            "(or claude --agent sph-release there) when you want to ship it."
        )
    if args.keep_worktree and own is not None:
        parts.append(f"This session stays listed until you remove it: {_remove_command(own)}.")
    close = None if args.keep_worktree else _close_command(own, done)
    return _result("done", "\n\n".join(parts), pr=pr, done=done, close_session=close)


def _wait_state_file(task: Task) -> Path | None:
    """Where the waiting time is kept: the worktree's own git directory, which goes with the worktree."""
    result = _git(task.work_dir, "rev-parse", "--absolute-git-dir")
    return Path(result.stdout.strip()) / "sph-finish-wait.json" if result.returncode == 0 else None


def waiting(task: Task, args: argparse.Namespace, pr: dict[str, Any], verdict: dict[str, Any]) -> dict[str, Any]:
    """CI is not finished: say so, or ask once the wait on this head has lasted :data:`ASK_AFTER_S`.

    The wait is counted across runs, from the first one that saw this head
    pending; it starts again when nobody has run finish-task for
    :data:`ASK_AFTER_S` (a session that was closed and reopened later).
    """
    path = _wait_state_file(task)
    state: Any = None
    if path is not None:
        try:
            state = json.loads(path.read_text(encoding="utf-8"))
        except OSError, ValueError:
            state = None
    now = _now()
    try:
        same_wait = state["head_sha"] == verdict["head_sha"] and now - float(state["seen"]) < ASK_AFTER_S
        since, asked = float(state["since"]), int(state["asked"])
    except TypeError, KeyError, ValueError:
        same_wait = False
    if not same_wait:
        since, asked = now, 0
    elapsed = now - since
    ask = elapsed >= (asked + 1) * ASK_AFTER_S
    if ask:
        asked = int(elapsed // ASK_AFTER_S)
    if path is not None:
        try:
            state = {"head_sha": verdict["head_sha"], "since": since, "seen": now, "asked": asked}
            path.write_text(json.dumps(state), encoding="utf-8")
        except OSError:
            pass
    where = f"CI of PR #{pr['number']}: {verdict['detail']}"
    if not ask:
        message = f"{where} (waiting for {int(elapsed // 60)} min)."
        return _result("waiting", message, pr=pr, run_again=_command(task, args))
    question = f"{where}, after {int(elapsed // 60)} minutes of waiting. Keep waiting, stop, or merge anyway?"
    answers = [
        {"answer": "keep waiting", "run": _command(task, args)},
        {"answer": "stop and leave everything as it is", "run": None},
        {"answer": "merge anyway", "run": _command(task, args, "--merge-anyway")},
    ]
    return _result("question", question, pr=pr, question=question, answers=answers)


def _off_record(task: Task, local: dict[str, Any]) -> str | None:
    """What to do when the submodule of the worktree is not at the recorded commit, as after a merge of the base, which
    moves that commit and not the files; its own commits, if any, are saved first."""
    try:
        what = harness_submodule.off_record(task.work_dir)
    except harness_submodule.GitError:
        return None
    if what is None:
        return None
    when = ", once its commits are pushed" if local["harness_unpushed"] else ""
    return f"- {harness_submodule.NAME}/ is not at the commit that the project records{when}: {what}"


def blocked(task: Task, pr: dict[str, Any], verdict: dict[str, Any]) -> dict[str, Any]:
    """An open PR that cannot be merged as it is: what blocks, and what to do."""
    lines = [f"PR #{pr['number']} cannot be merged: {verdict['detail']}."]
    lines += [f"- failed check {check['name']}: {check['link']}" for check in verdict["failed"]]
    hard = [code for code in verdict["blockers"] if code in _BLOCKER_ADVICE]
    then = f"then run {harness_submodule.COMMAND}, " if harness_submodule.is_submodule(task.work_dir) else ""
    advice = dict(_BLOCKER_ADVICE)
    if harness_submodule.is_empty(task.work_dir):
        # It cannot tell where the commit that the PR records is: nothing was made there to push.
        advice["harness-unpushed"] = f"{harness_submodule.NAME}/ is empty, run: {harness_submodule.COMMAND}"
    lines += [f"- {code}: {advice[code].format(pr=pr['number'], base=pr['base'], then=then)}" for code in hard]
    if verdict["local"]["uncommitted"]:
        off_record = _off_record(task, verdict["local"])
        lines += [off_record] if off_record else []
        lines.append("Uncommitted or untracked: " + _shown(verdict["local"]["uncommitted"]))
    lines.append("Nothing was merged or removed. Run finish-task again once this is fixed.")
    if hard:
        lines.append('"merge anyway" does not get past a draft, a conflict or local work.')
    else:
        lines.append('Merging despite a failed check takes the user\'s explicit "merge anyway".')
    return _result("blocked", "\n".join(lines), pr=pr, failed=verdict["failed"])


def _merged(task: Task, pr: dict[str, Any], done: list[str]) -> dict[str, Any]:
    """``pr`` with the base it was merged into: it may have been retargeted on GitHub while the run
    waited for CI. A base that cannot be read keeps the listed one, with a warning."""
    result = run_gh(["pr", "view", str(pr["number"]), "--json", "baseRefName"], check=False, cwd=str(task.work_dir))
    try:
        base = json.loads(result.stdout)["baseRefName"] if result.returncode == 0 else None
    except ValueError, TypeError, KeyError:
        base = None
    if not isinstance(base, str) or not base:
        done.append(
            f"Warning: the base PR #{pr['number']} was merged into could not be read ({_last_line(result)}): "
            f"taking {pr['base']}, the base listed before the merge."
        )
        return pr
    return {**pr, "base": base}


def merge(task: Task, args: argparse.Namespace, pr: dict[str, Any], verdict: dict[str, Any]) -> dict[str, Any]:
    """Merge exactly the head ``verdict`` validated, then clean up."""
    number, head = str(pr["number"]), verdict["head_sha"]
    admin = verdict["status"] != "ready"
    cmd = ["pr", "merge", number, "--merge", "--match-head-commit", head, *(["--admin"] if admin else [])]
    result = run_gh(cmd, check=False, cwd=str(task.work_dir))
    if result.returncode == 0:
        how = " without green checks, on the user's word" if admin else ""
        done = [f"Merged{how}: head {head[:10]}."]
        return after_merge(task, args, _merged(task, pr, done), verdict["local"], done)
    # What the refusal means is read from the PR, never from gh's error text.
    after = pr_ready.evaluate(pr["number"], str(task.work_dir), 0)
    if "merged" in after["blockers"]:
        done = []
        return after_merge(task, args, _merged(task, pr, done), after["local"], done)
    moved = after["status"] == "pending" or (after["status"] == "ready" and after["head_sha"] != head)
    if moved and not admin:
        return waiting(task, args, pr, after)
    message = f"GitHub refused to merge PR #{number}: {_last_line(result)}\nNothing was merged or removed."
    return _result("blocked", message, pr=pr)


def finish(args: argparse.Namespace) -> dict[str, Any]:
    task = resolve_task(args.work_dir)
    # The scripts used below read git and gh from the process's directory.
    os.chdir(task.work_dir)
    pr = find_pr(task)
    if pr is None:
        return abandon(task, args, None)

    verdict = pr_ready.evaluate(pr["number"], str(task.work_dir), 0 if args.merge_anyway else args.wait)
    status, blockers = verdict["status"], verdict["blockers"]
    if status == "error":
        raise Stop("error", f"PR #{pr['number']} could not be read: {verdict['detail']}. Nothing was touched.")
    if "merged" in blockers:
        return after_merge(task, args, pr, verdict["local"], [])
    if "closed" in blockers:
        return abandon(task, args, pr)
    if any(code in _BLOCKER_ADVICE for code in blockers):
        return blocked(task, pr, verdict)
    if status == "ready" or args.merge_anyway:
        return merge(task, args, pr, verdict)
    if status == "pending":
        return waiting(task, args, pr, verdict)
    return blocked(task, pr, verdict)


def main(argv: Sequence[str] | None = None) -> int:
    parser = _Parser(description="Finish a task: merge its PR once CI is green, then clean up.")
    parser.add_argument("--work-dir", default=None, help="The task's worktree (default: the current directory).")
    parser.add_argument("--wait", type=_non_negative, default=WAIT_S, help="Seconds to wait for CI in this run.")
    parser.add_argument("--merge-anyway", action="store_true", help="Merge without green checks.")
    parser.add_argument("--discard-local-work", action="store_true", help="Remove a worktree that holds local work.")
    parser.add_argument("--keep-worktree", action="store_true", help="After a merge, leave the worktree in place.")
    parser.add_argument(
        "--cleanup-closed-pr", action="store_true", help="Clean up although the PR was closed unmerged."
    )
    try:
        args = parser.parse_args(argv)
    except _BadArguments as exc:
        output_json(_result("error", f"bad arguments: {exc}"))
        return EXIT_CODES["error"]
    try:
        result = finish(args)
    except SettingsStop as stop:
        result = {**_result(stop.status, stop.message), **stop.fields}
    except Stop as stop:
        result = _result(stop.status, stop.message)
    except Exception as exc:  # noqa: BLE001 — every outcome is a JSON object
        result = _result("error", f"unexpected error: {exc!r}. Run it again: every step can be repeated.")
    output_json(result)
    return EXIT_CODES[result["status"]]


if __name__ == "__main__":
    sys.exit(main())

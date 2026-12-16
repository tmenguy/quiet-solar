#!/usr/bin/env python3
"""Deterministic review-finding ledger.

The implement agents (``sph-implement-task``, ``sph-implement-setup-task``)
run the review loop on their own PR and record every finding, decision
and state change of its rounds in
``docs/stories/<prefix>-<N>.review_ledger.json`` through this script — the
single writer. Every subcommand takes ``--issue N [--root PATH]`` and
prints JSON.

The loop, one command per step:

- ``next-round`` says what to do next (``action``), with the findings to
  fix or the question to ask;
- ``start-round`` syncs the branch with origin, opens a round and names
  its reviewers and the brief to give them;
- ``consolidate`` keys the merged reviewer findings and writes the
  finding verifier's input files;
- ``add`` records the verifier's answer (``--fallback``: no answer);
- ``triage`` applies the default decisions, ``set`` records the user's —
  on an open finding, or on one the verifier settled without asking;
- ``close-round`` commits the round;
- ``cap`` records the user's answer to a question, or the end of a
  factory loop's unreviewed fix (``--decision fixed``);
- ``followups`` lists what the loop leaves behind, ``followup`` files one
  as a linked issue or drops it;
- ``finish`` commits, pushes and posts the PR comment;
- ``show`` prints the ledger.

Convergence: from round 3 on only a ``must-fix`` is fixed or asked
about; a fix that touches no code opens a ``check`` round — the verifier
alone, no reviewer; and the round cap is extended only while a
``must-fix`` is waiting for its fix.

A breach of a principle of the project, told by its title (``Principle:``,
after an optional ``[discuss] ``), is always the user's: ``add`` refuses a
verified answer that would fix, skip or settle it without asking them, or
hide it behind another finding. It has no follow-up: the answer that stops
the loop (``cap --decision finish``) records one still to fix as kept.

The lane: ``start-round`` records the task's lane in the ledger
(``"lane"``) when it opens round 1 from the issue's labels. A factory
lane (``*-factory``) has a shorter loop: round 1, then at most a
``check`` round 2 of round 1's must-fix fixes; the fixes left at the end
of the reviews are made with no further review (``fix-then-finish``,
then ``cap --decision fixed``), and code committed after the last round
is not reviewed — CI judges it. A ledger without a lane follows the
product rules.

Round lifecycle = git: a *finished* round has the ledger clean vs
``HEAD``; a *started* round has it dirty (or untracked) with >= 1 round
— or, after the last round was recorded, holds decisions or follow-up
records not yet committed.

Exit codes: 0 ok; 1 invalid input / transition / unknown ID / not a repo
/ wrong lifecycle state / a git or GitHub call failed (argparse errors
too); 2 corrupt ledger, or project settings that cannot give the prefix
or the base (QS-521, QS-540: ``bad project settings``, or ``directory not found`` for a
``--root`` that does not exist, its line on stderr). On exit 1/2 stdout
carries ``{"error": "...", ...}``, with a ``hint`` when the next step is
known.
"""

from __future__ import annotations

import argparse
import copy
import json
import re
import shlex
import subprocess
import sys
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any, NoReturn

import create_issue  # type: ignore[import-not-found]
import issue_links  # type: ignore[import-not-found]
import project_settings  # type: ignore[import-not-found]
import targets  # type: ignore[import-not-found]
import task_base  # type: ignore[import-not-found]
import task_names  # type: ignore[import-not-found]

from utils import get_repo_root  # type: ignore[import-not-found]

VERSION = 1
DIFF_CAP = 200
SEVERITIES = ("must-fix", "should-fix", "nice-to-have")
_SEV_RANK = {"nice-to-have": 0, "should-fix": 1, "must-fix": 2}
VERDICTS = ("CONFIRMED", "PLAUSIBLE", "REFUTED")
RELATION_KINDS = ("NEW", "DUPLICATE", "REOPENS", "FLIP-FLOP")
CHECK_STATUSES = ("RESOLVED", "STILL-PRESENT")
MODES = ("verified", "fallback")
REJECTED_BY = ("user", "default-skip", "verifier")
AUTO = "auto"
MAX_REVIEW_ROUNDS = 4
# The last round of a factory task: round 1, then the check of its must-fix fixes.
FACTORY_ROUNDS = 2
# Reviewers whose findings are about the story or the PR, or about a written
# rule or the existing code, not a runtime input.
SCENARIO_EXEMPT = frozenset({"sph-review-acceptance-auditor", "sph-review-regression-proof", "sph-review-fit-auditor"})
# A breach of a principle of the project (``docs/product/principles.md``), told by the start of its title as a
# pre-existing bug and an altitude finding are. The case and the spacing are free: a guard is not lost to a typo.
_BREACH_RE = re.compile(r"\s*(\[discuss\]\s*)?principle\s*:", re.IGNORECASE)
_KEEP_BREACH = "keep it: the principle is knowingly broken here"
_TOP_KEYS = frozenset({"mode", "checks", "findings"})
_TOP_OPTIONAL = frozenset({"dropped"})
_CHECK_KEYS = frozenset({"ref", "status", "evidence"})
_CONSOLIDATED_KEYS = ("key", "source", "severity", "where", "title")
_FINDING_KEYS = frozenset({*_CONSOLIDATED_KEYS, "verdict", "evidence", "reproduces_when", "relation", "note"})
_FINDING_OPTIONAL = frozenset({"needs_user", "grave_if_true", "settled"})
_RELATION_KEYS = frozenset({"kind", "ref"})
_RETARGET = (
    "reported_severity",
    "severity_action",
    "severity",
    "where",
    "verdict",
    "evidence",
    "reproduces_when",
    "note",
    "needs_user",
    "grave_if_true",
    "settled",
)
# The flags a round can be opened with; stored on the round so an interrupted
# round is redone as it was asked for.
ROUND_FLAGS = ("force-full", "fixed-no-commit")
_WHERE_RE = re.compile(r"^(?P<path>[^\s:]+)(:\d+(-\d+)?)?$")
_LIVE = ("accepted", "resolved")
_GH_ERRORS = (issue_links.LinkError, OSError, subprocess.SubprocessError)
_SCRIPT = "python SPHarness/scripts/review_ledger.py"


class LedgerError(Exception):
    """An exit-1/2 condition; ``payload`` is printed as JSON."""

    def __init__(self, code: int, message: str, **extra: Any) -> None:
        super().__init__(message)
        self.code = code
        self.payload = {"error": message, **extra}


def _fail(message: str, **extra: Any) -> NoReturn:
    raise LedgerError(1, message, **extra)


@dataclass
class _Ctx:
    root: Path
    issue: int
    # QS-540: the branches the loop never runs on — main, master and the project's setting base_branch.
    protected: frozenset[str]

    @property
    def rel(self) -> str:
        return task_names.names().ledger_path(self.issue)

    @property
    def path(self) -> Path:
        return self.root / self.rel

    @property
    def excludes(self) -> list[str]:
        return [f":(exclude){self.rel}"]


def _git(root: Path, *args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(["git", *args], cwd=str(root), capture_output=True, text=True, check=False)


def _gh(ctx: _Ctx, *args: str, stdin: str | None = None) -> str:
    """The stdout of ``gh <args>`` run in the worktree; exit 1 when it fails."""
    try:
        proc = subprocess.run(
            ["gh", *args], cwd=str(ctx.root), capture_output=True, text=True, check=False, input=stdin
        )
    except OSError as exc:
        raise LedgerError(1, f"gh {args[0]} {args[1]} could not run", detail=str(exc)) from exc
    if proc.returncode != 0:
        _fail(f"gh {args[0]} {args[1]} failed", detail=proc.stderr.strip())
    return proc.stdout


def resolve_root(arg: str | None) -> Path:
    try:
        base = Path(arg) if arg is not None else get_repo_root()
        proc = subprocess.run(
            ["git", "-C", str(base), "rev-parse", "--show-toplevel"], capture_output=True, text=True, check=True
        )
    except (subprocess.CalledProcessError, OSError) as exc:
        raise LedgerError(1, "not a git repo") from exc
    return Path(proc.stdout.strip())


# --- storage seam -----------------------------------------------------------


def load(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {"version": VERSION, "rounds": [], "findings": []}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except ValueError as exc:
        raise LedgerError(2, "corrupt ledger: invalid JSON", path=str(path)) from exc
    if not isinstance(data, dict) or data.get("version") != VERSION:
        raise LedgerError(2, "corrupt ledger: missing or unsupported version", path=str(path))
    if not isinstance(data.get("rounds"), list) or not isinstance(data.get("findings"), list):
        raise LedgerError(2, "corrupt ledger: rounds/findings must be lists", path=str(path))
    return data


def save(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


# --- lifecycle ----------------------------------------------------------------


def _dirty(ctx: _Ctx) -> bool:
    return bool(_git(ctx.root, "status", "--porcelain", "--untracked-files=all", "--", ctx.rel).stdout.strip())


def _other_changes(ctx: _Ctx) -> list[str]:
    """The paths the worktree changes besides the ledger (untracked files included)."""
    status = _git(ctx.root, "status", "--porcelain", "--untracked-files=all", "--", ".", *ctx.excludes).stdout
    return [line[3:] for line in status.splitlines() if line.strip()]


def _commit_ledger(ctx: _Ctx, message: str) -> bool:
    """Commit the ledger alone when it differs from ``HEAD``; ``False`` when there was nothing to commit."""
    if not _dirty(ctx):
        return False
    for args in (("add", "--", ctx.rel), ("commit", "-q", "-m", message, "--", ctx.rel)):
        proc = _git(ctx.root, *args)
        if proc.returncode != 0:
            _fail("the ledger could not be committed", detail=proc.stderr.strip())
    return True


def _branch(ctx: _Ctx) -> str:
    """The branch under review. The loop commits and pushes it, so it is never the default branch."""
    branch = _git(ctx.root, "branch", "--show-current").stdout.strip()
    if not branch:
        _fail("no current branch (detached HEAD)")
    if branch in ctx.protected:
        _fail(f"the review loop runs on a task branch, not on `{branch}`")
    return branch


def _push(ctx: _Ctx) -> None:
    push = _git(ctx.root, "push", "--quiet", "origin", _branch(ctx))
    if push.returncode != 0:
        _fail("git push failed", detail=push.stderr.strip())


def _sync(ctx: _Ctx) -> str:
    """Make origin and the local branch one commit, and return it.

    The reviewers and the verifier read the worktree, and the PR shows
    origin: a round is opened only when both are the commit under review.
    A local branch that is ahead (the ledger commit of a round, a fix) is
    pushed; one that is behind or has diverged is the user's to settle.
    """
    other = _other_changes(ctx)
    if other:
        _fail(
            "the worktree has uncommitted changes besides the ledger",
            files=other,
            hint="ask the user to commit or stash them, then run next-round again",
        )
    branch = _branch(ctx)
    fetch = _git(ctx.root, "fetch", "--quiet", "origin", branch)
    if fetch.returncode != 0:
        _fail("git fetch failed", detail=fetch.stderr.strip())
    local, remote = _commit_sha(ctx, "HEAD"), _commit_sha(ctx, "FETCH_HEAD")
    if local == remote:
        return local
    if _git(ctx.root, "merge-base", "--is-ancestor", remote, local).returncode == 0:
        _push(ctx)
        return local
    if _git(ctx.root, "merge-base", "--is-ancestor", local, remote).returncode == 0:
        _fail("the local branch is behind origin", hint="run `git pull --ff-only`, then next-round again")
    _fail("the local branch and origin have diverged", hint="ask the user how to reconcile them")


def _task_axes(issue: int) -> dict[str, str]:
    """The task's ``kind``, ``target`` and ``lane``, from its issue's labels; exit 1 when they cannot be read."""
    try:
        labels = issue_links.read_links(issue)["labels"]
    except _GH_ERRORS as exc:
        raise LedgerError(1, f"the labels of issue #{issue} could not be read", detail=str(exc) or repr(exc)) from exc
    axes = targets.parse_axes(labels)
    if not axes["lane"]:
        _fail(f"issue #{issue} does not declare its lane: one kind:* and one target:* label", labels=labels)
    return axes


def _committed_unfinished(data: dict[str, Any]) -> list[str]:
    """IDs still ``open`` in a ledger whose last round was added."""
    if not data["rounds"] or not data["rounds"][-1].get("added"):
        return []
    return [f["id"] for f in data["findings"] if f["state"] == "open"]


def _require_started(
    ctx: _Ctx, data: dict[str, Any], *, added: bool, recover: bool = False, reopen: bool = False
) -> dict[str, Any]:
    """The started round. ``recover`` (``set`` only) also accepts a *committed
    unfinished* round — a clean ledger whose last round still has ``open``
    findings — so the CLI itself can decide them. ``reopen`` (``set`` on a
    settled finding) accepts any recorded round, a committed one included."""
    if not data["rounds"] or not (reopen or _dirty(ctx) or (recover and _committed_unfinished(data))):
        _fail("no started round (run start-round first)")
    last = data["rounds"][-1]
    if bool(last.get("added")) is not added:
        state = "already added" if last.get("added") else "not added yet"
        _fail(f"findings {state} for round {last['n']}")
    return last


def _note(fid_round: int, state: str | None, to: str, note: str) -> dict[str, Any]:
    return {"round": fid_round, "from": state, "to": to, "note": note}


# --- start-round --------------------------------------------------------------


def _diff_rc(ctx: _Ctx, base: str, head: str) -> int:
    """``git diff --quiet`` on the code (the ledger excluded): 0 same, 1 differs, else a git error."""
    return _git(ctx.root, "diff", "--quiet", base, head, "--", ".", *ctx.excludes).returncode


def _changed_since(ctx: _Ctx, base: str, head: str) -> bool:
    """Code (the ledger excluded) differs between ``base`` and ``head``; git error → changed."""
    return _diff_rc(ctx, base, head) != 0


# A changed path under one of these is *text*; any other path is code — the
# tests that pin that text (``SPHarness/tests/agents/``, ``SPHarness/tests/docs/``) included, so that a
# reviewer reads every change to an assertion. ``CODE_UNDER_TEXT`` names the exact
# paths under them that are code all the same: ``SPHarness/docs/method.md``, which the
# root ``AGENTS.md`` imports, is reviewed as ``AGENTS.md`` is.
TEXT_PREFIXES = ("docs/", "SPHarness/docs/", "SPHarness/scripts/agent_templates/")
CODE_UNDER_TEXT = ("SPHarness/docs/method.md",)


def _text_only(ctx: _Ctx, base: str, head: str, *, empty: bool = False) -> bool:
    """Every path changed between ``base`` and ``head`` (the ledger excluded) is text.

    Text is agent templates and docs (``TEXT_PREFIXES``) but the exact paths
    of ``CODE_UNDER_TEXT`` (the method page, reviewed as the root ``AGENTS.md`` is);
    the tests that pin their wording are code. This is its own axis: not ``targets.classify``
    (product / factory) and not the quality gate's dev-only list — a change
    under ``SPHarness/scripts/`` is factory and dev-only, and it is code here.

    A git error is "not text-only". So is no changed path at all, unless
    ``empty`` says a change that touched nothing counts (a fix declared
    with no commit). Renames are read as a delete and an add, so a file
    moved out of the code is a code change.
    """
    proc = _git(ctx.root, "diff", "--name-only", "--no-renames", "-z", base, head, "--", ".", *ctx.excludes)
    if proc.returncode != 0:
        return False
    paths = [path for path in proc.stdout.split("\0") if path]
    if not paths:
        return empty
    if any(path in CODE_UNDER_TEXT for path in paths):
        return False
    return all(path.startswith(TEXT_PREFIXES) for path in paths)


def _not_a_delta_base(ctx: _Ctx, base: str, head: str) -> str | None:
    """Why the diff ``base..head`` cannot stand for the change since ``base``; ``None`` when it can."""
    anc = _git(ctx.root, "merge-base", "--is-ancestor", base, head).returncode
    if anc == 1:
        return "base not an ancestor"
    if anc != 0:
        return "base unknown"
    if _git(ctx.root, "rev-list", "--merges", f"{base}..{head}").stdout.strip():
        return "merge commit since base"
    return None


# The routing lives in one place — ``next-round`` (it sends an open finding
# to ``triage``); the hint only points there.
_RECOVERY_HINT = "run `review_ledger.py next-round` and do the action it returns"


def _roster(bug_product: bool, mode: str, n: int) -> list[str]:
    """The reviewers of round ``n``; the bug × product lane has its own.

    The fit auditor runs in round 1 only: its findings are should-fix by
    design, fixed in round 1.
    """
    hunters = ["sph-review-edge-case-hunter", "sph-review-correctness-hunter"]
    if mode == "check":
        return []
    if mode == "delta":
        return hunters
    fit = ["sph-review-fit-auditor"] if n == 1 else []
    return [*hunters, *fit, "sph-review-regression-proof" if bug_product else "sph-review-acceptance-auditor"]


def _factory(data: dict[str, Any]) -> bool:
    """The ledger's recorded lane is a factory one; a ledger without a lane follows the product rules."""
    lane = data.get("lane")
    return isinstance(lane, str) and lane.endswith("-factory")


def _recovery_copy(ctx: _Ctx) -> dict[str, Any] | None:
    """The dirty working ledger when it holds uncommitted recovery decisions, else ``None``.

    Recovery: the ledger at ``HEAD`` is a committed-unfinished
    round and the working copy is that same round with ``set`` decisions on
    top — it loads and its ``rounds`` equal the committed ones (``set``
    changes findings only). Anything else — deleted, corrupt, or another
    shape — is an ordinary unfinished copy and is discarded.
    """
    proc = _git(ctx.root, "show", f"HEAD:{ctx.rel}")
    if proc.returncode != 0:
        return None
    try:
        committed = json.loads(proc.stdout)
        working = load(ctx.path)
    except ValueError, LedgerError:
        return None
    if not isinstance(committed, dict) or not isinstance(committed.get("findings"), list):
        return None
    if committed.get("rounds") != working["rounds"] or not _committed_unfinished(committed):
        return None
    return working


def _commit_sha(ctx: _Ctx, rev: str) -> str:
    """Full SHA of ``rev`` — exit 1 on an unknown commit (never passed raw to git diff)."""
    proc = _git(ctx.root, "rev-parse", "--verify", "--quiet", "--end-of-options", f"{rev}^{{commit}}")
    if proc.returncode != 0:
        _fail("unknown commit", head=rev)
    return proc.stdout.strip()


def _working_copy(ctx: _Ctx) -> dict[str, Any] | None:
    """The ledger as it is on disk, or ``None`` when it does not load."""
    try:
        return load(ctx.path)
    except LedgerError:
        return None


def _merge_base(ctx: _Ctx, head: str) -> str:
    """The commit where ``head`` left the PR's base branch, fetched first; exit 1 when the base cannot be read.

    The same ``head`` gives the same commit even when the base moved on, so a
    round's brief and the verifier's diff are one text with nothing stored.
    """
    branch = _gh(ctx, "pr", "view", "--json", "baseRefName", "--jq", ".baseRefName").strip()
    fetch = _git(ctx.root, "fetch", "--quiet", "origin", f"refs/heads/{branch}")
    if fetch.returncode != 0:
        _fail(f"git fetch of the PR's base {branch} failed", detail=fetch.stderr.strip())
    proc = _git(ctx.root, "merge-base", _commit_sha(ctx, "FETCH_HEAD"), head)
    if proc.returncode != 0:
        _fail(f"the PR's base {branch} and {head} have no common commit", detail=proc.stderr.strip())
    return proc.stdout.strip()


def _diff_args(ctx: _Ctx, base: str, head: str, *options: str) -> list[str]:
    """``git`` arguments of the diff ``base..head``, the ledger left out."""
    return ["diff", *options, f"{base}..{head}", "--", ".", *ctx.excludes]


def _pr_diff_args(ctx: _Ctx, merge_base: str, head: str) -> list[str]:
    """``git`` arguments of the whole PR's diff. No limit of size, unlike GitHub's; a deleted file is one header."""
    return _diff_args(ctx, merge_base, head, "--irreversible-delete")


def _brief(
    ctx: _Ctx, rnd: dict[str, Any], base: str | None, merge_base: str, roster: list[str], first_head: str
) -> str:
    """What every reviewer of the round is told — the same text for all of them."""
    whole = shlex.join(["git", *_pr_diff_args(ctx, merge_base, rnd["head"])])
    deleted = f"a deleted file shows by its name alone, read it with `git show {merge_base}:<path>`"
    if base is None:
        diff = [f"Diff to review: `{whole}`", f"In that diff, {deleted}."]
    else:
        since = shlex.join(["git", *_diff_args(ctx, base, rnd["head"])])
        diff = [f"Diff to review: `{since}`", f"Diff of the whole PR: `{whole}` ({deleted})."]
    lines = [
        f"Review round {rnd['n']} ({rnd['mode']}) of {task_names.names().ref(ctx.issue)}, head {rnd['head']}.",
        *diff,
        f"Story: {task_names.names().story_path(ctx.issue)}",
        f"Ignore {ctx.rel}: it is review bookkeeping, not code.",
    ]
    if "sph-review-regression-proof" in roster:
        # Everything changed after round 1 is a review fix: the regression-proof
        # reviewer does not hold it against the diagnosis's file list.
        names = _git(ctx.root, "diff", "--name-only", f"{first_head}..{rnd['head']}").stdout.split()
        lines.append("Explained files (changed by review fixes): " + ", ".join(sorted({ctx.rel, *names})))
    return "\n".join(lines)


def cmd_start_round(ctx: _Ctx, args: argparse.Namespace) -> dict[str, Any]:
    head = _sync(ctx)
    discarded = False
    interrupted: bytes | None = None  # the ledger of the unfinished round this call discards
    flags = {name for name, given in zip(ROUND_FLAGS, (args.force_full, args.fixed_no_commit), strict=True) if given}
    working = _recovery_copy(ctx) if _dirty(ctx) else None
    if working is not None:
        _fail(
            f"round {working['rounds'][-1]['n']} committed unfinished; recovery decisions are not committed yet",
            round=working["rounds"][-1]["n"],
            open=[f["id"] for f in working["findings"] if f["state"] == "open"],
            changed_since_round=_changed_since(ctx, working["rounds"][-1]["head"], head),
            hint=_RECOVERY_HINT,
            discarded=False,
        )
    if _dirty(ctx):
        pending = _working_copy(ctx)
        if pending is not None and pending["rounds"]:
            unfinished = pending["rounds"][-1]
            if unfinished.get("added"):
                # Recorded (and maybe decided, or capped) but not committed: never reset it —
                # ``triage`` finishes that round. Only a round that was started and never
                # recorded is redone.
                _fail(
                    f"round {unfinished['n']} is recorded but not committed",
                    round=unfinished["n"],
                    hint=_RECOVERY_HINT,
                    discarded=False,
                )
            # Redo the interrupted round as it was asked for.
            flags |= {name for name in unfinished.get("flags") or [] if name in ROUND_FLAGS}
            interrupted = ctx.path.read_bytes()
        if _git(ctx.root, "cat-file", "-e", f"HEAD:{ctx.rel}").returncode == 0:
            restore = _git(ctx.root, "checkout", "HEAD", "--", ctx.rel)
        else:
            restore = _git(ctx.root, "rm", "-q", "--cached", "--ignore-unmatch", "--", ctx.rel)
            if restore.returncode == 0:
                ctx.path.unlink(missing_ok=True)
        if restore.returncode != 0 or _dirty(ctx):
            _fail("could not discard the unfinished round", stderr=restore.stderr.strip())
        discarded = True
    data = load(ctx.path)
    rounds = data["rounds"]
    common = {"discarded": discarded}
    if rounds and not rounds[-1].get("added"):
        # The ledger is clean here (a dirty unfinished round was discarded above), so this
        # round was committed by hand between start-round and add: stop, never loop on it
        # (``no-change``) nor stack a new round on top of it.
        _fail(
            f"round {rounds[-1]['n']} was committed before its findings were recorded",
            round=rounds[-1]["n"],
            hint="hand-made state: remove that round from the ledger's history (revert its commit), then run next-round",
            **common,
        )
    if rounds:
        open_ids = [f["id"] for f in data["findings"] if f["state"] == "open"]
        if open_ids:
            _fail(
                f"round {rounds[-1]['n']} committed unfinished",
                round=rounds[-1]["n"],
                open=open_ids,
                changed_since_round=_changed_since(ctx, rounds[-1]["head"], head),
                hint=_RECOVERY_HINT,
                **common,
            )
    forced = bool(flags)
    closed = data.get("closed")
    left_as_is = isinstance(closed, dict) and bool(rounds) and closed.get("round") == rounds[-1]["n"]
    if rounds and flags == {"force-full"} and not left_as_is:
        # A round asked for while the last round's accepted findings are not fixed would only
        # reopen them one round later. A fix that left no commit is declared with
        # --fixed-no-commit, which lifts the refusal. After a ``cap --decision finish`` the
        # user chose to leave them: a later "Review again" is served.
        unfixed = [
            f["id"] for f in data["findings"] if f["state"] == "accepted" and f["decided_round"] == rounds[-1]["n"]
        ]
        if unfixed and not _changed_since(ctx, rounds[-1]["head"], head):
            _fail(
                f"round {rounds[-1]['n']} has accepted findings that are not fixed yet",
                round=rounds[-1]["n"],
                fix=unfixed,
                hint="fix them first (next-round answers fix-then-review); "
                "a fix that left no commit is declared with --fixed-no-commit",
                **common,
            )

    if rounds and _factory(data):
        _refuse_a_factory_round(data)

    def new_round(n: int, mode: str, base: str | None, reason: str | None) -> dict[str, Any]:
        # Without a flag the roster follows the task's lane: the one the ledger recorded,
        # else the issue's labels — recorded when they open round 1.
        bug_product = args.bug_product
        if bug_product is None and isinstance(data.get("lane"), str):
            bug_product = data["lane"] == "bug-product"
        elif bug_product is None and mode != "check":
            lane = _task_axes(ctx.issue)["lane"]
            bug_product = lane == "bug-product"
            if n == 1:
                data["lane"] = lane
        roster = _roster(bool(bug_product), mode, n)
        try:
            merge_base = _merge_base(ctx, head) if roster else None
        except LedgerError:
            # No round is written; the one being redone is put back, or what it was asked for would be lost.
            if interrupted is not None:
                ctx.path.write_bytes(interrupted)
            raise
        rnd = {
            "n": n,
            "head": head,
            "added": False,
            "mode": mode,
            "flags": [name for name in ROUND_FLAGS if name in flags],
        }
        rounds.append(rnd)
        save(ctx.path, data)
        return {
            "status": "new",
            **common,
            "round": n,
            "mode": mode,
            "base": base,
            "head": head,
            "reason": reason,
            "roster": roster,
            "brief": _brief(ctx, rnd, base, merge_base, roster, rounds[0]["head"]) if merge_base else None,
        }

    if not rounds:
        return new_round(1, "full", None, None)
    last = rounds[-1]
    changed = _changed_since(ctx, last["head"], head)
    n = last["n"] + 1
    if not changed and not forced:
        return {
            "status": "no-change",
            **common,
            "round": last["n"],
            "mode": None,
            "base": None,
            "head": head,
            "reason": None,
            "roster": [],
            "brief": None,
            "hint": "nothing to review on this head: run next-round again",
        }
    # A ``check`` round has no reviewer: the verifier alone checks the fix of the
    # last round. It needs a fix to check — a text-only change after a round that accepted
    # nothing is new text, and reviewers read it (a ``delta`` round).
    to_check = any(f["state"] == "accepted" and f["decided_round"] == last["n"] for f in data["findings"])
    mode, base, reason = "full", None, None
    if _factory(data):
        # Round 2 of a factory task (the only one ``_refuse_a_factory_round`` lets through) checks round 1's fixes.
        mode, base, reason = "check", last["head"], "factory task: the verifier checks round 1's fixes"
    elif "fixed-no-commit" in flags:
        reason = "fixed without a commit"
        if (
            n >= 3
            and "force-full" not in flags
            and to_check
            and _not_a_delta_base(ctx, last["head"], head) is None
            and _text_only(ctx, last["head"], head, empty=True)
        ):
            mode, base = "check", last["head"]  # no code changed, so no reviewer is started
    elif forced:
        reason = "forced"
    elif n >= 3:
        reason = _not_a_delta_base(ctx, last["head"], head)
        if reason is None:
            mode, base = "delta", last["head"]
            if to_check and _text_only(ctx, last["head"], head):
                mode, reason = "check", "text-only change"
    return new_round(n, mode, base, reason)


def _accepted_must_fix(data: dict[str, Any], n: int) -> bool:
    """Round ``n`` accepted a must-fix that is still waiting for its fix (or its check)."""
    return any(
        f["state"] == "accepted" and f["decided_round"] == n and f["severity"] == "must-fix" for f in data["findings"]
    )


def _refuse_a_factory_round(data: dict[str, Any]) -> None:
    """A factory task has a round 2 only to check round 1's must-fix fixes, and never a round 3."""
    hint = "run next-round: a factory task's review ends without another round"
    n = data["rounds"][-1]["n"] + 1
    if n > FACTORY_ROUNDS:
        _fail(f"a factory task has no round {n}: round {FACTORY_ROUNDS} is its last review", hint=hint)
    if not _accepted_must_fix(data, 1):
        _fail("a factory task's round 2 checks round 1's must-fix fixes: round 1 accepted no must-fix", hint=hint)


# --- add: parsing and validation ---------------------------------------------


def _pairs(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for key, value in pairs:
        if key in out:
            _fail("duplicate key", key=key)
        out[key] = value
    return out


def _keys(obj: Any, allowed: frozenset[str], where: str, optional: frozenset[str] = frozenset()) -> None:
    if not isinstance(obj, dict):
        _fail(f"{where}: expected an object")
    missing = sorted(allowed - obj.keys())
    if missing:
        _fail(f"{where}: missing key", key=missing[0])
    unknown = sorted(obj.keys() - allowed - optional)
    if unknown:
        _fail(f"{where}: unknown key", key=unknown[0])


def _enum(value: Any, allowed: tuple[str, ...], where: str, key: str, nullable: bool = False) -> None:
    if value is None and nullable:
        return
    if not isinstance(value, str) or value not in allowed:
        _fail(f"{where}: bad value for {key}", key=key, value=value)


def _text(value: Any, where: str, key: str, nullable: bool = False) -> None:
    if value is None and nullable:
        return
    if not isinstance(value, str) or not value.strip():
        _fail(f"{where}: {key} must be a non-empty string", key=key)


def _validate(obj: Any, snapshot: dict[str, dict[str, Any]], keys: list[str]) -> None:
    _keys(obj, _TOP_KEYS, "object", _TOP_OPTIONAL)
    mode = obj["mode"]
    _enum(mode, MODES, "object", "mode")
    for key in ("checks", "findings"):
        if not isinstance(obj[key], list):
            _fail(f"object: {key} must be a list", key=key)
    dropped = obj.get("dropped", [])
    if not isinstance(dropped, list) or not all(isinstance(d, str) and d.strip() for d in dropped):
        _fail("object: dropped must be a list of non-empty strings", key="dropped")
    if dropped:
        _fail("consolidation dropped findings", dropped=dropped)
    # ``graded`` is the verifier's final severity: required in a verified
    # round, absent from a fallback one (nothing was graded).
    finding_keys = _FINDING_KEYS | {"graded"} if mode == "verified" else _FINDING_KEYS
    if mode == "fallback" and obj["checks"]:
        _fail("object: a fallback round checks nothing (checks must be [])", key="checks")
    accepted = {fid for fid, f in snapshot.items() if f["state"] == "accepted"}
    seen_refs: set[str] = set()
    for i, check in enumerate(obj["checks"]):
        where = f"checks[{i}]"
        _keys(check, _CHECK_KEYS, where)
        _text(check["ref"], where, "ref")
        if check["ref"] not in accepted:
            _fail(f"{where}: ref is not an accepted finding", key="ref", id=check["ref"])
        if check["ref"] in seen_refs:
            _fail(f"{where}: duplicate check ref", key="ref", id=check["ref"])
        seen_refs.add(check["ref"])
        _enum(check["status"], CHECK_STATUSES, where, "status")
        _text(check["evidence"], where, "evidence")
    if mode == "verified" and seen_refs != accepted:
        _fail("checks must cover every accepted finding", key="checks", missing=sorted(accepted - seen_refs))
    seen_keys: set[str] = set()
    for i, f in enumerate(obj["findings"]):
        where = f"findings[{i}]"
        _keys(f, finding_keys, where, _FINDING_OPTIONAL)
        for key in ("key", "source", "where", "title"):
            _text(f[key], where, key)
        if f["key"] in seen_keys:
            _fail(f"{where}: duplicate finding key", key="key", value=f["key"])
        seen_keys.add(f["key"])
        _enum(f["severity"], SEVERITIES, where, "severity")
        _enum(f["verdict"], VERDICTS, where, "verdict", nullable=True)
        for key in ("evidence", "reproduces_when", "note"):
            _text(f[key], where, key, nullable=True)
        if mode == "verified":
            _enum(f["graded"], SEVERITIES, where, "graded")
        needs_user = f.get("needs_user", False)
        for key in _FINDING_OPTIONAL:
            if not isinstance(f.get(key, False), bool):
                _fail(f"{where}: {key} must be a boolean", key=key)
        if f.get("grave_if_true") and f["verdict"] != "PLAUSIBLE":
            _fail(f"{where}: grave_if_true is for a PLAUSIBLE finding only", key="grave_if_true")
        if f.get("settled") and f["note"] is None:
            _fail(f"{where}: a settled finding needs a note: the choice and its alternative", key="settled")
        rel = f["relation"]
        _keys(rel, _RELATION_KEYS, f"{where}.relation")
        _enum(rel["kind"], RELATION_KINDS, f"{where}.relation", "kind")
        if rel["kind"] != "NEW":
            _text(rel["ref"], f"{where}.relation", "ref")
        verified = f["verdict"] is not None
        if verified != (f["evidence"] is not None):
            _fail(f"{where}: evidence must be non-null iff verdict is non-null", key="evidence")
        if mode == "fallback" and verified:
            _fail(f"{where}: fallback findings are never verified", key="verdict")
        if mode == "fallback" and rel["kind"] != "NEW":
            _fail(f"{where}: fallback findings are NEW only", key="relation")
        if f["verdict"] == "REFUTED" and rel["kind"] in ("REOPENS", "FLIP-FLOP"):
            _fail(f"{where}: a REFUTED finding can only relate NEW or DUPLICATE", key="relation")
        if f["verdict"] == "REFUTED" and needs_user:
            _fail(f"{where}: a REFUTED finding cannot need the user", key="needs_user")
        if mode == "verified":
            _validate_graded(f, where, verified, snapshot)
    if seen_keys != set(keys):
        _fail(
            "findings must cover every consolidated key exactly once",
            key="keys",
            missing=sorted(set(keys) - seen_keys),
            extra=sorted(seen_keys - set(keys)),
        )


def _is_breach(title: str) -> bool:
    """Whether a finding with this title reports a breach of a principle."""
    return _BREACH_RE.match(title) is not None


def _validate_breach(f: dict[str, Any], where: str, snapshot: dict[str, dict[str, Any]]) -> None:
    """A breach of a principle is the user's decision: refuse an answer that would settle it without asking them.

    It relates only to a finding about the same breach: behind another one
    it would be suppressed, or asked without the principle. Nor is it the
    repeat of a breach that was rejected with no answer of the user.
    """
    if f.get("settled"):
        _fail(f"{where}: a breach of a principle is never settled without the user", key="settled")
    if f["verdict"] is None:
        _fail(f"{where}: a breach of a principle needs a verdict", key="verdict")
    if f["verdict"] == "CONFIRMED" and f["graded"] != "must-fix":
        _fail(f"{where}: a confirmed breach of a principle must be graded must-fix", key="graded")
    if f["verdict"] == "CONFIRMED" and not f.get("needs_user"):
        _fail(f"{where}: a confirmed breach of a principle needs needs_user: true", key="needs_user")
    if f["verdict"] == "PLAUSIBLE" and not f.get("grave_if_true"):
        _fail(f"{where}: a plausible breach of a principle needs grave_if_true: true", key="grave_if_true")
    kind, target = f["relation"]["kind"], snapshot.get(f["relation"]["ref"])
    if f["verdict"] == "REFUTED" or kind == "NEW" or target is None:
        return
    if not _is_breach(target["title"]):
        _fail(f"{where}: a breach of a principle is NEW: {target['id']} is not about a principle", key="relation")
    if kind == "DUPLICATE" and target["state"] == "rejected" and not _rejected_by_the_user(target):
        _fail(f"{where}: a breach of a principle is NEW: the user never answered {target['id']}", key="relation")


def _validate_graded(f: dict[str, Any], where: str, verified: bool, snapshot: dict[str, dict[str, Any]]) -> None:
    """The severity-grid rules of a verified finding (the grid itself is the verifier's)."""
    breach = _is_breach(f["title"])
    if breach:
        _validate_breach(f, where, snapshot)
    sev, graded = f["severity"], f["graded"]
    if not verified and (sev != "nice-to-have" or graded != "nice-to-have"):
        _fail(f"{where}: a must/should finding needs a verdict", key="verdict")
    if graded == "must-fix" and f["verdict"] != "CONFIRMED":
        _fail(f"{where}: must-fix requires the verdict CONFIRMED", key="graded")
    exempt = breach or f["source"] in SCENARIO_EXEMPT
    if f["reproduces_when"] is None and graded != "nice-to-have" and not exempt:
        _fail(f"{where}: a finding without reproduces_when must be graded nice-to-have", key="graded")


# --- add: reconciliation ------------------------------------------------------


def _effective(el: dict[str, Any]) -> str:
    """The final severity: the verifier's ``graded``; the reported one in a fallback round."""
    return el.get("graded") or el["severity"]


def _severity_action(el: dict[str, Any]) -> str:
    """``keep`` / ``demote`` / ``promote`` — derived by comparing ``graded`` to the reported severity."""
    delta = _SEV_RANK[_effective(el)] - _SEV_RANK[el["severity"]]
    return "keep" if delta == 0 else ("promote" if delta > 0 else "demote")


def _id_num(fid: str) -> int:
    return int(fid[2:])


def _superseder(fid: str, snapshot: dict[str, dict[str, Any]]) -> str | None:
    """The live head of ``fid``'s supersede chain, or ``None``.

    Each hop is the newest FLIP-FLOP finding that refs the current one and
    was accepted (live or itself superseded since); the walk stops at the
    first live one. A cycle or a dead end yields ``None``.
    """
    seen = {fid}
    current = fid
    while True:
        cands = [
            f["id"]
            for f in snapshot.values()
            if f.get("relation")
            and f["relation"]["kind"] == "FLIP-FLOP"
            and f["relation"]["ref"] == current
            and f["state"] in (*_LIVE, "superseded")
        ]
        if not cands:
            return None
        current = max(cands, key=_id_num)
        if current in seen:
            return None
        if snapshot[current]["state"] in _LIVE:
            return current
        seen.add(current)


def _resolve(el: dict[str, Any], snapshot: dict[str, dict[str, Any]]) -> tuple[Any, ...]:
    """Plan for one element: ``(create, effect, relation, note)``, ``(duplicate, ref)`` or ``(target, ref, kind)``."""
    kind, ref = el["relation"]["kind"], el["relation"]["ref"]
    if kind == "NEW":
        return ("create", "new", None, None)

    def down(why: str) -> tuple[Any, ...]:
        return ("create", "new-downgraded", None, f"relation-invalid: {kind} {ref}: {why}")

    target = snapshot.get(ref)
    if target is None:
        return down("unknown ref")
    state = target["state"]
    if kind == "DUPLICATE":
        if state == "open":
            return down("ref is open")
        if _SEV_RANK[_effective(el)] > _SEV_RANK[target["severity"]]:
            if _is_breach(el["title"]) and _rejected_by_the_user(target):
                # The breach the user kept, now proven: asked again as the same finding, their decision first.
                return ("target", ref, "FLIP-FLOP")
            return down("severity escalated")
        return ("duplicate", ref)
    if state == "superseded":
        sup = _superseder(ref, snapshot)
        if sup is None:
            return down("superseded ref has no live superseder")
        return (
            "create",
            "flip-flop",
            {"kind": "FLIP-FLOP", "ref": sup},
            f"redirected: {kind} {ref} is superseded by {sup}",
        )
    if kind == "REOPENS":
        return ("target", ref, "REOPENS") if state in _LIVE else down(f"ref is {state}")
    if state in _LIVE:
        return ("create", "flip-flop", {"kind": "FLIP-FLOP", "ref": ref}, None)
    if state == "rejected" and _rejected_by_the_user(target):
        return ("target", ref, "FLIP-FLOP")
    return down(f"ref is {state} (rejected_by {target['rejected_by']})")


def _retarget(live: dict[str, Any], el: dict[str, Any]) -> str:
    previous = {k: live.get(k, False) for k in _RETARGET}
    live.update(
        {
            "reported_severity": el["severity"],
            "severity_action": _severity_action(el),
            "severity": _effective(el),
            "where": el["where"],
            "verdict": el["verdict"],
            "evidence": el["evidence"],
            "reproduces_when": el["reproduces_when"],
            "note": el["note"],
            "needs_user": el.get("needs_user", False),
            "grave_if_true": el.get("grave_if_true", False),
            "settled": el.get("settled", False),
        }
    )
    return json.dumps(previous, ensure_ascii=False)


def _reconcile(
    data: dict[str, Any], obj: dict[str, Any], snapshot: dict[str, dict[str, Any]], n: int
) -> dict[str, Any]:
    findings = data["findings"]
    live = {f["id"]: f for f in findings}
    results: dict[str, Any] = {el["key"]: None for el in obj["findings"]}
    creates: list[tuple[dict[str, Any], str, Any, str | None]] = []
    targets: dict[str, list[tuple[str, dict[str, Any]]]] = {}
    for el in obj["findings"]:
        plan = _resolve(el, snapshot)
        if plan[0] == "create":
            creates.append((el, plan[1], plan[2], plan[3]))
        elif plan[0] == "duplicate":
            fx = live[plan[1]]
            fx["history"].append(_note(n, fx["state"], fx["state"], f"duplicate: {el['source']} ({el['key']})"))
            results[el["key"]] = {"id": plan[1], "effect": "duplicate"}
        else:
            targets.setdefault(plan[1], []).append((plan[2], el))
    for el, effect, relation, note in creates:
        nxt = max((_id_num(f["id"]) for f in findings), default=0) + 1
        fid = f"F-{nxt:03d}"
        history = [_note(n, None, "open", "added")]
        if note:
            history.append(_note(n, "open", "open", note))
        findings.append(
            {
                "id": fid,
                "round": n,
                "source": el["source"],
                "reported_severity": el["severity"],
                "severity_action": _severity_action(el),
                "severity": _effective(el),
                "where": el["where"],
                "title": el["title"],
                "note": el["note"],
                "verdict": el["verdict"],
                "evidence": el["evidence"],
                "reproduces_when": el["reproduces_when"],
                "needs_user": el.get("needs_user", False),
                "grave_if_true": el.get("grave_if_true", False),
                "settled": el.get("settled", False),
                "relation": relation,
                "state": "open",
                "rejected_by": None,
                "decided_round": None,
                "history": history,
            }
        )
        results[el["key"]] = {"id": fid, "effect": effect}
    checks = {c["ref"]: c for c in obj["checks"]}
    check_results: dict[str, str] = {}
    rank = {"REOPENS": 0, "FLIP-FLOP": 1, "STILL-PRESENT": 2, "RESOLVED": 3}
    for fid in [f for f in snapshot if f in targets or f in checks]:
        fx = live[fid]
        effects: list[tuple[str, dict[str, Any] | None, dict[str, Any] | None]] = [
            (kind, el, None) for kind, el in targets.get(fid, [])
        ]
        if fid in checks:
            effects.append((checks[fid]["status"], None, checks[fid]))
        effects.sort(key=lambda e: rank[e[0]])
        (kind, el, chk), losers = effects[0], effects[1:]
        before = fx["state"]
        if el is not None:
            previous = _retarget(fx, el)
            fx["state"], fx["rejected_by"] = "open", None
            label = "reopened" if kind == "REOPENS" else "challenged"
            fx["history"].append(
                _note(n, before, "open", f"{label}: {el['source']} ({el['key']}); previous: {previous}")
            )
            results[el["key"]] = {"id": fid, "effect": label}
        else:
            assert chk is not None
            fx["state"] = "open" if kind == "STILL-PRESENT" else "resolved"
            fx["history"].append(_note(n, before, fx["state"], f"check {kind}: {chk['evidence']}"))
            check_results[fid] = "reopened" if kind == "STILL-PRESENT" else "resolved"
        for lkind, lel, _lchk in losers:
            who = f"{lel['source']} ({lel['key']})" if lel is not None else "check"
            fx["history"].append(_note(n, fx["state"], fx["state"], f"merged: {lkind} from {who}, {kind} applied"))
            if lel is not None:
                results[lel["key"]] = {"id": fid, "effect": "merged"}
            else:
                check_results[fid] = "merged"
    return {"findings": results, "checks": check_results}


def _effects(result: dict[str, Any]) -> dict[str, str]:
    """Finding ID → the effect or check result ``add`` computed for it.

    One entry per finding the round touched: the effect that won (a new
    finding, a reopening, a challenge, a check), else ``duplicate``.
    """
    effects: dict[str, str] = {}
    for res in result["findings"].values():
        if res["effect"] not in ("merged", "duplicate"):
            effects[res["id"]] = res["effect"]
    for fid, status in result["checks"].items():
        if status != "merged":
            effects[fid] = status
    for res in result["findings"].values():
        if res["effect"] == "duplicate":
            effects.setdefault(res["id"], "duplicate")
    return effects


def _stdin_json() -> Any:
    try:
        return json.loads(sys.stdin.read(), object_pairs_hook=_pairs)
    except ValueError as exc:
        raise LedgerError(1, f"not JSON: {exc}") from exc


def _with_file_changes(ctx: _Ctx, data: dict[str, Any], head: str) -> dict[str, Any]:
    """``data`` with, on each decided finding, whether its file changed since the decision, and how."""
    heads = {r["n"]: r["head"] for r in data["rounds"]}
    for f in data["findings"]:
        if f.get("decided_round") is None:
            continue
        f["file_changed"], f["diff_since_decision"] = _file_changed(
            ctx.root, f["where"], heads.get(f["decided_round"]), head
        )
    return data


def _diff_text(ctx: _Ctx, args: list[str]) -> str:
    """The output of ``git <args>``; exit 1 when it fails — an empty diff would read as "nothing changed"."""
    proc = _git(ctx.root, *args)
    if proc.returncode != 0:
        _fail("git diff failed", detail=proc.stderr.strip())
    return proc.stdout


def _round_diff(ctx: _Ctx, data: dict[str, Any], rnd: dict[str, Any]) -> tuple[str, str]:
    """The diff the round reviews, and in a full round the one of its deleted files, with their old content."""
    head = rnd["head"]
    if rnd.get("mode", "full") != "full":
        return _diff_text(ctx, _diff_args(ctx, data["rounds"][-2]["head"], head)), ""
    merge_base = _merge_base(ctx, head)
    return (
        _diff_text(ctx, _pr_diff_args(ctx, merge_base, head)),
        _diff_text(ctx, _diff_args(ctx, merge_base, head, "--diff-filter=D")),
    )


def _write_verifier_input(ctx: _Ctx, data: dict[str, Any], rnd: dict[str, Any], findings: list[dict[str, Any]]) -> str:
    """Write what the finding verifier reads — it has no shell — and return the folder, relative to the root.

    The folder ignores itself, so the worktree stays clean.
    """
    rel = task_names.names().review_dir(ctx.issue)
    folder = ctx.root / rel
    folder.mkdir(parents=True, exist_ok=True)
    (folder.parent / ".gitignore").write_text("*\n", encoding="utf-8")
    ledger = _with_file_changes(ctx, copy.deepcopy(data), rnd["head"])
    about = {
        "issue": ctx.issue,
        "round": rnd["n"],
        "mode": rnd.get("mode", "full"),
        "head": rnd["head"],
        "story": task_names.names().story_path(ctx.issue),
    }
    diff, deleted = _round_diff(ctx, data, rnd)
    files = {
        "round.json": json.dumps(about, indent=2) + "\n",
        "findings.json": json.dumps(findings, indent=2, ensure_ascii=False) + "\n",
        "ledger.json": json.dumps(ledger, indent=2, ensure_ascii=False) + "\n",
        "diff.patch": diff,
        "pr_body.md": _gh(ctx, "pr", "view", "--json", "body", "--jq", ".body"),
    }
    if deleted:
        files["deleted.patch"] = deleted
    else:
        (folder / "deleted.patch").unlink(missing_ok=True)  # an earlier round's
    for name, text in files.items():
        (folder / name).write_text(text, encoding="utf-8")
    return rel


def cmd_consolidate(ctx: _Ctx, args: argparse.Namespace) -> dict[str, Any]:
    """Key the reviewer findings the agent merged, and prepare the verifier's input.

    A finding located in the ledger itself is review bookkeeping, not
    code: it is left out and listed in ``invalid``.
    """
    data = load(ctx.path)
    rnd = _require_started(ctx, data, added=False)
    items = _stdin_json()
    if not isinstance(items, list):
        _fail("expected a JSON list of findings")
    kept: list[dict[str, Any]] = []
    invalid: list[str] = []
    wanted = frozenset({*_CONSOLIDATED_KEYS, "body"} - {"key"})
    for i, item in enumerate(items):
        where = f"findings[{i}]"
        _keys(item, wanted, where)
        for key in ("source", "where", "title", "body"):
            _text(item[key], where, key)
        _enum(item["severity"], SEVERITIES, where, "severity")
        if item["where"].partition(":")[0] == ctx.rel:
            invalid.append(item["title"])
        else:
            kept.append({"key": f"C-{len(kept) + 1}", **item})
    rnd["consolidated"] = [{key: f[key] for key in _CONSOLIDATED_KEYS} for f in kept]
    folder = _write_verifier_input(ctx, data, rnd, kept)
    save(ctx.path, data)
    return {"round": rnd["n"], "keys": [f["key"] for f in kept], "invalid": invalid, "verifier_input": folder}


def _fallback_object(consolidated: list[dict[str, Any]]) -> dict[str, Any]:
    """The object of a round the verifier did not answer: every finding recorded, none verified."""
    unverified = {
        "verdict": None,
        "evidence": None,
        "reproduces_when": None,
        "relation": {"kind": "NEW", "ref": None},
        "note": "unverified",
    }
    return {"mode": "fallback", "checks": [], "findings": [{**f, **unverified} for f in consolidated]}


def _restore_titles(obj: Any, consolidated: list[dict[str, Any]]) -> None:
    """Give each finding of the verifier's answer its consolidated title back.

    The title tells a breach of a principle: one the verifier retyped must
    not turn its guard off. A missing or empty title is left for ``_validate``.
    """
    titles = {f["key"]: f["title"] for f in consolidated}
    findings = obj.get("findings") if isinstance(obj, dict) else None
    for f in findings if isinstance(findings, list) else []:
        if isinstance(f, dict) and isinstance(f.get("key"), str) and isinstance(f.get("title"), str):
            f["title"] = titles.get(f["key"], f["title"]) if f["title"].strip() else f["title"]


def cmd_add(ctx: _Ctx, args: argparse.Namespace) -> dict[str, Any]:
    data = load(ctx.path)
    rnd = _require_started(ctx, data, added=False)
    consolidated = rnd.get("consolidated")
    if consolidated is None:
        _fail(f"round {rnd['n']} is not consolidated yet (run consolidate first)")
    obj = _fallback_object(consolidated) if args.fallback else _stdin_json()
    _restore_titles(obj, consolidated)
    snapshot = copy.deepcopy({f["id"]: f for f in data["findings"]})
    try:
        _validate(obj, snapshot, [f["key"] for f in consolidated])
    except LedgerError as exc:
        if "dropped" in exc.payload:
            hint = "consolidate again with the dropped findings in the list, then run the verifier again"
        else:
            hint = (
                "show this error to the verifier and ask it again, once; "
                "if its answer is refused again, or it gave none, run add --fallback"
            )
        if not args.fallback:
            exc.payload.setdefault("hint", hint)
        raise
    result = _reconcile(data, obj, snapshot, rnd["n"])
    del rnd["consolidated"]
    rnd.update({"added": True, "verify_mode": obj["mode"], "effects": _effects(result)})
    save(ctx.path, data)
    return result


# --- set / triage / close-round -----------------------------------------------


def _decide(
    live: dict[str, dict[str, Any]], f: dict[str, Any], to: str, by: str | None, note: str | None, n: int
) -> str | None:
    """Decide the open finding ``f``; returns the ID it superseded, if any.

    ``by`` is the history label: ``None`` (the user accepts), ``auto`` (the
    triage default accepts) or one of ``REJECTED_BY``. ``rejected_by`` is
    only ever a ``REJECTED_BY`` value — it stays ``None`` on an accepted
    finding.
    """
    label = by or "user"
    text = note or ("fix" if to == "accepted" else "skip")
    f["state"], f["rejected_by"], f["decided_round"] = to, (by if to == "rejected" else None), n
    f["history"].append(_note(n, "open", to, f"{label}: {text}"))
    rel = f.get("relation")
    if to == "accepted" and rel and rel["kind"] == "FLIP-FLOP":
        fx = live.get(rel["ref"])
        # ``open`` too: a finding reopened this round must not stay decidable
        # once its undo is accepted — order-independent.
        if fx is not None and fx["state"] in (*_LIVE, "open"):
            fx["history"].append(_note(n, fx["state"], "superseded", f"superseded by {f['id']}"))
            fx["state"] = "superseded"
            return str(fx["id"])
    return None


def _settled_without_asking(f: dict[str, Any]) -> bool:
    """Whether ``f`` is in the settled list: the verifier settled a choice, and the triage default fixed it.

    The user's own decision takes it out: ``set`` clears the flag, which only a new choice of the verifier sets again.
    """
    if not f.get("settled") or f["state"] not in _LIVE:
        return False
    decision = _decision(f)
    return decision is not None and decision["note"].partition(": ")[0] == AUTO


def _settled_list(findings: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """What was settled without asking among ``findings``, as ``triage`` and ``finish`` print it."""
    return [{key: f[key] for key in ("id", "title", "where", "note")} for f in findings if _settled_without_asking(f)]


_REOPENED = "reopened by the user"


def _changed_by_the_user(f: dict[str, Any]) -> bool:
    """Whether the user already changed this finding after it was settled without asking."""
    return any(entry["note"].startswith(_REOPENED) for entry in f["history"])


def cmd_set(ctx: _Ctx, args: argparse.Namespace) -> dict[str, Any]:
    """Record the user's decision on an open finding, or their change of one settled without asking.

    A settled finding can be changed until the merge, as often as the user
    wants — on a committed ledger and a closed loop too: it goes back to
    ``open`` in its history, then takes the decision.
    """
    data = load(ctx.path)
    live = {f["id"]: f for f in data["findings"]}
    f = live.get(args.id)
    reopen = (
        f is not None and f["state"] in (*_LIVE, "rejected") and (_settled_without_asking(f) or _changed_by_the_user(f))
    )
    rnd = _require_started(ctx, data, added=True, recover=True, reopen=reopen)
    if f is None:
        _fail("unknown ID", id=args.id)
    if f["state"] != "open" and not reopen:
        _fail(
            f"{args.id} is {f['state']}; only an open finding, or one settled without asking, can be decided",
            id=args.id,
        )
    if args.to == "rejected" and args.by is None:
        _fail("--by is required for --to rejected", id=args.id)
    if args.to == "accepted" and args.by is not None:
        _fail("--by is not allowed for --to accepted", id=args.id)
    note = args.note
    if args.followup:
        if args.to != "rejected" or args.by != "user":
            _fail("--followup needs --to rejected --by user", id=args.id)
        if note is not None:
            _fail("--followup writes its own note: drop --note", id=args.id)
        note = _FOLLOWUP_NOTE
    if reopen:
        text = _REOPENED
        if args.note:
            text += f"; previous note: {f['note']}"
            f["note"] = args.note
        f["history"].append(_note(rnd["n"], f["state"], "open", text))
    f["settled"] = False  # the user decided it: a later default never lists it as settled without asking
    superseded = _decide(live, f, args.to, args.by, note, rnd["n"])
    save(ctx.path, data)
    return {"id": args.id, "state": args.to, "superseded": superseded}


# Triage buckets, first match. ``None`` = the user decides.
_BUCKET_DEFAULTS: dict[str, tuple[str, str, str | None] | None] = {
    "Discuss": None,
    "FLIP-FLOP": None,
    "Unverified": None,
    "Grave if true": None,
    "Dropped by verifier": ("rejected", "verifier", None),
    "Late should-fix": ("rejected", "default-skip", "follow-up"),
    "Blocking": ("accepted", AUTO, None),
    "Nice-to-have": ("rejected", "default-skip", None),
}
LATE_ROUND = 3


def _bucket(finding: dict[str, Any], rnd: dict[str, Any]) -> str:
    """The triage bucket of an open ``finding`` in its round ``rnd`` (first match).

    A reopened finding has no bucket of its own: it follows its severity.

    The three buckets the user decides are for the findings that can still
    be fixed in this round — ``asks``: a ``must-fix``, or a
    ``should-fix`` before ``LATE_ROUND``. A question (``needs_user``) is
    asked only then: a ``nice-to-have`` that carries one is never asked.
    Anything else falls through to the default of its severity: from
    ``LATE_ROUND`` on, only a ``must-fix`` is fixed or asked about. ``rnd`` is the round being
    triaged, not the round that first reported the finding.

    One exception, at any round: a ``PLAUSIBLE`` finding the verifier says
    would be ``must-fix`` if it were true (``grave_if_true``). Its verdict
    caps it below ``must-fix`` because it cannot be proven by reading, not
    because it is minor — so the user decides instead of the default.
    """
    severity = finding["severity"]
    early = rnd["n"] < LATE_ROUND
    asks = severity == "must-fix" or (severity == "should-fix" and early)
    if finding["needs_user"] and asks:
        return "Discuss"
    if asks and rnd["effects"].get(finding["id"]) in _FLIP_EFFECTS:
        return "FLIP-FLOP"
    if asks and rnd["verify_mode"] == "fallback":
        return "Unverified"
    if finding.get("grave_if_true") and finding["verdict"] == "PLAUSIBLE":
        return "Grave if true"
    if finding["verdict"] == "REFUTED":
        return "Dropped by verifier"
    if severity == "should-fix" and not early:
        return "Late should-fix"
    if severity in ("must-fix", "should-fix"):
        return "Blocking"
    return "Nice-to-have"


_FLIP_EFFECTS = ("flip-flop", "challenged")


def _recommended(
    bucket: str, severity: str, effect: str | None, followed_up: bool = False, breach: bool = False
) -> str:
    """The option listed first for a finding the user decides.

    A breach of a principle (``breach``) recommends "fix", or "skip" when the
    user already kept this very breach.

    A flip-flop or a challenge — in its own bucket, or in ``Discuss`` because
    it also needs the user — recommends keeping the earlier decision:
    "follow-up" when the user left the finding for a follow-up
    (``followed_up``), "skip" otherwise.
    """
    if breach:
        return "skip" if effect == "challenged" else "fix"
    if bucket == "FLIP-FLOP" or (bucket == "Discuss" and effect in _FLIP_EFFECTS):
        return "follow-up" if followed_up else "skip"
    if bucket in ("Grave if true", "Discuss"):
        return "fix"
    return "fix" if severity == "must-fix" else "skip"


def cmd_triage(ctx: _Ctx, args: argparse.Namespace) -> dict[str, Any]:
    """Bucket every open finding of the last round and apply the automatic defaults.

    ``settled``: what those defaults settled in this round without asking the user.
    """
    data = load(ctx.path)
    if not data["rounds"] or not data["rounds"][-1].get("added"):
        _fail("no recorded round to triage (run start-round and add first)")
    rnd = data["rounds"][-1]
    live = {f["id"]: f for f in data["findings"]}
    applied: list[dict[str, Any]] = []
    user: list[dict[str, Any]] = []
    for f in data["findings"]:
        if f["state"] != "open":  # also skips a finding superseded earlier in this pass
            continue
        bucket = _bucket(f, rnd)
        default = _BUCKET_DEFAULTS[bucket]
        if default is None:
            user.append(
                {
                    "id": f["id"],
                    "bucket": bucket,
                    "severity": f["severity"],
                    "title": f["title"],
                    "note": f["note"],
                    "recommended": _recommended(
                        bucket,
                        f["severity"],
                        rnd["effects"].get(f["id"]),
                        _left_for_a_follow_up(f),
                        _is_breach(f["title"]),
                    ),
                    "where": f["where"],
                }
            )
            continue
        to, by, note = default
        _decide(live, f, to, by, note, rnd["n"])
        applied.append({"id": f["id"], "bucket": bucket, "to": to, "by": by})
    if applied:
        save(ctx.path, data)
    settled = _settled_list([f for f in data["findings"] if f["decided_round"] == rnd["n"]])
    return {"round": rnd["n"], "applied": applied, "user": user, "settled": settled}


def cmd_close_round(ctx: _Ctx, args: argparse.Namespace) -> dict[str, Any]:
    """Finish the round: every finding decided, then the ledger committed alone."""
    data = load(ctx.path)
    if data["rounds"] and not data["rounds"][-1].get("added"):
        _fail(f"round {data['rounds'][-1]['n']} has no findings recorded (run add first)")
    open_ids = [f["id"] for f in data["findings"] if f["state"] == "open"]
    if open_ids:
        _fail(
            "open findings remain", open=open_ids, hint="ask the user about them (triage lists them), then close-round"
        )
    n = data["rounds"][-1]["n"] if data["rounds"] else 0
    return {"round": n, "committed": _commit_ledger(ctx, task_names.names().subject(ctx.issue, f"review round {n}"))}


# --- next-round / cap ---------------------------------------------------------


def _next_action(data: dict[str, Any], dirty: bool, changed: bool, *, moved: bool = False) -> dict[str, Any]:
    """What the review loop does next — a rule table, first match.

    ``dirty``: the ledger file differs from ``HEAD``. ``changed``: code
    differs between the last round's head and ``HEAD``, or git could not
    tell. ``moved``: it provably differs (rule 5 never starts a round on
    a head git cannot diff).

    A factory lane (``_factory``) has its own rules, marked ``F``: code
    committed after a round that left nothing to fix is not reviewed;
    once round 1 accepted no must-fix, or round 2 is recorded, the fixes
    left are made without a review (``fix-then-finish``) — but a must-fix
    left by round 2, which is a question.
    """
    rounds = data["rounds"]
    factory = _factory(data)
    limit = FACTORY_ROUNDS if factory else data.get("max_review_rounds", MAX_REVIEW_ROUNDS)
    last = rounds[-1] if rounds else None
    n = last["n"] if last else 0
    accepted = [f for f in data["findings"] if f["state"] == "accepted"]
    fix = [f["id"] for f in accepted if f["decided_round"] == n]
    unchecked = [f["id"] for f in accepted if f["decided_round"] != n]
    open_ids = [f["id"] for f in data["findings"] if f["state"] == "open"]
    tally = []
    for rnd in rounds:
        reported = [f["severity"] for f in data["findings"] if f["round"] == rnd["n"]]
        tally.append({"round": rnd["n"], "findings": len(reported), "must_fix": reported.count("must-fix")})

    def out(action: str, reason: str) -> dict[str, Any]:
        return {
            "action": action,
            "round": n,
            "max": limit,
            "fix": fix,
            "unchecked": unchecked,
            "open": open_ids,
            "reason": reason,
            "tally": tally,
        }

    if last is None:
        return out("review", "no review round yet")  # rule 1
    closed = data.get("closed")
    if isinstance(closed, dict) and closed.get("round") == n:
        return out("done", "the loop was closed on the user's decision")  # rule 2
    if not last.get("added"):
        return out("review", f"round {n} was started but never recorded")  # rule 3
    if open_ids or dirty:
        return out("triage", "open findings" if open_ids else "the ledger has uncommitted changes")  # rule 4
    if not fix and not unchecked:
        if moved and not factory:
            return out("review", "code changed since the last reviewed head")  # rule 5
        return out("done", "nothing left to fix")  # rule 6 (F: code committed since is not reviewed)
    if not fix:
        return out("ask-user", "unverified")  # rule 7
    if factory:
        must_fix = _accepted_must_fix(data, n)
        if n >= limit and must_fix:
            return out("ask-user", "cap")  # rule F8
        if n >= limit or not must_fix:
            return out("fix-then-finish", "the reviews are over: fix, with no further review")  # rule F9
    elif n >= limit:
        return out("ask-user", "cap")  # rule 8
    if changed:
        return out("review", "the fix is committed")  # rule 9
    return out("fix-then-review", "accepted findings to fix")  # rule 10


def _next(ctx: _Ctx, data: dict[str, Any]) -> dict[str, Any]:
    rc = _diff_rc(ctx, data["rounds"][-1]["head"], "HEAD") if data["rounds"] else 0
    return _next_action(data, _dirty(ctx), rc != 0, moved=rc == 1)


_FIX_FIELDS = ("id", "severity", "where", "title", "note", "evidence", "reproduces_when")
_ASK_FIELDS = ("id", "title", "where")


def _entries(data: dict[str, Any], ids: list[str], fields: tuple[str, ...]) -> list[dict[str, Any]]:
    """The findings ``ids``, in that order, each cut down to ``fields``."""
    by_id = {f["id"]: f for f in data["findings"]}
    return [{key: by_id[fid][key] for key in fields} for fid in ids]


def _breaches_at_stop(data: dict[str, Any], nxt: dict[str, Any], factory: bool) -> list[dict[str, Any]]:
    """The breaches of a principle that stopping the loop now would leave as a follow-up (see ``_left_behind``).

    A breach has no follow-up: the user fixes it or knowingly keeps it.
    """
    left = [*nxt["fix"], *(nxt["unchecked"] if factory else [])]
    return [f for f in data["findings"] if f["id"] in left and _is_breach(f["title"])]


def _stop_label(nxt: dict[str, Any], factory: bool, kept: list[str]) -> str:
    """The option that stops the loop: what happens to the findings still to fix, the breaches ``kept`` apart."""
    if not kept:
        return "leave as a follow-up" if factory else "finish"
    if {f["id"] for f in nxt["findings"]} <= set(kept):
        return _KEEP_BREACH
    names = ", ".join(kept)
    return f"finish: keep {names}, a principle knowingly broken; the others are a follow-up"


def _question(ctx: _Ctx, nxt: dict[str, Any], factory: bool, kept: list[str]) -> dict[str, Any]:
    """The closed question of an ``ask-user``: its text and its options, the recommended one first.

    The text names each finding of ``nxt["findings"]`` with its title, ``F-003 (<title>)``.
    A factory task is never offered another round. ``kept``: the breaches that stopping the loop keeps.
    """
    named = ", ".join(f"{f['id']} ({f['title']})" for f in nxt["findings"])
    cap = f"{_SCRIPT} cap --issue {ctx.issue} --decision"
    stop = {
        "label": _stop_label(nxt, factory, kept),
        "then": f"run `{cap} finish --note '<the user's reason>'`",
    }
    if nxt["reason"] == "cap":
        if factory:
            text = f"Round {nxt['round']} is the last review of a factory task: {named} still to fix."
            first = {"label": "fix, no further review", "then": f"fix them, commit the fix, then run `{cap} fixed`"}
        else:
            text = f"Round {nxt['round']} reached the cap of {nxt['max']} rounds with {named} still to fix."
            first = {"label": "fix and run one more round", "then": f"run `{cap} extend`"}
        return {"text": text, "options": [first, stop]}
    text = f"The verifier did not run in round {nxt['round']}: {named} were never checked."
    if factory:
        first = {"label": "keep the fixes unchecked", "then": f"run `{cap} fixed`"}
    else:
        first = {"label": "re-run the round", "then": "do the action review, opening the round with --force-full"}
    return {"text": text, "options": [first, stop]}


def cmd_next_round(ctx: _Ctx, args: argparse.Namespace) -> dict[str, Any]:
    """Read-only: the next action of the review loop, with what that action needs."""
    data = load(ctx.path)
    nxt = _next(ctx, data)
    if nxt["action"] in ("fix-then-review", "fix-then-finish"):
        nxt["findings"] = _entries(data, nxt["fix"], _FIX_FIELDS)
    elif nxt["action"] == "ask-user":
        named = nxt["fix"] if nxt["reason"] == "cap" else nxt["unchecked"]
        nxt["findings"] = _entries(data, named, _ASK_FIELDS)
        factory = _factory(data)
        kept = [f["id"] for f in _breaches_at_stop(data, nxt, factory)]
        nxt["question"] = _question(ctx, nxt, factory, kept)
    elif nxt["action"] == "done":
        _require_clean_tree(ctx)
    return nxt


def _require_clean_tree(ctx: _Ctx) -> None:
    """The loop does not end over work that is not committed: once committed, it is reviewed."""
    other = _other_changes(ctx)
    if other:
        _fail(
            "the worktree has uncommitted changes besides the ledger",
            files=other,
            hint="ask the user to commit or discard them, then run next-round again",
        )


def cmd_cap(ctx: _Ctx, args: argparse.Namespace) -> dict[str, Any]:
    """Record the user's answer to an ``ask-user``, or the end of a factory loop's last fix (``fixed``)."""
    data = load(ctx.path)
    factory = _factory(data)
    if args.decision == "fixed" and not factory:
        _fail("--decision fixed ends a factory task's review: this ledger follows the product rules")
    nxt = _next(ctx, data)
    answers = ("ask-user", "fix-then-finish") if args.decision == "fixed" else ("ask-user",)
    if nxt["action"] not in answers:
        _fail(f"next-round is not {' or '.join(answers)}: there is nothing to answer", action=nxt["action"])
    n = nxt["round"]
    if args.decision == "fixed":
        # The fix is not reviewed: it is all committed, so CI checks what the PR merges.
        _require_clean_tree(ctx)
        data["closed"] = {"round": n, "note": args.note, "decision": "fixed"}
        save(ctx.path, data)
        return {"decision": "fixed", "closed": data["closed"]}
    if args.decision == "finish":
        data["closed"] = {"round": n, "note": args.note}
        live = {f["id"]: f for f in data["findings"]}
        kept = _breaches_at_stop(data, nxt, factory)
        for f in kept:
            f["history"].append(_note(n, f["state"], "open", "the loop stopped on the user's decision"))
            _decide(live, f, "rejected", "user", _KEEP_BREACH, n)
        save(ctx.path, data)
        out = {"decision": "finish", "closed": data["closed"]}
        return {**out, "kept": [f["id"] for f in kept]} if kept else out
    if factory:
        _fail(f"a factory task is never extended: round {FACTORY_ROUNDS} is its last review", reason=nxt["reason"])
    if nxt["reason"] != "cap":
        _fail("extend only answers the round cap", reason=nxt["reason"])
    data["max_review_rounds"] = n + 1
    save(ctx.path, data)
    return {"decision": "extend", "max_review_rounds": n + 1}


# --- follow-ups -----------------------------------------------------------------

FOLLOWUP_OUTCOMES = ("filed", "dropped")
_FOUND_HEADING = "### Found during implementation"
_SECTION_END_RE = re.compile(r"^#{1,3}\s")
_TAIL = r"(?P<tail>Blocked by #(?P<blocker>\d+)|Free)\.?"
_ENTRY_RE = re.compile(rf"^- D-(?P<n>\d+) — (?P<title>.+?) — (?P<line>.+)\. {_TAIL}$")
_STRUCK_RE = re.compile(rf"^- ~~D-(?P<n>\d+) — (?P<title>.+?) — (?P<line>.+)\. {_TAIL}~~(?:\s.*)?$")


def _followups(data: dict[str, Any]) -> list[dict[str, Any]]:
    """The ledger's ``followups`` records; ``[]`` when absent, exit 2 when malformed.

    A record is final: ``{"keys", "outcome": "filed", "issue", "title"}``
    or ``{"keys", "outcome": "dropped", "reason"}``.
    """
    records = data.get("followups", [])
    ok = isinstance(records, list) and all(
        isinstance(r, dict)
        and isinstance(r.get("keys"), list)
        and all(isinstance(k, str) for k in r["keys"])
        and r.get("outcome") in FOLLOWUP_OUTCOMES
        for r in records
    )
    if not ok:
        raise LedgerError(2, "corrupt ledger: followups must be a list of records with keys and an outcome")
    return records


def _story_entries(text: str) -> list[list[str]]:
    """The raw lines of each ``- `` entry of the ``### Found during implementation`` sections.

    Lines inside a code fence are never a heading nor an entry (a story may
    quote the format); every section of that name is read.
    """
    entries: list[list[str]] = []
    inside = False
    fence: str | None = None
    current: list[str] | None = None
    for line in text.splitlines():
        stripped = line.lstrip()
        if fence is not None:
            if stripped.startswith(fence):
                fence = None
            continue
        if stripped.startswith(("```", "~~~")):
            fence = stripped[:3]
            current = None
            continue
        if not inside or _SECTION_END_RE.match(line):
            inside = line.rstrip() == _FOUND_HEADING
            current = None
            continue
        if line.startswith("- "):
            current = [line.rstrip()]
            entries.append(current)
        elif current is not None and line.strip() and line[0].isspace():
            current.append(line.rstrip())
        else:
            current = None
    return entries


def _discoveries(root: Path, issue: int) -> tuple[dict[int, dict[str, Any]], list[str]]:
    """``(entries, malformed)`` of the story's discovery section; no file or section → nothing.

    A struck entry (absorbed into the story's scope) is read, so that its
    number stays taken, and left out.
    """
    path = root / task_names.names().story_path(issue)
    try:
        text = path.read_text(encoding="utf-8")
    except OSError:
        return {}, []
    except UnicodeDecodeError as exc:
        raise LedgerError(1, "the story is not valid UTF-8", path=str(path)) from exc
    parsed: list[tuple[str, int, dict[str, Any], bool]] = []
    malformed: list[str] = []
    for lines in _story_entries(text):
        if not lines[0].startswith(("- D-", "- ~~D-")):
            continue
        raw = "\n".join(lines)
        joined = " ".join(part.strip() for part in lines)
        struck = joined.startswith("- ~~")
        m = (_STRUCK_RE if struck else _ENTRY_RE).match(joined)
        if m is None or (m.group("blocker") is not None and int(m.group("blocker")) != issue):
            malformed.append(raw)
            continue
        item = {"title": m.group("title"), "line": m.group("line"), "blocked": m.group("blocker") is not None}
        parsed.append((raw, int(m.group("n")), item, struck))
    counts: dict[int, int] = {}
    for _raw, n, _item, _struck in parsed:
        counts[n] = counts.get(n, 0) + 1
    entries: dict[int, dict[str, Any]] = {}
    for raw, n, item, struck in parsed:
        if counts[n] > 1:
            malformed.append(raw)
        elif not struck:
            entries[n] = item
    order = {raw: i for i, raw in enumerate("\n".join(lines) for lines in _story_entries(text))}
    malformed.sort(key=order.__getitem__)
    return entries, malformed


def _late_note() -> str:
    """The history note ``triage`` writes for a ``Late should-fix`` default (the format of ``_decide``)."""
    default = _BUCKET_DEFAULTS["Late should-fix"]
    assert default is not None
    _to, by, note = default
    return f"{by}: {note}"


# The note of a user rejection kept for a follow-up (``set --followup``).
_FOLLOWUP_NOTE = "left for a follow-up"


def _decisions(f: dict[str, Any]) -> Iterator[dict[str, Any]]:
    """The finding's decision entries (``open`` → ``accepted`` / ``rejected``), newest first."""
    for entry in reversed(f["history"]):
        if entry.get("from") == "open" and entry.get("to") in ("accepted", "rejected"):
            yield entry


def _decision(f: dict[str, Any]) -> dict[str, Any] | None:
    """The finding's latest decision entry (``open`` → ``accepted`` / ``rejected``)."""
    return next(_decisions(f), None)


def _decided_by_a_change(f: dict[str, Any]) -> bool:
    """Whether the finding's latest decision is the user's change of a settled finding (``set`` reopened it)."""
    decision = _decision(f)
    at = next((i for i, entry in enumerate(f["history"]) if entry is decision), 0)
    return at > 0 and f["history"][at - 1]["note"].startswith(_REOPENED)


def _decision_by_someone(f: dict[str, Any]) -> dict[str, Any] | None:
    """The finding's latest decision that is not a ``default-skip``.

    The walk skips the ``default-skip`` decisions, and only them: a triage
    default that rejects a re-raise of the finding confirms the decision
    taken before it, while a later decision by the user or the verifier
    replaces it.
    """
    return next((e for e in _decisions(f) if e["note"].partition(": ")[0] != "default-skip"), None)


def _rejected_by_the_user(f: dict[str, Any]) -> bool:
    """Whether the finding's last decision by someone is the user's rejection — a re-raise of it is a flip-flop."""
    entry = _decision_by_someone(f)
    return entry is not None and entry["to"] == "rejected" and entry["note"].partition(": ")[0] == "user"


def _left_for_a_follow_up(f: dict[str, Any]) -> bool:
    """Whether the finding's last decision by someone is a user rejection kept for a follow-up.

    A later "skip" or "fix" by the user ends it. The ``late-should-fix``
    source of ``_left_behind`` still reads the latest decision.
    """
    entry = _decision_by_someone(f)
    return entry is not None and entry["note"] == f"user: {_FOLLOWUP_NOTE}"


def _key_order(key: str) -> tuple[int, int]:
    kind, _, num = key.partition("-")
    return (0 if kind == "F" else 1, int(num) if num.isdigit() else 0)


def _finding_item(f: dict[str, Any], why: str) -> dict[str, Any]:
    return {
        "key": f["id"],
        "kind": "finding",
        "why": why,
        "title": f["title"],
        "blocked": True,
        "round": f["round"],
        "source": f["source"],
        "verdict": f["verdict"],
        "severity": f["severity"],
        "where": f["where"],
        "note": f["note"],
        "evidence": f["evidence"],
        "reproduces_when": f["reproduces_when"],
    }


def _left_behind(ctx: _Ctx, data: dict[str, Any]) -> tuple[dict[str, dict[str, Any]], list[str]]:
    """What the loop and the session leave behind, by key, and the discovery lines that do not parse.

    Four sources: a should-fix found too late to be fixed
    (``late-should-fix``), a finding accepted then left unfixed when the
    user stopped the loop (``unfixed-at-stop``), a finding the user
    rejected for a follow-up (``user-follow-up``, ``set --followup``; a
    later triage default that rejects a re-raise of it keeps it), and the
    story's discovery entries (``discovery``). A settled finding the user
    changed is not ``unfixed-at-stop``: the change is committed with it.
    """
    rounds = data["rounds"]
    closed = data.get("closed")
    stopped = isinstance(closed, dict) and bool(rounds) and closed.get("round") == rounds[-1]["n"]
    # ``cap --decision fixed`` closes a loop whose last fixes are done; a factory task the user stopped
    # leaves every finding still accepted, its unchecked fixes too.
    fixed = stopped and closed.get("decision") == "fixed"
    every = stopped and _factory(data)
    late = _late_note()
    items: dict[str, dict[str, Any]] = {}
    for f in data["findings"]:
        decision = _decision(f)
        if (
            f["state"] == "rejected"
            and f["rejected_by"] == "default-skip"
            and decision is not None
            and decision["to"] == "rejected"
            and decision["note"] == late
        ):
            items[f["id"]] = _finding_item(f, "late-should-fix")
        elif f["state"] == "rejected" and _left_for_a_follow_up(f):
            items[f["id"]] = _finding_item(f, "user-follow-up")
        elif (
            stopped
            and not fixed
            and f["state"] == "accepted"
            and (every or f["decided_round"] == closed["round"])
            and not _decided_by_a_change(f)
        ):
            items[f["id"]] = _finding_item(f, "unfixed-at-stop")
    entries, malformed = _discoveries(ctx.root, ctx.issue)
    for n, entry in entries.items():
        items[f"D-{n}"] = {"key": f"D-{n}", "kind": "discovery", "why": "discovery", **entry}
    return items, malformed


def _candidates(items: dict[str, dict[str, Any]], records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """The items no record covers yet, findings first."""
    recorded = {key for record in records for key in record["keys"]}
    return [items[key] for key in sorted(items, key=_key_order) if key not in recorded]


def cmd_followups(ctx: _Ctx, args: argparse.Namespace) -> dict[str, Any]:
    """Read-only: the follow-ups still to file or drop, and the records so far."""
    data = load(ctx.path)
    records = _followups(data)
    items, malformed = _left_behind(ctx, data)
    rounds = data["rounds"]
    closed = data.get("closed")
    stopped = isinstance(closed, dict) and bool(rounds) and closed.get("round") == rounds[-1]["n"]
    return {
        "candidates": _candidates(items, records),
        "malformed": malformed,
        "closed": {"round": closed["round"], "note": closed.get("note")} if stopped else None,
        "recorded": records,
    }


def _file(issue: int, title: str, body: str, labels: list[str], blocked: bool) -> dict[str, Any]:
    """File the follow-up as a sub-issue of the task — or adopt the one already filed; exit 1 when nothing is filed."""
    blockers = [issue] if blocked else []
    try:
        opening = body.split("\n", 1)[0].strip()
        existing, failed = issue_links.filed_already(issue_links.read_open_issues(), title, opening, issue)
        if failed:
            raise failed[0][1]
        if existing:
            links = issue_links.add_links(existing[0], parent=issue, blocked_by=blockers)
            return {"issue": existing[0], "status": "adopted", "duplicates": existing[1:], "links": links}
        created = create_issue.create_linked(title, body, labels, issue, blockers)
    except _GH_ERRORS as exc:
        raise LedgerError(1, "the issue could not be filed", detail=str(exc) or repr(exc)) from exc
    except ValueError as exc:  # `gh issue create` answered something that is not an issue URL
        raise LedgerError(1, "the issue may be created: its number could not be read", detail=str(exc)) from exc
    if "error" in created:
        _fail(created["error"], detail=created.get("detail"))
    return {"issue": created["issue_number"], "status": "created", "duplicates": [], "links": created.get("links", [])}


def cmd_followup(ctx: _Ctx, args: argparse.Namespace) -> dict[str, Any]:
    """Give one outcome to a group of candidates: file them as one linked issue, or drop them.

    Nothing is recorded unless an issue number is known or the group is
    dropped, so a failed filing is simply offered again.
    """
    data = load(ctx.path)
    records = _followups(data)
    if not data["rounds"] or not data["rounds"][-1].get("added"):
        _fail("follow-ups are recorded at the end of the review loop: the last round is not recorded")
    keys = [k.strip() for k in args.keys.split(",") if k.strip()]
    if not keys or len(set(keys)) != len(keys):
        _fail("--keys names no key, or one twice", key="keys")
    items, _malformed = _left_behind(ctx, data)
    open_keys = {c["key"] for c in _candidates(items, records)}
    for key in keys:
        if key not in items:
            _fail(f"{key} is not a follow-up candidate", key=key)
        if key not in open_keys:
            _fail(f"{key} already has an outcome", key=key)
    group = [items[key] for key in keys]
    if args.drop is not None:
        if not args.drop.strip() or args.title is not None:
            _fail("--drop needs a reason, and goes without --title", key="drop")
        record: dict[str, Any] = {"keys": keys, "outcome": "dropped", "reason": args.drop}
        out = record
    else:
        if not args.title or not args.title.strip() or args.kind is None:
            _fail("filing needs --title and --kind (or --drop '<reason>' to drop)", key="title")
        axes = _task_axes(ctx.issue)
        # The wider work of a bug is one issue of its own, a feature in the bug's own area.
        iceberg = any(item["kind"] == "discovery" and item["title"].startswith("Iceberg:") for item in group)
        if iceberg and len(group) > 1:
            _fail("an `Iceberg:` discovery is filed on its own", keys=keys)
        target = args.target or axes["target"]
        if target != axes["target"] and (iceberg or any(item["kind"] == "finding" for item in group)):
            _fail(f"a finding or an `Iceberg:` discovery lands in the task's own area ({axes['target']})", keys=keys)
        labels = [f"kind:{'feature' if iceberg else args.kind}", f"target:{target}"]
        opening = task_names.names().followup_opening(ctx.issue)
        body = sys.stdin.read().strip()
        if not body:
            _fail("the issue body is read from stdin: it is empty")
        if body.split("\n", 1)[0].strip() != opening:
            body = f"{opening}\n\n{body}"
        blocked = any(item["blocked"] for item in group)
        filed = _file(ctx.issue, args.title, body, labels, blocked)
        record = {"keys": keys, "outcome": "filed", "issue": filed["issue"], "title": args.title}
        out = {**record, "status": filed["status"], "labels": labels, "blocked": blocked}
        out["duplicates"], out["links"] = filed["duplicates"], filed["links"]
        if any(link["status"] == "failed" for link in filed["links"]):
            retry = f"python SPHarness/scripts/issue_links.py add --issue {filed['issue']} --parent {ctx.issue}"
            out["hint"] = f"a link failed: run `{retry}{f' --blocked-by {ctx.issue}' if blocked else ''}` once"
    records.append(record)
    data["followups"] = records
    save(ctx.path, data)
    return out


# --- finish ---------------------------------------------------------------------


def _summary(data: dict[str, Any], records: list[dict[str, Any]]) -> str:
    """The PR comment that ends the loop: a summary line, the follow-ups, the ledger table."""
    states = [f["state"] for f in data["findings"]]
    n = data["rounds"][-1]["n"] if data["rounds"] else 0
    first = (
        f"Review loop: {n} round(s), {len(states)} finding(s) — "
        f"{states.count('resolved')} fixed, {states.count('rejected')} skipped"
    )
    if states.count("accepted"):
        first += f", {states.count('accepted')} accepted and not confirmed fixed"
    filed = [f"{'+'.join(r['keys'])} → #{r['issue']}" for r in records if r["outcome"] == "filed"]
    dropped = [f"{'+'.join(r['keys'])} ({r['reason']})" for r in records if r["outcome"] == "dropped"]
    lines = [f"{first}.", f"Follow-ups: {', '.join(filed) or 'none'}; not filed: {', '.join(dropped) or 'none'}."]
    closed = data.get("closed")
    if isinstance(closed, dict) and closed.get("round") == n and closed.get("decision") == "fixed":
        lines.append(f"The last fixes, after round {n}, were not reviewed: CI checks them.")
    elif isinstance(closed, dict) and closed.get("round") == n:
        lines.append(f"Stopped by the user at round {n}" + (f": {closed['note']}" if closed.get("note") else "") + ".")
    return "\n".join([*lines, "", _md(data)]) + "\n"


def cmd_finish(ctx: _Ctx, args: argparse.Namespace) -> dict[str, Any]:
    """End the loop: commit the ledger, push, and post the PR comment once.

    Refused while the loop is not done, or while a follow-up candidate has
    no outcome — the offer cannot be skipped.
    """
    data = load(ctx.path)
    records = _followups(data)
    rc = _diff_rc(ctx, data["rounds"][-1]["head"], "HEAD") if data["rounds"] else 0
    action = _next_action(data, False, rc != 0, moved=rc == 1)["action"]
    if action != "done":
        _fail("the review loop is not done", action=action, hint="run next-round")
    _require_clean_tree(ctx)
    items, malformed = _left_behind(ctx, data)
    pending = [c["key"] for c in _candidates(items, records)]
    if pending:
        _fail("follow-up candidates have no outcome yet", keys=pending, hint="file or drop each one with followup")
    committed = _commit_ledger(ctx, task_names.names().subject(ctx.issue, "review ledger"))
    _push(ctx)
    body = _summary(data, records)
    marker = body.split(",", 1)[0]  # "Review loop: <n> round(s)": a resumed session posts it once
    comments = json.loads(_gh(ctx, "pr", "view", "--json", "comments"))["comments"]
    posted = any(str(c.get("body", "")).startswith(marker) for c in comments)
    if not posted:
        _gh(ctx, "pr", "comment", "--body-file", "-", stdin=body)
    return {
        "committed": committed,
        "pushed": True,
        "comment": "already there" if posted else "posted",
        "malformed": malformed,
        "settled": _settled_list(data["findings"]),
    }


# --- show ---------------------------------------------------------------------


def _file_changed(root: Path, where: str, sha: str | None, head: str) -> tuple[bool | None, str | None]:
    m = _WHERE_RE.match(where)
    if m is None or sha is None:
        return None, None
    path = m.group("path")
    if all(_git(root, "cat-file", "-e", f"{rev}:{path}").returncode != 0 for rev in (sha, head)):
        return None, None
    rc = _git(root, "diff", "--quiet", sha, head, "--", path).returncode
    if rc == 0:
        return False, None
    if rc != 1:
        return None, None
    lines = _git(root, "diff", sha, head, "--", path).stdout.splitlines()
    if len(lines) > DIFF_CAP:
        lines = lines[: DIFF_CAP - 1] + [f"... [truncated: {len(lines) - DIFF_CAP + 1} more lines]"]
    return True, "\n".join(lines)


def _md(data: dict[str, Any]) -> str:
    rows = [
        "| ID | Round | Source | Sev | Where | Title | State | By | Relation |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for f in data["findings"]:
        rel = f.get("relation")
        cells = [
            f["id"],
            str(f["round"]),
            f["source"],
            f["severity"],
            f["where"],
            f["title"],
            f["state"],
            f.get("rejected_by") or "",
            f"{rel['kind']} {rel['ref']}" if rel else "",
        ]
        rows.append("| " + " | ".join(c.replace("|", "\\|") for c in cells) + " |")
    return "\n".join(rows)


def cmd_show(ctx: _Ctx, args: argparse.Namespace) -> Any:
    data = load(ctx.path)
    if args.format == "md":
        return _md(data)
    if args.head:
        return _with_file_changes(ctx, data, _commit_sha(ctx, args.head))
    return data


# --- CLI ----------------------------------------------------------------------


class _Parser(argparse.ArgumentParser):
    def error(self, message: str) -> NoReturn:
        raise LedgerError(1, f"usage: {message}")


def build_parser() -> argparse.ArgumentParser:
    parser = _Parser(prog="review_ledger.py", description="Review-finding ledger")
    sub = parser.add_subparsers(dest="cmd", required=True, parser_class=_Parser)

    def common(name: str) -> argparse.ArgumentParser:
        sp = sub.add_parser(name)
        sp.add_argument("--issue", type=int, required=True)
        sp.add_argument("--root")
        return sp

    sr = common("start-round")
    sr.add_argument("--force-full", action="store_true")
    sr.add_argument(
        "--bug-product",
        action=argparse.BooleanOptionalAction,
        help="override the roster: the bug × product lane's reviewers, or not (default: read from the issue's labels)",
    )
    sr.add_argument(
        "--fixed-no-commit",
        action="store_true",
        help="the accepted findings are fixed although no commit shows it "
        "(a full round; from round 3 on a check round, when no code changed)",
    )
    common("next-round")
    common("consolidate")
    ad = common("add")
    ad.add_argument("--fallback", action="store_true", help="the verifier gave no usable answer: record unverified")
    common("triage")
    st = common("set")
    st.add_argument("--id", required=True)
    st.add_argument("--to", required=True, choices=("accepted", "rejected"))
    st.add_argument("--by", choices=REJECTED_BY)
    st.add_argument("--note")
    st.add_argument(
        "--followup", action="store_true", help="with --to rejected --by user: keep the finding for a follow-up issue"
    )
    common("close-round")
    cp = common("cap")
    cp.add_argument(
        "--decision",
        required=True,
        choices=("finish", "extend", "fixed"),
        help="finish: stop the loop; extend: one more round (product); "
        "fixed: a factory task's last fix is committed, unreviewed",
    )
    cp.add_argument("--note")
    sh = common("show")
    sh.add_argument("--format", choices=("json", "md"), default="json")
    sh.add_argument("--head")
    common("followups")
    fu = common("followup")
    fu.add_argument(
        "--keys", required=True, help="comma-separated candidate keys of `followups`: one issue, or one drop"
    )
    fu.add_argument("--drop", metavar="REASON", help='drop the group, with the reason ("not yet" is one)')
    fu.add_argument("--title", help="file the group: the issue title (its body is read from stdin)")
    fu.add_argument("--kind", choices=targets.KINDS, help="file the group: bug when any item is a defect")
    fu.add_argument("--target", choices=targets.TARGETS, help="where the work lands (default: the task's own area)")
    common("finish")
    return parser


_COMMANDS = {
    "next-round": cmd_next_round,
    "start-round": cmd_start_round,
    "consolidate": cmd_consolidate,
    "add": cmd_add,
    "triage": cmd_triage,
    "set": cmd_set,
    "close-round": cmd_close_round,
    "cap": cmd_cap,
    "show": cmd_show,
    "followups": cmd_followups,
    "followup": cmd_followup,
    "finish": cmd_finish,
}


def main(argv: list[str] | None = None) -> int:
    try:
        args = build_parser().parse_args(argv)
        names = task_names.require_names(args.root)  # --root, else the current directory: the same repository
        root = resolve_root(args.root)
        setting = task_base.require_setting(project_settings.main_checkout_of(root), names)
        ctx = _Ctx(root, args.issue, task_base.protected(setting))
        out = _COMMANDS[args.cmd](ctx, args)
    except LedgerError as exc:
        print(json.dumps(exc.payload, indent=2, ensure_ascii=False))
        return exc.code
    print(out if isinstance(out, str) else json.dumps(out, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

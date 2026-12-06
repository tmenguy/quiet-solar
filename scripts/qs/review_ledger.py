#!/usr/bin/env python3
"""Deterministic review-finding ledger (QS-453 D2, QS-455).

The implement agents (``qs-implement-task``, ``qs-implement-setup-task``)
run the review loop on their own PR and record every finding, decision
and state change of its rounds in
``docs/stories/QS-<N>.review_ledger.json`` through this script — the
single writer. Subcommands: ``next-round``, ``start-round``, ``add``,
``triage``, ``set``, ``check-round``, ``cap``, ``show``, ``followups``,
``followup`` (all take ``--issue N [--root PATH]``).

Every rule of the loop lives here, not in prompt prose (QS-455 DEC-4):
``next-round`` says what to do next, ``start-round`` names the roster
and the CodeRabbit mode, ``triage`` applies the default decisions.

Convergence (QS-479): from round 3 on only a ``must-fix`` is fixed or
asked about; a fix that touches no code opens a ``check`` round — the
verifier alone, no reviewer; and the round cap is extended only while a
``must-fix`` is waiting for its fix.

Round lifecycle = git: a *finished* round has the ledger clean vs
``HEAD``; a *started* round has it dirty (or untracked) with >= 1 round
— or, after the last round was recorded, holds follow-up records not yet
committed (``done``).

Follow-ups (QS-471): ``followups`` lists what the end of the loop offers
to file as linked issues — late should-fix findings, findings left
unfixed when the user stopped the loop, and the story's discovery
entries (``### Found during implementation``); ``followup`` records one
outcome per item or group in the ledger's optional ``followups`` list.

Exit codes: 0 ok; 1 invalid input / transition / unknown ID / not a repo
/ wrong lifecycle state (argparse errors too); 2 corrupt ledger. On exit
1/2 stdout carries ``{"error": "...", ...}``.
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import re
import subprocess
import sys
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any, NoReturn

from utils import STORY_DIR, get_repo_root  # type: ignore[import-not-found]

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
LANES = ("bug-product", "bug-factory", "feature-product", "feature-factory", "epic-product", "epic-factory")
MAX_REVIEW_ROUNDS = 4
CODERABBIT_STATUSES = ("ok", "unavailable")
CODERABBIT_AGENT = "qs-review-coderabbit"
CODERABBIT_AUTO_WAIT_S = 600
DOC_MAINTENANCE = "orchestrator:doc-maintenance"
SCENARIO_EXEMPT = frozenset({"qs-review-acceptance-auditor", "qs-review-regression-proof", DOC_MAINTENANCE})
_TOP_KEYS = frozenset({"mode", "checks", "findings"})
_TOP_OPTIONAL = frozenset({"dropped"})
_CHECK_KEYS = frozenset({"ref", "status", "evidence"})
_FINDING_KEYS = frozenset(
    {
        "key",
        "source",
        "severity",
        "where",
        "title",
        "verdict",
        "evidence",
        "reproduces_when",
        "relation",
        "note",
    }
)
_FINDING_OPTIONAL = frozenset({"needs_user"})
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
)
_ROUND_DEFAULTS: dict[str, Any] = {
    "mode": None,
    "coderabbit_expected": None,
    "verify_mode": None,
    "effects": {},
    "coderabbit": None,
    "coderabbit_retry_at": None,
    "flags": [],
}
# The flags a round can be opened with; stored on the round so an interrupted
# round is redone as it was asked for (QS-455 review fix F-017).
ROUND_FLAGS = ("force-full", "coderabbit", "fixed-no-commit")
_WHERE_RE = re.compile(r"^(?P<path>[^\s:]+)(:\d+(-\d+)?)?$")
_LIVE = ("accepted", "resolved")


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

    @property
    def rel(self) -> str:
        return f"docs/stories/QS-{self.issue}.review_ledger.json"

    @property
    def path(self) -> Path:
        return self.root / self.rel

    @property
    def excludes(self) -> list[str]:
        return [f":(exclude){self.rel}"]


def _git(root: Path, *args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(["git", *args], cwd=str(root), capture_output=True, text=True, check=False)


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


def _committed_unfinished(data: dict[str, Any]) -> list[str]:
    """IDs still ``open`` in a ledger whose last round was added (QS-453 fix #01 F-003)."""
    if not data["rounds"] or not data["rounds"][-1].get("added"):
        return []
    return [f["id"] for f in data["findings"] if f["state"] == "open"]


def _require_started(ctx: _Ctx, data: dict[str, Any], *, added: bool, recover: bool = False) -> dict[str, Any]:
    """The started round. ``recover`` (``set`` only) also accepts a *committed
    unfinished* round — a clean ledger whose last round still has ``open``
    findings — so the CLI itself can decide them (fix #01 F-003)."""
    if not data["rounds"] or not (_dirty(ctx) or (recover and _committed_unfinished(data))):
        _fail("no started round (run start-round first)")
    last = data["rounds"][-1]
    if bool(last.get("added")) is not added:
        state = "already added" if last.get("added") else "not added yet"
        _fail(f"findings {state} for round {last['n']}")
    return last


def _note(fid_round: int, state: str | None, to: str, note: str) -> dict[str, Any]:
    return {"round": fid_round, "from": state, "to": to, "note": note}


def _now() -> datetime:
    return datetime.now(UTC)


# --- start-round --------------------------------------------------------------


def _diff_rc(ctx: _Ctx, base: str, head: str) -> int:
    """``git diff --quiet`` on the code (the ledger excluded): 0 same, 1 differs, else a git error."""
    return _git(ctx.root, "diff", "--quiet", base, head, "--", ".", *ctx.excludes).returncode


def _changed_since(ctx: _Ctx, base: str, head: str) -> bool:
    """Code (the ledger excluded) differs between ``base`` and ``head``; git error → changed."""
    return _diff_rc(ctx, base, head) != 0


# A changed path under one of these is *text* (QS-479 C2); any other path is code — the
# tests that pin that text (``tests/qs/agents/``, ``tests/qs/docs/``) included, so that a
# reviewer reads every change to an assertion (PR 480 review fix F-001).
TEXT_PREFIXES = ("docs/", "scripts/qs/agent_templates/")


def _text_only(ctx: _Ctx, base: str, head: str, *, empty: bool = False) -> bool:
    """Every path changed between ``base`` and ``head`` (the ledger excluded) is text (QS-479 C2).

    Text is agent templates and docs (``TEXT_PREFIXES``); the tests that pin
    their wording are code. This is its own axis: not ``targets.classify``
    (product / factory) and not the quality gate's dev-only list — a change
    under ``scripts/qs/`` is factory and dev-only, and it is code here.

    A git error is "not text-only". So is no changed path at all, unless
    ``empty`` says a change that touched nothing counts (C8: a fix declared
    with no commit). Renames are read as a delete and an add, so a file
    moved out of the code is a code change.
    """
    proc = _git(ctx.root, "diff", "--name-only", "--no-renames", "-z", base, head, "--", ".", *ctx.excludes)
    if proc.returncode != 0:
        return False
    paths = [path for path in proc.stdout.split("\0") if path]
    if not paths:
        return empty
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


# The routing lives in one place — ``next-round`` (C-1 rule 4 sends an open
# finding to ``triage``); the hint only points there (QS-453 fix #08 F-059).
_RECOVERY_HINT = "run `review_ledger.py next-round` and do the action it returns"


def _roster(lane: str, mode: str) -> list[str]:
    """The reviewers of a round, CodeRabbit excluded (C-4)."""
    bug = lane == "bug-product"
    if mode in ("coderabbit", "check"):
        return []
    if mode == "delta":
        return ["qs-review-edge-case-hunter"] if bug else ["qs-review-edge-case-hunter", "qs-review-blind-hunter"]
    if bug:
        return ["qs-review-edge-case-hunter", "qs-review-regression-proof"]
    return ["qs-review-blind-hunter", "qs-review-edge-case-hunter", "qs-review-acceptance-auditor"]


def _coderabbit_owed(rounds: list[dict[str, Any]]) -> bool:
    """Round 1 got no CodeRabbit review and it was not asked again since (DEC-13: one retry)."""
    return (
        bool(rounds)
        and rounds[0].get("coderabbit") == "unavailable"
        and not any(r.get("coderabbit_expected") for r in rounds[1:])
    )


def _coderabbit(rounds: list[dict[str, Any]], n: int, mode: str, flag: bool, now: datetime) -> str | None:
    """What the CodeRabbit wrapper does in round ``n``: ``poll``, ``trigger`` or nothing (C-4, DEC-13).

    ``rounds`` are the rounds before ``n``. CodeRabbit reviews once per PR:
    read in round 1 (``poll`` wins there — nothing was read yet, so there
    is nothing to ask again); retried once when round 1 got no result, in
    the first later round that starts at or after its stated retry time
    (round 2 when no time was stated); otherwise only on the user's
    explicit request (``flag``).
    """
    if n == 1:
        return "poll"
    if flag or mode == "coderabbit":
        return "trigger"
    if _coderabbit_owed(rounds) and not _coderabbit_wait(rounds[0], now):
        return "trigger"
    return None


def _recovery_copy(ctx: _Ctx) -> dict[str, Any] | None:
    """The dirty working ledger when it holds uncommitted recovery decisions, else ``None``.

    Recovery (fix #02 F-029): the ledger at ``HEAD`` is a committed-unfinished
    round and the working copy is that same round with ``set`` decisions on
    top — it loads and its ``rounds`` equal the committed ones (``set``
    changes findings only). Anything else — deleted, corrupt, or another
    shape — is an ordinary unfinished copy and is discarded (fix #03
    F-035 / F-036).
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


def cmd_start_round(ctx: _Ctx, args: argparse.Namespace) -> dict[str, Any]:
    head = _commit_sha(ctx, args.head)
    discarded = False
    flags = {
        name
        for name, given in zip(ROUND_FLAGS, (args.force_full, args.coderabbit, args.fixed_no_commit), strict=True)
        if given
    }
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
                # ``triage`` finishes that round (next-round rule 4). Only a round that was
                # started and never recorded is redone (review fix F-019).
                _fail(
                    f"round {unfinished['n']} is recorded but not committed",
                    round=unfinished["n"],
                    hint=_RECOVERY_HINT,
                    discarded=False,
                )
            # Redo the interrupted round as it was asked for (review fix F-017).
            flags |= {name for name in unfinished.get("flags") or [] if name in ROUND_FLAGS}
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
    # After the head and lifecycle checks, so their error outputs are unchanged (C-4).
    if args.lane not in LANES:
        _fail("--lane is required (one of the six lanes)", lane=args.lane, lanes=list(LANES), **common)
    forced = bool(flags & {"force-full", "fixed-no-commit"})
    closed = data.get("closed")
    left_as_is = isinstance(closed, dict) and bool(rounds) and closed.get("round") == rounds[-1]["n"]
    if rounds and flags & {"force-full", "coderabbit"} and "fixed-no-commit" not in flags and not left_as_is:
        # A round asked for while the last round's accepted findings are not fixed would only
        # reopen them one round later (review fix F-018). A fix that left no commit is declared
        # with --fixed-no-commit (DEC-24), which lifts the refusal whatever else is asked
        # (F-021). After a ``cap --decision finish`` the user chose to leave them: a later
        # "Review again" is served.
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

    # Whether a CodeRabbit review was already read: the wrapper then knows that a review
    # sitting on the PR is an old one (``trigger`` asks for a new one) or an unread one.
    read = any(r.get("coderabbit") == "ok" for r in rounds)

    def new_round(n: int, mode: str, base: str | None, reason: str | None) -> dict[str, Any]:
        expected = _coderabbit(rounds, n, mode, "coderabbit" in flags, _now())
        roster = _roster(args.lane, mode) + ([CODERABBIT_AGENT] if expected else [])
        rounds.append(
            {
                "n": n,
                "head": head,
                "added": False,
                "mode": mode,
                "coderabbit_expected": expected,
                "flags": [name for name in ROUND_FLAGS if name in flags],
            }
        )
        save(ctx.path, data)
        return {
            "status": "new",
            **common,
            "round": n,
            "mode": mode,
            "base": base,
            "reason": reason,
            "roster": roster,
            "coderabbit": expected,
            "coderabbit_read": read,
        }

    if not rounds:
        return new_round(1, "full", None, None)
    last = rounds[-1]
    changed = _changed_since(ctx, last["head"], head)
    n = last["n"] + 1
    if not changed and not forced:
        if "coderabbit" in flags:
            return new_round(n, "coderabbit", None, "coderabbit only")
        return {
            "status": "no-change",
            **common,
            "round": last["n"],
            "mode": None,
            "base": None,
            "reason": None,
            "roster": [],
            "coderabbit": None,
            "coderabbit_read": read,
        }
    # A ``check`` round (QS-479 C1) has no reviewer: the verifier alone checks the fix of the
    # last round. It needs a fix to check — a text-only change after a round that accepted
    # nothing is new text, and reviewers read it (a ``delta`` round).
    to_check = any(f["state"] == "accepted" and f["decided_round"] == last["n"] for f in data["findings"])
    mode, base, reason = "full", None, None
    if "fixed-no-commit" in flags:
        reason = "fixed without a commit"
        if (
            n >= 3
            and "force-full" not in flags
            and to_check
            and _not_a_delta_base(ctx, last["head"], head) is None
            and _text_only(ctx, last["head"], head, empty=True)
        ):
            mode, base = "check", last["head"]  # C8: no code changed, so no reviewer is started
    elif forced:
        reason = "forced"
    elif n >= 3:
        reason = _not_a_delta_base(ctx, last["head"], head)
        if reason is None:
            mode, base = "delta", last["head"]
            if to_check and _text_only(ctx, last["head"], head):
                mode, reason = "check", "text-only change"
    return new_round(n, mode, base, reason)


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
    # ``graded`` is the verifier's final severity (C-9): required in a verified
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
        if not isinstance(needs_user, bool):
            _fail(f"{where}: needs_user must be a boolean", key="needs_user")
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
            _validate_graded(f, where, verified)
    if seen_keys != set(keys):
        _fail(
            "findings must cover every consolidated key exactly once",
            key="keys",
            missing=sorted(set(keys) - seen_keys),
            extra=sorted(seen_keys - set(keys)),
        )


def _validate_graded(f: dict[str, Any], where: str, verified: bool) -> None:
    """The severity-grid rules of a verified finding (C-9; the grid itself is the verifier's, C-7)."""
    sev, graded = f["severity"], f["graded"]
    if f["source"] == DOC_MAINTENANCE and not verified:
        # The orchestrator's own audit is not verified: it keeps its reported severity.
        if graded != sev:
            _fail(f"{where}: an unverified doc-maintenance finding keeps its reported severity", key="graded")
        return
    if not verified and (sev != "nice-to-have" or graded != "nice-to-have"):
        _fail(f"{where}: a must/should finding needs a verdict", key="verdict")
    if graded == "must-fix" and f["verdict"] != "CONFIRMED":
        _fail(f"{where}: must-fix requires the verdict CONFIRMED", key="graded")
    if f["reproduces_when"] is None and graded != "nice-to-have" and f["source"] not in SCENARIO_EXEMPT:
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
    """The live head of ``fid``'s supersede chain, or ``None`` (fix #01 F-002).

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
    if state == "rejected" and target["rejected_by"] == "user":
        return ("target", ref, "FLIP-FLOP")
    return down(f"ref is {state} (rejected_by {target['rejected_by']})")


def _retarget(live: dict[str, Any], el: dict[str, Any]) -> str:
    # ``needs_user`` is absent from records written before QS-455 (C-8).
    previous = {k: (live.get(k, False) if k == "needs_user" else live[k]) for k in _RETARGET}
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
    """Finding ID → the effect or check result ``add`` computed for it (C-8).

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


def _coderabbit_result(rnd: dict[str, Any], args: argparse.Namespace) -> tuple[str | None, str | None]:
    """``(coderabbit, coderabbit_retry_at)`` of the round, from ``add``'s flags (C-9)."""
    expected = rnd.get("coderabbit_expected")
    if expected is not None and args.coderabbit is None:
        _fail("--coderabbit is required: this round expects a CodeRabbit result", expected=expected)
    if expected is None and args.coderabbit is not None:
        _fail("--coderabbit is not allowed: this round does not run CodeRabbit")
    if args.coderabbit_wait is None:
        return args.coderabbit, None
    if args.coderabbit != "unavailable":
        _fail("--coderabbit-wait is only valid with --coderabbit unavailable")
    if args.coderabbit_wait < 0:
        _fail("--coderabbit-wait must be >= 0", value=args.coderabbit_wait)
    try:
        retry_at = _now() + timedelta(minutes=args.coderabbit_wait)
    except OverflowError:
        _fail("--coderabbit-wait is out of range", value=args.coderabbit_wait)
    return args.coderabbit, retry_at.isoformat(timespec="seconds")


def cmd_add(ctx: _Ctx, args: argparse.Namespace) -> dict[str, Any]:
    data = load(ctx.path)
    rnd = _require_started(ctx, data, added=False)
    coderabbit, retry_at = _coderabbit_result(rnd, args)
    try:
        obj = json.loads(sys.stdin.read(), object_pairs_hook=_pairs)
    except ValueError as exc:
        raise LedgerError(1, f"not JSON: {exc}") from exc
    snapshot = copy.deepcopy({f["id"]: f for f in data["findings"]})
    keys = [k.strip() for k in args.keys.split(",") if k.strip()]
    if len(set(keys)) != len(keys):
        _fail("--keys lists a key twice", key="keys")
    _validate(obj, snapshot, keys)
    result = _reconcile(data, obj, snapshot, rnd["n"])
    rnd.update(
        {
            "added": True,
            "verify_mode": obj["mode"],
            "effects": _effects(result),
            "coderabbit": coderabbit,
            "coderabbit_retry_at": retry_at,
        }
    )
    save(ctx.path, data)
    return result


# --- set / triage / check-round -----------------------------------------------


def _decide(
    live: dict[str, dict[str, Any]], f: dict[str, Any], to: str, by: str | None, note: str | None, n: int
) -> str | None:
    """Decide the open finding ``f``; returns the ID it superseded, if any.

    ``by`` is the history label: ``None`` (the user accepts), ``auto`` (the
    default accepts) or one of ``REJECTED_BY``. ``rejected_by`` is only
    ever a ``REJECTED_BY`` value — it stays ``None`` on an accepted finding.
    """
    label = by or "user"
    text = note or ("fix" if to == "accepted" else "skip")
    f["state"], f["rejected_by"], f["decided_round"] = to, (by if to == "rejected" else None), n
    f["history"].append(_note(n, "open", to, f"{label}: {text}"))
    rel = f.get("relation")
    if to == "accepted" and rel and rel["kind"] == "FLIP-FLOP":
        fx = live.get(rel["ref"])
        # ``open`` too (QS-453 fix #01 F-001): F-x reopened this round must not
        # stay decidable once its undo is accepted — order-independent.
        if fx is not None and fx["state"] in (*_LIVE, "open"):
            fx["history"].append(_note(n, fx["state"], "superseded", f"superseded by {f['id']}"))
            fx["state"] = "superseded"
            return str(fx["id"])
    return None


def cmd_set(ctx: _Ctx, args: argparse.Namespace) -> dict[str, Any]:
    data = load(ctx.path)
    rnd = _require_started(ctx, data, added=True, recover=True)
    live = {f["id"]: f for f in data["findings"]}
    f = live.get(args.id)
    if f is None:
        _fail("unknown ID", id=args.id)
    if f["state"] != "open":
        _fail(f"{args.id} is {f['state']}; only open findings can be decided", id=args.id)
    if args.to == "rejected" and args.by is None:
        _fail("--by is required for --to rejected", id=args.id)
    if args.to == "rejected" and args.by == AUTO:
        _fail("--by auto is only valid with --to accepted", id=args.id)
    if args.to == "accepted" and args.by not in (None, AUTO):
        _fail("--by is not allowed for --to accepted (except --by auto)", id=args.id)
    superseded = _decide(live, f, args.to, args.by, args.note, rnd["n"])
    save(ctx.path, data)
    return {"id": args.id, "state": args.to, "superseded": superseded}


# Triage buckets (C-12), first match. ``None`` = the user decides.
_BUCKET_DEFAULTS: dict[str, tuple[str, str, str | None] | None] = {
    "Discuss": None,
    "FLIP-FLOP": None,
    "Unverified": None,
    "Dropped by verifier": ("rejected", "verifier", None),
    "Late should-fix": ("rejected", "default-skip", "follow-up"),
    "Blocking": ("accepted", AUTO, None),
    "Nice-to-have": ("rejected", "default-skip", None),
}
LATE_ROUND = 3


def _bucket(finding: dict[str, Any], rnd: dict[str, Any]) -> str:
    """The triage bucket of an open ``finding`` in its round ``rnd`` (C-12, first match).

    A reopened finding has no bucket of its own: it follows its severity.

    The three buckets the user decides are for the findings that can still
    be fixed in this round (QS-479 C5) — ``asks``: a ``must-fix``, or a
    ``should-fix`` before ``LATE_ROUND``. A question (``needs_user``) is
    also asked before ``LATE_ROUND`` whatever the severity. Anything else
    falls through to the default of its severity: from ``LATE_ROUND`` on,
    only a ``must-fix`` is fixed or asked about. ``rnd`` is the round being
    triaged, not the round that first reported the finding.
    """
    severity = finding["severity"]
    early = rnd["n"] < LATE_ROUND
    asks = severity == "must-fix" or (severity == "should-fix" and early)
    if finding.get("needs_user", False) and (asks or early):
        return "Discuss"
    if asks and (rnd.get("effects") or {}).get(finding["id"]) in _FLIP_EFFECTS:
        return "FLIP-FLOP"
    if asks and rnd.get("verify_mode") == "fallback":
        return "Unverified"
    if finding["verdict"] == "REFUTED":
        return "Dropped by verifier"
    if severity == "should-fix" and not early:
        return "Late should-fix"
    if severity in ("must-fix", "should-fix"):
        return "Blocking"
    return "Nice-to-have"


_FLIP_EFFECTS = ("flip-flop", "challenged")


def _recommended(bucket: str, severity: str, effect: str | None) -> str:
    """The option listed first for a finding the user decides (C-2).

    A flip-flop or a challenge — in its own bucket, or in ``Discuss`` because
    it also needs the user — recommends keeping the earlier decision. So does
    a ``nice-to-have`` that carries a question (QS-479 D15): a point with no
    consequence does not cost a round by default.
    """
    if bucket == "FLIP-FLOP" or (bucket == "Discuss" and effect in _FLIP_EFFECTS):
        return "skip"
    if bucket == "Discuss":
        return "skip" if severity == "nice-to-have" else "fix"
    return "fix" if severity == "must-fix" else "skip"


def cmd_triage(ctx: _Ctx, args: argparse.Namespace) -> dict[str, Any]:
    """Bucket every open finding of the last round and apply the automatic defaults (C-2)."""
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
                    "recommended": _recommended(bucket, f["severity"], (rnd.get("effects") or {}).get(f["id"])),
                }
            )
            continue
        to, by, note = default
        _decide(live, f, to, by, note, rnd["n"])
        applied.append({"id": f["id"], "bucket": bucket, "to": to, "by": by})
    if applied:
        save(ctx.path, data)
    return {"round": rnd["n"], "applied": applied, "user": user}


def cmd_check_round(ctx: _Ctx, args: argparse.Namespace) -> dict[str, Any]:
    data = load(ctx.path)
    if data["rounds"] and not data["rounds"][-1].get("added"):
        _fail(f"round {data['rounds'][-1]['n']} has no findings recorded (run add first)")
    open_ids = [f["id"] for f in data["findings"] if f["state"] == "open"]
    if open_ids:
        _fail("open findings remain", open=open_ids)
    n = data["rounds"][-1]["n"] if data["rounds"] else 0
    unchecked = [f["id"] for f in data["findings"] if f["state"] == "accepted" and (f["decided_round"] or 0) < n]
    return {"accepted_unchecked": unchecked}


# --- next-round / cap ---------------------------------------------------------


def _coderabbit_wait(rnd: dict[str, Any], now: datetime) -> int | None:
    """Seconds until CodeRabbit's stated retry time (0 when passed); ``None`` when unknown."""
    raw = rnd.get("coderabbit_retry_at")
    if not isinstance(raw, str):
        return None
    try:
        retry_at = datetime.fromisoformat(raw)
    except ValueError:
        return None
    if retry_at.tzinfo is None:
        retry_at = retry_at.replace(tzinfo=UTC)
    return max(0, math.ceil((retry_at - now).total_seconds()))


def _next_action(
    data: dict[str, Any], dirty: bool, changed: bool, now: datetime, *, moved: bool = False
) -> dict[str, Any]:
    """What the review loop does next — the rule table of C-1, first match.

    ``dirty``: the ledger file differs from ``HEAD``. ``changed``: code
    differs between the last round's head and ``HEAD``, or git could not
    tell. ``moved``: it provably differs (rule 4b never starts a round on
    a head git cannot diff). ``now``: the clock rule 5 reads.
    """
    rounds = data["rounds"]
    limit = data.get("max_review_rounds", MAX_REVIEW_ROUNDS)
    last = rounds[-1] if rounds else None
    n = last["n"] if last else 0
    accepted = [f for f in data["findings"] if f["state"] == "accepted"]
    fix = [f["id"] for f in accepted if f["decided_round"] == n]
    unchecked = [f["id"] for f in accepted if f["decided_round"] != n]
    open_ids = [f["id"] for f in data["findings"] if f["state"] == "open"]
    # QS-479 C3 — the cap is extended only while a must-fix is waiting for its fix.
    extend = any(f["severity"] == "must-fix" for f in accepted if f["decided_round"] == n)
    tally = []
    for rnd in rounds:
        reported = [f["severity"] for f in data["findings"] if f["round"] == rnd["n"]]
        tally.append({"round": rnd["n"], "findings": len(reported), "must_fix": reported.count("must-fix")})

    def out(action: str, reason: str, wait: int | None = None) -> dict[str, Any]:
        return {
            "action": action,
            "round": n,
            "max": limit,
            "fix": fix,
            "unchecked": unchecked,
            "open": open_ids,
            "reason": reason,
            "coderabbit_wait": wait,
            "recommended": ("extend" if extend else "finish") if reason == "cap" else None,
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
        if moved:
            return out("review", "code changed since the last reviewed head")  # rule 4b
        if _coderabbit_owed(rounds):
            wait = _coderabbit_wait(rounds[0], now)
            if wait is not None and wait <= CODERABBIT_AUTO_WAIT_S:
                return out("review", "CodeRabbit was unavailable: wait, then one CodeRabbit-only round", wait)  # rule 5
            return out("ask-user", "coderabbit", wait)  # rule 5
        return out("done", "nothing left to fix")  # rule 6
    if not fix:
        return out("ask-user", "unverified")  # rule 7
    if n >= limit:
        return out("ask-user", "cap")  # rule 8
    if changed:
        return out("review", "the fix is committed")  # rule 9
    return out("fix-then-review", "accepted findings to fix")  # rule 10


def _next(ctx: _Ctx, data: dict[str, Any]) -> dict[str, Any]:
    rc = _diff_rc(ctx, data["rounds"][-1]["head"], "HEAD") if data["rounds"] else 0
    return _next_action(data, _dirty(ctx), rc != 0, _now(), moved=rc == 1)


def cmd_next_round(ctx: _Ctx, args: argparse.Namespace) -> dict[str, Any]:
    """Read-only: the next action of the review loop (C-1)."""
    return _next(ctx, load(ctx.path))


def cmd_cap(ctx: _Ctx, args: argparse.Namespace) -> dict[str, Any]:
    """Record the user's answer to an ``ask-user`` (C-3)."""
    data = load(ctx.path)
    nxt = _next(ctx, data)
    if nxt["action"] != "ask-user":
        _fail("next-round is not ask-user: there is no question to answer", action=nxt["action"])
    n = nxt["round"]
    if args.decision == "finish":
        data["closed"] = {"round": n, "note": args.note}
        save(ctx.path, data)
        return {"decision": "finish", "closed": data["closed"]}
    if nxt["reason"] != "cap":
        _fail("extend only answers the round cap", reason=nxt["reason"])
    if nxt["recommended"] != "extend":
        # No override (QS-479 C4, D7): to get one more round, finish and ask "Review again".
        _fail("extend needs an open must-fix", recommended=nxt["recommended"], fix=nxt["fix"])
    data["max_review_rounds"] = n + 1
    save(ctx.path, data)
    return {"decision": "extend", "max_review_rounds": n + 1}


# --- follow-ups (QS-471) --------------------------------------------------------

FOLLOWUP_OUTCOMES = ("pending", "filed", "not-yet", "dropped", "failed")
_FINAL_OUTCOMES = frozenset({"filed", "not-yet", "dropped"})
_FOUND_HEADING = "### Found during implementation"
_SECTION_END_RE = re.compile(r"^#{1,3}\s")
_TAIL = r"(?P<tail>Blocked by #(?P<blocker>\d+)|Free)\.?"
_ENTRY_RE = re.compile(rf"^- D-(?P<n>\d+) — (?P<title>.+?) — (?P<line>.+)\. {_TAIL}$")
_STRUCK_RE = re.compile(rf"^- ~~D-(?P<n>\d+) — (?P<title>.+?) — (?P<line>.+)\. {_TAIL}~~(?:\s.*)?$")


def _followups(data: dict[str, Any]) -> list[dict[str, Any]]:
    """The ledger's ``followups`` records (C7); ``[]`` when absent, exit 2 when malformed."""
    records = data.get("followups", [])
    ok = isinstance(records, list) and all(
        isinstance(r, dict)
        and isinstance(r.get("key"), str)
        and isinstance(r.get("also"), list)
        and all(isinstance(k, str) for k in r["also"])
        and r.get("outcome") in FOLLOWUP_OUTCOMES
        and isinstance(r.get("title"), str)
        for r in records
    )
    if not ok:
        raise LedgerError(
            2, "corrupt ledger: followups must be a list of records with key, also (keys), outcome and title"
        )
    return records


def _story_entries(text: str) -> list[list[str]]:
    """The raw lines of each ``- `` entry of the ``### Found during implementation`` sections (C3).

    Lines inside a code fence are never a heading nor an entry (review fix F-015: a story may quote
    the format); every section of that name is read.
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


def _discoveries(root: Path, issue: int) -> tuple[dict[int, dict[str, Any]], dict[int, dict[str, Any]], list[str]]:
    """``(entries, struck, malformed)`` of the story's discovery section (C3); no file or section → nothing."""
    path = root / STORY_DIR / f"QS-{issue}.story.md"
    try:
        text = path.read_text(encoding="utf-8")
    except OSError:
        return {}, {}, []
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
    struck_entries: dict[int, dict[str, Any]] = {}
    for raw, n, item, struck in parsed:
        if counts[n] > 1:
            malformed.append(raw)
        else:
            (struck_entries if struck else entries)[n] = item
    order = {raw: i for i, raw in enumerate("\n".join(lines) for lines in _story_entries(text))}
    malformed.sort(key=order.__getitem__)
    return entries, struck_entries, malformed


def _late_note() -> str:
    """The history note ``triage`` writes for a ``Late should-fix`` default (the format of ``_decide``)."""
    default = _BUCKET_DEFAULTS["Late should-fix"]
    assert default is not None
    _to, by, note = default
    return f"{by}: {note}"


def _decision(f: dict[str, Any]) -> dict[str, Any] | None:
    """The finding's latest decision entry (``open`` → ``accepted`` / ``rejected``)."""
    for entry in reversed(f["history"]):
        if entry.get("from") == "open" and entry.get("to") in ("accepted", "rejected"):
            return entry
    return None


def _key_order(key: str) -> tuple[int, int]:
    kind, _, num = key.partition("-")
    return (0 if kind == "F" else 1, int(num) if num.isdigit() else 0)


def _finding_item(f: dict[str, Any], why: str | None) -> dict[str, Any]:
    return {
        "key": f["id"],
        "kind": "finding",
        "why": why,
        "title": f["title"],
        "blocked": True,
        "round": f["round"],
        "severity": f["severity"],
        "where": f["where"],
        "note": f["note"],
        "evidence": f["evidence"],
        "reproduces_when": f["reproduces_when"],
    }


def _discovery_item(n: int, entry: dict[str, Any], why: str | None) -> dict[str, Any]:
    return {
        "key": f"D-{n}",
        "kind": "discovery",
        "why": why,
        "title": entry["title"],
        "blocked": entry["blocked"],
        "line": entry["line"],
    }


def _orphan_item(key: str, record: dict[str, Any]) -> dict[str, Any]:
    """A record key whose item is gone (finding absent, entry deleted or malformed): ``null`` data."""
    if key.startswith("F-"):
        nulls = dict.fromkeys(("round", "severity", "where", "note", "evidence", "reproduces_when"))
        return {"key": key, "kind": "finding", "why": None, "title": record["title"], "blocked": True, **nulls}
    return {"key": key, "kind": "discovery", "why": None, "title": record["title"], "blocked": True, "line": None}


def _view(ctx: _Ctx, data: dict[str, Any]) -> dict[str, Any]:
    """The answer of ``followups`` (C1) — shared with ``followup``, which checks its keys against it."""
    records = _followups(data)
    rounds = data["rounds"]
    closed = data.get("closed")
    current = isinstance(closed, dict) and bool(rounds) and closed.get("round") == rounds[-1]["n"]
    closed_out = {"round": closed["round"], "note": closed.get("note")} if current else None
    late = _late_note()
    qualifying: dict[str, dict[str, Any]] = {}
    known: dict[str, dict[str, Any]] = {}
    for f in data["findings"]:
        known[f["id"]] = _finding_item(f, None)
        decision = _decision(f)
        if (
            f["state"] == "rejected"
            and f["rejected_by"] == "default-skip"
            and decision is not None
            and decision["to"] == "rejected"
            and decision["note"] == late
        ):
            qualifying[f["id"]] = _finding_item(f, "late-should-fix")
        elif current and f["state"] == "accepted" and f["decided_round"] == closed["round"]:
            qualifying[f["id"]] = _finding_item(f, "unfixed-at-stop")
    entries, struck, malformed = _discoveries(ctx.root, ctx.issue)
    for n, entry in entries.items():
        qualifying[f"D-{n}"] = _discovery_item(n, entry, "discovery")
    for n, entry in struck.items():
        known[f"D-{n}"] = _discovery_item(n, entry, None)
    covering = {k: r for r in records for k in (r["key"], *r["also"])}
    candidates: dict[str, dict[str, Any]] = {}
    for key, item in qualifying.items():
        record = covering.get(key)
        if record is None or record["outcome"] not in _FINAL_OUTCOMES:
            candidates[key] = {**item, "stale": False, "record": record}
    for record in records:
        if record["outcome"] in _FINAL_OUTCOMES:
            continue
        keys = [record["key"], *record["also"]]
        if all(k in qualifying for k in keys):
            continue
        for k in keys:
            item = qualifying.get(k) or known.get(k) or _orphan_item(k, record)
            candidates[k] = {**item, "stale": True, "record": record}
    ordered = [candidates[k] for k in sorted(candidates, key=_key_order)]
    for c in ordered:  # keep the C1 key order: the common keys first, then the kind's own
        tail = {k: c.pop(k) for k in list(c) if k not in ("key", "kind", "why", "title", "blocked", "stale", "record")}
        c.update(tail)
    return {"candidates": ordered, "malformed": malformed, "closed": closed_out, "recorded": records}


def cmd_followups(ctx: _Ctx, args: argparse.Namespace) -> dict[str, Any]:
    """Read-only: the follow-ups to offer at the end of the loop, and the records so far (C1)."""
    return _view(ctx, load(ctx.path))


def _split_keys(raw: str) -> list[str]:
    keys = [k.strip() for k in raw.split(",") if k.strip()]
    if len(set(keys)) != len(keys):
        _fail("--also lists a key twice", key="also")
    return keys


def cmd_followup(ctx: _Ctx, args: argparse.Namespace) -> dict[str, Any]:
    """Upsert the record covering ``--key`` with one outcome for its whole group (C2)."""
    data = load(ctx.path)
    records = _followups(data)
    if not data["rounds"]:
        _fail("no recorded round: follow-ups are recorded at the end of the review loop")
    if not data["rounds"][-1].get("added"):
        n = data["rounds"][-1]["n"]
        _fail(f"round {n} is started but not recorded: follow-ups are recorded at the end of the review loop", round=n)
    view = _view(ctx, data)
    blocked = {c["key"]: c["blocked"] for c in view["candidates"]}
    covering = {k: r for r in records for k in (r["key"], *r["also"])}
    record = covering.get(args.key)
    if record is not None and record["outcome"] in _FINAL_OUTCOMES:
        _fail(
            f"the record {record['key']} is final ({record['outcome']})",
            key=args.key,
            record=record["key"],
            outcome=record["outcome"],
        )
    main_key = record["key"] if record is not None else args.key
    also = _split_keys(args.also) if args.also is not None else list(record["also"] if record else [])
    if main_key in also:
        _fail("--also repeats the record's main key", key=main_key)
    if args.key != main_key and args.key not in also:
        # Review fix F-001: the key named is written, never dropped from its own group.
        _fail(f"--also leaves out {args.key}, the key named", key=args.key, record=main_key)
    for key in (args.key, *also):
        owner = covering.get(key)
        if owner is not None and owner is not record:
            _fail(
                f"{key} is covered by another record ({owner['key']})",
                key=key,
                record=owner["key"],
                outcome=owner["outcome"],
            )
        if key not in blocked:
            _fail(f"{key} is not a follow-up candidate", key=key)
    outcome = args.outcome
    if outcome == "pending":
        for flag, value in (("--title", args.title), ("--labels", args.labels)):
            if value is None or not value.strip():
                _fail(f"{flag} is required with --outcome pending", key=args.key)
        clash = next((r for r in records if r is not record and r.get("title") == args.title), None)
        if clash is not None:
            _fail("another record has this title", key=args.key, record=clash["key"], title=args.title)
    if outcome == "filed" and args.number is None:
        _fail("--number is required with --outcome filed", key=args.key)
    if outcome in ("dropped", "failed") and (args.reason is None or not args.reason.strip()):
        _fail(f"--reason is required with --outcome {outcome}", key=args.key)
    default_title = next(c["title"] for c in view["candidates"] if c["key"] == main_key)
    new = {
        "key": main_key,
        "also": also,
        "title": args.title or (record["title"] if record else default_title),
        "labels": args.labels or (record.get("labels") if record else None),
        "outcome": outcome,
        "issue": args.number if outcome == "filed" else None,
        "reason": args.reason if outcome in ("dropped", "failed") else None,
        "blocked": any(blocked[k] for k in (main_key, *also)),
    }
    if record is None:
        records.append(new)
    else:
        records[records.index(record)] = new
    data["followups"] = records
    save(ctx.path, data)
    return new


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
    # Records written before QS-455 lack the C-8 keys: fill the defaults in.
    for rnd in data["rounds"]:
        for key, default in _ROUND_DEFAULTS.items():
            rnd.setdefault(key, copy.deepcopy(default))
    for f in data["findings"]:
        f.setdefault("needs_user", False)
    if args.head:
        head = _commit_sha(ctx, args.head)
        heads = {r["n"]: r["head"] for r in data["rounds"]}
        for f in data["findings"]:
            if f.get("decided_round") is None:
                continue
            f["file_changed"], f["diff_since_decision"] = _file_changed(
                ctx.root, f["where"], heads.get(f["decided_round"]), head
            )
    return data


# --- CLI ----------------------------------------------------------------------


class _Parser(argparse.ArgumentParser):
    def error(self, message: str) -> NoReturn:
        raise LedgerError(1, f"usage: {message}")


def build_parser() -> argparse.ArgumentParser:
    parser = _Parser(prog="review_ledger.py", description="QS review-finding ledger (QS-453, QS-455)")
    sub = parser.add_subparsers(dest="cmd", required=True, parser_class=_Parser)

    def common(name: str) -> argparse.ArgumentParser:
        sp = sub.add_parser(name)
        sp.add_argument("--issue", type=int, required=True)
        sp.add_argument("--root")
        return sp

    sr = common("start-round")
    sr.add_argument("--head", required=True)
    sr.add_argument("--force-full", action="store_true")
    sr.add_argument("--lane", help="the task's lane (required; checked after the head and lifecycle checks)")
    sr.add_argument("--coderabbit", action="store_true", help="the user's explicit request for a CodeRabbit review")
    sr.add_argument(
        "--fixed-no-commit",
        action="store_true",
        help="the accepted findings are fixed although no commit shows it "
        "(a full round; from round 3 on a check round, when no code changed)",
    )
    common("next-round")
    ad = common("add")
    ad.add_argument("--keys", required=True, help="comma-separated consolidated finding keys (C-1,C-2,…)")
    ad.add_argument("--coderabbit", choices=CODERABBIT_STATUSES)
    ad.add_argument("--coderabbit-wait", type=int, metavar="MINUTES")
    common("triage")
    st = common("set")
    st.add_argument("--id", required=True)
    st.add_argument("--to", required=True, choices=("accepted", "rejected"))
    st.add_argument("--by", choices=(*REJECTED_BY, AUTO))
    st.add_argument("--note")
    common("check-round")
    cp = common("cap")
    cp.add_argument("--decision", required=True, choices=("finish", "extend"))
    cp.add_argument("--note")
    sh = common("show")
    sh.add_argument("--format", choices=("json", "md"), default="json")
    sh.add_argument("--head")
    common("followups")
    fu = common("followup")
    fu.add_argument("--key", required=True, help="the record's key (a follow-up candidate of `followups`)")
    fu.add_argument("--outcome", required=True, choices=FOLLOWUP_OUTCOMES)
    fu.add_argument("--also", help="comma-separated keys the record also covers (replaces the group; '' empties it)")
    fu.add_argument("--title", help="the exact issue title (required with pending)")
    fu.add_argument("--labels", help="the issue labels (required with pending)")
    fu.add_argument("--number", type=int, help="the filed issue's number (required with filed)")
    fu.add_argument("--reason", help="why (required with dropped and failed)")
    return parser


_COMMANDS = {
    "next-round": cmd_next_round,
    "start-round": cmd_start_round,
    "add": cmd_add,
    "triage": cmd_triage,
    "set": cmd_set,
    "check-round": cmd_check_round,
    "cap": cmd_cap,
    "show": cmd_show,
    "followups": cmd_followups,
    "followup": cmd_followup,
}


def main(argv: list[str] | None = None) -> int:
    try:
        args = build_parser().parse_args(argv)
        ctx = _Ctx(resolve_root(args.root), args.issue)
        out = _COMMANDS[args.cmd](ctx, args)
    except LedgerError as exc:
        print(json.dumps(exc.payload, indent=2, ensure_ascii=False))
        return exc.code
    print(out if isinstance(out, str) else json.dumps(out, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
